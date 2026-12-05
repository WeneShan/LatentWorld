"""Dual-camera VirtualHome 3D playback & split-screen comparison renderer.
Usage once HPC exports init_graph.json, actions_srf.txt, and actions_baseline.txt:
    python render_vh3d_demo.py --init-graph init_graph.json \
        --actions-srf actions_srf.txt --actions-baseline actions_baseline.txt \
        --out-dir vh3d_demo_out
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from vh_client import VHClient

ACTION_RE = re.compile(r"^\s*\[([A-Za-z_]+)\]\s*<([^>]+)>\s*\((\d+)\)\s*$")
# In native VirtualHome v1.0.0 TestScene2 (clean intact NavMesh, no obstacle-blocking expand_scene):
# - custom stove (1002) -> native diningroom oven/stove (127)
# - custom fridge (1006) -> native diningroom fridge (126)
# - custom kitchen_cabinet (1004) -> native diningroom kitchencabinets (118)
# - custom dresser (1008) -> native bedroom cabinet (200)
# - inset sink (120) -> colocated kitchencounter (119)
# - wall-mounted bathroomcabinet (17) -> colocated bathroom toilet (15) (walkable in TestScene2)
# - raw room target home_office (241) -> desk (272) inside home_office (avoids room-center NavMesh trap)
V1_ID_FALLBACK = {1002: 127, 1006: 126, 1004: 118, 1008: 200, 120: 119, 17: 15, 241: 272}


def load_actions(path):
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines


def _room_map(env_graph):
    rooms = {n["id"]: n["class_name"] for n in env_graph.get("nodes", []) if n.get("category") == "Rooms"}
    node_to_room = {rid: (rid, rcls) for rid, rcls in rooms.items()}
    for e in env_graph.get("edges", []):
        if e.get("relation_type") == "INSIDE" and e.get("to_id") in rooms:
            node_to_room.setdefault(e["from_id"], (e["to_id"], rooms[e["to_id"]]))
    return node_to_room


def adapt_actions_for_v1_unity(actions, env_graph, skip_classes=()):
    """Adapt symbolic HOMER+ actions for VirtualHome v1.0.0 Unity execution:
    - Skip [FIND] on symbolic small objects lacking 3D prefabs
    - Remap unplaced/inset targets to colocated native TestScene2 nodes
    - Match exact v1.0.0 class_name (e.g. filing_cabinet -> cabinet)
    - Insert [WALK] <room> (room_id) on cross-room transitions
    - Close opened doors after [OPEN] so open doors do not block adjacent furniture
    """
    placed = {
        n["id"]: n
        for n in env_graph.get("nodes", [])
        if n.get("bounding_box") is not None
    }
    node_to_room = _room_map(env_graph)
    out = []
    cur_room = None
    skip_set = set(skip_classes)
    for line in actions:
        m = ACTION_RE.match(line)
        if not m:
            continue
        verb, cls_name, nid_s = m.group(1).upper(), m.group(2), int(m.group(3))
        if verb == "FIND":
            continue
        if nid_s in V1_ID_FALLBACK:
            nid_s = V1_ID_FALLBACK[nid_s]
        if nid_s not in placed:
            print(f"  [skip unplaced target] {line}")
            continue
        node = placed[nid_s]
        v1_cls = node["class_name"]
        rm = node_to_room.get(nid_s)
        if verb == "WALK" and rm and rm[0] != cur_room and node.get("category") != "Rooms":
            if rm[1] not in skip_set:
                out.append(f"[WALK] <{rm[1]}> ({rm[0]})")
            cur_room = rm[0]
        elif verb == "WALK" and node.get("category") == "Rooms":
            cur_room = nid_s
        if v1_cls in skip_set:
            if verb == "WALK" and rm and rm[1] not in skip_set and (not out or out[-1] != f"[WALK] <{rm[1]}> ({rm[0]})"):
                out.append(f"[WALK] <{rm[1]}> ({rm[0]})")
                cur_room = rm[0]
            continue
        if verb == "OPEN" and "CAN_OPEN" not in node.get("properties", []):
            continue
        out.append(f"[{verb}] <{v1_cls}> ({nid_s})")
        if verb == "OPEN":
            out.append(f"[CLOSE] <{v1_cls}> ({nid_s})")
    return out


def sanitize_graph_for_v1(comm, init_graph):
    """Filter out symbolic-only node 999 (outside) and keep valid TestScene2 + custom furniture."""
    ok_g0, base_graph = comm.environment_graph()
    base_ids = {n["id"] for n in base_graph["nodes"]} if ok_g0 else set()
    # Keep all base TestScene2 nodes plus custom furniture/objects that aren't 999 (outside)
    nodes = [n for n in init_graph.get("nodes", []) if n.get("id") != 999]
    valid_ids = {n["id"] for n in nodes}
    edges = [
        e for e in init_graph.get("edges", [])
        if e.get("from_id") in valid_ids and e.get("to_id") in valid_ids
    ]
    return {"nodes": nodes, "edges": edges}, base_ids


def render_arm(comm, init_graph, actions, out_root, prefix, camera_mode="PERSON_TOP",
               width=640, height=480, frame_rate=5):
    skip_classes = []
    for attempt in range(4):
        ok, msg = comm.reset(1)
        if not ok:
            raise RuntimeError(f"reset(1) failed: {msg}")
        _, env_graph = comm.environment_graph()
        unity_actions = adapt_actions_for_v1_unity(actions, env_graph, skip_classes=skip_classes)
        print(f"[{prefix}] Unity v1.0.0 script (try {attempt+1}, {len(unity_actions)} steps): {unity_actions}")
        ok, msg = comm.render_script(
            unity_actions,
            output_folder=str(out_root),
            file_name_prefix=prefix,
            frame_rate=frame_rate,
            image_synthesis=["normal"],
            find_solution=False,
            image_width=width,
            image_height=height,
            camera_mode=camera_mode,
            processing_time_limit=120,
        )
        print(f"[{prefix}] render_script({camera_mode}) -> ok={ok}, msg={msg}")
        if ok:
            return True
        m_err = re.search(r"Can not select object:\s*([A-Za-z0-9_]+)", str(msg or ""))
        if m_err and m_err.group(1) not in skip_classes:
            skip_classes.append(m_err.group(1))
            continue
        break
    return False


def capture_overview(comm, init_graph, out_png, height_y=13.5, width=1440, height=1080):
    comm.reset(1)
    clean_graph, _ = sanitize_graph_for_v1(comm, init_graph)
    comm.expand_scene(clean_graph, ignore_placing_obstacles=True)
    ok, env_graph = comm.environment_graph()
    xs, zs = [], []
    for n in env_graph["nodes"]:
        if n.get("category") == "Rooms" and n.get("bounding_box"):
            xs.append(n["bounding_box"]["center"][0])
            zs.append(n["bounding_box"]["center"][2])
    cx = sum(xs) / len(xs) if xs else 0.0
    cz = sum(zs) / len(zs) if zs else 0.0
    _, n_cams = comm.camera_count()
    ok_add, _ = comm.add_camera(position=(cx, height_y, cz), rotation=(90.0, 0.0, 0.0))
    if ok_add:
        ok_im, imgs = comm.camera_image([n_cams], mode="normal", image_width=width, image_height=height)
        if ok_im and imgs:
            imgs[0].save(out_png)
            print(f"Saved top-down base image: {out_png}")
            return env_graph
    # Fallback for VirtualHome v1.0.0 (SynVid.exe) which uses built-in scene cameras:
    # sample 4 spread-out built-in cameras across the apartment rooms
    cam_ids = [0, min(20, n_cams - 1), min(45, n_cams - 1), min(68, n_cams - 1)]
    ok_im, imgs = comm.camera_image(cam_ids, mode="normal", image_width=width // 2, image_height=height // 2)
    if ok_im and len(imgs) == 4:
        sheet = Image.new("RGB", (width, height))
        sheet.paste(imgs[0], (0, 0))
        sheet.paste(imgs[1], (width // 2, 0))
        sheet.paste(imgs[2], (0, height // 2))
        sheet.paste(imgs[3], (width // 2, height // 2))
        sheet.save(out_png)
        print(f"Saved 4-room built-in camera overview: {out_png}")
    return env_graph


def _load_font(size=22):
    for fp in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_split_gif(dir_left, dir_right, out_gif, label_left="Baseline", label_right="SRF (Ours)", fps=5):
    left_imgs = sorted(glob.glob(os.path.join(dir_left, "Action_*_normal.png")))
    right_imgs = sorted(glob.glob(os.path.join(dir_right, "Action_*_normal.png")))
    if not left_imgs or not right_imgs:
        print(f"Split GIF skipped: left={len(left_imgs)}, right={len(right_imgs)}")
        return
    font = _load_font(22)
    font_sm = _load_font(16)
    n_frames = max(len(left_imgs), len(right_imgs))
    frames = []
    for i in range(n_frames):
        im_l = Image.open(left_imgs[min(i, len(left_imgs) - 1)]).convert("RGB")
        im_r = Image.open(right_imgs[min(i, len(right_imgs) - 1)]).convert("RGB")
        w, h = im_l.size
        banner_h = 56
        canvas = Image.new("RGB", (w * 2 + 12, h + banner_h), (16, 38, 59))
        canvas.paste(im_l, (0, banner_h))
        canvas.paste(im_r, (w + 12, banner_h))
        draw = ImageDraw.Draw(canvas)
        l_status = "  [DONE]" if i >= len(left_imgs) - 1 else f"  ({i+1}/{len(left_imgs)})"
        r_status = "  [DONE]" if i >= len(right_imgs) - 1 else f"  ({i+1}/{len(right_imgs)})"
        draw.text((16, 14), label_left + l_status, fill=(255, 210, 130), font=font)
        draw.text((w + 28, 14), label_right + r_status, fill=(110, 245, 220), font=font)
        # Subtle footer frame tag
        draw.rectangle([w - 72, h + banner_h - 26, w + 84, h + banner_h], fill=(16, 38, 59))
        draw.text((w - 56, h + banner_h - 23), f"Frame {i+1:03d}/{n_frames:03d}", fill=(220, 232, 245), font=font_sm)
        frames.append(canvas)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    # Also save a crisp mid/end keyframe PNG for quick paper/slide preview
    key_png = str(out_gif).replace(".gif", "_keyframe.png")
    frames[min(len(right_imgs) - 1, len(frames) - 1)].save(key_png)
    print(f"Saved side-by-side comparison GIF: {out_gif} ({len(frames)} frames; left={len(left_imgs)}, right={len(right_imgs)})")
    print(f"Saved keyframe PNG: {key_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-graph", default=None)
    ap.add_argument("--actions-srf", default=None)
    ap.add_argument("--actions-baseline", default=None)
    ap.add_argument("--out-dir", default="vh3d_demo_out")
    ap.add_argument("--camera-mode", default="PERSON_TOP")
    ap.add_argument("--smoke-test", action="store_true", help="Run a built-in 2-action smoke test on TestScene2")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    comm = VHClient("127.0.0.1", 8080, timeout=180)
    comm.wait_ready(max_wait=45)

    if args.smoke_test:
        base_graph_path = Path(r"C:\Users\Wene\.gemini\antigravity\scratch\virtualhome-local\vh_custom_scene2_env_graph_full.json")
        init_graph = json.loads(base_graph_path.read_text(encoding="utf-8"))
        capture_overview(comm, init_graph, out_dir / "smoke_4room_overview.png")
        smoke_actions = [
            "<char0> [Walk] <diningroom> (41)",
            "<char0> [Walk] <fridge> (1006)",
            "<char0> [Open] <fridge> (1006)",
        ]
        render_arm(comm, init_graph, smoke_actions, out_dir, "smoke_person_top",
                   camera_mode="PERSON_TOP", width=640, height=480, frame_rate=5)
        return

    if not (args.init_graph and args.actions_srf and args.actions_baseline):
        ap.error("--init-graph, --actions-srf, and --actions-baseline are required unless --smoke-test is set")

    init_graph = json.loads(Path(args.init_graph).read_text(encoding="utf-8"))
    act_srf = load_actions(args.actions_srf)
    act_base = load_actions(args.actions_baseline)

    # Camera A: Top-down / 4-room 3D base image
    capture_overview(comm, init_graph, out_dir / "teaser_overview_base.png")

    # Camera B: 3rd-person playback for both Baseline and SRF
    render_arm(comm, init_graph, act_base, out_dir, "baseline", camera_mode=args.camera_mode)
    render_arm(comm, init_graph, act_srf, out_dir, "srf", camera_mode=args.camera_mode)

    make_split_gif(
        out_dir / "baseline", out_dir / "srf",
        out_dir / "comparison_split.gif",
        label_left="Baseline (Independent / Shuffled)",
        label_right="Selective Routine Flow (SRF, Ours)",
    )


if __name__ == "__main__":
    main()
