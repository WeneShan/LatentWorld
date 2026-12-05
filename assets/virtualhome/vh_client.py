"""Clean Python 3.12+ HTTP JSON client for VirtualHome Unity Standalone (port 8080)."""
import base64
import io
import json
import time
import urllib.request
import urllib.error
from PIL import Image


class VHClient:
    def __init__(self, host="127.0.0.1", port=8080, timeout=120):
        self.url = f"http://{host}:{port}"
        self.timeout = timeout

    def post(self, payload):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(self, max_wait=45):
        t0 = time.time()
        last_err = None
        while time.time() - t0 < max_wait:
            try:
                ok, n = self.camera_count()
                if ok:
                    return True
            except Exception as e:
                last_err = e
            time.sleep(1.5)
        raise RuntimeError(f"VirtualHome simulator not reachable at {self.url} after {max_wait}s: {last_err}")

    def reset(self, scene_index=None):
        resp = self.post({
            "id": str(time.time()),
            "action": "reset",
            "intParams": [] if scene_index is None else [int(scene_index)],
        })
        return bool(resp.get("success", False)), resp.get("message")

    def expand_scene(self, new_graph, randomize=False, random_seed=-1,
                     animate_character=False, ignore_placing_obstacles=False):
        config = {
            "randomize": randomize,
            "random_seed": random_seed,
            "animate_character": animate_character,
            "ignore_obstacles": ignore_placing_obstacles,
        }
        resp = self.post({
            "id": str(time.time()),
            "action": "expand_scene",
            "stringParams": [json.dumps(config), json.dumps(new_graph)],
        })
        msg = resp.get("message", "")
        try:
            msg = json.loads(msg)
        except Exception:
            pass
        return bool(resp.get("success", False)), msg

    def environment_graph(self):
        resp = self.post({"id": str(time.time()), "action": "environment_graph"})
        return bool(resp.get("success", False)), json.loads(resp["message"])

    def camera_count(self):
        resp = self.post({"id": str(time.time()), "action": "camera_count"})
        return bool(resp.get("success", False)), resp.get("value", 0)

    def add_camera(self, position=(0.0, 8.0, 0.0), rotation=(90.0, 0.0, 0.0)):
        cam_dict = {
            "position": {"x": float(position[0]), "y": float(position[1]), "z": float(position[2])},
            "rotation": {"x": float(rotation[0]), "y": float(rotation[1]), "z": float(rotation[2])},
        }
        resp = self.post({
            "id": str(time.time()),
            "action": "add_camera",
            "stringParams": [json.dumps(cam_dict)],
        })
        return bool(resp.get("success", False)), resp.get("message")

    def camera_image(self, camera_indexes, mode="normal", image_width=1280, image_height=960):
        if isinstance(camera_indexes, int):
            camera_indexes = [camera_indexes]
        params = {"mode": mode, "image_width": int(image_width), "image_height": int(image_height)}
        resp = self.post({
            "id": str(time.time()),
            "action": "camera_image",
            "intParams": [int(i) for i in camera_indexes],
            "stringParams": [json.dumps(params)],
        })
        imgs = []
        for b64_str in resp.get("message_list", []):
            raw = base64.b64decode(b64_str)
            imgs.append(Image.open(io.BytesIO(raw)))
        return bool(resp.get("success", False)), imgs

    def add_character(self, character_resource="Chars/Male1", position=None, initial_room=None):
        params = {"character_resource": character_resource}
        if position is not None:
            params["position"] = {"x": float(position[0]), "y": float(position[1]), "z": float(position[2])}
        if initial_room is not None:
            params["initial_room"] = initial_room
        resp = self.post({
            "id": str(time.time()),
            "action": "add_character",
            "stringParams": [json.dumps(params)],
        })
        return bool(resp.get("success", False)), resp.get("message")

    def render_script(self, script_lines, output_folder="Output/", file_name_prefix="script",
                      frame_rate=10, image_synthesis=("normal",), capture_screenshot=False,
                      find_solution=False, image_width=960, image_height=720,
                      character_resource="Chars/Male1", camera_mode="PERSON_TOP",
                      processing_time_limit=30):
        params = {
            "randomize_execution": False,
            "random_seed": -1,
            "processing_time_limit": int(processing_time_limit),
            "skip_execution": False,
            "output_folder": output_folder,
            "file_name_prefix": file_name_prefix,
            "frame_rate": int(frame_rate),
            "image_synthesis": list(image_synthesis),
            "capture_screenshot": bool(capture_screenshot),
            "find_solution": bool(find_solution),
            "save_pose_data": False,
            "save_scene_states": False,
            "character_resource": character_resource,
            "camera_mode": camera_mode,
            "image_width": int(image_width),
            "image_height": int(image_height),
        }
        resp = self.post({
            "id": str(time.time()),
            "action": "render_script",
            "stringParams": [json.dumps(params)] + list(script_lines),
        })
        return bool(resp.get("success", False)), resp.get("message")
