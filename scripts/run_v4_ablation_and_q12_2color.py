"""V4 Targeted Experiments:
1. Strictly controlled Blind B2 Pre-Gate Ablation (g0=1 vs learned g0, identical paired K^2-token
   masked discrete flow, identical clean_pair_objective, 3 seeds, 192 Part A homes 8000000+).
2. Public-Support 2-Coloring Block-Product Baseline on Q=12 composite search (100% public support
   graph 2-coloring, zero oracle partition labels, paired on the exact same 192 Part A homes).
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".deps/discrete_flow"))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

import b2_blind_training as training
import b2_stage2_source as source_io
from b2_mrf_forecasts import compose_queries
from latentworld.b2_blind_interactive import cost_maps
from latentworld.b2_composite_replay import BlockProduct, common_site_audit, no_ask_replay
from latentworld.blind_routine_flow import (
    CleanSelectiveForecaster,
    _blind_effective_overlap,
    _center_relations_k,
    _direct_edge_features,
    clean_pair_objective,
    public_batch_blind,
    public_house,
)
from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house
from latentworld.complex_flow import sample_pairs_k
from latentworld.voi_query_planner import forecast_scores
from run_b2_blind_voi_confirmatory import smooth_params

TEST_OFFSET = 8000000


class CleanNoPreGateForecaster(CleanSelectiveForecaster):
    """Identical to CleanSelectiveForecaster except pre-gate g0 is fixed to 1 on observed pairs."""

    def _relations_and_edge_gate(self, keys, frame, inspected):
        q = keys.shape[1]
        off_diag = ~torch.eye(q, dtype=torch.bool, device=keys.device)
        overlap = inspected @ inspected.transpose(1, 2)
        hazard = self.logit_hazard.sigmoid().clamp(0.01, 0.95)
        n_eff = _blind_effective_overlap(inspected, hazard)
        raw, raw_mag, c_abs, c_disp, observed, multi = _direct_edge_features(
            self.pair_score, keys, frame, inspected, overlap, n_eff
        )
        log_count = n_eff.log1p()
        # Ablation: disable learned pre-gate g0 (set g0 = 1 on observed off-diagonal pairs).
        g0 = observed.to(raw.dtype) * off_diag
        belief = g0[..., None, None] * (raw / (F.softplus(self.hop2_temp) + 0.25)).tanh()
        hop2 = torch.zeros_like(raw)
        if q > 2:
            hop2 = _center_relations_k(torch.einsum("nikam,nkjmc->nijac", belief, belief) / (q - 2))
        hop2_mag = hop2.abs().mean((-1, -2))
        weight = self.hop2_gate(torch.stack((log_count, raw_mag * g0, hop2_mag, c_disp), -1))
        propagated = _center_relations_k(g0[..., None, None] * raw + weight.unsqueeze(-1) * hop2)
        features = torch.stack((raw_mag, hop2_mag, c_abs, c_disp, log_count, g0), -1)
        gate = self.edge_gate_net(features).squeeze(-1).sigmoid()
        return propagated, 0.5 * (gate + gate.transpose(1, 2)) * off_diag


def two_color_support(support):
    """Attempt exact bipartite 2-coloring of candidate-overlap graph from public support only.

    Returns (connected_bipartite: bool, ix0: np.ndarray, ix1: np.ndarray) where ix0, ix1 partition
    range(len(support)) into two equal-sized 6-object groups when connected and bipartite.
    """
    q = len(support)
    adj = [[] for _ in range(q)]
    sets = [set(row.tolist()) for row in support]
    for i in range(q):
        for j in range(i + 1, q):
            if sets[i] & sets[j]:
                adj[i].append(j)
                adj[j].append(i)
    color = [-1] * q
    components = 0
    for start in range(q):
        if color[start] != -1:
            continue
        components += 1
        color[start] = 0
        dq = deque([start])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    dq.append(v)
                elif color[v] == color[u]:
                    return False, None, None
    if components != 1:
        return False, None, None
    ix0 = np.array([i for i, c in enumerate(color) if c == 0], dtype=np.int64)
    ix1 = np.array([i for i, c in enumerate(color) if c == 1], dtype=np.int64)
    if len(ix0) != q // 2 or len(ix1) != q // 2:
        return False, None, None
    return True, ix0, ix1


def train_no_pregate(seed, cfg, train_files, val_refs, run_dir, device, node_cache):
    ckpt_path = run_dir / "checkpoints" / "clean_flow_no_pregate" / str(seed) / "last.pt"
    torch.manual_seed(seed)
    model = CleanNoPreGateForecaster(cfg["width"], cfg["steps"], k=cfg["candidates_per_object"]).to(device)
    if ckpt_path.exists():
        rec = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(rec["best_model"])
        model.eval()
        return model, rec["smoothing"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    best, best_brier = None, float("inf")
    t0 = time.time()
    for step in range(1, cfg["updates"] + 1):
        model.train()
        refs = training._training_refs(train_files, cfg, seed, step)
        cond = training._condition(model, refs, cfg, node_cache, device)
        truth = torch.from_numpy(np.stack([training._answer(r) for r in refs])).to(device)
        loss = clean_pair_objective(model, cond, truth, "flow")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % cfg["validate_every"] == 0 or step == cfg["updates"]:
            brier = training._validation_brier(model, "clean_flow", val_refs, cfg, seed, device, node_cache)
            print(f"  no_pregate seed={seed} step={step}/{cfg['updates']} val_brier={brier:.5f} ({time.time()-t0:.1f}s)", flush=True)
            if brier < best_brier:
                best_brier = brier
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()

    # Tune (epsilon, beta) on validation NLL identically to clean_flow
    val_draws = []
    for ref in val_refs:
        prefix, t = ref
        public = public_house(prefix)
        ids = np.asarray(public["queries"][t], dtype=np.int64)
        sup = np.asarray(public["support"], dtype=np.int64)[ids]
        truth_sites = np.asarray(private_house(prefix)["target"][t], dtype=np.int64)[ids]
        cond = training._condition(model, [ref], cfg, node_cache, device)
        gen = torch.Generator(device=device).manual_seed(int(training._stream(seed, ref, 910).integers(2**63 - 1)))
        slots = sample_pairs_k(model, cond, cfg["evaluation_samples"], "flow", generator=gen)[0].astype(np.uint8)
        val_draws.append((slots, sup, truth_sites))

    best_sm, best_nll = None, float("inf")
    for eps in training.EPSILONS:
        for beta in training.BETAS:
            nlls = [forecast_scores(training.b2_belief(sl, sup, 24, epsilon=eps, beta=beta), tr)["joint_nll"]
                    for sl, sup, tr in val_draws]
            m_nll = float(np.mean(nlls))
            if m_nll < best_nll:
                best_nll = m_nll
                best_sm = dict(epsilon=float(eps), beta=float(beta))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(best_model=best, val_brier=best_brier, smoothing=best_sm, val_nll=best_nll), ckpt_path)
    print(f"  no_pregate seed={seed} locked smoothing={best_sm} val_nll={best_nll:.4f}", flush=True)
    return model, best_sm


@torch.inference_mode()
def predict_house_v4(prefix, cache, clean_flow, no_pregate, source, seed, device):
    cfg = source.cfg
    house = int(prefix.parent.name)
    public = public_house(prefix)
    private = private_house(prefix)
    maps = cost_maps(read_json(prefix.with_suffix(".public.json.gz")))
    nodes = training._node_features(Path(cache), prefix)
    n = cfg["evaluation_samples"]
    episodes = []
    for _, t in evaluations([prefix], cfg):
        ref = (prefix, t)
        queries = compose_queries(cfg, house, t + 1, public["queries"][t])
        batch = public_batch_blind([ref], cfg["steps"])
        obj, rec = nodes["objects"][t:t + 1].to(device), nodes["furniture"][t:t + 1].to(device)
        enc_args = (obj, rec, batch["seq_events"].to(device), batch["seq_valid"].to(device), batch["support"].to(device))
        enc_cf = clean_flow.encode(*enc_args)
        enc_np = no_pregate.encode(*enc_args)

        # Q6 Panel A: clean_flow vs clean_flow_no_pregate
        ids_a = queries["a"]
        sup_a = public["support"][ids_a]
        tr_a = np.asarray(private["target"][t], dtype=np.int64)[ids_a]
        cpl_a = np.asarray(private["coupled"], dtype=bool)[ids_a]

        def draw_and_score(model, enc, ids, offset=0):
            cond = model.condition(enc, torch.as_tensor(ids, device=device)[None, :])
            ent = int(training._stream(seed, ref, 910 + offset).integers(2**63 - 1))
            gen = torch.Generator(device=device).manual_seed(ent)
            slots = sample_pairs_k(model, cond, n, "flow", generator=gen)[0].astype(np.uint8)
            score = cond[3][0].abs().mean((-1, -2)).cpu().numpy()
            return slots, score

        cf_a_slots, cf_a_score = draw_and_score(clean_flow, enc_cf, ids_a, 0)
        np_a_slots, np_a_score = draw_and_score(no_pregate, enc_np, ids_a, 0)

        # Q12 Public-Support 2-Coloring Block-Product
        ids_12 = queries["q12"]
        sup_12 = public["support"][ids_12]
        tr_12 = np.asarray(private["target"][t], dtype=np.int64)[ids_12]
        ok_2c, ix0, ix1 = two_color_support(sup_12)
        if ok_2c:
            g0_slots, _ = draw_and_score(clean_flow, enc_cf, ids_12[ix0], 300000)
            g1_slots, _ = draw_and_score(clean_flow, enc_cf, ids_12[ix1], 400000)
            q12_2c = dict(ok=True, ix0=ix0, ix1=ix1, g0_slots=g0_slots, g1_slots=g1_slots)
        else:
            fb_slots, _ = draw_and_score(clean_flow, enc_cf, ids_12, 200000)
            q12_2c = dict(ok=False, fb_slots=fb_slots)
        cf_12_slots, _ = draw_and_score(clean_flow, enc_cf, ids_12, 200000)

        episodes.append(dict(
            house=house, seed=seed, step=t + 1, family=private["family"],
            ids_a=ids_a, sup_a=sup_a, tr_a=tr_a, cpl_a=cpl_a,
            cf_a_slots=cf_a_slots, cf_a_score=cf_a_score,
            np_a_slots=np_a_slots, np_a_score=np_a_score,
            ids_12=ids_12, sup_12=sup_12, tr_12=tr_12,
            cf_12_slots=cf_12_slots, q12_2c=q12_2c,
        ))
    return maps, episodes


def auroc_binary(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return np.nan
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def replay_worker_v4(args):
    torch.set_num_threads(1)
    maps, episodes, sm_cf, sm_np = args
    rows = []
    for ep in episodes:
        # Q6 ablation replay
        b_cf = training.b2_belief(ep["cf_a_slots"], ep["sup_a"], 24, **smooth_params(sm_cf))
        b_np = training.b2_belief(ep["np_a_slots"], ep["sup_a"], 24, **smooth_params(sm_np))
        beliefs_q6 = {"clean_flow": b_cf, "clean_flow_no_pregate": b_np}
        q6_out = {}
        for name, b in beliefs_q6.items():
            q6_out[name] = dict(
                forecast=forecast_scores(b, ep["tr_a"]),
                unit_check=no_ask_replay(b, ep["tr_a"], maps["unit_check"]),
                room_travel=no_ask_replay(b, ep["tr_a"], maps["room_travel"]),
            )
        first_site = q6_out["clean_flow"]["room_travel"]["first_site"]
        audit = common_site_audit(beliefs_q6, ep["tr_a"], ep["ids_a"], np.zeros(6, dtype=int), first_site)
        owner = audit["owner_indices"][0]
        peers = audit["peer_indices"]
        cpl = ep["cpl_a"]
        pair_types = [("C->C" if cpl[owner] and cpl[p] else "C->I" if cpl[owner] else "I->C" if cpl[p] else "I->I")
                      for p in peers]
        iu, ju = np.triu_indices(6, 1)
        edge_lbl = cpl[iu] & cpl[ju]
        auroc_cf = auroc_binary(ep["cf_a_score"][iu, ju], edge_lbl) if ep["family"] == "mixed" else np.nan
        auroc_np = auroc_binary(ep["np_a_score"][iu, ju], edge_lbl) if ep["family"] == "mixed" else np.nan

        # Q12 2-coloring replay
        b_cf12 = training.b2_belief(ep["cf_12_slots"], ep["sup_12"], 24, **smooth_params(sm_cf))
        q12_cf = no_ask_replay(b_cf12, ep["tr_12"], maps["room_travel"])
        q12_2c = ep["q12_2c"]
        if q12_2c["ok"]:
            b0 = training.b2_belief(q12_2c["g0_slots"], ep["sup_12"][q12_2c["ix0"]], 24, **smooth_params(sm_cf))
            b1 = training.b2_belief(q12_2c["g1_slots"], ep["sup_12"][q12_2c["ix1"]], 24, **smooth_params(sm_cf))
            b_2c = BlockProduct(b0, b1, indices=(q12_2c["ix0"], q12_2c["ix1"]))
        else:
            b_2c = training.b2_belief(q12_2c["fb_slots"], ep["sup_12"], 24, **smooth_params(sm_cf))
        q12_2c_res = no_ask_replay(b_2c, ep["tr_12"], maps["room_travel"])

        rows.append(dict(
            house=ep["house"], seed=ep["seed"], step=ep["step"], family=ep["family"],
            q6=q6_out, audit=audit, pair_types=pair_types,
            mixed_auroc_cf=auroc_cf, mixed_auroc_np=auroc_np,
            q12_2c_connected=bool(q12_2c["ok"]),
            q12_cf_cost=float(q12_cf["total_cost"]),
            q12_2c_cost=float(q12_2c_res["total_cost"]),
            q12_2c_walk=float(q12_2c_res["travel_meters"]),
            q12_2c_visits=float(q12_2c_res["visits"]),
        ))
    return rows


def stratified_bootstrap(house_values, families, reps=10000, seed=20261206):
    vals = np.asarray(house_values, dtype=np.float64)
    fams = np.asarray(families)
    groups = [vals[fams == f] for f in sorted(set(fams.tolist()))]
    obs = float(vals.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(reps, dtype=np.float64)
    for r in range(reps):
        boots[r] = sum(g[rng.integers(0, len(g), size=len(g))].sum() for g in groups) / len(vals)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_val = float((np.sum(np.abs(boots - obs) >= abs(obs)) + 1) / (reps + 1))
    return dict(mean=obs, ci_low=float(lo), ci_high=float(hi), p_two_sided=p_val, n_houses=len(vals))


def summarize_v4(rows):
    houses = sorted({r["house"] for r in rows})
    house_fam = {r["house"]: r["family"] for r in rows}
    fams = [house_fam[h] for h in houses]
    by_h = {h: [] for h in houses}
    for r in rows:
        by_h[r["house"]].append(r)

    def boot_h(fn, sub_houses=None):
        hs = houses if sub_houses is None else sub_houses
        fs = [house_fam[h] for h in hs]
        vals = [float(np.mean([fn(r) for r in by_h[h]])) for h in hs]
        return stratified_bootstrap(vals, fs)

    mixed_hs = [h for h in houses if house_fam[h] == "mixed"]

    ablation = dict(
        clean_flow_room_cost=boot_h(lambda r: r["q6"]["clean_flow"]["room_travel"]["total_cost"]),
        no_pregate_room_cost=boot_h(lambda r: r["q6"]["clean_flow_no_pregate"]["room_travel"]["total_cost"]),
        no_pregate_minus_clean_room_cost=boot_h(
            lambda r: r["q6"]["clean_flow_no_pregate"]["room_travel"]["total_cost"] - r["q6"]["clean_flow"]["room_travel"]["total_cost"]
        ),
        clean_flow_unit_checks=boot_h(lambda r: r["q6"]["clean_flow"]["unit_check"]["visits"]),
        no_pregate_unit_checks=boot_h(lambda r: r["q6"]["clean_flow_no_pregate"]["unit_check"]["visits"]),
        no_pregate_minus_clean_unit_checks=boot_h(
            lambda r: r["q6"]["clean_flow_no_pregate"]["unit_check"]["visits"] - r["q6"]["clean_flow"]["unit_check"]["visits"]
        ),
        mixed_room_cost_diff=boot_h(
            lambda r: r["q6"]["clean_flow_no_pregate"]["room_travel"]["total_cost"] - r["q6"]["clean_flow"]["room_travel"]["total_cost"],
            sub_houses=mixed_hs,
        ),
        mixed_auroc_clean=boot_h(lambda r: r["mixed_auroc_cf"], sub_houses=mixed_hs),
        mixed_auroc_no_pregate=boot_h(lambda r: r["mixed_auroc_np"], sub_houses=mixed_hs),
        mixed_auroc_diff=boot_h(lambda r: r["mixed_auroc_cf"] - r["mixed_auroc_np"], sub_houses=mixed_hs),
        clean_peer_log_gain=boot_h(lambda r: float(np.mean(r["audit"]["methods"]["clean_flow"]["log_gain"]))),
        no_pregate_peer_log_gain=boot_h(lambda r: float(np.mean(r["audit"]["methods"]["clean_flow_no_pregate"]["log_gain"]))),
        mixed_peer_log_gain_clean=boot_h(lambda r: float(np.mean(r["audit"]["methods"]["clean_flow"]["log_gain"])), sub_houses=mixed_hs),
        mixed_peer_log_gain_no_pregate=boot_h(lambda r: float(np.mean(r["audit"]["methods"]["clean_flow_no_pregate"]["log_gain"])), sub_houses=mixed_hs),
        mixed_peer_log_gain_diff=boot_h(
            lambda r: float(np.mean(r["audit"]["methods"]["clean_flow"]["log_gain"])) - float(np.mean(r["audit"]["methods"]["clean_flow_no_pregate"]["log_gain"])),
            sub_houses=mixed_hs,
        ),
    )

    q12_2c = dict(
        connected_rate=float(np.mean([r["q12_2c_connected"] for r in rows])),
        connected_tasks=int(sum(r["q12_2c_connected"] for r in rows if r["seed"] == rows[0]["seed"])),
        total_tasks=int(sum(1 for r in rows if r["seed"] == rows[0]["seed"])),
        q12_clean_flow_cost=boot_h(lambda r: r["q12_cf_cost"]),
        q12_public_2color_cost=boot_h(lambda r: r["q12_2c_cost"]),
        q12_public_2color_walk=boot_h(lambda r: r["q12_2c_walk"]),
        q12_public_2color_visits=boot_h(lambda r: r["q12_2c_visits"]),
        clean_minus_2color_cost=boot_h(lambda r: r["q12_cf_cost"] - r["q12_2c_cost"]),
    )
    return dict(n_episodes=len(rows), n_houses=len(houses), blind_pregate_ablation=ablation, q12_public_2color=q12_2c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", type=Path, default=ROOT / "runs/b2_confirmatory_20261205")
    ap.add_argument("--mrf-run", type=Path, default=ROOT / "runs/b2_mrf_q12_20261205")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/v4_ablation_20261206")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/2026-12-06_v4_ablation_and_2color")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = source_io.verify_source(args.source_run, smoke=False)
    cfg = source.cfg
    train_files = households(args.source_run / "dataset", "train", cfg)
    val_refs = evaluations(source.validation_prefixes, cfg)
    test_cfg = {**cfg, "offsets": {**cfg["offsets"], "test": TEST_OFFSET}}
    test_prefixes = households(args.mrf_run / "dataset", "test", test_cfg)

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        for seed in cfg["seeds"]:
            print(f"=== Seed {seed}: training/loading CleanNoPreGateForecaster ===", flush=True)
            no_pregate, sm_np = train_no_pregate(seed, cfg, train_files, val_refs, args.run_dir, device, args.source_run / "node_cache")
            clean_flow = source_io.load_models(source, seed, device)["clean_flow"]
            sm_cf = source.locks[seed]["smoothing"]["clean_flow"]
            futures = []
            for idx, prefix in enumerate(test_prefixes):
                maps, eps = predict_house_v4(prefix, args.mrf_run / "node_cache", clean_flow, no_pregate, source, seed, device)
                futures.append(pool.submit(replay_worker_v4, (maps, eps, sm_cf, sm_np)))
            for fut in futures:
                all_rows.extend(fut.result())
            print(f"=== Seed {seed}: finished ({len(all_rows)} episodes) ===", flush=True)

    summary = summarize_v4(all_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "v4_ablation_and_2color_summary.json", summary)
    ab = summary["blind_pregate_ablation"]
    q2 = summary["q12_public_2color"]
    md = [
        "# V4 Targeted Experiments: Blind Pre-Gate Ablation & Q=12 Public 2-Coloring Baseline",
        "",
        "## 1. Blind B2 Pre-Gate Ablation (192 Part A Homes 8000000+, 3 Seeds, 3,456 Episodes)",
        f"- Clean Flow (with pre-gate g0): Room Total = **{ab['clean_flow_room_cost']['mean']:.3f}** [{ab['clean_flow_room_cost']['ci_low']:.3f}, {ab['clean_flow_room_cost']['ci_high']:.3f}] eq-m, Unit Checks = {ab['clean_flow_unit_checks']['mean']:.3f}",
        f"- Clean Flow w/o Pre-Gate (g0=1): Room Total = **{ab['no_pregate_room_cost']['mean']:.3f}** [{ab['no_pregate_room_cost']['ci_low']:.3f}, {ab['no_pregate_room_cost']['ci_high']:.3f}] eq-m, Unit Checks = {ab['no_pregate_unit_checks']['mean']:.3f}",
        f"- Paired Δ (No-PreGate − Clean): **{ab['no_pregate_minus_clean_room_cost']['mean']:+.3f}** [{ab['no_pregate_minus_clean_room_cost']['ci_low']:+.3f}, {ab['no_pregate_minus_clean_room_cost']['ci_high']:+.3f}] eq-m (p={ab['no_pregate_minus_clean_room_cost']['p_two_sided']:.4f}); Unit Checks Δ = {ab['no_pregate_minus_clean_unit_checks']['mean']:+.3f}",
        f"- Mixed Homes (64 homes): Room Δ = **{ab['mixed_room_cost_diff']['mean']:+.3f}** [{ab['mixed_room_cost_diff']['ci_low']:+.3f}, {ab['mixed_room_cost_diff']['ci_high']:+.3f}] eq-m; Edge AUROC = **{ab['mixed_auroc_clean']['mean']:.3f}** vs **{ab['mixed_auroc_no_pregate']['mean']:.3f}** (Δ={ab['mixed_auroc_diff']['mean']:+.3f} [{ab['mixed_auroc_diff']['ci_low']:+.3f}, {ab['mixed_auroc_diff']['ci_high']:+.3f}]); Peer Log Gain = {ab['mixed_peer_log_gain_clean']['mean']:+.4f} vs {ab['mixed_peer_log_gain_no_pregate']['mean']:+.4f}",
        "",
        "## 2. Q=12 Public-Support 2-Coloring Block-Product Baseline (192 Homes 8000000+, 3 Seeds)",
        f"- Connected bipartite recovery from public support alone: **{q2['connected_tasks']}/{q2['total_tasks']} ({100*q2['connected_rate']:.2f}%)**",
        f"- SRF Zero-Shot Q=12: **{q2['q12_clean_flow_cost']['mean']:.3f}** [{q2['q12_clean_flow_cost']['ci_low']:.3f}, {q2['q12_clean_flow_cost']['ci_high']:.3f}] eq-m",
        f"- Public 2-Coloring Block-Product: **{q2['q12_public_2color_cost']['mean']:.3f}** [{q2['q12_public_2color_cost']['ci_low']:.3f}, {q2['q12_public_2color_cost']['ci_high']:.3f}] eq-m (Walk {q2['q12_public_2color_walk']['mean']:.3f} m, Visits {q2['q12_public_2color_visits']['mean']:.3f})",
        f"- Paired Δ (SRF Q=12 − Public 2-Coloring): **{q2['clean_minus_2color_cost']['mean']:+.3f}** [{q2['clean_minus_2color_cost']['ci_low']:+.3f}, {q2['clean_minus_2color_cost']['ci_high']:+.3f}] eq-m",
    ]
    report = "\n".join(md) + "\n"
    (args.out_dir / "v4_ablation_and_2color_report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
