"""Paired Q6 exact-posterior MRF and exact analytic-product replay on Part A test homes (8000000+).

Evaluates the exact 4,096-state posterior of the frozen trained ExactPairwiseMRF models
(ungated and selective) directly inside the same shared-route-library no-ask planner
used in Part A, paired head-to-head against:
  - clean_flow (SRF, 1024 draws + frozen smoothing)
  - clean_flow_shuffled (column-permuted SRF draws + frozen smoothing)
  - clean_flow_analytic_product (exact analytic product of SRF's 1024-draw marginals, zero residual MI)
  - exact_mrf_selective_sampled (1024 draws + frozen smoothing)
  - exact_mrf_selective_posterior (exact 4,096-state posterior, empirical_weight=1, product_weight=0)
  - exact_mrf_ungated_sampled (1024 draws + frozen smoothing)
  - exact_mrf_ungated_posterior (exact 4,096-state posterior, empirical_weight=1, product_weight=0)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".deps/discrete_flow"))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import b2_blind_training as training
import b2_stage2_source as source_io
from b2_mrf_training import MRF_METHODS, sample_forecast
from latentworld.active_search import permute_marginals_exact
from latentworld.b2_blind_interactive import cost_maps
from latentworld.b2_composite_replay import common_site_audit, no_ask_replay
from latentworld.b2_exact_mrf_and_q12 import ExactPairwiseMRF, state_digits
from latentworld.blind_routine_flow import public_batch_blind, public_house
from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house
from latentworld.complex_flow import sample_pairs_k
from latentworld.voi_query_planner import Belief, forecast_scores, independent_belief
from run_b2_blind_voi_confirmatory import smooth_params

TEST_OFFSET = 8000000
ALL_4096_SLOTS = state_digits(torch.arange(4096, dtype=torch.long), 6, 4).numpy()  # [4096, 6]


def exact_posterior_belief(logp, support, num_receptacles=24):
    """Wrap exact 4,096-state MRF distribution into Belief with zero fallback smoothing."""
    q = support.shape[0]
    states = support[np.arange(q)[None, :], ALL_4096_SLOTS].astype(np.int64)
    w = np.exp(np.asarray(logp, dtype=np.float64))
    w = w / w.sum()
    trained = np.zeros((q, num_receptacles), dtype=bool)
    trained[np.arange(q)[:, None], support] = True
    legal = trained.copy()
    prod = np.zeros((q, num_receptacles), dtype=np.float64)
    for j in range(q):
        prod[j] = np.bincount(states[:, j], weights=w, minlength=num_receptacles)
    return Belief(states=states, weights=w, empirical_weight=1.0,
                  product=prod, trained_sites=trained, product_weight=0.0, legal_sites=legal)


def load_frozen_mrfs(mrf_run, cfg, seed, device):
    mrfs = {}
    for method in MRF_METHODS:
        ckpt = Path(mrf_run) / "checkpoints" / method / str(seed) / "last.pt"
        rec = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = ExactPairwiseMRF(cfg["width"], cfg["steps"], k=cfg["candidates_per_object"],
                                 selective=(method == "exact_mrf_selective")).to(device)
        model.load_state_dict(rec["best_model"])
        model.eval()
        mrfs[method] = model
    return mrfs


@torch.inference_mode()
def predict_house_q6(prefix, cache, clean_flow, mrfs, source, seed, device):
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
        ids = np.asarray(public["queries"][t], dtype=np.int64)
        support = public["support"][ids]
        truth = np.asarray(private["target"][t], dtype=np.int64)[ids]
        coupled = np.asarray(private["coupled"], dtype=bool)[ids]
        batch = public_batch_blind([ref], cfg["steps"])
        obj, rec = nodes["objects"][t:t + 1].to(device), nodes["furniture"][t:t + 1].to(device)
        enc = clean_flow.encode(obj, rec, *(batch[k].to(device) for k in ("seq_events", "seq_valid", "support")))
        cond = clean_flow.condition(enc, torch.as_tensor(ids, device=device)[None, :])
        entropy = int(training._stream(seed, ref, 910).integers(2**63 - 1))
        gen = torch.Generator(device=device).manual_seed(entropy)
        srf_slots = sample_pairs_k(clean_flow, cond, n, "flow", generator=gen)[0].astype(np.uint8)
        mrf_out = {}
        for method, model in mrfs.items():
            fc = sample_forecast(model, ref, ids, cfg, cache, device, seed, count=n)
            mrf_out[method] = dict(slots=fc["slots"].astype(np.uint8), logp=fc["logp"].astype(np.float64))
        episodes.append(dict(house=house, seed=seed, step=t + 1, family=private["family"],
                             redraw=t + 1 in cfg["times"], query=ids, support=support,
                             truth=truth, coupled=coupled, srf_slots=srf_slots, mrf_out=mrf_out))
    return maps, episodes


def replay_house_worker(args):
    torch.set_num_threads(1)
    maps, episodes, smoothing = args
    rows = []
    for ep in episodes:
        support = ep["support"]
        truth = ep["truth"]
        query = ep["query"]
        q = len(query)
        legal = np.zeros((q, 24), dtype=bool)
        legal[np.arange(q)[:, None], support] = True

        srf_slots = ep["srf_slots"]
        rng = np.random.default_rng([ep["seed"], ep["house"], ep["step"] - 1, 88001])
        shuf_slots = permute_marginals_exact(srf_slots, rng)

        b_srf = training.b2_belief(srf_slots, support, 24, **smooth_params(smoothing["clean_flow"]))
        b_shuf = training.b2_belief(shuf_slots, support, 24, **smooth_params(smoothing["clean_flow"]))

        # Exact analytic product matching SRF's deployed marginals (zero finite-sample MI).
        srf_marg_sites = b_srf.marginals()
        srf_marg_slots = srf_marg_sites[np.arange(q)[:, None], support]
        b_prod = independent_belief(srf_marg_slots, support, np.ones_like(support, bool),
                                    24, floor=0.0, legal_sites=legal)

        beliefs = {
            "clean_flow": b_srf,
            "clean_flow_shuffled": b_shuf,
            "clean_flow_analytic_product": b_prod,
        }
        for method in MRF_METHODS:
            fc = ep["mrf_out"][method]
            beliefs[f"{method}_sampled"] = training.b2_belief(
                fc["slots"], support, 24, **smooth_params(smoothing[method]))
            beliefs[f"{method}_posterior"] = exact_posterior_belief(fc["logp"], support, 24)

        methods_out = {}
        for name, belief in beliefs.items():
            fc_scores = forecast_scores(belief, truth)
            modes = {mode: no_ask_replay(belief, truth, maps[mode])
                     for mode in ("unit_check", "room_travel")}
            methods_out[name] = dict(forecast=fc_scores, modes=modes)

        first_site = methods_out["clean_flow"]["modes"]["room_travel"]["first_site"]
        audit = common_site_audit(beliefs, truth, query, np.zeros(q, dtype=int), first_site)
        rows.append(dict(house=ep["house"], seed=ep["seed"], step=ep["step"],
                         family=ep["family"], redraw=ep["redraw"],
                         methods=methods_out, audit=audit))
    return rows


def stratified_bootstrap(house_values, families, reps=10000, seed=20261206):
    """Stratified household-level bootstrap CI and two-sided centered p-value."""
    vals = np.asarray(house_values, dtype=np.float64)
    fams = np.asarray(families)
    uniq = sorted(set(fams.tolist()))
    groups = [vals[fams == f] for f in uniq]
    obs = float(vals.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(reps, dtype=np.float64)
    for r in range(reps):
        s = 0.0
        for g in groups:
            s += g[rng.integers(0, len(g), size=len(g))].sum()
        boots[r] = s / len(vals)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    centered = boots - obs
    p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1) / (reps + 1))
    return dict(mean=obs, ci_low=float(lo), ci_high=float(hi), p_two_sided=p_val, n_houses=len(vals))


def summarize(all_rows):
    methods = sorted(all_rows[0]["methods"].keys())
    houses = sorted({r["house"] for r in all_rows})
    house_fam = {r["house"]: r["family"] for r in all_rows}
    families = [house_fam[h] for h in houses]

    by_house = {h: [] for h in houses}
    for r in all_rows:
        by_house[r["house"]].append(r)

    method_means = {}
    method_cis = {}
    per_household = {str(h): {"family": house_fam[h], "methods": {}} for h in houses}
    for m in methods:
        stats = {}
        cis = {}
        for key, fn in [
            ("joint_nll", lambda r, m=m: r["methods"][m]["forecast"]["joint_nll"]),
            ("joint_brier", lambda r, m=m: r["methods"][m]["forecast"]["joint_brier"]),
            ("unit_checks", lambda r, m=m: r["methods"][m]["modes"]["unit_check"]["visits"]),
            ("room_walk", lambda r, m=m: r["methods"][m]["modes"]["room_travel"]["travel_meters"]),
            ("room_visits", lambda r, m=m: r["methods"][m]["modes"]["room_travel"]["visits"]),
            ("room_total_cost", lambda r, m=m: r["methods"][m]["modes"]["room_travel"]["total_cost"]),
            ("peer_log_gain", lambda r, m=m: float(np.mean(r["audit"]["methods"][m]["log_gain"]))),
            ("peer_tv", lambda r, m=m: float(np.mean(r["audit"]["methods"][m]["tv"]))),
        ]:
            h_vals = [float(np.mean([fn(r) for r in by_house[h]])) for h in houses]
            stats[key] = float(np.mean(h_vals))
            if key in ("room_total_cost", "room_walk", "room_visits", "unit_checks"):
                b = stratified_bootstrap(h_vals, families)
                cis[key] = [b["ci_low"], b["ci_high"]]
            for h, v in zip(houses, h_vals):
                per_household[str(h)]["methods"].setdefault(m, {})[key] = v
        method_means[m] = stats
        method_cis[m] = cis

    pairs = [
        ("exact_mrf_selective_sampled_minus_posterior", "exact_mrf_selective_sampled", "exact_mrf_selective_posterior"),
        ("exact_mrf_ungated_sampled_minus_posterior", "exact_mrf_ungated_sampled", "exact_mrf_ungated_posterior"),
        ("exact_mrf_ungated_posterior_minus_clean_flow", "exact_mrf_ungated_posterior", "clean_flow"),
        ("exact_mrf_selective_posterior_minus_clean_flow", "exact_mrf_selective_posterior", "clean_flow"),
        ("exact_mrf_ungated_posterior_minus_selective_posterior", "exact_mrf_ungated_posterior", "exact_mrf_selective_posterior"),
        ("clean_flow_analytic_product_minus_clean_flow", "clean_flow_analytic_product", "clean_flow"),
        ("clean_flow_shuffled_minus_clean_flow", "clean_flow_shuffled", "clean_flow"),
        ("clean_flow_analytic_product_minus_shuffled", "clean_flow_analytic_product", "clean_flow_shuffled"),
    ]
    paired = {}
    for label, a, b in pairs:
        paired[label] = {}
        for metric, fn in [
            ("room_total_cost", lambda r, m: r["methods"][m]["modes"]["room_travel"]["total_cost"]),
            ("room_walk", lambda r, m: r["methods"][m]["modes"]["room_travel"]["travel_meters"]),
            ("unit_checks", lambda r, m: r["methods"][m]["modes"]["unit_check"]["visits"]),
        ]:
            diffs = [float(np.mean([fn(r, a) - fn(r, b) for r in by_house[h]])) for h in houses]
            paired[label][metric] = stratified_bootstrap(diffs, families)

    return dict(n_episodes=len(all_rows), n_houses=len(houses),
                methods=method_means, method_ci95=method_cis,
                paired_contrasts=paired, per_household=per_household)


def format_report(summary):
    lines = [
        "# Exact-Posterior MRF & Analytic-Product Paired Q6 Replay (Part A Homes 8000000+)",
        "",
        f"- Episodes: {summary['n_episodes']} ({summary['n_houses']} paired households × 3 seeds × 6 steps)",
        "- Planner: identical shared-route-library no-ask planner (`voi_query_planner.run_episode`, `B_ask=0`)",
        "",
        "## Per-Method Means",
        "",
        "| Method | Deployed NLL ↓ | Deployed Brier ↓ | Unit Checks ↓ | Topo Walk (m) ↓ | Room Visits ↓ | Total Cost (eq-m) ↓ | Peer Log Gain ↑ | Peer TV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, s in summary["methods"].items():
        ci = summary["method_ci95"][m]["room_total_cost"]
        lines.append(
            f"| {m} | {s['joint_nll']:.3f} | {s['joint_brier']:.4f} | {s['unit_checks']:.3f} | "
            f"{s['room_walk']:.3f} | {s['room_visits']:.3f} | {s['room_total_cost']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"{s['peer_log_gain']:+.4f} | {s['peer_tv']:.4f} |"
        )
    lines += [
        "",
        "## Paired Contrasts (10,000-rep Stratified Household Bootstrap, positive = second method lower cost)",
        "",
        "| Contrast (A − B) | Room Total Cost Δ (eq-m) | 95% CI | p | Unit Checks Δ |",
        "|---|---:|---|---:|---:|",
    ]
    for label, d in summary["paired_contrasts"].items():
        c = d["room_total_cost"]
        u = d["unit_checks"]
        lines.append(
            f"| {label} | {c['mean']:+.3f} | [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | "
            f"{c['p_two_sided']:.4f} | {u['mean']:+.3f} [{u['ci_low']:+.3f}, {u['ci_high']:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", type=Path, default=ROOT / "runs/b2_confirmatory_20261205")
    ap.add_argument("--mrf-run", type=Path, default=ROOT / "runs/b2_mrf_q12_20261205")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/2026-12-06_v2_exact_posterior_mrf")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = source_io.verify_source(args.source_run, smoke=False)
    cfg = source.cfg
    mrf_locks = read_json(args.mrf_run / "mrf_validation_locks.json")
    test_cfg = {**cfg, "offsets": {**cfg["offsets"], "test": TEST_OFFSET}}
    test_prefixes = households(args.mrf_run / "dataset", "test", test_cfg)
    print(f"Loaded {len(test_prefixes)} Part A test homes on {device}; seeds={cfg['seeds']}", flush=True)

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        for seed in cfg["seeds"]:
            models = source_io.load_models(source, seed, device)
            clean_flow = models["clean_flow"]
            mrfs = load_frozen_mrfs(args.mrf_run, cfg, seed, device)
            smoothing = {**source.locks[seed]["smoothing"], **mrf_locks["smoothing"][str(seed)]}
            futures = []
            for idx, prefix in enumerate(test_prefixes):
                maps, episodes = predict_house_q6(
                    prefix, args.mrf_run / "node_cache", clean_flow, mrfs, source, seed, device)
                futures.append(pool.submit(replay_house_worker, (maps, episodes, smoothing)))
                if (idx + 1) % 48 == 0:
                    print(f"  seed={seed}: submitted {idx + 1}/{len(test_prefixes)} homes", flush=True)
            for fut in futures:
                all_rows.extend(fut.result())
            print(f"  seed={seed}: completed ({len(all_rows)} episodes total)", flush=True)

    summary = summarize(all_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "exact_posterior_mrf_summary.json", summary)
    report = format_report(summary)
    (args.out_dir / "exact_posterior_mrf_report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
