"""Deterministic audit script for V2 IEEE RA-L tables directly from sealed episode logs.

Produces results/2026-12-06_v2_paper_audit/v2_verified_tables.json with:
1. Corrected Table II (HOMER+ native_closed & docked, no_ask) with C == D + V exact check.
2. B2 c=1, p_nr=0 paired Always-Ask vs Calibrated MC-VoI vs Never-Ask (192 homes, 3,456 episodes).
"""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results/2026-12-06_v2_paper_audit/v2_verified_tables.json"


def stratified_bootstrap(house_values, families, reps=10000, seed=20261206):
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
    p_val = float((np.sum(np.abs(boots - obs) >= abs(obs)) + 1) / (reps + 1))
    return dict(mean=obs, ci_low=float(lo), ci_high=float(hi), p_two_sided=p_val, n_houses=len(vals))


def audit_homer_table2():
    path = ROOT / "runs/stage1_gonogo_20261205/episodes.jsonl.gz"
    buckets = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            buckets[(r["sensor"], r["method"])].append(r)

    out = {}
    for (sensor, method), rows in sorted(buckets.items()):
        n = len(rows)
        nll = float(np.mean([r["forecast"]["joint_nll"] for r in rows]))
        brier = float(np.mean([r["forecast"]["joint_brier"] for r in rows]))
        top1 = float(np.mean([r["forecast"]["single_top1"] for r in rows]))
        walk = float(np.mean([r["no_ask"]["travel_meters"] for r in rows]))
        visits = float(np.mean([r["no_ask"]["visits"] for r in rows]))
        cost = float(np.mean([r["no_ask"]["total_cost"] for r in rows]))
        oracle_m = float(np.mean([r["oracle_m"] for r in rows]))
        # Exact identity check: total_cost == travel_meters + visits (c_inspect=1, asks=0)
        max_err = max(abs(r["no_ask"]["total_cost"] - (r["no_ask"]["travel_meters"] + r["no_ask"]["visits"]))
                      for r in rows)
        assert max_err < 1e-9, f"Cost identity mismatch for {sensor}/{method}: {max_err}"
        out.setdefault(sensor, {})[method] = dict(
            n_records=n, joint_nll=nll, joint_brier=brier, single_top1=top1,
            travel_meters=walk, visits=visits, total_cost=cost,
            oracle_m=oracle_m, headroom_m=walk - oracle_m, max_cost_err=max_err,
        )
    return out


def audit_b2_always_ask_c1():
    s2_path = ROOT / "runs/b2_stage2_20261205/b2_stage2_episodes.jsonl.gz"
    s3_dir = ROOT / "runs/stage3_20261205/shards/test/b2"

    s2_map = {}
    house_fam = {}
    with gzip.open(s2_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (int(r["house"]), int(r["seed"]), int(r["step"]))
            house_fam[int(r["house"])] = r["family"]
            rt = r["methods"]["clean_flow"]["room_travel"]
            s2_map[key] = dict(
                never=float(rt["no_ask"]["total_cost"]),
                forced_c0=float(rt["hub"]["forced_cost"]),
                realized_saving=float(rt["hub"]["realized_saving"]),
                free_voi=float(rt["hub"]["free_voi"]),
            )

    s3_map = {}
    for shard in sorted(s3_dir.rglob("*.json.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            data = json.load(f)
        for r in data["rows"]:
            key = (int(r["house"]), int(r["seed"]), int(r["step"]))
            p1 = r["scales"]["1.0"]["prices"]["1"]
            s3_map[key] = dict(
                calibrated_c1=float(p1["voi"]["total_cost"]),
                asks_c1=float(p1["voi"]["asks"]),
                entropy_c1=float(p1["entropy"]["total_cost"]),
            )

    common = sorted(set(s2_map) & set(s3_map))
    assert len(common) == 3456, f"Expected 3456 paired records, got {len(common)}"

    by_house = defaultdict(list)
    for k in common:
        h = k[0]
        always_c1 = s2_map[k]["forced_c0"] + 1.0
        cal_c1 = s3_map[k]["calibrated_c1"]
        never = s2_map[k]["never"]
        by_house[h].append((never, always_c1, cal_c1, s3_map[k]["asks_c1"]))

    houses = sorted(by_house)
    fams = [house_fam[h] for h in houses]
    never_h = [float(np.mean([x[0] for x in by_house[h]])) for h in houses]
    always_h = [float(np.mean([x[1] for x in by_house[h]])) for h in houses]
    cal_h = [float(np.mean([x[2] for x in by_house[h]])) for h in houses]
    ask_rate_h = [float(np.mean([x[3] for x in by_house[h]])) for h in houses]
    diff_always_minus_cal = [a - c for a, c in zip(always_h, cal_h)]
    diff_never_minus_cal = [n - c for n, c in zip(never_h, cal_h)]
    diff_never_minus_always = [n - a for n, a in zip(never_h, always_h)]

    return dict(
        n_episodes=len(common),
        n_houses=len(houses),
        never_ask_mean=float(np.mean(never_h)),
        always_ask_c1_mean=float(np.mean(always_h)),
        calibrated_c1_mean=float(np.mean(cal_h)),
        calibrated_c1_ask_rate=float(np.mean(ask_rate_h)),
        always_minus_calibrated_c1=stratified_bootstrap(diff_always_minus_cal, fams),
        never_minus_calibrated_c1=stratified_bootstrap(diff_never_minus_cal, fams),
        never_minus_always_c1=stratified_bootstrap(diff_never_minus_always, fams),
    )


def audit_forced_hub_tau_neg1():
    """Verify tau=-1 (forced ask at hub) Entropy vs MC Joint-VoI walk on B2 (192 homes) & HOMER+ (30 household-days)."""
    out = {}
    for bench in ("b2", "homer"):
        s3_dir = ROOT / f"runs/stage3_20261205/shards/test/{bench}"
        by_cluster = defaultdict(list)
        cluster_strata = {}
        n_rows = 0
        for shard in sorted(s3_dir.rglob("*.json.gz")):
            with gzip.open(shard, "rt", encoding="utf-8") as f:
                data = json.load(f)
            for r in data["rows"]:
                n_rows += 1
                g = r["scales"]["1.0"]["grid"]
                ask_v, walk_v = g["voi"][0]
                ask_e, walk_e = g["entropy"][0]
                assert ask_v == 1 and ask_e == 1, f"Expected forced ask at tau=-1 in {bench}"
                if bench == "b2":
                    cid = int(r["house"])
                    cluster_strata[cid] = r["family"]
                else:
                    cid = (r["house"], int(r["day"]))
                    cluster_strata[cid] = r["house"]
                by_cluster[cid].append((float(walk_e), float(walk_v)))
        cids = sorted(by_cluster)
        strata = [cluster_strata[c] for c in cids]
        walk_e_c = [float(np.mean([x[0] for x in by_cluster[c]])) for c in cids]
        walk_v_c = [float(np.mean([x[1] for x in by_cluster[c]])) for c in cids]
        diffs = [e - v for e, v in zip(walk_e_c, walk_v_c)]
        out[bench] = dict(
            n_records=n_rows,
            n_clusters=len(cids),
            entropy_walk_mean=float(np.mean(walk_e_c)),
            voi_walk_mean=float(np.mean(walk_v_c)),
            entropy_minus_voi_walk=stratified_bootstrap(diffs, strata, reps=10000, seed=20261206),
        )
    return out


def audit_homer_docked():
    d = json.loads((ROOT / "results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_summary.json").read_text())
    out = {}
    for m in ("longitudinal_hmm", "longitudinal_chow_liu", "srf_flow_shuffled", "srf_flow", "oracle_tour"):
        row = d["overall_search"][m]["lookahead"]
        out[m] = dict(
            travel_meters=float(row["travel_meters"]),
            visits=float(row["visits"]),
            total_effort=float(row["total_effort"]),
        )
    return out


if __name__ == "__main__":
    homer = audit_homer_table2()
    docked = audit_homer_docked()
    b2_c1 = audit_b2_always_ask_c1()
    tau_neg1 = audit_forced_hub_tau_neg1()
    print("=== HOMER+ Table II (verified C == D + V) ===")
    for sensor in ("native_closed", "docked"):
        if sensor not in homer:
            continue
        print(f"\n[{sensor}]")
        for m, v in homer[sensor].items():
            print(f"  {m:18s} | NLL={v['joint_nll']:.4f} | Brier={v['joint_brier']:.4f} | "
                  f"Walk={v['travel_meters']:.3f} | Visits={v['visits']:.3f} | "
                  f"Cost={v['total_cost']:.3f} | Headroom={v['headroom_m']:.3f}")
    print("\n=== HOMER+ Docked Lookahead (from upgrade3_homer_docked_summary.json) ===")
    for m, v in docked.items():
        print(f"  {m:22s} | Walk={v['travel_meters']:.3f} | Visits={v['visits']:.3f} | Total={v['total_effort']:.3f}")
    print("\n=== Forced-at-Hub (tau=-1) Entropy vs MC Joint-VoI Walk ===")
    print(json.dumps(tau_neg1, indent=2))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dict(homer=homer, homer_docked=docked, b2_c1=b2_c1, forced_hub_tau_neg1=tau_neg1), indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")
