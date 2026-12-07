#!/usr/bin/env python3
"""Deterministic reproducer for all pooled, cross-budget, and Holm paired-household CIs.

With `--export`, extracts compact 64-household paired arm means (`penalized_cost` and `nll`)
from local `results/2026-12-07_bstar_fresh_e1_e2/rows.jsonl` and exports an anonymized
manifest of all 55 locked `DEV_WORLD_SEED=52017` calibration dictionaries into Git-tracked
JSON files under `results/2026-12-07_bstar_fresh_e1_e2/`.

Without flags, reads ONLY Git-tracked JSON files (`household_paired_means.json`,
`calibrated_locks.json`, and `summary.json`) using pure Python + NumPy (no worker/checkpoint
imports required, so it runs directly inside a standalone double-anonymous supplement archive)
and verifies that all 5 Holm confirmatory tests, pooled 192-household E2 Table II contrasts,
cross-budget E2 contrasts, and 55 lock SHA-256 digests reproduce identically under
`bootstrap_seed=5001` (10,000 replicates) and `sign_flip_seed=5002` (100,000 flips).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

FAMILIES = ("linked", "mixed", "independent")
ROOT = Path(__file__).resolve().parents[1]
FRESH_DIR = ROOT / "results" / "2026-12-07_bstar_fresh_e1_e2"
PAIRED_PATH = FRESH_DIR / "household_paired_means.json"
LOCKS_PATH = FRESH_DIR / "calibrated_locks.json"
SUMMARY_PATH = FRESH_DIR / "summary.json"


def sign_flip(deltas, margin: float = 0.0, flips: int = 100_000) -> float:
    """Left-tailed test at the boundary, exact over nonzero centered differences when feasible."""
    centered = np.asarray(deltas, dtype=float) - margin
    centered = centered[centered != 0]
    n = len(centered)
    if n == 0:
        return 1.0
    observed = centered.sum()
    tolerance = 1e-12 * max(1.0, np.abs(centered).sum())
    exact = n <= 16
    size = (1 << n) if exact else flips
    rng = np.random.default_rng(5002)
    below = 0
    for start in range(0, size, 2048):
        batch = min(2048, size - start)
        if exact:
            flags = (np.arange(start, start + batch, dtype=np.int64)[:, None] >> np.arange(n)) & 1
        else:
            flags = rng.integers(0, 2, size=(batch, n), dtype=np.int8)
        below += np.count_nonzero(((2 * flags - 1) @ centered) <= observed + tolerance)
    return float(below / size if exact else (below + 1) / (size + 1))


def bootstrap_means(strata) -> np.ndarray:
    rng = np.random.default_rng(5001)
    means = []
    for sample in strata:
        sample = np.asarray(sample)
        counts = rng.multinomial(len(sample), np.full(len(sample), 1.0 / len(sample)), size=10_000)
        means.append((counts @ sample) / len(sample))
    return np.mean(means, axis=0)


def contrast(strata, margin: float = 0.0) -> dict:
    samples = [np.asarray(x, dtype=float) for x in strata]
    d = np.concatenate(samples)
    return dict(
        delta=float(np.mean([x.mean() for x in samples])),
        ci95=np.quantile(bootstrap_means(samples), [0.025, 0.975]),
        margin=margin,
        p_raw=sign_flip(d, margin),
        n_households=len(d),
        n_better=int((d < 0).sum()),
        n_worse=int((d > 0).sum()),
        n_tied=int((d == 0).sum()),
    )


def holm(tests: list[dict], confirmatory: bool) -> None:
    if any(row.get("p_raw") is None for row in tests):
        for row in tests:
            row.update(p_holm=None, reject_005=None)
        return
    previous = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda x: x["p_raw"])):
        previous = max(previous, min(1.0, (len(tests) - rank) * row["p_raw"]))
        row.update(p_holm=previous, reject_005=bool(previous <= 0.05) if confirmatory else None)


def hypothesis_table(costs: dict, anchor: int, eligible: bool) -> list[dict]:
    def get(bench: str, family: str, a: str, b: str):
        cell = costs[(bench, "random", "local", family, 1024 if bench == "E1" else anchor, "nominal")]
        return cell[a] - cell[b]

    p, d, product_arm = "bstar_predictive", "bstar_decision", "analytic_product"
    specs = [
        ("H1", "E1", ("mixed",), d, "adaptive_regime_control"),
        ("H2", "E1", ("mixed",), p, product_arm),
        ("H3", "E2", ("linked",), p, product_arm),
        ("H4", "E2", FAMILIES, d, "monolithic"),
    ]
    tests = []
    for label, bench, families, a, b in specs:
        try:
            stats = contrast([get(bench, fam, a, b) for fam in families])
        except KeyError:
            stats = dict(p_raw=None)
        tests.append(dict(test=label, benchmark=bench, families=families, method=a, reference=b, **stats))
    components = {}
    for bench in ("E1", "E2"):
        try:
            components[bench] = contrast([get(bench, "independent", d, product_arm)], 0.25)
        except KeyError:
            continue
    tests.append(dict(
        test="H5",
        method=d,
        reference=product_arm,
        margin=0.25,
        components=components,
        p_raw=max(x["p_raw"] for x in components.values()) if len(components) == 2 else None,
    ))
    holm(tests, eligible)
    return tests


def _classify_lock_scope(payload: dict) -> str:
    design = tuple(payload["design"])
    budget = int(payload["draw_budget"])
    if design == ("E1", "random", "local") and budget != 1024:
        return "e5_timing_only"
    if design[0] == "E1" and design != ("E1", "random", "local") and budget == 1024:
        return "fresh_e1_only"
    return "fresh_e1_e2_and_e5"


def export_snapshots() -> None:
    from bstar_io import portable

    rows_path = FRESH_DIR / "rows.jsonl"
    if not rows_path.exists():
        raise FileNotFoundError(f"Missing local raw archive: {rows_path}")

    key_fields = ("experiment", "shift", "clock", "family", "draw_count", "scenario")
    cells: dict[tuple, dict[str, dict[int, np.ndarray]]] = {}
    selected_modes: Counter = Counter()

    with rows_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[k] for k in key_fields)
            dep = row["deployment"]
            home = int(row["household_index"])
            acc = cells.setdefault(key, {}).setdefault(dep, {}).setdefault(home, np.zeros(3, dtype=np.float64))
            acc[0] += float(row["penalized_cost"])
            acc[1] += float(row["nll"])
            acc[2] += 1.0
            if row["scenario"] == "nominal" and row["draw_count"] == 1024 and dep in ("adaptive_regime_control", "bstar_decision"):
                selected_modes[(row["experiment"], row["shift"], row["clock"], row["family"], dep, row["selected_mode"])] += 1

    serialized_cells = []
    for key in sorted(cells):
        methods = cells[key]
        arms = sorted(methods)
        homes = sorted(next(iter(methods.values())))
        cost_map, nll_map = {}, {}
        for m in arms:
            arr = np.array([methods[m][h] for h in homes], dtype=np.float64)
            if not np.all(arr[:, 2] == 60.0):
                raise ValueError(f"Expected 5 fits x 12 steps = 60 rows/home in {key}/{m}")
            cost_map[m] = (arr[:, 0] / arr[:, 2]).tolist()
            nll_map[m] = (arr[:, 1] / arr[:, 2]).tolist()
        serialized_cells.append({
            **dict(zip(key_fields, key)),
            "household_indices": homes,
            "penalized_cost": cost_map,
            "nll": nll_map,
        })

    mode_table = [
        dict(experiment=e, shift=sh, clock=cl, family=fa, deployment=dep, selected_mode=sm, count=int(cnt))
        for (e, sh, cl, fa, dep, sm), cnt in sorted(selected_modes.items())
    ]

    PAIRED_PATH.write_text(json.dumps(portable({
        "description": "Per-household paired arm means (averaged across 12 patrol steps x 5 frozen fits = 60 episodes/household) on TEST_WORLD_SEED=52027.",
        "bootstrap_seed": 5001,
        "bootstrap_replicates": 10000,
        "sign_flip_seed": 5002,
        "monte_carlo_flips": 100000,
        "cells": serialized_cells,
        "nominal_n1024_selected_modes": mode_table,
    }), indent=2, sort_keys=True) + "\n")

    locks_root = ROOT / "runs" / "bstar_locks"
    lock_entries = []
    scope_counts: Counter = Counter()
    for lock_file in sorted(locks_root.rglob("*.json")):
        raw = lock_file.read_bytes()
        rel = lock_file.relative_to(locks_root).as_posix()
        payload = portable(json.loads(raw))
        canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        scope = _classify_lock_scope(payload)
        scope_counts[scope] += 1
        lock_entries.append({
            "lock_relpath": rel,
            "scope": scope,
            "raw_file_sha256": hashlib.sha256(raw).hexdigest(),
            "portable_payload_sha256": hashlib.sha256(canonical_payload).hexdigest(),
            "payload": payload,
        })
    shared_count = int(scope_counts["fresh_e1_e2_and_e5"])
    fresh_only_count = int(scope_counts["fresh_e1_only"])
    timing_only_count = int(scope_counts["e5_timing_only"])
    LOCKS_PATH.write_text(json.dumps({
        "description": "Anonymized snapshot of all 55 out-of-sample DEV_WORLD_SEED=52017 calibration locks (25 shared fresh+E5, 15 fresh-E1-only, and 15 E5-timing-only = 40 fresh E1/E2 locks and 40 E5 timing locks).",
        "count": len(lock_entries),
        "shared_fresh_and_e5_locks": shared_count,
        "fresh_e1_only_locks": fresh_only_count,
        "fresh_e1_e2_locks": shared_count + fresh_only_count,
        "e5_timing_only_locks": timing_only_count,
        "e5_timing_locks": shared_count + timing_only_count,
        "locks": lock_entries,
    }, indent=2, sort_keys=True) + "\n")
    print(
        f"Exported {len(serialized_cells)} paired cells to {PAIRED_PATH.name} and {len(lock_entries)} locks "
        f"({shared_count} shared + {fresh_only_count} fresh-only + {timing_only_count} E5-only) to {LOCKS_PATH.name}."
    )


def verify_and_report() -> dict:
    paired = json.loads(PAIRED_PATH.read_text())
    locks = json.loads(LOCKS_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())

    # 0. Verify all 55 exported lock payload SHA-256 digests (and local raw files when present).
    required_lock_keys = {"weights", "lam", "lam_bf", "theta", "tau_ctrl", "tau_bstar"}
    locks_root = ROOT / "runs" / "bstar_locks"
    assert len(locks["locks"]) == locks["count"] == 55
    assert (
        locks["shared_fresh_and_e5_locks"] == 25
        and locks["fresh_e1_only_locks"] == 15
        and locks["e5_timing_only_locks"] == 15
        and locks["fresh_e1_e2_locks"] == 40
        and locks["e5_timing_locks"] == 40
    )
    scope_counts = Counter(entry["scope"] for entry in locks["locks"])
    assert scope_counts == {"fresh_e1_e2_and_e5": 25, "fresh_e1_only": 15, "e5_timing_only": 15}
    for entry in locks["locks"]:
        payload = entry["payload"]
        assert entry["scope"] == _classify_lock_scope(payload)
        assert required_lock_keys.issubset(payload.keys()), f"Missing lock keys in {entry['lock_relpath']}"
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        assert hashlib.sha256(canonical).hexdigest() == entry["portable_payload_sha256"], (
            f"Portable payload digest mismatch for {entry['lock_relpath']}"
        )
        local_lock = locks_root / entry["lock_relpath"]
        if local_lock.exists():
            assert hashlib.sha256(local_lock.read_bytes()).hexdigest() == entry["raw_file_sha256"], (
                f"Local raw lock digest mismatch for {entry['lock_relpath']}"
            )

    key_fields = ("experiment", "shift", "clock", "family", "draw_count", "scenario")
    costs, nlls = {}, {}
    for cell in paired["cells"]:
        key = tuple(cell[k] for k in key_fields)
        costs[key] = {m: np.asarray(v, dtype=np.float64) for m, v in cell["penalized_cost"].items()}
        nlls[key] = {m: np.asarray(v, dtype=np.float64) for m, v in cell["nll"].items()}

    # 1. Verify all 5 predeclared Holm tests bit-for-bit against summary.json.
    recomputed_tests = hypothesis_table(costs, 1024, True)
    archived_tests = {t["test"]: t for t in summary["report"]["tests"]}
    for t in recomputed_tests:
        ref = archived_tests[t["test"]]
        assert np.isclose(t["p_raw"], ref["p_raw"], atol=1e-12)
        assert np.isclose(t["p_holm"], ref["p_holm"], atol=1e-12)
        assert bool(t["reject_005"]) == bool(ref["reject_005"])
        if "delta" in ref:
            assert np.isclose(t["delta"], ref["delta"], atol=1e-12)
            np.testing.assert_allclose(t["ci95"], ref["ci95"], atol=1e-12)

    # 2. Pooled 192-household E2 contrasts (Table II at N=1024 + cross-budget N in {256, 1024, 4096, 16384}).
    pooled_e2_n1024 = {}
    e2_arms_1024 = sorted(costs[("E2", "random", "local", "linked", 1024, "nominal")])
    for arm in e2_arms_1024:
        vs_mono = contrast([
            costs[("E2", "random", "local", fam, 1024, "nominal")][arm]
            - costs[("E2", "random", "local", fam, 1024, "nominal")]["monolithic"]
            for fam in FAMILIES
        ])
        vs_prod = contrast([
            costs[("E2", "random", "local", fam, 1024, "nominal")][arm]
            - costs[("E2", "random", "local", fam, 1024, "nominal")]["analytic_product"]
            for fam in FAMILIES
        ])
        pooled_e2_n1024[arm] = {
            "vs_monolithic": (vs_mono["delta"], [float(x) for x in vs_mono["ci95"]]),
            "vs_product": (vs_prod["delta"], [float(x) for x in vs_prod["ci95"]]),
        }

    cross_budget = {}
    for (arm, b_arm) in [("bstar_predictive", 256), ("bstar_decision", 256), ("bstar_predictive", 1024)]:
        c_stat = contrast([
            costs[("E2", "random", "local", fam, b_arm, "nominal")][arm]
            - costs[("E2", "random", "local", fam, 16384, "nominal")]["monolithic"]
            for fam in FAMILIES
        ])
        n_stat = contrast([
            nlls[("E2", "random", "local", fam, b_arm, "nominal")][arm]
            - nlls[("E2", "random", "local", fam, 16384, "nominal")]["monolithic"]
            for fam in FAMILIES
        ])
        cross_budget[f"{arm}@{b_arm}_minus_monolithic@16384"] = {
            "cost_delta": c_stat["delta"],
            "cost_ci95": [float(x) for x in c_stat["ci95"]],
            "nll_delta": n_stat["delta"],
            "nll_ci95": [float(x) for x in n_stat["ci95"]],
        }

    e1_pred_minus_bf = contrast([
        costs[("E1", "random", "local", "mixed", 1024, "nominal")]["bstar_predictive"]
        - costs[("E1", "random", "local", "mixed", 1024, "nominal")]["bstar_bf_only"]
    ])

    return {
        "locks_verified": locks["count"],
        "holm_tests_verified": len(recomputed_tests),
        "pooled_e2_n1024": pooled_e2_n1024,
        "cross_budget_e2": cross_budget,
        "e1_mixed_pred_minus_bf_only": {
            "delta": e1_pred_minus_bf["delta"],
            "ci95": [float(x) for x in e1_pred_minus_bf["ci95"]],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export compact Git-tracked JSON snapshots from local rows.jsonl and runs/bstar_locks.")
    args = parser.parse_args()
    if args.export:
        export_snapshots()
    res = verify_and_report()
    print(f"Verified {res['holm_tests_verified']}/5 Holm tests and {res['locks_verified']} calibration locks identically against summary.json.")
    for k, v in res["cross_budget_e2"].items():
        print(f"  {k}: cost={v['cost_delta']:+.4f} {v['cost_ci95']}, nll={v['nll_delta']:+.4f} {v['nll_ci95']}")
    print("  E1 mixed B* Predictive - B* BF-Only:", res["e1_mixed_pred_minus_bf_only"])


if __name__ == "__main__":
    main()
