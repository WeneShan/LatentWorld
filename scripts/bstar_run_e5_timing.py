"""Synchronized E5 timings for the locked, matched-budget B* deployment policies."""
from collections import defaultdict
import hashlib

from bstar_io import run_cli
import numpy as np
import torch

from bstar_packed_tree import replay_general_batch, scalar_first_site
from bstar_selector import (
    M_BSTAR, M_CTRL, TEST_WORLD_SEED, calibrate_bstar_locks, candidate_menu,
    causal_evidence_matched, choose_mode, forecast, load_frozen, predictive_partition, world,
)
from latentworld.v5_batch_replay import LIBRARY_VERSION
from latentworld.v5_models import build_deployment, reencode_belief
from v5_experiment_io import SEEDS, keyed_seed
from v5_run_e5_timing import Measurements, hardware
from v5_synthetic import BUDGETS, device_batch, scalar_replay, target

CASES = tuple((i, t) for i in range(6) for t in (15, 35, 55))
MODES = ("analytic_product", "monolithic", "chow_liu_tree", "clock_m2_singleton",
         "adaptive_regime_control", "bstar_predictive", "bstar_decision", "reencode")
STAGES = ("encoding", "shared_forecast_sampling", "causal_bf_and_selection", "block_solver",
          "packed_full_episode", "first_decision", "evidence_update", "replanning", "end_to_end")


def _select_and_build(args, model, lock, pub, t, n, mode, base, draws, gate, last, timer, episode_seed):
    """Charge menu building and scoring to selection, including the rejected alternatives."""
    q, r = base.product.shape
    selected = mode
    partition = None
    chosen_belief = None
    if mode in ("adaptive_regime_control", "bstar_decision", "bstar_predictive", "reencode"):
        with timer.timed("causal_bf_and_selection"):
            evidence = causal_evidence_matched(pub, t, lock["hazard"], draws, gate, device=args.device)
            if mode in ("adaptive_regime_control", "bstar_decision"):
                menu = M_CTRL if mode == "adaptive_regime_control" else M_BSTAR
                beliefs, parts, features = candidate_menu(base, evidence, last, pub.dist, lock, args.device,
                                                          menu=menu)
                selected = choose_mode(menu, features, lock)
                chosen_belief, partition = beliefs[selected], parts[selected]
            else:
                partition = predictive_partition(q, evidence, lock)
    else:
        timer.times["causal_bf_and_selection"] = 0.0

    if chosen_belief is not None:
        # The chooser already constructed its winning belief when scoring public first actions.
        timer.times["block_solver"] = 0.0
        return chosen_belief, selected, partition

    with timer.timed("block_solver"):
        if mode == "bstar_predictive":
            belief = build_deployment("learned_factorized", base, partition=partition)
        elif mode == "reencode":
            generator = torch.Generator(device=args.device).manual_seed(
                keyed_seed("bstar-reencode", episode_seed, args.seed))
            belief = reencode_belief(model, device_batch([(pub, t)], args.device), partition, r,
                                     samples=n, generator=generator)
        elif mode == "clock_m2_singleton":
            partition = tuple((i,) for i in range(q))
            belief = build_deployment("learned_clock_m2", base, partition=partition, clock_reference=last)
        else:
            belief = build_deployment(mode, base)
            if mode != "chow_liu_tree":
                partition = tuple(block.indices for block in belief.components[0])
    return belief, selected, partition


@torch.inference_mode()
def _run(args, model, lock, house, index, t, n, mode, *, scalar_check=False):
    pub = house.public
    benchmark = house.evaluation.benchmark
    r = len(pub.dist) - 1
    horizon = min(4, 2*r) if args.smoke else 2*r
    truth = target(house, t)
    seed = keyed_seed("bstar-inspection", TEST_WORLD_SEED, bool(args.smoke), benchmark, index, t)
    with Measurements(args.device) as timer:
        with timer.timed("end_to_end"):
            base, draws, gate, last = forecast(args, model, pub, t, n, timer=timer)
            if len(draws) != n:
                raise AssertionError("Timed deployment received an incorrect draw budget")
            belief, selected, part = _select_and_build(args, model, lock, pub, t, n, mode, base,
                                                       draws, gate, last, timer, seed)
            with timer.timed("packed_full_episode"):
                ep = replay_general_batch([belief], truth[None], pub.dist, [seed], device=args.device,
                                          H_max=horizon, stage_timer=timer)[0]

    first = ep["trace"][0]["site"] if ep["trace"] else None
    scalar = None
    if scalar_check:
        # Verification follows the measured packed episode so its cost and memory are separate.
        with Measurements(args.device) as reference_timer:
            with reference_timer.timed("scalar_full_episode"):
                reference = scalar_replay(belief, truth, pub.dist, seed, .85, .85, 1., None, 2, horizon)
            reference_first = scalar_first_site(belief, truth, pub.dist, .85, 1., None, 2, horizon)
        cpu_tie_verified = False
        if (first != reference_first
                or not np.isclose(reference["penalized_cost"], ep["penalized_cost"], atol=1e-9, rtol=0)
                or reference["visits"] != ep["visits"] or reference["found_all"] != ep["found_all"]):
            # Check if divergence is strictly a 1-ULP CUDA vs CPU float64 tie-break in _tensor_library.
            ep_cpu = replay_general_batch([belief], truth[None], pub.dist, [seed], device="cpu", H_max=horizon)[0]
            first_cpu = ep_cpu["trace"][0]["site"] if ep_cpu["trace"] else None
            if (first != reference_first or first_cpu != reference_first
                    or not np.isclose(reference["penalized_cost"], ep_cpu["penalized_cost"], atol=1e-9, rtol=0)
                    or reference["visits"] != ep_cpu["visits"] or reference["found_all"] != ep_cpu["found_all"]):
                raise AssertionError(f"Packed/scalar disagreement for {benchmark}, t={t}, N={n}, {mode}")
            cpu_tie_verified = True
        scalar = dict(first_site=reference_first, penalized_cost=reference["penalized_cost"],
                      elapsed_ms=reference_timer.times["scalar_full_episode"],
                      cuda_cpu_library_ulp_tie=cpu_tie_verified)

    array = np.ascontiguousarray(draws, dtype="<i8")
    return dict(
        timing={stage: timer.times.get(stage) for stage in STAGES},
        rss_bytes=timer.rss_peak, cuda_bytes=timer.gpu_peak,
        scalar_reference=scalar, selected_mode=selected, first_site=first, horizon=horizon,
        forecast=belief.forecast_scores(truth), visits=ep["visits"], found_all=ep["found_all"],
        penalized_cost=ep["penalized_cost"], travel_meters=ep["travel_meters"],
        draw_sha256=hashlib.sha256(array.tobytes()).hexdigest(), mixture_width=len(belief.weights),
        block_sizes=None if part is None else [len(block) for block in part],
        extra_reencode_draws=n * sum(len(block)>5 for block in part) if mode == "reencode" else 0,
    )


def _durations(samples):
    values = [value for value in samples if value is not None]
    return dict(repeats_ms=samples, n=len(values),
                median_ms=float(np.median(values)) if values else None,
                p95_ms=float(np.percentile(values, 95)) if values else None)


def worker(args):
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cases = ((0, 15),) if args.smoke else CASES
    budgets = (16, 32) if args.smoke else BUDGETS
    warmups, repeats = (0, 1) if args.smoke else (2, 5)
    tasks = ((benchmark, i, t, n, m) for benchmark in ("E1", "E2")
             for i, t in cases for n in budgets for m in MODES)
    models, locks, homes = {}, {}, {}
    spec = hardware(args)
    for task_id, (benchmark, i, t, n, mode) in enumerate(tasks):
        if task_id % args.num_shards != args.shard_idx:
            continue
        design = (benchmark, "random", "local")
        if benchmark not in models:
            m_obj, dg = load_frozen(args, design)
            models[benchmark] = (m_obj, dg)
            for b_val, lk in calibrate_bstar_locks(args, design, m_obj, budgets).items():
                locks[design, b_val] = lk
        model, digest = models[benchmark]
        if (design, i) not in homes:
            homes[design,i] = world(design, "test", i, smoke=args.smoke)
        house = homes[design,i]
        for _ in range(warmups):
            _run(args, model, locks[design,n], house, i, t, n, mode)
        runs = [_run(args, model, locks[design,n], house, i, t, n, mode,
                     scalar_check=j == 0 and n <= 1024 and mode != "reencode") for j in range(repeats)]
        first = runs[0]
        if any((x["draw_sha256"], x["first_site"], x["penalized_cost"], x["selected_mode"]) !=
               (first["draw_sha256"], first["first_site"], first["penalized_cost"], first["selected_mode"])
               for x in runs[1:]):
            raise AssertionError("Timing repetitions changed the deployment or episode")
        timing = {stage: _durations([run["timing"][stage] for run in runs]) for stage in STAGES}
        peak_rss = max(run["rss_bytes"] for run in runs)
        peak_cuda = max(run["cuda_bytes"] for run in runs)
        data = {k:v for k,v in first.items() if k not in ("timing", "rss_bytes", "cuda_bytes")}
        yield dict(row_id=f"{benchmark}/{i}/{t}/{n}/{mode}", seed=args.seed, benchmark=benchmark,
                   world_seed=TEST_WORLD_SEED, household_index=i, household_id=house.household_id,
                   family=house.evaluation.family, t=t, draw_count=n, mode=mode, timing=timing,
                   hardware=spec, checkpoint_sha256=digest, peak_rss_mb=peak_rss/1e6,
                   peak_rss_gb=peak_rss/1e9, peak_cuda_mb=peak_cuda/1e6, peak_cuda_gb=peak_cuda/1e9,
                   warmups=warmups, repeats=repeats, library=LIBRARY_VERSION, **data)


def report(rows, args):
    groups, digests, prefix_hashes = defaultdict(list), {}, {}
    seen = set()
    for row in rows:
        bench, seed = row["benchmark"], row["seed"]
        digest_key = f"{bench}/seed{seed}"
        if digests.setdefault(digest_key, row["checkpoint_sha256"]) != row["checkpoint_sha256"]:
            raise ValueError("Timing rows disagree on the frozen checkpoint")
        prefix_key = (bench, seed, row["household_index"], row["t"], row["draw_count"])
        cell_key = (*prefix_key, row["mode"])
        if cell_key in seen:
            raise ValueError("Repeated timing panel cell")
        seen.add(cell_key)
        if prefix_hashes.setdefault(prefix_key, row["draw_sha256"]) != row["draw_sha256"]:
            raise ValueError("Timing arms received different draw prefixes")
        groups[bench, row["draw_count"], row["mode"]].append(row)

    seeds = (args.seed,) if args.seed is not None else ((SEEDS[0],) if args.smoke else SEEDS)
    cases = ((0, 15),) if args.smoke else CASES
    budgets = (16, 32) if args.smoke else BUDGETS
    expected = {(bench, seed, i, t, n, m) for bench in ("E1", "E2") for seed in seeds
                for i, t in cases for n in budgets for m in MODES}
    if seen != expected:
        raise ValueError("Timing cells do not match the prespecified panel")
    records = []
    for (bench, n, mode), cells in sorted(groups.items()):
        stages = {}
        for name in STAGES:
            values = [time for cell in cells for time in cell["timing"][name]["repeats_ms"]
                      if time is not None]
            stages[name] = dict(n=len(values), median_ms=float(np.median(values)) if values else None,
                                p95_ms=float(np.percentile(values, 95)) if values else None)
        reference = [c["scalar_reference"]["elapsed_ms"] for c in cells if c["scalar_reference"] is not None]
        records.append(dict(benchmark=bench, draw_count=n, mode=mode, cells=len(cells),
                            timing=stages, mean_penalized_cost=float(np.mean([c["penalized_cost"] for c in cells])),
                            mean_joint_nll=float(np.mean([c["forecast"]["joint_nll"] for c in cells])),
                            scalar_checks=len(reference),
                            scalar_median_ms=float(np.median(reference)) if reference else None,
                            peak_rss_mb=max(c["peak_rss_mb"] for c in cells),
                            peak_cuda_mb=max(c["peak_cuda_mb"] for c in cells)))
    return dict(cells=records, checkpoint_sha256=digests, case_panel=[(0,15)] if args.smoke else CASES,
                aggregation="stage median and p95 over measured repetitions on the paired case panel",
                decision_stages="First visit decision, first observation update and first subsequent "
                                "replan in the measured closed-loop episode",
                memory_units="decimal MB and GB; RSS sampled every 2 ms and at stage boundaries",
                selection_timing="Nested selection includes building and evaluating every candidate. "
                                 "A cached winning candidate requires zero additional block-solver time.",
                scalar_scope="First measured repeat through N=1024 except reencode")


if __name__ == "__main__":
    run_cli("e5_timing", worker, report=report)
