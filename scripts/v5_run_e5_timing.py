"""E5 synchronized CPU/GPU decision timing and matched sample-budget Pareto curves."""
import argparse
import os

# NumPy loads BLAS while importing the common CLI. Set its thread environment
# before the first numeric import in this standalone worker.
if __name__ == "__main__":
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--threads", type=int, default=1)
    thread_count = early.parse_known_args()[0].threads
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(thread_count)

from collections import defaultdict
from contextlib import contextmanager
import platform
import resource
from threading import Event, Thread
from time import perf_counter_ns

import numpy as np
import torch

from latentworld import v5_factorized_search as fs
from latentworld.v5_batch_replay import COST_TIE_ATOL, LIBRARY_VERSION, _PackedBeliefs, _tensor_library, replay_batch
from latentworld.v5_models import build_deployment, reencode_belief
from v5_experiment_io import keyed_seed, run_cli
from v5_synthetic import (BUDGETS, base_belief, calibrate, design_house, device_batch,
                          panel_for, public_stats, selected_partition, target, trained)


MODES = ("monolithic", "analytic_product", "learned_factorized", "reencode")


def _rss_bytes():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1])*os.sysconf("SC_PAGE_SIZE")


class Measurements:
    """Elapsed wall time with accelerator synchronization and a process RSS sampler."""
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.times = {}
        self.rss_peak = 0
        self.gpu_peak = 0
        self.done = Event()

    def _sample_rss(self):
        while not self.done.wait(.002):
            self.rss_peak = max(self.rss_peak, _rss_bytes())

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def __enter__(self):
        self.sync()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self.rss_peak = _rss_bytes()
        self.monitor = Thread(target=self._sample_rss, daemon=True)
        self.monitor.start()
        return self

    def __exit__(self, *exception):
        self.sync()
        self.done.set()
        self.monitor.join()
        self.rss_peak = max(self.rss_peak, _rss_bytes())
        if self.cuda:
            self.gpu_peak = torch.cuda.max_memory_allocated()

    @contextmanager
    def timed(self, name):
        self.sync()
        before = perf_counter_ns()
        yield
        self.sync()
        self.times[name] = (perf_counter_ns()-before)*1e-6
        self.rss_peak = max(self.rss_peak, _rss_bytes())


def hardware(args):
    cpu = platform.processor() or platform.machine()
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return dict(cpu=cpu, architecture=platform.machine(), device=args.device, torch=torch.__version__,
                numpy=np.__version__, cuda_runtime=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), batch_size=1,
                model_dtype="float32", belief_dtype="float64", rss_sample_interval_ms=2)


def _compact_metrics(belief, legal, distances, horizon, trace, timer, device, query_timing):
    """Time the same kernels and tie rule as replay_batch on the realized first two steps."""
    q, r = belief.shape
    with timer.timed("compact_initialization"):
        packed = _PackedBeliefs([belief], device)
        dist = torch.as_tensor(distances[None], device=device)
        reference = torch.as_tensor(belief.marginals()[None], device=device)
        detector = torch.full_like(reference, .85)
        full = torch.tensor([belief.full_map], device=device)
        active = torch.ones((1, q), dtype=torch.bool, device=device)
        counts = torch.zeros((1, r), dtype=torch.long, device=device)
        pos = torch.tensor([r], device=device)

    # A second, strictly fixed panel depends only on the map and legal supports.
    uniform = torch.as_tensor((legal/legal.sum(1, keepdims=True))[None], device=device)
    fixed, fixed_keep = _tensor_library(uniform, dist, pos, active, counts, horizon, 2, detector, full)
    with timer.timed("fixed_library_scoring"):
        packed.costs(fixed, pos, active, dist, detector, 100., two_visits=True)

    library_sizes = []
    route_length = None
    for i, event in enumerate(trace[:2]):
        stage = "first_decision" if i == 0 else "replanning"
        with timer.timed(stage):
            with timer.timed(stage+"_library"):
                routes, keep = _tensor_library(reference, dist, pos, active, counts,
                                               horizon-i, 2, detector, full)
            with timer.timed(stage+"_scoring"):
                costs = packed.costs(routes, pos, active, dist, detector, 100., two_visits=True)
                near = keep & (costs <= costs.masked_fill(~keep,torch.inf).min(1).values[:,None]
                               + COST_TIE_ATOL)
                best = near.to(torch.int8).argmax(1)
                site = routes[0,best,0]
        size = int(keep.sum())
        if int(site) != event["pos"] or size != event["library_size"]:
            raise AssertionError("Timed compact decision disagrees with deployed replay")
        library_sizes.append(size)
        if i:
            break
        route_length = int((routes[0,0] < r).sum())
        if query_timing:
            # VoI has a CPU factorized implementation. Pass its pruned compact library.
            cpu_routes = routes[0,keep[0],:route_length].cpu().numpy()
            with timer.timed("optional_cpu_query_scoring"):
                fs.shared_library_voi(belief,cpu_routes,r,np.ones(q,bool),distances,.85)
        detected = torch.as_tensor(event["detected"],device=device)[None]
        with timer.timed("evidence_update"):
            at_site = (torch.arange(r,device=device) == site)[None,None,:]
            likelihood = torch.where(detected[:,:,None],detector*at_site,1.-detector*at_site)
            likelihood = torch.where(active[:,:,None],likelihood,1.)
            mass = packed.condition(likelihood)
            updated = reference*likelihood
            norm = updated.sum(2,keepdim=True)
            reference = torch.where(norm>0,updated/norm.clamp_min(1e-300),reference)
            pos = site
            counts[0,site] += 1
            active &= ~detected
        if not np.isclose(float(mass), event["observation_probability"], atol=1e-11):
            raise AssertionError("Timed compact evidence update disagrees with deployed replay")
    return dict(first_library=library_sizes[0],replan_library=library_sizes[1] if len(library_sizes)>1 else None,
                first_route_length=route_length,fixed_panel_size=int(fixed_keep.sum()),
                fixed_panel_horizon=int((fixed[0,0] < r).sum()))


@torch.inference_mode()
def _run(args, model, lock, house, t, n, mode, *, query_timing=False):
    pub, dist = house.public, house.public.dist
    truth = target(house, t)
    r, q = len(dist)-1, len(truth)
    horizon = min(4, 2*r) if args.smoke else 2*r
    draw_seed = keyed_seed(args.seed,house.household_id,t,"timing_draws")
    episode_seed = keyed_seed(args.seed,house.household_id,t,"timing_inspections")

    def generator(seed=draw_seed):
        return torch.Generator(device=args.device).manual_seed(seed)

    with Measurements(args.device) as timer:
        # End-to-end includes the actual planner episode once. Isolated first
        # decision, update, replan and optional query are profiled afterward.
        with timer.timed("end_to_end"):
            with timer.timed("encoding"):
                batch = device_batch([(pub,t)], args.device)
                cond = model.condition_public(batch)
            with timer.timed("shared_forecast_sampling"):
                draws = model.sample(cond, n, generator=generator())[0]
                support, pair_counts, n_eff, _, _ = public_stats(pub,t,lock["hazard"])
                base = base_belief(draws, support, r)
            with timer.timed("partition_selection"):
                if mode in ("learned_factorized", "reencode"):
                    scores = cond[4][0].cpu().numpy()
                    example = panel_for(base,dist,scores,n_eff,pair_counts,house.household_id)
                    groups = selected_partition(example, np.asarray(lock["weights"]))
                elif mode == "analytic_product":
                    groups = tuple((j,) for j in range(q))
                else:
                    groups = (tuple(range(q)),)
            with timer.timed("block_solver"):
                if mode == "reencode":
                    belief = reencode_belief(model,batch,groups,r,samples=n,
                                             generator=generator(keyed_seed(draw_seed, "blocks")))
                else:
                    belief = build_deployment(mode,base,partition=groups)
            with timer.timed("compact_full_episode"):
                compact = replay_batch([belief],truth[None],dist,[episode_seed],device=args.device,
                                       det_prob=.85,H_max=horizon,max_revisits=2)[0]
        compact_metrics = _compact_metrics(belief, base.legal_sites, dist, horizon, compact["trace"],
                                           timer, args.device, query_timing)
        stage1 = {"library": "complete greedy proposals", "status": "skipped above 1024 draws"}
        if n <= 1024 or args.full_reference:
            with timer.timed("stage1_full_episode"):
                ep = fs.run_revisitable_episode(belief,truth,dist,r,det_prob=.85,H_max=horizon,
                                                max_revisits=2,episode_seed=episode_seed,
                                                query_rule="none",ask_budget=0)
            stage1.update(status="measured",found_all=ep["found_all"],travel=ep["travel_meters"],
                          inspections=ep["inspections"],penalized_cost=ep["penalized_cost"])
    forecast = belief.forecast_scores(truth)
    return dict(timing=timer.times,rss_bytes=timer.rss_peak,cuda_bytes=timer.gpu_peak,
                block_sizes=sorted(map(len,groups)),mixture_width=len(belief.components),
                draw_count=n,empirical_rows=len(base.states),horizon=horizon,
                forecast=forecast,found_all=compact["found_all"],travel=compact["travel_meters"],
                inspections=compact["inspections"],penalized_cost=compact["penalized_cost"],
                compact_library=LIBRARY_VERSION,compact_first_library=compact["trace"][0]["library_size"],
                stage1_reference=stage1,q=q,k=model.k,r=r,**compact_metrics,
                local_solves=(["exact_mrf" if len(g)<=5 else "flow_samples" for g in groups]
                              if mode=="reencode" else []))


def _timing(run_rows):
    result = {}
    for name in run_rows[0]["timing"]:
        times = [r["timing"][name] for r in run_rows]
        result[name] = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)),
                            repeats_ms=times)
    return result


def configure(parser):
    parser.add_argument("--full-reference", action="store_true",
                        help="Run the full Stage 1 library reference even at N above 1,024.")
    parser.add_argument("--query-timing", action="store_true",
                        help="Also profile paid-query scoring on the entire first-step library.")


def worker(args):
    torch.set_num_interop_threads(1)
    info = hardware(args)
    sizes = (16,32) if args.smoke else BUDGETS
    cases = [(0,13)] if args.smoke else [(0,13),(1,27),(2,41)]
    benches = ("E1",) if args.smoke else ("E1","E2")
    warmups, repeats = (1,2) if args.smoke else (2,10)
    tasks = [(b,i,t,n,m) for b in benches for i,t in cases for n in sizes for m in MODES]
    cache = {}
    for index, (bench,i,t,n,mode) in enumerate(tasks):
        if index%args.num_shards != args.shard_idx:
            continue
        design = (bench,"random","local")
        if bench not in cache:
            model, location = trained(args,design,"D1H1")
            cache[bench] = (model,calibrate(args,design,model,location))
        model, lock = cache[bench]
        house = design_house(design,"test",i,smoke=args.smoke)
        settings = dict(query_timing=args.query_timing)
        for _ in range(warmups):
            _run(args,model,lock,house,t,n,mode,**settings)
        runs = [_run(args,model,lock,house,t,n,mode,**settings) for _ in range(repeats)]
        data = {k:v for k,v in runs[0].items() if k not in ("timing","rss_bytes","cuda_bytes")}
        yield dict(row_id=f"{args.seed}-{bench}-{i}-{t}-{n}-{mode}",benchmark=bench,
                   household_id=house.household_id,t=t,mode=mode,warmup=warmups,repeats=repeats,
                   timing=_timing(runs),hardware=info,peak_rss_bytes=max(x["rss_bytes"] for x in runs),
                   peak_cuda_allocated_bytes=max(x["cuda_bytes"] for x in runs) if args.device=="cuda" else None,
                   process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   **data)


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["benchmark"], row["mode"], row["draw_count"])].append(row)
    records = []
    for (bench,mode,n), cells in sorted(groups.items()):
        objectives = dict(end_to_end_ms=float(np.mean([x["timing"]["end_to_end"]["median_ms"] for x in cells])),
                          penalized_cost=float(np.mean([x["penalized_cost"] for x in cells])),
                          joint_nll=float(np.mean([x["forecast"]["joint_nll"] for x in cells])))
        records.append(dict(benchmark=bench,mode=mode,draw_count=n,cells=len(cells),**objectives))
    for a in records:
        def dominates(b):
            keys = ("end_to_end_ms","penalized_cost","joint_nll")
            return (a["benchmark"]==b["benchmark"] and all(b[k]<=a[k] for k in keys)
                    and any(b[k]<a[k] for k in keys))
        a["pareto_efficient"] = not any(dominates(b) for b in records)
    return dict(pareto=records, objectives=["end_to_end_ms","penalized_cost","joint_nll"],
                memory="RSS sampled every 2 ms and at timing boundaries; GPU peak allocated bytes",
                primary_backend=LIBRARY_VERSION,stage1_reference_backend="complete greedy proposals",
                stage1_reference_scope="Through 1024 draws by default; --full-reference includes larger budgets",
                units="Wall-clock milliseconds; paired physical and forecast outcomes at the same prefix")


if __name__ == "__main__":
    run_cli("e5_timing",worker,configure=configure,report=report)
