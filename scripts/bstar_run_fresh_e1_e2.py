"""Prospective paired search on fresh E1/E2 worlds and the locked Holm family."""
from itertools import combinations, product
import hashlib
from bstar_io import SEEDS, run_cli
import numpy as np
from bstar_selector import (DEV_WORLD_SEED, TEST_WORLD_SEED, M_CTRL, M_BSTAR,
                            calibrate_bstar_locks, candidate_menu, causal_evidence_matched,
                            choose_mode, forecast, load_frozen, predictive_partition, world)
from bstar_packed_tree import replay_general_batch, scalar_first_site
from latentworld import voi_query_planner as legacy
from latentworld import v5_factorized_search as fs
from latentworld.v5_batch_replay import replay_batch
from latentworld.v5_benchmarks import history_markov_partition, partition_recovery
from v5_experiment_io import keyed_seed
from v5_synthetic import _sensor_at_sites, base_belief, peer_metric, scalar_replay, scenarios, target

FULL = ("analytic_product", "monolithic", "chow_liu_tree", "clock_m2_singleton",
        "adaptive_regime_control", "bstar_predictive", "bstar_bf_only", "bstar_decision",
        "history_markov", "oracle_partition")
REDUCED = ("analytic_product", "monolithic", "chow_liu_tree", "adaptive_regime_control",
           "bstar_predictive", "bstar_decision")
STRESS = ("analytic_product", "monolithic", "bstar_predictive", "bstar_decision", "adaptive_regime_control")
FAMILIES = ("linked", "mixed", "independent")
METRICS = ("penalized_cost", "total_cost", "travel_meters", "visits", "revisits", "asks",
           "found_all", "nll", "brier", "first_action_disagrees_with_product")
RECOVERY = ("ari", "pair_f1", "precision", "recall", "exact_match", "predicted_positive_pairs", "true_positive_pairs")


def configure(parser):
    parser.add_argument("--benchmark", choices=("E1", "E2", "both"), default="both")


def designs(benchmark):
    if benchmark != "E2":
        for shift, clock in product(("random", "fixed"), ("local", "shared")):
            yield ("E1", shift, clock)
    if benchmark != "E1":
        yield ("E2", "random", "local")


def budgets(design, smoke):
    if design[0] == "E1":
        return (1024,)
    return (16, 32) if smoke else (256, 1024, 4096, 16384)


def membership(part, actual):
    result = partition_recovery(part, actual)
    result["exact_match"] = (result["matched_positive_pairs"] == result["predicted_positive_pairs"]
                             == result["true_positive_pairs"])
    return result


def deployments(base, pub, t, ev, last, lock, device, actual, full):
    menu, parts, psi = candidate_menu(base, ev, last, pub.dist, lock, device)
    groups = dict(parts)
    beliefs = dict(menu)
    chosen = {}
    for name, choices in (("bstar_decision", M_BSTAR), ("adaptive_regime_control", M_CTRL)):
        mode = choose_mode(choices, psi, lock)
        beliefs[name] = beliefs[mode]
        groups[name] = groups.get(mode)
        chosen[name] = mode
    beliefs["bstar_predictive"] = beliefs["bstar_10"]
    groups["bstar_predictive"] = groups["bstar_10"]
    if full:
        q = len(pub.queries[t-1])
        groups["bstar_bf_only"] = predictive_partition(q, ev, lock, bf_only=True)
        groups["history_markov"], _ = history_markov_partition(pub.query_history(t))
        groups["oracle_partition"] = actual
        for name in ("bstar_bf_only", "history_markov", "oracle_partition"):
            beliefs[name] = fs.project_belief(base, groups[name])
    # A tree or latent clock does not deploy one unconditional hard partition.
    for name in (FULL if full else REDUCED):
        if chosen.get(name, name) in ("clock_m2_singleton", "chow_liu_tree"):
            groups[name] = None
    return beliefs, groups, chosen


def episodes(names, beliefs, truth, dist, coin, scenario, args):
    model_d, env_d, visibility, price = scenarios(args.smoke)[scenario]
    cap = 1 if scenario == "perfect" else 2
    horizon = 4 if args.smoke else cap * (len(dist)-1)
    unique = {id(beliefs[name]): beliefs[name] for name in names}
    scalar_kind = scenario in ("shared", "matched_independent", "ask_1", "ask_6")
    results = {}
    if scalar_kind:
        matched = scenario == "matched_independent"
        # Use GPU/vectorized replay_batch whenever M=1 particle/product belief has <=1 object per gated site!
        def batch_eligible(b):
            if len(b.components) != 1:
                return False
            if any(not isinstance(k.distribution, legacy.Belief) for k in b.components[0]):
                return False
            return visibility == 1.0 or np.count_nonzero(b.marginals() > 0, axis=0).max() == 1

        fast_items = [(key, bel) for key, bel in unique.items() if batch_eligible(bel)]
        if fast_items:
            f_keys, f_bels = zip(*fast_items)
            plan_d, real_d, opening = model_d, env_d, 1.0
            if scenario in ("shared", "matched_independent"):
                gates = np.stack([_sensor_at_sites(b, 0.80) for b in f_bels])
                plan_d = np.stack([np.broadcast_to(model_d * g, b.shape) for g, b in zip(gates, f_bels)])
                if matched:
                    real_d = plan_d
                else:
                    opening = gates
            f_rows = replay_batch(
                f_bels, np.tile(truth, (len(f_bels), 1)),
                dist, [coin] * len(f_bels), device=args.device,
                det_prob=plan_d, d_env=real_d, p_open_env=opening,
                H_max=horizon, max_revisits=cap, return_trace=True, ask_cost=price,
            )
            for key, row in zip(f_keys, f_rows, strict=True):
                trace = row.pop("trace")
                first_visit = next((ev["site"] for ev in trace if ev.get("action") == "visit"), None)
                row["first_site"] = first_visit
                results[key] = row

        for key, belief in unique.items():
            if key in results:
                continue
            row = scalar_replay(belief, truth, dist, coin, model_d, env_d, visibility, price, cap,
                                horizon, matched=matched)
            row["first_site"] = scalar_first_site(belief, truth, dist, model_d, visibility, price,
                                                 cap, horizon, matched=matched)
            results[key] = row
    else:
        rows = replay_general_batch(unique.values(), np.broadcast_to(truth, (len(unique), len(truth))),
                                    dist, [coin]*len(unique), device=args.device, det_prob=model_d,
                                    d_env=env_d, H_max=horizon, max_revisits=cap)
        for key, row in zip(unique, rows, strict=True):
            trace = row.pop("trace")
            row["first_site"] = trace[0]["site"] if trace else None
            results[key] = row
    first = results[id(beliefs["analytic_product"])]["first_site"]
    for name in names:
        row = results[id(beliefs[name])]
        yield name, dict(row, first_action_disagrees_with_product=row["first_site"] != first)


def worker(args):
    for design in designs(args.benchmark):
        ns = budgets(design, args.smoke)
        model, checkpoint_sha = load_frozen(args, design)
        locks = calibrate_bstar_locks(args, design, model, ns)
        for index in range(args.shard_idx, 3 if args.smoke else 192, args.num_shards):
            bench, shift, clock = design
            house = world(design, "test", index, args.smoke)
            pub = house.public
            for t in ((5,) if args.smoke else range(5, 61, 5)):
                biggest, bank, gate, last = forecast(args, model, pub, t, max(ns))
                coin = keyed_seed("bstar-inspection", TEST_WORLD_SEED, bool(args.smoke), bench, index, t)
                cached_llr = None
                for n in ns:
                    draws = bank[:n]
                    support = pub.support[pub.queries[t-1]]
                    base = biggest if n == max(ns) else base_belief(draws, support, len(pub.dist)-1)
                    draw_hash = hashlib.sha256(np.ascontiguousarray(draws,dtype="<i8").tobytes()).hexdigest()
                    lock = locks[n]
                    ev = causal_evidence_matched(pub, t, lock["hazard"], draws, gate, device=args.device,
                                                 precomputed_llr=cached_llr)
                    cached_llr = ev["llr"]
                    actual = house.evaluation.partition_at(t)
                    truth = target(house, t)
                    all_arms = n == 1024
                    beliefs, groups, chosen = deployments(base, pub, t, ev, last, lock, args.device, actual, all_arms)
                    arms = FULL if all_arms else REDUCED
                    marginal = base.marginals()
                    site = int(marginal.sum(0).argmax())
                    scores = {}
                    meta = {}
                    for name in arms:
                        belief = beliefs[name]
                        if id(belief) not in scores:
                            pred = belief.forecast_scores(truth)
                            peer, peers = peer_metric(belief, truth, site, coin)
                            err = float(np.abs(belief.marginals()-marginal).max())
                            if err >= 1e-12:
                                raise ArithmeticError("Projection changed common unary marginals")
                            scores[id(belief)] = dict(nll=pred["joint_nll"], brier=pred["joint_brier"],
                                                      marginal_error=err, nominal_peer_gain=peer, nominal_peer_count=peers)
                        part = groups[name]
                        meta[name] = dict(scores[id(belief)], partition=part, selected_mode=chosen.get(name),
                                          **(membership(part, actual) if part is not None else {}))
                        if name == "bstar_decision":
                            part = groups["bstar_predictive"]
                            meta[name].update(predictive_partition=part,
                                              predictive_partition_recovery=membership(part, actual))
                    for scenario in (scenarios(args.smoke) if design == ("E1","random","local") else ("nominal",)):
                        active = arms if scenario == "nominal" else STRESS
                        for name, ep in episodes(active, beliefs, truth, pub.dist, coin, scenario, args):
                            yield dict(ep, **meta[name], row_id=f"{bench}/{shift}/{clock}/{index:03}/{t:02}/N{n:05}/{scenario}/{name}",
                                       experiment=bench, shift=shift, clock=clock, arm="D1H1", scenario=scenario,
                                       household_index=index, household_id=house.household_id, family=house.evaluation.family,
                                       t=t, draw_count=n, selector_draw_count=n, deployment=name, episode_seed=coin,
                                       world_seed=TEST_WORLD_SEED, checkpoint_sha256=checkpoint_sha,
                                       draw_sha256=draw_hash)


def sign_flip(deltas, margin=0., flips=100_000):
    """Left-tailed test at the boundary, exact over nonzero centered differences when feasible."""
    centered = np.asarray(deltas, dtype=float) - margin
    centered = centered[centered != 0]
    n = len(centered)
    if n == 0:
        return 1.
    observed = centered.sum()
    tolerance = 1e-12 * max(1., np.abs(centered).sum())
    exact = n <= 16
    size = (1 << n) if exact else flips
    rng = np.random.default_rng(5002)
    below = 0
    for start in range(0, size, 2048):
        batch = min(2048, size-start)
        if exact:
            flags = (np.arange(start, start+batch, dtype=np.int64)[:, None] >> np.arange(n)) & 1
        else:
            flags = rng.integers(0, 2, size=(batch, n), dtype=np.int8)
        below += np.count_nonzero(((2*flags-1) @ centered) <= observed + tolerance)
    return float(below / size if exact else (below+1)/(size+1))


def bootstrap_means(strata):
    rng = np.random.default_rng(5001)
    means = []
    for sample in strata:
        sample = np.asarray(sample)
        # Count bootstrap draws per home. Matrix multiply avoids a 10,000 x homes x methods tensor.
        counts = rng.multinomial(len(sample), np.full(len(sample), 1/len(sample)), size=10_000)
        means.append((counts @ sample) / len(sample))
    return np.mean(means, axis=0)


def contrast(strata, margin=0.):
    samples = [np.asarray(x, dtype=float) for x in strata]
    d = np.concatenate(samples)
    return dict(delta=float(np.mean([x.mean() for x in samples])),
                ci95=np.quantile(bootstrap_means(samples), [.025, .975]), margin=margin,
                p_raw=sign_flip(d, margin), n_households=len(d), n_better=int((d<0).sum()),
                n_worse=int((d>0).sum()), n_tied=int((d==0).sum()))


def holm(tests, confirmatory):
    if any(row.get("p_raw") is None for row in tests):
        for row in tests:
            row.update(p_holm=None, reject_005=None)
        return
    previous = 0.
    for rank, row in enumerate(sorted(tests, key=lambda x: x["p_raw"])):
        previous = max(previous, min(1., (len(tests)-rank)*row["p_raw"]))
        row.update(p_holm=previous, reject_005=bool(previous <= .05) if confirmatory else None)


def hypothesis_table(costs, anchor, eligible):
    def get(bench, family, a, b):
        cell = costs[(bench,"random","local",family,1024 if bench=="E1" else anchor,"nominal")]
        return cell[a]-cell[b]

    p, d, product_arm = "bstar_predictive","bstar_decision","analytic_product"
    specs = [("H1","E1",("mixed",),d,"adaptive_regime_control"),
             ("H2","E1",("mixed",),p,product_arm), ("H3","E2",("linked",),p,product_arm),
             ("H4","E2",FAMILIES,d,"monolithic")]
    tests = []
    for label, bench, families, a, b in specs:
        try:
            stats = contrast([get(bench, fam, a, b) for fam in families])
        except KeyError:
            stats = dict(p_raw=None)
        tests.append(dict(test=label, benchmark=bench, families=families, method=a, reference=b, **stats))
    components = {}
    for bench in ("E1","E2"):
        try:
            components[bench] = contrast([get(bench, "independent", d, product_arm)], .25)
        except KeyError:
            continue
    tests.append(dict(test="H5", method=d, reference=product_arm, margin=.25, components=components,
                      p_raw=max(x["p_raw"] for x in components.values()) if len(components)==2 else None))
    holm(tests, eligible)
    return tests


def report(rows, args):
    """Accumulate paired household means in bounded memory, independently of shard arrival order."""
    cells = {}
    rec = {}
    panel = {}
    checkpoint_hashes = {}
    seen_seeds = set()
    anchor = 16 if args.smoke else 1024
    key_fields = ("experiment","shift","clock","family","draw_count","scenario")
    for row in rows:
        seed = row["seed"]
        seen_seeds.add(seed)
        design = tuple(row[k] for k in key_fields[:3])
        ck = "/".join((*design,str(seed)))
        if checkpoint_hashes.setdefault(ck, row["checkpoint_sha256"]) != row["checkpoint_sha256"]:
            raise ValueError("Inconsistent weights within a fitted design")
        key = tuple(row[k] for k in key_fields)
        home, method = row["household_index"], row["deployment"]
        t = row["t"]
        if (row["world_seed"] != TEST_WORLD_SEED or row["selector_draw_count"] != key[-2]
                or t not in ((5,) if args.smoke else range(5,61,5))):
            raise ValueError("Incorrect world, budget or time in paired panel")
        block = (key, home, method)
        slot = 1 << (12 * SEEDS.index(seed) + t//5-1)
        old = panel.get(block, 0)
        if old & slot:
            raise ValueError("Repeated household, fit and step within an arm")
        panel[block] = old | slot
        sums = cells.setdefault(key, {}).setdefault(method, {}).setdefault(home, np.zeros(len(METRICS)+1))
        sums[:-1] += [row[k] for k in METRICS]
        sums[-1] += 1
        if (method in ("bstar_predictive","bstar_bf_only","history_markov","oracle_partition")
                and row["scenario"]=="nominal" and row["draw_count"]==(1024 if design[0]=="E1" else anchor)):
            phase = "early" if row["t"] <= 20 else "middle" if row["t"] <= 40 else "late"
            for band in ("overall", phase):
                rkey = (*key[:4], method, band)
                total = rec.setdefault(rkey, np.zeros(len(RECOVERY)+1))
                total[:-1] += [row[k] for k in RECOVERY]
                total[-1] += 1
    seeds = {args.seed} if args.seed else ({41} if args.smoke else set(SEEDS))
    expected_cells = set()
    for des in designs(args.benchmark):
        for n in budgets(des,args.smoke):
            names = scenarios(args.smoke) if des==("E1","random","local") else ("nominal",)
            expected_cells.update((*des,f,n,s) for f in FAMILIES for s in names)
    if expected_cells != set(cells) or seeds != seen_seeds:
        raise ValueError("Incomplete experimental matrix")
    costs, tables = {}, []
    for key, methods in sorted(cells.items()):
        arms = STRESS if key[-1]!="nominal" else FULL if key[-2]==1024 else REDUCED
        expected_ids = set(range(FAMILIES.index(key[3]), 3 if args.smoke else 192, 3))
        if set(arms)!=set(methods) or any(set(methods[m])!=expected_ids for m in arms):
            raise ValueError(f"Incomplete paired arms or household panel in {key}")
        totals = np.array([[methods[m][h] for m in arms] for h in sorted(expected_ids)])
        if not np.all(totals[:, :, -1] == len(seeds)*(1 if args.smoke else 12)):
            raise ValueError(f"Incomplete household-time or fitted-seed panels in {key}")
        averaged = totals[:, :, :-1] / totals[:, :, -1:]
        cost = averaged[:, :, 0]
        costs[key] = dict(zip(arms,cost.T))
        boot = bootstrap_means([cost])
        pairs = []
        for i,j in combinations(range(len(arms)),2):
            dif = cost[:,j]-cost[:,i]
            pairs.append(dict(method=arms[j], reference=arms[i], delta=float(dif.mean()),
                              metric_deltas=dict(zip(METRICS,(averaged[:,j]-averaged[:,i]).mean(0))),
                              ci95=np.quantile(boot[:,j]-boot[:,i], [.025,.975]),
                              n_better=int((dif<0).sum()),n_worse=int((dif>0).sum()),n_tied=int((dif==0).sum())))
        tables.append(dict(zip(key_fields,key), n_households=len(expected_ids), paired_cost=pairs,
                           means={m:dict(zip(METRICS,values)) for m,values in zip(arms,averaged.mean(0))}))
    eligible = not args.smoke and seen_seeds==set(SEEDS) and args.benchmark=="both"
    return dict(confirmatory_cohort_complete=eligible, hypothesis_budgets={"E1":1024, "E2":anchor},
                inference="Paired household means conditional on the frozen fits. Percentile intervals resample "
                          "households within family. One-sided sign flips center at the null margin. H5 enters "
                          "the five-test Holm family with the larger component p-value.",
                tests=hypothesis_table(costs,anchor,eligible),
                contrasts=tables, membership=[
                    dict(zip((*key_fields[:4],"deployment","phase"),k), rows=int(v[-1]),
                         **dict(zip(RECOVERY,v[:-1]/v[-1]))) for k,v in sorted(rec.items())],
                checkpoint_sha256=checkpoint_hashes, dev_world_seed=DEV_WORLD_SEED, test_world_seed=TEST_WORLD_SEED,
                bootstrap_seed=5001, sign_flip_seed=5002, bootstrap_replicates=10000, monte_carlo_flips=100000)


if __name__ == "__main__":
    run_cli("fresh_e1_e2", worker, configure=configure, report=report)
