"""Closed-loop validation and holdout replay of frozen B2 beliefs and public maps.

All trigger rules share the same route library, local object ordering, physical
world, and episode-level nonresponse uniform. Private truths enter the sensor,
simulated answer and evaluation metrics only after the corresponding decision.
"""
import numpy as np

from .voi_query_planner import (
    condition, independent_belief, make_routes, run_policy_sweep, score_queries,
)

COSTS = {"unit_check": (1, 1.5, 2, 3, 4), "room_travel": (2, 4, 6, 8, 12)}
VOI_GRID = {
    "unit_check": (-1, 0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 1e5),
    "room_travel": (-1, 0, 2, 4, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 1e5),
}
ENTROPY_GRID = (-1, 0, .04, .08, .12, .16, .25, .32, .4, .5, .6, .8, 1, 1.30, 1e5)
NONRESPONSE = (.2, .4)
SLATE = "slate_entropy_15"
BELIEF_METHODS = ("clean_flow", "clean_flow_shuffled", "clean_ar", "clean_ar_shuffled",
                  "vanilla_blind_flow", "vanilla_blind_ar", "blind_chow_liu", "blind_bayesian")
AUDIT_METHODS = ("clean_flow", "clean_flow_shuffled", "exact_product",
                 "blind_bayesian", "blind_chow_liu")


def grid_for(method, mode):
    return ENTROPY_GRID if method == SLATE else VOI_GRID[mode]


def _episode_result(episode, uniform):
    if not 0 <= uniform < 1:
        raise ValueError("Stage 2 requires one uniform in [0,1) per episode")
    if set(episode["beliefs"]) != set(BELIEF_METHODS):
        raise ValueError("Stage 2 requires the eight frozen B2 beliefs")
    row = {key: episode[key] for key in ("house", "step", "seed", "family", "timing")}
    row.update(unknown_u=float(uniform), methods={})
    return row


def _arms(method):
    return (method, SLATE) if method == "clean_flow" else (method,)


def _rule(method):
    return "entropy" if method == SLATE else "voi"


def _run(belief, truth, dist, policies, plan, env, uniform, *, trace=False):
    return run_policy_sweep(belief, truth, dist, belief.product.shape[1], policies=policies,
                            inspect_cost=1., p_unknown=plan, p_env=env, unknown_u=uniform,
                            return_trace=trace)


def _outcome(row):
    result = {key: row[key] for key in ("asks", "ask_object", "ask_visit", "ask_voi", "ask_entropy",
                                       "ask_answer", "travel_meters", "visits", "total_cost", "found_all")}
    result["unknown"] = bool(result["asks"] and result["ask_answer"] < 0)
    result["trigger_signature"] = [result[key] for key in ("asks", "ask_object", "ask_visit")]
    if not result["found_all"]:
        raise RuntimeError("Physical retrieval did not finish")
    return result


def _hub(base, forced):
    if forced["asks"] != 1 or forced["ask_visit"] != 0 or forced["ask_answer"] < 0:
        raise RuntimeError("Hub calibration requires one accurate, free question before navigation")
    return dict(object=forced["ask_object"], free_voi=forced["ask_voi"],
                realized_saving=base["total_cost"] - forced["total_cost"],
                forced_cost=forced["total_cost"], no_ask_cost=base["total_cost"])


def validation_replay(episode, maps, unknown_u):
    """Return fifteen equal-budget closed-loop outcomes per validation trigger grid.

    Grid rows have zero question charge. Add c*asks to each physical cost when
    fitting a price-specific lock; this is the exact same trajectory at price c.
    The first VoI threshold forces j*=argmax V_j at the hub, providing an
    uncensored realized-versus-predicted diagnostic without a second simulation.
    """
    out = _episode_result(episode, unknown_u)
    for method, belief in episode["beliefs"].items():
        arms = _arms(method)
        for name in arms:
            out["methods"][name] = {}
        for mode in COSTS:
            policies = {"base": ("none", 0., 0.)}
            for name in arms:
                policies.update({(name, i): (_rule(name), 0., threshold)
                                 for i, threshold in enumerate(grid_for(name, mode))})
                out["methods"][name][mode] = {"grid": {}}
            plans = (0., *NONRESPONSE) if mode == "room_travel" else (0.,)
            for plan in plans:
                sweep = _run(belief, episode["truth"], maps[mode], policies, plan, plan, unknown_u)
                for name in arms:
                    point = out["methods"][name][mode]
                    point["grid"][str(plan)] = [_outcome(sweep[name, i])
                                                for i in range(len(grid_for(name, mode)))]
                    if plan == 0:
                        point["no_ask"] = _outcome(sweep["base"])
                        if name != SLATE:
                            point["hub"] = _hub(sweep["base"], sweep[name, 0])
    return out


def _locked_policies(arms, mode, prices, plan, locks):
    policies = {"base": ("none", 0., 0.)}
    for name in arms:
        for c in prices:
            locked = locks[name][mode][str(plan)][str(c)]
            if locked not in grid_for(name, mode):
                raise ValueError(f"Threshold {locked} for {name}/{mode} is outside the validation grid")
            policies[name, "calibrated", c] = (_rule(name), c, locked)
            if name != SLATE:
                policies[name, "raw", c] = ("voi", c, c)
    return policies


def _costed_outcome(row, price):
    result = _outcome(row)
    physical = result["travel_meters"] + result["visits"]
    if not np.isclose(physical + price * result["asks"], result["total_cost"], atol=1e-10, rtol=0):
        raise ArithmeticError("Reported cost is inconsistent with physical movement and paid attempts")
    return result


def _main_panel(sweep, name, prices):
    panel = {"no_ask": _outcome(sweep["base"])}
    rules = ("calibrated",) if name == SLATE else ("raw", "calibrated")
    for rule in rules:
        panel[rule] = {str(c): _costed_outcome(sweep[name, rule, c], c) for c in prices}
    if name != SLATE:
        panel["hub"] = _hub(sweep["base"], sweep["hub"])
    return panel


def _robust_panel(sweep, name, plan, env, nominal):
    row = dict(planner_p=plan, env_p=env, no_ask=_outcome(sweep["base"]))
    for rule in ("calibrated",) if name == SLATE else ("raw", "calibrated"):
        outcome = _costed_outcome(sweep[name, rule, 6], 6)
        if plan == 0 and outcome["trigger_signature"] != nominal[rule]["6"]["trigger_signature"]:
            raise AssertionError("The nonresponse environment changed a pre-answer decision")
        row[rule] = outcome
    if row["no_ask"] != nominal["no_ask"]:
        raise AssertionError("Nonresponse changed an arm that never asks")
    return row


def exact_product(belief):
    """Independent control on the final smoothed physical marginals."""
    q, r = belief.product.shape
    sites = np.broadcast_to(np.arange(r), (q, r))
    return independent_belief(belief.marginals(), sites, np.ones((q, r), dtype=bool), r,
                              floor=0., legal_sites=belief.legal_sites)


def audit_visit(belief, truth, site, coupled, *, family, query=None):
    """Condition on the owner's single physical hit/miss and evaluate other objects."""
    q, r = belief.product.shape
    legal = belief.legal_sites
    if legal is None or site < 0 or site >= r or legal[:, site].sum() != 1:
        raise ValueError("A B2 audit site must have exactly one owner")
    owner = int(np.flatnonzero(legal[:, site])[0])
    truth = np.asarray(truth)
    query = np.arange(q) if query is None else np.asarray(query)
    coupled = np.asarray(coupled, dtype=bool)
    if truth.shape != (q,) or query.shape != (q,) or coupled.shape != (q,):
        raise ValueError("Truth, query IDs and coupling labels must follow the query ordering")
    hit = bool(truth[owner] == site)
    evidence = np.ones((q, r), dtype=bool)
    evidence[:, site] = False
    if hit:
        evidence[owner] = False
        evidence[owner, site] = True
    _, after = condition(belief, evidence)
    if after is None:
        raise ValueError("First physical observation has zero probability under the frozen belief")
    peers = np.flatnonzero(np.arange(q) != owner)
    p, post = belief.marginals(), after.marginals()
    before_truth = p[peers, truth[peers]]
    after_truth = post[peers, truth[peers]]
    if np.any(before_truth <= 0) or np.any(after_truth <= 0):
        raise ValueError("A nonowner truth has zero probability under the frozen B2 smoothers")
    types = ["C" if x else "I" for x in coupled]
    return dict(site=int(site), owner=owner, owner_id=int(query[owner]), hit=hit,
                peer_ids=query[peers].tolist(), peer_indices=peers.tolist(),
                peer_types=[f"{types[owner]}->{types[i]}" if family == "mixed" else None for i in peers],
                tv=(.5 * np.abs(post[peers] - p[peers]).sum(axis=1)).tolist(),
                log_gain=(np.log(after_truth) - np.log(before_truth)).tolist())


def _first_site(belief, dist):
    q, r = belief.product.shape
    unfound = np.ones(q, dtype=bool)
    routes = make_routes(belief, r, unfound, np.zeros(r, dtype=bool), dist)
    scores = score_queries(belief, routes, r, unfound, dist)
    return int(routes[scores.best_route, 0])


def first_visit_audit(episode, maps, first_sites=None):
    """Compare identical clean-Flow first-site evidence and each model's own site."""
    beliefs = {name: episode["beliefs"][name] for name in AUDIT_METHODS if name != "exact_product"}
    beliefs["exact_product"] = exact_product(beliefs["clean_flow"])
    records = []
    for mode in COSTS:
        own = dict(first_sites[mode]) if first_sites is not None else {}
        for name in AUDIT_METHODS:
            if name not in own:
                own[name] = _first_site(beliefs[name], maps[mode])
        common_site = own["clean_flow"]
        for name in AUDIT_METHODS:
            by_site = {}
            for site_policy, site in (("common", common_site), ("own", own[name])):
                if site not in by_site:
                    by_site[site] = audit_visit(beliefs[name], episode["truth"], site, episode["coupled"],
                                                family=episode["family"], query=episode.get("query"))
                audit = by_site[site]
                if name in ("exact_product", "blind_bayesian") and max(audit["tv"]) >= 1e-12:
                    raise ArithmeticError("An independent control shifted a nonowner marginal")
                records.append(dict(mode=mode, method=name, site_policy=site_policy, **audit))
    return records


def test_replay(episode, maps, unknown_u, thresholds):
    """Evaluate locked policies, distinguish planner discount from simulator refusal."""
    out = _episode_result(episode, unknown_u)
    out["robust"] = {}
    first_sites = {mode: {} for mode in COSTS}
    for method, belief in episode["beliefs"].items():
        arms = _arms(method)
        for name in arms:
            out["methods"][name] = {}
            out["robust"][name] = {}
        for mode, prices in COSTS.items():
            policies = _locked_policies(arms, mode, prices, 0., thresholds)
            policies["hub"] = ("voi", 0., -1.)
            need_first_visit = method in AUDIT_METHODS
            sweep = _run(belief, episode["truth"], maps[mode], policies, 0., 0., unknown_u,
                         trace=need_first_visit)
            if need_first_visit:
                first_sites[mode][method] = int(sweep["base"]["trace"][0]["pos"])
            for name in arms:
                out["methods"][name][mode] = _main_panel(sweep, name, prices)
        mode = "room_travel"
        for env in NONRESPONSE:
            for label, plan in (("matched", env), ("shifted", 0.)):
                policies = _locked_policies(arms, mode, (6,), plan, thresholds)
                sweep = _run(belief, episode["truth"], maps[mode], policies, plan, env, unknown_u)
                for name in arms:
                    out["robust"][name][f"{label}_{env}"] = _robust_panel(
                        sweep, name, plan, env, out["methods"][name][mode])
    out["audit"] = first_visit_audit(episode, maps, first_sites)
    return out


# Imported into pytest modules as a replay function, not a fixture-based test.
test_replay.__test__ = False
