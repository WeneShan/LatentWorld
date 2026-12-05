"""Paired, household-clustered analyses for the frozen B2 Stage 2 replay."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from math import isclose

from .b2_stage2_replay import COSTS as PRICES
COMPONENTS = ("total_cost", "travel_meters", "visits", "ask_rate", "ask_cost")
PRIMARY = ("raw_minus_calibrated", "no_ask_minus_calibrated", "calibrated_DiD")
RESAMPLE_SEED = 20261205


def _atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _identity(row):
    return int(row["house"]), int(row["step"]), int(row["seed"])


def _hub_points(rows, split):
    points = defaultdict(list)
    expected_methods = None
    identities = set()
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"Expected {split}-only calibration rows")
        identity = _identity(row)
        if identity in identities:
            raise ValueError("Duplicate hub observation")
        identities.add(identity)
        if expected_methods is None:
            expected_methods = set(row["methods"])
        if set(row["methods"]) != expected_methods:
            raise ValueError("Hub calibration predictor panel changed")
        for method, modes in row["methods"].items():
            if set(modes) != set(PRICES):
                raise ValueError("Incomplete map coverage for hub calibration")
            for mode, arm in modes.items():
                if method != "slate_entropy_15" and "hub" not in arm:
                    raise ValueError(f"Missing hub point for {method}/{mode}")
                if "hub" in arm:
                    h = arm["hub"]
                    x, y = float(h["free_voi"]), float(h["realized_saving"])
                    if not np.isfinite((x, y)).all() or x < -1e-8:
                        raise ValueError("Invalid hub predicted VoI or realized saving")
                    if not np.isclose(h["no_ask_cost"] - h["forced_cost"], y):
                        raise ValueError("Hub saving must subtract the cost of the free forced-question route")
                    points[method, mode].append((*identity, x, y, int(h["object"]),
                                                 float(h["no_ask_cost"]), float(h["forced_cost"])))
    return points


def freeze_bin_edges(validation_rows):
    """Nine interior decile cutpoints per predictor and map, pooled over validation seed–tasks."""
    edges = {}
    for (method, mode), records in _hub_points(validation_rows, "val").items():
        values = np.array([r[3] for r in records])
        edges.setdefault(method, {})[mode] = np.quantile(values, np.arange(1, 10)/10).tolist()
    if not edges:
        raise ValueError("No validation hub observations")
    return edges


def _midranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    # Every equal-value block receives its average one-based rank.
    return (np.cumsum(counts) - (counts-1)*.5)[inverse]


def _safe_corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _calibration(points, edges):
    result = {}
    for (method, mode), records in points.items():
        cuts = np.array(edges[method][mode], dtype=float)
        if cuts.shape != (9,) or not np.isfinite(cuts).all() or (np.diff(cuts) < 0).any():
            raise ValueError("Expected nine finite nondecreasing validation cutpoints")
        x, y = np.asarray(records, dtype=float)[:, 3:5].T
        assignments = np.searchsorted(cuts, x, side="right")
        bins = []
        for i in range(10):
            use = assignments == i
            bins.append(dict(bin=i+1, count=int(use.sum()), predicted=float(x[use].mean()) if use.any() else None,
                             realized=float(y[use].mean()) if use.any() else None))
        slope = float(np.dot(x-x.mean(), y-y.mean()) / np.dot(x-x.mean(), x-x.mean())) if np.ptp(x) else None
        result.setdefault(method, {})[mode] = dict(
            n=len(x), bins=bins, points=records,
            mean_predicted=float(x.mean()), mean_realized=float(y.mean()),
            predicted_minus_realized=float((x-y).mean()), mae=float(np.mean(np.abs(x-y))),
            rmse=float(np.sqrt(np.mean((x-y)**2))), pearson=_safe_corr(x, y),
            spearman=_safe_corr(_midranks(x), _midranks(y)), ols_slope=slope,
            ols_intercept=float(y.mean()-slope*x.mean()) if slope is not None else None)
    return result


class _Book:
    """Accumulate metric numerators and denominators for each household in a single tape pass."""
    def __init__(self):
        self.data = defaultdict(dict)
        self.families = {}

    def add(self, key, house, total, count=1):
        cell = self.data[key]
        if house not in cell:
            cell[house] = [0., 0.]
        cell[house][0] += total
        cell[house][1] += count

    def add_vector(self, path, house, values):
        for label, value in zip(COMPONENTS, values, strict=True):
            self.add((*path, label), house, value)

    def summarize(self, reps):
        houses = sorted(self.families)
        positions = {house: i for i, house in enumerate(houses)}
        families = np.array([self.families[house] for house in houses])
        rng = np.random.default_rng(RESAMPLE_SEED)
        # Shared household multiplicities preserve every policy and price pairing.
        w = np.zeros((reps, len(houses)), dtype=np.float64)
        for family in sorted(set(families)):
            ix = np.flatnonzero(families == family)
            w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1./len(ix)), size=reps)
        out = {}
        keys = sorted(self.data)
        for start in range(0, len(keys), 64):
            batch = keys[start:start+64]
            numer = np.zeros((len(houses), len(batch)))
            denom = np.zeros_like(numer)
            for j, key in enumerate(batch):
                for house, (total, count) in self.data[key].items():
                    numer[positions[house], j] = total
                    denom[positions[house], j] = count
            boot_denom = w @ denom
            draws = np.divide(w @ numer, boot_denom, out=np.full_like(boot_denom, np.nan), where=boot_denom > 0)
            for j, key in enumerate(batch):
                count = denom[:, j].sum()
                mean = float(numer[:, j].sum() / count) if count else None
                valid = draws[:, j][np.isfinite(draws[:, j])]
                ci = np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None]
                entry = dict(mean=mean, ci95=ci, n=int(count), households=int((denom[:, j] > 0).sum()))
                if key[0] == "primary":
                    if len(valid) != reps or mean is None:
                        raise ValueError("Incomplete primary test")
                    centered = np.abs(valid-mean)
                    entry["p_centered"] = float((1 + np.count_nonzero(centered >= np.nextafter(abs(mean), -np.inf)))
                                                / (reps+1))
                branch = out
                for segment in key[:-1]:
                    branch = branch.setdefault(segment, {})
                branch[key[-1]] = entry
        return out


def _holm(primary):
    if set(primary) != set(PRIMARY):
        raise ValueError("Primary family must consist of exactly three prespecified tests")
    ordered = sorted(primary, key=lambda name: primary[name]["p_centered"])
    running = 0.
    for i, name in enumerate(ordered):
        running = max(running, (len(ordered)-i)*primary[name]["p_centered"])
        primary[name]["p_holm"] = min(1., running)
        primary[name]["reject_holm_05"] = running <= .05


def _cost(outcome, price):
    asks, visits = outcome["asks"], outcome["visits"]
    meters, cost = outcome["travel_meters"], outcome["total_cost"]
    if (asks not in (0, 1) or visits < 0 or meters < 0 or not outcome.get("found_all", True) or
            not isclose(cost, meters+visits+price*asks, rel_tol=1e-10, abs_tol=1e-8)):
        raise ValueError("Invalid physical outcome or question charge")
    return np.array([cost, meters, visits, asks, price*asks])


def _paired_panel(book, row):
    house, _, _ = _identity(row)
    for mode, prices in PRICES.items():
        for c in prices:
            price = str(c)
            panels = {}
            for method, modes in row["methods"].items():
                arm = modes[mode]
                policies = dict(no_ask=_cost(arm["no_ask"], 0),
                                calibrated=_cost(arm["calibrated"][price], c))
                if "raw" in arm:
                    policies["raw"] = _cost(arm["raw"][price], c)
                panels[method] = policies
            for method, policies in panels.items():
                path = ("panels", mode, price, method)
                cal = policies["calibrated"]
                for name, vector in policies.items():
                    book.add_vector((*path, name), house, vector)
                book.add_vector((*path, "no_ask_minus_calibrated"), house, policies["no_ask"]-cal)
                if "raw" in policies:
                    book.add_vector((*path, "raw_minus_calibrated"), house, policies["raw"]-cal)
                book.add_vector((*path, "calibrated_minus_clean_flow"), house,
                                cal-panels["clean_flow"]["calibrated"])
            for method in ("clean_flow", "clean_ar"):
                a, b = panels[method], panels[method+"_shuffled"]
                did = (a["no_ask"]-a["calibrated"]) - (b["no_ask"]-b["calibrated"])
                book.add_vector(("panels", mode, price, method, "calibrated_DiD"), house, did)
                if (mode, c, method) == ("room_travel", 6, "clean_flow"):
                    values = (a["raw"][0]-a["calibrated"][0], a["no_ask"][0]-a["calibrated"][0], did[0])
                    for key, value in zip(PRIMARY, values, strict=True):
                        book.add(("primary", key), house, value)
                        for family, timing in ((row["family"], row["timing"]), (row["family"], "all"),
                                               ("all", row["timing"])):
                            book.add(("primary_subgroups", family, timing, key), house, value)


def _nonresponse(book, row):
    house = int(row["house"])
    # The base run is the p_plan=p_env=0 member of the same paired replay.
    outcomes = {}
    for method, modes in row["methods"].items():
        base = modes["room_travel"]
        groups = {"matched_0.0": dict(planner_p=0., env_p=0., no_ask=base["no_ask"],
                                     calibrated=base["calibrated"]["6"])}
        if "raw" in base:
            groups["matched_0.0"]["raw"] = base["raw"]["6"]
        groups.update(row["robust"].get(method, {}))
        if set(groups) != {"matched_0.0", "matched_0.2", "matched_0.4", "shifted_0.2", "shifted_0.4"}:
            raise ValueError("Incomplete nonresponse scenario panel")
        for scenario, arm in groups.items():
            p = float(arm["planner_p"])
            env = float(arm["env_p"])
            if scenario != ("matched_" if p == env else "shifted_") + str(env) or p not in (0., env):
                raise ValueError("Nonresponse probabilities disagree with scenario")
            for policy in ("no_ask", "calibrated", "raw"):
                if policy not in arm:
                    continue
                out = arm[policy]
                v = _cost(out, 6.)
                unknown = int(out.get("unknown", False))
                if unknown != int(bool(v[3]) and row["unknown_u"] < env):
                    raise ValueError("An unanswered query must be charged and share the environment coin")
                path = ("nonresponse", scenario, method, policy)
                for key, val in zip(COMPONENTS, v, strict=True):
                    book.add((*path, key), house, val)
                book.add((*path, "unknown_per_task"), house, unknown)
                book.add((*path, "unknown_given_ask"), house, unknown, v[3])
                outcomes[scenario, method, policy] = (v, p, env)
    for (scenario, method, policy), (v, _, _) in outcomes.items():
        path = ("nonresponse", scenario, method, policy)
        nominal = outcomes["matched_0.0", method, policy][0]
        book.add((*path, "cost_minus_p0"), house, v[0]-nominal[0])
        if scenario.startswith("shifted_"):
            matched = outcomes[scenario.replace("shifted_", "matched_"), method, policy][0]
            book.add((*path, "shifted_minus_matched_cost"), house, v[0]-matched[0])
        if policy != "calibrated":
            continue
        base = outcomes[scenario, method, "no_ask"][0]
        book.add((*path, "no_ask_minus_calibrated"), house, base[0]-v[0])
        if (scenario, method, "raw") in outcomes:
            book.add((*path, "raw_minus_calibrated"), house, outcomes[scenario, method, "raw"][0][0]-v[0])
        if (scenario, "clean_flow", "calibrated") in outcomes:
            delta = v[0] - outcomes[scenario, "clean_flow", "calibrated"][0][0]
            book.add((*path, "calibrated_minus_clean_flow"), house, delta)


def _shift_audit(book, row):
    house, family, timing = int(row["house"]), row["family"], row["timing"]
    common = {}
    for audit in row["audit"]:
        method, mode, policy = audit["method"], audit["mode"], audit["site_policy"]
        hit = bool(audit["hit"])
        tv = np.asarray(audit["tv"], dtype=float)
        gain = np.asarray(audit["log_gain"], dtype=float)
        peer_ids = tuple(audit["peer_ids"])
        if (len(set(peer_ids)) != 5 or len(tv) != 5 or audit["owner_id"] in peer_ids or tv.shape != gain.shape
                or tv.ndim != 1 or not np.isfinite(tv).all() or not np.isfinite(gain).all()
                or np.any(tv < -1e-10) or np.any(tv > 1.+1e-10)):
            raise ValueError("Invalid first-visit peer audit")
        strata = [("overall", np.arange(len(tv))), (f"{family}/{timing}/{'hit' if hit else 'miss'}",
                                                     np.arange(len(tv)))]
        if family == "mixed":
            directions = np.asarray(audit["peer_types"])
            if directions.shape != tv.shape or not set(directions) <= {"C->C", "C->I", "I->C", "I->I"}:
                raise ValueError("Invalid mixed-family owner to peer classification")
            for direction in ("C->C", "C->I", "I->C", "I->I"):
                ix = np.flatnonzero(directions == direction)
                strata.append((f"mixed/{direction}", ix))
                strata.append((f"mixed/{timing}/{'hit' if hit else 'miss'}/{direction}", ix))
        for stratum, use in strata:
            path = ("first_visit", policy, mode, method, stratum)
            book.add((*path, "tv"), house, float(tv[use].sum()), len(use))
            book.add((*path, "log_gain"), house, float(gain[use].sum()), len(use))
            book.add((*path, "hit_rate"), house, int(hit and len(use) > 0), int(len(use) > 0))
        if policy == "common":
            common[mode, method] = (audit["site"], audit["owner"], hit,
                                    {j: (t, g) for j, t, g in zip(peer_ids, tv, gain, strict=True)})
    for mode in PRICES:
        base = common[mode, "clean_flow"]
        if any(arm[:3] != base[:3] or set(arm[3]) != set(base[3])
               for (map_name, _), arm in common.items() if map_name == mode):
            raise ValueError("Common first-visit audits must use identical physical evidence for every predictor")
        for method in ("clean_flow", "clean_ar"):
            if (mode, method) not in common or (mode, method+"_shuffled") not in common:
                continue
            a, b = common[mode, method], common[mode, method+"_shuffled"]
            if a[:3] != b[:3] or set(a[3]) != set(b[3]):
                raise ValueError("Matched first-visit contrast changed the physical site or peer set")
            delta = np.array([np.subtract(a[3][j], b[3][j]) for j in a[3]])
            for k, name in enumerate(("tv", "log_gain")):
                path = ("first_visit", "common_paired_minus_shuffled", mode, method, "overall", name)
                book.add(path, house, float(delta[:, k].sum()), len(delta))


def _append_hub(points, row):
    for key, batch in _hub_points((row,), "test").items():
        points[key].extend(batch)


def _format(record):
    mean, (lo, hi) = record["mean"], record["ci95"]
    if mean is None:
        return "n/a"
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def _report(summary, cal, nonresponse, shift, smoke):
    title = "Benchmark 2 Stage 2 CPU smoke test" if smoke else "Benchmark 2 Stage 2 held-out calibration"
    lines = [f"# {title}", "",
             f"{summary['households']} test households, {summary['unique_tasks']} tasks and "
             f"{summary['paired_records']} paired seed–tasks. Positive primary contrasts favor "
             "validation-calibrated Clean Flow. Costs include travel, one unit per physical "
             "inspection, and the charged question price, including unanswered questions.", "",
             "## Primary room-travel tests at price 6", "",
             "| Paired contrast | Mean [95% CI] | Centered p | Holm p |",
             "|---|---:|---:|---:|"]
    for label in PRIMARY:
        row = summary["primary"][label]
        lines.append(f"| {label} | {_format(row)} | {row['p_centered']:.5f} | {row['p_holm']:.5f} |")
    lines += ["", f"Intervals use {summary['bootstrap']['replicates']:,} household resamples stratified "
              "by dynamics family. Steps and forecast seeds stay together within each sampled household. "
              "Multiplicity correction covers these three tests.", ""]
    if smoke:
        lines += ["The smoke panel checks execution and arithmetic. Its sample size supports no publication inference.", ""]
    lines += ["## Navigation and questioning", "",
              "| Map | Price | Method | No-ask cost | Raw cost | Calibrated cost [95% CI] | "
              "Ask rate | Walk (m) | Inspections | Calibrated cost minus Clean Flow [95% CI] |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, prices in PRICES.items():
        for price in prices:
            panels = summary["panels"][mode][str(price)]
            for name, panel in sorted(panels.items()):
                arm = panel["calibrated"]
                raw = f"{panel['raw']['total_cost']['mean']:.3f}" if "raw" in panel else "n/a"
                lines.append(f"| {mode} | {price} | {name} | {panel['no_ask']['total_cost']['mean']:.3f} | "
                             f"{raw} | {_format(arm['total_cost'])} | {arm['ask_rate']['mean']:.1%} | "
                             f"{arm['travel_meters']['mean']:.3f} | {arm['visits']['mean']:.3f} | "
                             f"{_format(panel['calibrated_minus_clean_flow']['total_cost'])} |")
    lines += ["", "| Secondary calibrated DiD | Unit price 2 [95% CI] | Room price 6 [95% CI] |",
              "|---|---:|---:|"]
    for method in ("clean_flow", "clean_ar"):
        scores = [_format(summary["panels"][m][c][method]["calibrated_DiD"]["total_cost"])
                  for m, c in (("unit_check", "2"), ("room_travel", "6"))]
        lines.append(f"| {method} | {scores[0]} | {scores[1]} |")
    lines += ["", "## Hub calibration", "",
              "The free forced question targets the object with highest predicted route saving at the hub. "
              "Decile boundaries come from validation. Tied predictions can leave bins empty. "
              "Scatter points, Pearson and Spearman correlations, and the fitted descriptive line "
              "are recorded in b2_stage2_calibration.json.", "",
              "| Split | Clean Flow map | Predicted saving | Realized saving | Mean absolute error | Pearson r |",
              "|---|---|---:|---:|---:|---:|"]
    for split in ("val", "test"):
        for mode, metrics in cal[split]["clean_flow"].items():
            rho = metrics["pearson"]
            corr = "n/a" if rho is None else f"{rho:.3f}"
            lines.append(f"| {split} | {mode} | {metrics['mean_predicted']:.3f} | "
                         f"{metrics['mean_realized']:.3f} | {metrics['mae']:.3f} | {corr} |")
    lines += ["", "## Unanswered questions at room price 6", "",
              "| Scenario | Clean Flow policy | Cost [95% CI] | Ask rate | Unanswered among asks |",
              "|---|---|---:|---:|---:|"]
    for scenario, methods in nonresponse["scenarios"].items():
        for policy, metrics in methods["clean_flow"].items():
            un = metrics["unknown_given_ask"]["mean"]
            unknown = "n/a" if un is None else f"{un:.1%}"
            lines.append(f"| {scenario} | {policy} | {_format(metrics['total_cost'])} | "
                         f"{metrics['ask_rate']['mean']:.1%} | {unknown} |")
    lines += ["", "## Peer belief after the first physical visit", "",
              "The peer set excludes the site owner on both hits and misses. The common-site contrast "
              "uses the same physical outcome and peer identities. Log gain measures the change "
              "in log probability assigned to each peer's true location.", "",
              "| Site selection | Model | Room-travel mean TV [95% CI] | Mean log gain [95% CI] | Peer observations |",
              "|---|---|---:|---:|---:|"]
    for policy, modes in shift["groups"].items():
        for method, strata in modes["room_travel"].items():
            metrics = strata["overall"]
            lines.append(f"| {policy} | {method} | {_format(metrics['tv'])} | "
                         f"{_format(metrics['log_gain'])} | {metrics['tv']['n']} |")
    return "\n".join(lines) + "\n"


def write_reports(root, validation_rows, test_rows, locks, *, smoke=False):
    """Read the test tape once. Every cost contrast is formed before household resampling."""
    edges = locks["calibration_bin_edges"]
    validation = _hub_points(validation_rows, "val")
    cal = dict(edges_source="validation only, pooled over seeds for each predictor and cost mode",
               edges=edges, bins="left closed, right open; repeated edges retained; end bins open-ended",
               point_columns=["house", "step", "seed", "predicted_free_voi", "realized_physical_saving",
                              "object_j_star", "no_ask_physical_cost", "forced_physical_cost"],
               val=_calibration(validation, edges))
    validation_houses = {record[0] for records in validation.values() for record in records}
    if not validation_houses:
        raise ValueError("Empty validation calibration panel")
    for (method, mode), records in validation.items():
        cuts = np.quantile([row[3] for row in records], np.arange(1, 10)/10)
        if not np.array_equal(cuts, edges[method][mode]):
            raise ValueError("Calibration lock differs from validation decile cuts")
    book = _Book()
    points = defaultdict(list)
    panel = defaultdict(set)
    methods = None
    for row in test_rows:
        house, step, seed = _identity(row)
        if house in validation_houses or (step, seed) in panel[house]:
            raise ValueError("Overlapping test/validation households or repeated test observation")
        if methods is None:
            methods = set(row["methods"])
        if set(row["methods"]) != methods or book.families.setdefault(house, row["family"]) != row["family"]:
            raise ValueError("Paired method panel or household family changed")
        panel[house].add((step, seed))
        _paired_panel(book, row)
        _nonresponse(book, row)
        _shift_audit(book, row)
        _append_hub(points, row)
    if not panel or len({frozenset(identities) for identities in panel.values()}) != 1:
        raise ValueError("Incomplete paired household, step and seed panel")
    if not smoke:
        expected = {(t, s) for t in (9,10,29,30,59,60) for s in (41,42,43)}
        if (set(panel) != set(range(7900000, 7900192)) or next(iter(panel.values())) != expected or
                sorted(Counter(book.families.values()).values()) != [64,64,64]):
            raise ValueError("Stage 2 formal inference requires the registered 192 new households, six times and three seeds")
    reps = 64 if smoke else 10_000
    data = book.summarize(reps)
    _holm(data["primary"])
    summary = dict(households=len(panel), unique_tasks=sum(len({t for t,_ in ids}) for ids in panel.values()),
                   paired_records=sum(map(len, panel.values())), family_counts=dict(Counter(book.families.values())),
                   primary=data["primary"], panels=data["panels"], primary_subgroups=data["primary_subgroups"],
                   bootstrap=dict(unit="household", stratify="family", replicates=reps, seed=RESAMPLE_SEED,
                                  ci="percentile 2.5%,97.5%", p="two-sided centered, add-one correction",
                                  holm_family=list(PRIMARY)))
    cal["test"] = _calibration(points, edges)
    if set(points) != set(validation):
        raise ValueError("Hub calibration model or map missing in validation/test")
    nonresponse = dict(mode="room_travel", price=6, scenarios=data["nonresponse"],
                       matched="planner uses the environment's nonresponse probability",
                       shifted="environment probability changes, planner retains its p=0 rule")
    shifts = dict(groups=data["first_visit"], peer_count="tv.n and log_gain.n",
                  inspected_visits="hit_rate.n", strata="family/timing/hit or miss and mixed owner->peer roles")
    dest = Path(root)
    for name, obj in (("paired_summary", summary), ("calibration", cal), ("nonresponse", nonresponse),
                      ("first_visit_shift", shifts)):
        _atomic(dest / f"b2_stage2_{name}.json", json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                                                         allow_nan=False) + "\n")
    _atomic(dest / "b2_stage2_report.md", _report(summary, cal, nonresponse, shifts, smoke))
    return summary
