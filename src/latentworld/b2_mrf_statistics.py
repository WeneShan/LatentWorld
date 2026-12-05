"""Household-paired analysis of the B2 exact MRF comparison and blocked Q12 replay."""
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path

import numpy as np

from .b2_stage2_statistics import RESAMPLE_SEED, _Book, _atomic, _format
from .complex_graphical import binary_auroc_auprc

UNGATED = "exact_mrf_ungated"
SELECTIVE = "exact_mrf_selective"
FLOW = "clean_flow"
VANILLA = "vanilla_blind_flow"
BLOCK = "block_product"
PRIMARY = ("q6_ungated_minus_selective", "q6_ungated_minus_clean_flow",
           "q12_vanilla_minus_clean_flow")


def _holm(primary):
    """Step-down Holm adjusted, two-sided p-values for the three prespecified room costs."""
    if set(primary) != set(PRIMARY):
        raise ValueError("The MRF/Q12 primary family must have exactly three comparisons")
    ordered = sorted(primary, key=lambda k: primary[k]["p_centered"])
    adjusted = 0.
    for i, k in enumerate(ordered):
        adjusted = min(1., max(adjusted, (len(ordered)-i)*primary[k]["p_centered"]))
        primary[k].update(p_holm=adjusted, reject_holm_05=adjusted <= .05)


def _contrasts(row):
    panels = row["panels"]

    def room(panel, method):
        return panels[panel]["methods"][method]["modes"]["room_travel"]["total_cost"]

    a_ug, a_sel, a_flow = (room("a", name) for name in (UNGATED, SELECTIVE, FLOW))
    q12_gap = room("q12", VANILLA) - room("q12", FLOW)
    q6a_gap = room("a", VANILLA) - a_flow
    q6b_gap = room("b", VANILLA) - room("b", FLOW)
    secondary = dict(q6_selective_minus_clean_flow=a_sel-a_flow,
                     q12_block_product_minus_clean_flow=room("q12", BLOCK)-room("q12", FLOW),
                     q12_vanilla_minus_clean_per_target=q12_gap/12.,
                     combined_q6_vanilla_minus_clean_per_target=(q6a_gap+q6b_gap)/12.,
                     per_target_gap_interaction=(q12_gap-q6a_gap-q6b_gap)/12.)
    shared = set.intersection(*(set(panel["methods"]) for panel in panels.values()))
    changes = {m: (room("q12", m)-room("a", m)-room("b", m))/12. for m in sorted(shared)}
    for method, change in changes.items():
        secondary["per_target_change_"+method] = change
        if method not in (FLOW, VANILLA):
            secondary["gap_interaction_"+method+"_minus_clean_flow"] = change-changes[FLOW]
    return dict(zip(PRIMARY, (a_ug-a_sel, a_ug-a_flow, q12_gap))), secondary


def _forecast_and_navigation(book, house, panel_key, panel):
    for method, output in panel["methods"].items():
        base = ("panels", panel_key, method)
        required = {"joint_nll", "joint_brier", "single_top1"}
        if not required <= output["forecast"].keys():
            raise ValueError("Missing deployed forecast metric")
        if method in (UNGATED, SELECTIVE) and panel_key in ("a", "b") and not output.get("exact"):
            raise ValueError("Missing exact MRF proper score")
        for group in ("forecast", "exact"):
            if group not in output:
                continue
            for key, value in output[group].items():
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite {method} {group}/{key}")
                book.add((*base, group, key), house, float(value))
        expected = {"room_travel"} if panel_key == "q12" else {"room_travel", "unit_check"}
        if set(output["modes"]) != expected:
            raise ValueError("Missing or unexpected physical cost mechanism")
        for mode, result in output["modes"].items():
            meters, visits, cost = (result[key] for key in ("travel_meters", "visits", "total_cost"))
            if (not result["found_all"] or result.get("asks", 0) or meters < 0 or visits < 1
                    or not isclose(cost, meters+visits, rel_tol=1e-10, abs_tol=1e-8)
                    or (mode == "unit_check" and meters != 0)):
                raise ValueError("Inconsistent no-ask physical retrieval cost")
            for key in ("travel_meters", "visits", "total_cost"):
                book.add((*base, mode, key), house, float(result[key]))


class _Edges:
    """Average identical physical edges across forecast seeds before ranking them."""
    def __init__(self):
        self.mixed = {}
        self.counts = defaultdict(Counter)

    def add(self, book, row, panel_key, panel, block_a):
        edge = panel["edges"]
        q = np.asarray(panel["query"])
        n = len(q)
        if n != (12 if panel_key=="q12" else 6) or len(set(q.tolist())) != n:
            raise ValueError("Invalid query size or object identities")
        i, j = np.asarray(edge["i"], dtype=int), np.asarray(edge["j"], dtype=int)
        if (set(zip(i.tolist(), j.tolist())) != set(zip(*np.triu_indices(n, k=1))) or
                len(i) != n*(n-1)//2):
            raise ValueError("Edge panel must contain every upper-triangle pair exactly once")
        cross = np.asarray(edge["cross"], dtype=bool)
        is_a = np.isin(q, list(block_a))
        if not np.array_equal(cross, is_a[i] != is_a[j]):
            raise ValueError("Cross-block mask disagrees with query identities")
        support, coupled = np.asarray(panel["support"]), np.asarray(panel["coupled"], dtype=bool)
        if support.shape != (n, 4) or coupled.shape != (n,):
            raise ValueError("Missing aligned legal sites or coupling mask")
        overlap = (support[i, :, None] == support[j, None, :]).any(axis=(1, 2))
        labels = np.asarray(edge["label"], dtype=bool)
        if (not np.array_equal(overlap, edge["overlap"]) or
                not np.array_equal(labels, coupled[i] & coupled[j] & ~cross)):
            raise ValueError("Invalid public overlap mask or private coupled-edge labels")
        classes = {"within": ~cross}
        if panel_key == "q12":
            classes.update(cross_with_overlap=cross & overlap, cross_without_overlap=cross & ~overlap)
        for kind, mask in classes.items():
            self.counts[panel_key][kind] += int(mask.sum())
        house, step = int(row["house"]), int(row["step"])
        # Canonical global-object order permits equivalent query permutations across seeds.
        first, second = np.minimum(q[i], q[j]), np.maximum(q[i], q[j])
        order = np.lexsort((second, first))
        ids = tuple(zip(first[order], second[order]))
        for name, scores in edge["strengths"].items():
            strength = np.asarray(scores, dtype=float)
            if strength.shape != labels.shape or not np.isfinite(strength).all():
                raise ValueError("Incomplete edge-strength panel")
            for kind, mask in classes.items():
                path = ("edge_strengths", panel_key, name, kind)
                book.add((*path, "mean_abs"), house, float(np.abs(strength[mask]).sum()), int(mask.sum()))
            for kind, mask in (("within_true", ~cross & labels), ("within_false", ~cross & ~labels)):
                book.add(("edge_strengths", panel_key, name, kind, "mean_abs"), house,
                         float(np.abs(strength[mask]).sum()), int(mask.sum()))
            if row["family"] != "mixed" and panel_key != "q12":
                continue
            key = (panel_key, name, house, step)
            labs, within, vals = labels[order], (~cross)[order], strength[order]
            entry = self.mixed.get(key)
            if entry is None:
                self.mixed[key] = [ids, labs, within, vals.copy(), 1]
            else:
                if entry[0] != ids or not np.array_equal(entry[1], labs) or not np.array_equal(entry[2], within):
                    raise ValueError("Mismatched edge labels or task identity across seeds")
                entry[3] += vals
                entry[4] += 1

    def ranks(self, book):
        per_house = defaultdict(list)
        for (panel, method, house, _), (_, labels, within, sums, count) in self.mixed.items():
            scores = sums/count
            family = book.families[house]
            if family == "mixed":
                per_house[panel, method, "mixed_within", house].append((labels[within], scores[within]))
                if panel == "q12":
                    per_house[panel, method, "mixed_with_cross", house].append((labels, scores))
            if panel == "q12":
                for group in ("all_66", family+"_66"):
                    per_house[panel, method, group, house].append((labels, scores))
        pooled = defaultdict(list)
        for (panel, method, group, house), records in per_house.items():
            y = np.concatenate([r[0] for r in records])
            s = np.concatenate([r[1] for r in records])
            pooled[panel, method, group].append((y, s))
            if y.min() == y.max():
                continue
            auc, ap = binary_auroc_auprc(y, s)
            for name, value in (("auroc", auc), ("auprc", ap)):
                book.add(("mixed_edge_household_mean", panel, method, group, name), house, value)
        ranks = {}
        for (panel, method, group), records in pooled.items():
            y = np.concatenate([entry[0] for entry in records])
            s = np.concatenate([entry[1] for entry in records])
            auc, ap = binary_auroc_auprc(y, s) if y.min() != y.max() else (None, None)
            ranks.setdefault(panel, {}).setdefault(method, {})[group] = dict(
                auroc=auc, auprc=ap, edges=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                households=len(records))
        return ranks


def _peers(book, row, panel_key, panel, block_a):
    audit = panel["audit"]
    q = np.asarray(panel["query"])
    owners, peers = np.asarray(audit["owner_indices"], dtype=int), np.asarray(audit["peer_indices"], dtype=int)
    hits = np.asarray(audit["hits"], dtype=bool)
    is_legal = (np.asarray(panel["support"]) == audit["site"]).any(axis=1)
    if (len(owners) != (2 if panel_key=="q12" else 1) or hits.shape != owners.shape or
            set(owners) != set(np.flatnonzero(is_legal)) or
            set(peers) != set(np.flatnonzero(~is_legal)) or len(peers)+len(owners) != len(q) or
            not np.array_equal(audit["owner_ids"], q[owners]) or not np.array_equal(audit["peer_ids"], q[peers])):
        raise ValueError("First-site audit must exclude all physical site owners, including misses")
    if panel_key=="q12" and np.isin(q[owners], list(block_a)).sum() != 1:
        raise ValueError("Q12 site must have one owner in each block")
    house, family = int(row["house"]), row["family"]
    for method, output in audit["methods"].items():
        keys = ("tv", "log_gain", "cross_tv", "cross_log_gain") if panel_key=="q12" else ("tv", "log_gain")
        for key in keys:
            values = np.asarray(output[key], dtype=float)
            if values.shape != peers.shape or not np.isfinite(values).all():
                raise ValueError("Every nonowner peer must contribute one finite diagnostic")
            if key.endswith("tv") and (values.min() < -1e-10 or values.max() > 1.+1e-10):
                raise ValueError("Peer total variation is not a probability distance")
            for stratum in ("overall", f"{family}/{int(hits.sum())}_hits"):
                book.add(("peers", panel_key, method, stratum, key), house, float(values.sum()), len(peers))


def _report(summary, smoke):
    title = "B2 exact MRF and Q12 CPU smoke test" if smoke else "B2 exact MRF and Q12 paired confirmation"
    lines = [f"# {title}", "",
             f"{summary['households']} households, {summary['unique_tasks']} distinct house–time tasks, "
             f"{summary['paired_records']} seed–task records. Household bootstrap intervals preserve matching "
             "across methods, queries, times and seeds and resample within dynamics family.", "",
             "## Prespecified room-travel cost contrasts", "",
             "All three comparisons use no questions. Cost is travel in metres plus one equivalent metre "
             "per physical inspection. Q6 primary contrasts use the original registered query A. A positive "
             "difference means the method named second used less cost.", "",
             "| First minus second | Mean difference [95% CI] | Centered two-sided p | Holm p |",
             "|---|---:|---:|---:|"]
    for k in PRIMARY:
        e = summary["primary"][k]
        lines.append(f"| {k} | {_format(e)} | {e['p_centered']:.5f} | {e['p_holm']:.5f} |")
    if smoke:
        lines.extend(["", "The CPU smoke panel checks implementation and arithmetic. "
                      "Its intervals and p-values support no scientific inference."])
    lines += ["", "## Secondary comparisons", "", "| Paired room-travel contrast | Mean difference [95% CI] |",
              "|---|---:|"]
    for key, value in summary["secondary"].items():
        lines.append(f"| {key} | {_format(value)} |")
    lines += ["", "The interaction subtracts the combined A and B vanilla-minus-Clean cost gap per "
              "target from the Q12 gap per target, using the same two groups at the same household, "
              "time and seed. The block-product comparator receives the two-block partition.", "",
              "## Forecast and physical retrieval", "",
              "| Panel | Predictor | Deployed joint NLL | Deployed joint Brier | Marginal top-1 | "
              "Unit checks | Room travel (m) | Room inspections | Room total [95% CI] |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in ("a","b","q12"):
        for method, m in sorted(summary["panels"][p].items()):
            f, room = m["forecast"], m["room_travel"]
            unit = f"{m['unit_check']['visits']['mean']:.3f}" if "unit_check" in m else "n/a"
            lines.append(f"| {p} | {method} | {f['joint_nll']['mean']:.4f} | {f['joint_brier']['mean']:.6f} | "
                         f"{f['single_top1']['mean']:.1%} | {unit} | {room['travel_meters']['mean']:.3f} | "
                         f"{room['visits']['mean']:.3f} | {_format(room['total_cost'])} |")
    lines += ["", "Exact Q6 MRF scores use the normalized distribution over all 4,096 configurations. "
              "The deployed scores above use the belief given to the planner.", "",
              "| Panel | MRF | Exact joint NLL [95% CI] | Exact joint Brier [95% CI] |", "|---|---|---:|---:|"]
    for name in (UNGATED, SELECTIVE):
        ex = summary["panels"]["a"][name]["exact"]
        lines.append(f"| a | {name} | {_format(ex['joint_nll'])} | {_format(ex['joint_brier'])} |")
    lines += ["", "## Edge and first-visit audits", "",
              "Mixed-household ranking averages scores for each physical edge across seeds before "
              "computing AUROC and average precision. The table pools those distinct edge observations. "
              "Household-mean ranking estimates and their intervals are in the JSON summary. Mean absolute "
              "cross-edge strength uses model-specific units and distinguishes overlapping legal sites. "
              "The shuffled and independent Bayesian controls use pairwise mutual information of the deployed "
              "belief. All analytic Bayesian edge scores tie at zero.",
              "", "| Panel | Method | Within-block mixed AUROC | Within-block mixed AP | Positive prevalence | "
              "Cross mean absolute score, overlapping | Cross mean absolute score, disjoint |",
              "|---|---|---:|---:|---:|---:|---:|"]
    ranks = summary["mixed_edge_pooled"]
    for panel in ("a", "b", "q12"):
        for name, groups in ranks.get(panel, {}).items():
            if "mixed_within" not in groups:
                continue
            edge = groups["mixed_within"]
            strengths = summary["edge_strengths"][panel][name]
            cross = [f"{strengths[k]['mean_abs']['mean']:.5f}" if k in strengths and
                     strengths[k]['mean_abs']['mean'] is not None else "n/a"
                     for k in ("cross_with_overlap", "cross_without_overlap")]
            lines.append(f"| {panel} | {name} | {edge['auroc']:.4f} | {edge['auprc']:.4f} | "
                         f"{edge['prevalence']:.2%} | {cross[0]} | {cross[1]} |")
    lines += ["", "Q12 all-pair rankings include all 30 within-block and 36 cross-block edges. "
              "Independent-only households contain no positive edge.", "",
              "| Predictor | Family | All-pair AUROC | AP | Positive / total | Within true mean | Within false mean |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, groups in sorted(ranks.get("q12", {}).items()):
        strengths = summary["edge_strengths"]["q12"][name]
        for group in ("all_66", "linked_66", "mixed_66", "independent_66"):
            if group not in groups:
                continue
            e = groups[group]
            auc, ap = ("n/a" if e[k] is None else f"{e[k]:.4f}" for k in ("auroc","auprc"))
            means = [strengths[k]["mean_abs"]["mean"] if group=="all_66" else None
                     for k in ("within_true","within_false")]
            pos, neg = ["—" if v is None else f"{v:.5f}" for v in means]
            lines.append(f"| {name} | {group} | {auc} | {ap} | {e['positives']} / {e['edges']} | {pos} | {neg} |")
    lines += ["", "Within each panel, methods condition on the same first-site evidence. The audit "
              "excludes every owner of the visited site, including misses. Q6 has five nonowner "
              "peers. Q12 has ten. Its cross diagnostic measures the change from the peer's own-block "
              "evidence to both owners' evidence.", "",
              "| Panel | Method | Peer count | Mean TV | Mean true-location log gain | "
              "Additional cross-block TV | Additional cross-block log gain |", "|---|---|---:|---:|---:|---:|---:|"]
    for panel in ("a", "b", "q12"):
        for name, cells in sorted(summary["peers"][panel].items()):
            row = cells["overall"]
            cross = [f"{row[k]['mean']:.6f}" if k in row else "n/a" for k in ("cross_tv", "cross_log_gain")]
            lines.append(f"| {panel} | {name} | {row['tv']['n']} | {row['tv']['mean']:.5f} | "
                         f"{row['log_gain']['mean']:.5f} | {cross[0]} | {cross[1]} |")
    lines += ["", "The scaling measurements are archived alongside this summary in "
              "[b2_mrf_q12_scaling.json](b2_mrf_q12_scaling.json)."]
    return "\n".join(lines) + "\n"


def write_reports(run, rows, reps):
    """Summarize replay in a single pass, publishing both archive files atomically."""
    if reps < 2:
        raise ValueError("At least two bootstrap replicates are required")
    book, edges = _Book(), _Edges()
    panel_keys = None
    identities = defaultdict(set)
    for row in rows:
        house, seed, step = int(row["house"]), int(row["seed"]), int(row["step"])
        family = row["family"]
        if family not in ("linked", "mixed", "independent") or book.families.setdefault(house, family) != family:
            raise ValueError("Invalid or changing household dynamics family")
        if (seed,step) in identities[house]:
            raise ValueError("Duplicate household, seed and step")
        identities[house].add((seed,step))
        if set(row["panels"]) != {"a", "b", "q12"}:
            raise ValueError("Incomplete matched Q6 A/B and Q12 triplet")
        panels = row["panels"]
        a, b, combined = (set(panels[name]["query"]) for name in ("a", "b", "q12"))
        if a & b or a | b != combined:
            raise ValueError("Q12 must contain precisely the disjoint A and B target identities")
        keys = {p: (frozenset(panel["methods"]), frozenset(panel["edges"]["strengths"]),
                    frozenset(panel["audit"]["methods"])) for p, panel in panels.items()}
        if panel_keys is None:
            panel_keys = keys
        if keys != panel_keys:
            raise ValueError("Mismatched predictor panel across registered tasks")
        for p, panel in panels.items():
            _forecast_and_navigation(book, house, p, panel)
            edges.add(book, row, p, panel, a)
            _peers(book, row, p, panel, a)
        primary, secondary = _contrasts(row)
        timing = "redraw" if row["redraw"] else "ordinary"
        for family_name, contrasts in (("primary",primary), ("secondary",secondary)):
            for name, value in contrasts.items():
                book.add((family_name, name), house, value)
                for f, t in ((family, "all"), ("all",timing), (family,timing)):
                    book.add(("subgroups", f, t, name), house, value)
    if not identities or len({frozenset(s) for s in identities.values()}) != 1:
        raise ValueError("Missing a registered paired seed or time for a household")
    pooled = edges.ranks(book)
    result = book.summarize(reps)
    _holm(result["primary"])
    result.update(households=len(identities), paired_records=sum(map(len, identities.values())),
                  unique_tasks=sum(len({t for _,t in s}) for s in identities.values()),
                  households_by_family=dict(Counter(book.families.values())), mixed_edge_pooled=pooled,
                  q12_all_edge_pooled={m: {k:v for k,v in groups.items() if k.endswith("_66")}
                                      for m,groups in pooled.get("q12", {}).items()},
                  edge_observations_including_seeds={k: dict(counts) for k, counts in edges.counts.items()},
                  bootstrap=dict(replicates=reps, unit="household", stratified_by="family", seed=RESAMPLE_SEED,
                                 interval="paired percentile 95%", p="two-sided centered with add-one correction",
                                 holm_family=list(PRIMARY)), units="physical metres + one per inspection")
    dest = Path(run)
    _atomic(dest / "b2_mrf_q12_summary.json", json.dumps(result, sort_keys=True, separators=(",", ":"),
                                                         allow_nan=False)+"\n")
    _atomic(dest / "b2_mrf_q12_report.md", _report(result, reps==64))
    return result
