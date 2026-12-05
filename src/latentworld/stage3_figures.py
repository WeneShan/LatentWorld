"""Fixed-rule Stage 3 case selection, posterior replay, and public-topology figures."""
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .voi_query_planner import condition, run_episode

COORDINATES = "Schematic Public-Topology Coordinates"
_JOINT, _SHUFFLED, _INK = "#006c78", "#b85c18", "#192f3b"


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def select_b2_case(rows):
    """Select a typical *household* then a typical eligible task within it, at fixed seed/map."""
    eligible = defaultdict(list)
    screened = 0
    seen = set()
    for row in rows:
        if not (row["seed"] == 42 and row["scale"] == 1 and row["family"] == "linked" and row["timing"] == "redraw"):
            continue
        screened += 1
        key = int(row["house"]), int(row["step"])
        if key in seen:
            raise ValueError("B2 selection expects one paired seed-task per scale")
        seen.add(key)
        if row["common_first_miss"]:
            gap = float(row["shuffled_cost"] - row["joint_cost"])
            if not np.isfinite(gap):
                raise ValueError("Nonfinite B2 selection gap")
            eligible[key[0]].append((gap, row))
    audit = dict(rule="Scale 1, seed 42, linked/redraw, miss at Clean Flow's first actual site. "
                      "Nearest household mean to the median of eligible household means, then "
                      "nearest eligible task to that household mean. Ties favor lower IDs.",
                 screened=screened, eligible_tasks=sum(map(len, eligible.values())),
                 eligible_households=len(eligible), selected=None)
    if eligible:
        means = {h: float(np.mean([gap for gap, _ in records])) for h, records in eligible.items()}
        median = float(np.median(list(means.values())))
        house = min(means, key=lambda h: (abs(means[h]-median), h))
        gap, row = min(eligible[house], key=lambda p: (abs(p[0]-means[house]), p[1]["step"]))
        audit.update(selected=_plain(row), gap=gap, household_mean=means[house], median_household_mean=median,
                     household_means=[dict(house=h, n=len(eligible[h]), gap=means[h]) for h in sorted(means)])
    return audit


def select_homer_case(rows, val_q75):
    """Select by identity amongst qualifying fixed-price no-question decisions."""
    threshold = float(val_q75)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid validation marginal confidence quantile")
    screened, unasked, eligible = 0, 0, []
    seen = set()
    for row in rows:
        if not (row["seed"] == 42 and row["scale"] == 1 and row["price"] == 6 and row["sensor"] == "native_closed"):
            continue
        key = str(row["household"]), int(row["day"]), int(row["episode_id"])
        if key in seen:
            raise ValueError("Duplicate HOMER+ case identity")
        seen.add(key)
        screened += 1
        conf = float(row["initial_top1"])
        if not 0 <= conf <= 1 or row["asks"] not in (0, 1):
            raise ValueError("Invalid HOMER+ confidence or physical query count")
        if row["asks"] == 0:
            unasked += 1
            if conf >= threshold:
                eligible.append((key, row))
    return dict(rule="Scale 1, seed 42, native_closed, raw VoI at price 6, zero paid asks, "
                     "initial mean marginal top-1 probability at least the pooled validation Q75. "
                     "Choose the first household, day and episode in ascending order.",
                val_q75=threshold, screened=screened, unasked=unasked, eligible=len(eligible),
                selected=_plain(min(eligible, key=lambda p: p[0])[1]) if eligible else None)


def _physical_update(belief, site, hit):
    mask = np.ones(belief.product.shape, dtype=bool)
    mask[:, site] = False
    mask[hit] = False
    mask[hit, site] = True
    mass, after = condition(belief, mask)
    if after is None:
        raise ValueError("Displayed visit has zero probability under the reproduced belief")
    return mass, after


def _directed(before, after, source, truth):
    changes = []
    for j, delta in enumerate(after-before):
        inc, dec = int(delta.argmax()), int(delta.argmin())
        changes.append(dict(source=source, target=j, tv=float(np.abs(delta).sum()/2),
                            rising_site=inc, rise=float(delta[inc]), falling_site=dec, fall=float(delta[dec]),
                            true_site_probability_change=float(delta[truth[j]])))
    return changes


def trace_policy(belief, truth, dist, hub, *, rule, price, expected_cost, expected_asks=None):
    """Run the frozen planner; condition independently on its actual observations and verify its ledger."""
    truth = np.asarray(truth, dtype=int)
    metric = np.asarray(dist, dtype=float)
    q = len(truth)
    result = run_episode(belief, truth, metric, hub, query_rule=rule, ask_cost=price,
                         ask_budget=int(rule != "none"), return_trace=True, p_unknown=0., rng=42)
    before = belief.marginals()
    home = dict(index=0, action="start", position=int(hub), previous=int(hub), found=[False]*q,
                evidence={}, before=before.tolist(), after=before.tolist(),
                delta=np.zeros_like(before).tolist(), changes=[], travel=0., inspection=0., question=0.,
                increment=0., total=0., travel_total=0., inspection_total=0., question_total=0.)
    frames = [home]
    seen_sites = set()
    for t, step in enumerate(result["trace"], 1):
        previous = frames[-1]
        pos = int(step["pos"])
        found, prior_found = (np.asarray(s["found"], dtype=bool) for s in (step, previous))
        travel = inspection = question = 0.
        if step["action"] == "visit":
            if pos in seen_sites or np.any(prior_found & ~found):
                raise ValueError("Inconsistent permanent inspection trace")
            seen_sites.add(pos)
            hits = found & ~prior_found
            if not np.array_equal(hits, truth == pos):
                raise ValueError("Inspection trace disagrees with actual physical detections")
            mass, posterior = _physical_update(belief, pos, hits)
            source = f"visit@{pos}"
            evidence = dict(hit_objects=np.flatnonzero(hits).tolist(), likelihood=mass)
            travel = float(metric[previous["position"], pos])
            inspection = 1.
        elif step["action"] == "ask":
            obj, answer = int(step["obj"]), int(step["answer"])
            if pos != previous["position"] or not np.array_equal(prior_found, found) or answer != truth[obj]:
                raise ValueError("Unexpected nominal location answer or remote object retrieval")
            mask = np.ones(belief.product.shape, dtype=bool)
            mask[obj] = False
            mask[obj, answer] = True
            mass, posterior = condition(belief, mask)
            if posterior is None:
                raise ValueError("Displayed answer has no posterior support")
            evidence = dict(object=obj, answer=answer, likelihood=mass)
            source = f"answer@object{obj}"
            question = float(price)
        else:
            raise ValueError("Unrecognized planner event")
        after = posterior.marginals()
        inc = travel + inspection + question
        frame = dict(index=t, action=step["action"], position=pos, previous=previous["position"],
                     found=found.tolist(), evidence=evidence, before=before.tolist(), after=after.tolist(),
                     delta=(after-before).tolist(), changes=_directed(before, after, source, truth),
                     travel=travel, inspection=inspection, question=question, increment=inc,
                     total=previous["total"]+inc, travel_total=previous["travel_total"]+travel,
                     inspection_total=previous["inspection_total"]+inspection,
                     question_total=previous["question_total"]+question)
        if not (math.isclose(frame["travel_total"], step["travel_meters"], abs_tol=1e-9)
                and frame["inspection_total"] == step["visits"]
                and math.isclose(frame["total"], frame["travel_total"]+frame["inspection_total"]+
                                 frame["question_total"], abs_tol=1e-9)):
            raise ValueError("Frame cost ledger does not match planner travel and physical visits")
        belief, before = posterior, after
        frames.append(frame)
    last = frames[-1]
    if not (result["found_all"] and all(last["found"]) and
            math.isclose(last["total"], result["total_cost"], rel_tol=1e-11, abs_tol=1e-9) and
            math.isclose(last["total"], float(expected_cost), rel_tol=1e-11, abs_tol=1e-9) and
            (expected_asks is None or result["asks"] == expected_asks)):
        raise ValueError("Figure replay endpoint diverges from the scanned episode")
    return dict(rule=rule, price=price, scanned_cost=float(expected_cost),
                travel=result["travel_meters"], visits=result["visits"], asks=result["asks"],
                total=result["total_cost"], frames=frames)


def _layout(rooms):
    """Layout depends only on named public containment and canonical site order."""
    names = sorted(set(rooms))
    centers, nodes = {}, np.empty((len(rooms), 2))
    for k, name in enumerate(names):
        col, row = k%2, k//2
        cx, cy = (col-.5)*3.6, (math.ceil(len(names)/2)/2-.5-row)*1.95
        centers[name] = (cx, cy)
        idx = [i for i, room in enumerate(rooms) if room == name]
        cols = min(5, max(2, math.ceil(math.sqrt(len(idx)*1.4))))
        lines = math.ceil(len(idx)/cols)
        for i, site in enumerate(idx):
            x = cx + ((i%cols+.5)/cols-.5)*2.65
            y = cy - .09 + (.5-(i//cols+.5)/lines)*1.12
            nodes[site] = (x, y)
    return centers, nodes, (0.,0.)


def _case(kind, bundle, selected):
    joint, shuf = bundle["joint"], bundle["shuffled"]
    rooms, labels, objects = [list(map(str, bundle[k])) for k in ("rooms","sites","objects")]
    truth, dist, hub = np.asarray(bundle["truth"], dtype=int), np.asarray(bundle["dist"]), int(bundle["hub"])
    if len(rooms) != joint.product.shape[1] or len(labels) != len(rooms) or len(objects) != len(truth):
        raise ValueError("Provide one public room/site label per receptacle and one label per query object")
    if not np.allclose(joint.marginals(), shuf.marginals(), rtol=0, atol=1e-12):
        raise ValueError("Illustrated predictors do not preserve the matched initial marginals")
    is_b2 = kind == "b2"
    joint_policy = trace_policy(joint, truth, dist, hub, rule="none" if is_b2 else "voi", price=0. if is_b2 else 6.,
                                expected_cost=selected["joint_cost"], expected_asks=0)
    comparator = trace_policy(shuf, truth, dist, hub, rule="none", price=0.,
                              expected_cost=selected["shuffled_cost"], expected_asks=0)
    visit = next(f for f in joint_policy["frames"] if f["action"]=="visit")
    site = visit["position"]
    hits = truth==site
    if is_b2 and hits.any():
        raise ValueError("Chosen B2 first inspection must be a physical miss")
    if not is_b2 and not math.isclose(joint.marginals().max(axis=1).mean(), selected["initial_top1"],
                                      abs_tol=1e-9, rel_tol=1e-8):
        raise ValueError("Displayed HOMER+ confidence differs from the scanned case")
    _, shuffled_after = _physical_update(shuf, site, hits)
    before, sa = joint.marginals(), shuffled_after.marginals()
    centers, coords, origin = _layout(rooms)
    return _plain(dict(kind=kind, selection=selected, rooms=rooms, sites=labels, objects=objects,
                       truth=truth, hub=hub, coordinates=dict(description=COORDINATES,
                       room_centers=centers, sites=coords, hub=origin),
                       first_visit=dict(site=site, hits=np.flatnonzero(hits), before=before,
                                        joint_after=visit["after"], shuffled_after=sa, joint_changes=visit["changes"],
                                        shuffled_changes=_directed(before, sa, f"visit@{site}", truth),
                                        explanation="Both beliefs receive the joint route's first physical observation."),
                       joint=joint_policy, shuffled=comparator))


@contextmanager
def _temporary_target(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _json(path, value):
    with _temporary_target(path) as tmp:
        tmp.write_text(json.dumps(_plain(value), ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def _figure(width, height):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(width, height), facecolor="white", constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path):
    fmt = path.suffix[1:]
    metadata = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}, "png": {}}[fmt]
    with _temporary_target(path) as tmp:
        fig.savefig(tmp, format=fmt, dpi=165 if fmt=="png" else 120, facecolor="white", metadata=metadata)
        if fmt == "svg":
            # Nested constrained layouts can differ below SVG coordinate precision.
            # Matplotlib hashes the unrounded clip geometry; name clips by document
            # order so identical rendered geometry has identical internal references.
            svg = tmp.read_text(encoding="utf-8")
            names = {key: f"stage3clip{i}" for i, key in
                     enumerate(re.findall(r'<clipPath id="([^"]+)"', svg))}
            if names:
                tokens = re.compile(r'(?<=[#"])(' + "|".join(map(re.escape, names)) + r')(?=[")])')
                tmp.write_text(tokens.sub(lambda m: names[m[0]], svg), encoding="utf-8")


def _name(text, width=18):
    text = str(text).split("#")[0].split("@")[0].replace("_"," ").strip()
    return text if len(text)<=width else text[:width-1].rstrip()+"…"


def _map(ax, case, traces, highlight):
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.lines import Line2D
    geometry = case["coordinates"]
    nodes = np.array(geometry["sites"])
    hub = case["hub"]
    origin = np.asarray(geometry["hub"])
    for room, (x, y) in geometry["room_centers"].items():
        ax.plot([0,x], [0,y], color="#cbd8da", lw=.8, zorder=0)
        ax.add_patch(FancyBboxPatch((x-1.45,y-.78),2.9,1.56,boxstyle="round,pad=0.02,rounding_size=.10",
                                    fc="#f3f7f7",ec="#aebfc1",lw=.7,zorder=1))
        ax.text(x,y+.62,_name(room,22),ha="center",va="center",size=7.6,color=_INK)
    handles = []
    for key, frames in reversed(list(traces.items())):
        positions = [hub]+[f["position"] for f in frames if f["action"]=="visit"]
        coords = np.array([origin if p==hub else nodes[p] for p in positions])
        shade = _JOINT if key=="joint" else _SHUFFLED
        style = "-" if key=="joint" else (0,(2.4,1.9))
        ax.plot(coords[:,0],coords[:,1],color=shade,lw=1.35,ls=style,alpha=.77,zorder=2)
        handles.insert(0,Line2D([],[],lw=1.5,ls=style,color=shade,label=key.title()+" route"))
    sizes = [93 if i==highlight else 82 for i in range(len(nodes))]
    ax.scatter(nodes[:,0],nodes[:,1],s=sizes,fc=["#b4dedd" if i==highlight else "white" for i in range(len(nodes))],
               ec=[_JOINT if i==highlight else "#869b9e" for i in range(len(nodes))],lw=.75,zorder=4)
    for i, (x, y) in enumerate(nodes):
        ax.text(x,y,str(i),va="center",ha="center",size=5.9,color=_INK,zorder=5)
    ax.scatter(*origin,s=40,marker="D",fc=_INK,ec="white",lw=.8,zorder=6)
    handles.append(Line2D([],[],lw=0,marker="D",markersize=4,color=_INK,label="Hub"))
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.035),frameon=False,
              ncol=len(handles),fontsize=7.,handlelength=1.4,columnspacing=.9)
    ax.margins(.045)
    ax.set_aspect("equal")
    ax.axis("off")


def _shown_sites(arrays, focus):
    scores = np.maximum.reduce(arrays).sum(axis=0)
    changes = sum(np.abs(a-arrays[0]).sum(axis=0) for a in arrays[1:])
    forced = [focus] if 0<=focus<len(scores) else []
    ranked = np.argsort(-(scores+changes),kind="stable").tolist()
    return sorted(forced+[s for s in ranked if s not in forced][:6-len(forced)])


def _heats(fig, grid, matrices, objects, focus):
    from matplotlib.colors import LinearSegmentedColormap
    arrays = [np.asarray(v) for _,v in matrices]
    cmap = LinearSegmentedColormap.from_list("stage3_probability",["#f6faf9","#a5d7d2","#34969a","#004a58"])
    sites = _shown_sites(arrays,focus)
    inner = grid.subgridspec(len(arrays),1,hspace=.35)
    for idx, ((title,_),a) in enumerate(zip(matrices,arrays)):
        ax = fig.add_subplot(inner[idx])
        data = a[:,sites]
        labels = [str(i) for i in sites]
        if len(sites)<a.shape[1]:
            data = np.column_stack((data,np.maximum(0.,1.-data.sum(axis=1))))
            labels.append("other")
        ax.pcolormesh(np.arange(data.shape[1]+1)-.5,np.arange(data.shape[0]+1)-.5,data,
                      shading="flat",vmin=0,vmax=1,cmap=cmap,rasterized=False)
        ax.set_ylim(data.shape[0]-.5,-.5)
        ax.set_yticks(np.arange(len(objects)),[f"{j+1} {_name(o,13)}" for j,o in enumerate(objects)],fontsize=6.6)
        ax.set_xticks(np.arange(len(labels)),labels,fontsize=6.6)
        ax.tick_params(axis="both",length=0,pad=1.8)
        ax.set_title(title,loc="left",fontsize=8.1,pad=2.2,color=_INK)
        for j,k in zip(*np.nonzero(data>=.095)):
            ax.text(k,j,f"{data[j,k]:.1f}",ha="center",va="center",fontsize=5.7,
                    color="white" if data[j,k]>.64 else _INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax.set_xlabel("Public site index",fontsize=7.2,labelpad=2)


def _costs(ax, traces):
    handles = []
    for key,frames in traces.items():
        shade = _JOINT if key=="joint" else _SHUFFLED
        costs = [f["total"] for f in frames]
        line, = ax.plot(np.arange(len(frames)),costs,ls="-" if key=="joint" else "--",color=shade,lw=1.6,
                        marker="o" if key=="joint" else "s",markersize=2.9,label=f"{key.title()}  {costs[-1]:g}")
        handles.append(line)
        for t,f in enumerate(frames):
            if f["action"]=="ask":
                ax.scatter(t,costs[t],marker="D",color=shade,s=27,zorder=5)
    ax.set_xlabel("Actions completed",fontsize=8)
    ax.set_ylabel("Cumulative cost (equivalent m)",fontsize=8)
    ax.set_xlim(0,max(1,max(len(f)-1 for f in traces.values()))+.1)
    ax.set_ylim(0,max(1.,max(f[-1]["total"] for f in traces.values()))*1.12)
    ax.grid(axis="y",alpha=.25,lw=.6)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7,length=3)
    ax.legend(handles=handles,loc="upper left",frameon=False,fontsize=7.2)


def _case_title(case):
    r = case["selection"]
    if case["kind"]=="b2":
        return f"Benchmark 2   ·   household {r['house']}, step {r['step']}, seed {r['seed']}   ·   linked, redraw"
    return (f"HOMER+   ·   {r['household']}, day {r['day']}, episode {r['episode_id']}, step {r['step']}, seed {r['seed']}   ·   "
            f"initial top-1 confidence {r['initial_top1']:.1%}")


def _header(fig, grid, title, subtitle):
    ax = fig.add_subplot(grid)
    ax.axis("off")
    ax.text(0,.94,title,va="top",ha="left",weight="bold",size=12.,color=_INK)
    ax.text(0,.28,subtitle,va="top",ha="left",size=8.1,color="#465963")


def _triptych(fig, outer, case):
    first = case["first_visit"]
    site, hits = first["site"], first["hits"]
    evidence = "found "+", ".join(_name(case["objects"][j],15) for j in hits) if hits else "no target found"
    prior = np.asarray(first["before"])
    peers = ([j for j in range(len(prior)) if prior[j,site]==0] if case["kind"]=="b2"
             else [j for j in range(len(prior)) if j not in hits])
    peak = max((first["joint_changes"][j] for j in peers),key=lambda c:c["tv"],default=None)
    change = (f"  →  {_name(case['objects'][peak['target']],16)} at site {peak['rising_site']} "
              f"(+{peak['rise']:.2f})" if peak and peak["rise"]>1e-8 else "")
    _header(fig,outer[0,:],_case_title(case),f"First joint visit at site {site} ({_name(case['sites'][site])}), "
            f"{evidence}{change}.   |   {COORDINATES}")
    traces = {k:case[k]["frames"] for k in ("joint","shuffled")}
    map_ax = fig.add_subplot(outer[1,0])
    map_ax.set_title("Public map and actual routes",loc="left",size=9.5,weight="bold",color=_INK)
    _map(map_ax,case,traces,site)
    _heats(fig,outer[1,1],[("Before the visit",first["before"]),("Joint after the visit",first["joint_after"]),
                           ("Shuffled after the same evidence",first["shuffled_after"])],case["objects"],site)
    ax = fig.add_subplot(outer[1,2])
    ax.set_title("Physical retrieval cost",loc="left",size=9.5,weight="bold",color=_INK)
    _costs(ax,traces)


def _episode_frame(case, policy, index):
    frames = case[policy]["frames"][:index+1]
    f = frames[-1]
    fig = _figure(12.6,4.5)
    grid = fig.add_gridspec(2,3,height_ratios=[.19,1.],width_ratios=[1.18,1.,.9])
    pos = f["position"]
    loc = "hub" if pos==case["hub"] else f"site {pos}, {_name(case['sites'][pos],24)}"
    _header(fig,grid[0,:],f"{_case_title(case)}   |   {policy.title()} action {index}",
            f"{f['action'].title()} at {loc}.  Travel +{f['travel']:g}, inspection +{f['inspection']:g}, "
            f"question +{f['question']:g}.  Total {f['total']:g} equivalent m.   |   {COORDINATES}")
    _map(fig.add_subplot(grid[1,0]),case,{policy:frames},pos)
    _heats(fig,grid[1,1],[("Before this action",f["before"]),("After this action",f["after"])],case["objects"],pos)
    _costs(fig.add_subplot(grid[1,2]),{policy:frames})
    return fig


def publish_case_figures(run, b2_bundle, homer_bundle, b2_selection, homer_selection):
    """Publish case triptychs, common-evidence data and a PNG/JSON for every physical step."""
    import matplotlib as mpl
    dest = Path(run)
    selections = {"b2":b2_selection,"homer":homer_selection}
    _json(dest/"stage3_case_selection.json", selections)
    cases = {}
    style = {"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"svg.fonttype":"none",
             "svg.hashsalt":"latentworld-stage3","axes.labelcolor":_INK,"text.color":_INK}
    with mpl.rc_context(style):
        for kind,bundle in (("b2",b2_bundle),("homer",homer_bundle)):
            selected = selections[kind]["selected"]
            if selected is None:
                continue
            if bundle is None:
                raise ValueError(f"No reproduced belief bundle for eligible {kind} case")
            case = _case(kind,bundle,selected)
            cases[kind] = case
            directory = dest/"frames"/kind
            _json(directory/"trace.json",case)
            for policy in ("joint","shuffled"):
                manifest = []
                for index,f in enumerate(case[policy]["frames"]):
                    prefix = directory/policy/f"frame_{index:03d}"
                    json_path, png_path = prefix.with_suffix(".json"),prefix.with_suffix(".png")
                    _json(json_path,dict(coordinates=COORDINATES,policy=policy,frame=f))
                    fig = _episode_frame(case,policy,index)
                    _save(fig,png_path)
                    fig.clear()
                    manifest.append(dict(index=index,action=f["action"],state=json_path.name,image=png_path.name,
                                         increment=f["increment"],total=f["total"]))
                _json(directory/policy/"manifest.json",dict(case=kind,policy=policy,coordinates=COORDINATES,
                      scanned_cost=case[policy]["scanned_cost"],frames=manifest))
            fig = _figure(13.6,4.9)
            _triptych(fig,fig.add_gridspec(2,3,height_ratios=[.18,1],width_ratios=[1.25,1.,.9]),case)
            for ext in ("pdf","svg","png"):
                _save(fig,dest/f"stage3_{kind}_case.{ext}")
            fig.clear()
        if len(cases)==2:
            fig = _figure(13.6,9.9)
            outer = fig.add_gridspec(2,1,hspace=.12)
            for i,kind in enumerate(("b2","homer")):
                subgrid = outer[i].subgridspec(2,3,height_ratios=[.18,1],width_ratios=[1.25,1.,.9])
                _triptych(fig,subgrid,cases[kind])
            for ext in ("pdf","svg","png"):
                _save(fig,dest/f"stage3_overview_figure.{ext}")
            fig.clear()
    return {kind:dict(joint=c["joint"]["total"],shuffled=c["shuffled"]["total"],
                      first_site=c["first_visit"]["site"]) for kind,c in cases.items()}
