"""Causal synthetic training, public-only validation locks, and paired replay for V5."""
from itertools import product
import json
import gzip
import numpy as np
import torch

from latentworld import v5_factorized_search as fs
from latentworld import voi_query_planner as legacy
from latentworld.v5_benchmarks import generate_household, public_model_batch, public_pair_counts, SPLIT_SIZES
from latentworld.v5_models import V5SelectiveForecaster, belief_from_draws, build_deployment, reencode_belief, structure_scores
from v5_experiment_io import atomic_path, encode, file_lock, keyed_seed

VARIANTS = {'D1H1': (True, True, True), 'D1H0': (True, False, True),
            'D0H1': (False, True, True), 'D0H0': (False, False, True),
            'no_hop2': (True, True, False)}
GRID = np.array([w for w in product(range(5), repeat=4) if sum(w) == 4]) / 4.
DEPLOYMENTS = ('monolithic', 'analytic_product', 'learned_factorized', 'gate_cc',
               'mi_spectral', 'random_size_matched', 'chow_liu_tree', 'oracle_partition')
PRIMARY = DEPLOYMENTS[:3]
BUDGETS = (256, 1024, 4096, 16384)


def design_house(design, split, index, *, smoke=False):
    benchmark, shift, clock = design
    return generate_household(split, index, benchmark=benchmark, shift=shift, clock=clock, smoke=smoke)


def device_batch(refs, device):
    # No future padding beyond the longest causal prefix in this minibatch.
    batch = public_model_batch(refs, max_steps=max(t for _, t in refs))
    return {k: v.to(device) for k, v in batch.items()}


def target(house, t, slots=False):
    q = house.public.queries[t-1]
    tape = house.evaluation.target_slots if slots else house.evaluation.target_sites
    return tape[t-1, q]


def trained(args, design, arm):
    width, updates, batch_size = (8, 1, 2) if args.smoke else (48, 768, 16)
    direct, hop, enable = VARIANTS['D1H1' if arm=='no_gate_l1' else arm]
    gate_l1 = 0. if arm=='no_gate_l1' else .02
    torch.manual_seed(args.seed)
    model = V5SelectiveForecaster(width, 60, direct_gate=direct, hop2_gate=hop,
                                  enable_hop2=enable).to(args.device)
    fit_dir = getattr(args,'fit_dir',None) or args.output_dir/'fits'
    cache = fit_dir/('smoke' if args.smoke else 'formal')/args.code_hash/('-'.join(design))/str(args.seed)/arm
    checkpoint = cache/'model.pt'
    with file_lock(cache/'fit.lock'):
        if not checkpoint.exists():
            homes = [design_house(design, 'train', i, smoke=args.smoke) for i in range(3 if args.smoke else 192)]
            val = [design_house(design, 'val', i, smoke=args.smoke) for i in range(2 if args.smoke else 48)]
            rng = np.random.default_rng(args.seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
            losses = []
            best = None
            best_state = None
            for update in range(updates):
                # Same examples, optimization steps and initialization for all interventions.
                indices = rng.integers(len(homes), size=batch_size)
                times = rng.integers(1, 61, size=batch_size)
                refs = [(homes[i].public, int(t)) for i, t in zip(indices, times)]
                condition = model.condition_public(device_batch(refs, args.device))
                y = np.stack([target(homes[i], t, True) for i, t in zip(indices, times)])
                loss = model.loss(condition, torch.as_tensor(y, device=args.device),gate_l1=gate_l1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if (update+1) % max(1, updates//3) == 0:
                    # Common held-out masked-token loss, restoring the training RNG after scoring.
                    devices = [torch.cuda.current_device()] if args.device == 'cuda' else []
                    with torch.no_grad(), torch.random.fork_rng(devices=devices):
                        torch.manual_seed(51002)
                        scores = []
                        for start in range(0, len(val), batch_size):
                            panel = val[start:start+batch_size]
                            steps = [1 + ((start+j)*17) % 60 for j in range(len(panel))]
                            cond = model.condition_public(device_batch(
                                [(h.public, t) for h,t in zip(panel, steps)], args.device))
                            yy = np.stack([target(h,t,True) for h,t in zip(panel, steps)])
                            scores.append(float(model.loss(cond, torch.as_tensor(yy, device=args.device),gate_l1=gate_l1)))
                        score = np.mean(scores)
                    if not np.isfinite(score):
                        raise ValueError('Nonfinite validation score')
                    losses.append(float(score))
                    if best is None or score < best:
                        best = score
                        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            with atomic_path(checkpoint) as tmp:
                torch.save(dict(state=best_state, val_losses=losses, updates=updates,
                                train_ids=[h.household_id for h in homes],
                                validation_ids=[h.household_id for h in val]), tmp)
        record = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(record['state'])
    return model.eval(), cache


@torch.inference_mode()
def draw_bank(model, house, times, n, args):
    # A batch has a stable composition independent of household shard or worker order.
    for start in range(0, len(times), 4):
        panel = times[start:start+4]
        batch = device_batch([(house.public,t) for t in panel], args.device)
        condition = model.condition_public(batch)
        for i,t in enumerate(panel):
            gen = torch.Generator(device=args.device).manual_seed(
                keyed_seed(args.seed,house.household_id,t,'draws'))
            local = tuple(x[i:i+1] for x in condition)
            draws = model.sample(local,n,generator=gen)[0]
            yield t,draws,structure_scores(local)[0].cpu().numpy()


def public_stats(pub, t, hazard):
    h = pub.query_history(t)
    support = pub.support[pub.queries[t-1]]
    hits = h[..., 1].any(2)
    slots = np.where(hits, h[..., 1].argmax(2), -1)
    sites = support[np.arange(len(support)), slots]
    counts, kish = public_pair_counts(pub,t,redraw=hazard)
    inspected = h[..., 0].any(2)
    q = len(support)
    co = np.zeros((q,q))
    stay = np.zeros_like(co)
    for visit in inspected:
        both = visit[:, None] & visit[None, :]
        co += both * (1.-stay)
        stay = np.where(both, 1., stay)*(1.-hazard)
    last = np.full(q,-1,int)
    for i in range(q):
        if hits[:,i].any():
            last[i] = sites[np.flatnonzero(hits[:,i])[-1], i]
    return support, counts, co, kish, last


def base_belief(draws, support, r):
    return belief_from_draws(draws,support,r,epsilon=.02)


def panel_for(base, dist, scores, n_eff, counts, hid):
    r = len(dist)-1
    mass = base.marginals().sum(0)
    sites = np.flatnonzero(mass)
    order = sites[np.argsort(-mass[sites]/(1.+dist[r,sites]), kind='stable')]
    # A fixed public panel of two-pass routes with different first stops;
    # the full deployed planner constructs its library at each actual decision.
    routes = np.array([np.tile(np.roll(order, -j),2) for j in range(min(3,len(order)))])
    prev = np.column_stack([np.full(len(routes),r),routes[:,:-1]])
    return fs.DecisionExample(hid,base,base,scores,n_eff,routes,dist[prev,routes]+1.,
                              det_prob=.85,fail_penalty=100.,pair_counts=counts)


def _pair_shifts(b):
    marginal = b.marginals()
    return np.stack([fs._base_pair_table(b,i,j)-np.outer(marginal[i],marginal[j])
                     for i,j in zip(*np.triu_indices(len(marginal),1))])


def selector_table(ex, *, val_target=None):
    """Exact Stage 1 score on this common all-object panel, caching contractions.

    Cutting a pair sets its answer-weighted peer shift to zero. Retaining it
    leaves p_ij - p_i p_j unchanged. A block prefix contraction is therefore
    needed only once across all candidate partitions.
    """
    base = ex.forecast
    q,r = base.product.shape
    groups = sorted(fs.candidate_partitions(ex.scores,ex.n_eff,pair_counts=ex.pair_counts,min_n_eff=2.))
    routes = ex.routes
    counts = np.cumsum(routes[:,:,None] == np.arange(r),axis=1)
    evidence = np.broadcast_to((1-(1-ex.det_prob)**counts)[:,:,None,:],
                               (*counts.shape[:2],q,r)).reshape(-1,q,r)
    norm = float(ex.step_costs.sum(1).max()+ex.fail_penalty)
    def costs(prefix):
        f = prefix.reshape(routes.shape)
        before = np.column_stack([np.zeros(len(f)), f[:,:-1]])
        return (np.cumsum((1-before)*ex.step_costs,axis=1)+(1-f)*ex.fail_penalty)/norm
    blocks = {}
    for block in {tuple(b) for p in groups for b in p}:
        rest = tuple(i for i in range(q) if i not in block)
        projection = fs.project_belief(base,(block,rest) if rest else (block,))
        blocks[block] = projection.components[0][0].expectation_batch(evidence[:,block,:])
    mono = costs(blocks[tuple(range(q))])
    shifts = _pair_shifts(base)
    cut_shift = .5 * np.abs(shifts).sum(axis=(1,2))
    if val_target is not None:
        val = fs.project_belief(val_target,[tuple(range(q))])
        gold = costs(val.expectation_batch(evidence))
        gold_shift = _pair_shifts(val_target)
        cut_gold = .5*np.abs(gold_shift).sum(axis=(1,2))
        kept_gold = .5*np.abs(shifts-gold_shift).sum(axis=(1,2))
    upper = np.triu_indices(q,1)
    features, losses = [], []
    for part in groups:
        within = np.zeros((q,q),bool)
        for block in part:
            within[np.ix_(block,block)] = True
        keep = within[upper]
        agreement = np.where(keep,ex.scores[upper],1-ex.scores[upper]).mean()
        np.fill_diagonal(within,False)
        strongest = np.where(within,ex.n_eff,0).max(1)
        protection = np.mean(within.any(1)*np.maximum(0.,1.-strongest/2.))
        pred = costs(np.prod([blocks[tuple(b)] for b in part],axis=0))
        features.append([1.-agreement,protection,np.mean(cut_shift*~keep),np.abs(pred-mono).mean()])
        if val_target is not None:
            regret = gold[pred[:,-1].argmin(),-1]-gold[:,-1].min()
            losses.append(np.where(keep,kept_gold,cut_gold).mean()+np.abs(pred-gold).mean()+regret)
    return groups,np.asarray(features),np.asarray(losses)


def selected_partition(ex, weights):
    groups,features,_ = selector_table(ex)
    return groups[int((features@weights).argmin())]


def calibrate(args, design, model, cache):
    path = cache/'validation-lock.json'
    with file_lock(cache/'calibration.lock'):
        if path.exists():
            return json.loads(path.read_text())
        all_loss, gate_loss, mi_loss, ids = [], [], [], []
        hazard = float(model.logit_hazard.detach().sigmoid().clamp(.01,.95))
        for i in range(2 if args.smoke else SPLIT_SIZES['val']):
            h = design_house(design,'val',i,smoke=args.smoke)
            t = 1+(17*i+13)%59
            _, draws, scores = next(draw_bank(model,h,[t],16 if args.smoke else 1024,args))
            sup,cnt,eff,kish,_ = public_stats(h.public,t,hazard)
            r = len(h.public.dist)-1
            b = base_belief(draws,sup,r)
            # Next patrol observes the current target BEFORE its next transition.
            # This extra observation exists only in validation; no latent states enter the lock.
            query = h.public.queries[t-1]
            obs = h.public.history[t,query]
            evidence = np.ones_like(b.product)
            checked, hit = obs[...,0].astype(bool),obs[...,1].astype(bool)
            evidence[np.arange(len(sup))[:,None],sup] = np.where(hit.any(1)[:,None],hit,~checked)
            z, after = legacy.condition(b,evidence)
            if not z:
                raise ValueError('Next public patrol contradicts the smoothed forecast')
            ex = panel_for(b,h.public.dist,scores,eff,cnt,h.household_id)
            _, features, losses = selector_table(ex,val_target=after)
            all_loss.append(losses[(features@GRID.T).argmin(0)])
            def nll(p):
                return -np.log(fs.project_belief(b,p).expectation(evidence))
            gate_loss.append([nll(fs.gate_threshold_cc(scores,eff,c,2.)) for c in (.25,.5,.75)])
            mi_loss.append([nll(p) for p in fs.exposure_mi_spectral(cnt,kish)])
            ids.append(h.household_id)
        loss = np.stack(all_loss)
        holdout = (loss.sum(0)-loss).argmin(1)
        lock = dict(weights=GRID[loss.mean(0).argmin()].tolist(),threshold=(.25,.5,.75)[np.mean(gate_loss,0).argmin()],
                    n_clusters=int(np.mean(mi_loss,0).argmin()+1), validation_ids=ids,
                    crossfit_loss=float(loss[np.arange(len(loss)),holdout].mean()),
                    fold_weights=GRID[holdout].tolist(),hazard=hazard,epsilon=.02,
                    target='next public pre-transition patrol, common reference conditioned once')
        with atomic_path(path) as temp:
            temp.write_text(encode(lock))
        return lock


def peer_metric(b, truth, site, seed, d=.85):
    """One paired physical probe, scoring other evidence above the peer's own miss."""
    q,r = b.shape
    hit = np.array([s == site and fs._inspection_coin(seed,site,1,j+1)<d
                    for j,s in enumerate(truth)])
    peers = np.flatnonzero(~hit)
    if not len(peers):
        return None, 0
    evidence = np.ones((q,r))
    evidence[:,site] = 1-d
    evidence[hit] = 0.
    evidence[hit,site] = d
    _, post = b.condition(evidence)
    if post is None:
        return None, 0
    prior = b.marginals()
    alone = prior[peers,truth[peers]] * evidence[peers,truth[peers]] / (1-d*prior[peers,site])
    updated = post.marginals()[peers,truth[peers]]
    return float(np.mean(np.log(updated)-np.log(alone))), len(peers)


def prepare_forecasts(h, times, model, lock, args, ns, method_names, arm='D1H1'):
    """Yield all methods on nested prefixes of one draw bank per prediction."""
    from latentworld.v5_benchmarks import partition_recovery, support_only_partition, history_only_partition
    r = len(h.public.dist)-1
    for t,draws,scores in draw_bank(model,h,times,max(ns),args):
        if arm=='selector_constant':
            scores = np.full_like(scores,.5)
            np.fill_diagonal(scores,0.)
        elif arm=='selector_shuffled':
            perm = np.random.default_rng(keyed_seed('gate-control',h.household_id,t)).permutation(len(scores))
            scores = scores[np.ix_(perm,perm)]
        sup,counts,eff,kish,last = public_stats(h.public,t,lock['hazard'])
        truth = target(h,t)
        stream = keyed_seed('inspection',h.evaluation.benchmark,h.household_id%1000,t)
        # Design copies share layout, query ordering and sensor coins. World
        # transitions still differ. This key is evaluator-only.
        evaluator = h.evaluation
        # Isolate N as the deployment particle budget. Lock the structure once
        # on the common 1024-draw subbank; the smaller budgets are nested.
        anchor_n = (16 if args.smoke else 1024) if len(ns)>1 else ns[0]
        anchor = base_belief(draws[:anchor_n],sup,r)
        ex = panel_for(anchor,h.public.dist,scores,eff,counts,h.household_id)
        learned = selected_partition(ex,lock['weights'])
        for n in ns:
            names = method_names(t,n)
            if not names:
                continue
            base = anchor if n==anchor_n else base_belief(draws[:n],sup,r)
            baseline_marginals = base.marginals()
            probe_site = int(baseline_marginals.sum(0).argmax())
            for name in names:
                groups = evaluator.partition_at(t) if name == 'oracle_partition' else learned
                if name == 'support_only':
                    b = fs.project_belief(base,support_only_partition(sup))
                elif name == 'history_only':
                    b = fs.project_belief(base,history_only_partition(h.public,t,k=lock['n_clusters']))
                elif name == 'reencode':
                    generator = torch.Generator(device=args.device).manual_seed(
                        keyed_seed('reencode',args.seed,h.household_id,t,n))
                    b = reencode_belief(model,device_batch([(h.public,t)],args.device),
                                        groups,r,samples=n,generator=generator)
                else:
                    b = build_deployment(name,base,partition=groups,scores=scores,
                                         n_eff=kish if name=='mi_spectral' else eff,
                                         pair_counts=counts,threshold=lock['threshold'],n_clusters=lock['n_clusters'],
                                         seed=keyed_seed('permutation',h.household_id,t),clock_reference=last)
                error = float(np.max(np.abs(b.marginals()-baseline_marginals)))
                if name != 'reencode' and error >= 1e-12:
                    raise ArithmeticError(f'{name} changed a marginal by {error}')
                metadata = evaluator.metadata_at(t)
                if name != 'chow_liu_tree':
                    predicted = tuple(block.indices for block in b.components[0])
                    metadata.update(partition=predicted,**partition_recovery(predicted,evaluator.partition_at(t)))
                if name == 'learned_factorized':
                    control = fs.random_size_matched(learned,seed=keyed_seed('permutation',h.household_id,t))
                    null = partition_recovery(control,evaluator.partition_at(t))
                    metadata.update(random_ari=null['ari'],random_pair_f1=null['pair_f1'])
                gain,n_peer = peer_metric(b,truth,probe_site,stream)
                metadata.update(b.forecast_scores(truth), nominal_peer_gain=gain, nominal_peer_count=n_peer,
                                probe_site=probe_site, marginal_error=error,
                                mixture_width=len(b.components),household_id=h.household_id,
                                draw_count=n,partition_anchor_draws=anchor_n,deployment=name,t=t,episode_seed=stream)
                yield b,truth,h.public.dist,metadata


def scenarios(smoke):
    return {
        'nominal': (.85,.85,1.,None),
        'perfect': (1.,1.,1.,None),
        'low': (.70,.70,1.,None),
        'mismatch': (.85,.70,1.,None),
        'shared': (.85,.85,.80,None),
        'matched_independent': (.85,.85,1.,None),
        'ask_1': (.85,.85,1.,1.),
        'ask_6': (.85,.85,1.,6.),
    }


def replay_chunk(items, scenario, args):
    """Common candidate policy for the synthetic contrasts on every belief type."""
    from latentworld.v5_batch_replay import replay_batch
    model_d,env_d,visibility,price = scenarios(args.smoke)[scenario]
    cap = 1 if scenario=='perfect' else 2
    budget = 2 if args.smoke else cap*(len(items[0][2])-1)
    device = args.device
    def eligible(b):
        if len(b.components)!=1:
            return False
        if any(not isinstance(k.distribution,legacy.Belief) for k in b.components[0]):
            return False
        # When only one object can occupy the gated site, its shared sensor
        # integrates exactly into a single independent likelihood row.
        return visibility==1 or np.count_nonzero(b.marginals()>0,axis=0).max()==1
    fast = [i for i,x in enumerate(items) if eligible(x[0])]
    results = [None]*len(items)
    if fast:
        beliefs = [items[i][0] for i in fast]
        plan_d,real_d,opening = model_d,env_d,1.
        if scenario in ('shared','matched_independent'):
            gates = np.stack([_sensor_at_sites(b,.80) for b in beliefs])
            plan_d = np.stack([np.broadcast_to(model_d*g,b.shape) for g,b in zip(gates,beliefs)])
            if scenario=='matched_independent':
                real_d = plan_d
            else:
                opening = gates
        values = replay_batch(beliefs,[items[i][1] for i in fast],
                              [items[i][2] for i in fast],[items[i][3]['episode_seed'] for i in fast],
                              device=device,det_prob=plan_d,d_env=real_d,p_open_env=opening,
                              H_max=budget,max_revisits=cap,return_trace=False,ask_cost=price)
        for i,ans in zip(fast,values):
            results[i] = ans
    for i,(b,truth,dist,rec) in enumerate(items):
        if results[i] is None:
            results[i] = scalar_replay(b,truth,dist,rec['episode_seed'],model_d,env_d,
                                       visibility,price,cap,budget,matched=scenario=='matched_independent')
        episode = results[i]
        key = ('experiment','arm','household_id','t','deployment','draw_count')
        stress = (int(np.count_nonzero(b.marginals()>0,axis=0).argmax())
                  if scenario in ('shared','matched_independent') else None)
        yield dict(rec,scenario=scenario,H_max=budget,max_revisits=cap,d_model=model_d,d_env=env_d,
                   p_open=visibility,stress_site=stress,ask_fee=price,library='compact-ten-public-product-v1',
                   row_id='/'.join(str(rec[k]) for k in key)+'/'+scenario,
                   **{k:episode[k] for k in ('travel_meters','visits','revisits','asks','found_all',
                                              'total_cost','penalized_cost')})


def synthetic_worker(args, experiment):
    e2 = experiment=='E2'
    designs = ([('E2','random','local')] if e2 else
               [('E1',shift,clock) for shift in ('random','fixed') for clock in ('local','shared')])
    formal_grid = tuple(range(5,61,5))
    sweep = (5,) if args.smoke else formal_grid
    nominal = (5,) if args.smoke else tuple(range(1,61))
    nh = 3 if args.smoke else SPLIT_SIZES['test']
    for design in designs:
        e3_design = design==('E1','random','local')
        arms = list(VARIANTS) if e3_design else ['D1H1']
        if e3_design:
            arms.extend('frozen_'+k for k in VARIANTS if k!='D1H1')
            if getattr(args,'extended_e3',False):
                arms.extend(('no_gate_l1','selector_constant','selector_shuffled'))
        for arm in arms:
            frozen = arm.startswith('frozen_')
            source_arm = 'D1H1' if frozen or arm.startswith('selector_') else arm
            model, cache = trained(args,design,source_arm)
            lock = calibrate(args,design,model,cache)
            if frozen:
                model.direct_gate,model.use_hop2_gate,model.enable_hop2 = VARIANTS[arm[7:]]
            primary = arm=='D1H1'
            times = nominal if primary and not e2 else sweep
            regular_n = 16 if args.smoke else 1024
            ns = ((8,16,24,32) if args.smoke else BUDGETS) if e2 else (regular_n,)
            label = 'E2' if e2 else ('E1' if primary else 'E3')
            if args.shard_idx==0:
                yield dict(row_id=f'lock/{design}/{arm}',experiment='validation_lock',arm=arm,design=design,
                           lock=lock,training_updates=0 if arm!=source_arm else (1 if args.smoke else 768),
                           weights_from=source_arm,
                           train_households=3 if args.smoke else 192, test_households=nh,
                           primary_steps=times,secondary_steps=sweep,draw_budgets=ns,
                           cohort_scale='smoke' if args.smoke else 'formal',source_experiment=label)
            def methods(t,n):
                if e2:
                    return (*DEPLOYMENTS,'reencode','support_only','history_only') if n==regular_n else (*PRIMARY,'chow_liu_tree')
                if not primary:
                    return ('monolithic','learned_factorized')
                names = list(DEPLOYMENTS if t in sweep else PRIMARY)
                if t in sweep and design[2]=='shared':
                    names.append('learned_clock_m2')
                return names
            for index in range(args.shard_idx,nh,args.num_shards):
                path = cache/'replays'/arm/f'house-{index:03d}.jsonl.gz'
                with file_lock(path.with_suffix('.lock')):
                    if not path.exists():
                        h = design_house(design,'test',index,smoke=args.smoke)
                        with atomic_path(path) as tmp, gzip.open(tmp,'wt',compresslevel=1) as stream:
                            for row in _house_rows(args,h,times,model,lock,ns,methods,
                                                   arm,primary,label,sweep,regular_n,e2,e3_design):
                                stream.write(encode(row)+'\n')
                with gzip.open(path,'rt') as stream:
                    for line in stream:
                        yield json.loads(line)


def _house_rows(args,h,times,model,lock,ns,methods,arm,primary,label,sweep,regular_n,e2,e3_design):
    from latentworld.v5_benchmarks import shortcut_recovery_audit
    if e2:
        for t in ((5,) if args.smoke else range(1,61)):
            yield dict(row_id=f'audit/{h.household_id}/{t}',experiment='E2_shortcut',
                       household_id=h.household_id,t=t,family=h.evaluation.family,
                       **shortcut_recovery_audit(h,t,history_k=lock['n_clusters']))
    # The complete seed and design determine fits. Sharding only assigns test homes.
    buffers = {}
    def flush(key):
        for row in replay_chunk(buffers[key],key[0],args):
            yield row
            if (e3_design and primary and row['scenario']=='nominal'
                    and row['t'] in sweep and row['deployment'] in ('monolithic','learned_factorized')):
                yield dict(row,experiment='E3',row_id=row['row_id'].replace('E1/','E3/',1),
                           reference_replay='shared_with_E1')
        buffers[key].clear()
    for b,y,dist,rec in prepare_forecasts(h,times,model,lock,args,ns,methods,arm):
        rec.update(experiment=label,arm=arm)
        sensors = ['nominal']
        if not e2 and primary and rec['t'] in sweep and rec['deployment'] in PRIMARY:
            sensors = list(scenarios(args.smoke))
        if e2 and rec['draw_count']==regular_n and rec['deployment'] in PRIMARY:
            sensors += ['shared','matched_independent']
        for sensor in sensors:
            key = (sensor,rec['deployment'],rec['draw_count'])
            queue = buffers.setdefault(key,[])
            queue.append((b,y,dist,rec))
            if len(queue)>=8:
                yield from flush(key)
    for key,queue in buffers.items():
        if queue:
            yield from flush(key)


def _sensor_at_sites(b, visibility, matched=False):
    q,r = b.shape
    gate = np.ones(r)
    if visibility != 1. or matched:
        # Lock the most widely supported site using only public legal support.
        site = np.count_nonzero(b.marginals()>0,axis=0).argmax()
        gate[site] = .80
    return gate


class _TreeBlock(fs.FactorBlock):
    """Sum-product for all route prefixes in parallel on one directed tree."""

    def expectation_batch(self, likelihood):
        tree = self.distribution
        messages = likelihood.copy()
        for child in reversed(tree.order[1:]):
            parent = tree.parents[child]
            messages[:,parent] *= messages[:,child] @ tree.tables[child].T
        return messages[:,0] @ tree.root

    def conditioned(self, likelihood):
        mass, posterior = self.distribution.condition(likelihood)
        return mass, None if posterior is None else _TreeBlock(self.indices,posterior)


def scalar_replay(b, truth, dist, seed, model_d, env_d, visibility, price, cap, budget,
                  matched=False, *, p_open_vis=None, hub=None, physical_site_ids=None):
    """Exact compact-library reference including one shared visibility variable at the stress site."""
    from latentworld.v5_batch_replay import compact_routes
    q,r = b.shape
    if any(isinstance(k.distribution,fs.TreeDistribution) for part in b.components for k in part):
        parts = [[_TreeBlock(k.indices,k.distribution) if isinstance(k.distribution,fs.TreeDistribution)
                  else k for k in part] for part in b.components]
        b = fs.FactorizedBelief.mixture(b.weights,parts)
    gate = (_sensor_at_sites(b,visibility,matched) if p_open_vis is None
            else np.broadcast_to(np.asarray(p_open_vis, dtype=float), (r,)))
    model_det = np.broadcast_to(model_d,(q,r)).copy()
    env_det = np.broadcast_to(env_d,(q,r)).copy()
    if matched:
        model_det *= gate
        env_det *= gate
        gate = np.ones(r)
    unknown = np.ones(q,bool)
    counts = np.zeros(r,int)
    pos = r if hub is None else hub
    physical_site_ids = np.arange(r) if physical_site_ids is None else np.asarray(physical_site_ids,int)
    if physical_site_ids.shape!=(r,) or np.unique(physical_site_ids).size!=r:
        raise ValueError('Supply one distinct physical site ID per sensor channel')
    ref = b.marginals().copy()
    travel = 0.
    asks = 0
    for step in range(budget):
        if not unknown.any():
            break
        routes = compact_routes(ref,dist,pos,unknown,counts,budget-step,cap,model_det*gate,
                                full_map=b.full_map)
        if not routes.shape[1]:
            break
        if price is not None and not asks:
            voi = fs.shared_library_voi(b,routes,pos,unknown,dist,model_det,fail_penalty=100.,p_open_vis=gate)
            j = int(np.flatnonzero(unknown & (voi>=voi[unknown].max()-1e-10))[0])
            if voi[j] > price:
                asks += 1
                ev = np.ones_like(ref)
                ev[j] = 0.
                ev[j,truth[j]] = 1.
                _,b = b.condition(ev)
                ref[j] = ev[j]
        costs = fs.route_expected_costs(b,routes,pos,unknown,dist,model_det,fail_penalty=100.,p_open_vis=gate)
        idx = np.flatnonzero(costs <= costs.min()+1e-10)[0]
        site = int(routes[idx,0])
        travel += dist[pos,site]
        pos = site
        counts[site] += 1
        visit = int(counts[site])
        site_key = int(physical_site_ids[site])
        opened = fs._inspection_coin(seed,site_key,visit,0)<gate[site]
        hit = np.array([opened and unknown[j] and truth[j]==site and
                        fs._inspection_coin(seed,site_key,visit,j+1)<env_det[j,site] for j in range(q)])
        _,b = b.condition_visit_shared_occlusion(site,hit,gate[site],model_det,unfound=unknown)
        ref[unknown,site] *= 1-gate[site]*model_det[unknown,site]
        ref[hit] = 0.
        ref[hit,site] = 1.
        ref /= ref.sum(1,keepdims=True)
        unknown &= ~hit
        if b is None:
            break
    visits = int(counts.sum())
    total = float(travel+visits+asks*(price or 0))
    complete = not unknown.any()
    termination = ("complete" if complete else "zero_model_evidence" if b is None
                   else "horizon_exhausted" if visits >= budget else "no_admissible_site")
    return dict(inspections=visits, impossible_observation=b is None, termination=termination, visits=visits,revisits=visits-int(np.count_nonzero(counts)),found_all=not unknown.any(),
                travel_meters=float(travel),total_cost=total,asks=asks,
                penalized_cost=total+100.*bool(unknown.any()))


def synthetic_report(rows):
    from collections import defaultdict
    outcomes = defaultdict(lambda: np.zeros(4))
    shortcut = defaultdict(lambda: np.zeros(6))
    e3 = defaultdict(dict)
    terminal_history = defaultdict(list)
    paired = defaultdict(dict)
    transfer = defaultdict(lambda: defaultdict(lambda: np.zeros(7)))
    shift_cells = defaultdict(lambda: np.zeros(3))
    fitted_seeds = set()
    primary_coverage = defaultdict(int)
    seed_costs = defaultdict(lambda: np.zeros(2))
    smoke = False
    for row in rows:
        name = row['experiment']
        if name=='validation_lock':
            fitted_seeds.add(row['seed'])
            smoke |= row['cohort_scale']=='smoke'
            continue
        if name=='E2_shortcut':
            shortcut[row['household_id']] += [1,not row['bipartite'],row['has_triangle'],
                row['support_recovery']['ari'],row['support_spectral_recovery']['ari'],row['history_recovery']['ari']]
            if row.get('history_markov_recovery') is not None:
                terminal_history[row['household_id']].append([
                    row['support_recovery']['ari'],row['support_spectral_recovery']['ari'],
                    row['history_recovery']['ari'],row['history_markov_recovery']['ari'],
                    row['history_markov_recovery']['pair_f1']])
            continue
        group = (name,row['arm'],row['shift'],row['clock'],row['scenario'],row['family'],
                 row['deployment'],row['draw_count'])
        outcomes[group] += [1,row['penalized_cost'],row['found_all'],row['joint_nll']]
        if name=='E3':
            k = (row['family'],row['household_id'],row['deployment'])
            v = e3[k].setdefault(row['arm'],np.zeros(3))
            v += [1,row['penalized_cost'],row['joint_nll']]
        if name=='E1' and row['scenario']=='nominal' and row['deployment'] in PRIMARY:
            phase = 'forced' if row['is_forced_shift'] else 'ordinary'
            key = (row['shift'],row['clock'],row['family'],row['deployment'],phase)
            shift_cells[key] += [1,row['penalized_cost'],row['actual_displaced_count']]
        if (name=='E1' and row['shift']=='random' and row['scenario']=='nominal'
                and row['arm']=='D1H1' and row['deployment'] in PRIMARY):
            # Time/seed means inside each household. All arms see precisely the same CRN episodes.
            cell = (row['family'],row['clock'],row['household_id'])
            v = seed_costs[row['seed'],row['family'],row['deployment']]
            v += [1,row['penalized_cost']]
            bit = 1 << (60*(row['seed']-41)+row['t']-1)
            u = (*cell,row['deployment'])
            if primary_coverage[u] & bit:
                raise ValueError('Repeated seed/time in a primary cell')
            primary_coverage[u] |= bit
            value = paired[cell].setdefault(row['deployment'],[0,0.])
            value[0] += 1
            value[1] += row['penalized_cost']
            if row['family']!='independent' and row['deployment']!='analytic_product':
                v = transfer[cell][row['deployment']]
                gain = row['nominal_peer_gain']
                v += [1,row['found_all'],0. if gain is None else gain,gain is not None,
                      row.get('ari',0.)-row.get('random_ari',0.),
                      row.get('pair_f1',0.)-row.get('random_pair_f1',0.),row['nominal_peer_count']]
    report = dict(cells=[dict(keys=list(k),n=int(v[0]),mean_cost=v[1]/v[0],
                         completion=v[2]/v[0],mean_nll=v[3]/v[0]) for k,v in sorted(outcomes.items())],
                  cell_keys=['experiment','arm','shift','clock','scenario','family','deployment','draw_count'])
    if e3:
        effects = defaultdict(list)
        for (family,hid,mode),cell in sorted(e3.items()):
            def arm(k):
                return cell[k][1:]/cell[k][0]
            for intervention,prefix in [('retrained',''),('frozen','frozen_')]:
                v11 = arm('D1H1')
                v10,v01,v00 = (arm(prefix+k) for k in ('D1H0','D0H1','D0H0'))
                for k,delta in [('direct_at_hop_on',v11-v01),('direct_at_hop_off',v10-v00),
                                ('hop_at_direct_on',v11-v10),('hop_at_direct_off',v01-v00),
                                ('interaction',v11-v01-v10+v00),('remove_hop2',arm(prefix+'no_hop2')-v11)]:
                    effects[(intervention,family,mode,k)].append(delta)
        report['E3_household_paired'] = [dict(intervention=k[0],family=k[1],deployment=k[2],
            contrast=k[3],households=len(v),delta_cost=np.mean(v,0)[0],delta_nll=np.mean(v,0)[1])
            for k,v in sorted(effects.items())]
    if shift_cells:
        report['phases'] = [dict(shift=k[0],clock=k[1],family=k[2],deployment=k[3],phase=k[4],
                                 n=int(v[0]),cost=v[1]/v[0],actually_displaced=v[2]/v[0])
                            for k,v in sorted(shift_cells.items())]
    if shortcut:
        values = np.stack([v[1:]/v[0] for v in shortcut.values()]).mean(0)
        report['geometry_audit'] = dict(zip(('non_bipartite','has_triangle','support_ari','support_spectral_ari','history_ari'),values))
        report['geometry_audit']['exceeds_95_percent_non_bipartite'] = bool(values[0]>.95)
    if terminal_history:
        terminal = np.mean([np.mean(v,axis=0) for v in terminal_history.values()],axis=0)
        report['terminal_identifiability'] = dict(zip(
            ('support_ari','support_spectral_ari','history_mi_ari','history_markov_ari','history_markov_f1'),terminal))
    if paired:
        # Bootstrap paired layouts across clock modes. Public layouts are matched
        # across designs by cohort index, hence the two clocks are not independent homes.
        panels = defaultdict(lambda: defaultdict(list))
        for (family,clock,hid),by_mode in paired.items():
            if len(by_mode)!=3 or len({v[0] for v in by_mode.values()})!=1:
                raise ValueError('Incomplete nominal matched-measure comparison')
            other = 'analytic_product' if family=='independent' else 'monolithic'
            d = by_mode['learned_factorized'][1]/by_mode['learned_factorized'][0]-by_mode[other][1]/by_mode[other][0]
            panels[family][hid%1000].append(d)
        rng = np.random.default_rng(5001)
        tests = []
        boot_errors = {}
        for label,families,margin in [('H1',('linked','mixed'),0.),('H2',('independent',),.25)]:
            means,draws = [],[]
            for family in families:
                if not panels[family]:
                    break
                v = np.array([np.mean(ds) for _,ds in sorted(panels[family].items())])
                means.append(v.mean())
                draws.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1))
            if len(means)!=len(families):
                continue
            delta = float(np.mean(means))
            replicates = np.mean(draws,axis=0)
            boot_errors[label] = replicates-delta
            p = (1+np.count_nonzero(replicates-delta <= delta-margin))/10001.
            tests.append(dict(hypothesis=label,delta=delta,margin=margin,p=p,
                              percentile_ci95=np.quantile(replicates,[.025,.975]).tolist()))
        last = 0.
        for rank,test in enumerate(sorted(tests,key=lambda x:x['p'])):
            last = min(1.,max(last,(len(tests)-rank)*test['p']))
            test['holm_p'] = last
        report['paired_primary'] = tests
        seed_effects = []
        for seed in sorted(fitted_seeds):
            def cost(family,method):
                n,total = seed_costs[seed,family,method]
                return total/n if n else None
            effects = {}
            for label,families,control in [('H1',('linked','mixed'),'monolithic'),
                                            ('H2',('independent',),'analytic_product')]:
                differences = []
                for family in families:
                    x,y = cost(family,'learned_factorized'),cost(family,control)
                    if x is not None and y is not None:
                        differences.append(x-y)
                if len(differences)==len(families):
                    effects[label] = float(np.mean(differences))
            seed_effects.append(dict(seed=seed,**effects))
        report['training_seed_effects_eq_m'] = seed_effects
        if len(seed_effects)>1:
            report['between_seed_sd_eq_m'] = {k:float(np.std([row[k] for row in seed_effects],ddof=1))
                for k in ('H1','H2') if all(k in row for row in seed_effects)}
        # Invert the Holm test of each boundary with the other null held at
        # its registered boundary. If the other null rejects at alpha/2,
        # the focal one has alpha available; otherwise it must pass alpha/2.
        for row in tests:
            other = [x['p'] for x in tests if x is not row]
            alpha = .05 if not other or max(other)<=.025 else .025
            errors = np.sort(boot_errors[row['hypothesis']])
            rank = max(0,int(np.floor(alpha*(len(errors)+1)))-1)
            row['holm_one_sided_upper_eq_m'] = row['delta']-float(errors[rank])
        eligible = (not smoke and len(fitted_seeds)==5 and
                    all(len(panels[f])==64 for f in ('linked','mixed','independent')) and
                    all(len(x)==2 for homes in panels.values() for x in homes.values()) and
                    all(bits==(1<<300)-1 for bits in primary_coverage.values()))
        report['confirmatory_cohort_complete'] = eligible
        for row in tests:
            row['decision'] = ('reject_null' if row['holm_p']<.05 else 'inconclusive') if eligible else 'diagnostic_only'
        # Equal-weight matched clock copies, then bootstrap the same household
        # indices for all four prespecified positive-direction secondary effects.
        by_family = defaultdict(lambda: defaultdict(list))
        for (family,clock,hid),cell in transfer.items():
            a,b = cell['learned_factorized'],cell['monolithic']
            if a[0]!=b[0] or a[3]!=b[3] or a[3]==0:
                raise ValueError('Incomparable common-probe coverage')
            by_family[family][hid%1000].append([a[1]/a[0]-b[1]/b[0],a[2]/a[3]-b[2]/b[3],
                                                a[4]/a[0],a[5]/a[0]])
        if by_family:
            means,reps = [],[]
            for fam,homes in sorted(by_family.items()):
                values = np.stack([np.mean(x,0) for _,x in sorted(homes.items())])
                means.append(values.mean(0))
                reps.append(values[rng.integers(len(values),size=(10000,len(values)))].mean(1))
            effect = np.mean(means,0)
            boot = np.mean(reps,0)
            pvalues = (1+np.count_nonzero(boot-effect>=effect,axis=0))/10001.
            order = np.argsort(pvalues,kind='stable')
            adjusted = np.empty(4)
            adjusted[order] = np.minimum(1.,np.maximum.accumulate(pvalues[order]*np.arange(4,0,-1)))
            report['paired_secondary'] = [dict(endpoint=metric,effect=effect[j],p=pvalues[j],
                                                holm_p=adjusted[j],ci95=np.quantile(boot[:,j],[.025,.975]))
                for j,metric in enumerate(('completion','unseen_peer_gain','ari_minus_size_matched','f1_minus_size_matched'))]
    return report
