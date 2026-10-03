"""Identical sampler/optimizer/update budgets for every actual-path stage."""
import json
import random
import time
from pathlib import Path

import torch

from .common import write_json
from .flow_artifacts import atomic_save
from .reference_data import collate
from .reference_metrics import check_deadline, direct_logits, evaluate, summary
from .reference_model import listwise_loss
from .reader_delta_pipeline import final_eval, _rms_logits
from .reference_metrics import equivariance, intervention_comparison, final_evaluation


def tiny_indices(corpus, cfg):
    return sorted(random.Random(cfg['seed'] + 701).sample(range(len(corpus)), cfg['tiny_queries']))


def train_stage(model, train, val, output, cfg, stage, deadline, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tiny = stage.endswith('_tiny')
    indices = tiny_indices(train, cfg) if tiny else list(range(len(train)))
    updates = cfg['tiny_updates'] if tiny else cfg['train_updates']
    device = next(model.parameters()).device
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['direct_lr'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 23)
    step, best_state, best_key = 0, None, (-1.,)
    sampled, routes = [], {}
    checkpoint = output / 'checkpoint.pt'
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device)
        if saved['config'] != cfg or saved['stage'] != stage:
            raise ValueError('Actual-path resume identity mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step, best_state, best_key = saved['step'], saved['best_state'], tuple(saved['best_key'])
        rng.setstate(saved['rng'])
        sampled, routes = saved['sampled'], saved['routes']
    start = time.time()
    last = {}

    def save():
        atomic_save(checkpoint, dict(config=cfg, stage=stage, model=model.state_dict(),
            optimizer=optimizer.state_dict(), step=step, best_state=best_state,
            best_key=best_key, rng=rng.getstate(), sampled=sampled, routes=routes,
            authorizes_flow=False, test_accessed=False))
        write_json(output / 'status.json', dict(status='running', stage=stage, updates=step,
            authorizes_flow=False, test_accessed=False, flow_started=False))

    try:
        while step < updates:
            check_deadline(deadline)
            index = indices[rng.randrange(len(indices))]
            augmentation_seed = rng.randrange(2 ** 31)
            sampled.append([index, augmentation_seed])
            model.train()
            if train.stage == 'p4_direct':
                logits, meta = direct_logits(model, train, [index], rename=True, permutation=True,
                    seed=augmentation_seed, deadline=deadline)[0]
                logits = logits[None]
                positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']]], device=device)
                valid = torch.ones_like(positive)
            else:
                batch, positive, metadata = collate([train.item(index, rename=True, permutation=True,
                    rng=random.Random(augmentation_seed))], device)
                logits, meta, valid = model(batch), metadata[0], batch['candidate_mask']
            source = meta['source']
            routes[source] = routes.get(source, 0) + 1
            optimizer.zero_grad(set_to_none=True)
            loss = listwise_loss(logits, positive, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite actual-path loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters, cfg['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            last = dict(step=step, loss=float(loss.detach()), grad_norm=float(grad),
                        source=source, elapsed_seconds=time.time()-start)
            if step == 1 or step % 25 == 0:
                with (output / 'training.jsonl').open('a') as stream:
                    stream.write(json.dumps(last)+'\n')
                print('ACTUAL TRAIN', stage, last, flush=True)
            if step % cfg['validation_every'] == 0 or step == updates:
                tr_ids = indices if tiny else sorted(random.Random(201).sample(range(len(train)),512))
                va_ids = [] if tiny else sorted(random.Random(307).sample(range(len(val)),400))
                tr = summary(evaluate(model,train,tr_ids,seed=901,deadline=deadline))
                va = summary(evaluate(model,val,va_ids,seed=902,deadline=deadline))
                key = (tr['rule_agreement'],) if tiny else (va['rule_agreement'], tr['rule_agreement'])
                if key >= best_key:
                    best_key=key
                    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                write_json(output/'quick_validation.json',dict(step=step,train=tr,val=va))
                print('ACTUAL VALIDATE',stage,step,key,flush=True)
            if step % cfg['checkpoint_every']==0 or step==updates:
                save()
    except TimeoutError:
        save()
        # A partial training budget must never be called a model quality failure.
        write_json(output/'status.json',dict(status='time_limit',stage=stage,updates=step,
            required_updates=updates,authorizes_flow=False,test_accessed=False))
        raise
    model.load_state_dict(best_state)
    write_json(output/'sampling.json',dict(indices=indices if tiny else 'all train queries',
        sampled=sampled,routes=routes,updates=step,batch_size=1,lr=cfg['direct_lr']))
    return step, best_key, last


def final_metrics(model,train,val,stage,output,deadline):
    result=final_eval(model,train,val,stage,output,deadline)
    from .common import read_json
    rows=read_json(output/'rows.json.gz')
    tiny=stage.endswith('_tiny')
    corpus=train if tiny else val
    normal=rows['train'] if tiny else rows['val']
    indices=[r['index'] for r in normal]
    if tiny:
        interventions={}
        for kind in ('zero','other_scene','shuffle'):
            changed=evaluate(model,corpus,indices,intervention=kind,seed=1933,deadline=deadline)
            rows[kind]=changed
            interventions[kind]=summary(changed)
            if kind=='shuffle':
                interventions['shuffle_equivariance']=equivariance(normal,changed)
            else:
                interventions[kind+'_comparison']=intervention_comparison(normal,changed)
        paired_ids=[r['index'] for r in normal if r['source']=='last_observed']
        paired=evaluate(model,corpus,paired_ids,intervention='paired',seed=1934,deadline=deadline)
        before={r['index']:r for r in normal}
        result['paired']=dict(count=len(paired),both_correct=sum(
            r['rule_agreement'] and before[r['index']]['rule_agreement'] for r in paired)/max(1,len(paired)))
        rows['paired']=paired
        result['interventions']=interventions
    result['logits'].update(
        delta_zero_rms=_rms_logits(normal,rows['zero']),
        delta_other_rms=_rms_logits(normal,rows['other_scene']),
        mean=sum(sum(r['logits'])/len(r['logits']) for r in normal)/max(1,len(normal)),
        entropy=summary(normal)['mean_entropy'],
        top1_histogram=summary(normal)['top1_histogram'])
    write_json(output/'rows.json.gz',rows)
    write_json(output/'evaluation.json',result)
    return result


def train_actual(model, train, val, output, cfg, stage, deadline, resume=False):
    """Train D1-D4 through the real context/events API, never a packed proxy."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tiny = stage.endswith('_tiny')
    indices = tiny_indices(train, cfg) if tiny else list(range(len(train)))
    updates = cfg['tiny_updates'] if tiny else cfg['train_updates']
    device = next(model.parameters()).device
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['direct_lr'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 23)
    step, best_state, best_key = 0, None, (-1.,)
    checkpoint = output / 'checkpoint.pt'
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device)
        if saved['config'] != cfg or saved['stage'] != stage:
            raise ValueError('Actual path checkpoint identity mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        step, best_state, best_key = saved['step'], saved['best_state'], tuple(saved['best_key'])
        rng.setstate(saved['rng'])
    started = time.time(); last = {}
    while step < updates:
        check_deadline(deadline)
        index = indices[rng.randrange(len(indices))]
        augment_seed = rng.randrange(2 ** 31)
        logits, meta = direct_logits(model, train, [index], rename=True, permutation=True,
                                     seed=augment_seed, deadline=deadline)[0]
        positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']],
                                 ], dtype=torch.bool, device=device)
        valid = torch.ones_like(positive)
        optimizer.zero_grad(set_to_none=True)
        loss = listwise_loss(logits.view(1, -1), positive, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite actual P4 loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step(); step += 1
        last = dict(step=step, loss=float(loss.detach()), grad_norm=float(grad), source=meta['source'],
                    route=getattr(model.reader, 'last_route', None), elapsed_seconds=time.time()-started)
        if step == 1 or step % 25 == 0:
            with (output / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(last) + '\n')
            print('ACTUAL TRAIN', stage, last, flush=True)
        if step % cfg['validation_every'] == 0 or step == updates:
            quick = indices if tiny else sorted(random.Random(201).sample(range(len(train)), 512))
            rows = evaluate(model, train, quick, seed=901, deadline=deadline)
            tr = summary(rows)
            key = (tr['rule_agreement'],)
            if key >= best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            write_json(output / 'quick_validation.json', dict(step=step, train=tr, val=None))
            print('ACTUAL VALIDATE', stage, step, tr['rule_agreement'], flush=True)
        if step % cfg['checkpoint_every'] == 0 or step == updates:
            atomic_save(checkpoint, dict(config=cfg, stage=stage, model=model.state_dict(),
                optimizer=optimizer.state_dict(), step=step, best_state=best_state,
                best_key=best_key, rng=rng.getstate(), authorizes_flow=False,
                test_accessed=False))
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return step, best_key, last


def evaluate_actual(model, train, val, output, stage, deadline, tiny_indices_value=None):
    tiny = stage.endswith('_tiny')
    if tiny:
        indices = tiny_indices_value if tiny_indices_value is not None else tiny_indices(train, train.cfg)
        normal = evaluate(model, train, indices, seed=901, deadline=deadline)
        renamed = evaluate(model, train, indices, rename=True, seed=1932, deadline=deadline)
        candidate = evaluate(model, train, indices, permutation=True, seed=1931, deadline=deadline)
        result = dict(stage=stage, train=summary(normal), val=dict(count=0, rule_agreement=None, groups={}, sources={}),
            candidate_permutation=equivariance(normal, candidate), id_renamed=summary(renamed),
            interventions=None, paired=None, simulator_truth_used=False, authorizes_flow=False)
        return result
    return final_evaluation(model, train, val, 'p4_direct', output, deadline, None)


@torch.no_grad()
def reference_probe(model,corpus,indices,deadline):
    """Oracle-sighting probe for evaluation ONLY; never passed to forward()."""
    from .real_direct_data import real_records
    import torch.nn.functional as F
    result=[]
    model.eval()
    for index in indices:
        check_deadline(deadline)
        ex=corpus.examples[index]
        if ex['rule']['source']!='last_observed':
            continue
        scene=corpus.scenes[ex['scene']]
        events=scene['events'][:ex['prefix']]
        context=scene['public']['context']; query=ex['rule']['query']
        records=real_records(context,events,events[-1]['time'])
        matching=[i for i,r in enumerate(records) if r['fact'] is not None and r['fact']['subject']==query.subject]
        latest=max(records[i]['event_time'] for i in matching)
        selected=[i for i in matching if records[i]['event_time']==latest]
        memory=model(context,events,events[-1]['time'])
        candidates=model.reader.query_values(query)
        before=model.reader.values(model.reader.memory_norm(memory))[:,selected].mean(1,keepdim=True)
        after=model.reader.read_features(memory,query)
        before_scores=(F.normalize(before,dim=-1)*F.normalize(candidates,dim=-1)).sum(-1).flatten()
        after_scores=(F.normalize(after,dim=-1)*F.normalize(candidates,dim=-1)).sum(-1).flatten()
        positives=ex['rule']['positives']
        result.append(dict(index=index,before=query.candidates[int(before_scores.argmax())] in positives,
            after=query.candidates[int(after_scores.argmax())] in positives))
    return dict(count=len(result),before_accuracy=sum(r['before'] for r in result)/max(1,len(result)),
        after_accuracy=sum(r['after'] for r in result)/max(1,len(result)),rows=result,
        scope='Oracle latest-sighting values before attention vs actual read; evidence-only diagnostic, not training input.')
