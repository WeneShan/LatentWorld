"""Differential audit of the successful pointer path vs full P4 Direct.

This is deliberately an evaluation-only diagnostic.  It uses the same fixed
tiny prefix set and compares the public records fed into each path, their
memory shapes, and the full Direct checkpoint under event-only records.  No
simulator labels, test split, Bottleneck, or Flow are used.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from .common import DATA, ROOT, read_json, write_json
from .hardroute_model import HardRouteTeacher
from .observed_factorial import (_fact_records, ObservedCorpus, FactorTeacher,
                                 factor_logits)
from .real_direct_data import real_records
from .reference_data import ReferenceCorpus
from .reference_metrics import direct_logits
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


def _fixed_subset(count, size, seed):
    return sorted(random.Random(seed).sample(range(count), min(count, size)))


def _digest_records(records):
    rows = []
    for r in records:
        fact = r.get('fact')
        rows.append(dict(text=r.get('text'), features=list(r.get('features', [])),
                         event_time=r.get('event_time'),
                         fact=None if fact is None else dict(fact)))
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _record_census(records):
    return dict(count=len(records), static=sum(r.get('fact') is None and r.get('event_time') is None
                                                for r in records),
                event=sum(r.get('event_time') is not None for r in records),
                facts=sum(r.get('fact') is not None for r in records),
                digest=_digest_records(records))


def _raw_trace(corpus, index):
    """Return the first, model-independent divergence for one prefix."""
    ex = corpus.examples[index]
    scene, prefix = corpus.scenes[ex['scene']], ex['prefix']
    context, events = scene['public']['context'], scene['events'][:prefix]
    now = events[-1]['time'] if events else 0.
    full = real_records(context, events, now)
    event_only = _fact_records(context, events, now)
    def kinds(records):
        return [('event_fact' if r.get('fact') is not None else
                 ('static' if r.get('event_time') is None else 'other')) for r in records]
    full_kinds, event_kinds = kinds(full), kinds(event_only)
    full_facts = [r.get('fact') for r in full if r.get('fact') is not None]
    event_facts = [r.get('fact') for r in event_only if r.get('fact') is not None]
    return dict(index=index, scene=ex['scene'], prefix=prefix,
                source=ex['rule']['source'], subject=ex['rule']['query'].subject,
                full=_record_census(full), event_only=_record_census(event_only),
                full_kinds_prefix=full_kinds[:16], event_only_kinds_prefix=event_kinds[:16],
                full_memory_shape=[1, len(full), corpus.cfg.get('dimension')],
                event_only_memory_shape=[1, len(event_only), corpus.cfg.get('dimension')],
                event_fact_sequence_equal=full_facts == event_facts,
                first_divergence=dict(boundary='raw_record_interface', full_index=0,
                    event_only_index=0, full_kind=full_kinds[0] if full_kinds else None,
                    event_only_kind=event_kinds[0] if event_kinds else None,
                    reason='full P4 prepends static layout nodes/edges; diagnostic starts with event facts'))


def _run_raw_only(args):
    cfg = read_json(args.config)
    data = LoadedTrajectories(args.dataset, 'train')
    prior = fit_prior(data)
    corpus = ReferenceCorpus(data, prior, cfg, 'p4_direct', encoder=None)
    indices = _fixed_subset(len(corpus), cfg['tiny_queries'], cfg['seed'] + 701)
    traces = [_raw_trace(corpus, i) for i in indices]
    report = dict(status='completed', mode='raw_only', split='train', indices=indices,
                  traces=traces, test_accessed=False,
                  aggregate=dict(queries=len(traces), observed=sum(t['source'] == 'last_observed' for t in traces),
                      full_record_lengths=sorted(set(t['full']['count'] for t in traces)),
                      event_record_lengths=sorted(set(t['event_only']['count'] for t in traces)),
                      event_fact_sequence_equal_rate=sum(t['event_fact_sequence_equal'] for t in traces) / max(1, len(traces)),
                      full_static_mean=sum(t['full']['static'] for t in traces) / max(1, len(traces)),
                      first_divergence='full P4 real_records vs B4/U event-only _fact_records'))
    write_json(args.output, report)
    print(json.dumps(report['aggregate'], indent=2), flush=True)
    return report


def _pack(logits, candidates, positives):
    values = logits.detach().float().flatten().cpu().tolist()
    pred = candidates[max(range(len(values)), key=values.__getitem__)]
    return dict(prediction=pred, positives=list(positives),
                rule_agreement=pred in positives, logits=values,
                top_set=[c for c, s in zip(candidates, values) if max(values) - s <= 1e-5])


@torch.no_grad()
def _evaluate_factor(model, corpus, indices):
    rows = []
    for index in indices:
        logits, meta, _ = factor_logits(model, corpus, index)
        rows.append(_pack(logits, meta['candidates'], meta['positives']) |
                    dict(index=index, source=meta['source']))
    return rows


@torch.no_grad()
def _evaluate_full_variant(model, corpus, indices, variant):
    rows, census = [], Counter()
    for index in indices:
        ex = corpus.examples[index]
        scene, prefix = corpus.scenes[ex['scene']], ex['prefix']
        context, events = scene['public']['context'], scene['events'][:prefix]
        now = events[-1]['time'] if events else 0.
        if variant == 'full_records':
            records = real_records(context, events, now)
        elif variant == 'event_records':
            records = _fact_records(context, events, now)
        else:
            raise ValueError(variant)
        census.update(dict(records=len(records), static=sum(r.get('fact') is None and r.get('event_time') is None
                                                             for r in records),
                           events=sum(r.get('event_time') is not None for r in records)))
        model.reader.set_route(context, events, corpus.prior)
        memory = model.encode_records(records)
        logits = model.reader(memory, ex['rule']['query']).reshape(-1)
        rows.append(_pack(logits, list(ex['rule']['query'].candidates), ex['rule']['positives']) |
                    dict(index=index, source=ex['rule']['source'], memory_shape=list(memory.shape),
                         record_count=len(records)))
    return rows, dict(census)


def _summary(rows):
    observed = [r for r in rows if r['source'] == 'last_observed']
    return dict(count=len(rows), agreement=sum(r['rule_agreement'] for r in rows) / max(1, len(rows)),
                observed_count=len(observed), observed_agreement=sum(r['rule_agreement'] for r in observed) / max(1, len(observed)),
                prior_count=len(rows) - len(observed))


def run(args):
    seed_all(args.seed)
    device = torch.device('cuda')
    cfg = read_json(args.config)
    dataset = Path(args.dataset)
    train_data = LoadedTrajectories(dataset, 'train')
    prior = fit_prior(train_data)
    encoder = __import__('latentworld.model', fromlist=['TextEncoder']).TextEncoder(
        device, cfg['text_encoder_path'], pool_max_length=128)
    reference = ReferenceCorpus(train_data, prior, cfg, 'p4_direct', encoder)
    observed = ObservedCorpus(train_data, prior)
    indices = _fixed_subset(len(reference), cfg['tiny_queries'], cfg['seed'] + 701)
    observed_indices = [i for i in indices if reference.examples[i]['rule']['source'] == 'last_observed']

    direct_cfg = cfg['direct_config']
    full = HardRouteTeacher(direct_cfg, encoder, prior).to(device)
    payload = torch.load(args.full_checkpoint, map_location='cpu')
    full.load_state_dict(payload['model'], strict=True)
    full.eval()
    factor_cfg = read_json(args.factor_config)
    good = FactorTeacher(factor_cfg, encoder, 'old', 'old', bridge=True).to(device)
    good_payload = torch.load(args.factor_checkpoint, map_location='cpu')
    good.load_state_dict(good_payload['model'], strict=True)
    good.eval()

    records = []
    for index in observed_indices:
        ex = reference.examples[index]
        scene, prefix = reference.scenes[ex['scene']], ex['prefix']
        events = scene['events'][:prefix]
        now = events[-1]['time'] if events else 0.
        factor = _fact_records(scene['public']['context'], events, now)
        full_records = real_records(scene['public']['context'], events, now)
        records.append(dict(index=index, scene=ex['scene'], prefix=prefix,
                            subject=ex['rule']['query'].subject,
                            factor=_record_census(factor), full=_record_census(full_records),
                            full_memory_shape=list(full.encode_records(full_records).shape),
                            event_memory_shape=list(full.encode_records(factor).shape)))

    good_rows = _evaluate_factor(good, observed, observed_indices)
    full_rows, full_census = _evaluate_full_variant(full, reference, observed_indices, 'full_records')
    event_rows, event_census = _evaluate_full_variant(full, reference, observed_indices, 'event_records')
    report = dict(status='completed', indices=indices, observed_indices=observed_indices,
                  record_summary=dict(samples=records,
                      factor_records=sum(r['factor']['count'] for r in records) / max(1, len(records)),
                      full_records=sum(r['full']['count'] for r in records) / max(1, len(records))),
                  good_factor=_summary(good_rows), full_records=_summary(full_rows),
                  event_records_same_full_model=_summary(event_rows),
                  full_census=full_census, event_census=event_census,
                  first_divergence='raw evidence serialization: FactorTeacher consumes event fact records only; HardRouteTeacher consumes static nodes/edges plus events',
                  scope=dict(test_accessed=False, simulator_truth_used=False, bottleneck_used=False, flow_started=False))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/corrected_hardroute_direct.json'))
    parser.add_argument('--factor-config', default=str(ROOT / 'runs/observed_factorial_active2_seed0/config.json'))
    parser.add_argument('--factor-checkpoint', default=str(ROOT / 'runs/observed_factorial_active2_seed0/o3_old_old/checkpoint.pt'))
    parser.add_argument('--full-checkpoint', required=False,
                        help='Full Direct checkpoint (required unless --raw-only)')
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--raw-only', action='store_true',
                        help='CPU-only record/interface audit; no checkpoints or GPU required')
    args = parser.parse_args()
    if args.raw_only:
        # raw-only intentionally bypasses seed_all(), CUDA, TextEncoder, and
        # checkpoint loading. It is safe to run on a login node for debugging.
        _run_raw_only(args)
        return
    if not args.full_checkpoint:
        parser.error('--full-checkpoint is required unless --raw-only is set')
    run(args)


if __name__ == '__main__':
    main()
