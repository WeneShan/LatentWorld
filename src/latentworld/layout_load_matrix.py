"""Static-layout load matrix for the complete P4 Direct Reader.

Each stage keeps the complete TemporalReader/FactReader path and changes only
the number/content of static public-layout records.  Training uses observed
queries only and stops after the same number of gradient-bearing updates for
every stage.  No simulator truth, test split, Bottleneck, or Flow is used.
"""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from .common import DATA, ROOT, read_json, write_json
from .hardroute_model import HardRouteTeacher
from .observed_factorial import _fact_records
from .real_direct_data import real_records
from .reference_data import ReferenceCorpus
from .reference_metrics import direct_logits, evaluate, summary
from .reference_model import listwise_loss
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories
from .model import TextEncoder


STAGES = ('l0_none', 'l1_25', 'l2_50', 'l3_100', 'l4_distractor')
FRACTIONS = {'l0_none': 0., 'l1_25': .25, 'l2_50': .5, 'l3_100': 1.}


def _fixed_subset(count, size, seed):
    return sorted(random.Random(seed).sample(range(count), min(count, size)))


def _split_records(context, events, now):
    records = real_records(context, events, now)
    static = [r for r in records if r.get('fact') is None and r.get('event_time') is None]
    dynamic = [r for r in records if not (r.get('fact') is None and r.get('event_time') is None)]
    return static, dynamic


def _distractors(count, seed):
    rng = random.Random(seed)
    records = []
    for i in range(count):
        records.append(dict(
            text=f'unrelated public-layout distractor {rng.randrange(10**9)}',
            features=[0., 0., 1., 0., 1., 0., 0., 0.],
            fact=None, event_time=None))
    return records


class LayoutLoadTeacher(HardRouteTeacher):
    """Hard-route full Direct with controlled static-record load."""

    def __init__(self, cfg, encoder, prior, mode):
        super().__init__(cfg, encoder, prior)
        if mode not in STAGES:
            raise ValueError(f'Unknown layout-load stage: {mode}')
        self.layout_mode = mode

    def _records(self, context, events, now):
        static, dynamic = _split_records(context, events, now)
        if self.layout_mode == 'l4_distractor':
            selected = _distractors(len(static), 1701 + len(static))
        else:
            fraction = FRACTIONS[self.layout_mode]
            count = int(round(len(static) * fraction))
            # Use a deterministic, order-independent subset so the 25/50%
            # stages do not accidentally mean "first nodes only".
            selected_ids = set(random.Random(1701 + len(static)).sample(
                range(len(static)), count))
            selected = [record for i, record in enumerate(static) if i in selected_ids]
        return selected + dynamic

    def forward(self, context, events, now):
        self.reader.set_route(context, events, self.prior)
        return self.encode_records(self._records(context, events, now))


def _census(model, corpus, indices):
    counts = dict(total=0, static=0, dynamic=0)
    for index in indices:
        ex = corpus.examples[index]
        scene, prefix = corpus.scenes[ex['scene']], ex['prefix']
        static, dynamic = _split_records(scene['public']['context'], scene['events'][:prefix],
                                         scene['events'][prefix - 1]['time'] if prefix else 0.)
        if model.layout_mode == 'l4_distractor':
            chosen = len(static)
        else:
            chosen = int(round(len(static) * FRACTIONS[model.layout_mode]))
        counts['total'] += chosen + len(dynamic)
        counts['static'] += chosen
        counts['dynamic'] += len(dynamic)
    n = max(1, len(indices))
    counts['mean_total'] = counts['total'] / n
    counts['mean_static'] = counts['static'] / n
    counts['mean_dynamic'] = counts['dynamic'] / n
    return counts


def _train_stage(model, corpus, train_indices, val_corpus, val_indices, cfg, output, updates):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['direct_lr'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 913)
    history = []
    model.train()
    for step in range(1, updates + 1):
        index = train_indices[rng.randrange(len(train_indices))]
        scored = direct_logits(model, corpus, [index], rename=True, permutation=True,
                               seed=rng.randrange(2 ** 31))
        logits, meta = scored[0]
        if getattr(model.reader, 'last_route', None) != 'observed':
            raise RuntimeError('Layout matrix received a non-observed training query')
        positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']]],
                                dtype=torch.bool, device=device)
        loss = listwise_loss(logits.view(1, -1), positive, torch.ones_like(positive))
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite layout matrix loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == updates:
            row = dict(step=step, loss=float(loss.detach()), grad_norm=float(norm))
            history.append(row)
            print('LAYOUT MATRIX', model.layout_mode, row, flush=True)

    model.eval()
    train_rows = evaluate(model, corpus, train_indices, seed=901)
    val_rows = evaluate(model, val_corpus, val_indices, seed=902)
    renamed = evaluate(model, val_corpus, val_indices, rename=True, seed=1931)
    permuted = evaluate(model, val_corpus, val_indices, permutation=True, seed=1932)
    result = dict(stage=model.layout_mode, updates=updates, history=history,
                  train=summary(train_rows), val=summary(val_rows),
                  id_renamed=summary(renamed),
                  candidate_permutation=dict(
                      top_set_consistency=sum(set(a['top_set']) == set(b['top_set'])
                                              for a, b in zip(val_rows, permuted)) / max(1, len(val_rows)),
                      rule_agreement=sum(r['rule_agreement'] for r in permuted) / max(1, len(permuted))),
                  census=_census(model, corpus, train_indices),
                  test_accessed=False, simulator_truth_used=False,
                  bottleneck_used=False, flow_started=False)
    torch.save(dict(stage=model.layout_mode, config=cfg, model=model.state_dict(),
                    test_accessed=False, bottleneck_used=False, flow_started=False),
               output / 'checkpoint.pt')
    write_json(output / 'evaluation.json', result)
    return result


def run(args):
    cfg = read_json(args.config)
    seed_all(cfg['seed'])
    device = torch.device('cuda')
    train_data = LoadedTrajectories(args.dataset, 'train')
    val_data = LoadedTrajectories(args.dataset, 'val')
    prior = fit_prior(train_data)
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    train = ReferenceCorpus(train_data, prior, cfg, 'p4_direct', encoder)
    val = ReferenceCorpus(val_data, prior, cfg, 'p4_direct', encoder)
    # Same fixed observed pools for every stage; prior-only queries never enter
    # the optimization stream, so each row has the same effective update count.
    selected_train = _fixed_subset(len(train), cfg['tiny_queries'], cfg['seed'] + 701)
    train_indices = [i for i in selected_train if train.examples[i]['rule']['source'] == 'last_observed']
    val_indices = [i for i, ex in enumerate(val.examples) if ex['rule']['source'] == 'last_observed']
    if not train_indices or not val_indices:
        raise RuntimeError('Layout matrix requires observed train and validation queries')
    results = []
    for stage in STAGES:
        seed_all(cfg['seed'])
        model = LayoutLoadTeacher(cfg['direct_config'], encoder, prior, stage).to(device)
        result = _train_stage(model, train, train_indices, val, val_indices, cfg,
                              Path(args.output) / stage, cfg['layout_updates'])
        results.append(result)
        del model
        torch.cuda.empty_cache()
    report = dict(status='completed', stages=results, train_observed=len(train_indices),
                  val_observed=len(val_indices), updates=cfg['layout_updates'],
                  scope=dict(test_accessed=False, simulator_truth_used=False,
                             bottleneck_used=False, flow_started=False))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'summary.json', report)
    lines = ['# Static Layout Token Load Matrix', '',
             'Complete HardRoute TemporalReader/FactReader; observed rule imitation only.',
             'Every stage uses the same observed update budget and fixed observed pools.',
             'No test, simulator truth, Bottleneck, or Flow.', '',
             '| Stage | Mean static | Mean dynamic | Updates | Train rule | Val rule | Val moved | ID renamed | Candidate top-set |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['stage']} | {r['census']['mean_static']:.1f} | {r['census']['mean_dynamic']:.1f} | "
                     f"{r['updates']} | {r['train']['rule_agreement']:.4f} | "
                     f"{r['val']['rule_agreement']:.4f} | "
                     f"{r['val']['groups']['moved']['rule_agreement']:.4f} | "
                     f"{r['id_renamed']['rule_agreement']:.4f} | "
                     f"{r['candidate_permutation']['top_set_consistency']:.4f} |")
    lines += ['', 'L0/L1/L2/L3 vary static public-layout records; L4 uses equal-count synthetic distractor records.']
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/layout_load_matrix.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
