"""Tiny Prior/Null Fallback Ladder.

This diagnostic uses the fixed 64-query R1 tiny bank.  It never opens the test
split and never constructs a bottleneck or Flow target.  N1--N3 are small
category-only scorers; N4/N5 compose their outputs with the already-trained
observed branch to distinguish hard routing from the old learned fallback.
"""

import argparse
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import read_json, write_json
from .data import locations
from .real_direct_data import rule_targets
from .reference_data import identity_code
from .reference_model import listwise_loss
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


def _examples(dataset, prior, indices):
    examples = []
    for index in indices:
        scene, prefix = index
        public, _, _ = dataset.load(scene)
        target = rule_targets(public, prefix, prior)
        options = list(target['query'].candidates)
        nodes = {n['id']: n for n in public['context']['nodes']}
        qcat = identity_code('category', target['query'].subject_category, 32)
        ccat = torch.stack([identity_code('category', nodes[c]['category'], 32) for c in options])
        positive = torch.tensor([c in target['positives'] for c in options], dtype=torch.bool)
        examples.append(dict(index=index, query_category=qcat, candidate_category=ccat,
                             prior=torch.tensor(target['prior_scores'], dtype=torch.float32),
                             positive=positive, source=target['source'],
                             tie_count=sum(v == max(target['prior_scores']) for v in target['prior_scores']),
                             candidates=options))
    return examples


class CategoryPointer(nn.Module):
    def __init__(self, null=False, fallback=False):
        super().__init__()
        self.query = nn.Linear(32, 64, bias=False)
        self.candidate = nn.Linear(32, 64, bias=False)
        nn.init.orthogonal_(self.query.weight)
        nn.init.orthogonal_(self.candidate.weight)
        self.null = nn.Parameter(torch.zeros(64)) if null else None
        self.null_gate = nn.Linear(32, 1) if null else None
        self.fallback = fallback
        self.null_bias = nn.Parameter(torch.zeros(())) if fallback else None
        self.log_prior_scale = nn.Parameter(torch.tensor(0.)) if fallback else None
        self.log_tie_scale = nn.Parameter(torch.tensor(-3.9)) if fallback else None

    def forward(self, example):
        q = self.query(example['query_category'].to(next(self.parameters()).device))
        c = self.candidate(example['candidate_category'].to(q.device))
        if self.null is not None:
            q = q + self.null_gate(example['query_category'].to(q.device)).sigmoid() * self.null
        logits = F.normalize(q, dim=-1) @ F.normalize(c, dim=-1).T
        if self.fallback:
            prior = example['prior'].to(q.device)
            prior = prior / prior.max().clamp_min(1e-8)
            gate = torch.sigmoid(self.null_bias)
            logits = logits + prior * (gate * self.log_prior_scale.exp().clamp(max=100)
                                       + self.log_tie_scale.exp().clamp(max=1))
        return logits


def _row(model, example):
    with torch.no_grad():
        logits = model(example).float().cpu()
    values = logits.tolist()
    best = max(values)
    top = [c for c, value in zip(example['candidates'], values) if best - value <= 1e-5]
    return dict(index=list(example['index']), source=example['source'], candidates=example['candidates'],
                positives=[c for c, flag in zip(example['candidates'], example['positive'].tolist()) if flag],
                logits=values, prediction=example['candidates'][int(logits.argmax())], top_set=top,
                rule_agreement=example['candidates'][int(logits.argmax())] in
                [c for c, flag in zip(example['candidates'], example['positive'].tolist()) if flag])


def _summary(rows):
    result = dict(count=len(rows), rule_agreement=(sum(r['rule_agreement'] for r in rows) / len(rows) if rows else None),
                  top1_histogram=dict(Counter(r['prediction'] for r in rows)))
    for source in ('last_observed', 'category_prior'):
        group = [r for r in rows if r['source'] == source]
        result[source] = dict(count=len(group), rule_agreement=(sum(r['rule_agreement'] for r in group) / len(group)
                                                                 if group else None))
    return result


def _train(model, examples, updates=300):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=1e-4)
    random_state = random.Random(1301)
    for _ in range(updates):
        chosen = [examples[random_state.randrange(len(examples))] for _ in range(min(16, len(examples)))]
        # Category-only stages are intentionally tiny; keep the explicit
        # multi-positive listwise objective used by the ReferencePointer.
        loss = torch.stack([listwise_loss(model(x).view(1, -1), x['positive'].view(1, -1),
                                           torch.ones(1, len(x['positive']), dtype=torch.bool))
                            for x in chosen]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model


def _hard_route(observed_rows, prior_rows):
    rows = observed_rows + prior_rows
    return _summary(rows)


def build(source_run, output, dataset_dir):
    source_run, output = Path(source_run), Path(output)
    r1_rows = read_json(source_run / 'r1_tiny' / 'rows.json.gz')['train']
    # ReferenceCorpus indices are flattened scene/prefix positions.  Recover
    # the pair from the frozen 100-step trajectory layout; the stored row
    # metadata selects the exact fixed tiny bank.
    fixed = []
    for row in r1_rows:
        index = int(row['index'])
        fixed.append((index // 100, index % 100))
    dataset = LoadedTrajectories(dataset_dir, 'train')
    prior = fit_prior(dataset)
    examples = _examples(dataset, prior, fixed)
    prior_examples = [x for x in examples if x['source'] == 'category_prior']
    observed_examples = [x for x in examples if x['source'] == 'last_observed']
    if len(examples) != 64 or len(prior_examples) != 27 or len(observed_examples) != 37:
        raise ValueError('Unexpected fixed tiny source split')

    # N0: deterministic prior target construction, including all ties.
    n0_checks = []
    tie_hist = Counter()
    for example in prior_examples:
        scores = example['prior']
        maximum = scores.max()
        expected = {c for c, value in zip(example['candidates'], scores.tolist()) if value == maximum}
        actual = {c for c, flag in zip(example['candidates'], example['positive'].tolist()) if flag}
        n0_checks.append(expected == actual and bool(actual))
        tie_hist[example['tie_count']] += 1

    models = {
        'N1_category_pointer': CategoryPointer(),
        'N2_null_representation': CategoryPointer(null=True),
        'N3_old_fallback_scoring': CategoryPointer(null=True, fallback=True),
    }
    model_rows = {}
    for name, model in models.items():
        _train(model, prior_examples)
        model_rows[name] = [_row(model, x) for x in prior_examples]

    # N4 is an explicit route: the R1 observed expert is retained, while the
    # N1 prior expert handles only prior queries.
    observed_r1 = [r for r in r1_rows if r['source'] == 'last_observed']
    n1_prior = model_rows['N1_category_pointer']
    n4_rows = observed_r1 + n1_prior

    # N5 is the already measured legacy learned-fallback route: R1 normal
    # output lets its selector decide between evidence and prior for every row.
    n5_rows = r1_rows
    result = dict(status='completed', test_accessed=False, bottleneck_used=False, flow_started=False,
                  fixed_queries=len(examples), prior_queries=len(prior_examples), observed_queries=len(observed_examples),
                  stages={
                      'N0_prior_target_audit': dict(target_present_rate=sum(n0_checks) / len(n0_checks),
                                                    all_ties_mapped=all(n0_checks), tie_histogram=dict(tie_hist)),
                      'N1_category_pointer': _summary(model_rows['N1_category_pointer']),
                      'N2_null_representation': _summary(model_rows['N2_null_representation']),
                      'N3_old_fallback_scoring': _summary(model_rows['N3_old_fallback_scoring']),
                      'N4_hard_routing': _summary(n4_rows),
                      'N5_learned_fallback': _summary(n5_rows)},
                  notes={
                      'N1_N2_N3_scope': 'Prior-only category scorer trained on the same 27 prior queries; no history input.',
                      'N4_scope': 'Observed R1 expert + N1 prior expert, explicit source routing.',
                      'N5_scope': 'R1 normal output, i.e. the measured learned fallback path.',
                  })
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'prior_null_ladder.json', result)
    lines = ['# Prior / Null Fallback Ladder', '',
             'Fixed 64-query tiny bank: 37 observed and 27 prior-only. No test, truth, bottleneck, or Flow.', '',
             '| Stage | Queries | Rule agreement |', '|---|---:|---:|']
    for name, stage in result['stages'].items():
        if name == 'N0_prior_target_audit':
            value = stage['target_present_rate']
        else:
            value = stage['rule_agreement']
        lines.append(f'| {name} | {len(prior_examples) if name.startswith(("N0", "N1", "N2", "N3")) else len(examples)} | {100 * value:.2f}% |')
    lines += ['', f"N0 tie histogram: {dict(tie_hist)}.",
              'N4 uses explicit observed/prior hard routing; N5 reuses the learned fallback measured in R1.',
              'All stages are diagnostic-only and authorize no Flow run.']
    (output / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--dataset', default='/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/pilot_v1')
    args = parser.parse_args()
    build(args.source_run, args.output, args.dataset)


if __name__ == '__main__':
    main()
