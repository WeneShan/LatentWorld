"""Exact past-time retrieval, separated from latest-location correctness."""
from collections import defaultdict
from itertools import combinations, permutations

import torch

from .binding_data import rename_item, sightings
from .binding_metrics import active_examples, score_summary
from .common import write_json
from .task_curriculum import OPTIONS
from .v3_metrics import check_deadline, scored_row

BUCKETS = ('known_latest_time', 'known_earlier_time',
           'unknown_time_for_seen_object', 'object_never_seen')


def temporal_row(row, item):
    seen = sightings(item, row['subject'])
    latest_time = item['events'][seen[-1][0]]['time'] if seen else None
    latest_location = seen[-1][1] if seen else None
    if row['bucket'] == 'known':
        bucket = 'known_latest_time' if row['at_time'] == latest_time else 'known_earlier_time'
    else:
        bucket = 'unknown_time_for_seen_object' if seen else 'object_never_seen'
    return dict(row, temporal_bucket=bucket, latest_location=latest_location,
                wrong_returned_latest=bool(not row['hit'] and row['top1'] == latest_location))


def expected_coverage(bank):
    queries, pairs = 0, 0
    for item in bank.items:
        examples = active_examples(item, ('observed_at',))
        queries += len(examples)
        known = [(q, p) for q, p in examples if p != ('unknown',)]
        pairs += sum(a.subject == b.subject and pa != pb
                     for (a, pa), (b, pb) in combinations(known, 2))
    return queries, pairs


def summarize_temporal(rows, status, expected_queries, expected_pairs, threshold=.95):
    buckets = {key: score_summary([r for r in rows if r['temporal_bucket'] == key]) for key in BUCKETS}
    groups = defaultdict(list)
    for row in rows:
        if row['bucket'] == 'known':
            groups[row['scene'], row['prefix'], row['subject'], row.get('transform', 0)].append(row)
    pairs = []
    for group in groups.values():
        for a, b in combinations(sorted(group, key=lambda r: r['at_time']), 2):
            if a['positives'] != b['positives']:
                pairs.append(bool(a['hit'] and b['hit'] and a['top1'] != b['top1']))
    pair_accuracy = sum(pairs) / len(pairs) if pairs else None
    cells = {key: value['accuracy'] for key, value in buckets.items()}
    cells['temporal_pair'] = pair_accuracy
    checks = dict(complete=status == 'completed', query_coverage=len(rows) == expected_queries > 0,
                  pair_coverage=len(pairs) == expected_pairs > 0)
    checks.update({key: value is not None and value >= threshold for key, value in cells.items()})
    return dict(status=status, scope='controlled_training_only', buckets=buckets, cells=cells,
                queries=len(rows), expected_queries=expected_queries, pairs=len(pairs),
                expected_pairs=expected_pairs, pair_accuracy=pair_accuracy,
                known_errors=sum(not r['hit'] and r['bucket'] == 'known' for r in rows),
                known_errors_returned_latest=sum(r['wrong_returned_latest'] and r['bucket'] == 'known' for r in rows),
                gate=dict(passed=all(checks.values()), checks=checks, threshold=threshold,
                          authorizes_flow=False))


def temporal_breakdown(report, bank, threshold=.95):
    items = {(i['episode'], i['prefix']): i for i in bank.items}
    rows = [temporal_row(r, items[r['scene'], r['prefix']]) for r in report.get('rows', {}).get('normal', [])
            if r['kind'] == 'observed_at']
    return summarize_temporal(rows, report['status'], *expected_coverage(bank), threshold)


@torch.no_grad()
def temporal_renaming_sanity(model, bank, output=None, deadline=None, threshold=.95):
    """All 24 ID bijections, including early facts and same-memory time pairs."""
    was_training = model.training
    model.eval()
    rows, status = [], 'running'
    try:
        for item in bank.items:
            if not active_examples(item, ('observed_at',)):
                continue
            for pi, order in enumerate(permutations(OPTIONS)):
                check_deadline(deadline)
                mapping = dict(zip(OPTIONS, order))
                changed = rename_item(item, mapping)
                memory = model(changed['context'], changed['events'], changed['time'])
                for q, y in active_examples(changed, ('observed_at',)):
                    check_deadline(deadline)
                    row = scored_row(model.reader(memory, q), q, y, item['episode'], item['prefix'], 'balanced')
                    rows.append(temporal_row(dict(row, transform=pi, mapping=mapping), changed))
        status = 'completed'
    except TimeoutError:
        status = 'time_limit'
    finally:
        model.train(was_training)
    queries, pairs = expected_coverage(bank)
    report = summarize_temporal(rows, status, queries * 24, pairs * 24, threshold)
    report.update(rows=rows, renamings=24)
    if output:
        write_json(output, report)
    return report
