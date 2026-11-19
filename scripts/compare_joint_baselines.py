#!/usr/bin/env python
"""Supplementary baselines on the frozen 300-household benchmark."""
import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.deps/lg_vae'), str(ROOT / '.deps/discrete_flow')]
import numpy as np
import torch

from latentworld.common import digest, read_json, write_json
from latentworld.joint_baselines import ObservationBaselines, joint_histogram, memory_vector, neighbor_targets
from latentworld.joint_benchmark import configurations, product_joint, report_distribution
from latentworld.joint_pair_codec import WindowCodec, tensorize_window
from run_joint_location import batch

NEIGHBORS = (8, 32, 128, 512)
METRICS = ('accuracy', 'joint_brier', 'actual2', 'actual3', 'actual4', 'expected2', 'expected3', 'expected4')


def checked_json(dataset, entry, field):
    data = read_json(dataset / (entry['prefix'] + '.' + field + '.json.gz'))
    if digest(data) != entry[field + '_hash']:
        raise ValueError(f"Changed {field} for {entry['prefix']}")
    return data


def target_lookup(dataset, entries):
    lookup = {}
    for entry in entries:
        labels = checked_json(dataset, entry, 'labels')
        for row in labels['steps']:
            key = labels['seed'], row['time']
            if key in lookup or row['target_time'] != key[1] + 1:
                raise ValueError('Invalid forecast key')
            lookup[key] = tuple(row['target_locations'])
    return lookup


def align_cache(cache, targets, stats, k):
    z, y = [], []
    keys = [(r['scene'], r['step']) for r in cache]
    if len(keys) != len(set(keys)) or set(keys) != targets.keys():
        raise ValueError('Latent and target registry mismatch')
    for row, key in zip(cache, keys):
        norm = (row['z'] - stats['mean']) / stats['std']
        z.append(memory_vector(norm, row['object_indices'], row['candidate_indices']))
        y.append(np.ravel_multi_index(targets[key], (k,) * len(targets[key])))
    return torch.stack(z), np.array(y)


def fit_knn(dataset, manifest, run, stats, device, cfg):
    cache = torch.load(run / 'latents_train_val.pt', map_location='cpu', weights_only=False)
    train, y = align_cache(cache['train'], target_lookup(dataset, manifest['splits']['train']), stats, cfg['locations'])
    val, v = align_cache(cache['val'], target_lookup(dataset, manifest['splits']['val']), stats, cfg['locations'])
    train = train.to(device)
    y = torch.tensor(y, device=device)
    neighbors = neighbor_targets(train, y, val.to(device), max(NEIGHBORS))
    nstates = cfg['locations'] ** cfg['objects']
    scores = {}
    for count in NEIGHBORS:
        losses = []
        for labels, truth in zip(neighbors[:, :count], v):
            prob = joint_histogram(labels, nstates)
            losses.append(1 - 2 * prob[truth] + np.dot(prob, prob))
        scores[count] = float(np.mean(losses))
    return train, y, min(scores, key=scores.get), scores


@torch.no_grad()
def test_vectors(file, entry, codec, protocol, stats, times, device):
    if hashlib.sha256(file.read_bytes()).hexdigest() != entry['memory_hash']:
        raise ValueError('Changed test graph memory')
    vectors = {}
    cache = {}
    for raw in torch.load(file, map_location='cpu', weights_only=False):
        if raw['step'] in times:
            row = tensorize_window(raw, protocol['relations'], protocol['base_config'], cache)
            z = codec.encode(batch([row], device))[0].cpu()
            z = (z - stats['mean']) / stats['std']
            vectors[raw['step']] = memory_vector(z, row['object_indices'], row['candidate_indices'])
    if set(vectors) != set(times):
        raise ValueError('Missing evaluation time')
    return torch.stack([vectors[t] for t in times]).to(device)


def evaluate(args, manifest, cfg, run, stats, train, y, count, device):
    protocol = read_json(ROOT / cfg['codec_protocol'])
    codec = WindowCodec(protocol['base_config'], protocol['relations']).to(device)
    weights = torch.load(run / 'codec_best.pt', map_location=device, weights_only=False)
    codec.load_state_dict(weights['model'])
    codec.eval().requires_grad_(False)
    times = cfg['evaluation_times']
    states = configurations(cfg['locations'], cfg['objects'])
    records = defaultdict(list)
    for entry in manifest['splits']['test']:
        public = checked_json(args.dataset, entry, 'public')
        rule = ObservationBaselines(public['objects'], public['candidates'], cfg['redraw_probability'])
        vectors = test_vectors(args.dataset / (entry['prefix'] + '.memory.pt'), entry,
                               codec, protocol, stats, times, device)
        neighbors = neighbor_targets(train, y, vectors, count)
        # Build every competitor's forecasts exclusively from public inputs.
        predictions = {}
        for t, window in enumerate(public['windows'], 1):
            rule.observe([public['steps'][i]['observation'] for i in window])
            if t in times:
                distributions = {name: product_joint(m, states) for name, m in rule.marginals().items()}
                distributions['joint_knn'] = joint_histogram(neighbors[times.index(t)], len(states))
                predictions[t] = distributions
        private = checked_json(args.dataset, entry, 'labels')
        assert private['seed'] == public['seed']
        for t, distributions in predictions.items():
            label = private['steps'][t - 1]
            assert (label['time'], label['target_time']) == (t, t + 1)
            oracle = np.asarray(label['oracle_joint'])
            for name, p in dict(distributions, oracle_reference=oracle).items():
                metrics = report_distribution(p, oracle, label['target_locations'], states,
                                              cfg['locations'], cfg['search_budgets'])
                metrics.update(scene=public['seed'], step=t, family=private['family'],
                               joint_brier_unbiased=metrics['joint_brier'])
                records[name].append(metrics)
    return records


def metric_vector(r):
    return np.array([r['marginal_accuracy'], r['joint_brier_unbiased']] +
                    [r['search'][str(b)][field] for field in ('success', 'expected_success') for b in (2, 3, 4)])


def context_scores(records):
    by_context = defaultdict(list)
    for r in records:
        by_context[(r['scene'], r['step'])].append(metric_vector(r))
    return {key: np.mean(values, axis=0) for key, values in by_context.items()}


def summarize(records, cfg, reference):
    # Average the three historical training seeds within the same household/time.
    for seed in cfg['seeds']:
        original = read_json(reference / f'test_comparison_seed{seed}.json')
        for method in ('nep_product', 'latent_dfm'):
            records[method].extend(original[method]['records'])
    scores = {name: context_scores(rows) for name, rows in records.items()}
    keys = sorted(scores['latent_dfm'])
    n = cfg['test_scenes']
    assert len(keys) == n * len(cfg['evaluation_times']) and len({s for s, t in keys}) == n
    for name, rows in records.items():
        multiplier = len(cfg['seeds']) if name in ('nep_product','latent_dfm') else 1
        assert len(rows) == len(keys) * multiplier and set(scores[name]) == set(keys)
    bootstrap = np.random.default_rng(31).integers(0, n, size=(2000, n))
    results = {}
    for method, by_key in scores.items():
        matrix = np.stack([by_key[k] for k in keys])
        delta = np.stack([scores['latent_dfm'][k] - by_key[k] for k in keys])
        clustered = delta.reshape(n, len(cfg['evaluation_times']), -1).mean(1)
        interval = np.quantile(clustered[bootstrap].mean(1), [.025, .975], axis=0)
        families = sorted({r['family'] for r in records[method]})
        per_family = {}
        for family in families:
            fkeys = {(r['scene'], r['step']) for r in records[method] if r['family'] == family}
            per_family[family] = dict(zip(METRICS, np.mean([by_key[k] for k in sorted(fkeys)], axis=0)))
        results[method] = {'mean': dict(zip(METRICS, matrix.mean(0))), 'by_family': per_family,
                           'flow_minus_method_ci95': dict(zip(METRICS, interval.T.tolist()))}
    return results


def write_report(out, results, count):
    lines = ['# Additional methods on the 300-household benchmark', '',
             'Held-out test, 20 households at three times each. Observations through t predict positions at t+1. '
             'Search succeeds when a single prespecified set of B sites covers all four objects.', '',
             '| Method | Object acc. | Joint Brier ↓ | Actual B=2 | B=3 | B=4 | Expected B=4 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, item in results.items():
        m = item['mean']
        lines.append(f"| {name} | {m['accuracy']:.2%} | {m['joint_brier']:.4f} | "
                     f"{m['actual2']:.2%} | {m['actual3']:.2%} | {m['actual4']:.2%} | {m['expected4']:.2%} |")
    lines.extend(['', f'Train-only joint kNN uses k={count} selected on validation joint Brier. '
                  'Oracle uses the simulator dynamics and is an evaluation reference. '
                  'Uniform-prior ties use the archived public candidate order. '
                  'The NEP and Flow rows average the three archived seeds. '
                  'See summary.json for families and paired household-bootstrap intervals.'])
    (out / 'report.md').write_text('\n'.join(lines) + '\n')


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read_json(args.run / 'locked_config.json')
    manifest = read_json(args.dataset / 'manifest.json')
    assert cfg == manifest['config'] and read_json(args.dataset / 'audit.json')['passed']
    lock = read_json(args.run / 'selection_locked.json')['checkpoint_sha256']['codec_best.pt']
    assert hashlib.sha256((args.run / 'codec_best.pt').read_bytes()).hexdigest() == lock
    device = torch.device(args.device)
    torch.set_num_threads(1)
    print('Fitting joint kNN on train and choosing k on validation', flush=True)
    stats = torch.load(args.run / 'normalizer.pt', map_location='cpu', weights_only=False)
    train, y, count, scores = fit_knn(args.dataset, manifest, args.run, stats, device, cfg)
    write_json(args.output / 'selection.json', {'k': count, 'val_joint_brier': scores, 'codec_sha256': lock,
               'existing_test_results_previously_published': True, 'selection_splits': ['train','val'],
               'train_contexts': len(train), 'validation_contexts': cfg['val_scenes'] * cfg['steps'],
               'manifest_sha256': hashlib.sha256((args.dataset/'manifest.json').read_bytes()).hexdigest()})
    print(f'Locked k={count}; scoring held-out scenes', flush=True)
    records = evaluate(args, manifest, cfg, args.run, stats, train, y, count, device)
    write_json(args.output / 'baseline_records.json.gz', records)
    results = summarize(records, cfg, args.run)
    write_json(args.output / 'summary.json', results)
    write_report(args.output, results, count)
    print((args.output / 'report.md').read_text(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    main(p.parse_args())
