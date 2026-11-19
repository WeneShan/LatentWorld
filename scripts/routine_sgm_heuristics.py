"""Replay the released SGM observable-memory updates on the routine tapes."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from memsearch.agents import BayesianAgent, FrequentistAgent, MemorizationAgent
from memsearch.graphs import NodeType, load_graph
from memsearch.tasks import TaskType
from latentworld.common import SGM, read_json, write_json
from latentworld.routine_data import households, private_house, public_house
from latentworld.routine_metrics import optimal_success, record


class Furniture:
    """One persistent SGM furniture identity, with a fresh public view each inspection."""
    def __init__(self, row):
        self.label, self.category, self.unique_id = row['label'], row['category'], row['id']
        self.children = []

    def get_children_nodes(self):
        return self.children


def normalize(weights):
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Invalid candidate weights')
    return w/w.sum() if w.sum() else np.full(len(w), 1/len(w))


def public_predictions(tape, priors, eval_steps):
    sites = {r['id']: Furniture(r) for r in tape['context']['nodes'] if r['type'] == 'furniture'}
    registry = [sites[key] for key in tape['candidates']]
    objects = [SimpleNamespace(**r) for r in tape['objects']]
    by_description = {o.description: o for o in objects}
    pairs = [[registry[j] for j in pair] for pair in tape['support']]
    prior_probs = []
    for obj, pair in zip(objects, pairs):
        # PriorsAgent.predict_location uses label matching and the last applicable
        # detailed prior edge in iteration order, then samples by its weights.
        weights = {e.node1.label: e.prob for e in priors.get_edges_to(obj.label, NodeType.FURNITURE)}
        prior_probs.append(normalize([weights.get(s.label, 0.) for s in pair]))
    task = TaskType.PREDICT_LOC
    myopic = MemorizationAgent(priors, task, use_priors=False, observation_prob=1.)
    freq = FrequentistAgent(priors, task, use_priors=False, observation_prob=1.)
    bayes = BayesianAgent(priors, task, observation_prob=1., prior_var=.05)
    for t, window in enumerate(tape['windows']):
        for index in window:
            event = tape['steps'][index]['observation']
            if not event['exhaustive'] or event['detection_probability'] != 1:
                raise ValueError('Expected exhaustive public inspections')
            site = sites[event['location']]
            site.children = [by_description[r['description']] for r in event['records']]
            for agent in (myopic, freq, bayes):
                agent.receive_predict_location_obs(site)
        q = tape['queries'][t][:4]
        # BayesianAgent lazily opens an edge the first time it is queried. Follow
        # the public query schedule even at steps omitted from the metric.
        for i in q:
            obj = objects[i]
            dists = bayes.beta_distributions.setdefault(obj.description, {})
            for site in pairs[i]:
                if site not in dists:
                    bayes.init_dist_for_edge(obj, site)
        if t not in eval_steps:
            continue
        out = {k: [] for k in ('random','priors','myopic','frequentist','bayesian')}
        for i in q:
            obj, pair = objects[i], pairs[i]
            key = obj.description
            seen = myopic.memory.get(key)
            if seen is not None and seen not in pair:
                raise ValueError('Myopic sighting outside advertised candidates')
            frequency = freq.get_location_probs(obj) if key in freq.object_times_seen_at else {}
            dists = bayes.beta_distributions[key]
            out['random'].append([.5, .5])
            out['priors'].append(prior_probs[i])
            out['myopic'].append(normalize([float(s is seen) for s in pair]))
            out['frequentist'].append(normalize([frequency.get(s, 0.) for s in pair]))
            out['bayesian'].append(normalize([dists[s].get_mean() if dists[s] else 0. for s in pair]))
        yield t, {k: np.asarray(v) for k, v in out.items()}


def oracle_prob(public, q, t, initial_locations, family, redraw):
    """Known initial placement and transition law. Only sensor evidence up through t."""
    initial = (public['support'][q, 1] == np.asarray(initial_locations)[q]).astype(int)
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    prior = (bits == initial).all(axis=1).astype(float)
    if family not in ('linked','independent'):
        raise ValueError(family)
    xor = np.arange(16)[:, None] ^ np.arange(16)
    flips = bits.sum(1)[xor]
    for i in range(t+1):
        sensor = public['history'][i, q]
        possible = (~sensor[..., 0].astype(bool) | sensor[..., 1].astype(bool)) & ~sensor[:, ::-1, 1].astype(bool)
        likelihood = possible[np.arange(4), bits].all(axis=1)
        posterior = prior * likelihood
        if posterior.sum() == 0:
            raise ValueError('Oracle transition contradicts public observations')
        posterior /= posterior.sum()
        a = .5 if public['reset'][i] else redraw / 2
        if family == 'linked':
            prior = (1-a) * posterior + a * posterior[::-1]
        else:
            prior = posterior @ (a**flips * (1-a)**(4-flips))
    return prior


def run(a):
    cfg = read_json(a.run/'protocol.json')
    if a.split == 'test' and not (a.run/'selection_locked.json').is_file():
        raise ValueError('Selection must be locked before test')
    priors = load_graph(str(SGM/'priors/detailed_prior_graph.pickle'))
    for node in priors.nodes:
        node.normalize_edges_to_me()
    steps = {x-1 for x in cfg['times'] + cfg['ordinary_eval']}
    methods = ['random','priors','myopic','frequentist','bayesian','routine_oracle']
    rows = {(m, seed): [] for m in methods for seed in cfg['seeds']}
    for f in households(a.dataset, a.split, cfg):
        tape = read_json(f.with_suffix('.public.json.gz'))
        pub = public_house(f)
        for t, forecast in public_predictions(tape, priors, steps):
            # Only this separately reported privileged comparator gets family and
            # initial placement. No comparator gets the realized target.
            initial, family = (private_house(f)[k] for k in ('initial','family'))
            joint = oracle_prob(pub, pub['queries'][t], t, initial, family, cfg['redraw'])
            for seed in cfg['seeds']:
                n = cfg['evaluation_samples']
                stream = [seed, int(f.parent.name), t, 191]
                u = np.random.default_rng(stream).random((n, 4))
                for m, marginal in forecast.items():
                    draws = (u < marginal[:, 1]).astype(np.int64)
                    rows[m, seed].append(record(f, t, seed, m, draws))
                ids = np.random.default_rng(stream).choice(16, n, p=joint)
                oracle_row = record(f, t, seed, 'routine_oracle', (ids[:, None] >> np.arange(4)) & 1)
                rows['routine_oracle', seed].append(dict(**oracle_row, **optimal_success(joint)))
    for (m, seed), data in rows.items():
        write_json(a.run/str(seed)/(m+'_'+a.split+'.json.gz'), data)
    print(a.split, len(rows), 'files', len(data), 'decisions per seed and method', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', choices=('val','test'), required=True)
    run(parser.parse_args())
