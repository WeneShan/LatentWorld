"""Check whether partial SGM inspections can identify a useful joint search decision.

This is a four-target design diagnostic. It reuses public household furniture
and inspection schedules and generates new target placements in memory. Both
analytical planners know the same two possible sites per object. Neither sees
the household's sampled routine. Success integrates over tied plans and the
next random placement instead of selecting the best prediction in hindsight.
"""
import argparse
import gzip
import json
import random
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path


BITS = tuple(product((0, 1), repeat=4))
COMPLEMENT = tuple(len(BITS) - 1 - index for index in range(len(BITS)))
DECISIONS = (10, 30, 60)


def score_household(public, seed):
    sites = public['candidates']
    objects = public['queries'][0][:4]
    if len(set(objects)) != 4 or len(public['windows']) < max(DECISIONS):
        raise ValueError('Expected four distinct targets and at least 60 observation windows')
    rng = random.Random(f'{seed}/{public["seed"]}/furniture')
    supports = rng.sample(sites, 8)
    positions = [tuple(supports[2 * obj + bit] for obj, bit in enumerate(state)) for state in BITS]
    # Each observation includes the identity of every visible queried object.
    # Absence counts as evidence only at sites exhaustively inspected this step.
    observations = []
    for window in public['windows'][:max(DECISIONS)]:
        events = [public['steps'][i]['observation'] for i in window]
        visited = {event['location'] for event in events}
        if (len(visited) != 4 or not visited.issubset(sites)
                or any(not e['exhaustive'] or e['detection_probability'] != 1 for e in events)):
            raise ValueError('Expected four complete public furniture inspections')
        observations.append([tuple((obj, site) for obj, site in zip(objects, locations) if site in visited)
                             for locations in positions])

    results = []
    # The 16 configurations form 8 different pairs of complementary routines.
    # Balance the routines within each household, independently of candidate IDs.
    for routine in range(len(BITS) // 2):
        rng = random.Random(f'{seed}/{public["seed"]}/{routine}/transitions')
        alternatives = (routine, COMPLEMENT[routine])
        actual = rng.choice(alternatives)
        belief = [1 / len(BITS)] * len(BITS)
        for t, observable in enumerate(observations, 1):
            evidence = observable[actual]
            weights = [p if outcome == evidence else 0.0 for p, outcome in zip(belief, observable)]
            mass = sum(weights)
            posterior = [w / mass for w in weights]
            # Ordinary windows retain the previous configuration with probability
            # 0.8, otherwise redraw either alternative. Scheduled search windows
            # always redraw, forcing identical next-step singleton marginals.
            redraw = 1.0 if t in DECISIONS else 0.2
            switch = redraw / 2
            belief = [(1 - switch) * p + switch * posterior[other]
                      for p, other in zip(posterior, COMPLEMENT)]
            if t in DECISIONS:
                for obj in range(4):
                    marginal = sum(p for bits, p in zip(BITS, belief) if bits[obj])
                    if not isclose(marginal, 0.5, abs_tol=1e-12):
                        raise ValueError('The compared singleton marginals must match')
                # With 4 checks and 4 disjoint pairs, a successful plan picks
                # exactly one site per object. The 16 configurations enumerate
                # every potentially successful choice of furniture.
                best = max(belief)
                optimal = [i for i, p in enumerate(belief) if isclose(p, best, abs_tol=1e-12)]
                joint = sum(i in alternatives for i in optimal) / (2 * len(optimal))
                independent = 1 / len(BITS)  # uniform ties among the same 16 feasible plans
                results.append((t, joint, independent))
            if rng.random() < switch:
                actual = COMPLEMENT[actual]
    return results


def audit(split, arm, seed):
    if split.name not in ('train', 'pilot_train'):
        raise ValueError('Run this design diagnostic on training households')
    files = sorted(split.glob(f'*/{arm}.public.json.gz'))
    if not files:
        raise ValueError(f'No public {arm} household tapes in {split}')
    totals = defaultdict(list)
    for path in files:
        with gzip.open(path, 'rt') as tape:
            public = json.load(tape)
        for t, joint, independent in score_household(public, seed):
            totals[t].append((joint, independent))
    return dict(households=len(files), routines_per_household=8, seed=seed,
                objects=4, checks=4, decisions={
                    t: dict(contexts=len(rows), joint=sum(j for j, _ in rows) / len(rows),
                            independent=sum(i for _, i in rows) / len(rows))
                    for t, rows in sorted(totals.items())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', type=Path, help='SGM train or pilot_train directory')
    parser.add_argument('--arm', choices=('controlled', 'native'), default='controlled')
    parser.add_argument('--seed', type=int, default=41)
    args = parser.parse_args()
    print(json.dumps(audit(args.split, args.arm, args.seed), indent=2))
