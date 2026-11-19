"""SGM routine transitions and the separate public-input/training-label contracts."""
import numpy as np


class HouseholdRoutines:
    def __init__(self, groups, sites, family, rng):
        if family not in ('linked', 'independent'):
            raise ValueError(family)
        self.groups = np.asarray(groups)
        self.family = family
        n = self.groups.size
        if sites != 16 or n != 32 or sorted(self.groups.flatten()) != list(range(n)):
            raise ValueError('Expected eight public furniture-search quartets')
        self.support = np.empty((n, 2), dtype=int)
        # Each quartet has eight different places. Across two quartets every
        # furniture appears once, so even the highest possible occupancy is four.
        for pair in self.groups.reshape(-1, 8):
            self.support[pair] = rng.permutation(sites).reshape(8, 2)
        self.bits = rng.integers(2, size=n)

    def locations(self):
        return self.support[np.arange(len(self.bits)), self.bits]

    def advance(self, rng, redraw):
        # A fair redraw changes each bit with probability redraw/2 in both
        # families. Linked houses flip all four bits of a quartet together.
        if self.family == 'linked':
            flip = rng.random(len(self.groups)) < redraw / 2
            self.bits[self.groups[flip].ravel()] ^= 1
        else:
            self.bits ^= (rng.random(len(self.bits)) < redraw / 2).astype(int)
        return self.locations()


def public_inspections(tape):
    """[world step, object, public alternative, (inspected, seen)] from sensors."""
    support = np.asarray(tape['support'], dtype=int)
    sites = {key: i for i, key in enumerate(tape['candidates'])}
    objects = {row['description']: i for i, row in enumerate(tape['objects'])}
    history = np.zeros((len(tape['windows']), len(objects), 2, 2), dtype=np.uint8)
    for step, window in enumerate(tape['windows']):
        for index in window:
            event = tape['steps'][index]['observation']
            if not event['exhaustive'] or event['detection_probability'] != 1:
                raise ValueError('A missing detection is only evidence in a complete inspection')
            site = sites[event['location']]
            history[step, :, :, 0] |= support == site
            for row in event['records']:
                obj = objects[row['description']]
                match = support[obj] == site
                if match.sum() != 1:
                    raise ValueError('Observed location outside the public candidate pair')
                history[step, obj, match, 1] = 1
    return history


def training_marginals(history, resets, redraw):
    """Offline single-object teacher. It receives no latent routine or next-state labels."""
    prior = np.full(history.shape[1:3], 0.5, dtype=np.float32)
    results = []
    for window, reset in zip(history, resets):
        inspected, seen = window[..., 0].astype(bool), window[..., 1].astype(bool)
        possible = (~inspected | seen) & (~seen[:, ::-1])
        posterior = prior * possible
        mass = posterior.sum(1, keepdims=True)
        if (mass <= 0).any():
            raise ValueError('Mutually inconsistent observations in the same window')
        if reset:
            prior = np.full_like(prior, 0.5)
        else:
            prior = (1 - redraw) * posterior / mass + 0.5 * redraw
        results.append(prior)
    return np.stack(results)
