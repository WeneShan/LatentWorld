"""Predictive baselines for the four-object SGM extension."""
import numpy as np
import torch

from .joint_evidence import object_key


class ObservationBaselines:
    """One observation window per update; columns are public candidate IDs."""

    def __init__(self, objects, locations, redraw):
        self.objects = {object_key(o): i for i, o in enumerate(objects)}
        self.locations = {loc: i for i, loc in enumerate(locations)}
        n, k = len(objects), len(locations)
        if len(self.objects) != n or len(self.locations) != k:
            raise ValueError("Inventory and candidate references must be distinct")
        self.redraw = redraw
        self.uniform = np.full((n, k), 1.0 / k)
        self.forecast = self.uniform.copy()
        self.last = self.uniform.copy()
        self.hits = np.zeros((n, k))
        self.checks = np.zeros(k)

    def observe(self, events):
        sites = [self.locations[e['location']] for e in events]
        if len(set(sites)) != len(sites):
            raise ValueError("Duplicate location in a simultaneous inspection")
        feasible = np.ones_like(self.hits, dtype=bool)
        observed = {}
        for loc, event in zip(sites, events):
            if not event['exhaustive'] or event['detection_probability'] != 1:
                raise ValueError("These filters require exhaustive local detections")
            self.checks[loc] += 1
            feasible[:, loc] = False
            for record in event['records']:
                i = self.objects.get(object_key(record))
                if i is None:  # The sensor can return unqueried objects.
                    continue
                if i in observed:
                    raise ValueError("Duplicate object in an observation window")
                observed[i] = loc
                self.hits[i, loc] += 1
        for i, loc in observed.items():
            feasible[i] = False
            feasible[i, loc] = True
            self.last[i] = 0
            self.last[i, loc] = 1
        posterior = self.forecast * feasible
        posterior /= posterior.sum(axis=1, keepdims=True)
        self.forecast = (1 - self.redraw) * posterior + self.redraw * self.uniform

    def marginals(self):
        k = self.hits.shape[1]
        rates = np.divide(self.hits, self.checks, out=self.uniform.copy(), where=self.checks > 0)
        totals = rates.sum(axis=1, keepdims=True)
        frequency = np.divide(rates, totals, out=self.uniform.copy(), where=totals > 0)
        beta = (self.hits + 1) / (self.checks + k)
        return {
            'uniform_prior': self.uniform,
            'last_seen': self.last,
            'inspection_frequency': frequency,
            'beta_evidence': beta / beta.sum(axis=1, keepdims=True),
            'dynamic_bayes_product': self.forecast,
        }


def memory_vector(z, objects, candidates):
    """Normalize z first. Align public roles and mean-pool other scene nodes."""
    public = list(objects) + list(candidates)
    if len(set(public)) != len(public):
        raise ValueError("Overlapping registry references")
    other = torch.ones(len(z), dtype=torch.bool, device=z.device)
    other[public] = False
    context = z[other].mean(0) if other.any() else z.new_zeros(z.shape[1])
    return torch.cat([z[public].flatten(), context])


def neighbor_targets(train, targets, queries, max_neighbors):
    """Exact Euclidean neighbors; break ties by immutable training-row order."""
    if not 0 < max_neighbors <= len(train) or len(train) != len(targets):
        raise ValueError("Invalid training index or neighborhood size")
    result = []
    for q in queries.split(64):
        distances = torch.cdist(q, train)
        indices = distances.argsort(dim=1, stable=True)[:, :max_neighbors]
        result.append(targets[indices].cpu().numpy())
    return np.concatenate(result)


def joint_histogram(neighbors, states):
    # One total uniform pseudo-observation keeps unseen configurations possible.
    counts = np.bincount(neighbors, minlength=states)
    return (counts + 1 / states) / (len(neighbors) + 1)
