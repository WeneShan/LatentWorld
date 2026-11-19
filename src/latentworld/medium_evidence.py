"""Exact public joint counters for simultaneous exhaustive furniture inspections."""
import numpy as np
from .joint_benchmark import WindowEvidence
from .joint_evidence import object_key


class MediumEvidence(WindowEvidence):
    def __init__(self, context, objects, sites):
        super().__init__(context, objects, sites, full_inspection=True)
        n, k = len(objects), len(sites)
        self.obj = {key: i for i, key in enumerate(self.objects)}
        self.site = {key: i for i, key in enumerate(sites)}
        self.exposures = np.zeros((k, k), dtype=np.int32)
        self.last = np.zeros_like(self.exposures)
        self.hits = np.zeros((n, k, k), dtype=np.int32)
        self.pairs = np.stack(np.triu_indices(n, 1), axis=1)
        self.pair_id = np.zeros((n,n), dtype=int)
        self.pair_id[tuple(self.pairs.T)] = np.arange(len(self.pairs))
        self.both = np.zeros((len(self.pairs), k, k), dtype=np.int32)

    def window(self, events):
        ids = tuple(sorted(e['event_id'] for e in events))
        if ids in self.windows:
            for e in events:
                self.apply(e)
            return False
        sites = [self.site[e['location']] for e in events]
        if len(set(sites)) != len(sites) or any(i in self.events for i in ids):
            raise ValueError('Overlapping or repeated inspections')
        step = len(self.windows) + 1
        sightings = {}
        for event in sorted(events, key=lambda e: e['location']):
            if not event['exhaustive'] or event['detection_probability'] != 1:
                raise ValueError('Partial local inspection')
            site = event['location']
            visits, _ = self.site_visits.get(site, (0, 0))
            first = {(site, object_key(r), r['relation']) for r in event['records']} - self.edges.keys()
            self.apply(event, world_time=step)
            for edge in first:
                self.edges[edge]['contradict'] = visits
            self.site_visits[site] = (visits+1, step)
            for r in event['records']:
                obj = self.obj[object_key(r)]
                if obj in sightings:
                    raise ValueError('Object seen twice in one simultaneous window')
                sightings[obj] = self.site[site]
                self.hits[obj, self.site[site], sites] += 1
        index = np.ix_(sites, sites)
        self.exposures[index] += 1
        self.last[index] = step
        for a in sightings:
            for b in sightings:
                if a < b:
                    self.both[self.pair_id[a,b], sightings[a], sightings[b]] += 1
        self.windows.add(ids)
        return True

    def sample_counts(self, rng, caps, unknown_cap):
        a, b = self.pairs.T
        left = self.hits[a]
        right = self.hits[b].transpose(0,2,1)
        known = np.broadcast_to(self.exposures > 0, self.both.shape)
        single = (left + right) > 0
        strata = [self.both > 0, single & (self.both == 0), known & ~single, ~known]
        keys, weights = [], []
        for mask, cap in zip(strata, [*caps, unknown_cap]):
            all_ids = np.flatnonzero(mask)
            if not len(all_ids):
                continue
            chosen = all_ids if len(all_ids) <= cap else rng.choice(all_ids, cap, replace=False)
            keys.extend(chosen)
            weights.extend([len(all_ids)/len(chosen)]*len(chosen))
        p,l,r = np.unravel_index(keys, self.both.shape)
        a,b = self.pairs[p].T
        n = self.both[p,l,r]
        x, y, t = self.hits[a,l,r], self.hits[b,r,l], self.exposures[l,r]
        values = np.stack([t-x-y+n, y-n, x-n, n, np.where(t, self.time-self.last[l,r], 0), t>0], axis=1)
        if np.any(values < 0):
            raise ValueError('Invalid co-observation counts')
        return (np.stack([a,b,l,r],1).astype(np.uint8), values.astype(np.int16), np.asarray(weights,np.float32))
