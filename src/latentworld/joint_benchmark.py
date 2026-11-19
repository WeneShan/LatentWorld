"""Public evidence summaries and offline exact reference for the v2 benchmark.

The private regime and enumerated oracle are NEVER model inputs. Two local
inspections form a simultaneous observation window; no motion occurs inside it.
"""
import copy
import itertools
import numpy as np
from .relation_evidence import EvidenceMemory
from .joint_evidence import object_key

FAMILIES = ('independent', 'together', 'paired', 'cross_location')
PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def configurations(k=8, n=4):
    return np.asarray(list(itertools.product(range(k), repeat=n)), dtype=np.int64)


def hypotheses(k=8, exception=.15):
    """All hypotheses have exactly uniform single-object marginals.

    Cross-location partners are public corresponding furniture in two rooms.
    Unknown object pairing is integrated out, never revealed to either method.
    """
    if k % 2: raise ValueError('Two equal-size rooms required')
    states = configurations(k); uniform = np.ones(len(states))/len(states)
    priors = [uniform, np.all(states == states[:, :1], axis=1).astype(float)]
    names = ['independent', 'together']; weights = [.25, .25]
    for family in ('paired', 'cross_location'):
        for (a,b),(c,d) in PAIRINGS:
            keep = (states[:,a] == states[:,b]) & (states[:,c] == states[:,d])
            if family == 'cross_location':
                keep &= states[:,c] == (states[:,a]+k//2)%k
            priors.append(keep.astype(float)); names.append(family); weights.append(.25/3)
    result = []
    for p in priors:
        p = p/p.sum(); result.append((1-exception)*p+exception*uniform)
    return states, np.stack(result), np.asarray(weights), names


class JointOracle:
    def __init__(self, k=8, redraw=.2, exception=.15):
        self.states, self.priors, weights, self.names = hypotheses(k, exception)
        self.p = weights[:,None]*self.priors; self.redraw = redraw

    def forecast(self):
        return (1-self.redraw)*self.p+self.redraw*self.p.sum(1,keepdims=True)*self.priors

    def observe(self, inspections, seen, first=False):
        if not first: self.p = self.forecast()
        valid = np.ones(len(self.states), dtype=bool)
        for loc, flags in zip(inspections, seen):
            valid &= ((self.states == loc) == np.asarray(flags)[None]).all(1)
        self.p *= valid[None]
        if self.p.sum() <= 0: raise ValueError('Impossible local observation')
        self.p /= self.p.sum()
        return self.forecast().sum(0)


class WindowEvidence(EvidenceMemory):
    def __init__(self, context, objects, locations, *, full_inspection=False):
        super().__init__(context)
        self.objects = [object_key(x) for x in objects]
        if len(set(self.objects)) != len(objects): raise ValueError('Ambiguous public object identity')
        for x,key in zip(objects,self.objects):
            self.nodes[key] = dict(x,key=key,type='object'); self.descriptions[x['description']] = key
        self.locations = list(locations); self.co = {}; self.windows = set()
        self.full_inspection = full_inspection
        self.site_visits = {}

    def window(self, events):
        ids=tuple(sorted(e['event_id'] for e in events))
        if ids in self.windows:
            for e in events: self.apply(e)  # conflicts must still raise
            return False
        if len(set(e['location'] for e in events)) != len(events): raise ValueError('Repeated inspection')
        if any(e['event_id'] in self.events for e in events): raise ValueError('Partially duplicated window')
        if any(not e['exhaustive'] or e['detection_probability'] != 1. for e in events):
            raise ValueError('Perfect local detection required')
        if self.full_inspection:
            world_step = len(self.windows) + 1
            for e in sorted(events, key=lambda x: x['location']):
                location = e['location']
                visits, _ = self.site_visits.get(location, (0, None))
                first_sightings = {(location, object_key(o), o['relation']) for o in e['records']} - self.edges.keys()
                self.apply(e, world_time=world_step)
                # Before this relation's first sighting every previous exhaustive
                # inspection of the site is already a confirmed negative for it.
                for key in first_sightings:
                    self.edges[key]['contradict'] = visits
                self.site_visits[location] = (visits + 1, world_step)
        else:
            for e in events:
                self.apply(e)
        seen={e['location']:{object_key(o) for o in e['records']} for e in events}
        for a,b in itertools.combinations(self.objects,2):
            for left,right in itertools.product(seen,repeat=2):
                key=(a,b,left,right)
                entry=self.co.setdefault(key,{'counts':[0,0,0,0],'last_time':self.time})
                entry['counts'][2*(a in seen[left])+(b in seen[right])] += 1
                entry['last_time']=self.time
        self.windows.add(ids)
        return True

    def absence_only(self):
        """Checked object/site pairs without a positive edge. Omitted sites are unknown."""
        observed_pairs = {(site, obj) for site, obj, _ in self.edges}
        rows = []
        for site in self.locations:
            if site in self.site_visits:
                visits, last = self.site_visits[site]
                rows.extend((site, obj, visits, self.time - last) for obj in self.objects
                            if (site, obj) not in observed_pairs)
        return rows

    def co_snapshot(self):
        result=[]
        for a,b in itertools.combinations(self.objects,2):
            for l,r in itertools.product(self.locations,repeat=2):
                value=self.co.get((a,b,l,r))
                result.append({'objects':[a,b],'locations':[l,r],
                   'counts':list(value['counts']) if value else [0,0,0,0],
                   'age':self.time-value['last_time'] if value else 0.,'known':value is not None})
        return result


def augment_windows(public, rows):
    mem=WindowEvidence(public['context'], public['objects'], public['candidates']); result=[]
    for t,window in enumerate(public['windows'],1):
        events=[public['steps'][i]['observation'] for i in window]
        mem.window(events); row=copy.deepcopy(rows[window[-1]])
        existing={x['key'] for x in row['graph']['nodes']}
        row['graph']['nodes'] += [dict(mem.nodes[k]) for k in mem.objects if k not in existing]
        row.update(step=t,evidence=mem.snapshot(),co_observation=mem.co_snapshot(),
                   objects=list(mem.objects),candidates=list(mem.locations))
        result.append(row)
    return result


def marginalize(p, states, k):
    return np.stack([np.bincount(states[:,i], weights=p, minlength=k) for i in range(states.shape[1])])


def product_joint(marginals, states):
    p=np.prod(np.stack([marginals[i,states[:,i]] for i in range(states.shape[1])]),axis=0)
    return p/p.sum()


def report_distribution(p, oracle, truth, states, k, budgets):
    p=np.asarray(p,dtype=float); p=p/p.sum(); oracle=np.asarray(oracle,dtype=float)
    marginal=marginalize(p,states,k); truth=np.asarray(truth)
    result={'tv':float(np.abs(p-oracle).sum()/2),
            'marginal_accuracy':float((marginal.argmax(1)==truth).mean()),
            'brier':float(((marginal-np.eye(k)[truth])**2).sum(1).mean()),
            'marginal_nll':float(-np.log(np.maximum(marginal[np.arange(len(truth)),truth],1e-8)).mean()),
            'joint_exact_top1':float(np.array_equal(states[p.argmax()],truth)),
            'joint_brier':float((p**2).sum()-2*p[np.all(states==truth,axis=1)][0]+1),
            'search':{}}
    for budget in budgets:
        subsets=np.asarray(list(itertools.combinations(range(k),budget)))
        covers=np.stack([np.isin(states,s).all(1) for s in subsets])
        utility=covers@p; expected=covers@oracle
        # Explicit fixed tie policy shared by both systems, public location order.
        index=int(utility.argmax()); chosen=subsets[index]
        result['search'][str(budget)]={'locations':chosen.tolist(),
             'success':float(np.isin(truth,chosen).all()),
             'expected_success':float(expected[index]),'oracle_optimum':float(expected.max()),
             'regret':float(expected.max()-expected[index]),'predicted_success':float(utility[index])}
    return result


def unbiased_sample_brier(counts, target_index):
    """Unbiased proper joint score from iid draws, avoiding plug-in sparsity bias."""
    counts=np.asarray(counts,dtype=float);n=counts.sum()
    if n<2:raise ValueError('At least two draws required')
    return float((counts*(counts-1)).sum()/(n*(n-1))-2*counts[target_index]/n+1)
