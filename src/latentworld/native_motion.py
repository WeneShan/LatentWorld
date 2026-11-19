"""Learn native movement rates on training queries and filter public inspections online."""
from collections import Counter, defaultdict
import numpy as np
from .common import read_json


def furniture_categories(public):
    by_id = {row['id']: row['category'] for row in public['context']['nodes'] if row['type']=='furniture'}
    return [by_id[loc] for loc in public['candidates']]


def inspections(public):
    objects = {o['description']: i for i,o in enumerate(public['objects'])}
    locations = {key: i for i,key in enumerate(public['candidates'])}
    for window in public['windows']:
        visited, seen = [], {}
        for index in window:
            event = public['steps'][index]['observation']
            site = locations[event['location']]
            if site in visited or not event['exhaustive'] or event['detection_probability']!=1.:
                raise ValueError('Expected distinct, exhaustively inspected sites')
            visited.append(site)
            for obj in event['records']:
                i = objects[obj['description']]
                if i in seen:
                    raise ValueError('Repeated sighting in one inspection window')
                seen[i] = site
        yield visited, seen


def fit_motion(files):
    if not files or any(f.name!='native' or f.parent.parent.name not in ('train','pilot_train') for f in files):
        raise ValueError('Fit native motion on native training households only')
    trials, moved = Counter(), Counter()
    sightings, destinations = defaultdict(Counter), defaultdict(Counter)
    for f in files:
        public = read_json(f.with_suffix('.public.json.gz'))
        targets = read_json(f.with_suffix('.labels.json.gz'))['target']
        sites = furniture_categories(public)
        for t, (_, seen) in enumerate(inspections(public)):
            query = set(public['queries'][t])
            for obj, site in seen.items():
                cat = public['objects'][obj]['category']
                sightings[cat][sites[site]] += 1
                if obj in query:
                    # O_t identifies the actual source. Only a normal query label is used.
                    dest = targets[t][obj]
                    trials[cat] += 1
                    if dest != site:
                        moved[cat] += 1
                        destinations[cat][sites[dest]] += 1
    if not sum(trials.values()):
        raise ValueError('No training query objects with a public source sighting')
    return dict(trials=dict(trials), moved=dict(moved), sightings=dict(sightings), destinations=dict(destinations),
                rate=(sum(moved.values())+1)/(sum(trials.values())+2))


def forecasts(public, fitted):
    """Return forecasts for t+1 using public windows through t only."""
    sites = furniture_categories(public)
    n,k = len(public['objects']),len(sites)
    counts = Counter(sites)
    multiplicity = np.asarray([counts[key] for key in sites])
    initial = np.empty((n,k))
    transition = np.empty((n,k,k))
    for i,obj in enumerate(public['objects']):
        cat = obj['category']
        hits = fitted['sightings'].get(cat,{})
        weights = 1. + np.asarray([hits.get(key,0) for key in sites])/multiplicity
        initial[i] = weights / weights.sum()
        arrivals = fitted['destinations'].get(cat,{})
        dest = 8*initial[i] + np.asarray([arrivals.get(key,0) for key in sites])/multiplicity
        rate = (fitted['moved'].get(cat,0) + 32*fitted['rate'])/(fitted['trials'].get(cat,0)+32)
        matrix = np.broadcast_to(dest,(k,k)).copy()
        np.fill_diagonal(matrix,0.)
        matrix *= rate / matrix.sum(axis=1,keepdims=True)
        np.fill_diagonal(matrix,1-rate)
        transition[i] = matrix
    prob = initial
    result = []
    for visited, seen in inspections(public):
        posterior = prob.copy()
        posterior[:,visited] = 0.
        for obj, site in seen.items():
            posterior[obj] = 0.
            posterior[obj,site] = 1.
        posterior /= posterior.sum(1,keepdims=True)
        prob = np.einsum('ni,nij->nj',posterior,transition)
        result.append(prob.astype(np.float32))
    return np.stack(result)
