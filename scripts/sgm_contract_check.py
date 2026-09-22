"""Small CPU integration checks, run with the existing SGM interpreter."""
import random
from types import SimpleNamespace
import torch
from latentworld.common import ROOT, digest, write_json
from latentworld.sgm_worker import (config, collect_scene, Replay, restrict_heat_candidates,
                                   NoCandidateEdges)

cfg = config()
random.seed(10)
first = collect_scene(cfg, 123, 4, .75)
random.seed(900)
again = collect_scene(cfg, 123, 4, .75)
assert [digest(x) for x in first] == [digest(x) for x in again], 'Collection depends on ambient RNG'
blind = collect_scene(cfg, 123, 4, 0.)
assert digest(first[1]) == digest(blind[1]), 'Observations/agent operations changed the world tape'
public, labels, graphs = first
replay = Replay()
replay.reset(public['context'], public['seed'])
for item, graph in zip(public['steps'], graphs):
    actual = replay.dispatch({'command': 'graph', 'query': item['query']})['records']
    assert digest(actual) == digest(graph['before']), 'Replay differs from collected SGM representation'
    assert replay.dispatch({'command': 'observe', 'event': item['observation']}) == {'observed': True}
    assert replay.dispatch({'command': 'observe', 'event': item['observation']}) == {'duplicate': True}
    actual = replay.dispatch({'command': 'graph'})['records']
    assert digest(actual) == digest(graph['after'])
    replay.dispatch({'command': 'advance'})

key = ('object', 'in', 'furniture')
nodes = [SimpleNamespace(unique_id='location %02d' % i) for i in range(3)]
def original(query, data, ignored):
    return ({key: nodes[:]}, {key: list(range(3))},
            {key: torch.arange(6).reshape(1, 3, 2)}, {key: torch.arange(12).reshape(1, 3, 4)})
agent = SimpleNamespace(make_predict_locations_inputs_heterogeneous=original)
restrict_heat_candidates(agent)
n, e, indices, features = agent.make_predict_locations_inputs_heterogeneous(None, None, ['location 01'])
assert [x.unique_id for x in n[key]] == ['location 00', 'location 02']
assert e[key] == [0, 2] and indices[key].shape == (1, 2, 2)
assert features[key][0, 1].tolist() == [8, 9, 10, 11]
try:
    agent.make_predict_locations_inputs_heterogeneous(None, None, [x.unique_id for x in nodes])
except NoCandidateEdges:
    pass
else:
    raise AssertionError('All excluded candidates must trigger explicit fallback')
write_json(ROOT / 'runs/sgm_contracts.json', {
    'status': 'passed', 'steps': 4, 'seed': 123,
    'checks': ['ambient_rng_independence', 'world_sensor_independence', 'collect_replay_equivalence',
               'observation_deduplication', 'heat_exclusion_alignment', 'heat_all_excluded'],
    'world_hash': digest(labels)})
print('SGM integration contracts passed', flush=True)
