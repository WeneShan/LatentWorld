"""SGM-side collection and replay, run ONLY with the pinned SGM interpreter.

Truth is serialized separately from the public event stream. No live scene object
is ever passed to the new model. Environment and policy RNG states are isolated.
"""
import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import random
import sys
import uuid
import types

from latentworld.common import DATA, ROOT, SGM, digest, random_stream, read_json, sensor, write_json
sys.path.insert(0, str(SGM))
os.chdir(SGM)
from hydra import compose, initialize_config_dir
from memsearch.graphs import Node, NodeType, Edge, EdgeType, Graph, load_priors_graph
from memsearch.scene import Scene, make_scene_sampler_and_evolver
from memsearch.agents import make_agent
from memsearch.tasks import TaskType, PredictLocationsTask


def canonicalize_sgm_iteration():
    # Upstream converts sets of Python objects to lists. Object hashes depend
    # on process memory addresses and bypass random.seed / PYTHONHASHSEED.
    # Stable ordering changes no graph semantics or sampling probabilities.
    for name in ['get_children_nodes', 'get_parent_nodes', 'get_neighbor_nodes']:
        original = getattr(Node, name)
        def ordered(self, original=original):
            return sorted(original(self), key=lambda node: node.unique_id)
        setattr(Node, name, ordered)
    original_edges = Graph.get_edges
    def ordered_edges(self):
        return sorted(original_edges(self), key=lambda edge: (edge.node1.unique_id, edge.node2.unique_id, edge.type.value))
    Graph.get_edges = ordered_edges


canonicalize_sgm_iteration()


def config():
    with initialize_config_dir(config_dir=str(SGM / 'configs'), version_base=None):
        cfg = compose(config_name='config', overrides=['experiment=example', 'model=heat',
                      'task.eps_per_scene=100', 'agents.observation_prob=1.0'])
    return cfg


@contextlib.contextmanager
def uuid_stream(generator):
    previous = uuid.uuid4
    uuid.uuid4 = lambda: uuid.UUID(int=generator.getrandbits(128))
    try:
        yield
    finally:
        uuid.uuid4 = previous


class NoCandidateEdges(Exception):
    pass


def restrict_heat_candidates(agent):
    """Apply the search exclusion mask missing from upstream's HEAT path."""
    original = agent.make_predict_locations_inputs_heterogeneous

    def candidates(self, query_node, data, ignore_nodes=()):
        nodes, edges, indices, features = original(query_node, data, ignore_nodes)
        for key in list(nodes):
            assert len(nodes[key]) == indices[key].shape[1] == features[key].shape[1]
            keep = [i for i, node in enumerate(nodes[key]) if node.unique_id not in ignore_nodes]
            if not keep:
                for mapping in [nodes, edges, indices, features]: mapping.pop(key)
                continue
            nodes[key] = [nodes[key][i] for i in keep]
            edges[key] = [edges[key][i] for i in keep]
            indices[key] = indices[key][:, keep]
            features[key] = features[key][:, keep]
        if not nodes: raise NoCandidateEdges()
        return nodes, edges, indices, features

    agent.make_predict_locations_inputs_heterogeneous = types.MethodType(candidates, agent)


def node_record(node, aliases):
    return {'id': aliases[node.unique_id], 'label': node.label, 'category': node.category,
            'description': node.description, 'type': node.type.value}


def public_context(scene):
    nodes = [n for n in scene.scene_graph.nodes if n.type != NodeType.OBJECT]
    aliases = {}
    for n in nodes:
        prefix = 'location' if n.type == NodeType.FURNITURE else n.type.value
        aliases[n.unique_id] = '%s %02d' % (prefix, sum(x.startswith(prefix + ' ') for x in aliases.values()))
    return {'nodes': [node_record(n, aliases) for n in nodes],
            'edges': [{'source': aliases[e.node1.unique_id], 'target': aliases[e.node2.unique_id],
                       'relation': e.type.value} for e in scene.scene_graph.get_edges()
                      if e.node1.unique_id in aliases and e.node2.unique_id in aliases]}, aliases


def context_scene(context):
    nodes = {r['id']: Node(r['label'], NodeType(r['type']), r['category'], unique_id=r['id'],
                           description=r['description']) for r in context['nodes']}
    for e in context['edges']:
        Edge(nodes[e['source']], nodes[e['target']], EdgeType(e['relation']))
    return Scene(Graph(list(nodes.values()))), nodes


def query_node(query):
    return Node(query['label'], NodeType.OBJECT, query['category'], unique_id='query:' + query['description'],
                description=query['description'])


def observation_node(event, nodes):
    # Stable public furniture object identity is needed by the Bayesian baseline.
    parent = nodes[event['location']]
    for edge in list(parent.get_edges_from_me()):
        if edge.node2.type == NodeType.OBJECT:
            edge.remove_from_nodes()
    for i, r in enumerate(event['records']):
        child = Node(r['label'], NodeType.OBJECT, r['category'],
                     unique_id=event['event_id'] + ':' + str(i), description=r['description'])
        Edge(parent, child, EdgeType(r['relation']))
    return parent


def graph_records(agent):
    records = []
    for n in agent.sgm_graph.nodes:
        name = n.unique_id if n.type != NodeType.OBJECT else n.description.replace('_', ' ')
        records.append({'text': '%s %s %s' % (n.type.value, name, n.description.replace('_', ' ')),
                        'features': [n.time_since_state_change / 100, n.time_since_observed / 100,
                                     n.times_observed / 100, 0, 0, 0, 0, 0]})
    for e in agent.sgm_graph.get_edges():
        source = e.node1.unique_id if e.node1.type != NodeType.OBJECT else e.node1.description.replace('_', ' ')
        target = e.node2.unique_id if e.node2.type != NodeType.OBJECT else e.node2.description.replace('_', ' ')
        records.append({'text': '%s %s %s' % (source, e.type.value, target),
                        'features': [e.age / 100, e.time_since_observed / 100,
                                     e.times_observed / 100, e.times_state_true / 100,
                                     float(e.prob or 0), float(e.from_priors),
                                     e.time_since_state_change / 100, e.times_state_changed / 100]})
    return sorted(records, key=lambda r: (r['text'], r['features']))


def prepare_query(agent, query):
    for e in agent.sgm_graph.get_edges():
        e.is_query_edge = False
    node = agent.get_query_node(query_node(query))
    agent.add_hypothetical_edges(node)
    for e in node.edges:
        e.is_query_edge = True
    return node


def collect_scene(cfg, scene_seed, steps, probability):
    world_rng, policy_rng, query_rng = [random.Random(scene_seed + offset) for offset in [0, 1000000, 2000000]]
    id_rng = random.Random(scene_seed + 3000000)
    graph_rng, agent_id_rng = random.Random(scene_seed + 4000000), random.Random(scene_seed + 5000000)
    old_uuid4 = uuid.uuid4
    uuid.uuid4 = lambda: uuid.UUID(int=agent_id_rng.getrandbits(128))
    try:
        with random_stream(world_rng), uuid_stream(id_rng):
            sampler, evolver = make_scene_sampler_and_evolver(cfg.scene_gen)
            scene = sampler.sample()
            evolver.set_new_scene(scene)
        context, aliases = public_context(scene)
        public_scene, nodes = context_scene(context)
        options = [n for n in nodes.values() if n.type == NodeType.FURNITURE]
        policy = make_agent(cfg.agents, 'bayesian', TaskType.PREDICT_LOC)
        control_cfg = copy.deepcopy(cfg.agents)
        control_cfg.sgm_use_priors = False  # Match the latent method's information access.
        shadow = make_agent(control_cfg, 'sgm', TaskType.PREDICT_LOC, model_cfg=cfg.model, load_model=False)
        policy.transition_to_new_scene(public_scene)
        shadow.transition_to_new_scene(public_scene)
        task = PredictLocationsTask(sampler, evolver, eps_per_scene=steps)
        task.scene = scene
        public, truth, graphs = [], [], []
        for t in range(1, steps + 1):
            with random_stream(world_rng), uuid_stream(id_rng):
                moved = evolver.evolve()
                for e in scene.scene_graph.get_edges(): e.age += 1
                for n in moved: n.times_moved += 1
            with random_stream(query_rng):
                q = task.pick_query(moved)
            query = {'description': q.description, 'label': q.label, 'category': q.category}
            world = {}
            for furniture in scene.scene_graph.get_nodes(NodeType.FURNITURE):
                world[aliases[furniture.unique_id]] = [
                    {'object_id': e.node2.unique_id, 'description': e.node2.description,
                     'label': e.node2.label, 'category': e.node2.category, 'relation': e.type.value}
                    for e in furniture.get_edges_from_me() if e.node2.type == NodeType.OBJECT]
            with random_stream(policy_rng):
                selected = policy.predict_location(query_node(query), options)
            with random_stream(graph_rng):
                sg_query = prepare_query(shadow, query)
                before = graph_records(shadow)
            event = sensor(world, selected.unique_id, scene_seed, t, probability=probability)
            public.append({'query': query, 'observation': event})
            truth.append({'time': t, 'world': world,
                          'positive_locations': [key for key, values in world.items()
                                                 if any(o['description'] == q.description for o in values)]})
            shadow.remove_prior_hyp_edges(sg_query)
            obs = observation_node(event, nodes)
            with random_stream(policy_rng):
                policy.receive_observation(obs)
                policy.step()
            with random_stream(graph_rng):
                shadow.receive_observation(obs)
                graphs.append({'before': before, 'after': graph_records(shadow)})
                shadow.step()
        return ({'schema': 1, 'seed': scene_seed, 'context': context, 'steps': public},
                {'schema': 1, 'seed': scene_seed, 'steps': truth}, graphs)
    finally:
        uuid.uuid4 = old_uuid4


def collect(args):
    cfg = config()
    out = Path(args.output)
    assert not (out / 'manifest.json').exists(), 'Dataset already finalized'
    manifest = {'schema': 2, 'steps': args.steps, 'probability': args.probability, 'splits': {},
                'explicit_graph_priors': False, 'canonical_graph_iteration': True,
                'isolated_world_and_agent_uuid_streams': True}
    for split, count, first_seed in [('train', args.train, 0), ('val', args.val, 10000), ('test', args.test, 100000)]:
        manifest['splits'][split] = []
        for i in range(count):
            seed = first_seed + i
            public, labels, graphs = collect_scene(cfg, seed, args.steps, args.probability)
            prefix = '%s/scene_%06d' % (split, seed)
            for suffix, value in [('public', public), ('labels', labels), ('graph', graphs)]:
                path = out / (prefix + '.' + suffix + '.json.gz')
                if path.exists():
                    assert digest(read_json(path)) == digest(value), 'Existing scene differs: %s' % path
                else:
                    write_json(path, value)
            manifest['splits'][split].append({'prefix': prefix, 'seed': seed,
                'observations_hash': digest(public), 'world_hash': digest(labels), 'graph_hash': digest(graphs)})
            print('COLLECT', split, seed, len(public['steps']), flush=True)
    write_json(out / 'manifest.json', manifest)


class Replay:
    def __init__(self, model_dir=None, graph_priors=False):
        self.cfg = config()
        self.featurizers = None
        self.heat_model = None
        self.graph_priors = graph_priors
        if model_dir:
            from memsearch.dataset import make_featurizers
            from memsearch.models import make_model
            self.cfg.models_dir = str(model_dir)
            self.cfg.log_path = str(model_dir)
            self.featurizers = make_featurizers(self.cfg.model, False, 100)
            self.heat_model = make_model(self.cfg.model, *self.featurizers, load_model=True)
            self.heat_model.eval()

    def reset(self, context, seed):
        self.scene, self.nodes = context_scene(context)
        self.options = [n for n in self.nodes.values() if n.type == NodeType.FURNITURE]
        self.agents = {name: make_agent(self.cfg.agents, name, TaskType.PREDICT_LOC,
                       model_cfg=self.cfg.model, load_model=False) for name in ['random', 'bayesian', 'sgm']}
        self.agents['sgm'].use_priors = self.graph_priors
        if self.heat_model is not None:
            agent = make_agent(self.cfg.agents, 'sgm', TaskType.PREDICT_LOC,
                               *self.featurizers, model_cfg=self.cfg.model, load_model=False)
            agent.model = self.heat_model
            restrict_heat_candidates(agent)
            self.agents['heat'] = agent
        for agent in self.agents.values(): agent.transition_to_new_scene(self.scene)
        self.rngs = {name: random.Random('%s:%s' % (seed, name)) for name in self.agents}
        self.rngs['sgm'] = random.Random(seed + 4000000)
        self.event_ids = set()
        return {'ready': True}

    def dispatch(self, request):
        command = request['command']
        if command == 'reset': return self.reset(request['context'], request['seed'])
        if command == 'advance':
            for agent in self.agents.values(): agent.step()
            return {'advanced': True}
        if command == 'observe':
            event = request['event']
            if event['event_id'] in self.event_ids: return {'duplicate': True}
            self.event_ids.add(event['event_id'])
            obs = observation_node(event, self.nodes)
            for name, agent in self.agents.items():
                with random_stream(self.rngs[name]): agent.receive_observation(obs)
            return {'observed': True}
        if command == 'graph':
            agent = self.agents['sgm']
            with random_stream(self.rngs['sgm']):
                node = prepare_query(agent, request['query']) if request.get('query') else None
                result = graph_records(agent)
                if node is not None: agent.remove_prior_hyp_edges(node)
            return {'records': result}
        if command == 'predict_scores':
            import torch
            agent = self.agents.get('heat')
            if agent is None:
                raise ValueError('SGM main method requires a trained NEP-HEAT checkpoint')
            allowed = [n for n in self.options if n.unique_id not in request.get('ignore', [])]
            if not allowed:
                return {'location': None, 'scores': {}}
            with random_stream(self.rngs['heat']), torch.no_grad():
                try:
                    probabilities = agent.predict_location(query_node(request['query']), allowed,
                        return_probs=True, ignore_nodes=request.get('ignore', []))
                except NoCandidateEdges:
                    probabilities = {}
                if probabilities:
                    choice = max(probabilities, key=probabilities.get)
                    scores = {n.unique_id: float(probabilities.get(n, 0.0)) for n in allowed}
                else:
                    choice = random.choice(allowed)
                    scores = {n.unique_id: 1.0 / len(allowed) for n in allowed}
            assert choice in allowed
            return {'location': choice.unique_id, 'scores': scores}
        if command == 'memory_stats':
            import pickle
            agent = self.agents.get('heat')
            if agent is None:
                raise ValueError('No NEP-HEAT model loaded')
            return {'serialized_bytes': len(pickle.dumps(agent.sgm_graph, protocol=4)),
                    'nodes': len(agent.sgm_graph.nodes), 'edges': len(agent.sgm_graph.get_edges())}
        if command == 'predict':
            name = request['agent']
            agent = self.agents[name]
            allowed = [n for n in self.options if n.unique_id not in request.get('ignore', [])]
            if not allowed: return {'location': None}
            with random_stream(self.rngs[name]):
                try:
                    predicted = agent.predict_location(query_node(request['query']), allowed, ignore_nodes=request.get('ignore', []))
                except NoCandidateEdges:
                    predicted = random.choice(allowed)
                if predicted is None: predicted = random.choice(allowed)
            assert predicted in allowed, 'Baseline returned an excluded location'
            return {'location': predicted.unique_id}
        raise ValueError(command)


def rpc(args):
    with contextlib.redirect_stdout(sys.stderr): replay = Replay(args.model_dir)
    for line in sys.stdin:
        request = json.loads(line)
        if request['command'] == 'close': break
        try:
            with contextlib.redirect_stdout(sys.stderr): result = replay.dispatch(request)
            print(json.dumps(result, allow_nan=False), flush=True)
        except Exception:
            import traceback
            print(json.dumps({'error': traceback.format_exc()}), flush=True)


def heat_prepare(args):
    from memsearch.dataset import make_featurizers
    from scripts.collect_data import convert_to_pyg
    from latentworld.data import Trajectories
    cfg = config()
    cfg.collect_data_dir = str(Path(args.output) / 'collected')
    cfg.processed_dataset_dir = str(Path(args.output) / 'processed')
    cfg.process_data_num_workers = 1
    node_features, edge_features = make_featurizers(cfg.model, True, 100)
    counts, retained = {}, {}
    for split, saved_split in [('train', 'train'), ('val', 'test')]:
        dataset = Trajectories(args.dataset, split)
        graphs = []
        for i in range(len(dataset)):
            public, labels, _ = dataset.load(i)
            replay = Replay(graph_priors=True)
            replay.reset(public['context'], public['seed'])
            agent = replay.agents['sgm']
            for item, truth in zip(public['steps'], labels['steps']):
                q_node = prepare_query(agent, item['query'])
                for edge in agent.sgm_graph.get_edges():
                    edge.currently_true = any(o['description'] == edge.node2.description
                        for o in truth['world'].get(edge.node1.unique_id, []))
                graphs.append(agent.sgm_graph.copy())
                agent.remove_prior_hyp_edges(q_node)
                replay.dispatch({'command': 'observe', 'event': item['observation']})
                replay.dispatch({'command': 'advance'})
        counts[split] = len(graphs)
        retained[split] = sum(len(g.nodes) < 225 and len(g.get_edges()) < 2500 for g in graphs)
        assert retained[split] > 0, 'Upstream size filter removed every graph'
        convert_to_pyg(cfg, node_features, edge_features, graphs, saved_split)
        del graphs
    write_json(Path(args.output) / 'manifest.json', {'collected_graphs': counts, 'validation_used_as_test': True,
                'retained_graphs': retained,
                'filter': '<225 nodes, <2500 edges, upstream filter', 'training_trajectory_source': args.dataset,
                'dataset_id': digest(Trajectories(args.dataset, 'train').manifest)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['collect', 'rpc', 'heat_prepare'])
    parser.add_argument('--output', default=str(DATA / 'trajectories/v1'))
    parser.add_argument('--train', type=int, default=100)
    parser.add_argument('--val', type=int, default=20)
    parser.add_argument('--test', type=int, default=100)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--probability', type=float, default=.75)
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/v1'))
    parser.add_argument('--model-dir')
    args = parser.parse_args()
    {'collect': collect, 'rpc': rpc, 'heat_prepare': heat_prepare}[args.command](args)


if __name__ == '__main__':
    main()
