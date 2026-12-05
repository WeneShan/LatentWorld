"""Read-only adapters for the frozen Stage 2 household tapes, draws and validation trajectories."""
from collections import Counter
import gzip
import json

import numpy as np

import b2_stage2_source as frozen
from latentworld.b2_blind_interactive import _topology
from latentworld.common import digest, read_json
from latentworld.complex_routines import FAMILIES_V2
from latentworld.stage3_sensitivity import fit_thresholds

STAGE2_FILES = {
    'b2_stage2_protocol.json': '65ac64d5c445c82e4905ce4ac935beb2fe7c0747df3d2d123eb8160543996130',
    'b2_stage2_episodes.jsonl.gz': '8e06038f6d3d55700530d3132fb9615e559a2198db2c7d43ad90ed4e00b0bfc5',
    'stage2_validation_locks.json': '75988efed5d775f52db35091187306f29411fa34ab6b97cf6e8c3ab68296282a',
}


class B2Source:
    def __init__(self, source_run, stage2):
        self.stage2 = stage2
        for name, expected in STAGE2_FILES.items():
            if frozen._sha(stage2/name) != expected:
                raise ValueError(f'Stage 2 source checksum mismatch: {name}')
        self.source = frozen.verify_source(source_run)
        self.protocol = read_json(stage2/'b2_stage2_protocol.json')
        self.locks = read_json(stage2/'stage2_validation_locks.json')
        if (self.protocol['manifest_sha256'] != self.source.manifest_sha256 or
                self.protocol['inference_ids'] != self.source.protocol['inference_ids'] or
                digest(self.locks) != self.protocol['validation_locks_sha256'] or
                self.protocol['validation_inputs'] != self.source.validation_sha256):
            raise ValueError('Frozen model, smoothing or validation identity differs from Stage 2')
        self.seeds = self.protocol['seeds']
        self.steps = self.protocol['steps']
        self.houses = range(7900000,7900192)
        base = stage2/'dataset/test'
        self.prefixes = {h:base/str(h)/'controlled' for h in self.houses}
        manifest = read_json(base/'manifest.json')
        if (manifest['offset'], manifest['layouts'], self.steps) != (7900000,192,[9,10,29,30,59,60]):
            raise ValueError('Unexpected Stage 2 test split')
        self.inputs = {h:frozen.validate_house_inputs(p, stage2/'node_cache', expected_protocol=manifest['protocol'],
            expected_family=FAMILIES_V2[i % 3]) for i,(h,p) in enumerate(self.prefixes.items())}
        self.archive = None

    def validation(self, seed):
        """Fit c=1 using the archived 15 free-trajectory rows; the only price-dependent term is c*asks."""
        rows = []
        for prefix in self.source.validation_prefixes:
            house = int(prefix.parent.name)
            shard = read_json(self.stage2/'shards/val'/str(seed)/f'{house}.json.gz')
            records = shard['records']
            identity = digest([self.protocol['protocol_hash'], None, read_json(prefix.parent/'complete.json')['sha256'],
                               'val',house,seed])
            if (shard['shard_id'] != identity or shard['checksum'] != digest(records) or
                    [(r['split'],r['house'],r['seed'],r['step']) for r in records] !=
                    [('val',house,seed,t) for t in self.steps]):
                raise ValueError('Invalid frozen B2 validation shard')
            for row in records:
                curves = {}
                for method, name in (('clean_flow','voi'),('slate_entropy_15','entropy')):
                    points = row['methods'][method]['room_travel']['grid']['0.0']
                    curves[name] = [[r['asks'],r['travel_meters']+r['visits']] for r in points]
                rows.append(curves)
        locked = self.locks['by_seed'][str(seed)]
        c6 = {n:locked[m]['room_travel']['0.0']['6'] for n,m in
              (('voi','clean_flow'),('entropy','slate_entropy_15'))}
        return fit_thresholds(rows, locked_c6=c6)

    def load_test_reference(self):
        out = {}
        with gzip.open(self.stage2/'b2_stage2_episodes.jsonl.gz','rt') as stream:
            for line in stream:
                r = json.loads(line)
                key = (r['seed'],r['house'],r['step'])
                if key in out or r['split'] != 'test' or r['house'] not in self.houses:
                    raise ValueError('Unregistered or duplicate B2 test task')
                joint = r['methods']['clean_flow']['room_travel']
                shuffled = r['methods']['clean_flow_shuffled']['room_travel']
                entropy = r['methods']['slate_entropy_15']['room_travel']
                audit, = [a for a in r['audit'] if a['mode']=='room_travel' and a['method']=='clean_flow'
                          and a['site_policy']=='common']
                out[key] = dict(hashes=r['draws_sha256'], query=r['query_ids'], first_site=audit['site'],
                                first_hit=audit['hit'], no_ask=joint['no_ask'], shuffled=shuffled['no_ask'],
                                voi=joint['calibrated']['6'], raw_voi=joint['raw']['6'],
                                entropy=entropy['calibrated']['6'])
        expected = {(s,h,t) for s in self.seeds for h in self.houses for t in self.steps}
        if set(out) != expected:
            raise ValueError('Incomplete Stage 2 episode reference')
        self.archive = out

    def bundle(self, seed, house, models, device):
        prefix = self.prefixes[house]
        bundle = frozen.predict_house_bundle(self.source,seed,models,prefix,self.stage2/'node_cache',device)
        tape = read_json(prefix.with_suffix('.public.json.gz'))
        _, rooms = _topology(tape)
        tasks = []
        for ep in bundle['episodes']:
            beliefs, hashes = frozen.build_beliefs(ep,self.source.locks[seed],return_hashes=True)
            expected = self.archive[seed,house,ep['step']]
            if hashes != expected['hashes'] or list(ep['query']) != expected['query']:
                raise ValueError(f'B2 regenerated draws/query differ from Stage 2 at {house}/{ep["step"]}/{seed}')
            tasks.append(dict(benchmark='b2', house=house,seed=seed,step=ep['step'],family=ep['family'],
                 timing=ep['timing'], joint=beliefs['clean_flow'],shuffled=beliefs['clean_flow_shuffled'],
                 truth=ep['truth'],floorplan=ep['maps']['room_travel'],hub=24,rooms=rooms,sites=tape['candidates'],
                 objects=[tape['objects'][j]['description'] for j in ep['query']],draws_sha256=hashes,
                 reference=expected))
        return tasks


def compare_outcome(result, expected):
    for key in ('asks','ask_object','ask_answer','ask_visit','visits','found_all','travel_meters','total_cost'):
        if not np.isclose(result[key],expected[key],atol=1e-9,rtol=0):
            raise ValueError(f'B2 s=1 action/cost mismatch for {key}: {result[key]} vs {expected[key]}')


def compare_unit_scale(cell, expected, truth):
    compare_outcome(cell['no_ask']['joint'],expected['no_ask'])
    compare_outcome(cell['no_ask']['shuffled'],expected['shuffled'])
    for name in ('voi','entropy','raw_voi'):
        compare_outcome(cell['prices']['6'][name], expected[name])
    site = cell['no_ask']['joint']['first_site']
    if site != expected['first_site'] or bool(np.any(truth==site)) != expected['first_hit']:
        raise ValueError('B2 common first visit differs from the Stage 2 audit')
