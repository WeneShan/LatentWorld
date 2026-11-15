"""Paths, atomic artifacts, deterministic streams; no model dependencies."""
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('LATENTWORLD_DATA_ROOT', str(ROOT.parent / 'dataset/latentworld')))
SGM = ROOT / 'vendor/sgm'
SGM_PYTHON = os.environ.get('SGM_PYTHON', str(ROOT.parent / 'reproduce/SGM/.venv/bin/python'))


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(tmp, 'wt') as stream:
        json.dump(value, stream, indent=None if path.suffix == '.gz' else 2, allow_nan=False)
        stream.write('\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@contextlib.contextmanager
def random_stream(generator):
    previous = random.getstate()
    random.setstate(generator.getstate())
    try:
        yield
    finally:
        generator.setstate(random.getstate())
        random.setstate(previous)


def sensor(world, location, scene_seed, time, visit=0, probability=.75):
    """Trusted sensor boundary. Model receives only its return value."""
    seed = digest([scene_seed, time, location, visit, 'sensor'])
    generator = random.Random(seed)
    detected = []
    for obj in sorted(world[location], key=lambda x: x['object_id']):
        if generator.random() < probability:
            detected.append({key: obj[key] for key in ['description', 'label', 'category', 'relation']})
    return {'event_id': '%s:%s:%s:%s' % (scene_seed, time, location, visit),
            'time': time, 'location': location, 'exhaustive': probability == 1.0,
            'detection_probability': probability, 'records': detected}


def worker_environment():
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(SGM)])
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONHASHSEED'] = '0'
    sgm_data = str(ROOT.parent / 'dataset/modeling_env_dynamics')
    env['FYP_DATA_ROOT'] = sgm_data
    env['FYP_ROOT'] = str(SGM)
    env['FYP_TEXT_MODEL_PATH'] = sgm_data + '/models/all-MiniLM-L6-v2'
    env['FYP_TEXT_CACHE_DIR'] = str(DATA / 'cache/sgm_text')
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    return env
