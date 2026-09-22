"""Load prepared ProcTHOR data without network requests or global PRIOR caches."""
import gzip
import json
import os
from pathlib import Path

import prior


def load_procthor():
    root = Path(os.environ.get('FYP_DATA_ROOT', '/gpfs/work/cpt/haoranzheng23/dataset/modeling_env_dynamics')) / 'procthor-10k'
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('Run python reproduction/prepare_data.py first: %s' % manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest['revision'] != 'ab3cacd0fc17754d4c080a3fd50b18395fae8647':
        raise ValueError('Unexpected ProcTHOR revision: %s' % manifest['revision'])
    splits = {}
    for split, expected_count in [('train', 10000), ('val', 1000), ('test', 1000)]:
        with gzip.open(root / (split + '.jsonl.gz'), 'rb') as stream:
            houses = list(stream)
        if len(houses) != expected_count:
            raise ValueError('Unexpected sample count for %s: %d' % (split, len(houses)))
        splits[split] = prior.LazyJsonDataset(data=houses, dataset='procthor-dataset', split=split)
    return prior.DatasetDict(**splits)
