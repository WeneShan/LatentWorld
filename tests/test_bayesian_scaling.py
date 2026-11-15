import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from train_bayesian_evidence import comparison_contract


def conditions():
    # Lightweight synthetic provenance: only dataset size/update count may change.
    config = dict(seed=41, train_scenes=20, val_scenes=5, steps=40, batch_graphs=2,
                  ae_updates=4000, ae_lr=.0002, evaluate_every=500, evidence_width=128)
    previous = {'config': config, 'source_checkpoint_sha256': 'base',
                'code_sha256': {p: p for p in ('src/latentworld/bayesian_evidence.py',
                    'src/latentworld/lg_evidence.py', 'src/latentworld/relation_evidence.py')},
                'representation': {'total_dim_per_node': 48}, 'optimizer': {'lr': .0002},
                'loss': 'fixed', 'selection': 'fixed', 'tolerance': {'support': .5}}
    current = copy.deepcopy(previous)
    current['config'].update(train_scenes=200, ae_updates=40000)
    old = {'files': {'/old/graphs/train/a.pt': 'train', '/old/graphs/val/a.pt': 'val'}}
    new = {'files': {'/new/graphs/train/a.pt': 'train', '/new/graphs/train/b.pt': 'extra',
                     '/new/graphs/val/a.pt': 'val'}}
    return previous, current, old, new


def test_scaling_accepts_new_paths_but_requires_identical_validation_bytes():
    previous, current, old, new = conditions()
    result = comparison_contract(previous, current, old, new, mode='scaling')
    assert result['same_validation_file_hashes'] and result['old_train_preserved']
    assert not result['same_budget'] and not result['same_dataset_file_hashes']
    new['files']['/new/graphs/val/a.pt'] = 'changed'
    with pytest.raises(ValueError, match='Scaling requires'):
        comparison_contract(previous, current, old, new, mode='scaling')


@pytest.mark.parametrize('change', ['model', 'tolerance', 'train', 'optimizer', 'recipe'])
def test_scaling_rejects_other_method_changes(change):
    previous, current, old, new = conditions()
    if change == 'model':
        current['code_sha256']['src/latentworld/bayesian_evidence.py'] = 'changed'
    elif change == 'tolerance':
        current['tolerance']['support'] = 1.
    elif change == 'train':
        new['files']['/new/graphs/train/a.pt'] = 'changed'
    elif change == 'optimizer':
        current['optimizer']['lr'] = .001
    else:
        current['config']['batch_graphs'] = 4
    with pytest.raises(ValueError, match='Scaling requires'):
        comparison_contract(previous, current, old, new, mode='scaling')


def test_matched_mode_does_not_silently_allow_scaling():
    previous, current, old, new = conditions()
    with pytest.raises(ValueError, match='Historical comparison'):
        comparison_contract(previous, current, old, new)
