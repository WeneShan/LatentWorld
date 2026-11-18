import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from train_bayesian_evidence import comparison_contract, resume_contract


def conditions():
    config = dict(seed=41, train_scenes=200, val_scenes=5, steps=40, batch_graphs=2,
                  ae_updates=40000, ae_lr=.0002, evaluate_every=500, evidence_width=128)
    previous = {'config': config, 'source_checkpoint_sha256': 'base',
        'base_config': {'width': 256}, 'relations': ['contains', 'under'],
        'code_sha256': {p: 'same' for p in ('src/latentworld/bayesian_evidence.py',
            'src/latentworld/lg_evidence.py', 'src/latentworld/relation_evidence.py',
            'scripts/train_lg_evidence_flow.py')},
        'representation': {'dim': 48}, 'optimizer': {'lr': .0002},
        'loss': 'same', 'selection': 'same', 'tolerance': {'count': .5}}
    current = copy.deepcopy(previous)
    current['config']['ae_updates'] = 80000
    audit = {'files': {'/graphs/train/a.pt': 'train', '/graphs/val/a.pt': 'val'}}
    return previous, current, audit


def test_extension_allows_only_budget_change_and_preserves_previous_best_contract():
    previous, current, audit = conditions()
    result = comparison_contract(previous, current, audit, audit, mode='budget_extension')
    assert result['same_dataset_file_hashes'] and result['same_frozen_topology_checkpoint']
    assert not result['same_budget']
    for step in (39500, 40000):
        checkpoint = {'protocol': previous, 'update': step}
        resume_contract(checkpoint, current, audit, audit, allow_budget_extension=True)
        with pytest.raises(ValueError, match='config'):
            resume_contract(checkpoint, current, audit, audit)
    # An interrupted extension may resume at the same 80k budget.
    resume_contract({'protocol': current, 'update': 45000}, current, audit, audit,
                    allow_budget_extension=True)


@pytest.mark.parametrize('change', ['data', 'model', 'evaluation', 'lr', 'batch', 'loss', 'tolerance', 'smaller'])
def test_extension_rejects_method_or_dataset_changes(change):
    previous, current, audit = conditions()
    new_audit = copy.deepcopy(audit)
    if change == 'data':
        new_audit['files']['/graphs/train/a.pt'] = 'different'
    elif change in ('model', 'evaluation'):
        name = 'src/latentworld/bayesian_evidence.py' if change == 'model' else 'scripts/train_lg_evidence_flow.py'
        current['code_sha256'][name] = 'changed'
    elif change == 'lr':
        current['config']['ae_lr'] = .001
    elif change == 'batch':
        current['config']['batch_graphs'] = 4
    elif change == 'loss':
        current['loss'] = 'different'
    elif change == 'tolerance':
        current['tolerance']['count'] = 1.
    else:
        current['config']['ae_updates'] = 20000
    with pytest.raises(ValueError, match='Budget extension requires'):
        comparison_contract(previous, current, audit, new_audit, mode='budget_extension')


def test_resume_extension_rejects_learning_rate_change():
    previous, current, audit = conditions()
    current['config']['ae_lr'] = .001
    with pytest.raises(ValueError, match='config'):
        resume_contract({'protocol': previous, 'update': 40000}, current, audit, audit,
                        allow_budget_extension=True)
