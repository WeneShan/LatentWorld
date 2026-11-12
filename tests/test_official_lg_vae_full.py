"""Full-trajectory selection, exact epoch coverage and validation selection."""
import copy
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.deps/lg_vae'), str(ROOT / 'src')]
import torch
import pytest

spec = importlib.util.spec_from_file_location('lgvae_train_runner', ROOT / 'scripts/train_official_lg_vae.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
torch.set_num_threads(1)


def rows(scene):
    return [{'scene': scene, 'step': step, 'test_accessed': False,
             'graph': {'nodes': [{'key': 'furniture', 'type': 'furniture', 'ignored_attribute': step},
                                 {'key': 'object', 'type': 'object'}],
                       'edges': [{'source': 'furniture', 'target': 'object', 'relation': 'contains'}]}}
            for step in range(1, 4)]


def full_cfg():
    return {'snapshot_selection': 'all', 'snapshots_per_scene': 3,
            'train_scenes': 2, 'val_scenes': 1, 'num_vecs': 4, 'latent_dim': 24}


def save_data(root):
    for split, count in [('train', 2), ('val', 1)]:
        (root / split).mkdir()
        for i in range(count):
            torch.save(rows(i), root / split / f'scene_{i:06}.pt')
    # An invalid test file must never be opened.
    (root / 'test').mkdir()
    (root / 'test' / 'scene_000000.pt').write_text('must not be read')


def test_loads_every_time_and_no_test(tmp_path):
    save_data(tmp_path)
    selected, files = runner.load_rows(tmp_path, full_cfg())
    assert len(selected['train']) == 6 and len(selected['val']) == 3
    assert {(r['scene'], r['step']) for r in selected['train']} == {
        (scene, step) for scene in (0, 1) for step in (1, 2, 3)}
    assert all(v['steps'] == [1, 2, 3] for v in files.values())
    assert all('/test/' not in k for k in files)
    assert 'ignored_attribute' not in selected['train'][0]['graph']['nodes'][0]


@pytest.mark.parametrize('failure', ['missing_step', 'test_flag', 'synthetic'])
def test_bad_full_trajectories_fail_closed(tmp_path, failure):
    save_data(tmp_path)
    altered = rows(0)
    if failure == 'missing_step':
        altered.pop(1)
    elif failure == 'test_flag':
        altered[0]['test_accessed'] = True
    else:
        altered[0]['augmentation'] = {'synthetic': True}
    torch.save(altered, tmp_path / 'train/scene_000000.pt')
    with pytest.raises(ValueError):
        runner.load_rows(tmp_path, full_cfg())


def test_epoch_sampler_covers_all_samples_and_resumes_exactly():
    sampler = runner.EpochBatches(19, 8, 41)
    first = sampler.next() + sampler.next() + sampler.next()
    assert len(first) == 19 and sorted(first) == list(range(19))
    assert sampler.presentations == 19
    sampler.next()
    restored = runner.EpochBatches(19, 8, 41)
    restored.load_state_dict(sampler.state_dict())
    for _ in range(8):
        assert restored.next() == sampler.next()
        assert restored.presentations == sampler.presentations


def test_train_probe_covers_scenes_and_early_late_times():
    items = [dict(scene=s, step=t) for s in range(100) for t in range(1, 101)]
    indices = runner.stratified_indices(items, 1000)
    selected = [items[i] for i in indices]
    assert len(indices) == len(set(indices)) == 1000
    for s in range(100):
        steps = [r['step'] for r in selected if r['scene'] == s]
        assert len(steps) == 10 and steps[0] == 1 and steps[-1] == 100


def test_validation_not_training_controls_full_checkpoint_selection():
    early = {'train': {'whole_graph_accuracy': 1., 'all': {'f1': 1.}},
             'val': {'whole_graph_accuracy': .2, 'all': {'f1': .6}}}
    late = {'train': {'whole_graph_accuracy': .9, 'all': {'f1': .95}},
            'val': {'whole_graph_accuracy': .2, 'all': {'f1': .8}}}
    assert runner.checkpoint_score(late, 'val') > runner.checkpoint_score(early, 'val')
    with pytest.raises(ValueError):
        runner.checkpoint_score(late, 'test')


def test_export_examples_are_bounded_and_include_endpoints():
    assert runner.export_indices(8) == set(range(8))
    selected = runner.export_indices(10000, 20)
    assert len(selected) == 20 and 0 in selected and 9999 in selected
    assert runner.export_indices(8, 20) == set(range(8))


def test_cache_preserves_snapshot_multiplicity_and_separates_splits(tmp_path):
    # Same topology at three different times still represents three training examples.
    ds = {'train': rows(0), 'val': rows(1)}
    data, names, audit = runner.prepare_data(ds, ['contains'], full_cfg(), tmp_path)
    assert len(data['train']) == 3 and len(names['train']) == 3
    assert audit['unique_encoder_inputs'] == {'train': 1, 'val': 1}
    assert data['train'][0] is data['train'][1]
    assert data['train'][0] is not data['val'][0]
    assert [r['step'] for r in audit['splits']['train']] == [1, 2, 3]


def test_cache_distinguishes_reversed_edges_and_relation_changes(tmp_path):
    ds = rows(0)
    ds[1]['graph']['edges'][0] = {'source': 'object', 'target': 'furniture', 'relation': 'contains'}
    ds[2]['graph']['edges'][0]['relation'] = 'under'
    data, _, audit = runner.prepare_data({'train': ds, 'val': rows(1)}, ['contains', 'under'], full_cfg(), tmp_path)
    assert audit['unique_encoder_inputs']['train'] == 3
    assert data['train'][0] is not data['train'][1]
    assert data['train'][0] is not data['train'][2]
