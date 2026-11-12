"""A continuation must reproduce uninterrupted optimization and preserve its source."""
import copy
import json
import sys

import pytest
import torch
from test_official_lg_vae_full import runner, save_data, full_cfg, ROOT


def test_budget_only_config_and_no_lr_restart():
    old = json.loads((ROOT / 'configs/lg_vae_sgm_1000.json').read_text())
    new = json.loads((ROOT / 'configs/lg_vae_sgm_1000_80k.json').read_text())
    assert {k for k in new if new[k] != old[k]} == {'updates'}
    assert new['updates'] == 80000
    assert all(runner.learning_rate(new, t) == old['min_lr'] for t in (40000, 60000, 79999))


@pytest.mark.parametrize('changed', ['lr', 'files', 'code'])
def test_budget_extension_rejects_changed_experiment(changed):
    a = {'config': {'updates': 2, 'lr': .01}, 'files': {'train': 'sha'},
         'code': {'src/model.py': 'sha', 'scripts/train_official_lg_vae.py': 'old'},
         'test_accessed': False, 'flow_started': False}
    b = copy.deepcopy(a)
    b['config']['updates'] = 4
    b['code']['scripts/train_official_lg_vae.py'] = 'new'
    runner.validate_budget_extension(a, b)
    if changed == 'lr':
        b['config']['lr'] = .02
    else:
        b[changed][next(iter(b[changed]))] = 'different'
    with pytest.raises(ValueError):
        runner.validate_budget_extension(a, b)


def test_continuation_matches_uninterrupted_training(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    save_data(data)
    cfg = {**full_cfg(), 'schema': 'extension_test', 'seed': 41,
           'width': 16, 'layers': 2, 'latent_dim': 8, 'ds_dim': 8, 'modulation': .05,
           'updates': 2, 'decay_updates': 2, 'warmup': 1, 'lr': .002, 'min_lr': .001,
           'weight_decay': .0001, 'kl_weight': 1e-6, 'batch_graphs': 2,
           'evaluate_every': 2, 'log_every': 1, 'cpu_threads': 1,
           'early_stop_exact_evaluations': 0, 'sampling': 'epoch_shuffle',
           'checkpoint_split': 'val', 'cache_preprocessing': True}
    config = tmp_path / 'config.json'

    def run(out, updates, source=None, resume=False):
        config.write_text(json.dumps({**cfg, 'updates': updates}))
        argv = ['train', '--device', 'cpu', '--config', str(config), '--artifacts', str(data),
                '--output', str(out), '--max-seconds', '600']
        if source:
            argv += ['--extend-from', str(source)]
        if resume:
            argv += ['--resume']
        monkeypatch.setattr(sys, 'argv', argv)
        assert runner.main() == 0

    source, extended, reference = (tmp_path / n for n in ('source', 'extended', 'reference'))
    run(source, 2)
    hashes = {p.name: runner.sha(p) for p in source.iterdir() if p.is_file()}
    run(extended, 4, source)
    run(reference, 4)
    left = torch.load(extended / 'checkpoint.pt', weights_only=False)
    right = torch.load(reference / 'checkpoint.pt', weights_only=False)
    for name in left['model']:
        torch.testing.assert_close(left['model'][name], right['model'][name], rtol=0, atol=0)
    for key, state in left['optimizer']['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, right['optimizer']['state'][key][name], rtol=0, atol=0)
    assert left['sampler'] == right['sampler']
    assert torch.equal(left['torch_rng'], right['torch_rng'])
    assert (extended / 'prepared_data.pt').resolve() == (source / 'prepared_data.pt').resolve()
    assert {p.name: runner.sha(p) for p in source.iterdir() if p.is_file()} == hashes
    results = json.loads((extended / 'results.json').read_text())
    assert results['total_updates_completed'] == 4
    assert results['budget_extension']['source_update'] == 2
