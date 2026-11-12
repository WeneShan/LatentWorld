import copy
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae'), str(ROOT/'scripts')]
import pytest
import torch
from torch_geometric.data import Batch
from latentworld import lg_vae_refinement as ref
from latentworld.lg_vae_sgm import graph_data, build_model, targets, evaluate
from test_official_lg_vae import row, cfg as model_cfg
import train_lg_vae_refinement as runner
import train_official_lg_vae as base

torch.set_num_threads(1)


def cfg():
    c = json.loads((ROOT/'configs/lg_vae_joint_refinement.json').read_text())
    return {**c, 'updates': 4, 'inner_steps': 3, 'batch_graphs': 2, 'evaluate_every': 2,
            'log_every': 1, 'warmup': 1, 'decay_updates': 4, 'train_probe_graphs': 4,
            'expected_graph_counts': {'train': 6, 'val': 3}}


def example():
    r = row(); short = copy.deepcopy(r)
    short['graph']['nodes'].pop(); short['graph']['edges'].pop()
    data = [graph_data(x, ['contains', 'under'], num_vecs=4)[0] for x in (r, short)]
    return Batch.from_data_list(data), data


def test_inner_only_updates_latents_and_restores_state():
    torch.manual_seed(4)
    model = build_model(model_cfg(), ['contains', 'under']).train()
    batch, _ = example()
    z = model.encode(batch).mode()
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    modes = [m.training for m in model.modules()]
    refined, stats = ref.refine_training_latent(z, batch, model.decoder, cfg(), split='train')
    assert not refined.requires_grad and refined.grad_fn is None
    assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items())
    assert flags == [p.requires_grad for p in model.parameters()]
    assert modes == [m.training for m in model.modules()]
    assert all(p.grad is None for p in model.parameters())
    assert (stats['errors_after'] <= stats['errors_before']).all()
    assert (stats['relative_displacement'] <= .100001).all()
    with torch.no_grad():
        _, _, actual = ref.reconstruction(model.decoder.eval(), refined, batch)
    assert torch.equal(actual, stats['errors_after'])


def test_zero_inner_steps_returns_exact_start_and_split_is_enforced():
    model = build_model(model_cfg(), ['contains', 'under'])
    batch, _ = example(); z = model.encode(batch).mode()
    target, stats = ref.refine_training_latent(z, batch, model.decoder, {**cfg(), 'inner_steps': 0}, split='train')
    assert torch.equal(target, z.detach()) and stats['inner_steps'] == 0
    for split in ('val', 'test'):
        with pytest.raises(ValueError):
            ref.refine_training_latent(z, batch, model.decoder, cfg(), split=split)


def test_already_correct_graphs_are_not_optimized():
    batch, _ = example()
    true = targets(batch)
    class PerfectDecoder(torch.nn.Module):
        def forward(self, z, indices, q):
            edges = torch.nn.functional.one_hot(true, 3).float() * 10 + z.sum() * 0
            nodes = torch.nn.functional.one_hot(batch.x[:, 0], 5).float() * 10 + z.sum() * 0
            counts = batch.ptr.diff()
            valid_nodes = torch.arange(true.shape[-1])[None, :] < counts[:, None]
            valid = valid_nodes[:, :, None] & valid_nodes[:, None, :]
            valid &= ~torch.eye(true.shape[-1], dtype=torch.bool)[None]
            return edges, nodes, valid, valid_nodes
    z = torch.randn(batch.num_nodes, 8, requires_grad=True)
    refined, stats = ref.refine_training_latent(z, batch, PerfectDecoder(), cfg(), split='train')
    assert stats['inner_steps'] == 0 and not stats['accepted'].any()
    assert torch.equal(refined, z.detach())


def test_joint_loss_updates_both_networks_and_encodes_only_once():
    model = build_model(model_cfg(), ['contains', 'under']).train()
    batch, _ = example(); calls = []
    hook = model.encoder.register_forward_hook(lambda *_: calls.append(1))
    loss, stats = ref.joint_loss(model, batch, cfg(), split='train')
    loss.backward(); hook.remove()
    assert len(calls) == 1 and torch.isfinite(loss)
    for module in (model.encoder, model.decoder):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0


def test_encoder_only_keeps_decoder_fixed_but_backpropagates_through_it():
    torch.manual_seed(41)
    model = build_model(model_cfg(), ['contains', 'under'])
    c = {**cfg(), 'train_decoder': False, 'latent_weight': 0., 'kl_weight': 0.}
    opt = runner.configure_optimizer(model, c, torch.device('cpu'))
    optimized = {id(p) for group in opt.param_groups for p in group['params']}
    assert optimized == {id(p) for p in model.encoder.parameters()}
    initial = runner.module_digest(model.decoder)
    encoder_initial = runner.module_digest(model.encoder)
    batch, _ = example()
    for _ in range(3):
        runner.training_mode(model, False)
        opt.zero_grad(set_to_none=True)
        loss, _ = ref.joint_loss(model, batch, c, split='train')
        loss.backward()
        # With latent/KL weights zero, the encoder gradient must pass THROUGH D.
        grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
        opt.step()
        runner.check_frozen_decoder(model, initial)
    assert runner.module_digest(model.encoder) != encoder_initial


def test_frozen_decoder_guard_detects_buffer_changes():
    model = build_model(model_cfg(), ['contains', 'under'])
    model.decoder.register_buffer('audit_buffer', torch.tensor(0.), persistent=False)
    runner.configure_optimizer(model, {**cfg(), 'train_decoder': False}, torch.device('cpu'))
    digest = runner.module_digest(model.decoder)
    model.decoder.audit_buffer.add_(1)
    with pytest.raises(AssertionError, match='parameters/buffers changed'):
        runner.check_frozen_decoder(model, digest)


def test_encoder_only_config_changes_only_trainability():
    joint = json.loads((ROOT/'configs/lg_vae_joint_refinement.json').read_text())
    encoder = json.loads((ROOT/'configs/lg_vae_encoder_refinement.json').read_text())
    assert encoder.pop('train_decoder') is False
    assert encoder == joint


def test_relative_loss_is_graph_balanced_and_detaches_scale():
    batch, _ = example()
    anchor = torch.randn(batch.num_nodes, 3, requires_grad=True)
    value = (anchor.detach() * 1.02).requires_grad_()
    actual = ref.relative_squared(value, anchor.detach(), anchor, batch)
    torch.testing.assert_close(actual, torch.full((2,), .0004), atol=1e-7, rtol=1e-4)
    actual.mean().backward()
    assert anchor.grad is None and value.grad is not None


def test_eval_matches_original_and_never_refines(monkeypatch):
    model = build_model(model_cfg(), ['contains', 'under'])
    _, data = example(); records = [{'scene': 10, 'step': 1}, {'scene': 11, 'step': 100}]
    def forbidden(*a, **k):
        raise AssertionError('Evaluation attempted refinement')
    monkeypatch.setattr(ref, 'refine_training_latent', forbidden)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    report, archive = ref.evaluate_feedforward(model, data, records, 'cpu', 2, registry=[['a','b','c'],['a','b']])
    assert report['overall'] == evaluate(model, data, 'cpu', 2)
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert all(not x['refined'] for x in archive)
    assert report['groups']['steps_76_100']['graphs'] == 1


def make_source(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    ds = {}
    for split, scenes in [('train', (0,1)), ('val', (100,))]:
        ds[split] = [{**copy.deepcopy(row()), 'scene': s, 'step': t} for s in scenes for t in range(1,4)]
    c = model_cfg()
    data, registries, audit = base.prepare_data(ds, ['contains','under'], c, source)
    protocol = {'config': c, 'fingerprint': 'fixture', 'relations': ['contains','under'],
                'graph_counts': {'train':6,'val':3}, 'test_accessed':False, 'flow_started':False, 'code':{}}
    base.json_write(source/'protocol.json', protocol)
    base.json_write(source/'status.json', {'stage':'completed'})
    base.json_write(source/'results.json', {'total_updates_completed':80000,'test_accessed':False,'flow_started':False})
    torch.manual_seed(41)
    base.checkpoint(source/'best.pt', {'model':build_model(c, protocol['relations']).state_dict(), 'fingerprint':'fixture', 'update':78000})
    base.checkpoint(source/'prepared_data.pt', {'fingerprint':'fixture','data':data,'registries':registries,'audit':audit})
    (source/'test').mkdir(); (source/'test'/'invalid.pt').write_text('never load')
    return source


@pytest.mark.parametrize('train_decoder', [True, False])
def test_runner_resume_exact_and_original_untouched(tmp_path, monkeypatch, train_decoder):
    source = make_source(tmp_path)
    hashes = {p.name:base.sha(p) for p in source.iterdir() if p.is_file()}
    config = tmp_path/'config.json'; config.write_text(json.dumps({**cfg(), 'train_decoder': train_decoder}))
    def run(out, *extra):
        monkeypatch.setattr(sys, 'argv', ['runner', '--source', str(source), '--config', str(config),
                                        '--output',str(out),'--device','cpu',*extra])
        return runner.main()
    continuous, resumed = tmp_path/'continuous', tmp_path/'resumed'
    assert run(continuous) == 0
    assert run(resumed, '--stop-after', '1') == 75
    assert run(resumed, '--resume') == 0
    a = torch.load(continuous/'checkpoint.pt', weights_only=False)
    b = torch.load(resumed/'checkpoint.pt', weights_only=False)
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    for key, state in a['optimizer']['state'].items():
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, b['optimizer']['state'][key][name], rtol=0, atol=0)
    assert a['sampler'] == b['sampler'] and a['inner_steps'] == b['inner_steps']
    assert torch.equal(a['rng']['torch'], b['rng']['torch'])
    result = json.loads((resumed/'results.json').read_text())
    assert result['outer_updates'] == 4 and not result['flow_started'] and not result['test_accessed']
    assert {p.name:base.sha(p) for p in source.iterdir() if p.is_file()} == hashes
    assert torch.load(resumed/'latents_val.pt', weights_only=False)['refined'] is False
    if not train_decoder:
        assert result['decoder_unchanged'] and result['decoder_frozen']
        assert result['decoder_initial_sha256'] == result['decoder_final_sha256']
        original = torch.load(source/'best.pt', weights_only=False)['model']
        for name, tensor in a['model'].items():
            if name.startswith('decoder.'):
                assert torch.equal(tensor, original[name])
        assert any(not torch.equal(tensor, original[name]) for name, tensor in a['model'].items()
                   if name.startswith('encoder.'))


def test_unfinished_dependency_and_wrong_dataset_rejected(tmp_path):
    source = make_source(tmp_path)
    with pytest.raises(ValueError, match='counts'):
        runner.load_source(source, {**cfg(), 'expected_graph_counts': {'train':100000,'val':2000}})
    base.json_write(source/'status.json', {'stage':'training'})
    with pytest.raises(ValueError, match='completed'):
        runner.load_source(source, cfg())
