#!/usr/bin/env python
"""Freeze the 500-scene latent archive; diagnose readout versus latent placement.

Decoder probes optimize on TRAIN labels only. The final oracle explicitly fits
individual VAL graphs with privileged labels; its scores are not generalization
results, and its optimized codes must never become Flow targets.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.deps/lg_vae'), str(ROOT / 'src'), str(ROOT / 'scripts')]
import torch
from torch import nn
from torch_geometric.data import Data
from loguru import logger
from latentworld.lg_vae_sgm import build_model, NODE_TYPES, targets, GraphMetrics
from latentworld.lg_vae_diagnostic import (PairMLPDecoder, pack, reconstruction_loss,
    optimizer, lr_at, oracle_indices, evaluate_decoder)
from train_official_lg_vae import EpochBatches, stratified_indices, checkpoint, json_write, log, sha


def state_digest(module):
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def score(report):
    r = report['overall']
    return r['whole_graph_accuracy'], r['all']['f1']


def load_inputs(source, out):
    protocol = json.loads((source / 'protocol.json').read_text())
    if protocol['test_accessed'] or protocol['graph_counts'] != {'train': 50000, 'val': 2000}:
        raise ValueError('Expected the finalized 500-scene train/val experiment')
    for name, digest in protocol['code'].items():
        if name.startswith('vendor/') and sha(ROOT / name) != digest:
            raise ValueError(f'Official model source changed: {name}')
    saved = torch.load(source / 'best.pt', map_location='cpu', weights_only=False)
    prepared = torch.load(source / 'prepared_data.pt', map_location='cpu', weights_only=False, mmap=True)
    items = torch.load(source / 'latents_only.pt', map_location='cpu', weights_only=False, mmap=True)
    if saved['fingerprint'] != protocol['fingerprint'] or prepared['fingerprint'] != protocol['fingerprint']:
        raise ValueError('Checkpoint/data provenance mismatch')
    labels = {}
    for split in ('train', 'val'):
        if len(items[split]) != protocol['graph_counts'][split]:
            raise ValueError('Archive length mismatch')
        labels[split] = []
        for i, (item, data, audit, registry) in enumerate(zip(items[split], prepared['data'][split],
                    prepared['audit']['splits'][split], prepared['registries'][split])):
            if (item['scene'], item['step'], len(item['z'])) != (audit['scene'], audit['step'], data.num_nodes):
                raise ValueError('Archive/label row mismatch')
            if item['registry'] != registry or not torch.equal(item['q'].reshape(()), data.q.reshape(())):
                raise ValueError('Registry/q mismatch')
            labels[split].append(Data(x=data.x, edge_index=data.edge_index,
                                      edge_labels=data.edge_labels, num_nodes=data.num_nodes))
        if len(labels[split]) != len(items[split]):
            raise ValueError('Truncated archive pairing')
    del prepared
    full = build_model(protocol['config'], protocol['relations'])
    full.load_state_dict(saved['model'])
    decoder = full.decoder
    del full, saved
    log(out, {'stage': 'inputs_verified', 'graph_counts': protocol['graph_counts'],
              'latent_requires_grad': False, 'decoder_inputs': ['z', 'batch', 'q'],
              'test_accessed': False, 'flow_started': False})
    return protocol, decoder, items, labels


def train_probe(name, decoder, items, labels, cfg, device, out, probe_indices):
    directory = out / name
    directory.mkdir()
    decoder.to(device).requires_grad_(True)
    opt = optimizer(decoder, cfg, device)
    sampler = EpochBatches(len(items['train']), cfg['batch_graphs'], cfg['seed'])
    best_score, best_update = (-1., -1.), 0
    val_indices = list(range(len(items['val'])))
    started = time.monotonic()
    for update in range(cfg['updates'] + 1):
        stats = {}
        if update:
            decoder.train()
            z, q, batch = pack(items['train'], labels['train'], sampler.next(), device)
            assert not z.requires_grad
            for group in opt.param_groups:
                group['lr'] = lr_at(cfg, update - 1)
            opt.zero_grad(set_to_none=True)
            loss, stats = reconstruction_loss(decoder, z, q, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite probe loss')
            loss.backward()
            grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in decoder.parameters() if p.grad is not None]))
            if not torch.isfinite(grad) or grad == 0:
                raise FloatingPointError('Invalid decoder gradient')
            opt.step()
            stats.update(loss=float(loss.detach()), gradient_norm=float(grad),
                         graph_presentations=sampler.presentations)
        if update % cfg['log_every'] == 0:
            log(out, {'stage': name, 'update': update, 'elapsed_seconds': time.monotonic()-started, **stats})
        if update % cfg['evaluate_every'] == 0 or update == cfg['updates']:
            val = evaluate_decoder(decoder, items['val'], labels['val'], val_indices, device, cfg['batch_graphs'])
            train = evaluate_decoder(decoder, items['train'], labels['train'], probe_indices, device, cfg['batch_graphs'])
            log(out, {'stage': name, 'update': update, 'val': val['overall'], 'train_probe': train['overall'],
                      'large_graph_val': val['groups']['nodes_150_179']})
            if score(val) > best_score:
                best_score, best_update = score(val), update
                checkpoint(directory / 'best.pt', {'decoder': decoder.state_dict(), 'update': update,
                            'validation': val, 'input_archive_frozen': True, 'oracle': False})
            checkpoint(directory / 'last.pt', {'decoder': decoder.state_dict(), 'update': update,
                        'optimizer': opt.state_dict(), 'sampler': sampler.state_dict(), 'oracle': False})
    state = torch.load(directory / 'best.pt', map_location=device, weights_only=False)
    decoder.load_state_dict(state['decoder'])
    result = {'best_update': best_update, 'train_probe_graphs': len(probe_indices), 'train_graphs': len(items['train']),
              'updates': cfg['updates'], 'graph_presentations': sampler.presentations,
              'val': evaluate_decoder(decoder, items['val'], labels['val'], val_indices, device,
                                      cfg['batch_graphs'], detailed=True),
              'train_probe': evaluate_decoder(decoder, items['train'], labels['train'], probe_indices, device,
                                              cfg['batch_graphs']),
              'zero_latent_val': evaluate_decoder(decoder, items['val'], labels['val'], val_indices, device,
                                                   cfg['batch_graphs'], zero=True),
              'encoder_updated': False, 'training_labels_split': 'train', 'test_accessed': False}
    json_write(directory / 'results.json', result)
    decoder.to('cpu')
    del opt, state
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return result


def oracle_fit(decoder, items, labels, cfg, device, out):
    chosen = oracle_indices(items, cfg['oracle_times'])
    decoder.to(device).eval().requires_grad_(False)
    before_digest = state_digest(decoder)
    rows = []
    for start in range(0, len(chosen), cfg['batch_graphs']):
        indices = chosen[start:start + cfg['batch_graphs']]
        initial, q, batch = pack(items, labels, indices, device)
        z = nn.Parameter(initial.clone())
        opt = torch.optim.Adam([z], lr=cfg['oracle_lr'])
        true = targets(batch).cpu(); types = batch.x[:, 0].cpu()
        best = [None] * len(indices)
        for update in range(cfg['oracle_steps'] + 1):
            if update:
                opt.zero_grad(set_to_none=True)
                loss, _ = reconstruction_loss(decoder, z, q, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite oracle loss')
                loss.backward(); opt.step()
            with torch.no_grad():
                edges, nodes, _, _ = decoder(z, batch.batch, q)
                pred, npred = edges.argmax(-1).cpu(), nodes.argmax(-1).cpu()
                for j, index in enumerate(indices):
                    a, b = int(batch.ptr[j]), int(batch.ptr[j+1]); n = b-a
                    metric = GraphMetrics()
                    metric.add(pred[j,:n,:n], true[j,:n,:n], npred[a:b], types[a:b])
                    result = metric.result()
                    errors = int(((pred[j,:n,:n] != true[j,:n,:n]) & ~torch.eye(n,dtype=torch.bool)).sum())
                    errors += int((npred[a:b] != types[a:b]).sum())
                    if update == 0:
                        best[j] = {'scene':items[index]['scene'], 'step':items[index]['step'], 'nodes':n,
                                   'before':result, 'after':result, 'best_update':0, 'best_errors':errors,
                                   'latent_relative_displacement':0.}
                    elif errors < best[j]['best_errors']:
                        best[j].update(after=result, best_update=update, best_errors=errors,
                            latent_relative_displacement=float((z[a:b]-initial[a:b]).norm()/initial[a:b].norm().clamp_min(1e-8)))
        rows.extend(best)
        log(out, {'stage':'oracle_latent_fit', 'graphs_done':len(rows), 'total':len(chosen),
                  'explicitly_uses_validation_truth': True})
    assert state_digest(decoder) == before_digest
    result = {'scope':'Per-graph privileged latent fitting only; NOT generalization or Flow targets',
              'validation_truth_used':True, 'decoder_unchanged':True, 'optimized_latents_exported':False,
              'selection':'All 20 validation scenes at steps specified in config, independent of errors',
              'graphs':len(rows), 'before_exact':sum(r['before']['exact_graphs'] for r in rows),
              'after_exact':sum(r['after']['exact_graphs'] for r in rows), 'per_graph':rows}
    json_write(out / 'oracle_latent_fit.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Verified GPU allocation required')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new diagnostic directory')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); logger.remove()
    cfg=json.loads(args.config.read_text()); random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    device=torch.device('cuda')
    json_write(out/'status.json', {'stage':'loading_cached_latents','flow_started':False})
    source, original, items, labels=load_inputs(args.source.resolve(),out)
    probe_indices=stratified_indices(items['train'],cfg['train_probe_graphs'])
    protocol={'schema':cfg['schema'],'config':cfg,'source_run':str(args.source.resolve()),
              'source_protocol_sha256':sha(args.source/'protocol.json'),
              'source_checkpoint_sha256':sha(args.source/'best.pt'),
              'code':{str(f.relative_to(ROOT)):sha(f) for f in
                      [Path(__file__),ROOT/'src/latentworld/lg_vae_diagnostic.py',ROOT/'src/latentworld/lg_vae_sgm.py']},
              'train_probe_indices':probe_indices,'oracle_indices':oracle_indices(items['val'],cfg['oracle_times']),
              'oracle_is_privileged_diagnostic_only':True,'test_accessed':False,'flow_started':False,
              'job_id':os.getenv('SLURM_JOB_ID'),'step_id':os.getenv('SLURM_STEP_ID')}
    json_write(out/'protocol.json',protocol)
    original.to(device).eval().requires_grad_(False)
    baseline=evaluate_decoder(original,items['val'],labels['val'],list(range(len(items['val']))),device,
                              batch_size=1,detailed=True)
    expected=json.loads((args.source/'results.json').read_text())['latents_only_reload_reconstruction']['val']
    if baseline['overall'] != expected:
        raise ValueError('Baseline did not exactly reproduce saved-latent metrics')
    json_write(out/'baseline.json',baseline)
    log(out, {'stage':'baseline_reproduced','validation':baseline['overall']})
    original.to('cpu')
    results={'baseline':baseline, 'test_accessed':False, 'flow_started':False}
    for name in ('original_decoder_finetune','pair_mlp_decoder'):
        torch.manual_seed(cfg['seed'])
        if name=='original_decoder_finetune':
            decoder=copy.deepcopy(original)
        else:
            decoder=PairMLPDecoder(source['config']['latent_dim'],len(NODE_TYPES),len(source['relations']),
                                   cfg['pair_mlp_width'])
            decoder.node_out_proj.load_state_dict(original.node_out_proj.state_dict())
        json_write(out/'status.json', {'stage':name,'flow_started':False})
        results[name]=train_probe(name,decoder,items,labels,cfg,device,out,probe_indices)
        del decoder
    json_write(out/'status.json', {'stage':'privileged_oracle_latent_fit','flow_started':False})
    results['oracle_latent_fit']=oracle_fit(original,items['val'],labels['val'],cfg,device,out)
    results['interpretation_limits']=[
        'A better frozen-latent decoder demonstrates accessible information; a failed probe does not prove information absence.',
        'Oracle fitting tests representability/latent placement on selected graphs, not deployment or generalization.',
        'Latent fitting can move codes off the learned distribution; its outputs are not valid new Flow supervision.',
        'No encoder or original checkpoint is modified; no Flow is launched.']
    json_write(out/'results.json',results)
    json_write(out/'status.json', {'stage':'completed','flow_started':False})
    log(out,{'stage':'completed','results':str(out/'results.json')})


if __name__=='__main__':
    main()
