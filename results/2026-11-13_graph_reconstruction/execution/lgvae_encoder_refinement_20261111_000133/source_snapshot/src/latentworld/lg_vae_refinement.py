"""Train-only local latent targets, jointly distilled into an LG-VAE.

Evaluation and export use exactly one encoder pass and one decoder pass. Graph
adjacency is an encoder input and loss target, never a decoder input.
"""
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from latentworld.lg_vae_sgm import targets, GraphMetrics


@contextmanager
def frozen_decoder(decoder):
    modes = [(m, m.training) for m in decoder.modules()]
    flags = [(p, p.requires_grad) for p in decoder.parameters()]
    buffers = [(b, b.detach().clone()) for b in decoder.buffers()]
    try:
        decoder.eval().requires_grad_(False)
        yield
    finally:
        with torch.no_grad():
            for b, saved in buffers:
                b.copy_(saved)
        for p, flag in flags:
            p.requires_grad_(flag)
        for m, mode in modes:
            m.training = mode


def graph_sum(values, batch):
    return values.new_zeros(batch.num_graphs).index_add(0, batch.batch, values)


def relative_squared(z, target, anchor, batch):
    numerator = graph_sum((z - target).square().sum(-1), batch)
    denominator = graph_sum(anchor.detach().square().sum(-1), batch).clamp_min(1e-8)
    return numerator / denominator


def reconstruction(decoder, z, batch, truth=None):
    truth = targets(batch) if truth is None else truth
    edge, node, valid, _ = decoder(z, batch.batch, batch.q)
    edge_losses = F.cross_entropy(edge.movedim(-1, 1), truth, reduction='none')
    node_losses = F.cross_entropy(node, batch.x[:, 0], reduction='none')
    loss = edge_losses[valid].mean() if valid.any() else edge.sum() * 0.
    loss = loss + node_losses.mean()
    per_graph = (edge_losses * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    per_graph = per_graph + graph_sum(node_losses, batch) / batch.ptr.diff()
    errors = ((edge.argmax(-1) != truth) & valid).sum((1, 2))
    errors = errors + graph_sum((node.argmax(-1) != batch.x[:, 0]).long(), batch)
    return loss, per_graph, errors


def refine_training_latent(z, batch, decoder, cfg, *, split):
    if split != 'train':
        raise ValueError('Latent optimization is restricted to training graphs')
    if not torch.is_grad_enabled():
        raise RuntimeError('Refinement cannot run in evaluation/no_grad context')
    initial = z.detach().clone()
    candidate = nn.Parameter(initial.clone())
    truth = targets(batch)
    opt = torch.optim.Adam([candidate], lr=cfg['inner_lr'])
    best = initial.clone()
    steps = 0
    with frozen_decoder(decoder):
        with torch.no_grad():
            _, best_ce, before = reconstruction(decoder, initial, batch, truth)
            best_errors = before.clone()
            best_ce = best_ce.clone()
        for _ in range(cfg['inner_steps']):
            active = best_errors > 0
            if not bool(active.any()):
                break
            opt.zero_grad(set_to_none=True)
            loss, _, _ = reconstruction(decoder, candidate, batch, truth)
            loss = loss + cfg['anchor_weight'] * relative_squared(candidate, initial, initial, batch).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite latent refinement loss')
            (grad,) = torch.autograd.grad(loss, candidate)
            if not torch.isfinite(grad).all():
                raise FloatingPointError('Non-finite latent gradient')
            candidate.grad = grad * active[batch.batch, None]
            opt.step()
            steps += 1
            with torch.no_grad():
                displacement = candidate - initial
                norm = graph_sum(displacement.square().sum(-1), batch).sqrt()
                radius = cfg['max_relative_displacement'] * graph_sum(initial.square().sum(-1), batch).clamp_min(1e-8).sqrt()
                scale = (radius / norm.clamp_min(1e-12)).clamp_max(1.)
                candidate.copy_(initial + displacement * scale[batch.batch, None])
                candidate.copy_(torch.where(active[batch.batch, None], candidate, best))
                _, ce, errors = reconstruction(decoder, candidate, batch, truth)
                if not torch.isfinite(ce).all():
                    raise FloatingPointError('Non-finite refined reconstruction')
                improved = active & ((errors < best_errors) | ((errors == best_errors) & (ce < best_ce)))
                best.copy_(torch.where(improved[batch.batch, None], candidate, best))
                best_ce = torch.where(improved, ce, best_ce)
                best_errors = torch.where(improved, errors, best_errors)
    if not bool((best_errors <= before).all()):
        raise AssertionError('Refinement worsened the training target')
    displacement = relative_squared(best, initial, initial, batch).sqrt()
    return best.detach(), {
        'inner_steps': steps, 'graphs': batch.num_graphs,
        'errors_before': before.detach(), 'errors_after': best_errors.detach(),
        'accepted': displacement > 0, 'relative_displacement': displacement.detach(),
    }


def joint_loss(model, batch, cfg, *, split):
    if split != 'train':
        raise ValueError('Joint refinement loss only accepts training batches')
    posterior = model.encode(batch)  # one draw of the positional modulation
    z = posterior.mode()
    refined, stats = refine_training_latent(z, batch, model.decoder, cfg, split=split)
    direct, _, _ = reconstruction(model.decoder, z, batch)
    target_rec, _, _ = reconstruction(model.decoder, refined, batch)
    latent = relative_squared(z, refined, z.detach(), batch).mean()
    kl = posterior.kl().mean()
    loss = direct + cfg['latent_weight'] * latent + cfg['refined_rec_weight'] * target_rec + cfg['kl_weight'] * kl
    stats.update(loss=float(loss.detach()), direct_rec=float(direct.detach()),
                 refined_rec=float(target_rec.detach()), latent_loss=float(latent.detach()), kl=float(kl.detach()))
    return loss, stats


def summarize_stats(stats):
    return {**{k: stats[k] for k in ('inner_steps', 'graphs', 'loss', 'direct_rec', 'refined_rec', 'latent_loss', 'kl')},
            'errors_before': int(stats['errors_before'].sum()), 'errors_after': int(stats['errors_after'].sum()),
            'accepted_graphs': int(stats['accepted'].sum()),
            'mean_relative_displacement': float(stats['relative_displacement'].mean()),
            'max_relative_displacement': float(stats['relative_displacement'].max())}


@torch.no_grad()
def evaluate_feedforward(model, data, records, device, batch_size, seed=1501, *, zero=False, registry=None):
    """No optimizer/refinement. Optional exported z is exactly the evaluated code."""
    model.eval()
    overall = GraphMetrics()
    groups = {k: GraphMetrics() for k in ('nodes_lt100', 'nodes_100_149', 'nodes_150_179', 'nodes_ge180',
                                         'steps_1_25', 'steps_26_50', 'steps_51_75', 'steps_76_100')}
    archive = [] if registry is not None else None
    devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for start in range(0, len(data), batch_size):
            batch = Batch.from_data_list(data[start:start+batch_size]).to(device)
            z = model.encode(batch).mode()
            if zero:
                z = torch.zeros_like(z)
            edge, node, _, _ = model.decode(z, batch.batch, batch.q)
            true = targets(batch).cpu()
            pred, node_pred, node_true = edge.argmax(-1).cpu(), node.argmax(-1).cpu(), batch.x[:, 0].cpu()
            for j in range(batch.num_graphs):
                a, b = int(batch.ptr[j]), int(batch.ptr[j+1]); n = b-a
                values = pred[j, :n, :n], true[j, :n, :n], node_pred[a:b], node_true[a:b]
                overall.add(*values)
                size = 'nodes_lt100' if n < 100 else ('nodes_100_149' if n < 150 else ('nodes_150_179' if n < 180 else 'nodes_ge180'))
                t = records[start+j]['step']
                time = ('steps_1_25', 'steps_26_50', 'steps_51_75', 'steps_76_100')[min(3, (t-1)//25)]
                groups[size].add(*values); groups[time].add(*values)
                if archive is not None:
                    archive.append({'scene': records[start+j]['scene'], 'step': t,
                                    'z': z[a:b].cpu().clone(), 'q': batch.q[j].cpu().clone(),
                                    'registry': registry[start+j], 'refined': False})
    return {'overall': overall.result(), 'groups': {k: v.result() for k, v in groups.items()}}, archive
