"""Train the two exact Q6 MRF controls and time exact enumeration versus frozen Flow."""
from pathlib import Path
import hashlib
import time

import numpy as np
import torch

import b2_blind_training as blind
from latentworld.b2_exact_mrf_and_q12 import ExactPairwiseMRF, StreamingEnumeration, state_digits, state_ids
from latentworld.blind_routine_flow import public_batch_blind
from latentworld.common import digest
from latentworld.complex_flow import sample_pairs_k

MRF_METHODS = ('exact_mrf_ungated', 'exact_mrf_selective')


def _public_inputs(ref, cfg, node_cache, device):
    prefix, t = ref
    public = public_batch_blind([ref], cfg['steps'])
    features = blind._node_features(Path(node_cache), prefix)
    return tuple(x.to(device) for x in (features['objects'][t:t+1], features['furniture'][t:t+1],
                 public['seq_events'], public['seq_valid'], public['support']))


def _condition(model, inputs, query):
    return model.condition(model.encode(*inputs), query)


@torch.no_grad()
def sample_forecast(model, ref, query, cfg, node_cache, device, seed, count=1024):
    """Exact Q6 probabilities and i.i.d. categorical samples. All returned arrays are on CPU."""
    model.eval()
    query = torch.as_tensor(query, device=device, dtype=torch.long).reshape(1, -1)
    if query.shape != (1,6) or count < 1:
        raise ValueError('Q6 forecasting expects six objects and a positive number of draws')
    pot = _condition(model, _public_inputs(ref, cfg, node_cache, device), query)
    logp = model(pot).log_softmax(-1)[0]
    seed_value = int(blind._stream(seed, ref, 910).integers(2**63 - 1))
    generator = torch.Generator(device=device).manual_seed(seed_value)
    ids = torch.multinomial(logp.exp(), count, replacement=True, generator=generator)
    slots = state_digits(ids, 6, model.k)
    return dict(logp=logp.cpu().numpy(), slots=slots.cpu().numpy(),
                unary=pot.unary[0].cpu().numpy(), pair=pot.pair[0].cpu().numpy(), gate=pot.gate[0].cpu().numpy())


@torch.no_grad()
def _exact_brier(model, refs, cfg, node_cache, device):
    model.eval()
    values = []
    for start in range(0, len(refs), cfg['batch_size']):
        chunk = refs[start:start+cfg['batch_size']]
        truth = torch.from_numpy(np.stack([blind._answer(ref) for ref in chunk])).to(device)
        pot = blind._condition(model, chunk, cfg, node_cache, device)
        logits = model(pot).double()
        prob = logits.softmax(-1)
        true_p = prob.gather(1, state_ids(truth, model.k)[:, None]).flatten()
        values.extend((1 + prob.square().sum(-1) - 2 * true_p).tolist())
    return float(np.mean(values))


def _state_digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode('utf8') + b'\x00')
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _fit_one(method, cfg, train, val, run, device, seed, train_cache, val_cache, protocol_id):
    # The fixed seed and common constructor (including its initialization order)
    # give the two variants bit-identical shared parameters before their first update.
    torch.manual_seed(seed)
    model = ExactPairwiseMRF(cfg['width'], cfg['steps'], k=cfg['candidates_per_object'],
                             selective=(method == 'exact_mrf_selective')).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    key = digest(dict(protocol_id=protocol_id, seed=seed, method=method,
                      config={k:cfg[k] for k in ('updates','width','steps','batch_size','validate_every',
                                                 'lr','candidates_per_object','evaluation_samples')},
                      train=[str(Path(f).resolve()) for f in train],
                      val=[(str(Path(f).resolve()), int(t)) for f,t in val],
                      caches=[str(Path(path).resolve()) for path in (train_cache, val_cache)]))
    path = Path(run) / 'checkpoints' / method / str(seed) / 'last.pt'
    start, history, best, smoothing = 0, [], None, None
    if path.exists():
        record = torch.load(path, map_location='cpu', weights_only=True)
        if record['protocol'] != key:
            raise ValueError(f'Incompatible MRF checkpoint at {path}')
        start, best, history, smoothing = (record['step'], record['best_model'], record['validation'],
                                           record.get('smoothing'))
        if smoothing is not None and record.get('smoothing_id') != digest([key, _state_digest(best), smoothing]):
            raise ValueError(f'Cached smoothing does not match selected MRF weights at {path}')
        model.load_state_dict(record['model'])
        optimizer.load_state_dict(record['optimizer'])
        torch.set_rng_state(record['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(record['cuda_rng'], device)
    for step in range(start+1, cfg['updates']+1):
        model.train()
        refs = blind._training_refs(train, cfg, seed, step)
        pot = blind._condition(model, refs, cfg, train_cache, device)
        truth = torch.from_numpy(np.stack([blind._answer(r) for r in refs])).to(device)
        loss = model.objective(pot, truth)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite MRF loss for {method}/{seed}/{step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % cfg['validate_every'] and step != cfg['updates']:
            continue
        brier = _exact_brier(model, val, cfg, val_cache, device)
        if not np.isfinite(brier):
            raise FloatingPointError('Nonfinite exact validation Brier')
        if not history or brier < min(h['val_joint_brier'] for h in history):
            best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(dict(step=step, val_joint_brier=brier))
        record = dict(protocol=key, step=step, best_model=best, model=model.state_dict(), validation=history,
                      optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        blind._save_checkpoint(path, record)
        print(f'{method} seed={seed} step={step} exact validation Brier={brier:.6f}', flush=True)
    model.load_state_dict(best)
    model.eval()
    if smoothing is None:
        def predictions():
            for ref in val:
                prefix, t = ref
                q = blind.public_house(prefix)['queries'][t]
                prediction = sample_forecast(model, ref, q, cfg, val_cache, device, seed, cfg['evaluation_samples'])
                yield ref, prediction['slots'], {}
        smoothing = blind.lock_smoothing(predictions(), cfg)
        # The model entry must remain the LAST weights even if the loaded model is
        # now the selected snapshot. Reload the saved record to avoid state_dict aliases.
        record = torch.load(path, map_location='cpu', weights_only=True)
        record['smoothing'] = smoothing
        record['smoothing_id'] = digest([key, _state_digest(best), smoothing])
        blind._save_checkpoint(path, record)
    selected = min(history, key=lambda h:h['val_joint_brier'])
    return model, smoothing, dict(method=method, seed=seed, selected=selected['step'],
                                  val_joint_brier=selected['val_joint_brier'], validation=history,
                                  best_model_sha256=_state_digest(best),
                                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def train_mrfs(cfg, train_files, val_refs, run, device, *, node_cache, protocol_id, train_node_cache=None, seeds=None):
    """Fresh, step-matched MRF fits; exact validation selection and per-method/seed smoothing."""
    blind._check_split(train_files, 'train')
    blind._check_split([f for f,_ in val_refs], 'val')
    if not protocol_id or min(cfg[k] for k in ('updates','batch_size','validate_every','width')) < 1:
        raise ValueError('A bound training protocol and positive training sizes are required')
    if cfg['candidates_per_object'] != 4 or cfg['evaluation_samples'] < 2:
        raise ValueError('B2 MRF training requires K=4 and at least two evaluation draws')
    device = torch.device(device)
    trains = node_cache if train_node_cache is None else train_node_cache
    models, locks, fits = {}, {}, {}
    for seed in cfg['seeds'] if seeds is None else seeds:
        models[seed], locks[seed], fits[seed] = {}, {}, {}
        for method in MRF_METHODS:
            models[seed][method], locks[seed][method], fits[seed][method] = _fit_one(
                method, cfg, train_files, val_refs, run, device, seed, trains, node_cache, protocol_id)
    return models, locks, fits


def _measure(fn, device, warmups, repeats):
    for _ in range(warmups):
        fn()
    timings, peaks, increments = [], [], []
    for _ in range(repeats):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            initial = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        fn()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            peaks.append(int(peak))
            increments.append(int(peak-initial))
        timings.append((time.perf_counter()-start) * 1e3)
    return dict(median_ms=float(np.median(timings)), samples_ms=timings,
                peak_cuda_allocated_bytes=max(peaks, default=None),
                peak_cuda_extra_bytes=max(increments, default=None))


@torch.inference_mode()
def profile_scaling(model, flow_model, ref, queries, cfg, node_cache, device, seed, *,
                    smoke=False, chunk_size=65536, warmups=1, repeats=3):
    """Warm, synchronized single-query timings with public inputs already on device."""
    if ref[0].parent.parent.name != 'val' or warmups < 1 or repeats < 1 or chunk_size < 1:
        raise ValueError('Scaling requires a validation ref, warmups, repeats and positive chunk size')
    if set(queries) != {4,6,8,10,12}:
        raise ValueError('Expected Q=4,6,8,10,12 from the same public validation layout')
    device = torch.device(device)
    model.eval()
    flow_model.eval()
    inputs = _public_inputs(ref, cfg, node_cache, device)
    records = []
    for q in sorted(queries):
        query = torch.as_tensor(queries[q], device=device, dtype=torch.long).reshape(1, -1)
        if query.numel() != q or query.unique().numel() != q:
            raise ValueError('Invalid public scaling query')
        gen = torch.Generator(device=device).manual_seed(seed)
        def construct():
            return _condition(model, inputs, query)
        def flow_sample():
            return sample_pairs_k(flow_model, _condition(flow_model, inputs, query), 1024, 'flow', generator=gen)
        row = dict(q=q, states=4**q, query=query[0].tolist(),
                   potential_construction=_measure(construct, device, warmups, repeats),
                   flow_1024_end_to_end=_measure(flow_sample, device, warmups, repeats))
        if smoke and q > 6:
            row.update(streaming_log_z=None, exact_1024_end_to_end=None,
                       censor_reason='CPU smoke omits exhaustive enumeration for Q > 6')
        else:
            pot = construct()
            def normalize():
                return StreamingEnumeration(pot, chunk_size=chunk_size).log_z()
            def exact_sample():
                stream = StreamingEnumeration(construct(), chunk_size=chunk_size)
                return stream.sample(1024, generator=gen).cpu().numpy()
            row['streaming_log_z'] = _measure(normalize, device, warmups, repeats)
            del pot
            row['exact_1024_end_to_end'] = _measure(exact_sample, device, warmups, repeats)
        records.append(row)
    return dict(device=str(device), batch_size=1, samples=1024, chunk_size=chunk_size, warmups=warmups,
                repeats=repeats, state_order='least-significant object first',
                measured_scope='cached public tensors on device; end-to-end includes context encoding and CPU draws',
                records=records)
