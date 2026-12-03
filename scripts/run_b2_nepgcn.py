"""Upgrade 1 Part B: Official SGM NEP-GCN baseline on Benchmark 2 (192 train / 48 val / 192 test, 3 seeds, 9 metrics)."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from latentworld.common import SGM, read_json, write_json
from latentworld.complex_data import answer, evaluations, households, private_house, public_batch, public_house, role_history_k, targets, training_refs
from latentworld.complex_metrics import encode_config, sample_independent_marginals, valid_linked_modes
from latentworld.complex_routines import FAMILIES_V2
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt, save_pt
from collect_joint_benchmark import nep_records
from train_joint_nep import calibrate, probabilities


def _build_one_nep(task):
    rec_path_str, out_path_str, steps = task
    out_path = Path(out_path_str)
    if out_path.exists():
        return 'cached'
    from memsearch.dataset import make_featurizers
    from latentworld import sgm_worker as w
    nf, ef = make_featurizers(w.config().model, False, steps)
    rows = torch.load(rec_path_str, map_location='cpu')
    neps = []
    for row in rows:
        nrow = nep_records([row], nf, ef)[0]
        edge_lookup = {tuple(key): n for n, key in enumerate(nrow['edge_index'].T.tolist())}
        qi = nrow.pop('query_index')
        index = torch.tensor([[edge_lookup[tuple(pair)] for pair in obj] for obj in qi.tolist()], dtype=torch.int16)
        nrow.pop('query_features')
        neps.append(
            dict(
                x=nrow['x'].to(torch.float16),
                edge_index=nrow['edge_index'].to(torch.int16),
                edge_attr=nrow['edge_attr'].to(torch.float16),
                query_rows=index,
            )
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.pt.tmp')
    torch.save(neps, tmp)
    tmp.replace(out_path)
    return 'built'


def ensure_nep_cache(dataset, cfg, cache_dir):
    tasks = []
    for split in ('train', 'val', 'test'):
        for f in households(dataset, split, cfg):
            hid = f.parent.name
            out = cache_dir / split / f'{hid}.nep.pt'
            if not out.exists():
                tasks.append((str(f.with_suffix('.records.pt')), str(out), cfg['steps']))
    if not tasks:
        print('NEP cache complete (all 432 houses).', flush=True)
        return
    print(f'Building NEP graph cache for {len(tasks)} houses...', flush=True)
    workers = min(4, len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, _ in enumerate(ex.map(_build_one_nep, tasks), 1):
            if idx % 50 == 0 or idx == len(tasks):
                print(f'  cached {idx}/{len(tasks)} NEP graphs', flush=True)


def make_nep_loader(cache_dir):
    @lru_cache(maxsize=256)
    def load_nep(split, hid):
        return torch.load(cache_dir / split / f'{hid}.nep.pt', map_location='cpu')
    return load_nep


def build_batch(refs, cfg, load_nep, device):
    pub = public_batch(refs, cfg['history'])
    evidence = role_history_k(pub['history'])  # [B, N, K, 4*H]
    graphs, indices, features = [], [], []
    offset = 0
    for i, (f, t) in enumerate(refs):
        split = f.parent.parent.name
        hid = f.parent.name
        item = load_nep(split, hid)[t]
        x = item['x'].float()
        edge_index = item['edge_index'].long()
        graph_edges = item['edge_attr'].float()
        rows = item['query_rows'].long().gather(1, pub['support'][i])  # [N, K]
        extra = graph_edges.new_zeros((len(graph_edges), evidence.shape[-1] + 1))
        extra[rows, :-1] = evidence[i]
        extra[rows, -1] = pub['reset'][i]
        attr = torch.cat((graph_edges[:, :-5], extra, graph_edges[:, -5:]), -1)
        selected = rows[pub['query'][i]]  # [Q, K]
        indices.append(edge_index.T[selected] + offset)
        features.append(attr[selected])
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=attr))
        offset += len(x)
    return Batch.from_data_list(graphs).to(device), torch.cat(indices).to(device), torch.cat(features).to(device)


@torch.no_grad()
def forecast_nepgcn(model, refs, cfg, load_nep, device):
    model.eval()
    q = cfg['group_size']
    k = cfg['candidates_per_object']
    out = []
    for i in range(0, len(refs), 8):
        chunk = refs[i:i + 8]
        prob = model(*build_batch(chunk, cfg, load_nep, device)).reshape(len(chunk), q, k)
        out.append(prob.cpu())
    return torch.cat(out)


def probs_from_raw(raw, cal):
    return probabilities(raw, cal)


def score_nepgcn(raw, refs, cal, cfg, seed, count, method='nep_gcn'):
    k = cfg['candidates_per_object']
    probs = probs_from_raw(raw, cal).numpy()
    rows = []
    for (f, t), p in zip(refs, probs):
        hid = int(f.parent.name)
        truth = answer(f, t)
        fam = private_house(f)['family']
        rst = bool(public_house(f)['reset'][t])
        draws = sample_independent_marginals(p, count, np.random.default_rng([seed, hid, t, 191]))
        tie_rng = np.random.default_rng([seed, hid, t, 555])
        m = score_extended(draws, truth, k=k, hit_k=k, tie_rng=tie_rng)
        if fam == 'linked':
            num_states = k ** draws.shape[1]
            counts = np.bincount(encode_config(draws, k=k), minlength=num_states)
            modes = valid_linked_modes(f, t, k=k)
            best = counts == counts.max()
            m['mode_mass'] = float(counts[modes].sum() / count)
            m['valid_plan'] = float(best[modes].sum() / best.sum())
        rows.append(dict(house=hid, step=int(t + 1), seed=int(seed), method=method, family=fam, reset=rst, **m))
    return rows


def fit_and_eval_nepgcn(run, dataset, cfg, cache_dir, device):
    from memsearch.models import make_model
    from omegaconf import OmegaConf

    load_nep = make_nep_loader(cache_dir)
    train_files = households(dataset, 'train', cfg)
    val_files = households(dataset, 'val', cfg)
    test_files = households(dataset, 'test', cfg)
    val_refs = evaluations(val_files, cfg)
    test_refs = evaluations(test_files, cfg)
    val_rows = [{'y': torch.tensor(answer(f, t), dtype=torch.long)} for f, t in val_refs]

    ex_f = val_files[0]
    example = load_nep('val', ex_f.parent.name)[0]
    node_width = example['x'].shape[1]
    edge_width = example['edge_attr'].shape[1] + 4 * cfg['history'] + 1
    model_cfg = OmegaConf.load(SGM / 'configs/model/gcn.yaml').model

    q = cfg['group_size']
    k = cfg['candidates_per_object']
    nep_lr = 0.0002

    all_test_rows = []
    for seed in cfg['seeds']:
        torch.manual_seed(seed)
        folder = run / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / 'nep_gcn.pt'
        fit_meta = folder / 'nep_gcn_fit.json'
        resume = folder / 'nep_gcn_last.pt'

        model = make_model(
            model_cfg,
            SimpleNamespace(get_feature_size=lambda: node_width),
            SimpleNamespace(get_feature_size=lambda: edge_width),
        ).to(device)

        if not fit_meta.exists():
            opt = torch.optim.Adam(model.parameters(), lr=nep_lr)
            start, best = 0, float('inf')
            if resume.exists():
                ck = load_pt(resume)
                model.load_state_dict(ck['model'])
                opt.load_state_dict(ck['optimizer'])
                torch.set_rng_state(ck['cpu'])
                torch.cuda.set_rng_state(ck['gpu'])
                start, best = ck['step'], ck['best']
            for step in range(start + 1, cfg['updates'] + 1):
                model.train()
                chunk = training_refs(train_files, cfg, seed, step)
                prob = model(*build_batch(chunk, cfg, load_nep, device)).reshape(len(chunk), q, k)
                y, soft = targets(chunk, cfg['redraw'], device)
                logits = torch.logit(prob.clamp(1e-6, 1.0 - 1e-6))
                kl = F.kl_div(logits.log_softmax(-1), soft, reduction='none').sum(-1).mean()
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) + cfg['distill_weight'] * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if torch.isfinite(loss) and torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                    opt.step()
                if step == 1 or step % 500 == 0:
                    print(f'seed={seed} nep_gcn step={step} loss={float(loss.detach()):.4f}', flush=True)
                if step % cfg['validate_every'] and step != cfg['updates']:
                    continue
                raw = forecast_nepgcn(model, val_refs, cfg, load_nep, device)
                cal = calibrate(raw, val_rows)
                scores = score_nepgcn(raw, val_refs, cal, cfg, seed, cfg['selection_samples'])
                metric = float(np.mean([r['joint_brier'] for r in scores]))
                if metric < best:
                    best = metric
                    save_pt(dest, dict(model=model.state_dict(), cal=cal, step=step, val_joint_brier=best))
                save_pt(
                    resume,
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        step=step,
                        best=best,
                        cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),
                    ),
                )
                print(f'seed={seed} nep_gcn val@{step} joint_brier={metric:.4f} (best={best:.4f})', flush=True)
            ck = load_pt(dest)
            write_json(fit_meta, dict(selected=ck['step'], val_joint_brier=ck['val_joint_brier'], cal=ck['cal']))

        test_out = folder / 'nep_gcn_test_ext.json.gz'
        if not test_out.exists():
            ck = load_pt(dest)
            model.load_state_dict(ck['model'])
            raw_test = forecast_nepgcn(model, test_refs, cfg, load_nep, device)
            res = score_nepgcn(raw_test, test_refs, ck['cal'], cfg, seed, cfg['evaluation_samples'])
            write_json(test_out, res)
            print(f'[done] seed={seed} nep_gcn test: Brier={np.mean([r["joint_brier"] for r in res]):.4f}, FA={np.mean([r["found_all"] for r in res]):.2%}', flush=True)
        all_test_rows.extend(read_json(test_out))

    # Write concise NEP-GCN Benchmark 2 test summary table.
    lines = [
        '# Benchmark 2 Test Set: Official SGM NEP-GCN Baseline (192 Unseen Houses · 3 Seeds)',
        '',
        '| Cell | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            sub = [r for r in all_test_rows if r['family'] == fam and r['reset'] == rst]
            ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub])
            lines.append(
                f'| {fam}_{dec} | {np.mean([r["found_all"] for r in sub]):.2%} | {np.mean([r["progress"] for r in sub]):.2%} '
                f'| {np.mean([r["avg_checks"] for r in sub]):.2f} | {np.mean([r["mrr"] for r in sub]):.4f} '
                f'| {np.mean([r["ndcg"] for r in sub]):.4f} | {np.mean([r["hit_at_m"] for r in sub]):.2%} '
                f'| {np.mean([r["joint_brier"] for r in sub]):.4f} | {np.mean([r["joint_nll"] for r in sub]):.4f} | {ece:.4f} |'
            )
    ord_sub = [r for r in all_test_rows if not r['reset']]
    lines.append(
        f'| **ALL 6-CELL** | **{np.mean([r["found_all"] for r in all_test_rows]):.2%}** | {np.mean([r["progress"] for r in all_test_rows]):.2%} '
        f'| {np.mean([r["avg_checks"] for r in all_test_rows]):.2f} | {np.mean([r["mrr"] for r in all_test_rows]):.4f} '
        f'| {np.mean([r["ndcg"] for r in all_test_rows]):.4f} | {np.mean([r["hit_at_m"] for r in all_test_rows]):.2%} '
        f'| **{np.mean([r["joint_brier"] for r in all_test_rows]):.4f}** | {np.mean([r["joint_nll"] for r in all_test_rows]):.4f} | — |'
    )
    out_md = run / 'upgrade1_nepgcn_b2_test.md'
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v2-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Must run inside an allocated GPU job')
    cfg = read_json(args.v2_run / 'protocol.json')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')

    cache_dir = args.run / 'nep_cache'
    ensure_nep_cache(args.dataset, cfg, cache_dir)
    fit_and_eval_nepgcn(args.run, args.dataset, cfg, cache_dir, device)


if __name__ == '__main__':
    main()
