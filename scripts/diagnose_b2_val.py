"""Zero-retrain Diagnostics 2 & 3 on Benchmark 2 validation set (48 houses, 3 seeds):
- Diagnostic 2: NLL decomposition on linked redraw: -log q(S) + -log q(y|S), zero-hit floor rate, min-mode mass.
- Diagnostic 3: Sampling order comparison (random vs confidence-guided lowest conditional entropy) on locked checkpoints.
"""
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, evaluations, households, private_house, public_house
from latentworld.complex_flow import ComplexEdgeGatedPairForecaster, pair_objects_k, sample_order_k, sample_pairs_k, unpack_pairs_k
from latentworld.complex_metrics import encode_config, valid_linked_modes
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt
from run_complex_benchmark import condition_batch


@torch.no_grad()
def sample_pairs_confidence_guided(model, condition, samples, method, *, generator=None):
    """Confidence-guided unmasking: at each step reveal the masked pair with lowest conditional entropy."""
    k = model.k
    mask_pair = k * k
    n, q = condition[0].shape[:2]
    tokens = q // 2
    device = condition[0].device
    chunks = []
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        expanded = tuple(v.repeat_interleave(size, dim=0) for v in condition)
        order = sample_order_k(expanded, generator)
        paired = pair_objects_k(expanded, order)
        b = len(order)
        x = torch.full((b, tokens), mask_pair, device=device, dtype=torch.long)
        rows = torch.arange(b, device=device)
        # Keep continuous ascending jump times for flow, deterministic i/tokens for ar.
        times = torch.rand(b, tokens, device=device, generator=generator).sort(-1).values
        for step_i in range(tokens):
            t = times[:, step_i] if method == 'flow' else times.new_full((b,), step_i / tokens)
            logits = model(paired, x, t)  # [b, tokens, k*k]
            probs = logits.softmax(-1)
            log_p = logits.log_softmax(-1)
            ent = -(probs * log_p).sum(-1)  # [b, tokens]
            ent = ent.masked_fill(x != mask_pair, 1e9)
            chosen = ent.argmin(dim=-1)
            p_chosen = probs[rows, chosen]
            x[rows, chosen] = torch.multinomial(p_chosen, 1, generator=generator)[:, 0]
        alts = unpack_pairs_k(x, k)
        restored = torch.empty_like(alts).scatter_(1, order, alts).reshape(n, size, q).cpu()
        chunks.append(restored)
    return torch.cat(chunks, dim=1).numpy()


def main():
    run = Path('/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/complex_routines_v2_20261201')
    dataset = Path('/gpfs/work/cpt/haoranzheng23/dataset/complex_routines_v2_20261201')
    cfg = read_json(run / 'protocol.json')
    files = households(dataset, 'val', cfg)
    refs = evaluations(files, cfg)
    k = cfg['candidates_per_object']
    n_samples = cfg['evaluation_samples']
    num_states = k ** cfg['group_size']
    device = torch.device('cuda:0')

    out_lines = ['# Benchmark 2 Zero-Retrain Diagnostics (48 Validation Households, 3 Seeds)', '']

    for method, alg in (('gated_pair_flow', 'flow'), ('gated_pair_ar', 'ar')):
        model = ComplexEdgeGatedPairForecaster(cfg['width'], cfg['history'], k=k).to(device)
        by_mode = {'random': defaultdict(list), 'conf_guided': defaultdict(list)}
        nll_decomp = {'random': [], 'conf_guided': []}

        for seed in cfg['seeds']:
            model.load_state_dict(load_pt(run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            for mode_name, smp_fn in (('random', sample_pairs_k), ('conf_guided', sample_pairs_confidence_guided)):
                with torch.no_grad(), torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(seed + 90001)
                    for i in range(0, len(refs), 8):
                        chunk = refs[i:i + 8]
                        cond = condition_batch(model, chunk, cfg, run, device)
                        draws = smp_fn(model, cond, n_samples, alg)
                        for (f, t), x in zip(chunk, draws):
                            hid = int(f.parent.name)
                            truth = answer(f, t)
                            fam = private_house(f)['family']
                            rst = bool(public_house(f)['reset'][t])
                            tie_rng = np.random.default_rng([seed, hid, t, 555])
                            m = score_extended(x, truth, k=k, hit_k=k, tie_rng=tie_rng)
                            by_mode[mode_name][(fam, rst)].append(m)

                            if fam == 'linked' and rst:
                                counts = np.bincount(encode_config(x, k=k), minlength=num_states)
                                true_idx = int(encode_config(truth, k=k))
                                modes = valid_linked_modes(f, t, k=k)
                                # Exact smoothed decomposition: p(c) = (counts[c] + 1/4096) / (N + 1)
                                p_smooth = (counts + 1.0 / num_states) / (n_samples + 1.0)
                                q_S = float(p_smooth[modes].sum())
                                q_y = float(p_smooth[true_idx])
                                q_y_given_S = q_y / q_S
                                mode_probs = counts[modes] / n_samples
                                nll_decomp[mode_name].append(dict(
                                    nll=-math.log(q_y),
                                    leak_nll=-math.log(q_S),
                                    within_S_nll=-math.log(q_y_given_S),
                                    zero_hit=float(counts[true_idx] == 0),
                                    valid_mass=float(mode_probs.sum()),
                                    min_mode_mass=float(mode_probs.min()),
                                    max_mode_mass=float(mode_probs.max()),
                                    modes_covered=float((counts[modes] > 0).sum()),
                                ))

        out_lines.append(f'## {method}')
        out_lines.append('')
        out_lines.append('### Diagnostic 2: Linked Redraw NLL Decomposition (`-log q(y) = -log q(S) + -log q(y|S)`)')
        out_lines.append('| Order | Total NLL | Illegal Leak `-log q(S)` | Within-S `-log q(y|S)` | Zero-Hit Rate | Valid Mass | Min-Mode Mass | Max-Mode Mass | Modes Covered (/4) |')
        out_lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for mode_name in ('random', 'conf_guided'):
            rows = nll_decomp[mode_name]
            avg = lambda key: float(np.mean([r[key] for r in rows]))
            out_lines.append(
                f'| {mode_name} | {avg("nll"):.4f} | {avg("leak_nll"):.4f} | {avg("within_S_nll"):.4f} '
                f'| {avg("zero_hit"):.2%} | {avg("valid_mass"):.2%} | {avg("min_mode_mass"):.2%} '
                f'| {avg("max_mode_mass"):.2%} | {avg("modes_covered"):.2f} |'
            )
        out_lines.append('')
        out_lines.append('### Diagnostic 3: Sampling Order Comparison (Random vs Confidence-Guided)')
        out_lines.append('| Cell | Order | Found-All ↑ | Avg Checks ↓ | MRR ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |')
        out_lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for fam in ('linked', 'mixed', 'independent'):
            for rst in (True, False):
                dec = 'redraw' if rst else 'ordinary'
                for mode_name in ('random', 'conf_guided'):
                    sub = by_mode[mode_name][(fam, rst)]
                    avg = lambda key: float(np.mean([r[key] for r in sub]))
                    ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub])
                    out_lines.append(
                        f'| {fam}_{dec} | {mode_name} | {avg("found_all"):.2%} | {avg("avg_checks"):.2f} '
                        f'| {avg("mrr"):.4f} | {avg("hit_at_m"):.2%} | {avg("joint_brier"):.4f} '
                        f'| {avg("joint_nll"):.4f} | {ece:.4f} |'
                    )
        out_lines.append('')

    dest = Path('/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/complex_routines_v2_20261201/val_diagnostics_step1.md')
    dest.write_text('\n'.join(out_lines) + '\n')
    print('Wrote', dest, flush=True)


if __name__ == '__main__':
    main()
