#!/usr/bin/env python3
"""Plot archived metrics only; does not open datasets or checkpoints."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = json.loads((args.archive/'summary.json').read_text())
    curves = json.loads((args.archive/'learning_curves.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    scaling = ['official_lg_vae_full_20261103_181600', 'lg_vae_data500_20261104_180600',
               'lg_vae_data1000_20261110_112400']
    values = [next(r['val_exact'] * 100 for r in rows if r['run'] == run and
                   r['kind'] == 'selected_checkpoint' and str(r['evaluation_seed']) == '1501') for run in scaling]
    bars = axes[0].bar(['100 / 10k', '500 / 50k', '1,000 / 100k'], values, color='#4477aa')
    axes[0].bar_label(bars, fmt='%.2f%%', padding=3)
    axes[0].set(xlabel='Training scenes / graphs', ylabel='Validation exact graphs (%)',
                title='Same 40k update budget; selected checkpoint', ylim=(0, 65))
    for run, label, color in [
        ('lg_vae_joint_refinement_20261110_172507', 'Train encoder + decoder', '#cc6677'),
        ('lg_vae_encoder_refinement_20261111_000133', 'Freeze decoder; train encoder', '#228833')]:
        points = sorted([r for r in curves if r['run'] == run], key=lambda r: r['update'])
        axes[1].plot([0]+[r['update']/1000 for r in points],
                     [48.30]+[r['val_exact']*100 for r in points], '-o', ms=3, label=label, color=color)
    axes[1].axhline(48.30, color='gray', linestyle='--', label='Shared initialization: 48.30%')
    axes[1].set(xlabel='Additional updates (thousands)', ylabel='Validation exact graphs (%)',
                title='Latent-refinement training; 100k train graphs', ylim=(30, 55))
    axes[1].legend(fontsize=8, loc='lower left')
    fig.suptitle('SGM Agent graph reconstruction — 2,000 validation graphs, evaluation seed 1501', fontsize=11)
    for ax in axes:
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    out = args.archive/'figures'; out.mkdir(exist_ok=True)
    fig.savefig(out/'reconstruction.svg')
    fig.savefig(out/'reconstruction.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
