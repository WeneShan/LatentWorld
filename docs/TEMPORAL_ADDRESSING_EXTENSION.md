# Temporal-Addressable Latent Memory Extension

Status: **deferred**. Promising direct result; the tested compressed model did not pass episodic retrieval. This extension is excluded from the current/latest mainline hard gates.

## Evidence and limits

Job `2997109` ran on one RTX 3090 for **3,762 seconds**. Its nonzero exit was the intended quality-gate stop at `bottleneck_observed_at`, not a runtime crash. The experiment used the same 64 controlled training episodes, 128×512 slots and 64-dimensional location reference features. These are training-distribution diagnostics, not real-SGM validation or a capacity/generalization result.

| Metric | Old-recipe direct probe | Repaired direct | Compressed 128×512 |
|---|---:|---:|---:|
| Current | 100% | 100% | 100% |
| Last seen known / unknown | 100% / 100% | 100% / 100% | 100% / 100% |
| Earlier known time | 68.29% | 100% | 60.98% |
| Latest known time | 95.15% | 100% | 94.17% |
| Seen object absent at requested time | 79.44% | 96.11% | 97.78% |
| Object never seen | 100% | 100% | 100% |
| Both conflicting time queries correct | 17.50% | 100% | 75% |

The repaired direct system shared a learned Fourier time encoder between observations and queries, supervised old/new time questions on the same memory, and used temporal paired ranking. It passed the complete original and 24-bijection ID-renaming checks. After training the compressed model, older-time retrieval did not pass. `changed` and Flow were not started.

This supports a useful diagnostic distinction: the tested direct path can retrieve the requested observed time, while this compressed model reliably retains current/latest facts but has weaker episodic retrieval. It does not establish that compression irreversibly destroyed the information, that 128 slots are insufficient, or that either time encoding or the paired loss alone caused the improvement. The two stages had different optimization histories. No longer-history or out-of-distribution claim is made.

## Archive

- Full independent copy, including all selected/latest checkpoints, optimizer/RNG states, logs, per-validation metrics, config, curriculum, source snapshot and provenance: [`runs/archive/temporal_addressing_20260930`](../runs/archive/temporal_addressing_20260930/).
- [`ARCHIVE_MANIFEST.json`](../runs/archive/temporal_addressing_20260930/ARCHIVE_MANIFEST.json) records SHA-256 and byte size for **227** files (including Slurm stdout/stderr and final accounting), totaling **758,944,995 bytes**.
- Original run remains intact: [`runs/temporal_20260930_163441_seed0`](../runs/temporal_20260930_163441_seed0/).
- Compact review package: [`results/2026-09-30_temporal_addressing_extension`](../results/2026-09-30_temporal_addressing_extension/).

The implementation remains in `temporal_model.py`, `temporal_data.py`, `temporal_metrics.py`, `temporal_pipeline.py`, with `configs/binding_temporal.json` and `scripts/run_temporal_diagnostic.slurm`. The archived source snapshot is the exact version used in the experiment. The original failed temporal gate is preserved, not relabeled as a pass.

## Mainline decision

Retain shared Fourier time encoding as a lightweight input mechanism. Set temporal-pair loss to zero. Train current location and last seen only; report `observed_at` and `observed_location_changed` as auxiliary diagnostics that cannot select checkpoints or block the current/latest quality gate.

The next stage is real SGM **100 train / 20 val** Teacher-only learning and validation. Toy success does not authorize Flow. Only complete real-trajectory current/latest validation can qualify a target memory; the Teacher-only job never launches Flow automatically. The inherited 8-hour round and 24-GPU-hour total budgets continue; the retired toy diagnostic ledger is retained separately.

Future work may study retaining temporally addressable facts under compression. No additional temporal slot allocation, hierarchical memory, episodic bank, larger capacity or historical reconstruction experiment is scheduled now.
