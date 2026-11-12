# LG-VAE: targeted reconstruction repair versus more data

Date: 2026-11-04. User requested these two experiments in parallel.

Previous reference: `runs/official_lg_vae_full_20261103_181600`, best update 38,000.
Validation seed 1501: whole-graph exact 33.45%, edge F1 98.0916%, dynamic edge
F1 97.8444%, TP 274353 / FP 9194 / FN 1481. The dominant remaining error is
false edges. This suggests a training intervention, not a proven implementation
bug. Neither intervention below is assumed to succeed before evaluation.

| Arm | Training scenes / snapshots | Method | Optimizer updates |
|---|---|---|---|
| A: repair | Original 100 / 10,000 | Original model + hard-edge auxiliary loss | 40,000 |
| B: data | 500 / 50,000 | Original model, original objective | 40,000 |

Both retain seed 41, batch 8, optimizer, LR schedule, latent dimension N×24,
original stochastic orbit modulation, checkpoint selection and 20 validation
scenes / 2,000 snapshots. Both start from random initialization. The second
arm changes only `train_scenes` in the old full-run config. Holding updates
fixed means 320,000 graph presentations: 32 epochs in A, 6.4 epochs in B.
This comparison isolates more data under a fixed update budget; it does not
claim B is trained for the same number of epochs.

## A: repair

Retain official all-pair edge cross-entropy, node cross-entropy, and KL.
For each graph, select its E hardest absent directed pairs (E is the number
of positive edges, capped by available absent pairs). Add

`0.25 × mean(positive-edge CE, hard-absent-pair CE)`, averaged over graphs.

For graphs lacking positives or negatives, average the available component;
an edge-free graph selects one hardest absent pair. Valid-pair masking excludes
padding and self edges. Positive supervision is retained to avoid improving
precision merely by erasing true edges. Record `hard_edge_ce` during training.

Decoding is unchanged: no truth-derived edge counts, top-k pruning, node-type
legality masks, or post-hoc validation threshold tuning. Verify both FP and FN,
as well as exact-graph accuracy, across all three existing evaluation seeds.
This is a local modification to LG-VAE's objective, not the untouched official
method. Setting its weight to zero follows the historical loss exactly; a test
checks identical loss and parameter gradients against the old formula.

## B: data expansion

Keep the first 100 training scenes and every validation file byte-identical.
Generate seeds 100–499 using the existing SGM simulator/policy/sensor pipeline
(100 steps, detection probability 0.75). Replay their public observations through
the same upstream SGM Agent graph updater used to extract the original targets.
Do not use full simulator truth as reconstruction targets.

Before expansion, regenerate training scene 0 and compare its public-tape hash
against the old pilot artifact. In a separate extractor process, replay the old
scene-0 tape and compare all 100 named topology snapshots with the old targets.
Stop on either mismatch. The separate processes preserve the historical
generator/extractor checkout distinction. Reserve split seeds from manifest
metadata; no test trajectory is opened. Final provenance includes source-code
hashes, public-tape hashes, original-file hashes and split counts.

## Execution and evaluation boundary

Each arm has its own result folder, checkpoint, protocol, logs and data audit.
Reuse the idle verified GPU allocation for A and submit B as a separate one-GPU
Slurm job, with dataset generation followed automatically by training. Existing
unrelated jobs remain untouched. Confirm startup; no ongoing polling requested.

Both evaluate graph topology, relation labels and node types only. Named node
registry and magnetic charge q remain decoder side information. This is still
variable-size N×24 graph compression, not fixed-capacity world memory, and does
not reconstruct all SGM historical attributes. Neither job launches Flow.

Entries: `scripts/run_lg_vae_repair100.sh`, `scripts/run_lg_vae_data500.slurm`.
Configs: `configs/lg_vae_sgm_hard_edges.json`, `configs/lg_vae_sgm_500.json`.
Execution paths and job IDs are recorded in `runs/lgvae_parallel_*/launch.json`.
