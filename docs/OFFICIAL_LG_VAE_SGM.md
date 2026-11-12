# Official LG-VAE: SGM graph reconstruction test

Source: <https://github.com/asiraudin/LG-Flow>, MIT license, pinned to
`89cb0e06eaf23ecede639a4f21bfc1001142ded9` in `vendor/lg_flow`.
This test uses the author's `EncodermLPE`, directed GINE, Gaussian posterior,
`DecoderDirected`, magnetic Laplacian transform, and orbit modulation. It does
not use the earlier custom `NodeGraphTeacher` as a substitute for LG-VAE.

## Question and scope

Can the official LG-VAE reconstruct the directed, typed graph held by the SGM
Agent? This is **not** location prediction against hidden simulator state.
Initial training uses exactly the previous preflight's 8 graphs: the first
eligible snapshot in the second half of each of the first 8 train trajectories,
using `make_swap(seed=41)` only to select snapshots, not as training augmentation.
One analogous snapshot from each of 20 validation scenes is reported separately.
No test files are loaded. Tiny memorization and held-out reconstruction are
distinct results; neither should be described as the full 100/20 benchmark.

Targets are directed edges, relation labels, and node types. History counters,
probabilities and descriptions are not reconstruction targets in this first
official-method test. A successful result alone cannot authorize Flow training
for the complete graph-memory task. The runner has no Flow launch path.

## Fidelity and adaptations

- Base configuration is `tputile_ae_train.yaml`: 64 magnetic eigenvectors, 12
  directed GINE layers of width 256, per-node latent width 24, DeepSet width 24,
  modulation 0.05, KL weight 1e-6, AdamW LR 2e-4 / betas (0.9, 0.95), 100-step
  warmup and cosine decay to 1e-5 over 40,000 updates.
- Trial limits: batch 8, 8,000 updates, FP32, one CPU thread. These differ from
  the paper's TPU training budget and are recorded in the run protocol. Three
  consecutive perfect train evaluations permit early stopping. Held-out scores
  do not select checkpoints in this memorization test.
- Input node features are categorical node type only. Relation classes use
  one-hot vectors for the encoder; targets are class 0 (no edge), then relation
  index + 1. Self loops and multiple edges on the same ordered pair are rejected,
  not silently dropped. Node names are **not** neural input features.
- Edge loss is the official all-valid-pairs categorical CE, plus node CE and KL.
  No balanced BCE, type legality mask, pointer residual, or extra binding loss.
- Official decoder axis ordering is preserved. Targets use the same
  `to_dense_adj` convention as upstream training; adapter tests verify direction.
- Two compatibility changes in the vendor decoder: add its missing
  `torch.nn.functional as F` import, and resolve `nn.RMSNorm` lazily in the unused
  undirected RMSNorm option so the directed model runs under installed torch 2.3.1.
  Neither changes directed model math. Upstream specifies torch 2.4.
- Only the official model/transforms are imported. Our runner avoids upstream's
  automatic train/val/**test** loading and optional external logging/dependencies.
- Upstream orbit modulation is stochastic even in evaluation. Report three
  explicit evaluation seeds with posterior mean, rather than one lucky score.

## What is stored and decoded

The representation is `N × 24`, **not fixed-capacity**. Decoding uses that latent,
node count/batch membership, and one graph-level magnetic charge `q` produced by
the encoder preprocessing. `q` is transmitted side information and is recorded.
The public node-name registry restores row names; its bytes are reported too.
Neither adjacency nor spectral features are passed to the decoder. No claim of
net byte compression is made: for a sparse graph, this latent may be larger than
an edge list. A future Flow model must address how to generate/condition on `q`.

`latents_only.pt` contains only latent, `q`, and registry. The runner reloads it
and reconstructs graphs without access to encoder inputs, then writes
`reconstructed_graphs.json`. Ground truth is used only by the metric computation.

## Evaluation

Primary: entire labeled graph exactly reconstructed (all valid directed edge
labels **and** node types). Also report static/dynamic/overall edge micro F1,
precision/recall, node accuracy, and all-pair accuracy. Wrong relation types count
as both FP and FN; invalid edge types/directions are not hidden by a legality
mask. Zero-latent evaluation tests dependence, retaining the same registry/q.
The tiny gate requires >=95% exact graphs and >=99% dynamic F1 for all three
evaluation seeds; with 8 graphs this requires all 8 to be exact. History
reconstruction remains explicitly unverified even if this gate passes.

## Environment and execution

Install the two missing packages separately, without changing the shared venv:

```bash
.venv/bin/python -m pip install --target .deps/lg_vae --no-deps torch-geometric==2.6.1 loguru==0.7.3
PYTHONPATH=.deps/lg_vae:src .venv/bin/python -m pytest -q tests/test_official_lg_vae.py
```

Inside a verified Slurm GPU allocation, with adequate remaining time:

```bash
bash scripts/run_official_lg_vae.sh --output runs/official_lg_vae_UNIQUE --max-seconds 7200
```

Keep a >=30 minute allocation buffer. `--max-seconds` saves an interruption
checkpoint; `--resume` requires identical config, source and data fingerprints.
Outputs: `protocol.json`, `data_audit.json`, `progress.jsonl`, `checkpoint.pt`,
`best.pt`, `latest_metrics.json`, `results.json`, `latents_only.pt`, and decoded
graphs. `status.json` distinguishes completed from interrupted. No automatic
polling or follow-on Flow jobs.

## Expanded training, 2026-11-03

`configs/lg_vae_sgm_full.json` expands the experiment to all 100 snapshots in each
of 100 training scenes (10,000 graphs) and 20 disjoint validation scenes (2,000
graphs). The split directories are kept separate; no test files are loaded. All
time points, including early prefixes and graphs without swappable object pairs,
are included. The original 8-graph configuration remains available.

The official model, 24-dimensional per-node latent, categorical reconstruction
loss, KL weight, AdamW settings and 40,000-step LR schedule are unchanged. This
run starts from the same random seed, rather than warm-starting the tiny model.
It trains for 40,000 updates at batch size 8: 320,000 graph presentations, or 32
epochs over the expanded train split. An epoch sampler visits every snapshot
once before reshuffling; its state is checkpointed for exact continuation.

Snapshots with exactly identical ordered node types, directed edges and relation
labels share only their cached spectral preprocessing. Every snapshot retains its
sampling weight, scene/time provenance and registry. Cache keys include all
encoder input tensors; caches are separate for train and validation. The audit
reports both snapshot counts and unique encoder input counts. This task still
does not supervise varying history attributes when topology remains unchanged.

Every 2,000 updates, evaluate all 2,000 validation graphs and a fixed, evenly
time-spaced 1,000-graph training probe (10 per train scene). Select `best.pt` by
validation whole-graph accuracy, breaking ties with validation edge F1. The final
report evaluates **all 10,000 train / 2,000 val graphs** with three evaluation
seeds, performs zero-latent checks, and exports/reloads the latent archive for
every snapshot. Reloaded reconstruction metrics also cover every snapshot.
`reconstructed_graphs.json` contains only 20 evenly spaced examples per split;
this bounds JSON size if a failed model predicts dense graphs. The selected
indices are recorded in `results.json`. Decoded graphs and latents carry scene
and step identifiers. No early stopping
is enabled in the full configuration; `checkpoint.pt` also retains the final
optimizer and sampler for continuation.

Run in a verified GPU allocation with sufficient time:

```bash
bash scripts/run_official_lg_vae.sh \
  --config configs/lg_vae_sgm_full.json \
  --output runs/official_lg_vae_full_UNIQUE --max-seconds 14400
```

The full-data result uses `reconstruction_passed` for the validation graph gate.
It remains a reconstruction experiment: no Flow training is started, and history
attribute retention is still unverified.
