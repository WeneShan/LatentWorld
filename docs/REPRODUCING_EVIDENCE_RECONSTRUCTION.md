# Reproducing relation-evidence reconstruction

This is the Bayesian **save/reload/reconstruct** experiment, not an online Flow run.
See the [result archive](../results/2026-11-15_bayesian_evidence_reconstruction/README.md)
for checkpoint selection, metric definitions, failed probes and the interrupted run.

## Dependencies and prerequisites

Use the environment and vendored LG-VAE source described in
[graph reconstruction setup](REPRODUCING_GRAPH_RECONSTRUCTION.md). The new modules
use the existing PyTorch/PyG requirements; they do not import the official BA, TGN
or RKN packages. Their separately licensed excerpts are only used in CPU mechanism probes.

Required local artifacts, **not included in GitHub**, are:

1. The SGM-compatible worker environment and original generator assets, including the
   local sentence model. Collection uses `vendor/sgm`; Agent replay imports the
   sibling `../reproduce/SGM` checkout. Their source hashes and launch environment
   are recorded in the archive; do not silently substitute a different updater.
2. The frozen 500-scene topology run directory containing `protocol.json` and `best.pt`.
   Checkpoint SHA-256:
   `f1307b7ead62198a70c1ca3904630f7619f856d566c768a964f9a21a001cab01`.
3. Existing 20-scene evidence data and baseline run reports for an exact comparison.
   `--baseline` requires `protocol.json`, `data_audit.json`, `reconstruction.json`.
   The small reports are archived; checkpoints and original datasets remain local.

The `.sh` wrappers retain the original cluster paths. For portability call the
Python entry points with explicit paths as below. GPU training must execute inside
an authorized allocation, not on a login node.

## Collection and replay

The historical environment variables and commands are in
`results/2026-11-15_bayesian_evidence_reconstruction/execution/lg_evidence20/collect.sh`.
Adapt these paths to your installation before running. In that configured environment:

```bash
SGM_PYTHON=/path/to/sgm-compatible/python
"$SGM_PYTHON" scripts/collect_relation_evidence.py collect \
  --output /path/to/evidence20_NEW --train 20 --val 5 --steps 40
"$SGM_PYTHON" scripts/collect_relation_evidence.py extract \
  --output /path/to/evidence20_NEW

# Inherit all old training/validation files; only collect 180 new train scenes.
"$SGM_PYTHON" scripts/collect_relation_evidence.py collect \
  --extend-from /path/to/evidence20_NEW --output /path/to/evidence200_NEW \
  --train 200 --val 5 --steps 40
"$SGM_PYTHON" scripts/collect_relation_evidence.py extract \
  --output /path/to/evidence200_NEW
```

Seeds are 700000–700199 for expanded train and 710000–710004 for val. Each step
inspects one location with detection probability 1, rather than seeing the whole
world. `manifest.json` and `replay_audit.json` record provenance. Existing collection
directories are protected from overwrite. Do not use test trajectories.

## Reconstruction training

```bash
export PYTHONPATH=src:.deps/lg_vae
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 20 scenes, matched to the original evidence-codec reports.
.venv/bin/python scripts/train_bayesian_evidence.py \
  --dataset /path/to/evidence20 --source /path/to/frozen_topology_run \
  --baseline /path/to/original_evidence_run \
  --config configs/lg_bayesian_evidence.json \
  --output runs/bayesian20_NEW --max-seconds 3600

# 200 scenes; same validation, old train files retained, 40k effective updates.
.venv/bin/python scripts/train_bayesian_evidence.py \
  --dataset /path/to/evidence200 --source /path/to/frozen_topology_run \
  --baseline /path/to/bayesian20_run --comparison-mode scaling \
  --config configs/lg_bayesian_evidence_200.json \
  --output runs/bayesian200_NEW --max-seconds 3600
```

Scaling checks model-source hashes, frozen checkpoint, loss/optimizer/tolerances,
unchanged validation and inherited train files. Dataset and budget intentionally
increase together; this is not a data-only ablation. Snapshot preprocessing uses
deterministic encoder means and disables modulation. Neither command starts Flow.

The original `train_lg_evidence_flow.py` is preserved for historical reproducibility:
it **does** run the bounded Flow diagnostic even when its codec gate fails. Do not
use that entry point for the reconstruction-only commands above.

## Resume and effective updates

Add `--resume-checkpoint /path/to/interrupted_run/codec_last.pt` to the same training
command and choose a **new output directory**. Model, Adam state, sampler sequence,
effective-update count and previous best checkpoint are recovered. The original
source protocol, audit and best checkpoint must remain next to the last checkpoint.
The resume contract rejects changed data/model/config/optimizer conditions.

Empty-evidence batches skip backward and optimizer and do not spend an effective
update. Both attempted batches and actual updates are logged. Old checkpoints
without RNG state replay their original seeded draw sequence; new checkpoints
store sampler and Torch RNG states. The completed historical run resumed from
13,500 and finished with 40,001 draws, one skip and 40,000 effective updates.

## Extending the completed budget from 40k to 80k

Use `configs/lg_bayesian_evidence_200_80k.json`,
`--comparison-mode budget_extension`, and the completed 40k run as `--baseline`.
Set `--resume-checkpoint` to that run's **codec_last.pt**, not its best checkpoint,
and choose a new output directory. This continues 40,000 additional effective
updates with the same 200 train / 5 val scenes, batch size, constant 2e-4 LR and
500-step validation interval. Adam state and sampler RNG continue unchanged;
the old best at update 39,500 remains eligible for checkpoint selection.

Only `ae_updates` may change. Model/evidence/evaluation sources, input hashes,
loss and tolerances must match. Ordinary resume still rejects a changed budget.
The extension writes its provenance to `protocol.json:budget_extension` and
continues to stop without launching Flow. If the new budget produces no better
validation score, the carried checkpoint remains best; report that explicitly.

## Verification and reporting

```bash
env PYTHONPATH=src:.deps/lg_vae PYTHONNOUSERSITE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q \
  tests/test_bayesian_resume.py tests/test_bayesian_scaling.py \
  tests/test_bayesian_evidence.py tests/test_relation_evidence.py
```

The current revision passed 28 tests. Training exports `latents_only.pt`, reloads it
and decodes without encoder/raw graph inputs; `reconstruction.json` records this
check and the frozen base equality. `comparison.json` contains dataset/recipe checks.
`decoded_examples.json` shows graph and attribute predictions. `codec_best.pt` is
selected by validation log-MAE/status error, not by the last update or test results.

For the archived run, 91.83% relation-attribute tolerance does not mean 91.83% exact
memories: whole-memory accuracy is 29.5%. The 1/10 count probe still fails, so the
codec gate is false. Stored `q` is available for reconstruction; the Bayesian result
does not establish prediction of `q`, recursive updates, or calibrated uncertainty.
