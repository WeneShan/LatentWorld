# Reproducing SGM graph reconstruction

## Environment and source

Use Python >=3.10 in an isolated environment. The recorded experiments used
torch 2.3.1, torch-geometric 2.6.1 and loguru 0.7.3. Install a torch build appropriate
for your GPU/CUDA installation before installing the remaining dependencies.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-lg-vae.txt
.venv/bin/python -m pip install -e .
```

The project-local `.deps/lg_vae` path is optional; it was used to add PyG/loguru
without replacing the original environment. It is not included in GitHub.
The old `requirements-lock.txt` is a historical cluster snapshot, including an
absolute editable-install path; it is not the portable installation entry point.

The official LG-Flow model and transform sources are vendored with an MIT license.
`vendor/lg_flow/PROVENANCE.json` records the upstream commit and actual file hashes,
including two torch-2.3 compatibility changes in the decoder. A fresh clone does
not require a nested `.git` repository. The runner verifies the provenance hashes;
an original nested checkout is also supported. This publication change only
changes source verification, not encoder/decoder computation or the objective.

## Data boundary and collection

The original SGM generator checkout is expected at `../reproduce/SGM`, with the
worker Python configured in `latentworld.common`. Archived launch manifests record
the generator, extractor, seed, detection probability and input paths.
For the expansion runs the original pilot trajectories and 100-scene Agent graph
snapshots were reused; these are prerequisites, not files shipped in this repo.

```bash
# Use the SGM-compatible worker environment from latentworld.common.
SGM_PYTHON=/path/to/sgm-compatible/python
"$SGM_PYTHON" scripts/expand_sgm_graph_training.py collect \
  --source /path/to/trajectories/pilot_v1 \
  --base-artifacts /path/to/sgm_agent_graph_memory_v1 \
  --output /path/to/new_500_scene_dataset --total-train 500
"$SGM_PYTHON" scripts/expand_sgm_graph_training.py extract \
  --source /path/to/trajectories/pilot_v1 \
  --base-artifacts /path/to/sgm_agent_graph_memory_v1 \
  --output /path/to/new_500_scene_dataset --total-train 500
```

Collection and extraction use separate processes to preserve the historical
generator/Agent-updater checkout distinction. Expansion audits source hashes,
replays scene 0, and preserves the original validation set. Each training scene
contributes 100 Agent-memory graph snapshots. Targets do not come from the hidden
full simulator state. The original artifacts are identified by local paths and
hashes in the archived protocols; the repository alone cannot restore those files.

## Training and validation

GPU workloads on XJTLU must run inside a verified Slurm allocation. The checked-in
`.slurm` wrappers contain the original project/account paths; adapt them to your
own authorized resources. No training is started by opening the repository.

```bash
# Inside an allocated GPU job, with enough runtime plus a >=30-minute buffer.
.venv/bin/python scripts/train_official_lg_vae.py \
  --config configs/lg_vae_sgm_1000.json \
  --artifacts /path/to/1000_scene_agent_graphs \
  --output runs/lg_vae_1000_NEW --max-seconds 18000
```

Configs for tiny, 100, hard-edge 100, 500 and 1,000 scenes are under `configs/lg_vae*`.
The 80k continuation uses `--extend-from` and `lg_vae_sgm_1000_80k.json`; it restores
the final 40k optimizer/sampler state while retaining the earlier best checkpoint.
See the archived `budget_extension` protocol for exact source paths and hashes.

For the two latent-refinement runs, the completed 80k source directory must contain
its original protocol, results, status, best checkpoint and prepared cache. Both
experiments initialize from that directory's **best**, not its final model.

```bash
.venv/bin/python scripts/train_lg_vae_refinement.py \
  --source runs/lg_vae_1000_80k_COMPLETED \
  --config configs/lg_vae_encoder_refinement.json \
  --output runs/lg_vae_encoder_only_NEW --max-seconds 9000
```

Use `configs/lg_vae_joint_refinement.json` to reproduce the joint-training variant.
The encoder-only config differs solely by `train_decoder: false`. Do not change the
dataset or source checkpoint for this comparison. `--resume` requires the same
code/config/data fingerprint; historical source snapshots are archived where
available for exact recovery. Running the publication version produces a new
protocol hash even though the model math is unchanged.

Validation and exported latent reconstructions use one encoder/decoder pass.
Training-only latent targets never use validation/test supervision. Separately,
`diagnose_lg_vae_decoder.py` includes an explicitly marked oracle optimization on
80 validation graphs; it is a capacity diagnostic and exports no optimized latent
targets. All these entry points stop without launching Flow.

## Checks and result archive

```bash
PYTHONPATH=src:.deps/lg_vae .venv/bin/python -m pytest -q \
  tests/test_official_lg_vae.py tests/test_official_lg_vae_full.py \
  tests/test_lg_vae_parallel_arms.py tests/test_lg_vae_budget_extension.py \
  tests/test_lg_vae_diagnostic.py tests/test_lg_vae_refinement.py \
  tests/test_lg_vae_publication.py

# Requires the historical local runs; does not load weights or datasets.
python scripts/archive_lg_vae_results.py --output results/NEW_ARCHIVE
.venv/bin/python scripts/plot_lg_vae_archive.py --archive results/NEW_ARCHIVE
```

For each experiment, compare `results.json` (selected checkpoint) with
`latest_metrics.json` (last update). `checkpoint_update: 0` in a refinement run
means the unchanged initialization won checkpoint selection. Three evaluation
seeds repeat inference noise, not training. Graph reconstruction scores do not
measure full memory attributes, byte compression, online belief updating, or SGM
location-prediction performance.
