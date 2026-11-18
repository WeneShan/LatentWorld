# SGM evidence preservation and conditional discrete joint locations

This implementation follows `joint_location_prediction_idea.md`: continuous
memory is a condition, while the generated variables are furniture categories.
It does not train a continuous memory-update Flow or claim fixed graph capacity.

## Pipeline

1. Audit three steps of the existing SGM sampler/evolver and perfect local sensor.
2. Use the SGM sampler with four same-category supports, retain two sampled objects
   and their ancestors, then execute a controlled evolver through `Scene.move_object`.
   Each step stays with probability .8 or redraws positions with probability .2.
   Half the trajectories redraw one shared uniform location, half redraw independently.
   This is an explicit SGM extension, not the original benchmark dynamics.
3. Inspect one uniformly selected support per step. Replay original SGMAgent with
   no prior edges; append only publicly declared, unseen objects as isolated nodes.
4. Save private current-position labels separately. The exact 32-state HMM filter
   marginalizes the hidden regime; its output is evaluation-only, not a condition.
5. Re-test the old 80k codec, fitting only a co-observation readout on frozen latents.
   Equal-edge/different-co-inspection paired cases also test input identifiability.
6. Add co-inspection factors to the Bayesian node evidence aggregation. Remain at
   N x 48 dimensions (24 topology, 12 mean, 12 log precision). Unfreeze topology
   only if the original small-world structural reconstruction fails its gate.
7. After up to 20k effective updates, select the best validation checkpoint,
   reconstruct from serialized latents, run preservation gates, and stop on failure.
8. Only on a complete pass, freeze the codec and train an independent classifier
   and conditional discrete Flow, each for up to 10k updates.

The publicly declared object inventory is not a list extracted from the hidden
current state. It is fixed before evolution. Descriptions are unique in v1.
All examples are split by scene (64 train / 16 validation, 40 steps); no test is read.

## Co-observation contract

For each ordered object pair and public inspected location store four counts:
`[neither, only_B, only_A, both]`, age, and known/unknown. Counts sum to inspection
opportunities. Absence is local and requires perfect exhaustive inspection.
Duplicate event IDs do not increment counters. Decoder inputs are only latent,
public query indices, batch membership, and the legacy topology charge q.
The co decoder exchanges only-A/only-B under query reversal. No graph, counter,
or raw event buffer is a decoder input. q and registry storage are reported.

The 20 held-out probe pairs have identical single-edge summaries but co counts
separated by five, exceeding the ±1 tolerance overlap. A second 20-pair probe
requires correctly recovering both one and ten confirmations. Probe examples
are never optimizer samples. Tolerance does not mean lossless reconstruction.

Gates: dynamic F1 >= .99; whole graph >= .95; every edge/co count and age field
within ±1 >= .95; last state and known flag >= .99; paired probes >= .95;
serialization and permutation checks pass. Also require positive-count accuracy
>= .95, so empty counts cannot alone pass the gate. Count bins and whole-memory
accuracy are reported separately. Structural metadata and target query indices
are public; targets are used to score reconstruction, not as model features.

## Discrete Flow

Pinned Meta flow_matching revision: 11568d37f8d5a080e12aa7b5305d9c35ae07d136
(official CC-BY-NC license; installed as an external dependency).
Use MixtureDiscreteProbPath with linear scheduler, MASK source, official
MixturePathGeneralizedKL, and MixtureDiscreteEulerSolver (64 steps).
MASK is excluded from clean outputs. Revealed symbols are preserved by the
sampler. Time samples are uniform below 1-1e-4; no singular endpoint is trained.
Model: four layers, width128, four heads, query interaction plus memory attention.
Classifier uses the same latent information without a generated joint context.

Report marginal accuracy/NLL/Brier, all 16 configuration frequencies, TV from the
exact history-conditioned posterior, invalid mass, coverage, and normal/zero/
foreign interventions. Use 2048 samples per selected validation context and report
Monte Carlo error. The oracle sees full history; any gap can include compression
loss. No best-of-K metric or claims of automatically calibrated latent precision.

## Run

Install `requirements-joint-location.txt` with `--no-deps --target .deps/discrete_flow`
into the pinned model environment (already provides torch and numpy).
Use the verified Slurm allocation or an eligible single-GPU batch job:

```bash
/bin/bash scripts/run_joint_location.sh \
  --dataset /gpfs/work/cpt/haoranzheng23/dataset/joint_location_v1_RUN \
  --output /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/joint_location_v1_RUN \
  --max-seconds 14400
```

Existing output directories are rejected. A failed gate ends successfully with
`stopped_at_preservation_gate`, not a falsely successful Flow run. Unexpected
errors produce `failure.json`; Slurm completion alone is not model success.
Outputs: dataset audit/manifest, protocol, baseline, progress, codec checkpoints,
preservation report, and (only after pass) latent archive and joint-model reports.
