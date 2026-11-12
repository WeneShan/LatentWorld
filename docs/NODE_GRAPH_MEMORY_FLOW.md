# Node-indexed SGM memory and conditional Flow

This revision replaces the collapsed global slot-pooling compressor with a
node-indexed directed graph autoencoder. The target is the **actual memory of
SGMAgent**, including retained historical edges; neither simulator ground truth
nor NEP location accuracy defines reconstruction correctness.

## Literature and scope

The main reference is [LG-Flow / LG-VAE](https://arxiv.org/abs/2601.13780): learn
node latents, validate graph reconstruction, freeze the autoencoder, then train
flow matching. This implementation is an adaptation, not the paper's official
code or a reproduction of its reported results. It uses public identity codes
and directed message passing rather than spectral coordinates, and adds SGM
history attributes and observation-conditioned recursive transitions. No KL
regularization is applied in this first reconstruction-focused version.

The representation is N × 64, with four directed message-passing layers of width
256. It is **not fixed total capacity or entity-unbound**. A public identity
registry stores names/types and grows from observations; its membership is side
information, not a learned node-presence prediction. All relationships and
statistics are decoded from the latent. Report registry bytes alongside latent
bytes. JSON graph bytes are a descriptive storage reference, not evidence of a
compression advantage over an optimized sparse binary graph format.

## Data contract

Reuse 100 train / 20 val scenes under dataset/latentworld/sgm_agent_graph_memory_v1.
No test reads. Audit every snapshot against a registry constructed only from the
public initial layout and the observation prefix, using SGMAgent's description
merging behavior. An identity dictionary containing future nodes is forbidden.
Initial node/edge statistics follow SGMAgent.transition_to_new_scene. The first
transition consumes observation 1; subsequent transitions include the upstream
one-tick step before receiving the next observation. The initial graph is
encoded using only the public layout, not a full simulator state.

Upstream SGM statistics are preserved, including its constant fields and update
quirks. Signed log1p/expm1 preserve counters, ages and the -1 sentinel; None has
an independently decoded validity flag. No 10/100 clipping. Constant fields are
reported but cannot satisfy historical-information gates. Node/edge identities
and edge direction remain explicit in the data contract; multiple relations
between the same endpoints are supported.

## Interfaces and training

- GraphLatentState: public registry + [N,64] tensor.
- NodeGraphTeacher.encode_graph: complete Agent graph -> latent.
- NodeGraphDecoder.decode_graph: latent and public identities only -> typed
  adjacency logits and node attributes. Edge-attribute queries receive only
  latent rows and relation types, never target values or raw observations.
- NodeGraphFlow.update: previous latent + current observation + elapsed ticks.
  New identities get aligned zero old-state vectors and a birth marker. Each
  observation fact remains a separate event token, including the inspected
  location for empty observations.

Teacher loss covers all positives and the exhaustive type-compatible candidate
universe. It averages positive/negative BCE within static/dynamic relation groups,
adds same-source same-relation ranking (0.5), masked attribute loss (1), and
binding-swap topology/paired supervision (0.5). Synthetic binding swaps never
supervise historical attributes or enter the Flow cache.

Default AdamW: LR 2e-4, decay 1e-4, gradient clip 1, four graphs accumulated per
update. Eight real graphs first: at most 2,000 updates, 99% dynamic F1 and paired
both-correct required. A fresh full Teacher then gets at most 10,000 updates.
Final validation enumerates all 2,000 validation snapshots. Gates: each static
and dynamic precision/recall >=95%; paired both-correct >=95%; nonconstant count
and age MAE <=1 and p95 <=2 raw units; probability MAE <=.02; nonconstant boolean
and validity accuracy >=99%; at least one variable time and count field supported;
normal-zero dynamic F1 gap >=20pp; permutation logit error <=1e-4; five identity
renamings on the first 32 validation snapshots must each lose <=2pp F1. Foreign
memory is aligned by public identity, with overlap coverage reported. Graph exact
match, field support and storage totals are also reported.

## Automatic Flow progression

The Teacher gate binds the checkpoint SHA-256 and complete protocol fingerprint.
Only the new schema is accepted. Cached real trajectory targets include the
public initial state and use frozen train-only mean/std normalization.

Flow uses width 256, four Transformer layers, eight heads, logit-normal time,
standard Gaussian noise, a linear interpolation path, velocity MSE and 0.1*t²
frozen-decoder reconstruction loss. No self-conditioning in either training or
sampling. Sampling uses 16-step Heun, with a constant-velocity integration test.
Unbatched variable-length scenes avoid padding altogether; future batching must
supply masks rather than treating padding as nodes.

1. Train one-step Flow for 10,000 effective updates.
2. Require dynamic F1 >=90%, Teacher gap <=5pp, variable time/count MAE <=2,
   probability MAE <=.04, variable boolean accuracy >=95%, validity >=99%.
3. Train recursive Flow for 5,000 updates, four steps for the first half and eight
   for the second. Conditions are sampled Student states, detached between steps;
   gradients are not backpropagated through the ODE solver.
4. Evaluate horizons 1/4/16/100. Short chunks start from Teacher state and are
   explicitly labeled; 100-step trajectories start from the public initial layout.

Flow models the compressed procedural-memory update. Sampling diversity is not
claimed to be calibrated uncertainty about hidden simulator truth.

## Execution and artifacts

Entrypoint: scripts/train_node_graph_pipeline.py.
Config: configs/sgm_node_graph_pipeline.json.
Batch script: scripts/run_node_graph_pipeline.slurm (one GPU, four CPU, 48 GiB,
24h). GPU work is submitted through Slurm; existing interactive work is untouched.

Each run uses runs/node_graph_pipeline_JOBID, refuses overwrite, writes protocol,
dataset audit, preflight/teacher/flow gates, per-stage training JSONL/checkpoints,
Teacher and Flow weights, cache manifest, and rollout validation. Gates fail with
nonzero exits and block subsequent stages. --resume requires matching data/code/
config fingerprints and restores optimizer and RNG state. SIGUSR1/TERM requests
checkpointing at the next update boundary; exit 75 denotes interruption, not a
quality-gate failure. No automatic repeated submissions or continuous polling.
