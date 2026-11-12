# Privileged-State Flow Belief World Model v4

The v4 mainline treats the persistent world state as four latent particles,
each with shape `128 x 512`.  A particle is a sample of a fixed latent
coordinate system; the four samples are aggregated only after structured
decoding.  The decoder is a readout and supervision boundary, not another
memory.

The implementation intentionally has two different training-time objects:
`PrivilegedStateTeacher.encode_full` creates the target coordinate system from
the simulator's complete `world`, while `BeliefWorld` is the deployable model
that receives only public layout and observations.  The Teacher is never
serialized into Flow or rollout artifacts.

## Boundaries

`PrivilegedStateTeacher` receives simulator `labels[*].world` only while
training the full-state target.  It ignores `object_id` and uses public
description/category/relation/location fields.  `WorldStateDecoder` accepts
only a latent tensor and a typed `Query`; it cannot receive raw observations,
history records, or simulator truth.

`belief_data.py` enforces this boundary at the file interface.  The public
loader opens only `*.public.json.gz`; the privileged loader is used by Stage A
and validation to open the sidecar labels.  Accumulated SGM graphs are rejected
by the v4 loader.  Public observations are validated for time, reliability,
record fields, and candidate references before they are converted into
structured records.

The decoder is a structured candidate readout, not a language decoder.  A
query supplies the object description, time, and candidate references; a
shared reference encoder is used for both the latent readout and candidates.
The classifier has no raw-history or query-only shortcut.  At inference, the
four particle probabilities are averaged after decoding, so averaging latent
slots is never used as a world-state operation.

The deployment API is:

```text
bank = initialize(public_context)
prior = predict(bank, public_context)       # read-only
probabilities = read(prior, query)
posterior = update(prior, public_context, observation)
```

The primary benchmark therefore predicts before receiving the observation for
that time step.  The posterior state is used for the next transition.

## Training order

1. Train the full-state encoder and memory-only location decoder.  This must
   pass its validation gate before a Flow target is accepted.
2. Freeze the Teacher coordinates and train `INIT`, `PREDICT`, and `UPDATE`
   conditional flow objectives.
3. Switch from teacher-forced latent transitions to four-particle rollouts.
4. Run the fixed observation-tape comparison against the original SGM method.

## Privileged teacher ladder (P0--P3)

The first Stage-A result did not establish that `S_t -> Z*_t -> Decoder`
contains scene-specific facts.  The separate ladder in
`latentworld.privileged_ladder` is now the required diagnostic:

1. **P0** audits the deterministic world/query/candidate mapping without a
   model. Declared positives must match the sanitized simulator state and be
   present in the candidate list for every validation row.
2. **P1** sends structured privileged world facts directly to
   `DirectFullStateDecoder` (the default ladder setting excludes public layout
   records); it uses the exact same query/candidate scoring code as the latent
   decoder and has no 128x512 bottleneck.  P1 is a real neural readout: the
   query subject and each world-record subject are encoded by a shared subject
   channel and selected with cross-attention.  It never compares subject
   strings in Python or receives an oracle record index.  P1 uses a
   multi-positive listwise candidate loss so the large number of negative SGM
   locations cannot be solved by assigning every candidate a small BCE
   probability.  The listwise objective includes a small positive-vs-negative
   binding margin term, so a selected subject must rank its true location
   above every wrong candidate.  The record adapter also exposes trainable subject and
   identity-preserving location residuals initialized in the same coordinate
   system as the candidate encoder; these are input/readout bridges, not
   slot/object assignments.
3. **P2** loads the P1 decoder and freezes only its candidate pointer head
   (the shared location encoder, pointer projection, and offset). The latent
   read path remains trainable, so the 128x512 encoder can learn to emit a
   representation in the validated P1 candidate space without changing the
   candidate identity contract. Every object in a full state contributes a
   query during training by default (`queries_per_state=0`), preventing the
   bottleneck from dropping unqueried facts. This isolates compression from
   candidate remapping while avoiding a dead decoder path.
4. **P3** runs normal/zero/foreign-memory and paired-fact interventions on the
   P2 checkpoint. It is the memory-dependence gate before any Flow target is
   accepted.

Each ladder run writes `gate.json` and records `flow_started=false`; the ladder
never starts Flow itself. Use new output directories for every run:

```bash
python -m latentworld.privileged_ladder --stage p0 \
  --dataset "$LATENTWORLD_DATA_ROOT/trajectories/pilot_v1" \
  --config configs/belief_v4.json --output runs/privileged_p0

sbatch scripts/run_privileged_ladder.slurm --stage p1 --output runs/privileged_p1
sbatch scripts/run_privileged_ladder.slurm --stage p2 \
  --checkpoint runs/privileged_p1/p1_direct.pt --output runs/privileged_p2
sbatch scripts/run_privileged_ladder.slurm --stage p3 \
  --checkpoint runs/privileged_p2/p2_bottleneck.pt --output runs/privileged_p3
```

Stage B writes a provenance-bound `phase=flow` artifact and evaluates it on
the complete validation split before Stage C can start.  Stage C backpropagates
the structured answer loss and Teacher behavior KL through a short
differentiable rollout, then writes `phase=rollout`.  The numeric Flow/rollout
thresholds are explicit config fields; setting them to zero is a smoke gate,
not a claim of task quality.  The real quality comparison remains the held-out
SGM evaluation.

The Stage-A entry point is `python -m latentworld.belief_training` and its
3090 Slurm wrapper is `scripts/run_belief_teacher.slurm`.  The wrapper does
not start Flow automatically.  A failed `gate.json` cannot authorize a v4
student artifact.

The corrected privileged ladder is version 3.  P1/P2 artifacts from version 2
are intentionally incompatible because version 2 used an oracle subject
match in its direct reader; rerun P0/P1 before attempting the bottleneck gate.

After a passed `teacher.pt`, Stage B is launched with `--phase flow` or
`scripts/run_belief_flow.slurm`.  The command refuses a Teacher whose
`quality_gate.authorizes_flow` is false and writes a `phase=flow` artifact.
Stage C uses the same entry point with `--phase rollout --teacher TEACHER.pt
--flow FLOW/student.pt`; it differentiates through short four-particle
rollouts and writes a `phase=rollout` artifact.  Neither stage can authorize
test evaluation until its validation report is complete and its artifact hash
matches the recorded gate.

The production sequence is therefore:

```text
python -m latentworld.belief_training --phase teacher ...
python -m latentworld.belief_training --phase flow --teacher teacher.pt ...
python -m latentworld.belief_training --phase rollout --teacher teacher.pt \
    --flow flow/student.pt ...
python -m latentworld.belief_evaluation_cli --checkpoint rollout/student.pt \
    --split val ...
```

The Slurm wrappers use the verified `gordonboateng_fyp`/`1gpu` association on
`gpu3090`; they do not run CUDA work on a login node.  `test` remains locked in
the loader until the rollout artifact has passed its validation gate.
