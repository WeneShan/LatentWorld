# Real SGM current/latest Teacher

The active question is whether a task-supervised 128×512 latent target supports current world-state prediction on real SGM trajectories. The temporal extension is [archived and deferred](TEMPORAL_ADDRESSING_EXTENSION.md).

## Representation and supervision

`StateHistoryTeacher` reuses the repaired shared-time encoder, fact encoder, memory-only Reader and compressed checkpoint. It additionally serializes **public static room/furniture layout** into input records; this supplies candidate semantics even before the first observation. Layout is evidence, not persistent explicit object/edge memory. All trainable parameter shapes match the archived compressed model.

For prefix `p`, the writer consumes static layout and `steps[:p]` observations. Its current-location query targets `labels.steps[p]` before observation `steps[p]` becomes available. At the final prefix, no fictitious next-step state label is added. Simulator world truth and object IDs never enter the writer or Reader input. Last-seen targets come only from observed history; missing detections do not assert absence from the world.

Training uses current-state BCE plus positive/negative ranking and a last-seen auxiliary loss with weight 0.5. Known/unknown last-seen examples are sampled when legally available; known sampling includes previously observed movers. Whole-prefix random location-ID bijections consistently remap public layout, observations, candidates and targets. Arbitrary-time reconstruction and temporal paired ranking are disabled.

A temporal failure does not erase the archived current/latest capability: initialization writes a separately named `warm_start_capability.json`. It preserves the original temporal gate as failed and does not grant a real-world or Flow qualification to the toy checkpoint.

## Selection and complete validation

Use all 100 train scenes and all 20 validation scenes. Training cycles over all 10,100 prefixes, with a 20,200-update cap (two complete prefix passes if the time limit permits). Every 1,000 updates evaluates a fixed prefix subset across all 20 validation scenes. Checkpoint selection uses provisional current/latest gate, current accuracy, then NDCG. Auxiliary temporal metrics never enter this key.

The selected checkpoint is finally evaluated on every prefix: **2,000 current-location queries**, plus observation-derived history queries. Test trajectories are not opened. The job reports actual completed updates/prefix coverage; a walltime-limited run is not presented as two completed epochs.

The hard gate requires:

- Current accuracy at least 20%, and at least 5 percentage points above random expectation and each of two simple diagnostics: a train-fitted object/furniture-category prior, and latest observed location falling back to that prior.
- A positive lower bound of the scene-bootstrap 95% interval for NDCG improvement over each diagnostic and over zero/swapped memories.
- Current accuracy on the true moved-object subset above its category-prior accuracy. This subset uses simulator object IDs **only in the evaluator**, requiring an identified matching object to change location between truth snapshots.
- Last-seen known and unknown accuracy at least 80%, with nonempty strata.
- Memory-sensitive centered logits and invariant memory-row permutation; zero-memory scores must be constant across candidates.
- Candidate-order consistency at least 99%, location-ID renaming consistency at least 95%, and no more than 2 percentage points of renamed accuracy loss, **separately for current_location and last_seen**. Candidate-order logit differences must be below 1e-4 for each task. Aggregate scores cannot qualify a failing task. Real houses use four fixed random bijections per sampled prefix, not the infeasible factorial enumeration of all furniture references.
- At least 95% correctness for latest observations whose description's observed location set changed, and paired latest-fact counterfactuals. The former is an observation-derived description-level subset, distinct from the true moved-object subset above. The counterfactuals alter the queried description's latest observation while preserving other co-observed objects and all timestamps. Their targets are last-seen observation facts, not invented simulator-current truth.

These checks are diagnostics within the main method, not extra trained methods or a new SGM comparison. `observed_at` and `changed` remain visible in result files but cannot block the mainline.

## Running and budgets

```bash
source scripts/activate.sh
python -m latentworld.state_pipeline initialize --run runs/state_teacher_NEW_seed0 \
  --config configs/state_teacher.json \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --parent-run runs/temporal_20260930_163441_seed0
sbatch scripts/run_state_teacher.slurm --run runs/state_teacher_NEW_seed0
```

Verify live cluster associations/resources first. The script requests one GPU, one CPU and 64 GB host memory for at most 5 hours, with a 50-minute completion buffer. It inherits the existing 8-hour round and 24-GPU-hour ledger, including job `2997109`'s 3,762 seconds. The temporal/toy diagnostic budget is retired with its charges preserved; it is not reset.

GPU preflight validates hashes for all train/val trajectories and backpropagates through the longest full history in each split. Evidence truncation, future observations, altered manifests and frozen-encoder gradients fail the run. Each stage saves matching latest weights/optimizer/RNG and a separate selected checkpoint. Interrupted evaluation is repeated before more updates, and incomplete final evaluation cannot authorize Flow.

For a source repair, use the interrupted mainline run as `--parent-run`. Its job time remains charged to the same round; initialization verifies and reuses the recorded controlled warm checkpoint without treating interrupted real-data training as a qualified target. Previously retired temporal costs remain in the ledger.

The pipeline contains only `preflight` and `teacher`; it does not train Student, cache Flow targets, run rollout, export an online model or rerun SGM. A passed complete gate sets the selected checkpoint's `current_latest` target eligibility for a subsequent explicitly run Flow stage. Existing temporal and historical pipelines keep their original gates and results.
