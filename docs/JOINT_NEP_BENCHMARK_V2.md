# SGM-derived joint location benchmark v2

This is a controlled extension of SGM, not the unmodified published benchmark.
Its question is whether a continuous evidence memory and joint discrete Flow
improve correlated configuration prediction and budgeted multi-object search
relative to a freshly trained SGM NEP-HEAT.

## Frozen protocol

- 100 training / 20 validation / 20 final-test households; disjoint simulator seeds.
- SGM samples semantics and house layout. Two sampled rooms, four furniture per
  room, four publicly declared target objects; approximately 16 graph nodes.
- 60 world steps per household. At each step two distinct uniformly chosen
  furniture are inspected exhaustively. World motion pauses inside that window.
  Each local observation and graph-memory update uses the existing SGM pipeline.
- Predict X_(t+1) from observations O_(1:t), before either inspection at t+1.
  Both methods have exactly the same tape, inventory, candidates and query set.
- Four balanced families: independent redraws; all objects together; two groups
  with independently chosen positions; two groups at corresponding positions in
  different rooms. Object pairings are hidden and sampled per household.
- 20% chance of a joint redraw per step; otherwise positions persist. Each
  structured redraw has 15% independent exceptions. All families have EXACTLY
  uniform one-object stationary marginals. Shared redraw timing is present even
  in the independent-position control; it is not fully independent dynamics.
- The correspondence of furniture across rooms is public layout metadata.
  Hidden family, pairing and actual positions never enter learned conditions.
- All 4096 configurations and eight possible household hypotheses support an
  exact offline Bayesian filter. It integrates the unknown hypothesis and uses
  full observation history. It is an evaluation reference, never a teacher.

## Two compared systems

**SGM + NEP-HEAT:** pinned official `memsearch.models.HEAT`, official node/edge
featurizers, graph update from SGMAgent, original candidate Transformer/sigmoid
head and BCE. Adapter supplies all declared object/candidate query edges and
12 public reference coordinates. Missing candidates have the correct uniform
prior; actual observed edge probabilities/counters are preserved. No private
`currently_true` field is included in the feature vectors. This is a documented
task adaptation of NEP, not a claim of unchanged published-benchmark numbers.

**LatentWorld + DFM:** LG-VAE topology plus Bayesian evidence, N x 48 continuous
memory. Same-window four-outcome counts for (object A, location A, object B,
location B) preserve evidence about cross-location association. These counts
use only two actually inspected locations; no uninspected absence is invented.
The encoder and attribute decoder are retrained on train households. A memory
preservation gate on validation must pass before any DFM training. The frozen
latent plus the SAME 12 public reference coordinates conditions the official
MASK-source discrete flow-matching implementation. Flow emits four categorical
positions jointly. It does not update memory: SGM evidence is still accumulated
programmatically and re-encoded. Node count is variable; N x 48 is not a fixed
global capacity. Public registry and legacy spectral q remain metadata.

Both use three seeds, up to 10,000 prediction optimizer updates with 16 graphs
per update, validation checks every 500 updates, and validation early stopping.
NEP uses its own learning rate and validation-selected marginal calibration;
DFM uses its official generalized-KL path loss. Parameter counts, codec costs
and update counts must be reported separately; this is not compute-matched.
No checkpoint or hyperparameter is chosen from the final test split.

## Metrics and interpretation

- Standard single-object accuracy, Brier score, and marginal NLL remain visible.
- The primary joint distribution score is joint Brier, with an unbiased
  iid-sample estimator for DFM and exact probabilities for NEP-product. Joint
  total variation against the exact forecast over 4096 configurations is an
  auxiliary diagnostic. 1024 DFM draws (64 steps) give sparse empirical masses:
  report equally sampled NEP-product TV and an oracle sampling floor alongside
  it. Do not rank the methods solely using raw empirical TV. Also report top-1
  exact configuration accuracy; its DFM mode is itself sample-estimated.
- NEP provides marginal scores. For joint metrics its validation-calibrated
  marginals are multiplied: label this **NEP-product**, not an original NEP joint
  prediction. NEP can still exploit other objects through its graph network.
- Budgeted set search: enumerate the same subsets of 2, 3, or 4 furniture; each
  method selects the subset maximizing its predicted probability of finding all
  four targets. Report actual success, exact posterior expected success, and
  regret to the same oracle. This is one nonadaptive inspection set with the
  world frozen during execution, not an adaptive navigation benchmark.
- Report every family and the balanced aggregate, not just favorable cases.
  Household-cluster bootstrap retains all times and training seeds together.
- Same raw observations do not imply identical memory summaries: our co-evidence
  and continuous codec differ from native SGM memory. Any gain is initially an
  end-to-end system gain; it cannot all be attributed to Flow alone.

## Execution and stopping

`scripts/run_joint_benchmark.sh --dataset <new-path> --output <new-run>` collects
the versioned data, trains NEP, validates continuous-memory preservation, then
trains Flow only if that gate passes. A failed gate is reported and does not
trigger additional experiments or automatic changes to thresholds. Final test
is read only after all checkpoint hashes are written to `selection_locked.json`.
The small `--smoke` run exercises collection, official NEP training, the new
codec and the stop condition. It is not expected to pass preservation in two
updates and is not a result of the full experiment.

The expansion in `configs/joint_nep_300.json` reuses the original 100 training
households and both evaluation splits, and generates 200 more training
households with the same simulator protocol. The full window codec starts from
the 38,000-step checkpoint of run 3197751 and receives 80,000 additional
updates with a fresh optimizer. The selected encoder is frozen for prediction.
With `flow_start_policy=after_codec_training`, reconstruction scores are
recorded as diagnostics and Flow starts regardless of those scores. NEP and
Flow each train on the expanded split with seeds 41, 42 and 43, up to 20,000
prediction updates per seed with validation early stopping.
