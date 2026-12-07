# Stage 2 experimental workers

The four entrypoints share training seeds 41–45. E1 uses four shift/clock designs, each with 192 train, 48 validation and 192 test households. E2 uses a fifth design with the same counts. Each split balances linked, mixed and independent families. Formal IDs start at 9,000,000. Smoke uses separate IDs starting at 10,000,000 and separate world randomness. Synthetic observation at time t precedes the transition to the forecast target at t. The next patrol is a source-validation probe only. The model never receives clock events, family, displacement, true partition, or data beyond its public prefix.

## Experimental cells

| Worker | Formal observations and interventions |
|---|---|
| E1 | Nominal 0.85 independent inspection, no questions, two visits/site and horizon 2R. Run monolithic, analytic product and selected projection at **all 60 times** in all four designs. At steps 5,10,…,60 also run threshold, MI spectral, tree, size-matched random and oracle partitions. Shared-clock worlds add the two-component predictive turnover mixture. The three primary deployments also receive perfect, 0.70, miscalibrated (0.85 model, 0.70 environment), shared visibility, matched marginal detectability, and truthful paid answers costing 1 or 6. |
| E2 | All 60 queries get a geometry/structure audit. Run matched 256/1,024/4,096/16,384 nested draw banks at the uniform 12-step grid. Monolithic, product, selected projection and exact Chow–Liu span the budget curve. At 1,024 draws run the discovery controls, oracle, public history/support baselines and a fresh block-conditional hybrid forecast. Report the hybrid's change in marginals separately. Nominal and occlusion/matched retrieval at the overlapping sites give physical endpoints. |
| E3 | On the random/local design, train the four direct × propagation interventions and the no-two-hop control with common initialization, examples, head, features, loss and optimizer budget. Evaluate both monolithic and selected deployment at the 12-step grid. Repeat the interventions on frozen D1H1 weights with its original selector lock. Reuse the D1H1 E1 observations for the E3 reference. Direct-off and hop-off set the relevant pre-propagation multiplier to the observed off-diagonal mask. The final learned readout stays active in every arm. Optional `--extended-e3` adds a zero gate-L1 fit and tests constant/shuffled gate scores at partition selection. |
| E4 | Within-house time splits and all three strict LOHO folds. Compare native SRF, exact product, learned partition, exact SRF-projected tree, native longitudinal Chow–Liu and ECROM-HMM. Use the full 31-site topological map and two paired covered-site metrics (public topology and XYZ Euclidean). Coverage is an evaluator filter shared across methods. Train, select supports and calibrate on source households. The formal test uses all ten native test days with a seed-dependent public query per day. Evaluate both 0.85 and 0.70 conditional detection under shared visibility, with site-matched independent controls. |
| E5 | Synchronized single-device profiling of Q6 and Q12 at all four sample budgets. Record forecast encoding and sampling, selection, local solver, first action, posterior update, replanning, full episode, peak memory and hardware. Report latency and quality for the compact deployed planner and distinguish the Stage 1 reference planner. |

The random design draws three distinct forced dates in 5–60 per latent clock. It uses a separate draw per block under local clocks and a single draw per household under the shared clock. The fixed design has common deterministic forced dates 10, 30 and 60. Ordinary redraw probability is 0.20 per clock, so its average over time including the forced dates is 0.24. One query can span multiple local clocks. A redraw can leave all physical locations unchanged. Outputs distinguish those events. E2 accepts a generated graph regardless of its audit result. Geometry cells include exact coloring/abstention, triangle counts and support-based recovery scores. History recovery strength is an observed statistic.

The synthetic selective Flow uses 768 updates, minibatches of 16, width 48 and three validation checkpoints. All projection arms use the same smoothed bank (product-tail weight 0.02 at every N). Co-exposures use only public inspections. MI contingency tables correct the joint probability of visiting the two sites. To lock the decision selector, each validation household contributes one preassigned prefix and the next patrol as a censored outcome. The loss compares peer shifts, normalized prefix costs and route regret to the common base conditioned on that observation. Weights are selected on the quarter-simplex grid and cross-fitted by validation household. Threshold and cluster count minimize the predictive log loss of this public observation. The two-regime clock proxy uses a draw's fraction of displacements relative to last publicly seen sites. Its two weights and each block's distribution are derived from the common smoothed forecast. The E2 learned budget curve locks the partition on its common 1,024-draw bank and varies the number of deployment particles. The oracle partition is an evaluator-labeled ceiling. A separate terminal E2 identifiability diagnostic integrates a pairwise shared-mode Markov model over all 24 unknown slot permutations, using only public hit/miss history and explicitly assuming the generator's transition family. Its hazard 0.24, prior link probability 0.50 and posterior cutoff 0.80 are fixed. The validation-only terminal check on 48 households gave mean ARI 0.022 for support spectral clustering, 0.123 for raw history MI and 0.942 for this generator-informed diagnostic. These three scores do not measure the learned selector or retrieval benefit.

## Replay and inference

The throughput planner constructs up to ten distinct sweep, immediate-double, return and answer-conditioned proposals from a common product reference updated after each actual observation. It scores these candidates using the full deployed belief, the entire remaining inspection budget and the failure penalty of 100 eq-m. This is a smaller library than Stage 1. The paid branch and pre-answer evaluation use identical candidates. Sensors use keyed site/ordinal/object draws. In synthetic occlusion a single public site with maximum support overlap has opening probability 0.80 and the other sites open with certainty. E1's disjoint supports give a matched-marginal negative control. E2 permits jointly hidden peers. Synthetic peer transfer uses an explicitly labeled **nominal independent-device probe** common to all rows at that prefix. E4 reports sensor-specific probe gains.

The aggregate uses equal household weights, the paired geometry copies across clocks and seed means within household. Formal primary decisions require all five seeds, 60 times, three matched arms and both random-clock designs. Smoke/partial seed estimates are diagnostic. Time, family, actual displacement and public-support audit records are available in the aggregate JSONL. E4 day intervals are conditional on the three observed households.

## Running and resuming

From the repository root, set the project import path. This also isolates the local virtual environment from cluster-wide Python packages.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/.deps/discrete_flow"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/pytest tests/test_v5_benchmarks_and_models.py tests/test_v5_factorized_search.py
.venv/bin/python scripts/v5_run_e2_q12.py --smoke
.venv/bin/python scripts/v5_run_e2_q12.py --smoke --aggregate
```

One array index owns one training seed and one of its two household shards. Inside a single-GPU allocation the equivalent worker invocation is `--seed 41 --shard-idx 0 --num-shards 2`. To distribute ten workers over the two queues, submit the disjoint index ranges below from the repository root, subject to available cluster resources.

```bash
sbatch --account=<SLURM_ACCOUNT> --partition=gpu4090,gpu3090 --qos=8gpus --array=0-7%8 scripts/v5_array.slurm
sbatch --account=<SLURM_ACCOUNT> --partition=sat3090 --qos=sat8gpus --array=8-9%2 scripts/v5_array.slurm
```

Once all shards are complete, aggregation requires only a CPU.

```bash
for study in e1_e3 e2_q12 e4_homer e5_timing; do
    .venv/bin/python "scripts/v5_run_${study}.py" --aggregate --num-shards 2 --fit-dir "$PWD/runs/v5_shared_fits"
done
```

Workers write to `results/2026-12-06_v5_<study>/` in production and `outputs/v5_smoke/` by default in smoke mode. Each seed shares locked, atomically published training checkpoints across its workers. Synthetic replay resumes at a completed household and E4 at a completed episode. The aggregate requires the requested seed/shard grid and checks source/configuration identities, row uniqueness and content checksums before publishing. Its unique rows are sorted by seed and row ID. `--aggregate --seed 41` explicitly reports only that seed. E4 smoke now uses reserved development day 60. An early integration smoke used official test day 0, and the native corpus also appears in earlier studies. The external analysis is a cross-household transfer assessment on a reused corpus. E5 records the expensive Stage 1 reference up to 1,024 draws by default; `--full-reference` extends it to all budgets. The 25–45 minute production target requires measurement on the allocated accelerator, with full episode lengths and the actual shard mix. Small CPU smoke timings measure software correctness.
