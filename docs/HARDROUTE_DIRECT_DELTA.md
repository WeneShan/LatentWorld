# Hard-routing Direct Reader Delta Experiment

This run tests the real-SGM rule-imitation path without simulator-truth
labels, test data, a bottleneck, or Flow.  The split is 100 train scenes and
20 validation scenes.  Every stage uses prefix-derived observed/prior routing
and stops the ladder at its first failed quality gate.

The authoritative Slurm run is job `2999276`, stored in
`runs/hardroute_delta_active4_seed0`.

## Results

| Stage | Train rule | Val rule | Observed | Prior | Moved | ID renamed | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| D0 tiny: p4_layout + hard route | 100.00% | — | 100.00% | 100.00% | — | 100.00% | pass |
| D0 full: p4_layout + hard route | 99.86% | 99.50% | 99.76% | 100.00% | 97.89% | 99.60% | pass |
| D1 tiny: old FeatureProjector-shaped path | 84.38% | — | 72.97% | 100.00% | — | 89.06% | **fail** |
| D1 full | — | — | — | — | — | — | not run |
| D2 FactReader | — | — | — | — | — | — | not run |
| D3 TemporalReader | — | — | — | — | — | — | not run |
| D4 old final readout | — | — | — | — | — | — | not run |

D0 also passed candidate permutation, latest-fact pairing, and the memory
intervention checks.  Its observed-query agreement exceeded zero-memory by
80.39 percentage points and foreign-scene memory by 84.59 points.  Thus the
hard route and pointer reader are a valid control on the real SGM data.

In D1, the prior branch stayed at 100%, while the observed branch fell to
72.97%.  The ID-renamed observed subset was 81.08%; moved objects were
69.23% before renaming and 76.92% after renaming.  The candidate scores still
remained permutation-equivariant, so this is not a candidate-order failure.

The first causal boundary in this ladder is therefore the D0-to-D1 block: the
old FeatureProjector-shaped fact representation together with its actual-path
observed selector.  This result does not attribute the remaining collapse to
FactReader, TemporalReader, or the final readout, because the gate correctly
prevented those stages from running.

The earlier standalone Phase-A hard-route run (`runs/hardroute_direct_active3_seed0`)
also failed its tiny gate (43.75% overall, 2.70% observed, 100% prior), so a
full hard-routed P4 Direct run was not authorized.  No artifact from either
experiment authorizes Bottleneck or Flow.

## Reproduction

```bash
sbatch scripts/run_hardroute_delta.slurm
```

Configuration: `configs/hardroute_delta.json`.
The stage report, per-stage JSON metrics, logs, and source snapshot are under
`runs/hardroute_delta_active4_seed0`.
