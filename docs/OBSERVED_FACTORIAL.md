# Observed-path 2x2 Factorial

This diagnostic separates the two pieces added at the D0-to-D1 boundary:
location/fact representation and observed-event selection.  It uses 64 fixed
observed-only train queries and 64 fixed observed-only validation queries,
with the same hard observed route, candidate pointer score, listwise loss,
ID renaming, and candidate permutation checks in all four cells.  It does not
run FactReader, TemporalReader, Bottleneck, Flow, simulator-truth evaluation,
or test evaluation.

The authoritative Slurm run is job `2999469`, stored in
`runs/observed_factorial_active2_seed0`.

| Stage | Representation | Selector | Train rule | Val rule | Moved | ID renamed | Reference probe | Event probe |
|---|---|---|---:|---:|---:|---:|---:|---:|
| O0 | new p4_layout | new p4_layout | 100.00% | 98.44% | 95.24% | 98.44% | 100.00% | 100.00% |
| O1 | old FeatureProjector | new p4_layout | 100.00% | 98.44% | 95.24% | 98.44% | 100.00% | 100.00% |
| O2 | new p4_layout | old observed selector | 100.00% | 98.44% | 95.24% | 98.44% | 100.00% | 100.00% |
| O3 | old FeatureProjector | old observed selector | 100.00% | 98.44% | 95.24% | 98.44% | 100.00% | 100.00% |

All four cells had exact candidate permutation alignment.  The zero-memory
control had 3.125% agreement versus 98.4375% for normal memory, a 95.3125
percentage-point memory dependence gain.  The deterministic prior-only
regression was 100% and was not used for fitting.

## Interpretation

Neither the old FeatureProjector representation nor the old observed selector
caused the observed-path collapse under this controlled factorial.  Their
combination also passed, so there is no evidence here for a representation /
selector interface failure.  The location-reference probe and latest-event
probe both stayed at 100% in every cell.

This does not contradict the earlier D1 result (72.97% observed).  D1 mixed
37 observed and 27 prior queries in the same 64-query tiny set, had only 200
updates, and followed the complete actual-path value bridge.  The factorial
deliberately removes that mixture and tests only the observed pointer.  The
remaining D1 failure therefore points toward the mixed observed/prior
optimization or the complete value-bridge/interface path, rather than either
factor in isolation.  No downstream module is authorized by this result.

Artifacts: `RESULTS.md` and per-cell `evaluation.json` files under
`runs/observed_factorial_active2_seed0`.
