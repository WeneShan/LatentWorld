# FeatureProjector / Prior Micro-Ladder

The R1 tiny artifact is split by rule source before changing any model:

| Stage | Subset | Queries | Rule agreement |
|---|---|---:|---:|
| A0 control (`p4_layout`) | all | 64 | 100.00% |
| A1 R1 adapter | observed object | 37 | 100.00% |
| A2 R1 adapter | prior-only object | 27 | 77.78% |

An observed query has at least one matching public observation in its prefix;
the prior-only query must use the category prior through the null branch. The
observed-only gate passes, so the adapter has not shown a location-pointer
failure on the observed path. The first R1 degradation is concentrated in the
prior/null fallback. The identity retrieval probe and R2--R5 are therefore
deferred rather than run blindly.

The report is a CPU-only split of the fixed tiny rows and does not use test,
simulator truth, Bottleneck, or Flow:
`runs/reader_micro_20261002_121000_seed0/RESULTS.md`.
