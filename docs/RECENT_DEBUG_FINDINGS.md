# Recent Reader Debug Findings

The recent diagnostics isolate the failure in the complete Real SGM Direct Reader before Bottleneck and Flow are introduced.

## Confirmed results

- The simplified pointer, bridge, and observed-update diagnostics reach about 98–100% rule agreement.
- The complete `HardRouteTeacher -> real_records -> TemporalReader -> FactReader` path reaches 100% on a fixed one, eight, or 37-query overfit subset after 1,000 updates. This rules out a broken computation graph and invalid labels.
- The same complete path remains near the original failure level on the full tiny observed pool when trained with the shorter budget. The path is difficult to optimize and generalize under the original recipe.
- The first deterministic input difference is record construction. The successful pointer path encodes event fact records only. The complete Direct path prepends static public layout nodes and edges. On the fixed 64-query audit, the complete path contains an average of 113.875 static records per query, while the event fact sequence itself is identical.
- Matching total mixed samples to effective observed updates fixes the simplified pointer diagnostic, but does not explain the complete Direct failure by itself.

## Current diagnostic path

`layout_load_matrix.py` compares the complete Direct Reader with 0%, 25%, 50%, and 100% static layout records, plus equal-count distractor records. Every stage uses the same observed-query pool and effective update budget. The experiment does not use test data, simulator truth, Bottleneck, or Flow.

The supporting scripts are:

- `src/latentworld/layout_load_matrix.py`
- `src/latentworld/exact_path_diff.py`
- `src/latentworld/p4_overfit_ladder.py`
- `scripts/run_layout_load_matrix.slurm`
- `scripts/run_exact_path_diff.slurm`
- `scripts/run_p4_overfit_ladder.slurm`

The raw record audit and overfit results are kept under `runs/` locally and are excluded from Git. The committed code writes equivalent reports when the diagnostics are rerun on an allocated GPU.

## Scope rules

These diagnostics do not authorize Bottleneck or Flow training. A Reader must first pass the observed rule and memory-dependence checks on the real SGM trajectory path.
