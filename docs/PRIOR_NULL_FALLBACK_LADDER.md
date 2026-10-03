# Prior / Null Fallback Ladder

This short diagnostic uses the same fixed 64-query R1 tiny bank: 37 observed
queries and 27 prior-only queries. It does not retrain the full Reader and does
not use test, simulator truth, Bottleneck, or Flow.

| Stage | Scope | Rule agreement |
|---|---|---:|
| N0 | Deterministic category-prior target audit | **100.00%** |
| N1 | Category-only pointer | **100.00%** |
| N2 | Category pointer + null representation | **100.00%** |
| N3 | Category pointer + old-style fallback scoring | **100.00%** |
| N4 | Explicit observed/prior hard routing | **100.00%** |
| N5 | Existing learned fallback path (R1 normal output) | **90.625%** |

N0 found no target construction or candidate mapping error. Its tie histogram
was `{1: 6, 2: 8, 3: 11, 6: 1, 21: 1}`; all tied maxima were retained as
multi-positive targets.

The category prior is learnable, and adding the controlled null/fallback
components does not reduce the prior-only score in isolation. Explicitly
routing observed queries to the history pointer and prior-only queries to the
category scorer gives 100%. Reusing the learned fallback output returns to the
previous 90.625% result, with prior-only at 77.78% and observed at 100%.

Under this controlled ladder, the next failure boundary is therefore the
**learned observed-versus-prior fallback selection**, rather than category
prior construction, category scoring, or the isolated null representation.

The N1--N3 models are deliberately minimal category-only controls. They do not
claim to reproduce every tensor in `FactReader`; they isolate the branch
semantics before restoring the full Reader path.
