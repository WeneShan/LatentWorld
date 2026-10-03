# Bridge Anatomy Ladder

This diagnostic isolates the value-to-candidate bridge in the real-SGM
observed pointer path. It starts from the trained `o3_old_old` pointer model;
its fact projector and observed-event selector remain frozen. Each stage uses
the same 64 observed train and validation queries, random location renaming,
candidate permutation, and listwise pointer loss.

| Stage | Value side | Candidate side |
|---|---|---|
| B0 | raw 512-d fact value | raw 512-d location record |
| B1 | value-side affine-free LayerNorm | raw location record |
| B2 | shared 512→256 projection | the same shared projection |
| B3 | shared LayerNorm + projection | the same transform |
| B4 | refit legacy LayerNorm + value projection | refit legacy query-side binding-record projector |
| B5 | shared projection plus explicit location identity residual | the same shared identity channel |

The bridge probe uses the oracle latest event. This separates identity
conservation from soft event attention. The report includes raw reference
accuracy, post-bridge reference accuracy, top-two margin, and learned pointer
agreement. B4 refits the legacy asymmetric bridge in the same frozen O3
coordinate system; the exact legacy E4 checkpoint is audited separately. A B4
drop therefore includes its query-side candidate serialization.

The exact prior E4 checkpoint is also evaluated in a separate audit directory;
it is not mixed into the B-stage coordinate system. This run is diagnostic only.
It never reads the test split and never starts
FactReader, TemporalReader, a bottleneck, or Flow Matching.
