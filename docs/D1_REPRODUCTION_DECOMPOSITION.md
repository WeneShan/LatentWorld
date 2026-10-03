# D1 Reproduction Decomposition

This run restores the old D1 conditions one factor at a time after the
observed-path factorial.  It uses hard prefix-derived observed/prior routing,
rule imitation, 100 train scenes and 20 validation scenes.  It does not use
simulator truth, test data, FactReader, TemporalReader, a bottleneck, or Flow.

The authoritative Slurm run is job `2999535`, stored in
`runs/d1_reproduction_active2_seed0`.

| Stage | Added condition | Val all | Val observed | Moved | Post-bridge probe |
|---|---|---:|---:|---:|---:|
| E0 | Old/old pointer, observed-only | 98.44% | 98.44% | 95.24% | — |
| E1 | Mixed observed/prior, pointer head | 100.00% | 100.00% | 100.00% | — |
| E2 | Old D1 value bridge, observed-only | 90.62% | 90.62% | 80.95% | 90.62% |
| E3 | Mixed observed/prior + value bridge | 82.81% | 75.56% | 66.67% | 75.56% |
| E4 | E3 with the original 200-update D1 recipe | 81.25% | 73.33% | 60.00% | 73.33% |

The bridge is the original path:

```text
FeatureProjector fact values
  -> LayerNorm
  -> reader.values (512 -> 256)
  -> selected event read
  -> query-side FeatureProjector candidate values (256)
```

The pre-bridge location probe stayed at 100% and event selection stayed at
100% in E2--E4.  The post-bridge probe fell with the final rule score.  This
shows that the model selects the correct latest event and preserves the
location before the bridge, but the bridge/query-side representation no
longer reliably identifies the correct candidate.

E1 rules out observed/prior mixture as the primary cause under the pointer
head.  E2 identifies the bridge as the first causal failure.  E3 shows that
the mixture amplifies bridge errors, and E4 reproduces the previous D1
observed score (73.33% validation versus the earlier 72.97% tiny observed
score) with the original 200-update sampler and validation schedule.

No downstream stage is authorized by this result.  The next repair should
remain confined to the bridge and its query-side candidate representation.
