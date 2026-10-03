# Real SGM Reader Delta Ladder

This diagnostic isolates the first component that breaks the successful
`p4_layout` rule pointer. It uses the 100 training and 20 validation scenes,
the exact public-description object key, canonical location references, ID
renaming, and multi-positive listwise rule imitation. It does not read test,
use simulator truth, construct a bottleneck, or start Flow.

The previous P4 result is `train 5.06% / val 4.60%`. Code inspection showed
that this result comes from:

```text
RealDirectTeacher -> TemporalTeacher -> BindingTeacher(compressed=False)
                   -> TemporalReader -> FactReader -> MemoryReader
```

That path does not call the archived `StructuredReader`, `SetBackbone`,
candidate Transformer, or `reference + reference * read` fusion. The ladder
therefore keeps the verified p4_layout pointer as R0 and restores the archived
pieces explicitly in R1--R5 so that a result is not attributed to a module
that was never on the failing path:

| Stage | Added component |
|---|---|
| R0 | p4_layout `ReferencePointer` |
| R1 | old `FeatureProjector`-shaped adapter (T5 + numeric + public reference) |
| R2 | archived ELF `SetBackbone`, pointer scoring retained |
| R3 | archived read/query multiplicative interaction, pointer scoring retained |
| R4 | archived candidate self-attention, pointer scoring retained |
| R5 | archived comparison Transformer and MLP head |

Each tiny/full stage is independently initialized. The optimizer, listwise
loss, sampler, augmentation, batch size, and update budget are fixed across
the stages. A tiny stage must reach 99% rule agreement before its full stage
can run; a first failed gate stops the ladder.

## Completed run

Run directory: `runs/reader_delta_active_seed0`

Slurm job: `2999123` (`gpu3090`, `gordonboateng_fyp`, `1gpu`), completed with
the intentional quality-gate stop after R1 tiny. P0 mapping audit passed for
both splits.

| Stage | Train rule | Val rule | Val moved | ID renamed | Candidate top-set | Result |
|---|---:|---:|---:|---:|---:|---|
| R0 tiny | 100.00% | — | — | 100.00% | 100.00% | pass |
| R0 full | 99.65% | 99.40% | 98.53% | 99.45% | 100.00% | pass |
| R1 tiny | 90.625% | — | — | 90.625% | 100.00% | **first failure** |

R0 also showed strong memory dependence on observed validation queries: normal
minus zero-memory agreement was 80.65 percentage points, and normal minus
foreign-scene memory agreement was 85.20 points. R1 tiny retained candidate
permutation equivariance, but failed the rule and ID-renaming gates, with most
errors in prior-only queries. R1 full and R2--R5 were intentionally not run.

The result localizes the first failure under this fixed protocol to the
FeatureProjector-shaped representation adapter. It does not establish that
the later ELF or comparison components are causal; those stages remain
untested by the stop rule.
