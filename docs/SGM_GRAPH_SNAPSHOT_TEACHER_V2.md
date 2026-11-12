# SGM Graph Snapshot Teacher v2

The v2 Teacher has one contract: compress an SGM Agent graph snapshot into a
fixed-capacity latent that can be read back without using the original graph.
It does not learn the online transition. The later Flow experiment will learn
that transition from the frozen snapshot targets.

```text
SGM Agent graph G_t
        ↓
permutation-invariant snapshot encoder
        ↓
Z*_t : 32 × 512
        ↓
query-conditioned fact decoder
        ↓
node/edge set reconstruction
```

The decoder queries only contain fact identity (node key/type/category or edge
source/target/relation). Labels and graph statistics are kept out of the
query. Training uses balanced positives and hard negatives, pairwise ranking,
attribute reconstruction, and paired-snapshot contrastive supervision. This
prevents the all-positive BCE solution seen in the v1 recursive Teacher.

The validation report includes node/edge/dynamic-edge F1, exact fact changes
between snapshots, normal/zero/foreign latent interventions, logit variance,
positive prediction rate, and slot diversity. Flow is not started by the v2
Teacher script; a separate manual run is allowed only after the gate passes.

Artifacts come from `sgm_agent_graph_memory_v1` and are restricted to train and
validation scenes. HEAT, NEP scores, simulator test state, and location
prediction accuracy are not used in the Teacher contract.
