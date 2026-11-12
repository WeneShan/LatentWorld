# SGM Agent Graph Memory → Fixed-Capacity Flow Memory

The project now distinguishes SGM's **Agent graph memory** from its downstream
NEP location-prediction task.

At time (t), the upstream agent receives a partial observation (O_t) and
updates its explicit graph:

```text
G_(t-1)^agent + O_t  ->  G_t^agent
```

The fixed-capacity Teacher is trained to preserve this graph memory:

```text
G_t^agent  ->  M_t^*  ->  graph-record decoder  ->  G_t^agent
```

The decoder receives only the latent memory and a graph-record query.  It does
not receive the raw observation tape, the SGM graph, HEAT hidden states, or NEP
scores.  The primary quality metrics are node/edge reconstruction F1, recall,
and positive edge-value preservation.  Normal/zero/foreign-memory interventions
check that the decoded graph depends on the scene-specific latent.

The Flow writer then learns the recursive transition:

```text
M_(t-1) + O_t  ->  p_theta(M_t | M_(t-1), O_t)
```

`scripts/extract_sgm_agent_memory.py` replays the public trajectory through the
upstream `SGMAgent.receive_observation` and `SGMAgent.step` methods.  It writes
one graph snapshot and one observation delta per time step.  The extractor does
not load HEAT or NEP and only emits train/validation artifacts.

`scripts/train_sgm_graph_memory.py` trains the recursive Teacher and writes
`teacher.pt`, `validation.json`, and `gate.json`.  Flow is authorized only when
that graph-preservation gate passes.  `scripts/train_sgm_graph_flow.py` then
uses the frozen Teacher latents as Flow Matching targets.

The previous HEAT/NEP adapter remains available as a historical diagnostic, but
its location accuracy is not the graph-memory preservation criterion for this
method.
