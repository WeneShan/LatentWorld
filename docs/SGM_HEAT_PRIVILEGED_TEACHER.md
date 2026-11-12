# SGM-HEAT privileged teacher

This is the new teacher path for the LatentWorld Flow experiment.

```text
SGM simulator full state (training only)
        |
        v
full-state SGM graph with candidate object/location edges
        |
        v
SGM HEAT (pinned SGM environment)
        |
        +--> frozen node/edge hidden states + SGM scores
        |
        v
LatentWorld SGMHiddenStateAdapter
        |
        v
Z* [slots, latent_dim]
        |
        v
Z-only structured decoder + query/candidates
        |
        +--> simulator labels + SGM output distillation
        |
        v
teacher gate -> only then Flow target cache / Flow training
```

The full-state graph is privileged supervision.  It is not used by the
deployment model and it is not the old accumulated SGM memory.  Object IDs
are used only as in-process graph keys while building the graph; the exported
hidden-state artifact contains descriptions/categories and candidate location
references, never `object_id`, UUIDs, or `unique_id`.

## Commands

Run the HEAT stage with the SGM interpreter:

```bash
$SGM_PYTHON -u scripts/sgm_full_state_teacher.py train \
  --dataset /gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/hybrid_token_v2_200 \
  --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/heat
$SGM_PYTHON -u scripts/sgm_full_state_teacher.py extract \
  --dataset /gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/hybrid_token_v2_200 \
  --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/hidden \
  --checkpoint /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/heat/heat.pt \
  --splits train val
```

Then use the LatentWorld environment:

```bash
.venv/bin/python -u scripts/train_sgm_latent_teacher.py \
  --artifacts /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/hidden \
  --output runs/sgm_heat_latent_teacher_v1 \
  --updates 2000 --cache --require-gate
```

The output `gate.json` is the authorization boundary.  It records normal,
zero-latent, and foreign-latent results.  `run_sgm_flow_after_gate.slurm`
refuses to continue if `flow_authorized` is false.  Test scenes are never
loaded by either training command; only train and validation artifacts are
written.

The adapter output is a fixed-capacity target, not a claim that slot `k`
represents a particular entity.  Set permutation invariance is tested in
`tests/test_sgm_teacher.py`.
