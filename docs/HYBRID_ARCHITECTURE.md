# Hybrid continuous belief world model

The current experimental mainline uses a two-part persistent state:

\[
(h_t,z_t),\qquad h_t\in\mathbb{R}^{1024},\quad z_t\in\mathbb{R}^{2048}.
\]

`h_t` is a deterministic recurrent summary of the public SGM context and
observations. `z_t` is a continuous stochastic world hypothesis. It is a
vector, rather than an entity slot table, and its uncertainty is represented
by multiple particles during inference.

During training, `PrivilegedTargetEncoder` reads the simulator's full state
sidecar and produces the task-supervised target `z_t^+`. The structured
decoder receives only `(h_t, z_t, query, candidates)` and predicts the current
location. It never receives raw records or simulator labels. This makes the
Teacher gate a real test of whether the latent state is readable.

After the Teacher gate passes, `HybridConditionalFlow` learns a conditional
flow-matching vector field for

\[
p(z_t\mid h_{t-1}, O_t, z_{t-1}).
\]

The Flow job is a separate stage and refuses to load a Teacher checkpoint
whose quality gate failed. Thus a weak target representation cannot silently
start Flow training.

## Commands

Run the Teacher stage through Slurm:

```bash
sbatch scripts/run_hybrid_teacher.slurm
```

After `runs/hybrid_teacher_*/teacher.pt` contains a passed gate, run Flow:

```bash
HYBRID_TEACHER_CHECKPOINT=/absolute/path/to/teacher.pt \
  sbatch scripts/run_hybrid_flow.slurm
```

The Flow stage writes one-step generated-state metrics and a `flow.pt`
checkpoint. Neither stage reads the locked test split.

The implementation is in `src/latentworld/hybrid_world.py`,
`src/latentworld/hybrid_flow.py`, and `src/latentworld/hybrid_training.py`.
