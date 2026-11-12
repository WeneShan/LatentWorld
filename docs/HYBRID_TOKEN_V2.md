# Query-addressable hybrid token world state

The previous hybrid Teacher pooled all full-state records into one vector and
the Decoder attended only to two global vectors. The tokenized v2 path keeps a
fixed set of exchangeable latent tokens instead:

```text
public history  -> H_t: [16, 256]
full state      -> Z*_t: [64, 512]   (training target only)
query           -> cross-attention over H_t + Z_t
```

No token is assigned a permanent object or relation identity. The row order is
not used by the decoder, and the tests require row permutation invariance.
The shared record adapter also supplies the same subject and location identity
coordinates to the target encoder and decoder.

The Flow stage is token-wise and permutation equivariant. It is gated on a
passed token Teacher checkpoint, so a weak target representation cannot start
Flow training. The expanded SGM data target is
`trajectories/hybrid_token_v2_200` (200 train, 40 validation, 100 locked test
scenes, 100 steps each).

Run the data generator first, then Teacher and Flow:

```bash
sbatch scripts/generate_hybrid_token_data.slurm
sbatch scripts/run_hybrid_token_teacher.slurm
HYBRID_TOKEN_TEACHER_CHECKPOINT=/absolute/path/to/passed/teacher.pt \
  sbatch scripts/run_hybrid_token_flow.slurm
```

The old global-vector implementation and its checkpoint remain unchanged for
diagnostics and historical comparison.
