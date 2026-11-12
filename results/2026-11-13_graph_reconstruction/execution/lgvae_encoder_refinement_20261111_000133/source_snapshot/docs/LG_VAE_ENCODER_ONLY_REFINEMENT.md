# Encoder-only latent refinement

This run tests whether keeping the reconstruction coordinate system fixed helps
the encoder learn locally refined training latents. It does not assume that
decoder drift caused the preceding joint-training regression.

- Initialization: `runs/lg_vae_data1000_budget80k_20261110_163821/best.pt`,
  the same source as the joint run (original checkpoint update 38,000).
- Comparison: `runs/lg_vae_joint_refinement_20261110_172507`.
- Data: the same 100,000 training graphs and 2,000 validation graphs.
- Budget: 20,000 outer updates, batches of 8, at most 30 latent refinement steps.
- The encoder-only config differs from the joint config only by
  `train_decoder: false`. Sampling, initialization seed, LR schedule, losses,
  evaluation seeds, and checkpoint selection remain unchanged.

The decoder is excluded from AdamW, has `requires_grad=False`, and stays in
evaluation mode. Direct reconstruction still differentiates through the decoder
into the encoder; that forward pass must not use `no_grad`. Decoder parameters
and all buffers are hashed against the source at checkpoints and completion.
Resuming a checkpoint with a changed decoder fails the invariant check.

Training-only inner optimization still adjusts a detached latent for each graph.
The encoder then receives direct reconstruction, latent distillation and KL
gradients. The refined reconstruction term retains its original weight for
comparable logging, but is constant with respect to model parameters when both
the target latent and decoder are frozen. No second-order gradients are used.

Validation/export each use a single encoder/decoder pass without latent
optimization. Checkpoint selection includes update zero, so a best checkpoint at
zero means no measured validation improvement. Report the final update as well
as the selected best; do not report preserved baseline accuracy as a new gain.
This experiment does not start Flow or read the test split.

Entry point: `scripts/train_lg_vae_refinement.py`.
Config: `configs/lg_vae_encoder_refinement.json`.
Launcher: `scripts/run_lg_vae_encoder_refinement.slurm`.
Run-specific allocation, command, paths, and checks are recorded in `launch.json`.
