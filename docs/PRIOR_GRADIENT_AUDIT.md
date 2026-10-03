# Prior gradient audit

The proposed observed/prior conflict matrix requires a differentiable prior
branch. The current `factor_logits` implementation returns fixed
simulator-derived `prior_scores` for category-prior prefixes and only attaches
`memory.sum() * 0` to preserve autograd. This audit measures observed and
prior gradients on the mixed split at random initialization and at the saved
E3 checkpoint. If all prior group gradients are zero, G1--G4 are not
interpretable until a learned prior head is added.
