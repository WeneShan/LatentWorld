# Effective observed update matrix

The current prior-only branch has fixed logits and zero parameter gradients.
This experiment keeps the old asymmetric Reader and cold initialization fixed,
then separates total sampled prefixes from gradient-bearing observed updates.

U0 is observed-only. U1 uses a fixed total mixed budget. U2 runs mixed data
until 250 observed samples have been seen but still performs optimizer steps on
prior samples. U3 skips those prior optimizer steps. U4 uses observed samples
only while inserting the same zero-gradient prior steps as U2.

The U0/U2/U3/U4 schedules share one fixed mixed trace (including augmentation
seeds). U0 consumes its observed subsequence, and U4 keeps the prior slots while
replacing the observed slots with observed examples. Validation uses the same
mixed validation pool for every stage; observed-only validation is reported as a
separate source slice. The current recipe has no scheduler, so scheduler steps
are recorded as zero explicitly.
