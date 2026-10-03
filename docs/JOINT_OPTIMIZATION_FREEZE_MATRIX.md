# Joint Optimization Freeze Matrix

This diagnostic tests whether the old Direct Reader fails because its
representation, event selector, and value/candidate bridge co-adapt. Every
cell starts from the same aligned `b4_old_asymmetric` checkpoint, the same
saved 64 observed train/validation indices, and the same optimizer stream.

| Stage | Representation | Selector | Bridge/candidate projector |
|---|---|---|---|
| J0 | frozen | frozen | train |
| J1 | frozen | train | train |
| J2 | train | frozen | train |
| J3 | train | train | frozen |
| J4 | train | train | train |

The pointer temperature remains frozen in every cell because it was frozen in
the aligned B4 checkpoint. The bridge group contains the value projection and
query-side candidate projector. Probes run at step 0 and every 50 updates:
event selection, oracle pre/post bridge identity, rule agreement, and value /
candidate coordinate drift from the shared step-0 anchor.

This is a stability experiment around an already aligned solution. It is not a
direct replay of the old E4 run, which started from an unaligned jointly
trained state. It never reads test data or starts Bottleneck/Flow training.
