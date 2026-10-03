# Initialization Path Matrix

This diagnostic tests whether the old asymmetric Direct Reader only works
after its value/candidate coordinates have been aligned. I0--I4 use the
same fixed 64 observed train and validation queries as the freeze matrix.

| Stage | Initialization | Schedule |
|---|---|---|
| I0 | aligned B4 upstream and downstream | joint |
| I1 | random upstream and downstream | joint |
| I2 | aligned upstream, random downstream | joint |
| I3 | random upstream, aligned downstream | joint |
| I4 | random upstream and downstream | upstream, downstream, then 10x lower-LR joint |

The historical E4 checkpoint used mixed observed/prior prefixes and a
different sampler. Therefore I1 on the fixed observed split is labelled a
cold-start matrix cell; it is not silently presented as an exact E4 replay.
An exact mixed E4 audit is a separate follow-up if needed.

Every probe records rule agreement, event selection, pre/post-bridge identity,
cosine margins, and coordinate drift at step 0 and every 50 updates. Test,
simulator truth, Bottleneck, and Flow are prohibited by the run metadata.
