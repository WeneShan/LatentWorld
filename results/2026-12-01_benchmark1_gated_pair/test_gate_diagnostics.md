# Learned coupling gate diagnostics (96 held-out test households)

No household family label is ever given to the model during training or inference.

| Method | Family | Decision | Mean gate | Std gate | Step 10/9 | Step 30/29 | Step 60/59 |
|---|---|---|---:|---:|---:|---:|---:|
| gated_pair_flow | linked | redraw | 0.6808 | 0.2084 | 0.5272 | 0.7359 | 0.7795 |
| gated_pair_flow | linked | ordinary | 0.6581 | 0.1999 | 0.4789 | 0.7431 | 0.7523 |
| gated_pair_flow | independent | redraw | 0.0756 | 0.1119 | 0.1412 | 0.0329 | 0.0527 |
| gated_pair_flow | independent | ordinary | 0.1128 | 0.1505 | 0.2343 | 0.0494 | 0.0547 |
| gated_pair_ar | linked | redraw | 0.6307 | 0.1908 | 0.4899 | 0.6842 | 0.7180 |
| gated_pair_ar | linked | ordinary | 0.6190 | 0.1829 | 0.4823 | 0.6713 | 0.7035 |
| gated_pair_ar | independent | redraw | 0.0759 | 0.1053 | 0.1358 | 0.0384 | 0.0536 |
| gated_pair_ar | independent | ordinary | 0.1148 | 0.1497 | 0.2401 | 0.0470 | 0.0573 |
