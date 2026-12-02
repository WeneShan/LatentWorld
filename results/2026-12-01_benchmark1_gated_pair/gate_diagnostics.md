# Learned coupling gate diagnostics (validation households)

No household family label is ever given to the model during training or inference.

| Method | Family | Decision | Mean gate | Std gate | Step 10 | Step 30 | Step 60 |
|---|---|---|---:|---:|---:|---:|---:|
| gated_pair_flow | linked | redraw | 0.6674 | 0.1924 | 0.5196 | 0.6748 | 0.8077 |
| gated_pair_flow | linked | ordinary | 0.6818 | 0.1694 | 0.5443 | 0.7229 | 0.7783 |
| gated_pair_flow | independent | redraw | 0.1025 | 0.1499 | 0.2296 | 0.0428 | 0.0350 |
| gated_pair_flow | independent | ordinary | 0.1022 | 0.1432 | 0.1956 | 0.0435 | 0.0674 |
| gated_pair_ar | linked | redraw | 0.5962 | 0.1956 | 0.4577 | 0.5875 | 0.7433 |
| gated_pair_ar | linked | ordinary | 0.6460 | 0.1617 | 0.5254 | 0.6862 | 0.7263 |
| gated_pair_ar | independent | redraw | 0.1049 | 0.1527 | 0.2266 | 0.0518 | 0.0363 |
| gated_pair_ar | independent | ordinary | 0.1115 | 0.1551 | 0.2116 | 0.0574 | 0.0656 |
