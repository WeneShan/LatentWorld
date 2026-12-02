# Four-object search on SGM household routines

val · 24 households · training seeds [41, 42, 43]. All four objects must be found in four furniture inspections chosen before the search.

| Households | Decision | Predictor | Found all four | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | gated_pair_flow | 50.00% | 52.43% | 0.5480 | 0.5329 |
| linked | redraw | gated_pair_ar | 50.93% | 54.05% | 0.5538 | 0.5345 |
| linked | redraw | pair_flow | 53.70% | 55.56% | 0.5823 | 0.5451 |
| linked | redraw | pair_ar | 56.48% | 57.52% | 0.5871 | 0.5492 |
| linked | redraw | flow | 41.67% | 55.67% | 0.6788 | 0.5949 |
| linked | redraw | ar | 46.76% | 56.13% | 0.6958 | 0.6023 |
| linked | redraw | gated_pair_flow_shuffled | 43.52% | 52.43% | 0.8840 | 0.7258 |
| linked | ordinary | gated_pair_flow | 86.11% | 86.81% | 0.2838 | 0.2646 |
| linked | ordinary | gated_pair_ar | 85.19% | 86.57% | 0.2796 | 0.2606 |
| linked | ordinary | pair_flow | 80.56% | 85.19% | 0.3774 | 0.3277 |
| linked | ordinary | pair_ar | 82.41% | 85.42% | 0.3626 | 0.3163 |
| linked | ordinary | flow | 75.00% | 83.80% | 0.4503 | 0.3641 |
| linked | ordinary | ar | 63.89% | 81.71% | 0.5396 | 0.4123 |
| linked | ordinary | gated_pair_flow_shuffled | 82.41% | 86.81% | 0.4580 | 0.3372 |
| independent | redraw | gated_pair_flow | 2.78% | 49.77% | 0.9953 | 0.8008 |
| independent | redraw | gated_pair_ar | 3.70% | 50.81% | 0.9948 | 0.8017 |
| independent | redraw | pair_flow | 5.56% | 51.39% | 1.0503 | 0.8344 |
| independent | redraw | pair_ar | 6.94% | 52.55% | 1.0321 | 0.8308 |
| independent | redraw | flow | 8.33% | 50.69% | 1.1035 | 0.8664 |
| independent | redraw | ar | 9.26% | 53.70% | 1.0276 | 0.8146 |
| independent | redraw | gated_pair_flow_shuffled | 2.31% | 49.77% | 0.9549 | 0.7785 |
| independent | ordinary | gated_pair_flow | 35.19% | 77.31% | 0.8244 | 0.5573 |
| independent | ordinary | gated_pair_ar | 37.04% | 78.36% | 0.8208 | 0.5497 |
| independent | ordinary | pair_flow | 35.19% | 77.31% | 0.8250 | 0.5768 |
| independent | ordinary | pair_ar | 33.33% | 79.17% | 0.8315 | 0.5705 |
| independent | ordinary | flow | 30.56% | 76.85% | 0.8644 | 0.5974 |
| independent | ordinary | ar | 30.56% | 76.50% | 0.8468 | 0.5857 |
| independent | ordinary | gated_pair_flow_shuffled | 35.19% | 77.31% | 0.8127 | 0.5540 |

Paired differences in four-check success on linked redraws, in percentage points.

- gated_pair_flow minus gated_pair_ar is -0.93 pp (household bootstrap 95% interval -11.13 to +11.11).
- gated_pair_flow minus pair_flow is -3.70 pp (household bootstrap 95% interval -10.19 to +2.78).
- gated_pair_flow minus pair_ar is -6.48 pp (household bootstrap 95% interval -15.74 to +2.78).
- gated_pair_flow minus flow is +8.33 pp (household bootstrap 95% interval -6.48 to +21.32).
- gated_pair_flow minus ar is +3.24 pp (household bootstrap 95% interval -10.19 to +16.20).
- gated_pair_flow minus gated_pair_flow_shuffled is +6.48 pp (household bootstrap 95% interval +1.85 to +11.11).

Linked redraws only. Each of the two possible configurations has probability one half.

| Predictor | Sample mass on both valid configurations | Selected plan is valid |
|---|---:|---:|
| gated_pair_flow | 89.09% | 95.37% |
| gated_pair_ar | 85.77% | 93.52% |
| pair_flow | 66.40% | 92.59% |
| pair_ar | 65.43% | 92.59% |
| flow | 59.59% | 75.00% |
| ar | 48.38% | 77.31% |
| gated_pair_flow_shuffled | 19.06% | 79.17% |
