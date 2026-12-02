# Benchmark 2 Zero-Retrain Diagnostics (48 Validation Households, 3 Seeds)

## gated_pair_flow

### Diagnostic 2: Linked Redraw NLL Decomposition (`-log q(y) = -log q(S) + -log q(y|S)`)
| Order | Total NLL | Illegal Leak `-log q(S)` | Within-S `-log q(y|S)` | Zero-Hit Rate | Valid Mass | Min-Mode Mass | Max-Mode Mass | Modes Covered (/4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 6.5259 | 1.9919 | 4.5339 | 19.44% | 16.87% | 0.07% | 13.67% | 3.15 |
| conf_guided | 6.8576 | 1.7695 | 5.0880 | 24.31% | 21.56% | 0.06% | 17.91% | 3.09 |

### Diagnostic 3: Sampling Order Comparison (Random vs Confidence-Guided)
| Cell | Order | Found-All ↑ | Avg Checks ↓ | MRR ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linked_redraw | random | 20.83% | 9.74 | 0.3099 | 40.97% | 0.9627 | 6.5259 | 0.1490 |
| linked_redraw | conf_guided | 22.22% | 9.94 | 0.3208 | 42.71% | 0.9657 | 6.8576 | 0.1444 |
| linked_ordinary | random | 75.69% | 6.74 | 0.8028 | 83.33% | 0.4511 | 1.8894 | 0.3156 |
| linked_ordinary | conf_guided | 76.39% | 6.71 | 0.8069 | 84.03% | 0.3730 | 1.6516 | 0.1864 |
| mixed_redraw | random | 4.17% | 12.35 | 0.0673 | 7.41% | 0.9990 | 10.2675 | 0.0238 |
| mixed_redraw | conf_guided | 5.21% | 12.60 | 0.0749 | 8.33% | 1.0033 | 10.3172 | 0.0382 |
| mixed_ordinary | random | 12.50% | 9.94 | 0.2258 | 32.18% | 0.9956 | 6.9402 | 0.1314 |
| mixed_ordinary | conf_guided | 13.89% | 9.68 | 0.2178 | 27.95% | 1.0644 | 7.2999 | 0.2258 |
| independent_redraw | random | 0.00% | 14.74 | 0.0014 | 0.00% | 1.0020 | 13.6609 | 0.0255 |
| independent_redraw | conf_guided | 0.00% | 14.69 | 0.0018 | 0.00% | 1.0029 | 13.2911 | 0.0322 |
| independent_ordinary | random | 7.29% | 10.32 | 0.1225 | 13.89% | 0.9859 | 8.2124 | 0.0708 |
| independent_ordinary | conf_guided | 6.94% | 10.17 | 0.1195 | 13.19% | 1.0000 | 8.5831 | 0.1368 |

## gated_pair_ar

### Diagnostic 2: Linked Redraw NLL Decomposition (`-log q(y) = -log q(S) + -log q(y|S)`)
| Order | Total NLL | Illegal Leak `-log q(S)` | Within-S `-log q(y|S)` | Zero-Hit Rate | Valid Mass | Min-Mode Mass | Max-Mode Mass | Modes Covered (/4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 6.6220 | 2.2064 | 4.4157 | 18.06% | 14.24% | 0.06% | 11.64% | 3.07 |
| conf_guided | 7.0707 | 1.9798 | 5.0909 | 24.31% | 18.22% | 0.05% | 15.33% | 3.09 |

### Diagnostic 3: Sampling Order Comparison (Random vs Confidence-Guided)
| Cell | Order | Found-All ↑ | Avg Checks ↓ | MRR ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linked_redraw | random | 18.75% | 9.94 | 0.2840 | 36.98% | 0.9711 | 6.6220 | 0.1411 |
| linked_redraw | conf_guided | 18.75% | 10.13 | 0.2884 | 38.89% | 0.9732 | 7.0707 | 0.1439 |
| linked_ordinary | random | 73.61% | 6.69 | 0.7888 | 83.33% | 0.4854 | 1.9339 | 0.3351 |
| linked_ordinary | conf_guided | 74.31% | 6.85 | 0.7906 | 82.64% | 0.3970 | 1.7570 | 0.2079 |
| mixed_redraw | random | 3.47% | 12.27 | 0.0643 | 7.12% | 0.9980 | 10.1719 | 0.0193 |
| mixed_redraw | conf_guided | 4.17% | 12.51 | 0.0668 | 7.47% | 1.0004 | 10.2619 | 0.0311 |
| mixed_ordinary | random | 10.42% | 9.86 | 0.2132 | 30.21% | 0.9905 | 7.1821 | 0.1191 |
| mixed_ordinary | conf_guided | 10.07% | 9.96 | 0.1940 | 26.39% | 1.0529 | 7.3149 | 0.2072 |
| independent_redraw | random | 0.00% | 14.81 | 0.0017 | 0.00% | 1.0013 | 13.5377 | 0.0202 |
| independent_redraw | conf_guided | 0.00% | 15.36 | 0.0014 | 0.00% | 1.0019 | 13.6011 | 0.0244 |
| independent_ordinary | random | 4.51% | 10.03 | 0.1041 | 12.50% | 0.9887 | 7.7963 | 0.0878 |
| independent_ordinary | conf_guided | 6.94% | 10.12 | 0.1174 | 13.19% | 0.9993 | 8.2434 | 0.1298 |

