# Four-object search on SGM household routines

test · 96 households · training seeds [41, 42, 43]. All four objects must be found in four furniture inspections chosen before the search.

| Households | Decision | Predictor | Found all four | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | flow | 38.66% | 51.16% | 0.6712 | 0.5993 |
| linked | redraw | ar | 43.98% | 55.70% | 0.6986 | 0.6071 |
| linked | redraw | nep | 14.12% | 50.20% | 0.9399 | 0.7664 |
| linked | redraw | random | 6.83% | 52.40% | 0.9363 | 0.7485 |
| linked | redraw | priors | 8.33% | 53.30% | 1.1204 | 0.9860 |
| linked | redraw | frequentist | 27.78% | 50.93% | 0.9765 | 0.8862 |
| linked | redraw | myopic | 29.17% | 52.60% | 1.3887 | 1.1792 |
| linked | redraw | bayesian | 6.94% | 52.75% | 1.1324 | 1.0018 |
| linked | redraw | hms_static | 6.91% | 51.07% | 0.9369 | 0.7498 |
| linked | redraw | nep_mlp | 12.73% | 50.43% | 0.9442 | 0.7705 |
| linked | redraw | nep_gcn | 16.67% | 49.62% | 0.9334 | 0.7555 |
| linked | redraw | routine_oracle | 50.46% | 50.46% | 0.4998 | 0.4998 |
| linked | redraw | flow_shuffled | 26.39% | 51.16% | 0.9238 | 0.7499 |
| linked | ordinary | flow | 70.25% | 82.47% | 0.4579 | 0.3649 |
| linked | ordinary | ar | 67.82% | 81.34% | 0.4980 | 0.3832 |
| linked | ordinary | nep | 53.24% | 78.65% | 0.6894 | 0.4807 |
| linked | ordinary | random | 6.48% | 50.58% | 0.9376 | 0.7498 |
| linked | ordinary | priors | 4.51% | 50.46% | 1.1564 | 1.0299 |
| linked | ordinary | frequentist | 35.65% | 59.95% | 0.8171 | 0.7033 |
| linked | ordinary | myopic | 50.00% | 73.61% | 0.9703 | 0.7374 |
| linked | ordinary | bayesian | 7.64% | 51.56% | 1.0783 | 0.9521 |
| linked | ordinary | hms_static | 5.67% | 49.94% | 0.9386 | 0.7520 |
| linked | ordinary | nep_mlp | 54.75% | 78.79% | 0.7073 | 0.4967 |
| linked | ordinary | nep_gcn | 55.09% | 79.31% | 0.7141 | 0.4977 |
| linked | ordinary | routine_oracle | 90.97% | 90.97% | 0.1615 | 0.1615 |
| linked | ordinary | flow_shuffled | 69.44% | 82.47% | 0.6099 | 0.4312 |
| independent | redraw | flow | 6.25% | 49.02% | 1.0950 | 0.8619 |
| independent | redraw | ar | 6.83% | 49.62% | 1.0357 | 0.8258 |
| independent | redraw | nep | 4.51% | 48.84% | 0.9514 | 0.7758 |
| independent | redraw | random | 8.99% | 50.26% | 0.9364 | 0.7490 |
| independent | redraw | priors | 5.09% | 50.20% | 1.1589 | 1.0191 |
| independent | redraw | frequentist | 11.69% | 54.31% | 1.0728 | 0.9119 |
| independent | redraw | myopic | 10.19% | 53.94% | 1.7670 | 1.3839 |
| independent | redraw | bayesian | 4.86% | 51.71% | 1.1197 | 0.9843 |
| independent | redraw | hms_static | 8.41% | 50.90% | 0.9368 | 0.7500 |
| independent | redraw | nep_mlp | 5.32% | 49.83% | 0.9542 | 0.7807 |
| independent | redraw | nep_gcn | 5.29% | 49.02% | 0.9510 | 0.7764 |
| independent | redraw | routine_oracle | 6.56% | 51.74% | 0.9371 | 0.7489 |
| independent | redraw | flow_shuffled | 5.32% | 49.02% | 0.9534 | 0.7793 |
| independent | ordinary | flow | 35.42% | 78.82% | 0.8383 | 0.5482 |
| independent | ordinary | ar | 37.73% | 80.15% | 0.7892 | 0.5187 |
| independent | ordinary | nep | 41.90% | 80.06% | 0.7663 | 0.5131 |
| independent | ordinary | random | 6.44% | 49.77% | 0.9372 | 0.7505 |
| independent | ordinary | priors | 5.56% | 50.23% | 1.1138 | 0.9789 |
| independent | ordinary | frequentist | 13.43% | 57.67% | 1.0495 | 0.8314 |
| independent | ordinary | myopic | 28.01% | 74.88% | 1.3975 | 0.8689 |
| independent | ordinary | bayesian | 7.06% | 50.81% | 1.0794 | 0.9357 |
| independent | ordinary | hms_static | 6.79% | 49.68% | 0.9376 | 0.7518 |
| independent | ordinary | nep_mlp | 39.58% | 79.08% | 0.7775 | 0.5244 |
| independent | ordinary | nep_gcn | 37.04% | 78.44% | 0.7862 | 0.5305 |
| independent | ordinary | routine_oracle | 49.77% | 82.93% | 0.6947 | 0.4491 |
| independent | ordinary | flow_shuffled | 37.96% | 78.82% | 0.7800 | 0.5222 |

Paired differences in four-check success on linked redraws, in percentage points.

- Flow minus ar is -5.32 pp (household bootstrap 95% interval -11.23 to +0.69).
- Flow minus nep is +24.54 pp (household bootstrap 95% interval +19.10 to +30.09).
- Flow minus random is +31.83 pp (household bootstrap 95% interval +25.46 to +38.43).
- Flow minus priors is +30.32 pp (household bootstrap 95% interval +23.15 to +37.85).
- Flow minus frequentist is +10.88 pp (household bootstrap 95% interval +1.04 to +20.60).
- Flow minus myopic is +9.49 pp (household bootstrap 95% interval -0.23 to +19.33).
- Flow minus bayesian is +31.71 pp (household bootstrap 95% interval +23.96 to +39.24).
- Flow minus hms_static is +31.75 pp (household bootstrap 95% interval +25.81 to +37.69).
- Flow minus nep_mlp is +25.93 pp (household bootstrap 95% interval +18.52 to +33.56).
- Flow minus nep_gcn is +21.99 pp (household bootstrap 95% interval +16.09 to +27.89).
- Flow minus routine_oracle is -11.81 pp (household bootstrap 95% interval -20.25 to -3.36).
- Flow minus flow_shuffled is +12.27 pp (household bootstrap 95% interval +8.10 to +16.67).
