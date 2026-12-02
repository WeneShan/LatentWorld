# Four-object search on SGM household routines

test · 96 households · training seeds [41, 42, 43]. All four objects must be found in four furniture inspections chosen before the search.

| Households | Decision | Predictor | Found all four | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | gated_pair_flow | 51.62% | 53.62% | 0.5493 | 0.5344 |
| linked | redraw | gated_pair_ar | 54.86% | 56.57% | 0.5372 | 0.5247 |
| linked | redraw | pair_flow | 52.31% | 54.34% | 0.5986 | 0.5648 |
| linked | redraw | pair_ar | 52.08% | 54.48% | 0.5992 | 0.5603 |
| linked | redraw | flow | 38.66% | 51.16% | 0.6712 | 0.5993 |
| linked | redraw | ar | 43.98% | 55.70% | 0.6986 | 0.6071 |
| linked | redraw | nep | 14.12% | 50.20% | 0.9399 | 0.7664 |
| linked | redraw | nep_gcn | 16.67% | 49.62% | 0.9334 | 0.7555 |
| linked | redraw | nep_mlp | 12.73% | 50.43% | 0.9442 | 0.7705 |
| linked | redraw | myopic | 29.17% | 52.60% | 1.3887 | 1.1792 |
| linked | redraw | frequentist | 27.78% | 50.93% | 0.9765 | 0.8862 |
| linked | redraw | bayesian | 6.94% | 52.75% | 1.1324 | 1.0018 |
| linked | redraw | priors | 8.33% | 53.30% | 1.1204 | 0.9860 |
| linked | redraw | random | 6.83% | 52.40% | 0.9363 | 0.7485 |
| linked | redraw | hms_static | 6.91% | 51.07% | 0.9369 | 0.7498 |
| linked | redraw | routine_oracle | 50.46% | 50.46% | 0.4998 | 0.4998 |
| linked | redraw | gated_pair_flow_shuffled | 45.14% | 53.62% | 0.8878 | 0.7307 |
| linked | ordinary | gated_pair_flow | 85.65% | 86.14% | 0.2503 | 0.2357 |
| linked | ordinary | gated_pair_ar | 84.95% | 85.79% | 0.2622 | 0.2487 |
| linked | ordinary | pair_flow | 84.14% | 84.84% | 0.3532 | 0.3064 |
| linked | ordinary | pair_ar | 83.10% | 84.78% | 0.3246 | 0.2807 |
| linked | ordinary | flow | 70.25% | 82.47% | 0.4579 | 0.3649 |
| linked | ordinary | ar | 67.82% | 81.34% | 0.4980 | 0.3832 |
| linked | ordinary | nep | 53.24% | 78.65% | 0.6894 | 0.4807 |
| linked | ordinary | nep_gcn | 55.09% | 79.31% | 0.7141 | 0.4977 |
| linked | ordinary | nep_mlp | 54.75% | 78.79% | 0.7073 | 0.4967 |
| linked | ordinary | myopic | 50.00% | 73.61% | 0.9703 | 0.7374 |
| linked | ordinary | frequentist | 35.65% | 59.95% | 0.8171 | 0.7033 |
| linked | ordinary | bayesian | 7.64% | 51.56% | 1.0783 | 0.9521 |
| linked | ordinary | priors | 4.51% | 50.46% | 1.1564 | 1.0299 |
| linked | ordinary | random | 6.48% | 50.58% | 0.9376 | 0.7498 |
| linked | ordinary | hms_static | 5.67% | 49.94% | 0.9386 | 0.7520 |
| linked | ordinary | routine_oracle | 90.97% | 90.97% | 0.1615 | 0.1615 |
| linked | ordinary | gated_pair_flow_shuffled | 82.75% | 86.14% | 0.4098 | 0.3065 |
| independent | redraw | gated_pair_flow | 7.29% | 49.94% | 0.9670 | 0.7875 |
| independent | redraw | gated_pair_ar | 6.94% | 49.62% | 0.9715 | 0.7923 |
| independent | redraw | pair_flow | 7.18% | 50.09% | 1.0318 | 0.8273 |
| independent | redraw | pair_ar | 7.29% | 49.16% | 1.0298 | 0.8247 |
| independent | redraw | flow | 6.25% | 49.02% | 1.0950 | 0.8619 |
| independent | redraw | ar | 6.83% | 49.62% | 1.0357 | 0.8258 |
| independent | redraw | nep | 4.51% | 48.84% | 0.9514 | 0.7758 |
| independent | redraw | nep_gcn | 5.29% | 49.02% | 0.9510 | 0.7764 |
| independent | redraw | nep_mlp | 5.32% | 49.83% | 0.9542 | 0.7807 |
| independent | redraw | myopic | 10.19% | 53.94% | 1.7670 | 1.3839 |
| independent | redraw | frequentist | 11.69% | 54.31% | 1.0728 | 0.9119 |
| independent | redraw | bayesian | 4.86% | 51.71% | 1.1197 | 0.9843 |
| independent | redraw | priors | 5.09% | 50.20% | 1.1589 | 1.0191 |
| independent | redraw | random | 8.99% | 50.26% | 0.9364 | 0.7490 |
| independent | redraw | hms_static | 8.41% | 50.90% | 0.9368 | 0.7500 |
| independent | redraw | routine_oracle | 6.56% | 51.74% | 0.9371 | 0.7489 |
| independent | redraw | gated_pair_flow_shuffled | 6.13% | 49.94% | 0.9527 | 0.7794 |
| independent | ordinary | gated_pair_flow | 36.23% | 78.53% | 0.7849 | 0.5191 |
| independent | ordinary | gated_pair_ar | 36.69% | 79.43% | 0.7876 | 0.5253 |
| independent | ordinary | pair_flow | 31.83% | 76.71% | 0.8397 | 0.5665 |
| independent | ordinary | pair_ar | 34.26% | 78.41% | 0.8228 | 0.5385 |
| independent | ordinary | flow | 35.42% | 78.82% | 0.8383 | 0.5482 |
| independent | ordinary | ar | 37.73% | 80.15% | 0.7892 | 0.5187 |
| independent | ordinary | nep | 41.90% | 80.06% | 0.7663 | 0.5131 |
| independent | ordinary | nep_gcn | 37.04% | 78.44% | 0.7862 | 0.5305 |
| independent | ordinary | nep_mlp | 39.58% | 79.08% | 0.7775 | 0.5244 |
| independent | ordinary | myopic | 28.01% | 74.88% | 1.3975 | 0.8689 |
| independent | ordinary | frequentist | 13.43% | 57.67% | 1.0495 | 0.8314 |
| independent | ordinary | bayesian | 7.06% | 50.81% | 1.0794 | 0.9357 |
| independent | ordinary | priors | 5.56% | 50.23% | 1.1138 | 0.9789 |
| independent | ordinary | random | 6.44% | 49.77% | 0.9372 | 0.7505 |
| independent | ordinary | hms_static | 6.79% | 49.68% | 0.9376 | 0.7518 |
| independent | ordinary | routine_oracle | 49.77% | 82.93% | 0.6947 | 0.4491 |
| independent | ordinary | gated_pair_flow_shuffled | 36.69% | 78.53% | 0.7675 | 0.5115 |

Paired differences in four-check success on linked redraws, in percentage points.

- gated_pair_flow minus gated_pair_ar is -3.24 pp (household bootstrap 95% interval -9.03 to +2.55).
- gated_pair_flow minus pair_flow is -0.69 pp (household bootstrap 95% interval -4.40 to +2.78).
- gated_pair_flow minus pair_ar is -0.46 pp (household bootstrap 95% interval -3.94 to +3.01).
- gated_pair_flow minus flow is +12.96 pp (household bootstrap 95% interval +6.60 to +19.10).
- gated_pair_flow minus ar is +7.64 pp (household bootstrap 95% interval +2.55 to +12.50).
- gated_pair_flow minus nep is +37.50 pp (household bootstrap 95% interval +32.18 to +42.59).
- gated_pair_flow minus nep_gcn is +34.95 pp (household bootstrap 95% interval +29.28 to +40.51).
- gated_pair_flow minus nep_mlp is +38.89 pp (household bootstrap 95% interval +32.41 to +45.14).
- gated_pair_flow minus myopic is +22.45 pp (household bootstrap 95% interval +14.58 to +29.86).
- gated_pair_flow minus frequentist is +23.84 pp (household bootstrap 95% interval +15.51 to +32.18).
- gated_pair_flow minus bayesian is +44.68 pp (household bootstrap 95% interval +38.43 to +50.69).
- gated_pair_flow minus priors is +43.29 pp (household bootstrap 95% interval +37.73 to +48.61).
- gated_pair_flow minus random is +44.79 pp (household bootstrap 95% interval +39.81 to +49.77).
- gated_pair_flow minus hms_static is +44.71 pp (household bootstrap 95% interval +40.01 to +49.42).
- gated_pair_flow minus routine_oracle is +1.16 pp (household bootstrap 95% interval -5.56 to +7.87).
- gated_pair_flow minus gated_pair_flow_shuffled is +6.48 pp (household bootstrap 95% interval +4.40 to +8.80).
