# Four-object search on SGM household routines

val · 24 households · training seeds [41, 42, 43]. All four objects must be found in four furniture inspections chosen before the search.

| Households | Decision | Predictor | Found all four | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | flow | 41.67% | 55.67% | 0.6788 | 0.5949 |
| linked | redraw | ar | 46.76% | 56.13% | 0.6958 | 0.6023 |
| linked | redraw | nep | 13.43% | 53.36% | 0.9427 | 0.7669 |
| linked | redraw | random | 6.79% | 53.36% | 0.9375 | 0.7479 |
| linked | redraw | priors | 7.41% | 44.21% | 1.2361 | 1.1899 |
| linked | redraw | frequentist | 35.65% | 54.63% | 0.8966 | 0.8345 |
| linked | redraw | myopic | 34.26% | 54.40% | 1.2770 | 1.1384 |
| linked | redraw | bayesian | 5.56% | 42.82% | 1.2581 | 1.2160 |
| linked | redraw | hms_static | 4.17% | 54.17% | 0.9362 | 0.7467 |
| linked | redraw | nep_mlp | 9.72% | 47.92% | 0.9500 | 0.7772 |
| linked | redraw | nep_gcn | 17.59% | 50.00% | 0.9332 | 0.7539 |
| linked | redraw | routine_oracle | 50.46% | 50.46% | 0.4986 | 0.4986 |
| linked | redraw | flow_shuffled | 33.33% | 55.67% | 0.9144 | 0.7360 |
| linked | ordinary | flow | 75.00% | 83.80% | 0.4503 | 0.3641 |
| linked | ordinary | ar | 63.89% | 81.71% | 0.5396 | 0.4123 |
| linked | ordinary | nep | 50.00% | 77.20% | 0.7039 | 0.4952 |
| linked | ordinary | random | 6.94% | 50.35% | 0.9339 | 0.7472 |
| linked | ordinary | priors | 8.33% | 50.12% | 1.1295 | 0.9860 |
| linked | ordinary | frequentist | 33.80% | 59.14% | 0.8194 | 0.7053 |
| linked | ordinary | myopic | 46.76% | 72.57% | 1.0340 | 0.7970 |
| linked | ordinary | bayesian | 12.04% | 55.56% | 1.0691 | 0.9409 |
| linked | ordinary | hms_static | 8.33% | 51.50% | 0.9337 | 0.7465 |
| linked | ordinary | nep_mlp | 53.24% | 79.63% | 0.7164 | 0.5035 |
| linked | ordinary | nep_gcn | 54.63% | 79.86% | 0.7324 | 0.5117 |
| linked | ordinary | routine_oracle | 91.67% | 91.67% | 0.1563 | 0.1563 |
| linked | ordinary | flow_shuffled | 66.67% | 83.80% | 0.6085 | 0.4264 |
| independent | redraw | flow | 8.33% | 50.69% | 1.1035 | 0.8664 |
| independent | redraw | ar | 9.26% | 53.70% | 1.0276 | 0.8146 |
| independent | redraw | nep | 3.70% | 52.55% | 0.9479 | 0.7673 |
| independent | redraw | random | 4.17% | 55.90% | 0.9384 | 0.7488 |
| independent | redraw | priors | 6.48% | 58.68% | 1.1801 | 1.0158 |
| independent | redraw | frequentist | 5.56% | 50.12% | 1.1902 | 1.0268 |
| independent | redraw | myopic | 2.78% | 49.31% | 1.9444 | 1.5648 |
| independent | redraw | bayesian | 8.33% | 55.44% | 1.2061 | 1.0549 |
| independent | redraw | hms_static | 5.09% | 50.35% | 0.9386 | 0.7491 |
| independent | redraw | nep_mlp | 4.63% | 48.50% | 0.9566 | 0.7841 |
| independent | redraw | nep_gcn | 6.48% | 49.77% | 0.9510 | 0.7756 |
| independent | redraw | routine_oracle | 9.03% | 48.96% | 0.9372 | 0.7499 |
| independent | redraw | flow_shuffled | 8.33% | 50.69% | 0.9495 | 0.7743 |
| independent | ordinary | flow | 30.56% | 76.85% | 0.8644 | 0.5974 |
| independent | ordinary | ar | 30.56% | 76.50% | 0.8468 | 0.5857 |
| independent | ordinary | nep | 35.19% | 77.78% | 0.8020 | 0.5582 |
| independent | ordinary | random | 3.24% | 48.73% | 0.9372 | 0.7512 |
| independent | ordinary | priors | 4.17% | 50.46% | 1.1065 | 0.9613 |
| independent | ordinary | frequentist | 13.89% | 57.64% | 1.0549 | 0.8422 |
| independent | ordinary | myopic | 25.00% | 70.37% | 1.4445 | 0.9912 |
| independent | ordinary | bayesian | 4.17% | 52.08% | 1.0992 | 0.9462 |
| independent | ordinary | hms_static | 3.24% | 49.07% | 0.9381 | 0.7525 |
| independent | ordinary | nep_mlp | 34.26% | 75.93% | 0.8060 | 0.5635 |
| independent | ordinary | nep_gcn | 35.19% | 76.85% | 0.7975 | 0.5487 |
| independent | ordinary | routine_oracle | 38.89% | 78.01% | 0.7842 | 0.5419 |
| independent | ordinary | flow_shuffled | 35.19% | 76.85% | 0.8147 | 0.5691 |

Paired differences in four-check success on linked redraws, in percentage points.

- Flow minus ar is -5.09 pp (household bootstrap 95% interval -17.13 to +6.94).
- Flow minus nep is +28.24 pp (household bootstrap 95% interval +14.81 to +43.06).
- Flow minus random is +34.88 pp (household bootstrap 95% interval +24.07 to +46.60).
- Flow minus priors is +34.26 pp (household bootstrap 95% interval +22.22 to +44.44).
- Flow minus frequentist is +6.02 pp (household bootstrap 95% interval -20.83 to +31.94).
- Flow minus myopic is +7.41 pp (household bootstrap 95% interval -18.52 to +32.43).
- Flow minus bayesian is +36.11 pp (household bootstrap 95% interval +25.93 to +47.22).
- Flow minus hms_static is +37.50 pp (household bootstrap 95% interval +26.85 to +49.07).
- Flow minus nep_mlp is +31.94 pp (household bootstrap 95% interval +17.59 to +47.69).
- Flow minus nep_gcn is +24.07 pp (household bootstrap 95% interval +11.57 to +37.50).
- Flow minus routine_oracle is -8.80 pp (household bootstrap 95% interval -24.54 to +6.94).
- Flow minus flow_shuffled is +8.33 pp (household bootstrap 95% interval +0.93 to +13.89).
