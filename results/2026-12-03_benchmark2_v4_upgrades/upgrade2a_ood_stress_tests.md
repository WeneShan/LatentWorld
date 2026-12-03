# Upgrade 2A: Frozen-Weight OOD Stress Tests (Zero Retraining · 96 Unseen Houses per Regime · 3 Seeds)

All neural models (`v4_flow`, `v4_ar`, `v3d_flow`, `gated_pair_flow`) were trained ONLY at `r = 0.20, p_follow = 1.0`.
All models (including `chow_liu_forest` and `bayesian`) are evaluated frozen under the misspecified assumption `r = 0.20` (never told test perturbations).

## Regime 1: Misspecified Slow Redraw (`r_true = 0.05` vs assumed `0.20`)

| Predictor | 6-Cell Brier ↓ | 6-Cell FA ↑ | 6-Cell Checks ↓ | 6-Cell Hit@4 ↑ | 6-Cell NLL ↓ | `linked_ord` Brier | `mixed_ord` Brier / FA / NLL | `indep_ord` Brier |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| v4_flow | 0.7723 | 35.62% | 9.60 | 47.42% | 6.1642 | 0.2281 | 0.6306 / 61.11% / 2.59 | 0.8398 |
| v4_ar | 0.7797 | 35.04% | 9.66 | 46.98% | 6.2616 | 0.2551 | 0.6431 / 59.90% / 2.75 | 0.8497 |
| v3d_flow | 0.7775 | 34.84% | 9.71 | 46.39% | 6.2553 | 0.2564 | 0.6338 / 60.76% / 2.71 | 0.8481 |
| gated_pair_flow | 0.8107 | 31.83% | 10.15 | 42.53% | 6.9654 | 0.3189 | 0.6536 / 52.43% / 2.90 | 0.8949 |
| chow_liu_forest | 0.8048 | 28.98% | 10.16 | 36.25% | 6.9858 | 0.3066 | 0.6631 / 56.60% / 2.86 | 0.8711 |
| bayesian | 0.9202 | 32.07% | 11.05 | 38.45% | 8.3908 | 0.8103 | 0.8362 / 70.83% / 3.24 | 0.8752 |

Mixed-only hidden-edge AUROC / AUPRC: `chow_liu_MI`=0.5893/0.5237, `v4_flow_gate`=0.6049/0.4965, `v4_ar_gate`=0.6108/0.5035, `v3d_flow_gate`=0.6066/0.4971, `gated_pair_flow_gate`=0.5144/0.4199

## Regime 2: Misspecified Fast Redraw (`r_true = 0.40` vs assumed `0.20`)

| Predictor | 6-Cell Brier ↓ | 6-Cell FA ↑ | 6-Cell Checks ↓ | 6-Cell Hit@4 ↑ | 6-Cell NLL ↓ | `linked_ord` Brier | `mixed_ord` Brier / FA / NLL | `indep_ord` Brier |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| v4_flow | 0.9378 | 13.59% | 11.08 | 24.58% | 8.3839 | 0.7142 | 0.9968 / 10.42% / 8.79 | 1.0223 |
| v4_ar | 0.9341 | 13.82% | 11.02 | 25.33% | 8.3381 | 0.7057 | 0.9912 / 11.28% / 8.45 | 1.0147 |
| v3d_flow | 0.9380 | 13.77% | 11.05 | 25.48% | 8.5274 | 0.7242 | 0.9921 / 11.11% / 8.81 | 1.0178 |
| gated_pair_flow | 0.9566 | 12.87% | 11.41 | 20.32% | 9.1886 | 0.7728 | 0.9967 / 8.33% / 8.97 | 1.0223 |
| chow_liu_forest | 0.9721 | 9.68% | 11.66 | 15.61% | 9.7274 | 0.7553 | 1.0375 / 5.90% / 9.20 | 1.0665 |
| bayesian | 0.9922 | 5.15% | 13.41 | 8.07% | 11.5932 | 0.9479 | 0.9958 / 5.90% / 10.39 | 1.0101 |

Mixed-only hidden-edge AUROC / AUPRC: `chow_liu_MI`=0.5919/0.5643, `v4_flow_gate`=0.6996/0.6238, `v4_ar_gate`=0.7081/0.6446, `v3d_flow_gate`=0.6852/0.5866, `gated_pair_flow_gate`=0.4887/0.3997

## Regime 3: Imperfect Stochastic Coupling (`p_follow = 0.80`, 20% breakaway, `r = 0.20`)

| Predictor | 6-Cell Brier ↓ | 6-Cell FA ↑ | 6-Cell Checks ↓ | 6-Cell Hit@4 ↑ | 6-Cell NLL ↓ | `linked_ord` Brier | `mixed_ord` Brier / FA / NLL | `indep_ord` Brier |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| v4_flow | 0.9532 | 12.24% | 11.45 | 21.12% | 9.1029 | 0.7603 | 0.9529 / 18.23% / 6.42 | 0.9931 |
| v4_ar | 0.9515 | 12.09% | 11.43 | 20.63% | 9.0312 | 0.7694 | 0.9500 / 18.75% / 6.37 | 0.9845 |
| v3d_flow | 0.9530 | 11.98% | 11.44 | 20.64% | 9.1848 | 0.7647 | 0.9515 / 18.23% / 6.46 | 0.9889 |
| gated_pair_flow | 0.9639 | 11.17% | 11.73 | 18.64% | 9.5295 | 0.7909 | 0.9796 / 13.19% / 7.09 | 1.0020 |
| chow_liu_forest | 0.9774 | 8.30% | 11.91 | 16.22% | 10.0818 | 0.7923 | 1.0145 / 7.29% / 7.62 | 1.0519 |
| bayesian | 0.9737 | 10.56% | 12.28 | 17.79% | 10.0612 | 0.9135 | 0.9551 / 17.53% / 6.61 | 0.9738 |

Mixed-only hidden-edge AUROC / AUPRC: `chow_liu_MI`=0.5692/0.4902, `v4_flow_gate`=0.6202/0.5099, `v4_ar_gate`=0.6231/0.5180, `v3d_flow_gate`=0.6157/0.5046, `gated_pair_flow_gate`=0.5068/0.4046

