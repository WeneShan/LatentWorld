# Upgrade 1 Part A: Online Smoothed Chow-Liu Forest, V4 Shuffled-Marginal Control & Hidden-Edge Detection (192 Test Houses)

Chow-Liu Forest val-locked config (`48 val houses`): `alpha=0.15, mi_thresh=0.05, beta=1.5, use_partial=False` (val Brier=0.9086).

## 1. Overall 6-Cell Macro Averages (192 Unseen Test Houses · 3 Seeds)

| Predictor | 6-Cell Brier ↓ | Ord-3 Brier ↓ | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | Hit@4 ↑ | Joint NLL ↓ | Mean ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4_flow | 0.8914 | 0.8050 | 20.41% | 47.49% | 10.34 | 0.2791 | 0.3822 | 35.15% | 7.2249 | 0.0711 |
| v4_ar | 0.8904 | 0.8067 | 20.50% | 47.80% | 10.29 | 0.2798 | 0.3831 | 35.45% | 7.1415 | 0.0724 |
| chow_liu_forest | 0.9218 | 0.8511 | 15.56% | 47.44% | 10.87 | 0.2113 | 0.3186 | 25.10% | 8.2175 | 0.0809 |
| v4_flow_shuffled | 0.9163 | 0.8328 | 16.92% | 48.37% | 11.92 | 0.2108 | 0.3064 | 24.23% | 9.3656 | 0.0634 |
| v4_ar_shuffled | 0.9194 | 0.8391 | 16.72% | 48.60% | 11.94 | 0.2071 | 0.3031 | 23.65% | 9.3190 | 0.0675 |
| v3d_flow | 0.8959 | 0.8143 | 19.65% | 46.70% | 10.28 | 0.2739 | 0.3781 | 34.74% | 7.2232 | 0.0728 |
| v3b_flow | 0.8954 | 0.8135 | 19.71% | 46.56% | 10.33 | 0.2748 | 0.3786 | 35.32% | 7.2696 | 0.0711 |

## 2. Per-Cell Comparison (V4 vs Online Chow-Liu Forest vs V4 Shuffled Marginals)

| Family | Decision | Predictor | Found-All ↑ | Avg Checks ↓ | MRR ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ | Valid Mass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linked | redraw | v4_flow | 18.40% | 9.20 | 0.3518 | 57.29% | 0.9329 | 5.1894 | 0.1011 | 37.67% |
| linked | redraw | v4_ar | 19.18% | 9.06 | 0.3584 | 59.23% | 0.9244 | 5.0321 | 0.1104 | 35.52% |
| linked | redraw | chow_liu_forest | 7.41% | 9.90 | 0.1724 | 26.01% | 0.9740 | 6.1587 | 0.0445 | 6.56% |
| linked | redraw | v4_flow_shuffled | 3.32% | 14.79 | 0.0459 | 5.20% | 0.9998 | 12.7598 | 0.0272 | 0.88% |
| linked | redraw | v4_ar_shuffled | 2.46% | 14.79 | 0.0354 | 4.17% | 0.9993 | 12.7700 | 0.0186 | 0.52% |
| linked | ordinary | v4_flow | 65.28% | 7.34 | 0.7137 | 76.22% | 0.5283 | 2.6275 | 0.1568 | 54.36% |
| linked | ordinary | v4_ar | 65.28% | 7.38 | 0.7171 | 76.49% | 0.5383 | 2.6540 | 0.1727 | 52.76% |
| linked | ordinary | chow_liu_forest | 59.64% | 8.03 | 0.6498 | 68.58% | 0.6004 | 3.6380 | 0.1745 | 41.21% |
| linked | ordinary | v4_flow_shuffled | 61.37% | 8.23 | 0.6582 | 69.48% | 0.6149 | 4.1007 | 0.2379 | 38.57% |
| linked | ordinary | v4_ar_shuffled | 61.20% | 8.25 | 0.6557 | 69.01% | 0.6356 | 4.1652 | 0.2604 | 35.41% |
| mixed | redraw | v4_flow | 2.08% | 12.25 | 0.0501 | 6.17% | 0.9994 | 9.9109 | 0.0329 | — |
| mixed | redraw | v4_ar | 2.17% | 11.99 | 0.0502 | 6.06% | 0.9979 | 9.5676 | 0.0185 | — |
| mixed | redraw | chow_liu_forest | 0.61% | 12.73 | 0.0192 | 1.58% | 1.0005 | 10.8504 | 0.0198 | — |
| mixed | redraw | v4_flow_shuffled | 0.73% | 14.95 | 0.0100 | 1.00% | 0.9997 | 13.4721 | 0.0033 | — |
| mixed | redraw | v4_ar_shuffled | 0.23% | 15.08 | 0.0048 | 0.42% | 0.9998 | 13.3696 | 0.0016 | — |
| mixed | ordinary | v4_flow | 26.30% | 8.53 | 0.3856 | 50.58% | 0.8857 | 4.9034 | 0.0415 | — |
| mixed | ordinary | v4_ar | 26.30% | 8.47 | 0.3827 | 49.54% | 0.8857 | 4.9728 | 0.0494 | — |
| mixed | ordinary | chow_liu_forest | 21.09% | 8.88 | 0.3242 | 41.49% | 0.9220 | 5.6786 | 0.1001 | — |
| mixed | ordinary | v4_flow_shuffled | 26.13% | 9.06 | 0.3741 | 47.69% | 0.8935 | 5.5312 | 0.0612 | — |
| mixed | ordinary | v4_ar_shuffled | 26.48% | 9.08 | 0.3720 | 46.92% | 0.8956 | 5.6713 | 0.0829 | — |
| independent | redraw | v4_flow | 0.09% | 14.86 | 0.0036 | 0.35% | 1.0010 | 13.4508 | 0.0144 | — |
| independent | redraw | v4_ar | 0.00% | 15.02 | 0.0022 | 0.02% | 1.0004 | 13.3255 | 0.0108 | — |
| independent | redraw | chow_liu_forest | 0.02% | 15.03 | 0.0024 | 0.09% | 1.0028 | 13.9900 | 0.0178 | — |
| independent | redraw | v4_flow_shuffled | 0.06% | 14.89 | 0.0025 | 0.17% | 0.9998 | 13.5113 | 0.0031 | — |
| independent | redraw | v4_ar_shuffled | 0.00% | 14.89 | 0.0021 | 0.05% | 0.9997 | 13.2353 | 0.0036 | — |
| independent | ordinary | v4_flow | 10.33% | 9.88 | 0.1700 | 20.31% | 1.0012 | 7.2672 | 0.0802 | — |
| independent | ordinary | v4_ar | 10.07% | 9.79 | 0.1683 | 21.35% | 0.9960 | 7.2971 | 0.0727 | — |
| independent | ordinary | chow_liu_forest | 4.60% | 10.67 | 0.0999 | 12.85% | 1.0309 | 8.9895 | 0.1289 | — |
| independent | ordinary | v4_flow_shuffled | 9.90% | 9.58 | 0.1743 | 21.85% | 0.9901 | 6.8185 | 0.0480 | — |
| independent | ordinary | v4_ar_shuffled | 9.98% | 9.57 | 0.1727 | 21.31% | 0.9862 | 6.7030 | 0.0377 | — |

## 3. Paired 192-Household 95% Confidence Intervals (Mean ± 1.96·SE)

| Comparison | Cell | Δ Joint Brier (95% CI) | Δ Found-All (95% CI) | Δ Avg Checks (95% CI) | Δ Joint NLL (95% CI) |
|---|---|---:|---:|---:|---:|
| v4_flow - chow_liu_forest | ALL 6-CELL | -0.0304 ± 0.0087 | +4.85% ± 1.49% | -0.53 ± 0.13 | -0.9927 ± 0.1892 |
| v4_flow - chow_liu_forest | linked_redraw | -0.0411 ± 0.0259 | +10.99% ± 5.37% | -0.70 ± 0.34 | -0.9693 ± 0.4622 |
| v4_flow - chow_liu_forest | linked_ordinary | -0.0721 ± 0.0272 | +5.64% ± 3.86% | -0.69 ± 0.28 | -1.0105 ± 0.3399 |
| v4_flow - chow_liu_forest | mixed_ordinary | -0.0363 ± 0.0277 | +5.21% ± 4.54% | -0.35 ± 0.22 | -0.7752 ± 0.3434 |
| v4_flow - chow_liu_forest | independent_ordinary | -0.0298 ± 0.0141 | +5.73% ± 3.15% | -0.79 ± 0.25 | -1.7223 ± 0.4629 |
| v4_ar - chow_liu_forest | ALL 6-CELL | -0.0313 ± 0.0084 | +4.94% ± 1.47% | -0.59 ± 0.13 | -1.0760 ± 0.1818 |
| v4_ar - chow_liu_forest | linked_redraw | -0.0496 ± 0.0225 | +11.77% ± 4.95% | -0.84 ± 0.33 | -1.1265 ± 0.4266 |
| v4_ar - chow_liu_forest | linked_ordinary | -0.0621 ± 0.0256 | +5.64% ± 3.80% | -0.65 ± 0.26 | -0.9840 ± 0.3352 |
| v4_ar - chow_liu_forest | mixed_ordinary | -0.0363 ± 0.0296 | +5.21% ± 4.42% | -0.41 ± 0.20 | -0.7059 ± 0.3564 |
| v4_ar - chow_liu_forest | independent_ordinary | -0.0350 ± 0.0139 | +5.47% ± 3.11% | -0.88 ± 0.25 | -1.6924 ± 0.4689 |
| v4_flow - v4_flow_shuffled | ALL 6-CELL | -0.0249 ± 0.0071 | +3.50% ± 1.06% | -1.57 ± 0.23 | -2.1407 ± 0.3194 |
| v4_flow - v4_flow_shuffled | linked_redraw | -0.0669 ± 0.0229 | +15.09% ± 3.67% | -5.59 ± 0.37 | -7.5705 ± 0.4551 |
| v4_flow - v4_flow_shuffled | linked_ordinary | -0.0866 ± 0.0171 | +3.91% ± 2.38% | -0.89 ± 0.26 | -1.4731 ± 0.3614 |
| v4_flow - v4_flow_shuffled | mixed_ordinary | -0.0078 ± 0.0086 | +0.17% ± 1.77% | -0.53 ± 0.18 | -0.6278 ± 0.2599 |
| v4_flow - v4_flow_shuffled | independent_ordinary | +0.0111 ± 0.0043 | +0.43% ± 1.40% | +0.30 ± 0.17 | +0.4487 ± 0.3417 |
| v4_ar - v4_ar_shuffled | ALL 6-CELL | -0.0289 ± 0.0074 | +3.78% ± 1.08% | -1.65 ± 0.23 | -2.1775 ± 0.3328 |
| v4_ar - v4_ar_shuffled | linked_redraw | -0.0750 ± 0.0201 | +16.73% ± 3.63% | -5.72 ± 0.41 | -7.7378 ± 0.4698 |
| v4_ar - v4_ar_shuffled | linked_ordinary | -0.0973 ± 0.0185 | +4.08% ± 1.80% | -0.86 ± 0.27 | -1.5111 ± 0.3458 |
| v4_ar - v4_ar_shuffled | mixed_ordinary | -0.0099 ± 0.0086 | -0.17% ± 1.83% | -0.61 ± 0.21 | -0.6985 ± 0.3247 |
| v4_ar - v4_ar_shuffled | independent_ordinary | +0.0098 ± 0.0039 | +0.09% ± 1.12% | +0.22 ± 0.17 | +0.5941 ± 0.3079 |

## 4. Offline Unsupervised Hidden-Edge Detection AUROC & AUPRC (192 Test Houses)

Measures whether unsupervised edge scores recover true coupled pairs, both across all 192 houses AND **strictly within the 64 `mixed` houses** (where household-level cues cannot separate coupled vs uncoupled edges).

| Score | All Houses AUROC / AUPRC | Mixed-Only AUROC / AUPRC | Mixed t=9/10 AUROC | Mixed t=29/30 AUROC | Mixed t=59/60 AUROC |
|---|---:|---:|---:|---:|---:|
| chow_liu_MI | 0.5941 / 0.6084 | **0.5833 / 0.5411** | 0.5115 | 0.5973 | 0.7194 |
| v4_flow (g_ij) | 0.8427 / 0.8549 | **0.6888 / 0.5961** | 0.5704 | 0.7010 | 0.7984 |
| v4_flow (|g*R|) | 0.8523 / 0.8615 | **0.7236 / 0.6445** | 0.5820 | 0.7359 | 0.8515 |
| v4_ar (g_ij) | 0.8442 / 0.8579 | **0.6967 / 0.6093** | 0.5652 | 0.7092 | 0.8194 |
| v4_ar (|g*R|) | 0.8522 / 0.8638 | **0.7292 / 0.6546** | 0.5787 | 0.7411 | 0.8679 |
| v3d_flow (g_ij) | 0.8440 / 0.8551 | **0.6743 / 0.5764** | 0.5687 | 0.6916 | 0.7679 |
| v3d_flow (|g*R|) | 0.8544 / 0.8604 | **0.7172 / 0.6312** | 0.5831 | 0.7337 | 0.8359 |
| v3b_flow (g_ij) | 0.8478 / 0.8622 | **0.6397 / 0.5462** | 0.5557 | 0.6618 | 0.7292 |
| v3b_flow (|g*R|) | 0.8587 / 0.8654 | **0.6959 / 0.6087** | 0.5740 | 0.7146 | 0.8174 |
| v2_gated_pair_flow (g_ij) | 0.6060 / 0.6226 | **0.4947 / 0.4047** | 0.4914 | 0.4976 | 0.4892 |
| v2_gated_pair_flow (|g*R|) | 0.7609 / 0.7532 | **0.6495 / 0.5391** | 0.5645 | 0.6940 | 0.6949 |
