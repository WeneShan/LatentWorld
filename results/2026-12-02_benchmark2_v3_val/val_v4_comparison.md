# Benchmark 2 V4 Validation Comparison (Pre-Prop Local Gate + n_eff + Soft BP + 50/50 Unary)

48 unseen validation households · seeds [41, 42, 43] · matched 4,000-update budget.

## Overall 6-Cell & Ordinary-3-Cell Averages

| Predictor | 6-Cell Brier ↓ | Ord-3 Brier ↓ | Found-All ↑ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| v4_flow | 0.8839 | 0.7890 | 20.14% | 10.23 | 32.83% | 7.0169 |
| v4_ar | 0.8829 | 0.7920 | 19.73% | 10.26 | 33.21% | 6.9825 |
| v3d_flow | 0.8831 | 0.7920 | 19.73% | 10.21 | 33.21% | 7.1040 |
| v3d_ar | 0.8874 | 0.7997 | 18.98% | 10.28 | 32.93% | 7.0513 |
| v3b_flow | 0.8844 | 0.7953 | 19.68% | 10.14 | 33.33% | 7.0351 |
| v3b_ar | 0.8874 | 0.8004 | 19.16% | 10.29 | 33.16% | 7.1101 |

## Per-Cell Comparison

| Family | Decision | Predictor | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linked | redraw | v4_flow | 28.47% | 0.9326 | 8.78 | 59.84% | 4.6416 | 36.92% | 91.32% | 0.2109 |
| linked | redraw | v4_ar | 25.69% | 0.9199 | 8.72 | 60.42% | 4.5073 | 34.26% | 88.19% | 0.1449 |
| linked | redraw | v3d_flow | 22.92% | 0.9191 | 8.59 | 57.93% | 4.4489 | 34.20% | 86.46% | 0.1047 |
| linked | redraw | v3d_ar | 24.31% | 0.9236 | 8.81 | 58.68% | 4.6745 | 32.26% | 87.50% | 0.1515 |
| linked | redraw | v3b_flow | 23.61% | 0.9156 | 8.54 | 59.72% | 4.3220 | 36.12% | 86.11% | 0.1297 |
| linked | redraw | v3b_ar | 23.26% | 0.9226 | 8.85 | 56.94% | 4.7764 | 30.61% | 86.46% | 0.1560 |
| linked | redraw | gated_pair_flow | 20.83% | 0.9627 | — | — | — | 16.87% | 90.97% | — |
| linked | redraw | bayesian | 0.00% | 0.9999 | — | — | — | 0.08% | 0.00% | — |
| linked | redraw | routine_oracle | 27.08% | 0.7495 | — | — | — | 100.00% | 100.00% | — |
| linked | ordinary | v4_flow | 75.69% | 0.3613 | 6.72 | 84.72% | 1.5160 | 59.82% | 86.11% | 0.1795 |
| linked | ordinary | v4_ar | 76.39% | 0.3821 | 6.66 | 84.49% | 1.5212 | 57.65% | 86.81% | 0.1962 |
| linked | ordinary | v3d_flow | 77.43% | 0.3823 | 6.65 | 86.11% | 1.6209 | 56.99% | 87.15% | 0.2340 |
| linked | ordinary | v3d_ar | 75.69% | 0.4028 | 6.72 | 86.81% | 1.6183 | 54.60% | 86.81% | 0.2327 |
| linked | ordinary | v3b_flow | 75.69% | 0.3865 | 6.69 | 85.42% | 1.5621 | 57.42% | 86.11% | 0.2234 |
| linked | ordinary | v3b_ar | 75.69% | 0.4213 | 6.69 | 86.11% | 1.7065 | 51.72% | 86.11% | 0.2687 |
| linked | ordinary | gated_pair_flow | 75.69% | 0.4511 | — | — | — | 44.14% | 86.11% | — |
| linked | ordinary | bayesian | 54.17% | 0.8630 | — | — | — | 8.42% | 55.56% | — |
| linked | ordinary | routine_oracle | 93.75% | 0.1320 | — | — | — | 100.00% | 100.00% | — |
| mixed | redraw | v4_flow | 1.39% | 1.0034 | 11.61 | 3.47% | 8.9551 | — | — | 0.0450 |
| mixed | redraw | v4_ar | 1.39% | 1.0010 | 12.04 | 4.17% | 9.0064 | — | — | 0.0328 |
| mixed | redraw | v3d_flow | 2.78% | 1.0025 | 11.69 | 4.17% | 9.4920 | — | — | 0.0268 |
| mixed | redraw | v3d_ar | 0.69% | 1.0013 | 11.95 | 4.17% | 8.9891 | — | — | 0.0395 |
| mixed | redraw | v3b_flow | 2.78% | 1.0040 | 11.53 | 4.51% | 9.4462 | — | — | 0.0338 |
| mixed | redraw | v3b_ar | 1.39% | 1.0005 | 12.21 | 3.47% | 9.4967 | — | — | 0.0265 |
| mixed | redraw | gated_pair_flow | 4.17% | 0.9990 | — | — | — | — | — | — |
| mixed | redraw | bayesian | 0.14% | 0.9998 | — | — | — | — | — | — |
| mixed | redraw | routine_oracle | 2.43% | 0.9850 | — | — | — | — | — | — |
| mixed | ordinary | v4_flow | 11.11% | 0.9987 | 9.54 | 34.38% | 6.1802 | — | — | 0.1535 |
| mixed | ordinary | v4_ar | 10.76% | 0.9900 | 9.44 | 35.07% | 6.1767 | — | — | 0.1328 |
| mixed | ordinary | v3d_flow | 11.11% | 0.9895 | 9.48 | 35.42% | 6.1308 | — | — | 0.1301 |
| mixed | ordinary | v3d_ar | 9.03% | 0.9932 | 9.42 | 33.33% | 6.3315 | — | — | 0.1435 |
| mixed | ordinary | v3b_flow | 11.81% | 0.9944 | 9.43 | 36.11% | 6.0937 | — | — | 0.1262 |
| mixed | ordinary | v3b_ar | 10.42% | 0.9841 | 9.39 | 35.42% | 6.2008 | — | — | 0.1160 |
| mixed | ordinary | gated_pair_flow | 12.50% | 0.9956 | — | — | — | — | — | — |
| mixed | ordinary | bayesian | 15.62% | 0.9489 | — | — | — | — | — | — |
| mixed | ordinary | routine_oracle | 25.00% | 0.8896 | — | — | — | — | — | — |
| independent | redraw | v4_flow | 0.00% | 1.0008 | 14.88 | 0.00% | 13.6589 | — | — | 0.0133 |
| independent | redraw | v4_ar | 0.00% | 1.0003 | 14.85 | 0.17% | 13.4856 | — | — | 0.0094 |
| independent | redraw | v3d_flow | 0.00% | 1.0009 | 14.98 | 0.00% | 13.7090 | — | — | 0.0138 |
| independent | redraw | v3d_ar | 0.00% | 1.0005 | 14.88 | 0.00% | 13.5510 | — | — | 0.0112 |
| independent | redraw | v3b_flow | 0.00% | 1.0010 | 14.82 | 0.00% | 13.4780 | — | — | 0.0144 |
| independent | redraw | v3b_ar | 0.00% | 1.0003 | 14.97 | 0.00% | 13.6685 | — | — | 0.0088 |
| independent | redraw | gated_pair_flow | 0.00% | 1.0020 | — | — | — | — | — | — |
| independent | redraw | bayesian | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | redraw | routine_oracle | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | ordinary | v4_flow | 4.17% | 1.0070 | 9.85 | 14.58% | 7.1494 | — | — | 0.1191 |
| independent | ordinary | v4_ar | 4.17% | 1.0038 | 9.84 | 14.93% | 7.1977 | — | — | 0.1014 |
| independent | ordinary | v3d_flow | 4.17% | 1.0041 | 9.85 | 15.62% | 7.2221 | — | — | 0.1058 |
| independent | ordinary | v3d_ar | 4.17% | 1.0032 | 9.91 | 14.58% | 7.1431 | — | — | 0.0993 |
| independent | ordinary | v3b_flow | 4.17% | 1.0051 | 9.80 | 14.24% | 7.3088 | — | — | 0.1035 |
| independent | ordinary | v3b_ar | 4.17% | 0.9957 | 9.60 | 17.01% | 6.8118 | — | — | 0.0858 |
| independent | ordinary | gated_pair_flow | 7.29% | 0.9859 | — | — | — | — | — | — |
| independent | ordinary | bayesian | 5.56% | 0.9857 | — | — | — | — | — | — |
| independent | ordinary | routine_oracle | 5.56% | 0.9841 | — | — | — | — | — | — |

## Paired Household-Level Delta (`v4 - v3d`, 16 houses/family × 3 seeds)

| Pair | Cell | Δ Joint Brier (mean ± SE) | Δ Avg Checks (mean ± SE) | Δ Joint NLL (mean ± SE) | Δ Found-All |
|---|---|---:|---:|---:|---:|
| v4_flow - v3d_flow | linked_redraw | +0.0135 ± 0.0093 | +0.19 ± 0.11 | +0.1927 ± 0.1683 | +5.56% |
| v4_flow - v3d_flow | linked_ordinary | -0.0210 ± 0.0090 | +0.07 ± 0.10 | -0.1049 ± 0.1461 | -1.74% |
| v4_flow - v3d_flow | mixed_redraw | +0.0008 ± 0.0007 | -0.08 ± 0.23 | -0.5369 ± 0.2536 | -1.39% |
| v4_flow - v3d_flow | mixed_ordinary | +0.0092 ± 0.0054 | +0.06 ± 0.10 | +0.0494 ± 0.2424 | +0.00% |
| v4_flow - v3d_flow | independent_redraw | -0.0001 ± 0.0001 | -0.10 ± 0.24 | -0.0501 ± 0.2458 | +0.00% |
| v4_flow - v3d_flow | independent_ordinary | +0.0028 ± 0.0029 | +0.00 ± 0.13 | -0.0728 ± 0.1703 | +0.00% |
| v4_ar - v3d_ar | linked_redraw | -0.0037 ± 0.0042 | -0.10 ± 0.12 | -0.1672 ± 0.1354 | +1.39% |
| v4_ar - v3d_ar | linked_ordinary | -0.0208 ± 0.0096 | -0.06 ± 0.04 | -0.0971 ± 0.0775 | +0.69% |
| v4_ar - v3d_ar | mixed_redraw | -0.0003 ± 0.0008 | +0.09 ± 0.18 | +0.0173 ± 0.2024 | +0.69% |
| v4_ar - v3d_ar | mixed_ordinary | -0.0032 ± 0.0062 | +0.02 ± 0.10 | -0.1548 ± 0.1069 | +1.74% |
| v4_ar - v3d_ar | independent_redraw | -0.0002 ± 0.0001 | -0.02 ± 0.17 | -0.0654 ± 0.1571 | +0.00% |
| v4_ar - v3d_ar | independent_ordinary | +0.0007 ± 0.0030 | -0.07 ± 0.11 | +0.0546 ± 0.1544 | +0.00% |
