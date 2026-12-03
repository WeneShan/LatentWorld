# Benchmark 2 Step 3.5 Validation Comparison: V3d (Local-Gate V3b) vs V3b / V3c / V2

48 unseen validation households · seeds [41, 42, 43] · matched 4,000-update budget (`v3d` vs `v3b`).

## Overall 6-Cell Averages

| Predictor | Overall Brier ↓ | Found-All ↑ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ |
|---|---:|---:|---:|---:|---:|
| v3d_flow | 0.8831 | 19.73% | 10.21 | 33.21% | 7.1040 |
| v3d_ar | 0.8874 | 18.98% | 10.28 | 32.93% | 7.0513 |
| v3b_flow | 0.8844 | 19.68% | 10.14 | 33.33% | 7.0351 |
| v3b_ar | 0.8874 | 19.16% | 10.29 | 33.16% | 7.1101 |
| v3c_flow | 0.8864 | 19.68% | 10.28 | 33.02% | 7.2152 |
| v3c_ar | 0.8867 | 19.16% | 10.34 | 33.18% | 7.0922 |

## Per-Cell Comparison

| Family | Decision | Predictor | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linked | redraw | v3d_flow | 22.92% | 0.9191 | 8.59 | 57.93% | 4.4489 | 34.20% | 86.46% | 0.1047 |
| linked | redraw | v3d_ar | 24.31% | 0.9236 | 8.81 | 58.68% | 4.6745 | 32.26% | 87.50% | 0.1515 |
| linked | redraw | v3b_flow | 23.61% | 0.9156 | 8.54 | 59.72% | 4.3220 | 36.12% | 86.11% | 0.1297 |
| linked | redraw | v3b_ar | 23.26% | 0.9226 | 8.85 | 56.94% | 4.7764 | 30.61% | 86.46% | 0.1560 |
| linked | redraw | v3c_flow | 25.00% | 0.9269 | 8.78 | 59.55% | 4.6616 | 30.93% | 88.54% | 0.1317 |
| linked | redraw | v3c_ar | 23.26% | 0.9270 | 8.89 | 55.22% | 4.8986 | 28.18% | 84.03% | 0.1444 |
| linked | redraw | gated_pair_flow | 20.83% | 0.9627 | — | — | — | 16.87% | 90.97% | — |
| linked | redraw | bayesian | 0.00% | 0.9999 | — | — | — | 0.08% | 0.00% | — |
| linked | redraw | routine_oracle | 27.08% | 0.7495 | — | — | — | 100.00% | 100.00% | — |
| linked | ordinary | v3d_flow | 77.43% | 0.3823 | 6.65 | 86.11% | 1.6209 | 56.99% | 87.15% | 0.2340 |
| linked | ordinary | v3d_ar | 75.69% | 0.4028 | 6.72 | 86.81% | 1.6183 | 54.60% | 86.81% | 0.2327 |
| linked | ordinary | v3b_flow | 75.69% | 0.3865 | 6.69 | 85.42% | 1.5621 | 57.42% | 86.11% | 0.2234 |
| linked | ordinary | v3b_ar | 75.69% | 0.4213 | 6.69 | 86.11% | 1.7065 | 51.72% | 86.11% | 0.2687 |
| linked | ordinary | v3c_flow | 75.69% | 0.4047 | 6.65 | 86.81% | 1.6861 | 52.91% | 84.72% | 0.2603 |
| linked | ordinary | v3c_ar | 75.69% | 0.4169 | 6.75 | 84.72% | 1.6991 | 51.66% | 84.03% | 0.2806 |
| linked | ordinary | gated_pair_flow | 75.69% | 0.4511 | — | — | — | 44.14% | 86.11% | — |
| linked | ordinary | bayesian | 54.17% | 0.8630 | — | — | — | 8.42% | 55.56% | — |
| linked | ordinary | routine_oracle | 93.75% | 0.1320 | — | — | — | 100.00% | 100.00% | — |
| mixed | redraw | v3d_flow | 2.78% | 1.0025 | 11.69 | 4.17% | 9.4920 | — | — | 0.0268 |
| mixed | redraw | v3d_ar | 0.69% | 1.0013 | 11.95 | 4.17% | 8.9891 | — | — | 0.0395 |
| mixed | redraw | v3b_flow | 2.78% | 1.0040 | 11.53 | 4.51% | 9.4462 | — | — | 0.0338 |
| mixed | redraw | v3b_ar | 1.39% | 1.0005 | 12.21 | 3.47% | 9.4967 | — | — | 0.0265 |
| mixed | redraw | v3c_flow | 2.78% | 1.0023 | 11.94 | 4.17% | 9.6829 | — | — | 0.0315 |
| mixed | redraw | v3c_ar | 0.69% | 0.9997 | 12.03 | 5.41% | 9.2986 | — | — | 0.0325 |
| mixed | redraw | gated_pair_flow | 4.17% | 0.9990 | — | — | — | — | — | — |
| mixed | redraw | bayesian | 0.14% | 0.9998 | — | — | — | — | — | — |
| mixed | redraw | routine_oracle | 2.43% | 0.9850 | — | — | — | — | — | — |
| mixed | ordinary | v3d_flow | 11.11% | 0.9895 | 9.48 | 35.42% | 6.1308 | — | — | 0.1301 |
| mixed | ordinary | v3d_ar | 9.03% | 0.9932 | 9.42 | 33.33% | 6.3315 | — | — | 0.1435 |
| mixed | ordinary | v3b_flow | 11.81% | 0.9944 | 9.43 | 36.11% | 6.0937 | — | — | 0.1262 |
| mixed | ordinary | v3b_ar | 10.42% | 0.9841 | 9.39 | 35.42% | 6.2008 | — | — | 0.1160 |
| mixed | ordinary | v3c_flow | 9.72% | 0.9866 | 9.53 | 32.29% | 6.1250 | — | — | 0.1203 |
| mixed | ordinary | v3c_ar | 10.42% | 0.9792 | 9.54 | 36.34% | 6.1233 | — | — | 0.1137 |
| mixed | ordinary | gated_pair_flow | 12.50% | 0.9956 | — | — | — | — | — | — |
| mixed | ordinary | bayesian | 15.62% | 0.9489 | — | — | — | — | — | — |
| mixed | ordinary | routine_oracle | 25.00% | 0.8896 | — | — | — | — | — | — |
| independent | redraw | v3d_flow | 0.00% | 1.0009 | 14.98 | 0.00% | 13.7090 | — | — | 0.0138 |
| independent | redraw | v3d_ar | 0.00% | 1.0005 | 14.88 | 0.00% | 13.5510 | — | — | 0.0112 |
| independent | redraw | v3b_flow | 0.00% | 1.0010 | 14.82 | 0.00% | 13.4780 | — | — | 0.0144 |
| independent | redraw | v3b_ar | 0.00% | 1.0003 | 14.97 | 0.00% | 13.6685 | — | — | 0.0088 |
| independent | redraw | v3c_flow | 0.00% | 1.0011 | 14.89 | 0.00% | 13.7668 | — | — | 0.0155 |
| independent | redraw | v3c_ar | 0.00% | 1.0004 | 15.01 | 0.00% | 13.5029 | — | — | 0.0094 |
| independent | redraw | gated_pair_flow | 0.00% | 1.0020 | — | — | — | — | — | — |
| independent | redraw | bayesian | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | redraw | routine_oracle | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | ordinary | v3d_flow | 4.17% | 1.0041 | 9.85 | 15.62% | 7.2221 | — | — | 0.1058 |
| independent | ordinary | v3d_ar | 4.17% | 1.0032 | 9.91 | 14.58% | 7.1431 | — | — | 0.0993 |
| independent | ordinary | v3b_flow | 4.17% | 1.0051 | 9.80 | 14.24% | 7.3088 | — | — | 0.1035 |
| independent | ordinary | v3b_ar | 4.17% | 0.9957 | 9.60 | 17.01% | 6.8118 | — | — | 0.0858 |
| independent | ordinary | v3c_flow | 4.86% | 0.9967 | 9.92 | 15.28% | 7.3687 | — | — | 0.0732 |
| independent | ordinary | v3c_ar | 4.86% | 0.9970 | 9.84 | 17.36% | 7.0305 | — | — | 0.0718 |
| independent | ordinary | gated_pair_flow | 7.29% | 0.9859 | — | — | — | — | — | — |
| independent | ordinary | bayesian | 5.56% | 0.9857 | — | — | — | — | — | — |
| independent | ordinary | routine_oracle | 5.56% | 0.9841 | — | — | — | — | — | — |

## Paired Household-Level Delta (`v3d - v3b`, 16 houses/family × 3 seeds)

| Pair | Cell | Δ Joint Brier (mean ± SE) | Δ Avg Checks (mean ± SE) | Δ Joint NLL (mean ± SE) | Δ Found-All |
|---|---|---:|---:|---:|---:|
| v3d_flow - v3b_flow | linked_redraw | +0.0034 ± 0.0017 | +0.05 ± 0.04 | +0.1269 ± 0.1038 | -0.69% |
| v3d_flow - v3b_flow | linked_ordinary | -0.0042 ± 0.0030 | -0.04 ± 0.05 | +0.0588 ± 0.0519 | +1.74% |
| v3d_flow - v3b_flow | mixed_redraw | -0.0015 ± 0.0006 | +0.16 ± 0.14 | +0.0459 ± 0.1212 | +0.00% |
| v3d_flow - v3b_flow | mixed_ordinary | -0.0049 ± 0.0025 | +0.05 ± 0.10 | +0.0371 ± 0.1118 | -0.69% |
| v3d_flow - v3b_flow | independent_redraw | -0.0001 ± 0.0001 | +0.16 ± 0.18 | +0.2311 ± 0.1370 | +0.00% |
| v3d_flow - v3b_flow | independent_ordinary | -0.0010 ± 0.0013 | +0.05 ± 0.09 | -0.0867 ± 0.1164 | +0.00% |
| v3d_ar - v3b_ar | linked_redraw | +0.0010 ± 0.0026 | -0.04 ± 0.12 | -0.1019 ± 0.1273 | +1.04% |
| v3d_ar - v3b_ar | linked_ordinary | -0.0185 ± 0.0059 | +0.03 ± 0.06 | -0.0882 ± 0.0258 | +0.00% |
| v3d_ar - v3b_ar | mixed_redraw | +0.0009 ± 0.0004 | -0.26 ± 0.21 | -0.5076 ± 0.1527 | -0.69% |
| v3d_ar - v3b_ar | mixed_ordinary | +0.0091 ± 0.0051 | +0.03 ± 0.15 | +0.1308 ± 0.0825 | -1.39% |
| v3d_ar - v3b_ar | independent_redraw | +0.0002 ± 0.0001 | -0.10 ± 0.24 | -0.1175 ± 0.1453 | +0.00% |
| v3d_ar - v3b_ar | independent_ordinary | +0.0074 ± 0.0028 | +0.31 ± 0.13 | +0.3313 ± 0.1722 | +0.00% |
