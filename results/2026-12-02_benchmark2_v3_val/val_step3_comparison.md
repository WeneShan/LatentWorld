# Benchmark 2 Step 3 Validation Comparison: V3c (Lag 1-2 + Period Gate) & V3b-6k vs V3b / V3a / V2

48 unseen validation households · seeds [41, 42, 43].

| Family | Decision | Predictor | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linked | redraw | v3c_flow | 25.00% | 0.9269 | 8.78 | 59.55% | 4.6616 | 30.93% | 88.54% | 0.1317 |
| linked | redraw | v3c_ar | 23.26% | 0.9270 | 8.89 | 55.22% | 4.8986 | 28.18% | 84.03% | 0.1444 |
| linked | redraw | v3b_6k_flow | 23.61% | 0.9156 | 8.54 | 59.72% | 4.3220 | 36.12% | 86.11% | 0.1297 |
| linked | redraw | v3b_6k_ar | 24.31% | 0.9123 | 8.87 | 57.12% | 4.7245 | 34.08% | 87.15% | 0.1390 |
| linked | redraw | v3b_flow | 23.61% | 0.9156 | 8.54 | 59.72% | 4.3220 | 36.12% | 86.11% | 0.1297 |
| linked | redraw | v3b_ar | 23.26% | 0.9226 | 8.85 | 56.94% | 4.7764 | 30.61% | 86.46% | 0.1560 |
| linked | redraw | v3a_flow | 20.49% | 0.9479 | 9.25 | 47.92% | 5.3761 | 20.06% | 87.15% | 0.1223 |
| linked | redraw | gated_pair_flow | 20.83% | 0.9627 | — | — | — | 16.87% | 90.97% | — |
| linked | redraw | bayesian | 0.00% | 0.9999 | — | — | — | 0.08% | 0.00% | — |
| linked | redraw | routine_oracle | 27.08% | 0.7495 | — | — | — | 100.00% | 100.00% | — |
| linked | ordinary | v3c_flow | 75.69% | 0.4047 | 6.65 | 86.81% | 1.6861 | 52.91% | 84.72% | 0.2603 |
| linked | ordinary | v3c_ar | 75.69% | 0.4169 | 6.75 | 84.72% | 1.6991 | 51.66% | 84.03% | 0.2806 |
| linked | ordinary | v3b_6k_flow | 75.69% | 0.3865 | 6.69 | 85.42% | 1.5621 | 57.42% | 86.11% | 0.2234 |
| linked | ordinary | v3b_6k_ar | 75.69% | 0.3890 | 6.72 | 85.42% | 1.6721 | 56.89% | 86.11% | 0.2388 |
| linked | ordinary | v3b_flow | 75.69% | 0.3865 | 6.69 | 85.42% | 1.5621 | 57.42% | 86.11% | 0.2234 |
| linked | ordinary | v3b_ar | 75.69% | 0.4213 | 6.69 | 86.11% | 1.7065 | 51.72% | 86.11% | 0.2687 |
| linked | ordinary | v3a_flow | 75.69% | 0.4225 | 6.69 | 86.11% | 1.6828 | 48.46% | 86.11% | 0.2775 |
| linked | ordinary | gated_pair_flow | 75.69% | 0.4511 | — | — | — | 44.14% | 86.11% | — |
| linked | ordinary | bayesian | 54.17% | 0.8630 | — | — | — | 8.42% | 55.56% | — |
| linked | ordinary | routine_oracle | 93.75% | 0.1320 | — | — | — | 100.00% | 100.00% | — |
| mixed | redraw | v3c_flow | 2.78% | 1.0023 | 11.94 | 4.17% | 9.6829 | — | — | 0.0315 |
| mixed | redraw | v3c_ar | 0.69% | 0.9997 | 12.03 | 5.41% | 9.2986 | — | — | 0.0325 |
| mixed | redraw | v3b_6k_flow | 2.78% | 1.0040 | 11.53 | 4.51% | 9.4462 | — | — | 0.0338 |
| mixed | redraw | v3b_6k_ar | 0.69% | 1.0034 | 11.99 | 3.12% | 9.2946 | — | — | 0.0452 |
| mixed | redraw | v3b_flow | 2.78% | 1.0040 | 11.53 | 4.51% | 9.4462 | — | — | 0.0338 |
| mixed | redraw | v3b_ar | 1.39% | 1.0005 | 12.21 | 3.47% | 9.4967 | — | — | 0.0265 |
| mixed | redraw | v3a_flow | 4.17% | 1.0000 | 12.23 | 7.64% | 10.3565 | — | — | 0.0320 |
| mixed | redraw | gated_pair_flow | 4.17% | 0.9990 | — | — | — | — | — | — |
| mixed | redraw | bayesian | 0.14% | 0.9998 | — | — | — | — | — | — |
| mixed | redraw | routine_oracle | 2.43% | 0.9850 | — | — | — | — | — | — |
| mixed | ordinary | v3c_flow | 9.72% | 0.9866 | 9.53 | 32.29% | 6.1250 | — | — | 0.1203 |
| mixed | ordinary | v3c_ar | 10.42% | 0.9792 | 9.54 | 36.34% | 6.1233 | — | — | 0.1137 |
| mixed | ordinary | v3b_6k_flow | 11.81% | 0.9944 | 9.43 | 36.11% | 6.0937 | — | — | 0.1262 |
| mixed | ordinary | v3b_6k_ar | 9.72% | 0.9931 | 9.34 | 36.11% | 6.2308 | — | — | 0.1575 |
| mixed | ordinary | v3b_flow | 11.81% | 0.9944 | 9.43 | 36.11% | 6.0937 | — | — | 0.1262 |
| mixed | ordinary | v3b_ar | 10.42% | 0.9841 | 9.39 | 35.42% | 6.2008 | — | — | 0.1160 |
| mixed | ordinary | v3a_flow | 11.81% | 0.9976 | 9.80 | 30.49% | 6.8818 | — | — | 0.1194 |
| mixed | ordinary | gated_pair_flow | 12.50% | 0.9956 | — | — | — | — | — | — |
| mixed | ordinary | bayesian | 15.62% | 0.9489 | — | — | — | — | — | — |
| mixed | ordinary | routine_oracle | 25.00% | 0.8896 | — | — | — | — | — | — |
| independent | redraw | v3c_flow | 0.00% | 1.0011 | 14.89 | 0.00% | 13.7668 | — | — | 0.0155 |
| independent | redraw | v3c_ar | 0.00% | 1.0004 | 15.01 | 0.00% | 13.5029 | — | — | 0.0094 |
| independent | redraw | v3b_6k_flow | 0.00% | 1.0010 | 14.82 | 0.00% | 13.4780 | — | — | 0.0144 |
| independent | redraw | v3b_6k_ar | 0.00% | 1.0011 | 15.11 | 0.00% | 13.7243 | — | — | 0.0135 |
| independent | redraw | v3b_flow | 0.00% | 1.0010 | 14.82 | 0.00% | 13.4780 | — | — | 0.0144 |
| independent | redraw | v3b_ar | 0.00% | 1.0003 | 14.97 | 0.00% | 13.6685 | — | — | 0.0088 |
| independent | redraw | v3a_flow | 0.00% | 1.0022 | 15.05 | 0.00% | 13.6408 | — | — | 0.0229 |
| independent | redraw | gated_pair_flow | 0.00% | 1.0020 | — | — | — | — | — | — |
| independent | redraw | bayesian | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | redraw | routine_oracle | 0.00% | 0.9996 | — | — | — | — | — | — |
| independent | ordinary | v3c_flow | 4.86% | 0.9967 | 9.92 | 15.28% | 7.3687 | — | — | 0.0732 |
| independent | ordinary | v3c_ar | 4.86% | 0.9970 | 9.84 | 17.36% | 7.0305 | — | — | 0.0718 |
| independent | ordinary | v3b_6k_flow | 4.17% | 1.0051 | 9.80 | 14.24% | 7.3088 | — | — | 0.1035 |
| independent | ordinary | v3b_6k_ar | 4.86% | 1.0030 | 9.67 | 16.67% | 6.9208 | — | — | 0.0991 |
| independent | ordinary | v3b_flow | 4.17% | 1.0051 | 9.80 | 14.24% | 7.3088 | — | — | 0.1035 |
| independent | ordinary | v3b_ar | 4.17% | 0.9957 | 9.60 | 17.01% | 6.8118 | — | — | 0.0858 |
| independent | ordinary | v3a_flow | 6.25% | 1.0041 | 9.87 | 15.28% | 7.4980 | — | — | 0.0907 |
| independent | ordinary | gated_pair_flow | 7.29% | 0.9859 | — | — | — | — | — | — |
| independent | ordinary | bayesian | 5.56% | 0.9857 | — | — | — | — | — | — |
| independent | ordinary | routine_oracle | 5.56% | 0.9841 | — | — | — | — | — | — |
