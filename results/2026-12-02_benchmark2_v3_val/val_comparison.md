# Benchmark 2 Validation Comparison: V3a (Reset-Aware) & V3b (+ Full-Prefix 60-Step lag=0) vs V2

48 unseen validation households (16 linked / 16 mixed / 16 independent) · seeds [41, 42, 43].

| Family | Decision | Predictor | Found-All ↑ | Single Top-1 ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linked | redraw | v3b_flow | 23.61% | — | 0.9156 | 8.54 | 59.72% | 4.3220 | 36.12% | 86.11% | 0.1297 |
| linked | redraw | v3b_ar | 23.26% | — | 0.9226 | 8.85 | 56.94% | 4.7764 | 30.61% | 86.46% | 0.1560 |
| linked | redraw | v3a_flow | 20.49% | — | 0.9479 | 9.25 | 47.92% | 5.3761 | 20.06% | 87.15% | 0.1223 |
| linked | redraw | v3a_ar | 22.22% | — | 0.9598 | 9.38 | 43.17% | 6.0025 | 17.03% | 88.19% | 0.1513 |
| linked | redraw | gated_pair_flow | 20.83% | 21.59% | 0.9627 | — | — | — | 16.87% | 90.97% | — |
| linked | redraw | gated_pair_ar | 18.75% | 17.77% | 0.9711 | — | — | — | 14.24% | 88.19% | — |
| linked | redraw | pair_flow | 19.44% | 21.24% | 0.9697 | — | — | — | 9.59% | 92.36% | — |
| linked | redraw | bayesian | 0.00% | 24.11% | 0.9999 | — | — | — | 0.08% | 0.00% | — |
| linked | redraw | routine_oracle | 27.08% | 27.08% | 0.7495 | — | — | — | 100.00% | 100.00% | — |
| linked | ordinary | v3b_flow | 75.69% | — | 0.3865 | 6.69 | 85.42% | 1.5621 | 57.42% | 86.11% | 0.2234 |
| linked | ordinary | v3b_ar | 75.69% | — | 0.4213 | 6.69 | 86.11% | 1.7065 | 51.72% | 86.11% | 0.2687 |
| linked | ordinary | v3a_flow | 75.69% | — | 0.4225 | 6.69 | 86.11% | 1.6828 | 48.46% | 86.11% | 0.2775 |
| linked | ordinary | v3a_ar | 73.15% | — | 0.4316 | 6.68 | 82.99% | 1.7657 | 46.93% | 83.56% | 0.2570 |
| linked | ordinary | gated_pair_flow | 75.69% | 85.07% | 0.4511 | — | — | — | 44.14% | 86.11% | — |
| linked | ordinary | gated_pair_ar | 73.61% | 84.61% | 0.4854 | — | — | — | 40.04% | 84.03% | — |
| linked | ordinary | pair_flow | 72.22% | 84.38% | 0.5664 | — | — | — | 31.17% | 77.78% | — |
| linked | ordinary | bayesian | 54.17% | 81.13% | 0.8630 | — | — | — | 8.42% | 55.56% | — |
| linked | ordinary | routine_oracle | 93.75% | 93.75% | 0.1320 | — | — | — | 100.00% | 100.00% | — |
| mixed | redraw | v3b_flow | 2.78% | — | 1.0040 | 11.53 | 4.51% | 9.4462 | — | — | 0.0338 |
| mixed | redraw | v3b_ar | 1.39% | — | 1.0005 | 12.21 | 3.47% | 9.4967 | — | — | 0.0265 |
| mixed | redraw | v3a_flow | 4.17% | — | 1.0000 | 12.23 | 7.64% | 10.3565 | — | — | 0.0320 |
| mixed | redraw | v3a_ar | 2.78% | — | 0.9977 | 12.27 | 7.64% | 10.0006 | — | — | 0.0245 |
| mixed | redraw | gated_pair_flow | 4.17% | 25.93% | 0.9990 | — | — | — | — | — | — |
| mixed | redraw | gated_pair_ar | 3.47% | 24.65% | 0.9980 | — | — | — | — | — | — |
| mixed | redraw | pair_flow | 3.47% | 27.60% | 0.9990 | — | — | — | — | — | — |
| mixed | redraw | bayesian | 0.14% | 23.78% | 0.9998 | — | — | — | — | — | — |
| mixed | redraw | routine_oracle | 2.43% | 24.25% | 0.9850 | — | — | — | — | — | — |
| mixed | ordinary | v3b_flow | 11.81% | — | 0.9944 | 9.43 | 36.11% | 6.0937 | — | — | 0.1262 |
| mixed | ordinary | v3b_ar | 10.42% | — | 0.9841 | 9.39 | 35.42% | 6.2008 | — | — | 0.1160 |
| mixed | ordinary | v3a_flow | 11.81% | — | 0.9976 | 9.80 | 30.49% | 6.8818 | — | — | 0.1194 |
| mixed | ordinary | v3a_ar | 9.03% | — | 1.0015 | 9.88 | 36.11% | 6.9947 | — | — | 0.1541 |
| mixed | ordinary | gated_pair_flow | 12.50% | 65.80% | 0.9956 | — | — | — | — | — | — |
| mixed | ordinary | gated_pair_ar | 10.42% | 64.58% | 0.9905 | — | — | — | — | — | — |
| mixed | ordinary | pair_flow | 12.50% | 65.97% | 0.9757 | — | — | — | — | — | — |
| mixed | ordinary | bayesian | 15.62% | 65.97% | 0.9489 | — | — | — | — | — | — |
| mixed | ordinary | routine_oracle | 25.00% | 71.82% | 0.8896 | — | — | — | — | — | — |
| independent | redraw | v3b_flow | 0.00% | — | 1.0010 | 14.82 | 0.00% | 13.4780 | — | — | 0.0144 |
| independent | redraw | v3b_ar | 0.00% | — | 1.0003 | 14.97 | 0.00% | 13.6685 | — | — | 0.0088 |
| independent | redraw | v3a_flow | 0.00% | — | 1.0022 | 15.05 | 0.00% | 13.6408 | — | — | 0.0229 |
| independent | redraw | v3a_ar | 0.00% | — | 1.0013 | 15.05 | 0.00% | 13.4346 | — | — | 0.0192 |
| independent | redraw | gated_pair_flow | 0.00% | 25.75% | 1.0020 | — | — | — | — | — | — |
| independent | redraw | gated_pair_ar | 0.00% | 25.87% | 1.0013 | — | — | — | — | — | — |
| independent | redraw | pair_flow | 0.00% | 24.25% | 1.0020 | — | — | — | — | — | — |
| independent | redraw | bayesian | 0.00% | 27.20% | 0.9996 | — | — | — | — | — | — |
| independent | redraw | routine_oracle | 0.00% | 25.29% | 0.9996 | — | — | — | — | — | — |
| independent | ordinary | v3b_flow | 4.17% | — | 1.0051 | 9.80 | 14.24% | 7.3088 | — | — | 0.1035 |
| independent | ordinary | v3b_ar | 4.17% | — | 0.9957 | 9.60 | 17.01% | 6.8118 | — | — | 0.0858 |
| independent | ordinary | v3a_flow | 6.25% | — | 1.0041 | 9.87 | 15.28% | 7.4980 | — | — | 0.0907 |
| independent | ordinary | v3a_ar | 6.25% | — | 1.0073 | 9.86 | 13.89% | 7.5139 | — | — | 0.1044 |
| independent | ordinary | gated_pair_flow | 7.29% | 63.25% | 0.9859 | — | — | — | — | — | — |
| independent | ordinary | gated_pair_ar | 4.51% | 63.89% | 0.9887 | — | — | — | — | — | — |
| independent | ordinary | pair_flow | 4.86% | 63.66% | 0.9874 | — | — | — | — | — | — |
| independent | ordinary | bayesian | 5.56% | 66.26% | 0.9857 | — | — | — | — | — | — |
| independent | ordinary | routine_oracle | 5.56% | 65.91% | 0.9841 | — | — | — | — | — | — |
