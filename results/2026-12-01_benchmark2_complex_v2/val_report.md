# Benchmark 2: Complex Multi-Candidate Household Search (val)

val · 48 households (Q=6, K=4, 4,096 states) · seeds [41, 42, 43].

| Family | Decision | Predictor | Found all 6 | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ | Valid Mode Mass | Valid Plan |
|---|---|---|---:|---:|---:|---:|---:|---:|
| linked | redraw | gated_pair_flow | 20.83% | 21.59% | 0.9627 | 0.8977 | 16.87% | 90.97% |
| linked | redraw | gated_pair_ar | 18.75% | 17.77% | 0.9711 | 0.9080 | 14.24% | 88.19% |
| linked | redraw | pair_flow | 19.44% | 21.24% | 0.9697 | 0.8951 | 9.59% | 92.36% |
| linked | redraw | pair_ar | 17.01% | 20.14% | 0.9744 | 0.9019 | 8.51% | 88.54% |
| linked | redraw | flow | 13.89% | 24.48% | 0.9694 | 0.8947 | 11.11% | 75.00% |
| linked | redraw | ar | 12.15% | 20.60% | 0.9797 | 0.9095 | 7.17% | 70.83% |
| linked | redraw | single_nn | 0.87% | 21.35% | 0.9996 | 0.9494 | 0.15% | 1.20% |
| linked | redraw | myopic | 4.86% | 20.37% | 1.8439 | 1.7230 | 41.16% | 41.67% |
| linked | redraw | frequentist | 5.56% | 21.99% | 1.0662 | 1.1375 | 12.26% | 32.29% |
| linked | redraw | bayesian | 0.00% | 24.11% | 0.9999 | 0.9384 | 0.08% | 0.00% |
| linked | redraw | random | 0.00% | 25.29% | 0.9998 | 0.9374 | 0.10% | 0.06% |
| linked | redraw | routine_oracle | 27.08% | 27.08% | 0.7495 | 0.7495 | 100.00% | 100.00% |
| linked | redraw | gated_pair_flow_shuffled | 0.46% | 21.59% | 0.9996 | 0.9543 | 0.38% | 14.11% |
| linked | ordinary | gated_pair_flow | 75.69% | 85.07% | 0.4511 | 0.2954 | 44.14% | 86.11% |
| linked | ordinary | gated_pair_ar | 73.61% | 84.61% | 0.4854 | 0.3101 | 40.04% | 84.03% |
| linked | ordinary | pair_flow | 72.22% | 84.38% | 0.5664 | 0.3470 | 31.17% | 77.78% |
| linked | ordinary | pair_ar | 74.31% | 83.68% | 0.5822 | 0.3549 | 29.62% | 82.29% |
| linked | ordinary | flow | 60.42% | 81.71% | 0.5935 | 0.3908 | 31.37% | 65.28% |
| linked | ordinary | ar | 59.72% | 81.60% | 0.6163 | 0.3970 | 28.01% | 62.50% |
| linked | ordinary | single_nn | 42.71% | 78.24% | 0.8709 | 0.5217 | 8.42% | 44.79% |
| linked | ordinary | myopic | 34.38% | 75.52% | 1.2016 | 0.7247 | 33.48% | 34.38% |
| linked | ordinary | frequentist | 17.94% | 59.78% | 0.9293 | 0.7721 | 11.73% | 20.72% |
| linked | ordinary | bayesian | 54.17% | 81.13% | 0.8630 | 0.5004 | 8.42% | 55.56% |
| linked | ordinary | random | 0.00% | 24.65% | 0.9999 | 0.9377 | 0.09% | 0.00% |
| linked | ordinary | routine_oracle | 93.75% | 93.75% | 0.1320 | 0.1320 | 100.00% | 100.00% |
| linked | ordinary | gated_pair_flow_shuffled | 72.92% | 85.07% | 0.5961 | 0.3316 | 27.88% | 76.39% |
| mixed | redraw | gated_pair_flow | 4.17% | 25.93% | 0.9990 | 0.9246 | — | — |
| mixed | redraw | gated_pair_ar | 3.47% | 24.65% | 0.9980 | 0.9228 | — | — |
| mixed | redraw | pair_flow | 3.47% | 27.60% | 0.9990 | 0.9231 | — | — |
| mixed | redraw | pair_ar | 2.78% | 25.06% | 0.9992 | 0.9231 | — | — |
| mixed | redraw | flow | 3.12% | 25.87% | 1.0054 | 0.9397 | — | — |
| mixed | redraw | ar | 2.08% | 29.22% | 1.0030 | 0.9296 | — | — |
| mixed | redraw | single_nn | 0.23% | 25.69% | 0.9998 | 0.9428 | — | — |
| mixed | redraw | myopic | 2.08% | 26.10% | 1.8958 | 1.7139 | — | — |
| mixed | redraw | frequentist | 2.08% | 26.50% | 1.0857 | 1.1294 | — | — |
| mixed | redraw | bayesian | 0.14% | 23.78% | 0.9998 | 0.9387 | — | — |
| mixed | redraw | random | 0.00% | 24.31% | 0.9999 | 0.9372 | — | — |
| mixed | redraw | routine_oracle | 2.43% | 24.25% | 0.9850 | 0.8635 | — | — |
| mixed | redraw | gated_pair_flow_shuffled | 0.00% | 25.93% | 0.9997 | 0.9417 | — | — |
| mixed | ordinary | gated_pair_flow | 12.50% | 65.80% | 0.9956 | 0.7141 | — | — |
| mixed | ordinary | gated_pair_ar | 10.42% | 64.58% | 0.9905 | 0.7145 | — | — |
| mixed | ordinary | pair_flow | 12.50% | 65.97% | 0.9757 | 0.7076 | — | — |
| mixed | ordinary | pair_ar | 12.50% | 65.39% | 0.9759 | 0.7108 | — | — |
| mixed | ordinary | flow | 12.50% | 64.12% | 1.0044 | 0.7550 | — | — |
| mixed | ordinary | ar | 14.58% | 65.05% | 0.9789 | 0.7326 | — | — |
| mixed | ordinary | single_nn | 14.24% | 64.70% | 0.9492 | 0.7257 | — | — |
| mixed | ordinary | myopic | 12.50% | 59.26% | 1.6614 | 1.1574 | — | — |
| mixed | ordinary | frequentist | 0.69% | 41.38% | 1.0758 | 0.9570 | — | — |
| mixed | ordinary | bayesian | 15.62% | 65.97% | 0.9489 | 0.7043 | — | — |
| mixed | ordinary | random | 0.12% | 25.17% | 0.9998 | 0.9374 | — | — |
| mixed | ordinary | routine_oracle | 25.00% | 71.82% | 0.8896 | 0.5947 | — | — |
| mixed | ordinary | gated_pair_flow_shuffled | 12.50% | 65.80% | 0.9648 | 0.7103 | — | — |
| independent | redraw | gated_pair_flow | 0.00% | 25.75% | 1.0020 | 0.9520 | — | — |
| independent | redraw | gated_pair_ar | 0.00% | 25.87% | 1.0013 | 0.9502 | — | — |
| independent | redraw | pair_flow | 0.00% | 24.25% | 1.0020 | 0.9543 | — | — |
| independent | redraw | pair_ar | 0.00% | 24.02% | 1.0016 | 0.9525 | — | — |
| independent | redraw | flow | 0.00% | 26.33% | 1.0076 | 0.9729 | — | — |
| independent | redraw | ar | 0.00% | 24.59% | 1.0035 | 0.9594 | — | — |
| independent | redraw | single_nn | 0.00% | 21.82% | 0.9998 | 0.9479 | — | — |
| independent | redraw | myopic | 0.00% | 21.88% | 1.9531 | 1.8684 | — | — |
| independent | redraw | frequentist | 0.00% | 21.70% | 1.0917 | 1.2350 | — | — |
| independent | redraw | bayesian | 0.00% | 27.20% | 0.9996 | 0.9369 | — | — |
| independent | redraw | random | 0.00% | 26.22% | 0.9996 | 0.9369 | — | — |
| independent | redraw | routine_oracle | 0.00% | 25.29% | 0.9996 | 0.9375 | — | — |
| independent | redraw | gated_pair_flow_shuffled | 0.00% | 25.75% | 0.9996 | 0.9412 | — | — |
| independent | ordinary | gated_pair_flow | 7.29% | 63.25% | 0.9859 | 0.7692 | — | — |
| independent | ordinary | gated_pair_ar | 4.51% | 63.89% | 0.9887 | 0.7693 | — | — |
| independent | ordinary | pair_flow | 4.86% | 63.66% | 0.9874 | 0.7654 | — | — |
| independent | ordinary | pair_ar | 4.86% | 64.12% | 0.9905 | 0.7666 | — | — |
| independent | ordinary | flow | 6.25% | 63.66% | 1.0356 | 0.7871 | — | — |
| independent | ordinary | ar | 3.47% | 65.05% | 1.0132 | 0.7685 | — | — |
| independent | ordinary | single_nn | 3.47% | 66.55% | 0.9882 | 0.7510 | — | — |
| independent | ordinary | myopic | 6.25% | 62.56% | 1.7671 | 1.2071 | — | — |
| independent | ordinary | frequentist | 1.39% | 41.32% | 1.0516 | 1.0013 | — | — |
| independent | ordinary | bayesian | 5.56% | 66.26% | 0.9857 | 0.7389 | — | — |
| independent | ordinary | random | 0.69% | 24.86% | 0.9997 | 0.9368 | — | — |
| independent | ordinary | routine_oracle | 5.56% | 65.91% | 0.9841 | 0.7392 | — | — |
| independent | ordinary | gated_pair_flow_shuffled | 7.29% | 63.25% | 0.9754 | 0.7577 | — | — |

### Linked redraw 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: +2.08 pp (95% CI -0.69 to +4.86)
- gated_pair_flow minus pair_flow: +1.39 pp (95% CI -1.39 to +4.17)
- gated_pair_flow minus pair_ar: +3.82 pp (95% CI +0.00 to +8.33)
- gated_pair_flow minus flow: +6.94 pp (95% CI -1.39 to +15.28)
- gated_pair_flow minus ar: +8.68 pp (95% CI +2.08 to +16.32)
- gated_pair_flow minus single_nn: +19.97 pp (95% CI +11.81 to +27.60)
- gated_pair_flow minus myopic: +15.97 pp (95% CI +7.64 to +24.31)
- gated_pair_flow minus frequentist: +15.28 pp (95% CI +7.64 to +23.61)
- gated_pair_flow minus bayesian: +20.83 pp (95% CI +12.50 to +28.47)
- gated_pair_flow minus random: +20.83 pp (95% CI +12.50 to +28.47)
- gated_pair_flow minus routine_oracle: -6.25 pp (95% CI -16.67 to +4.86)
- gated_pair_flow minus gated_pair_flow_shuffled: +20.37 pp (95% CI +12.15 to +28.24)

### Linked ordinary 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: +2.08 pp (95% CI +0.00 to +5.56)
- gated_pair_flow minus pair_flow: +3.47 pp (95% CI -3.47 to +10.42)
- gated_pair_flow minus pair_ar: +1.39 pp (95% CI -2.78 to +5.56)
- gated_pair_flow minus flow: +15.28 pp (95% CI +3.47 to +28.47)
- gated_pair_flow minus ar: +15.97 pp (95% CI +4.86 to +28.47)
- gated_pair_flow minus single_nn: +32.99 pp (95% CI +21.87 to +45.83)
- gated_pair_flow minus myopic: +41.32 pp (95% CI +24.65 to +57.64)
- gated_pair_flow minus frequentist: +57.75 pp (95% CI +44.56 to +70.83)
- gated_pair_flow minus bayesian: +21.53 pp (95% CI +7.64 to +36.82)
- gated_pair_flow minus random: +75.69 pp (95% CI +67.36 to +84.03)
- gated_pair_flow minus routine_oracle: -18.06 pp (95% CI -28.47 to -7.64)
- gated_pair_flow minus gated_pair_flow_shuffled: +2.78 pp (95% CI -1.39 to +8.33)

### Mixed ordinary 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: +2.08 pp (95% CI +0.00 to +4.17)
- gated_pair_flow minus pair_flow: +0.00 pp (95% CI -2.78 to +3.47)
- gated_pair_flow minus pair_ar: +0.00 pp (95% CI -4.17 to +4.17)
- gated_pair_flow minus flow: +0.00 pp (95% CI -6.94 to +6.94)
- gated_pair_flow minus ar: -2.08 pp (95% CI -10.42 to +5.56)
- gated_pair_flow minus single_nn: -1.74 pp (95% CI -9.03 to +5.90)
- gated_pair_flow minus myopic: +0.00 pp (95% CI -5.56 to +4.86)
- gated_pair_flow minus frequentist: +11.81 pp (95% CI +2.78 to +21.53)
- gated_pair_flow minus bayesian: -3.12 pp (95% CI -11.11 to +4.17)
- gated_pair_flow minus random: +12.38 pp (95% CI +4.17 to +21.99)
- gated_pair_flow minus routine_oracle: -12.50 pp (95% CI -20.83 to -5.56)
- gated_pair_flow minus gated_pair_flow_shuffled: +0.00 pp (95% CI -5.56 to +5.56)
