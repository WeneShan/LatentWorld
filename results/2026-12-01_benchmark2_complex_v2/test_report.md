# Benchmark 2: Complex Multi-Candidate Household Search (test)

test · 192 households (Q=6, K=4, 4,096 states) · seeds [41, 42, 43].

| Family | Decision | Predictor | Found all 6 | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ | Valid Mode Mass | Valid Plan |
|---|---|---|---:|---:|---:|---:|---:|---:|
| linked | redraw | gated_pair_flow | 17.19% | 21.27% | 0.9615 | 0.9007 | 16.66% | 90.62% |
| linked | redraw | gated_pair_ar | 16.41% | 21.48% | 0.9650 | 0.9005 | 13.66% | 89.15% |
| linked | redraw | pair_flow | 17.36% | 21.47% | 0.9725 | 0.8990 | 9.22% | 89.93% |
| linked | redraw | pair_ar | 17.19% | 21.48% | 0.9757 | 0.9025 | 8.01% | 86.11% |
| linked | redraw | flow | 14.06% | 25.58% | 0.9708 | 0.8988 | 10.31% | 67.53% |
| linked | redraw | ar | 13.11% | 23.19% | 0.9803 | 0.9085 | 6.98% | 64.86% |
| linked | redraw | single_nn | 0.83% | 23.67% | 0.9995 | 0.9433 | 0.16% | 2.69% |
| linked | redraw | myopic | 9.37% | 22.83% | 1.7353 | 1.6651 | 36.77% | 36.63% |
| linked | redraw | frequentist | 3.91% | 19.89% | 1.0862 | 1.1745 | 11.49% | 23.36% |
| linked | redraw | bayesian | 0.00% | 24.00% | 0.9997 | 0.9378 | 0.10% | 0.19% |
| linked | redraw | random | 0.00% | 25.68% | 0.9998 | 0.9373 | 0.10% | 0.07% |
| linked | redraw | routine_oracle | 28.82% | 28.82% | 0.7476 | 0.7476 | 100.00% | 100.00% |
| linked | redraw | gated_pair_flow_shuffled | 3.04% | 21.27% | 0.9988 | 0.9497 | 0.39% | 16.04% |
| linked | ordinary | gated_pair_flow | 57.03% | 73.18% | 0.6563 | 0.4908 | 34.98% | 76.39% |
| linked | ordinary | gated_pair_ar | 56.42% | 73.12% | 0.6795 | 0.5030 | 31.39% | 76.39% |
| linked | ordinary | pair_flow | 53.47% | 72.44% | 0.7207 | 0.5258 | 25.01% | 69.44% |
| linked | ordinary | pair_ar | 53.91% | 72.18% | 0.7333 | 0.5340 | 23.50% | 69.79% |
| linked | ordinary | flow | 42.88% | 68.74% | 0.7641 | 0.5786 | 24.68% | 55.38% |
| linked | ordinary | ar | 42.71% | 68.49% | 0.7784 | 0.5817 | 21.20% | 55.56% |
| linked | ordinary | single_nn | 29.17% | 66.55% | 0.9143 | 0.6594 | 7.09% | 35.76% |
| linked | ordinary | myopic | 23.61% | 61.69% | 1.4247 | 1.0308 | 29.50% | 29.17% |
| linked | ordinary | frequentist | 15.19% | 39.03% | 0.9216 | 0.9009 | 13.31% | 27.60% |
| linked | ordinary | bayesian | 39.32% | 68.53% | 0.9015 | 0.6277 | 7.35% | 46.61% |
| linked | ordinary | random | 0.02% | 25.69% | 0.9998 | 0.9374 | 0.10% | 0.13% |
| linked | ordinary | routine_oracle | 86.98% | 86.98% | 0.2391 | 0.2391 | 100.00% | 100.00% |
| linked | ordinary | gated_pair_flow_shuffled | 51.56% | 73.18% | 0.7590 | 0.5252 | 20.19% | 62.67% |
| mixed | redraw | gated_pair_flow | 2.26% | 23.35% | 1.0010 | 0.9369 | — | — |
| mixed | redraw | gated_pair_ar | 1.74% | 24.51% | 0.9999 | 0.9342 | — | — |
| mixed | redraw | pair_flow | 1.45% | 23.45% | 0.9996 | 0.9329 | — | — |
| mixed | redraw | pair_ar | 1.53% | 24.62% | 0.9991 | 0.9318 | — | — |
| mixed | redraw | flow | 1.74% | 24.87% | 1.0058 | 0.9471 | — | — |
| mixed | redraw | ar | 1.56% | 24.18% | 1.0013 | 0.9375 | — | — |
| mixed | redraw | single_nn | 0.17% | 24.46% | 0.9998 | 0.9443 | — | — |
| mixed | redraw | myopic | 0.52% | 24.65% | 1.8978 | 1.7523 | — | — |
| mixed | redraw | frequentist | 1.13% | 21.02% | 1.0969 | 1.1821 | — | — |
| mixed | redraw | bayesian | 0.07% | 25.06% | 0.9997 | 0.9371 | — | — |
| mixed | redraw | random | 0.00% | 24.40% | 0.9997 | 0.9376 | — | — |
| mixed | redraw | routine_oracle | 1.43% | 25.55% | 0.9846 | 0.8625 | — | — |
| mixed | redraw | gated_pair_flow_shuffled | 0.65% | 23.35% | 0.9997 | 0.9464 | — | — |
| mixed | ordinary | gated_pair_flow | 19.79% | 70.28% | 0.9132 | 0.6404 | — | — |
| mixed | ordinary | gated_pair_ar | 20.23% | 70.44% | 0.9131 | 0.6389 | — | — |
| mixed | ordinary | pair_flow | 20.49% | 70.36% | 0.9107 | 0.6400 | — | — |
| mixed | ordinary | pair_ar | 20.57% | 70.15% | 0.9150 | 0.6408 | — | — |
| mixed | ordinary | flow | 20.14% | 68.69% | 0.9339 | 0.6622 | — | — |
| mixed | ordinary | ar | 20.31% | 69.14% | 0.9259 | 0.6563 | — | — |
| mixed | ordinary | single_nn | 20.14% | 69.14% | 0.9464 | 0.6773 | — | — |
| mixed | ordinary | myopic | 13.11% | 63.51% | 1.6188 | 1.0844 | — | — |
| mixed | ordinary | frequentist | 4.08% | 40.47% | 1.0288 | 0.9437 | — | — |
| mixed | ordinary | bayesian | 24.31% | 71.09% | 0.9393 | 0.6489 | — | — |
| mixed | ordinary | random | 0.04% | 26.19% | 0.9997 | 0.9371 | — | — |
| mixed | ordinary | routine_oracle | 38.28% | 79.99% | 0.7769 | 0.4550 | — | — |
| mixed | ordinary | gated_pair_flow_shuffled | 21.35% | 70.28% | 0.9197 | 0.6444 | — | — |
| independent | redraw | gated_pair_flow | 0.00% | 26.88% | 1.0026 | 0.9542 | — | — |
| independent | redraw | gated_pair_ar | 0.00% | 26.23% | 1.0018 | 0.9520 | — | — |
| independent | redraw | pair_flow | 0.00% | 26.18% | 1.0023 | 0.9542 | — | — |
| independent | redraw | pair_ar | 0.17% | 26.26% | 1.0019 | 0.9532 | — | — |
| independent | redraw | flow | 0.00% | 26.39% | 1.0076 | 0.9734 | — | — |
| independent | redraw | ar | 0.00% | 25.72% | 1.0034 | 0.9578 | — | — |
| independent | redraw | single_nn | 0.06% | 26.85% | 0.9998 | 0.9436 | — | — |
| independent | redraw | myopic | 0.00% | 26.39% | 1.9248 | 1.8336 | — | — |
| independent | redraw | frequentist | 0.00% | 25.54% | 1.0789 | 1.1910 | — | — |
| independent | redraw | bayesian | 0.02% | 25.08% | 0.9998 | 0.9374 | — | — |
| independent | redraw | random | 0.05% | 25.43% | 0.9998 | 0.9373 | — | — |
| independent | redraw | routine_oracle | 0.02% | 25.81% | 0.9997 | 0.9375 | — | — |
| independent | redraw | gated_pair_flow_shuffled | 0.09% | 26.88% | 0.9998 | 0.9407 | — | — |
| independent | ordinary | gated_pair_flow | 6.42% | 64.68% | 1.0008 | 0.7553 | — | — |
| independent | ordinary | gated_pair_ar | 6.77% | 65.08% | 0.9967 | 0.7514 | — | — |
| independent | ordinary | pair_flow | 7.20% | 65.90% | 0.9918 | 0.7435 | — | — |
| independent | ordinary | pair_ar | 7.44% | 65.94% | 0.9918 | 0.7442 | — | — |
| independent | ordinary | flow | 7.64% | 65.61% | 1.0266 | 0.7672 | — | — |
| independent | ordinary | ar | 7.47% | 66.17% | 1.0066 | 0.7481 | — | — |
| independent | ordinary | single_nn | 7.55% | 67.30% | 0.9784 | 0.7297 | — | — |
| independent | ordinary | myopic | 4.69% | 61.85% | 1.7738 | 1.1939 | — | — |
| independent | ordinary | frequentist | 0.17% | 40.28% | 1.0651 | 1.0303 | — | — |
| independent | ordinary | bayesian | 10.33% | 68.91% | 0.9723 | 0.6996 | — | — |
| independent | ordinary | random | 0.00% | 25.20% | 0.9997 | 0.9375 | — | — |
| independent | ordinary | routine_oracle | 11.02% | 69.08% | 0.9731 | 0.7009 | — | — |
| independent | ordinary | gated_pair_flow_shuffled | 6.94% | 64.68% | 0.9834 | 0.7446 | — | — |

### Linked redraw 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: +0.78 pp (95% CI -0.35 to +1.91)
- gated_pair_flow minus pair_flow: -0.17 pp (95% CI -1.82 to +1.30)
- gated_pair_flow minus pair_ar: -0.00 pp (95% CI -1.82 to +1.74)
- gated_pair_flow minus flow: +3.12 pp (95% CI -0.17 to +6.25)
- gated_pair_flow minus ar: +4.08 pp (95% CI +0.69 to +7.55)
- gated_pair_flow minus single_nn: +16.36 pp (95% CI +12.07 to +20.88)
- gated_pair_flow minus myopic: +7.81 pp (95% CI +3.65 to +11.89)
- gated_pair_flow minus frequentist: +13.28 pp (95% CI +9.55 to +17.01)
- gated_pair_flow minus bayesian: +17.19 pp (95% CI +12.76 to +21.96)
- gated_pair_flow minus random: +17.19 pp (95% CI +12.76 to +21.96)
- gated_pair_flow minus routine_oracle: -11.63 pp (95% CI -17.53 to -5.73)
- gated_pair_flow minus gated_pair_flow_shuffled: +14.14 pp (95% CI +10.30 to +18.19)

### Linked ordinary 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: +0.61 pp (95% CI -1.04 to +2.26)
- gated_pair_flow minus pair_flow: +3.56 pp (95% CI +1.30 to +5.99)
- gated_pair_flow minus pair_ar: +3.12 pp (95% CI +0.61 to +5.73)
- gated_pair_flow minus flow: +14.15 pp (95% CI +9.38 to +18.92)
- gated_pair_flow minus ar: +14.32 pp (95% CI +9.46 to +19.27)
- gated_pair_flow minus single_nn: +27.86 pp (95% CI +22.57 to +33.25)
- gated_pair_flow minus myopic: +33.42 pp (95% CI +27.95 to +38.89)
- gated_pair_flow minus frequentist: +41.84 pp (95% CI +35.33 to +48.26)
- gated_pair_flow minus bayesian: +17.71 pp (95% CI +12.59 to +23.09)
- gated_pair_flow minus random: +57.01 pp (95% CI +51.30 to +62.74)
- gated_pair_flow minus routine_oracle: -29.95 pp (95% CI -34.81 to -25.17)
- gated_pair_flow minus gated_pair_flow_shuffled: +5.47 pp (95% CI +2.52 to +8.68)

### Mixed ordinary 6-found differences (pp)

- gated_pair_flow minus gated_pair_ar: -0.43 pp (95% CI -2.00 to +1.22)
- gated_pair_flow minus pair_flow: -0.69 pp (95% CI -2.69 to +1.13)
- gated_pair_flow minus pair_ar: -0.78 pp (95% CI -2.60 to +1.13)
- gated_pair_flow minus flow: -0.35 pp (95% CI -2.95 to +2.26)
- gated_pair_flow minus ar: -0.52 pp (95% CI -3.65 to +2.34)
- gated_pair_flow minus single_nn: -0.35 pp (95% CI -3.82 to +3.12)
- gated_pair_flow minus myopic: +6.68 pp (95% CI +2.69 to +10.85)
- gated_pair_flow minus frequentist: +15.71 pp (95% CI +11.46 to +20.05)
- gated_pair_flow minus bayesian: -4.51 pp (95% CI -8.68 to -0.61)
- gated_pair_flow minus random: +19.75 pp (95% CI +15.41 to +24.26)
- gated_pair_flow minus routine_oracle: -18.49 pp (95% CI -24.22 to -12.93)
- gated_pair_flow minus gated_pair_flow_shuffled: -1.56 pp (95% CI -3.82 to +0.61)
