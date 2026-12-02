# Four targets found within a furniture-check budget (held-out test)

test · 96 households · seeds [41, 42, 43] · four distinct targets per decision.

| Dynamics | Step | Predictor | 4 checks | 5 checks | 6 checks | 7 checks |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | Gated Pair Flow (ours) | 51.62% | 53.24% | 53.70% | 54.17% |
| linked | redraw | Gated Pair AR | 54.86% | 56.48% | 56.02% | 56.71% |
| linked | redraw | Pair Flow | 52.31% | 54.40% | 53.47% | 55.56% |
| linked | redraw | Pair AR | 52.08% | 54.98% | 53.82% | 53.24% |
| linked | redraw | Original Flow | 38.66% | 45.37% | 48.96% | 52.20% |
| linked | redraw | Original AR | 43.98% | 49.07% | 53.94% | 56.48% |
| linked | redraw | NEP-HEAT | 14.12% | 20.83% | 30.67% | 45.72% |
| linked | redraw | NEP-GCN | 16.67% | 25.23% | 35.76% | 53.36% |
| linked | redraw | NEP-MLP | 12.73% | 19.21% | 30.56% | 50.23% |
| linked | redraw | Myopic | 29.17% | 34.55% | 40.97% | 52.60% |
| linked | redraw | Frequentist | 27.78% | 37.44% | 41.32% | 47.74% |
| linked | redraw | Bayesian | 6.94% | 14.81% | 29.63% | 53.13% |
| linked | redraw | Priors | 8.33% | 15.97% | 30.79% | 54.98% |
| linked | redraw | Random | 6.83% | 14.35% | 26.39% | 53.90% |
| linked | redraw | HMS (symbolic) | 6.91% | 13.08% | 27.66% | 51.66% |
| linked | redraw | Oracle (known routine) | 50.46% | 50.46% | 50.46% | 50.46% |
| linked | redraw | Gated Pair Flow (shuffled) | 45.14% | 48.84% | 50.93% | 54.17% |
| linked | redraw | Oracle (theoretical expectation) | 50.00% | 50.00% | 50.00% | 50.00% |
| linked | ordinary | Gated Pair Flow (ours) | 85.65% | 86.65% | 86.69% | 86.81% |
| linked | ordinary | Gated Pair AR | 84.95% | 86.11% | 86.11% | 86.11% |
| linked | ordinary | Pair Flow | 84.14% | 85.88% | 86.11% | 86.34% |
| linked | ordinary | Pair AR | 83.10% | 85.88% | 85.42% | 86.81% |
| linked | ordinary | Original Flow | 70.25% | 79.63% | 82.18% | 84.49% |
| linked | ordinary | Original AR | 67.82% | 78.47% | 82.41% | 84.26% |
| linked | ordinary | NEP-HEAT | 53.24% | 70.14% | 79.75% | 85.42% |
| linked | ordinary | NEP-GCN | 55.09% | 70.25% | 80.67% | 85.88% |
| linked | ordinary | NEP-MLP | 54.75% | 69.68% | 79.40% | 85.19% |
| linked | ordinary | Myopic | 50.00% | 55.73% | 63.31% | 74.31% |
| linked | ordinary | Frequentist | 35.65% | 45.31% | 51.85% | 62.67% |
| linked | ordinary | Bayesian | 7.64% | 16.36% | 27.43% | 50.81% |
| linked | ordinary | Priors | 4.51% | 13.12% | 24.88% | 50.46% |
| linked | ordinary | Random | 6.48% | 15.05% | 28.78% | 51.89% |
| linked | ordinary | HMS (symbolic) | 5.67% | 13.81% | 26.00% | 49.88% |
| linked | ordinary | Oracle (known routine) | 90.97% | 90.97% | 90.97% | 90.97% |
| linked | ordinary | Gated Pair Flow (shuffled) | 82.75% | 85.42% | 86.23% | 86.81% |
| linked | ordinary | Oracle (theoretical expectation) | 89.52% | 89.52% | 89.52% | 89.52% |
| independent | redraw | Gated Pair Flow (ours) | 7.29% | 14.64% | 27.55% | 51.27% |
| independent | redraw | Gated Pair AR | 6.94% | 12.96% | 25.58% | 49.07% |
| independent | redraw | Pair Flow | 7.18% | 13.89% | 26.39% | 51.85% |
| independent | redraw | Pair AR | 7.29% | 13.89% | 26.62% | 49.54% |
| independent | redraw | Original Flow | 6.25% | 12.15% | 21.53% | 45.37% |
| independent | redraw | Original AR | 6.83% | 12.27% | 25.69% | 49.77% |
| independent | redraw | NEP-HEAT | 4.51% | 9.38% | 20.49% | 48.96% |
| independent | redraw | NEP-GCN | 5.29% | 11.54% | 23.69% | 45.02% |
| independent | redraw | NEP-MLP | 5.32% | 9.84% | 22.45% | 46.30% |
| independent | redraw | Myopic | 10.19% | 17.01% | 29.75% | 53.47% |
| independent | redraw | Frequentist | 11.69% | 19.97% | 35.19% | 53.18% |
| independent | redraw | Bayesian | 4.86% | 12.38% | 25.12% | 53.99% |
| independent | redraw | Priors | 5.09% | 11.92% | 27.78% | 50.69% |
| independent | redraw | Random | 8.99% | 14.12% | 28.12% | 49.52% |
| independent | redraw | HMS (symbolic) | 8.41% | 13.77% | 25.54% | 53.82% |
| independent | redraw | Oracle (known routine) | 6.56% | 14.27% | 26.33% | 54.63% |
| independent | redraw | Gated Pair Flow (shuffled) | 6.13% | 12.85% | 28.82% | 51.27% |
| independent | redraw | Oracle (theoretical expectation) | 6.25% | 12.50% | 25.00% | 50.00% |
| independent | ordinary | Gated Pair Flow (ours) | 36.23% | 58.56% | 75.93% | 88.66% |
| independent | ordinary | Gated Pair AR | 36.69% | 57.75% | 74.19% | 87.96% |
| independent | ordinary | Pair Flow | 31.83% | 52.08% | 71.18% | 88.19% |
| independent | ordinary | Pair AR | 34.26% | 52.89% | 72.69% | 91.44% |
| independent | ordinary | Original Flow | 35.42% | 56.94% | 74.65% | 90.05% |
| independent | ordinary | Original AR | 37.73% | 57.18% | 76.97% | 91.44% |
| independent | ordinary | NEP-HEAT | 41.90% | 60.88% | 78.01% | 89.12% |
| independent | ordinary | NEP-GCN | 37.04% | 59.14% | 76.74% | 88.89% |
| independent | ordinary | NEP-MLP | 39.58% | 61.34% | 75.58% | 91.67% |
| independent | ordinary | Myopic | 28.01% | 41.15% | 56.13% | 75.58% |
| independent | ordinary | Frequentist | 13.43% | 23.38% | 40.74% | 64.81% |
| independent | ordinary | Bayesian | 7.06% | 15.62% | 29.86% | 52.20% |
| independent | ordinary | Priors | 5.56% | 11.00% | 26.16% | 51.04% |
| independent | ordinary | Random | 6.44% | 11.30% | 23.57% | 46.53% |
| independent | ordinary | HMS (symbolic) | 6.79% | 11.27% | 25.19% | 42.25% |
| independent | ordinary | Oracle (known routine) | 49.77% | 67.25% | 81.94% | 93.40% |
| independent | ordinary | Gated Pair Flow (shuffled) | 36.69% | 60.42% | 75.35% | 88.66% |
| independent | ordinary | Oracle (theoretical expectation) | 44.25% | 62.32% | 77.44% | 89.72% |
