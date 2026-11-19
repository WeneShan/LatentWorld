# Four targets found within a furniture-check budget

val · 24 households · seeds [41, 42, 43] · four distinct targets per decision.
One fixed non-adaptive plan per decision. Four checks is the original primary outcome. Five to seven checks are supplementary. Two and three checks give 0% and eight give 100% for every method because each target has its own disjoint pair of legal sites.

| Dynamics | Step | Predictor | 4 checks | 5 checks | 6 checks | 7 checks |
|---|---|---|---:|---:|---:|---:|
| linked | redraw | Flow | 41.67% | 50.93% | 54.63% | 56.02% |
| linked | redraw | Autoregressive | 46.76% | 50.46% | 56.48% | 61.11% |
| linked | redraw | NEP-HEAT | 13.43% | 18.52% | 30.56% | 53.70% |
| linked | redraw | Random | 6.79% | 11.88% | 26.54% | 55.09% |
| linked | redraw | Priors | 7.41% | 12.04% | 17.59% | 32.87% |
| linked | redraw | Frequentist | 35.65% | 37.04% | 42.59% | 55.09% |
| linked | redraw | Myopic | 34.26% | 37.50% | 43.06% | 54.63% |
| linked | redraw | Bayesian | 5.56% | 6.48% | 11.11% | 29.86% |
| linked | redraw | HMS (symbolic) | 4.17% | 13.89% | 33.80% | 54.63% |
| linked | redraw | NEP-MLP | 9.72% | 15.74% | 29.63% | 50.93% |
| linked | redraw | NEP-GCN | 17.59% | 23.15% | 38.89% | 53.70% |
| linked | redraw | Oracle (known routine) | 50.46% | 50.46% | 50.46% | 50.46% |
| linked | redraw | Flow (object-shuffled) | 33.33% | 43.52% | 47.22% | 56.02% |
| linked | redraw | Oracle (theoretical expectation) | 50.00% | 50.00% | 50.00% | 50.00% |
| linked | ordinary | Flow | 75.00% | 79.63% | 83.33% | 87.04% |
| linked | ordinary | Autoregressive | 63.89% | 75.93% | 82.87% | 84.26% |
| linked | ordinary | NEP-HEAT | 50.00% | 63.89% | 80.56% | 87.96% |
| linked | ordinary | Random | 6.94% | 15.28% | 33.64% | 55.56% |
| linked | ordinary | Priors | 8.33% | 15.74% | 32.41% | 55.56% |
| linked | ordinary | Frequentist | 33.80% | 42.13% | 49.07% | 55.56% |
| linked | ordinary | Myopic | 46.76% | 53.47% | 61.11% | 73.38% |
| linked | ordinary | Bayesian | 12.04% | 24.54% | 37.96% | 53.24% |
| linked | ordinary | HMS (symbolic) | 8.33% | 17.13% | 31.02% | 60.65% |
| linked | ordinary | NEP-MLP | 53.24% | 68.52% | 80.56% | 87.04% |
| linked | ordinary | NEP-GCN | 54.63% | 69.44% | 78.70% | 85.19% |
| linked | ordinary | Oracle (known routine) | 91.67% | 91.67% | 91.67% | 91.67% |
| linked | ordinary | Flow (object-shuffled) | 66.67% | 77.78% | 83.33% | 87.04% |
| linked | ordinary | Oracle (theoretical expectation) | 89.56% | 89.56% | 89.56% | 89.56% |
| independent | redraw | Flow | 8.33% | 13.89% | 21.30% | 41.67% |
| independent | redraw | Autoregressive | 9.26% | 13.89% | 25.31% | 45.83% |
| independent | redraw | NEP-HEAT | 3.70% | 12.04% | 28.70% | 51.85% |
| independent | redraw | Random | 4.17% | 16.20% | 29.94% | 52.31% |
| independent | redraw | Priors | 6.48% | 12.04% | 23.46% | 53.24% |
| independent | redraw | Frequentist | 5.56% | 13.89% | 22.69% | 56.71% |
| independent | redraw | Myopic | 2.78% | 9.03% | 21.76% | 49.31% |
| independent | redraw | Bayesian | 8.33% | 10.19% | 22.99% | 47.69% |
| independent | redraw | HMS (symbolic) | 5.09% | 12.04% | 21.76% | 50.46% |
| independent | redraw | NEP-MLP | 4.63% | 9.26% | 18.52% | 54.63% |
| independent | redraw | NEP-GCN | 6.48% | 14.81% | 24.07% | 49.07% |
| independent | redraw | Oracle (known routine) | 9.03% | 17.59% | 28.24% | 48.15% |
| independent | redraw | Flow (object-shuffled) | 8.33% | 15.74% | 23.15% | 41.67% |
| independent | redraw | Oracle (theoretical expectation) | 6.25% | 12.50% | 25.00% | 50.00% |
| independent | ordinary | Flow | 30.56% | 48.15% | 68.52% | 86.11% |
| independent | ordinary | Autoregressive | 30.56% | 50.00% | 71.30% | 84.26% |
| independent | ordinary | NEP-HEAT | 35.19% | 48.61% | 66.67% | 84.26% |
| independent | ordinary | Random | 3.24% | 9.26% | 21.76% | 50.77% |
| independent | ordinary | Priors | 4.17% | 11.11% | 22.69% | 58.80% |
| independent | ordinary | Frequentist | 13.89% | 20.14% | 32.41% | 68.29% |
| independent | ordinary | Myopic | 25.00% | 32.64% | 49.07% | 71.30% |
| independent | ordinary | Bayesian | 4.17% | 13.43% | 31.94% | 58.80% |
| independent | ordinary | HMS (symbolic) | 3.24% | 9.88% | 25.00% | 48.15% |
| independent | ordinary | NEP-MLP | 34.26% | 48.15% | 68.52% | 85.65% |
| independent | ordinary | NEP-GCN | 35.19% | 50.93% | 70.37% | 89.81% |
| independent | ordinary | Oracle (known routine) | 38.89% | 50.46% | 70.37% | 88.89% |
| independent | ordinary | Flow (object-shuffled) | 35.19% | 49.07% | 68.52% | 86.11% |
| independent | ordinary | Oracle (theoretical expectation) | 47.06% | 63.90% | 77.57% | 89.56% |

Oracle has privileged knowledge of the true dynamics family and initial placement. It filters the same public sensor prefix; future positions and realized random flips are unavailable.
The original single-object predictors are extended by multiplying their four location marginals. Each model supplies 1,024 sampled configurations per decision. Tied plans share credit.
