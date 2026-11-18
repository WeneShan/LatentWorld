# Joint location comparison: held-out test

SGM controlled extension; all seeds included. NEP-product denotes the explicitly added marginal-product joint distribution.

| Method | Marginal accuracy | Joint Brier (lower better) | Search B=2 success | B=3 | B=4 |
|---|---:|---:|---:|---:|---:|
| nep_product | 52.92% | 0.869382 | 30.00% | 37.22% | 47.78% |
| latent_dfm | 53.89% | 0.804231 | 35.56% | 55.56% | 71.11% |

| Family | Method | Joint Brier | B=3 expected success |
|---|---|---:|---:|
| cross_location | nep_product | 0.814454 | 56.12% |
| cross_location | latent_dfm | 0.629787 | 62.73% |
| independent | nep_product | 0.936773 | 15.06% |
| independent | latent_dfm | 0.914531 | 20.70% |
| paired | nep_product | 0.855383 | 44.04% |
| paired | latent_dfm | 0.896218 | 54.79% |
| together | nep_product | 0.870917 | 65.51% |
| together | latent_dfm | 0.776387 | 73.65% |

Paired differences are LatentWorld minus NEP, with household-cluster bootstrap 95% intervals:

- unbiased_joint_Brier_delta_lower_better: -0.065151 [-0.160310, 0.036623]
- accuracy_delta_higher_better: 0.009722 [-0.037500, 0.058333]
- search2_delta: 0.033767 [0.009502, 0.056151]
- search3_delta: 0.077866 [0.044224, 0.115498]
- search4_delta: 0.123252 [0.080754, 0.167477]

Actual and posterior-expected search success are distinct metrics. Search is nonadaptive.
Raw 4096-state empirical TV is sampling-biased; see equal-sample and oracle-floor diagnostics in JSON.
This is an end-to-end system comparison; memory summaries and predictor architectures both differ.
The explicit observation graph is still updated by program and re-encoded; Flow generates locations, not memory updates.

Validation memory preservation passed: False. Flow start policy: after_codec_training.
