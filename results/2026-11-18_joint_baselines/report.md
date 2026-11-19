# Additional methods on the 300-household benchmark

Held-out test, 20 households at three times each. Observations through t predict positions at t+1. Search succeeds when a single prespecified set of B sites covers all four objects.

| Method | Object acc. | Joint Brier ↓ | Actual B=2 | B=3 | B=4 | Expected B=4 |
|---|---:|---:|---:|---:|---:|---:|
| uniform_prior | 11.25% | 0.9998 | 3.33% | 8.33% | 15.00% | 16.91% |
| last_seen | 52.50% | 1.2521 | 31.67% | 43.33% | 51.67% | 53.67% |
| inspection_frequency | 30.83% | 1.0399 | 26.67% | 38.33% | 51.67% | 51.77% |
| beta_evidence | 30.42% | 0.9962 | 26.67% | 40.00% | 55.00% | 52.36% |
| dynamic_bayes_product | 59.17% | 0.8402 | 36.67% | 51.67% | 63.33% | 66.75% |
| joint_knn | 22.08% | 0.9979 | 25.00% | 33.33% | 41.67% | 42.88% |
| oracle_reference | 63.75% | 0.6508 | 41.67% | 53.33% | 70.00% | 69.98% |
| nep_product | 52.92% | 0.8694 | 30.00% | 37.22% | 47.78% | 52.89% |
| latent_dfm | 53.89% | 0.8042 | 35.56% | 55.56% | 71.11% | 65.22% |

Train-only joint kNN uses k=512 selected on validation joint Brier. Oracle uses the simulator dynamics and is an evaluation reference. Uniform-prior ties use the archived public candidate order. The NEP and Flow rows average the three archived seeds. See summary.json for families and paired household-bootstrap intervals.
