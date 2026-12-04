# Upgrade 3: Closed-Loop Travel-Budgeted Multi-Object Search on External `HOMER+` (CoRL 2023)

- **External Dataset**: `HOMER+` (Patel, Prakash & Chernova, CoRL 2023) — `HouseholdA`, `HouseholdB`, `HouseholdC`.
- **Chronological Split per Household**: `55` train days (`000..054`), `10` val days (`055..064`), `10` official held-out test days (`test/000..009`).
- **Unconditioned Held-Out Benchmark Scale**: `30` independent held-out household-days, `540` held-out `Q=6` search episodes × `3` seeds = **`1620` paired evaluations per method/policy** (selected strictly from `train55` pools and `train55` daytime schedule with zero test-truth filtering; out-of-support episode rate `0.00%`).
- **Shared-Furniture Floorplan Search**: Robot starts at `hallway_hub`; visiting receptacle `u` traverses modeled VirtualHome room-and-`CLOSE`-adjacency floorplan distance `d(pos, u)` (meters) and simultaneously reveals presence/absence of **all** target objects for which `u` is a candidate receptacle.

## Primary Unconditioned Benchmark (`540` Held-Out Episodes × `3` Seeds)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 23.0596 | 4.2006 | 0.3889 | 0.5870 | 0.7969 | 0.9259 | 0.0002 |
| SRF (Ours, Flow) | lookahead | 22.9065 | 4.2130 | 0.3994 | 0.5895 | 0.7981 | 0.9241 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 23.0685 | 4.2025 | 0.3889 | 0.5870 | 0.7969 | 0.9259 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | lookahead | 22.9034 | 4.2123 | 0.3988 | 0.5895 | 0.7988 | 0.9247 | 0.0002 |
| SRF w/ AR Variant | rate_greedy | 23.0980 | 4.1988 | 0.3846 | 0.5833 | 0.7944 | 0.9265 | 0.0003 |
| SRF w/ AR Variant | lookahead | 22.9025 | 4.2099 | 0.3963 | 0.5895 | 0.7988 | 0.9272 | 0.0002 |
| SRF-AR-Shuffled | rate_greedy | 23.0935 | 4.1975 | 0.3846 | 0.5833 | 0.7944 | 0.9265 | 0.0002 |
| SRF-AR-Shuffled | lookahead | 22.8985 | 4.2056 | 0.3969 | 0.5895 | 0.7988 | 0.9265 | 0.0002 |
| Longitudinal Chow-Liu Forest | rate_greedy | 23.0261 | 4.1889 | 0.3827 | 0.5827 | 0.7951 | 0.9302 | 0.0010 |
| Longitudinal Chow-Liu Forest | lookahead | 22.9068 | 4.1969 | 0.3938 | 0.5852 | 0.7975 | 0.9253 | 0.0008 |
| Vanilla Flow | rate_greedy | 23.0699 | 4.2006 | 0.3883 | 0.5821 | 0.7932 | 0.9272 | 0.0005 |
| Vanilla Flow | lookahead | 22.8932 | 4.2185 | 0.4000 | 0.5889 | 0.7963 | 0.9272 | 0.0003 |
| Vanilla AR | rate_greedy | 23.0886 | 4.1975 | 0.3864 | 0.5827 | 0.7926 | 0.9272 | 0.0003 |
| Vanilla AR | lookahead | 22.8810 | 4.2037 | 0.3963 | 0.5889 | 0.7975 | 0.9290 | 0.0003 |
| Longitudinal HMM-Bayesian | rate_greedy | 23.0267 | 4.1914 | 0.3852 | 0.5821 | 0.7957 | 0.9309 | 0.0005 |
| Longitudinal HMM-Bayesian | lookahead | 22.8730 | 4.2000 | 0.3957 | 0.5870 | 0.7963 | 0.9290 | 0.0004 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 22.5083 | 4.0981 | 0.4130 | 0.6037 | 0.8167 | 0.9333 | 0.0000 |

## Active Routine Secondary Slice (`>=2` Queried Objects Displaced, `142` Episodes/Seed)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 19.8897 | 4.3897 | 0.5634 | 0.7535 | 0.8756 | 0.9648 | 0.0002 |
| SRF (Ours, Flow) | lookahead | 19.6837 | 4.3967 | 0.5704 | 0.7559 | 0.8803 | 0.9624 | 0.0003 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 19.9026 | 4.3920 | 0.5634 | 0.7535 | 0.8756 | 0.9648 | 0.0003 |
| SRF-Shuffled (Exact Marginals) | lookahead | 19.6673 | 4.3944 | 0.5681 | 0.7559 | 0.8803 | 0.9648 | 0.0003 |
| SRF w/ AR Variant | rate_greedy | 19.9853 | 4.3944 | 0.5516 | 0.7418 | 0.8685 | 0.9671 | 0.0004 |
| SRF w/ AR Variant | lookahead | 19.7565 | 4.3991 | 0.5634 | 0.7512 | 0.8803 | 0.9624 | 0.0003 |
| SRF-AR-Shuffled | rate_greedy | 19.9935 | 4.3967 | 0.5516 | 0.7418 | 0.8685 | 0.9671 | 0.0003 |
| SRF-AR-Shuffled | lookahead | 19.7553 | 4.3920 | 0.5634 | 0.7488 | 0.8803 | 0.9624 | 0.0003 |
| Longitudinal Chow-Liu Forest | rate_greedy | 20.0323 | 4.4038 | 0.5329 | 0.7324 | 0.8662 | 0.9695 | 0.0018 |
| Longitudinal Chow-Liu Forest | lookahead | 19.9525 | 4.4225 | 0.5493 | 0.7324 | 0.8732 | 0.9577 | 0.0017 |
| Vanilla Flow | rate_greedy | 19.8967 | 4.3920 | 0.5540 | 0.7465 | 0.8685 | 0.9671 | 0.0004 |
| Vanilla Flow | lookahead | 19.6766 | 4.4014 | 0.5657 | 0.7535 | 0.8756 | 0.9695 | 0.0006 |
| Vanilla AR | rate_greedy | 20.0258 | 4.3991 | 0.5516 | 0.7394 | 0.8662 | 0.9671 | 0.0006 |
| Vanilla AR | lookahead | 19.7600 | 4.4061 | 0.5610 | 0.7465 | 0.8803 | 0.9695 | 0.0007 |
| Longitudinal HMM-Bayesian | rate_greedy | 20.0499 | 4.4108 | 0.5423 | 0.7324 | 0.8662 | 0.9718 | 0.0008 |
| Longitudinal HMM-Bayesian | lookahead | 19.8897 | 4.4343 | 0.5563 | 0.7347 | 0.8685 | 0.9648 | 0.0006 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 19.1937 | 4.2535 | 0.5915 | 0.7606 | 0.9085 | 0.9789 | 0.0000 |

## Headline `mixed` Family (`4` Routine-Coupled + `2` Independent Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 28.3250 | 4.6185 | 0.1315 | 0.3444 | 0.6315 | 0.8593 | 0.0002 |
| SRF (Ours, Flow) | lookahead | 28.2556 | 4.6278 | 0.1333 | 0.3444 | 0.6333 | 0.8574 | 0.0001 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 28.3250 | 4.6185 | 0.1315 | 0.3444 | 0.6315 | 0.8593 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | lookahead | 28.2491 | 4.6259 | 0.1333 | 0.3444 | 0.6333 | 0.8593 | 0.0002 |
| SRF w/ AR Variant | rate_greedy | 28.3495 | 4.6093 | 0.1296 | 0.3426 | 0.6315 | 0.8593 | 0.0002 |
| SRF w/ AR Variant | lookahead | 28.2593 | 4.6241 | 0.1315 | 0.3444 | 0.6333 | 0.8611 | 0.0002 |
| SRF-AR-Shuffled | rate_greedy | 28.3431 | 4.6074 | 0.1296 | 0.3426 | 0.6315 | 0.8593 | 0.0002 |
| SRF-AR-Shuffled | lookahead | 28.2463 | 4.6130 | 0.1333 | 0.3444 | 0.6333 | 0.8611 | 0.0001 |
| Longitudinal Chow-Liu Forest | rate_greedy | 28.2106 | 4.6019 | 0.1333 | 0.3444 | 0.6333 | 0.8648 | 0.0003 |
| Longitudinal Chow-Liu Forest | lookahead | 28.2185 | 4.6093 | 0.1333 | 0.3444 | 0.6333 | 0.8556 | 0.0004 |
| Vanilla Flow | rate_greedy | 28.3125 | 4.6185 | 0.1333 | 0.3407 | 0.6296 | 0.8593 | 0.0005 |
| Vanilla Flow | lookahead | 28.1977 | 4.6315 | 0.1333 | 0.3444 | 0.6333 | 0.8611 | 0.0003 |
| Vanilla AR | rate_greedy | 28.2935 | 4.6093 | 0.1333 | 0.3444 | 0.6315 | 0.8593 | 0.0002 |
| Vanilla AR | lookahead | 28.1551 | 4.6074 | 0.1333 | 0.3426 | 0.6352 | 0.8667 | 0.0002 |
| Longitudinal HMM-Bayesian | rate_greedy | 28.2255 | 4.6019 | 0.1333 | 0.3444 | 0.6333 | 0.8667 | 0.0003 |
| Longitudinal HMM-Bayesian | lookahead | 28.2093 | 4.6130 | 0.1333 | 0.3444 | 0.6333 | 0.8611 | 0.0003 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 27.7889 | 4.4667 | 0.1444 | 0.3611 | 0.6833 | 0.8667 | 0.0000 |

## `coupled` Family (`6` Routine-Coupled Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 15.7949 | 3.6315 | 0.7907 | 0.9241 | 0.9741 | 0.9889 | 0.0001 |
| SRF (Ours, Flow) | lookahead | 15.5542 | 3.6389 | 0.7981 | 0.9296 | 0.9778 | 0.9889 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 15.8051 | 3.6333 | 0.7907 | 0.9241 | 0.9741 | 0.9889 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | lookahead | 15.5505 | 3.6407 | 0.7963 | 0.9296 | 0.9778 | 0.9889 | 0.0002 |
| SRF w/ AR Variant | rate_greedy | 15.9042 | 3.6426 | 0.7796 | 0.9148 | 0.9667 | 0.9889 | 0.0004 |
| SRF w/ AR Variant | lookahead | 15.5958 | 3.6444 | 0.7907 | 0.9296 | 0.9759 | 0.9889 | 0.0002 |
| SRF-AR-Shuffled | rate_greedy | 15.9042 | 3.6426 | 0.7796 | 0.9148 | 0.9667 | 0.9889 | 0.0004 |
| SRF-AR-Shuffled | lookahead | 15.5995 | 3.6444 | 0.7907 | 0.9278 | 0.9759 | 0.9889 | 0.0002 |
| Longitudinal Chow-Liu Forest | rate_greedy | 15.8968 | 3.6222 | 0.7759 | 0.9111 | 0.9667 | 0.9889 | 0.0014 |
| Longitudinal Chow-Liu Forest | lookahead | 15.6801 | 3.6278 | 0.7870 | 0.9185 | 0.9722 | 0.9889 | 0.0012 |
| Vanilla Flow | rate_greedy | 15.8718 | 3.6315 | 0.7889 | 0.9167 | 0.9685 | 0.9889 | 0.0005 |
| Vanilla Flow | lookahead | 15.5875 | 3.6481 | 0.8000 | 0.9278 | 0.9741 | 0.9889 | 0.0005 |
| Vanilla AR | rate_greedy | 15.9458 | 3.6407 | 0.7815 | 0.9130 | 0.9648 | 0.9889 | 0.0005 |
| Vanilla AR | lookahead | 15.6245 | 3.6444 | 0.7889 | 0.9296 | 0.9759 | 0.9889 | 0.0005 |
| Longitudinal HMM-Bayesian | rate_greedy | 15.9088 | 3.6315 | 0.7833 | 0.9111 | 0.9667 | 0.9889 | 0.0006 |
| Longitudinal HMM-Bayesian | lookahead | 15.6333 | 3.6389 | 0.7926 | 0.9241 | 0.9685 | 0.9889 | 0.0004 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 15.1722 | 3.5611 | 0.8278 | 0.9389 | 0.9778 | 0.9889 | 0.0000 |

## `general` Family (`6` Uniform Dynamic Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 25.0588 | 4.3519 | 0.2444 | 0.4926 | 0.7852 | 0.9296 | 0.0003 |
| SRF (Ours, Flow) | lookahead | 24.9097 | 4.3722 | 0.2667 | 0.4944 | 0.7833 | 0.9259 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 25.0755 | 4.3556 | 0.2444 | 0.4926 | 0.7852 | 0.9296 | 0.0002 |
| SRF-Shuffled (Exact Marginals) | lookahead | 24.9106 | 4.3704 | 0.2667 | 0.4944 | 0.7852 | 0.9259 | 0.0001 |
| SRF w/ AR Variant | rate_greedy | 25.0403 | 4.3444 | 0.2444 | 0.4926 | 0.7852 | 0.9315 | 0.0003 |
| SRF w/ AR Variant | lookahead | 24.8523 | 4.3611 | 0.2667 | 0.4944 | 0.7870 | 0.9315 | 0.0002 |
| SRF-AR-Shuffled | rate_greedy | 25.0333 | 4.3426 | 0.2444 | 0.4926 | 0.7852 | 0.9315 | 0.0002 |
| SRF-AR-Shuffled | lookahead | 24.8495 | 4.3593 | 0.2667 | 0.4963 | 0.7870 | 0.9296 | 0.0001 |
| Longitudinal Chow-Liu Forest | rate_greedy | 24.9708 | 4.3426 | 0.2389 | 0.4926 | 0.7852 | 0.9370 | 0.0012 |
| Longitudinal Chow-Liu Forest | lookahead | 24.8218 | 4.3537 | 0.2611 | 0.4926 | 0.7870 | 0.9315 | 0.0009 |
| Vanilla Flow | rate_greedy | 25.0255 | 4.3519 | 0.2426 | 0.4889 | 0.7815 | 0.9333 | 0.0006 |
| Vanilla Flow | lookahead | 24.8944 | 4.3759 | 0.2667 | 0.4944 | 0.7815 | 0.9315 | 0.0002 |
| Vanilla AR | rate_greedy | 25.0264 | 4.3426 | 0.2444 | 0.4907 | 0.7815 | 0.9333 | 0.0003 |
| Vanilla AR | lookahead | 24.8634 | 4.3593 | 0.2667 | 0.4944 | 0.7815 | 0.9315 | 0.0002 |
| Longitudinal HMM-Bayesian | rate_greedy | 24.9458 | 4.3407 | 0.2389 | 0.4907 | 0.7870 | 0.9370 | 0.0005 |
| Longitudinal HMM-Bayesian | lookahead | 24.7764 | 4.3481 | 0.2611 | 0.4926 | 0.7870 | 0.9370 | 0.0004 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 24.5639 | 4.2667 | 0.2667 | 0.5111 | 0.7889 | 0.9444 | 0.0000 |

## Joint Probabilistic Forecasting & Hidden-Coupling Discovery on `HOMER+`

| Predictor | Joint Brier ↓ | Joint NLL ↓ | Exact Joint Top-1 ↑ | Single Top-1 ↑ | Hit@4 ↑ | Mixed g_ij AUROC | Mixed |g*R| AUROC ↑ | Mixed |g*R| AUPRC ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | 0.2336 | 0.5989 | 0.8457 | 0.9673 | 0.9691 | 0.4456 | 0.4539 | 0.0772 |
| SRF-Shuffled (Exact Marginals) | 0.2341 | 0.5997 | 0.8444 | 0.9673 | 0.9665 | — | — | — |
| SRF w/ AR Variant | 0.2329 | 0.6133 | 0.8500 | 0.9682 | 0.9683 | 0.4481 | 0.4483 | 0.1080 |
| SRF-AR-Shuffled | 0.2337 | 0.6184 | 0.8494 | 0.9682 | 0.9668 | — | — | — |
| Longitudinal Chow-Liu Forest | 0.2557 | 0.6177 | 0.8364 | 0.9644 | 0.9699 | — | — | — |
| Vanilla Flow | 0.2384 | 0.6475 | 0.8481 | 0.9687 | 0.9710 | — | — | — |
| Vanilla AR | 0.2384 | 0.6114 | 0.8481 | 0.9677 | 0.9704 | — | — | — |
| Longitudinal HMM-Bayesian | 0.2673 | 0.7077 | 0.8284 | 0.9633 | 0.9530 | — | — | — |

## Per-Household Breakdown (`rate_greedy`)

| Household | Predictor | Modeled Travel (m) ↓ | Visits ↓ | FA@25m ↑ | FA@30m ↑ |
| --- | --- | --- | --- | --- | --- |
| HouseholdA | SRF (Ours, Flow) | 22.0829 | 4.0259 | 0.6019 | 0.8315 |
| HouseholdA | SRF-Shuffled (Exact Marginals) | 22.0829 | 4.0259 | 0.6019 | 0.8315 |
| HouseholdA | Longitudinal Chow-Liu Forest | 22.1005 | 4.0111 | 0.5963 | 0.8296 |
| HouseholdA | Vanilla Flow | 22.1588 | 4.0204 | 0.5963 | 0.8259 |
| HouseholdA | Vanilla AR | 22.1542 | 4.0259 | 0.5981 | 0.8222 |
| HouseholdA | Longitudinal HMM-Bayesian | 22.1236 | 4.0130 | 0.5944 | 0.8278 |
| HouseholdB | SRF (Ours, Flow) | 23.8245 | 4.2889 | 0.5815 | 0.7500 |
| HouseholdB | SRF-Shuffled (Exact Marginals) | 23.8412 | 4.2926 | 0.5815 | 0.7500 |
| HouseholdB | Longitudinal Chow-Liu Forest | 23.7361 | 4.2741 | 0.5741 | 0.7481 |
| HouseholdB | Vanilla Flow | 23.8065 | 4.2907 | 0.5722 | 0.7481 |
| HouseholdB | Vanilla AR | 23.8468 | 4.2815 | 0.5722 | 0.7444 |
| HouseholdB | Longitudinal HMM-Bayesian | 23.7685 | 4.2907 | 0.5741 | 0.7500 |
| HouseholdC | SRF (Ours, Flow) | 23.2713 | 4.2870 | 0.5778 | 0.8093 |
| HouseholdC | SRF-Shuffled (Exact Marginals) | 23.2815 | 4.2889 | 0.5778 | 0.8093 |
| HouseholdC | Longitudinal Chow-Liu Forest | 23.2417 | 4.2815 | 0.5778 | 0.8074 |
| HouseholdC | Vanilla Flow | 23.2444 | 4.2907 | 0.5778 | 0.8056 |
| HouseholdC | Vanilla AR | 23.2648 | 4.2852 | 0.5778 | 0.8111 |
| HouseholdC | Longitudinal HMM-Bayesian | 23.1880 | 4.2704 | 0.5778 | 0.8093 |

## 30-Test-Day Cluster-Paired 95% Confidence Intervals (`t_{0.975, 29} = 2.045`)

| Scope | Left | Right | Policy | Metric | Day Clusters | Delta (Left - Right) | 95% Lower | 95% Upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | -0.0090 | -0.0202 | 0.0023 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | visits | 30 | -0.0019 | -0.0046 | 0.0009 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_20m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | travel_meters | 30 | 0.0031 | -0.0105 | 0.0167 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | visits | 30 | 0.0006 | -0.0053 | 0.0065 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_20m | 30 | 0.0006 | -0.0006 | 0.0019 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_25m | 30 | 0.0000 | -0.0018 | 0.0018 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_30m | 30 | -0.0006 | -0.0019 | 0.0006 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | forecast | joint_brier | 30 | -0.0006 | -0.0010 | -0.0001 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | forecast | joint_nll | 30 | -0.0008 | -0.0136 | 0.0120 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | 0.0335 | -0.0637 | 0.1306 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | visits | 30 | 0.0117 | -0.0046 | 0.0280 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_20m | 30 | 0.0062 | -0.0018 | 0.0142 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | 0.0043 | -0.0026 | 0.0113 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | 0.0019 | -0.0019 | 0.0056 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | travel_meters | 30 | -0.0003 | -0.0859 | 0.0853 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | visits | 30 | 0.0160 | -0.0023 | 0.0344 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_20m | 30 | 0.0056 | -0.0020 | 0.0131 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_25m | 30 | 0.0043 | -0.0039 | 0.0126 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_30m | 30 | 0.0006 | -0.0043 | 0.0056 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | forecast | joint_brier | 30 | -0.0222 | -0.0530 | 0.0087 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | forecast | joint_nll | 30 | -0.0188 | -0.1015 | 0.0639 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | -0.0103 | -0.0949 | 0.0742 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | visits | 30 | 0.0000 | -0.0124 | 0.0124 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_20m | 30 | 0.0006 | -0.0036 | 0.0049 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | 0.0049 | 0.0002 | 0.0097 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | 0.0037 | -0.0012 | 0.0086 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | travel_meters | 30 | 0.0133 | -0.0524 | 0.0789 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | visits | 30 | -0.0056 | -0.0227 | 0.0116 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_20m | 30 | -0.0006 | -0.0040 | 0.0028 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_25m | 30 | 0.0006 | -0.0016 | 0.0028 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_30m | 30 | 0.0019 | -0.0015 | 0.0052 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | forecast | joint_brier | 30 | -0.0048 | -0.0167 | 0.0070 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | forecast | joint_nll | 30 | -0.0486 | -0.1056 | 0.0084 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | -0.0290 | -0.1061 | 0.0481 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | visits | 30 | 0.0031 | -0.0114 | 0.0176 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_20m | 30 | 0.0025 | -0.0032 | 0.0081 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0043 | -0.0026 | 0.0113 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | 0.0043 | -0.0013 | 0.0100 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | travel_meters | 30 | 0.0255 | -0.0474 | 0.0983 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | visits | 30 | 0.0093 | -0.0074 | 0.0259 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_20m | 30 | 0.0031 | -0.0021 | 0.0082 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_25m | 30 | 0.0006 | -0.0053 | 0.0065 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_30m | 30 | 0.0006 | -0.0036 | 0.0049 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | forecast | joint_brier | 30 | -0.0048 | -0.0194 | 0.0098 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | forecast | joint_nll | 30 | -0.0125 | -0.0540 | 0.0291 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | 0.0329 | -0.0662 | 0.1320 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | visits | 30 | 0.0093 | -0.0079 | 0.0265 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_20m | 30 | 0.0037 | -0.0029 | 0.0104 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0049 | -0.0025 | 0.0124 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | 0.0012 | -0.0032 | 0.0057 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | travel_meters | 30 | 0.0335 | -0.0553 | 0.1223 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | visits | 30 | 0.0130 | -0.0074 | 0.0334 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_20m | 30 | 0.0037 | -0.0022 | 0.0096 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_25m | 30 | 0.0025 | -0.0050 | 0.0099 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_30m | 30 | 0.0019 | -0.0037 | 0.0074 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | forecast | joint_brier | 30 | -0.0337 | -0.0614 | -0.0061 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | forecast | joint_nll | 30 | -0.1088 | -0.1950 | -0.0226 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | travel_meters | 30 | -0.0384 | -0.0984 | 0.0215 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | visits | 30 | 0.0019 | -0.0108 | 0.0145 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_20m | 30 | 0.0043 | -0.0000 | 0.0086 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_25m | 30 | 0.0037 | -0.0016 | 0.0090 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_30m | 30 | 0.0025 | -0.0015 | 0.0064 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | travel_meters | 30 | 0.0040 | -0.0651 | 0.0731 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | visits | 30 | 0.0031 | -0.0122 | 0.0184 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_20m | 30 | 0.0031 | -0.0006 | 0.0068 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_25m | 30 | 0.0000 | -0.0041 | 0.0041 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_30m | 30 | -0.0006 | -0.0045 | 0.0032 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | forecast | joint_brier | 30 | 0.0007 | -0.0124 | 0.0138 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | forecast | joint_nll | 30 | -0.0144 | -0.0618 | 0.0331 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | travel_meters | 30 | 0.0045 | -0.0050 | 0.0139 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | visits | 30 | 0.0012 | -0.0013 | 0.0038 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_20m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | travel_meters | 30 | 0.0040 | -0.0056 | 0.0136 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | visits | 30 | 0.0043 | -0.0000 | 0.0086 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_20m | 30 | -0.0006 | -0.0019 | 0.0006 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | forecast | joint_brier | 30 | -0.0008 | -0.0017 | 0.0001 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | forecast | joint_nll | 30 | -0.0052 | -0.0107 | 0.0004 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | travel_meters | 30 | 0.0065 | -0.0091 | 0.0221 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | -0.0306 | -0.0930 | 0.0319 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | 0.1144 | -0.0619 | 0.2906 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | -0.0019 | -0.0056 | 0.0019 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | travel_meters | 30 | 0.0370 | -0.1516 | 0.2257 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | -0.1471 | -0.4389 | 0.1448 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | 0.0200 | -0.0038 | 0.0438 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | 0.0097 | -0.0030 | 0.0224 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | 0.0125 | -0.0745 | 0.0995 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | 0.0037 | -0.0016 | 0.0090 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | travel_meters | 30 | 0.0579 | -0.0714 | 0.1872 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | -0.0512 | -0.3208 | 0.2183 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | 0.0075 | -0.0062 | 0.0212 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | 0.0083 | -0.0042 | 0.0209 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | 0.0315 | -0.0906 | 0.1536 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | 0.0000 | -0.0109 | 0.0109 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | travel_meters | 30 | 0.1005 | -0.0302 | 0.2312 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_30m | 30 | -0.0019 | -0.0104 | 0.0067 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | -0.1430 | -0.3470 | 0.0609 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0117 | -0.0037 | 0.0270 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | 0.0088 | -0.0082 | 0.0258 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | 0.0995 | -0.0567 | 0.2557 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | -0.0019 | -0.0056 | 0.0019 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | travel_meters | 30 | 0.0463 | -0.1191 | 0.2117 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_30m | 30 | 0.0000 | 0.0000 | 0.0000 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | -0.1831 | -0.5327 | 0.1665 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0214 | -0.0044 | 0.0472 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | 0.0111 | -0.0067 | 0.0289 |
