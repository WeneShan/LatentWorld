# Upgrade 3: Closed-Loop Travel-Budgeted Multi-Object Search on External `HOMER+` (CoRL 2023)

- **External Dataset**: `HOMER+` (Patel, Prakash & Chernova, CoRL 2023) — `HouseholdA`, `HouseholdB`, `HouseholdC`.
- **Chronological Split per Household**: `55` train days (`000..054`), `10` val days (`055..064`), `10` official held-out test days (`test/000..009`).
- **Unconditioned Held-Out Benchmark Scale**: `30` independent held-out household-days, `540` held-out `Q=6` search episodes × `3` seeds = **`1620` paired evaluations per method/policy** (selected strictly from `train55` pools and `train55` daytime schedule with zero test-truth filtering; out-of-support episode rate `0.00%`).
- **Shared-Furniture Floorplan Search**: Robot starts at `hallway_hub`; visiting receptacle `u` traverses modeled VirtualHome room-and-`CLOSE`-adjacency floorplan distance `d(pos, u)` (meters) and simultaneously reveals presence/absence of **all** target objects for which `u` is a candidate receptacle.

## Primary Unconditioned Benchmark (`540` Held-Out Episodes × `3` Seeds)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 23.5648 | 4.3358 | 0.3772 | 0.5667 | 0.7722 | 0.9123 | 0.0051 |
| SRF (Ours, Flow) | lookahead | 23.4225 | 4.3623 | 0.3833 | 0.5735 | 0.7790 | 0.9123 | 0.0044 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 23.5248 | 4.3284 | 0.3784 | 0.5698 | 0.7753 | 0.9148 | 0.0009 |
| SRF-Shuffled (Exact Marginals) | lookahead | 23.4424 | 4.3654 | 0.3821 | 0.5759 | 0.7796 | 0.9148 | 0.0008 |
| SRF w/ AR Variant | rate_greedy | 23.5407 | 4.3259 | 0.3778 | 0.5685 | 0.7753 | 0.9142 | 0.0058 |
| SRF w/ AR Variant | lookahead | 23.3551 | 4.3481 | 0.3883 | 0.5728 | 0.7802 | 0.9142 | 0.0056 |
| SRF-AR-Shuffled | rate_greedy | 23.5276 | 4.3198 | 0.3778 | 0.5710 | 0.7765 | 0.9142 | 0.0010 |
| SRF-AR-Shuffled | lookahead | 23.3556 | 4.3488 | 0.3833 | 0.5765 | 0.7821 | 0.9173 | 0.0009 |
| Longitudinal Chow-Liu Forest | rate_greedy | 23.6352 | 4.3302 | 0.3648 | 0.5623 | 0.7617 | 0.9043 | 0.0181 |
| Longitudinal Chow-Liu Forest | lookahead | 23.4938 | 4.3784 | 0.3691 | 0.5648 | 0.7722 | 0.9099 | 0.0178 |
| Vanilla Flow | rate_greedy | 23.5076 | 4.3241 | 0.3815 | 0.5654 | 0.7716 | 0.9130 | 0.0098 |
| Vanilla Flow | lookahead | 23.3517 | 4.3401 | 0.3883 | 0.5691 | 0.7753 | 0.9148 | 0.0095 |
| Vanilla AR | rate_greedy | 23.6003 | 4.3370 | 0.3716 | 0.5648 | 0.7704 | 0.9099 | 0.0051 |
| Vanilla AR | lookahead | 23.4279 | 4.3642 | 0.3778 | 0.5728 | 0.7827 | 0.9099 | 0.0047 |
| Longitudinal HMM-Bayesian | rate_greedy | 23.7665 | 4.3636 | 0.3512 | 0.5611 | 0.7691 | 0.9049 | 0.0021 |
| Longitudinal HMM-Bayesian | lookahead | 23.7535 | 4.4191 | 0.3506 | 0.5623 | 0.7710 | 0.9093 | 0.0018 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 22.5083 | 4.0981 | 0.4130 | 0.6037 | 0.8167 | 0.9333 | 0.0000 |

## Active Routine Secondary Slice (`>=2` Queried Objects Displaced, `142` Episodes/Seed)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 20.6567 | 4.6268 | 0.5258 | 0.7113 | 0.8545 | 0.9624 | 0.0101 |
| SRF (Ours, Flow) | lookahead | 20.6109 | 4.6714 | 0.5188 | 0.7207 | 0.8545 | 0.9577 | 0.0089 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 20.6579 | 4.6150 | 0.5282 | 0.7089 | 0.8568 | 0.9624 | 0.0015 |
| SRF-Shuffled (Exact Marginals) | lookahead | 20.8169 | 4.7089 | 0.5094 | 0.7254 | 0.8568 | 0.9531 | 0.0013 |
| SRF w/ AR Variant | rate_greedy | 20.5546 | 4.5962 | 0.5258 | 0.7160 | 0.8545 | 0.9695 | 0.0120 |
| SRF w/ AR Variant | lookahead | 20.4859 | 4.6573 | 0.5329 | 0.7324 | 0.8592 | 0.9531 | 0.0119 |
| SRF-AR-Shuffled | rate_greedy | 20.6074 | 4.5915 | 0.5258 | 0.7183 | 0.8545 | 0.9648 | 0.0016 |
| SRF-AR-Shuffled | lookahead | 20.6872 | 4.6808 | 0.5164 | 0.7254 | 0.8545 | 0.9554 | 0.0015 |
| Longitudinal Chow-Liu Forest | rate_greedy | 20.7529 | 4.6150 | 0.5117 | 0.7089 | 0.8286 | 0.9577 | 0.0401 |
| Longitudinal Chow-Liu Forest | lookahead | 20.6250 | 4.6808 | 0.5094 | 0.7113 | 0.8498 | 0.9554 | 0.0366 |
| Vanilla Flow | rate_greedy | 20.5117 | 4.6080 | 0.5352 | 0.7183 | 0.8521 | 0.9624 | 0.0217 |
| Vanilla Flow | lookahead | 20.5563 | 4.6620 | 0.5305 | 0.7183 | 0.8498 | 0.9484 | 0.0206 |
| Vanilla AR | rate_greedy | 20.7447 | 4.6197 | 0.5141 | 0.7089 | 0.8427 | 0.9648 | 0.0097 |
| Vanilla AR | lookahead | 20.7042 | 4.6761 | 0.5117 | 0.7136 | 0.8592 | 0.9531 | 0.0092 |
| Longitudinal HMM-Bayesian | rate_greedy | 21.3192 | 4.6901 | 0.4765 | 0.6925 | 0.8521 | 0.9460 | 0.0035 |
| Longitudinal HMM-Bayesian | lookahead | 21.7001 | 4.8451 | 0.4390 | 0.6925 | 0.8474 | 0.9507 | 0.0030 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 19.1937 | 4.2535 | 0.5915 | 0.7606 | 0.9085 | 0.9789 | 0.0000 |

## Headline `mixed` Family (`4` Routine-Coupled + `2` Independent Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 28.6634 | 4.6963 | 0.1315 | 0.3463 | 0.6167 | 0.8389 | 0.0015 |
| SRF (Ours, Flow) | lookahead | 28.6356 | 4.7130 | 0.1296 | 0.3463 | 0.6222 | 0.8315 | 0.0016 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 28.6412 | 4.6889 | 0.1315 | 0.3463 | 0.6185 | 0.8426 | 0.0005 |
| SRF-Shuffled (Exact Marginals) | lookahead | 28.6486 | 4.7074 | 0.1296 | 0.3463 | 0.6204 | 0.8352 | 0.0005 |
| SRF w/ AR Variant | rate_greedy | 28.6227 | 4.6778 | 0.1315 | 0.3444 | 0.6185 | 0.8407 | 0.0020 |
| SRF w/ AR Variant | lookahead | 28.6097 | 4.7037 | 0.1315 | 0.3426 | 0.6222 | 0.8296 | 0.0018 |
| SRF-AR-Shuffled | rate_greedy | 28.6227 | 4.6759 | 0.1315 | 0.3444 | 0.6185 | 0.8407 | 0.0006 |
| SRF-AR-Shuffled | lookahead | 28.5690 | 4.6963 | 0.1315 | 0.3444 | 0.6204 | 0.8352 | 0.0006 |
| Longitudinal Chow-Liu Forest | rate_greedy | 28.6009 | 4.6759 | 0.1296 | 0.3426 | 0.6167 | 0.8370 | 0.0037 |
| Longitudinal Chow-Liu Forest | lookahead | 28.5338 | 4.7000 | 0.1278 | 0.3444 | 0.6222 | 0.8259 | 0.0041 |
| Vanilla Flow | rate_greedy | 28.6074 | 4.6815 | 0.1315 | 0.3444 | 0.6148 | 0.8370 | 0.0023 |
| Vanilla Flow | lookahead | 28.5667 | 4.6963 | 0.1296 | 0.3444 | 0.6185 | 0.8315 | 0.0026 |
| Vanilla AR | rate_greedy | 28.5667 | 4.6704 | 0.1315 | 0.3463 | 0.6185 | 0.8426 | 0.0014 |
| Vanilla AR | lookahead | 28.5588 | 4.6944 | 0.1315 | 0.3463 | 0.6222 | 0.8352 | 0.0015 |
| Longitudinal HMM-Bayesian | rate_greedy | 28.6111 | 4.6889 | 0.1333 | 0.3444 | 0.6167 | 0.8333 | 0.0009 |
| Longitudinal HMM-Bayesian | lookahead | 28.5468 | 4.7056 | 0.1278 | 0.3444 | 0.6222 | 0.8315 | 0.0009 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 27.7889 | 4.4667 | 0.1444 | 0.3611 | 0.6833 | 0.8667 | 0.0000 |

## `coupled` Family (`6` Routine-Coupled Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 16.4366 | 3.8222 | 0.7611 | 0.8852 | 0.9593 | 0.9852 | 0.0109 |
| SRF (Ours, Flow) | lookahead | 16.2551 | 3.8519 | 0.7593 | 0.8963 | 0.9722 | 0.9889 | 0.0092 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 16.3486 | 3.8093 | 0.7648 | 0.8963 | 0.9630 | 0.9889 | 0.0017 |
| SRF-Shuffled (Exact Marginals) | lookahead | 16.3102 | 3.8630 | 0.7593 | 0.9037 | 0.9741 | 0.9889 | 0.0013 |
| SRF w/ AR Variant | rate_greedy | 16.4204 | 3.8167 | 0.7630 | 0.8926 | 0.9593 | 0.9852 | 0.0123 |
| SRF w/ AR Variant | lookahead | 16.1977 | 3.8426 | 0.7722 | 0.8963 | 0.9685 | 0.9833 | 0.0119 |
| SRF-AR-Shuffled | rate_greedy | 16.3935 | 3.8037 | 0.7630 | 0.8981 | 0.9574 | 0.9852 | 0.0016 |
| SRF-AR-Shuffled | lookahead | 16.2593 | 3.8481 | 0.7611 | 0.9037 | 0.9704 | 0.9889 | 0.0014 |
| Longitudinal Chow-Liu Forest | rate_greedy | 16.7361 | 3.8407 | 0.7259 | 0.8741 | 0.9259 | 0.9741 | 0.0435 |
| Longitudinal Chow-Liu Forest | lookahead | 16.5903 | 3.9093 | 0.7185 | 0.8778 | 0.9500 | 0.9870 | 0.0403 |
| Vanilla Flow | rate_greedy | 16.3134 | 3.7944 | 0.7741 | 0.8907 | 0.9574 | 0.9870 | 0.0227 |
| Vanilla Flow | lookahead | 16.1963 | 3.8241 | 0.7741 | 0.8926 | 0.9611 | 0.9870 | 0.0214 |
| Vanilla AR | rate_greedy | 16.5773 | 3.8315 | 0.7463 | 0.8778 | 0.9500 | 0.9870 | 0.0113 |
| Vanilla AR | lookahead | 16.3579 | 3.8667 | 0.7426 | 0.8926 | 0.9778 | 0.9889 | 0.0101 |
| Longitudinal HMM-Bayesian | rate_greedy | 17.0949 | 3.9259 | 0.6815 | 0.8648 | 0.9389 | 0.9833 | 0.0039 |
| Longitudinal HMM-Bayesian | lookahead | 17.3250 | 4.0222 | 0.6759 | 0.8722 | 0.9426 | 0.9833 | 0.0033 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 15.1722 | 3.5611 | 0.8278 | 0.9389 | 0.9778 | 0.9889 | 0.0000 |

## `general` Family (`6` Uniform Dynamic Objects)

| Predictor | Policy | Modeled Travel (m) ↓ | Visits ↓ | FA@20m ↑ | FA@25m ↑ | FA@30m ↑ | FA@35m ↑ | 1st-Visit Cross-Obj Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | rate_greedy | 25.5944 | 4.4889 | 0.2389 | 0.4685 | 0.7407 | 0.9130 | 0.0030 |
| SRF (Ours, Flow) | lookahead | 25.3769 | 4.5222 | 0.2611 | 0.4778 | 0.7426 | 0.9167 | 0.0023 |
| SRF-Shuffled (Exact Marginals) | rate_greedy | 25.5847 | 4.4870 | 0.2389 | 0.4667 | 0.7444 | 0.9130 | 0.0006 |
| SRF-Shuffled (Exact Marginals) | lookahead | 25.3685 | 4.5259 | 0.2574 | 0.4778 | 0.7444 | 0.9204 | 0.0006 |
| SRF w/ AR Variant | rate_greedy | 25.5792 | 4.4833 | 0.2389 | 0.4685 | 0.7481 | 0.9167 | 0.0030 |
| SRF w/ AR Variant | lookahead | 25.2579 | 4.4981 | 0.2611 | 0.4796 | 0.7500 | 0.9296 | 0.0031 |
| SRF-AR-Shuffled | rate_greedy | 25.5667 | 4.4796 | 0.2389 | 0.4704 | 0.7537 | 0.9167 | 0.0007 |
| SRF-AR-Shuffled | lookahead | 25.2384 | 4.5019 | 0.2574 | 0.4815 | 0.7556 | 0.9278 | 0.0007 |
| Longitudinal Chow-Liu Forest | rate_greedy | 25.5685 | 4.4741 | 0.2389 | 0.4704 | 0.7426 | 0.9019 | 0.0071 |
| Longitudinal Chow-Liu Forest | lookahead | 25.3574 | 4.5259 | 0.2611 | 0.4722 | 0.7444 | 0.9167 | 0.0088 |
| Vanilla Flow | rate_greedy | 25.6019 | 4.4963 | 0.2389 | 0.4611 | 0.7426 | 0.9148 | 0.0045 |
| Vanilla Flow | lookahead | 25.2921 | 4.5000 | 0.2611 | 0.4704 | 0.7463 | 0.9259 | 0.0044 |
| Vanilla AR | rate_greedy | 25.6569 | 4.5093 | 0.2370 | 0.4704 | 0.7426 | 0.9000 | 0.0027 |
| Vanilla AR | lookahead | 25.3671 | 4.5315 | 0.2593 | 0.4796 | 0.7481 | 0.9056 | 0.0025 |
| Longitudinal HMM-Bayesian | rate_greedy | 25.5935 | 4.4759 | 0.2389 | 0.4741 | 0.7519 | 0.8981 | 0.0015 |
| Longitudinal HMM-Bayesian | lookahead | 25.3889 | 4.5296 | 0.2481 | 0.4704 | 0.7481 | 0.9130 | 0.0013 |
| Omniscient Shortest Tour (Lower/Upper Bound) | rate_greedy | 24.5639 | 4.2667 | 0.2667 | 0.5111 | 0.7889 | 0.9444 | 0.0000 |

## Joint Probabilistic Forecasting & Hidden-Coupling Discovery on `HOMER+`

| Predictor | Joint Brier ↓ | Joint NLL ↓ | Exact Joint Top-1 ↑ | Single Top-1 ↑ | Hit@4 ↑ | Mixed g_ij AUROC | Mixed |g*R| AUROC ↑ | Mixed |g*R| AUPRC ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRF (Ours, Flow) | 0.4880 | 1.4013 | 0.6457 | 0.9149 | 0.8951 | 0.5847 | 0.6896 | 0.2527 |
| SRF-Shuffled (Exact Marginals) | 0.4921 | 1.5385 | 0.6488 | 0.9149 | 0.8698 | — | — | — |
| SRF w/ AR Variant | 0.4779 | 1.3728 | 0.6577 | 0.9176 | 0.9049 | 0.5641 | 0.7215 | 0.3354 |
| SRF-AR-Shuffled | 0.4829 | 1.4979 | 0.6574 | 0.9176 | 0.8812 | — | — | — |
| Longitudinal Chow-Liu Forest | 0.5557 | 1.3921 | 0.6259 | 0.9021 | 0.9037 | — | — | — |
| Vanilla Flow | 0.5018 | 1.4997 | 0.6571 | 0.9165 | 0.8956 | — | — | — |
| Vanilla AR | 0.4969 | 1.4518 | 0.6377 | 0.9110 | 0.8917 | — | — | — |
| Longitudinal HMM-Bayesian | 0.5880 | 1.8513 | 0.5963 | 0.8995 | 0.8380 | — | — | — |

## Per-Household Breakdown (`rate_greedy`)

| Household | Predictor | Modeled Travel (m) ↓ | Visits ↓ | FA@25m ↑ | FA@30m ↑ |
| --- | --- | --- | --- | --- | --- |
| HouseholdA | SRF (Ours, Flow) | 22.8676 | 4.1963 | 0.5667 | 0.7870 |
| HouseholdA | SRF-Shuffled (Exact Marginals) | 22.8389 | 4.1870 | 0.5722 | 0.7926 |
| HouseholdA | Longitudinal Chow-Liu Forest | 22.7606 | 4.1593 | 0.5685 | 0.7907 |
| HouseholdA | Vanilla Flow | 22.8097 | 4.1815 | 0.5574 | 0.7833 |
| HouseholdA | Vanilla AR | 22.9801 | 4.1907 | 0.5593 | 0.7796 |
| HouseholdA | Longitudinal HMM-Bayesian | 23.2069 | 4.1815 | 0.5537 | 0.7889 |
| HouseholdB | SRF (Ours, Flow) | 24.3755 | 4.4574 | 0.5593 | 0.7463 |
| HouseholdB | SRF-Shuffled (Exact Marginals) | 24.3171 | 4.4444 | 0.5611 | 0.7481 |
| HouseholdB | Longitudinal Chow-Liu Forest | 24.3296 | 4.4148 | 0.5556 | 0.7296 |
| HouseholdB | Vanilla Flow | 24.2389 | 4.4315 | 0.5648 | 0.7444 |
| HouseholdB | Vanilla AR | 24.3514 | 4.4593 | 0.5611 | 0.7407 |
| HouseholdB | Longitudinal HMM-Bayesian | 24.2875 | 4.4370 | 0.5574 | 0.7444 |
| HouseholdC | SRF (Ours, Flow) | 23.4514 | 4.3537 | 0.5741 | 0.7833 |
| HouseholdC | SRF-Shuffled (Exact Marginals) | 23.4185 | 4.3537 | 0.5759 | 0.7852 |
| HouseholdC | Longitudinal Chow-Liu Forest | 23.8153 | 4.4167 | 0.5630 | 0.7648 |
| HouseholdC | Vanilla Flow | 23.4741 | 4.3593 | 0.5741 | 0.7870 |
| HouseholdC | Vanilla AR | 23.4694 | 4.3611 | 0.5741 | 0.7907 |
| HouseholdC | Longitudinal HMM-Bayesian | 23.8051 | 4.4722 | 0.5722 | 0.7741 |

## 30-Test-Day Cluster-Paired 95% Confidence Intervals (`t_{0.975, 29} = 2.045`)

| Scope | Left | Right | Policy | Metric | Day Clusters | Delta (Left - Right) | 95% Lower | 95% Upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | 0.0400 | -0.0052 | 0.0852 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | visits | 30 | 0.0074 | -0.0014 | 0.0162 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_20m | 30 | -0.0012 | -0.0053 | 0.0028 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | -0.0031 | -0.0072 | 0.0010 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | -0.0031 | -0.0063 | 0.0001 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | travel_meters | 30 | -0.0199 | -0.0856 | 0.0458 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | visits | 30 | -0.0031 | -0.0168 | 0.0106 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_20m | 30 | 0.0012 | -0.0039 | 0.0063 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_25m | 30 | -0.0025 | -0.0064 | 0.0015 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_30m | 30 | -0.0006 | -0.0045 | 0.0032 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | forecast | joint_brier | 30 | -0.0040 | -0.0077 | -0.0004 |
| all_episodes | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | forecast | joint_nll | 30 | -0.1372 | -0.2022 | -0.0722 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | -0.0704 | -0.2793 | 0.1386 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | visits | 30 | 0.0056 | -0.0274 | 0.0385 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_20m | 30 | 0.0123 | -0.0009 | 0.0256 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | 0.0043 | -0.0064 | 0.0150 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | 0.0105 | -0.0015 | 0.0225 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | travel_meters | 30 | -0.0713 | -0.2290 | 0.0864 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | visits | 30 | -0.0160 | -0.0518 | 0.0197 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_20m | 30 | 0.0142 | -0.0013 | 0.0297 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_25m | 30 | 0.0086 | -0.0019 | 0.0192 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_30m | 30 | 0.0068 | -0.0012 | 0.0148 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | forecast | joint_brier | 30 | -0.0677 | -0.0874 | -0.0479 |
| all_episodes | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | forecast | joint_nll | 30 | 0.0092 | -0.0775 | 0.0958 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | 0.0573 | -0.0726 | 0.1871 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | visits | 30 | 0.0117 | -0.0046 | 0.0280 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_20m | 30 | -0.0043 | -0.0117 | 0.0031 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | 0.0012 | -0.0067 | 0.0091 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | 0.0006 | -0.0061 | 0.0073 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | travel_meters | 30 | 0.0708 | -0.0641 | 0.2058 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | visits | 30 | 0.0222 | 0.0035 | 0.0410 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_20m | 30 | -0.0049 | -0.0126 | 0.0028 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_25m | 30 | 0.0043 | -0.0031 | 0.0117 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_30m | 30 | 0.0037 | -0.0032 | 0.0106 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | forecast | joint_brier | 30 | -0.0138 | -0.0312 | 0.0037 |
| all_episodes | SRF (Ours, Flow) | Vanilla Flow | forecast | joint_nll | 30 | -0.0984 | -0.1835 | -0.0133 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | -0.0355 | -0.1707 | 0.0997 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | visits | 30 | -0.0012 | -0.0198 | 0.0174 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_20m | 30 | 0.0056 | -0.0022 | 0.0133 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0019 | -0.0059 | 0.0096 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | 0.0019 | -0.0055 | 0.0092 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | travel_meters | 30 | -0.0054 | -0.1106 | 0.0998 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | visits | 30 | -0.0019 | -0.0240 | 0.0203 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_20m | 30 | 0.0056 | -0.0034 | 0.0145 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_25m | 30 | 0.0006 | -0.0063 | 0.0075 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_30m | 30 | -0.0037 | -0.0098 | 0.0024 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | forecast | joint_brier | 30 | -0.0089 | -0.0182 | 0.0005 |
| all_episodes | SRF (Ours, Flow) | Vanilla AR | forecast | joint_nll | 30 | -0.0505 | -0.1096 | 0.0086 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | -0.2017 | -0.4005 | -0.0029 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | visits | 30 | -0.0278 | -0.0626 | 0.0071 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_20m | 30 | 0.0259 | 0.0103 | 0.0415 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0056 | -0.0058 | 0.0169 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | 0.0031 | -0.0080 | 0.0141 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | travel_meters | 30 | -0.3310 | -0.4944 | -0.1676 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | visits | 30 | -0.0568 | -0.0939 | -0.0197 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_20m | 30 | 0.0327 | 0.0198 | 0.0456 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_25m | 30 | 0.0111 | -0.0006 | 0.0228 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_30m | 30 | 0.0080 | -0.0020 | 0.0181 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | forecast | joint_brier | 30 | -0.0999 | -0.1275 | -0.0724 |
| all_episodes | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | forecast | joint_nll | 30 | -0.4501 | -0.5731 | -0.3271 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | travel_meters | 30 | 0.0241 | -0.0909 | 0.1391 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | visits | 30 | 0.0099 | -0.0025 | 0.0223 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_20m | 30 | -0.0006 | -0.0070 | 0.0058 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_25m | 30 | -0.0019 | -0.0087 | 0.0050 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | rate_greedy | found_at_30m | 30 | -0.0031 | -0.0086 | 0.0024 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | travel_meters | 30 | 0.0674 | -0.0174 | 0.1522 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | visits | 30 | 0.0142 | 0.0001 | 0.0283 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_20m | 30 | -0.0049 | -0.0115 | 0.0016 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_25m | 30 | 0.0006 | -0.0047 | 0.0059 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | lookahead | found_at_30m | 30 | -0.0012 | -0.0072 | 0.0048 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | forecast | joint_brier | 30 | 0.0101 | 0.0009 | 0.0194 |
| all_episodes | SRF (Ours, Flow) | SRF w/ AR Variant | forecast | joint_nll | 30 | 0.0285 | -0.0131 | 0.0701 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | travel_meters | 30 | 0.0131 | -0.0443 | 0.0706 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | visits | 30 | 0.0062 | -0.0024 | 0.0148 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_20m | 30 | 0.0000 | -0.0026 | 0.0026 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_25m | 30 | -0.0025 | -0.0064 | 0.0015 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | rate_greedy | found_at_30m | 30 | -0.0012 | -0.0048 | 0.0024 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | travel_meters | 30 | -0.0005 | -0.0761 | 0.0752 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | visits | 30 | -0.0006 | -0.0134 | 0.0122 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_20m | 30 | 0.0049 | -0.0011 | 0.0109 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_25m | 30 | -0.0037 | -0.0086 | 0.0012 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | lookahead | found_at_30m | 30 | -0.0019 | -0.0056 | 0.0019 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | forecast | joint_brier | 30 | -0.0050 | -0.0099 | -0.0002 |
| all_episodes | SRF w/ AR Variant | SRF-AR-Shuffled | forecast | joint_nll | 30 | -0.1251 | -0.2024 | -0.0479 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | 0.0222 | -0.0221 | 0.0665 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | -0.0019 | -0.0056 | 0.0019 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | travel_meters | 30 | -0.0130 | -0.1400 | 0.1141 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | lookahead | found_at_30m | 30 | 0.0019 | -0.0067 | 0.0104 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | travel_meters | 30 | 0.0187 | -0.1564 | 0.1938 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_25m | 30 | -0.0043 | -0.0289 | 0.0203 |
| displaced_ge2 | SRF (Ours, Flow) | SRF-Shuffled (Exact Marginals) | rate_greedy | found_at_30m | 30 | -0.0017 | -0.0125 | 0.0092 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | 0.0625 | -0.2343 | 0.3593 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | 0.0037 | -0.0016 | 0.0090 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | 0.0000 | -0.0122 | 0.0122 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | travel_meters | 30 | 0.1019 | -0.0763 | 0.2800 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | lookahead | found_at_30m | 30 | 0.0000 | -0.0094 | 0.0094 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | travel_meters | 30 | 0.0032 | -0.4796 | 0.4860 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_25m | 30 | -0.0118 | -0.0540 | 0.0305 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal Chow-Liu Forest | rate_greedy | found_at_30m | 30 | 0.0242 | -0.0098 | 0.0583 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | 0.0560 | -0.0754 | 0.1874 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | 0.0019 | -0.0048 | 0.0085 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | travel_meters | 30 | 0.0690 | -0.0652 | 0.2031 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Vanilla Flow | lookahead | found_at_30m | 30 | 0.0037 | -0.0016 | 0.0090 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | travel_meters | 30 | 0.1454 | -0.1652 | 0.4559 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_25m | 30 | -0.0158 | -0.0422 | 0.0105 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla Flow | rate_greedy | found_at_30m | 30 | -0.0008 | -0.0152 | 0.0136 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | 0.0968 | -0.0845 | 0.2780 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | -0.0019 | -0.0085 | 0.0048 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | travel_meters | 30 | 0.0769 | -0.1013 | 0.2550 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_25m | 30 | 0.0000 | 0.0000 | 0.0000 |
| mixed_only | SRF (Ours, Flow) | Vanilla AR | lookahead | found_at_30m | 30 | 0.0000 | -0.0077 | 0.0077 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | travel_meters | 30 | -0.1349 | -0.4167 | 0.1470 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_25m | 30 | 0.0064 | -0.0123 | 0.0252 |
| displaced_ge2 | SRF (Ours, Flow) | Vanilla AR | rate_greedy | found_at_30m | 30 | 0.0063 | -0.0112 | 0.0238 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | 0.0523 | -0.2374 | 0.3420 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | 0.0000 | -0.0122 | 0.0122 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | travel_meters | 30 | 0.0889 | -0.0693 | 0.2471 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_25m | 30 | 0.0019 | -0.0019 | 0.0056 |
| mixed_only | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | lookahead | found_at_30m | 30 | 0.0000 | -0.0094 | 0.0094 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | travel_meters | 30 | -1.1718 | -2.1702 | -0.1733 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_25m | 30 | 0.0327 | -0.0373 | 0.1026 |
| displaced_ge2 | SRF (Ours, Flow) | Longitudinal HMM-Bayesian | rate_greedy | found_at_30m | 30 | 0.0006 | -0.0167 | 0.0179 |
