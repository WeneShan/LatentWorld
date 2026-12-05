# B2 exact MRF and Q12 paired confirmation

192 households, 1152 distinct house–time tasks, 3456 seed–task records. Household bootstrap intervals preserve matching across methods, queries, times and seeds and resample within dynamics family.

## Prespecified room-travel cost contrasts

All three comparisons use no questions. Cost is travel in metres plus one equivalent metre per physical inspection. Q6 primary contrasts use the original registered query A. A positive difference means the method named second used less cost.

| First minus second | Mean difference [95% CI] | Centered two-sided p | Holm p |
|---|---:|---:|---:|
| q6_ungated_minus_selective | 0.245 [-0.299, 0.788] | 0.37566 | 0.37566 |
| q6_ungated_minus_clean_flow | 0.848 [0.178, 1.524] | 0.01390 | 0.04170 |
| q12_vanilla_minus_clean_flow | 0.600 [0.064, 1.130] | 0.02700 | 0.05399 |

## Secondary comparisons

| Paired room-travel contrast | Mean difference [95% CI] |
|---|---:|
| combined_q6_vanilla_minus_clean_per_target | 0.094 [0.004, 0.185] |
| gap_interaction_blind_bayesian_minus_clean_flow | -0.916 [-1.015, -0.819] |
| gap_interaction_blind_chow_liu_minus_clean_flow | -0.598 [-0.697, -0.495] |
| gap_interaction_clean_ar_minus_clean_flow | 0.022 [-0.041, 0.085] |
| gap_interaction_clean_flow_shuffled_minus_clean_flow | -0.920 [-1.012, -0.831] |
| gap_interaction_vanilla_blind_ar_minus_clean_flow | -0.364 [-0.454, -0.274] |
| per_target_change_blind_bayesian | -5.183 [-5.302, -5.068] |
| per_target_change_blind_chow_liu | -4.864 [-4.973, -4.755] |
| per_target_change_clean_ar | -4.245 [-4.341, -4.150] |
| per_target_change_clean_flow | -4.267 [-4.361, -4.173] |
| per_target_change_clean_flow_shuffled | -5.187 [-5.291, -5.085] |
| per_target_change_vanilla_blind_ar | -4.630 [-4.731, -4.530] |
| per_target_change_vanilla_blind_flow | -4.311 [-4.411, -4.210] |
| per_target_gap_interaction | -0.044 [-0.134, 0.047] |
| q12_block_product_minus_clean_flow | -3.403 [-3.960, -2.860] |
| q12_vanilla_minus_clean_per_target | 0.050 [0.005, 0.094] |
| q6_selective_minus_clean_flow | 0.603 [-0.004, 1.212] |

The interaction subtracts the combined A and B vanilla-minus-Clean cost gap per target from the Q12 gap per target, using the same two groups at the same household, time and seed. The block-product comparator receives the two-block partition.

## Forecast and physical retrieval

| Panel | Predictor | Deployed joint NLL | Deployed joint Brier | Marginal top-1 | Unit checks | Room travel (m) | Room inspections | Room total [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| a | blind_bayesian | 9.2163 | 0.979880 | 45.5% | 12.273 | 71.224 | 12.713 | 83.937 [82.672, 85.195] |
| a | blind_chow_liu | 10.0976 | 0.957806 | 45.9% | 12.117 | 69.946 | 12.487 | 82.433 [81.255, 83.604] |
| a | clean_ar | 8.2050 | 0.936531 | 47.2% | 11.147 | 65.704 | 11.604 | 77.308 [76.379, 78.257] |
| a | clean_flow | 8.0448 | 0.938267 | 46.9% | 11.160 | 65.710 | 11.693 | 77.403 [76.525, 78.266] |
| a | clean_flow_shuffled | 9.6066 | 0.956882 | 46.9% | 12.222 | 71.068 | 13.058 | 84.126 [83.057, 85.194] |
| a | exact_mrf_selective | 8.5086 | 0.950852 | 46.6% | 11.332 | 66.192 | 11.814 | 78.006 [77.029, 78.994] |
| a | exact_mrf_ungated | 8.6214 | 0.950347 | 46.5% | 11.437 | 66.393 | 11.858 | 78.251 [77.288, 79.245] |
| a | vanilla_blind_ar | 9.1529 | 0.960990 | 45.9% | 11.748 | 68.182 | 12.025 | 80.207 [79.133, 81.302] |
| a | vanilla_blind_flow | 8.5867 | 0.973349 | 46.2% | 11.345 | 66.867 | 11.571 | 78.438 [77.398, 79.491] |
| b | blind_bayesian | 8.9437 | 0.970814 | 47.4% | 12.124 | 69.584 | 12.558 | 82.142 [80.983, 83.343] |
| b | blind_chow_liu | 9.9458 | 0.948315 | 47.7% | 11.930 | 69.196 | 12.389 | 81.585 [80.429, 82.760] |
| b | clean_ar | 8.0035 | 0.928688 | 48.6% | 11.046 | 64.978 | 11.560 | 76.538 [75.563, 77.533] |
| b | clean_flow | 7.8894 | 0.930761 | 48.4% | 11.109 | 65.163 | 11.674 | 76.837 [75.903, 77.780] |
| b | clean_flow_shuffled | 9.3812 | 0.952889 | 48.4% | 11.943 | 70.274 | 12.910 | 83.184 [82.095, 84.280] |
| b | vanilla_blind_ar | 8.9718 | 0.952633 | 47.8% | 11.550 | 67.666 | 11.997 | 79.663 [78.631, 80.700] |
| b | vanilla_blind_flow | 8.3899 | 0.961192 | 48.0% | 11.183 | 65.548 | 11.383 | 76.931 [75.909, 77.953] |
| q12 | blind_bayesian | 18.1600 | 0.997677 | 46.4% | n/a | 86.783 | 17.104 | 103.887 [103.161, 104.615] |
| q12 | blind_chow_liu | 20.6741 | 0.993849 | 45.9% | n/a | 88.411 | 17.234 | 105.645 [104.873, 106.405] |
| q12 | block_product | 15.9343 | 0.981436 | 47.7% | n/a | 83.318 | 16.319 | 99.637 [99.027, 100.264] |
| q12 | clean_ar | 18.9007 | 0.992781 | 47.2% | n/a | 86.138 | 16.769 | 102.907 [102.236, 103.593] |
| q12 | clean_flow | 18.4276 | 0.992485 | 47.0% | n/a | 86.211 | 16.830 | 103.040 [102.379, 103.711] |
| q12 | clean_flow_shuffled | 19.1728 | 0.995731 | 47.0% | n/a | 87.715 | 17.354 | 105.069 [104.470, 105.683] |
| q12 | vanilla_blind_ar | 19.8878 | 0.998328 | 46.4% | n/a | 87.370 | 16.935 | 104.306 [103.575, 105.045] |
| q12 | vanilla_blind_flow | 19.9163 | 1.016324 | 46.7% | n/a | 86.949 | 16.691 | 103.640 [102.863, 104.430] |

Exact Q6 MRF scores use the normalized distribution over all 4,096 configurations. The deployed scores above use the belief given to the planner.

| Panel | MRF | Exact joint NLL [95% CI] | Exact joint Brier [95% CI] |
|---|---|---:|---:|
| a | exact_mrf_ungated | 6.238 [6.097, 6.381] | 0.951 [0.936, 0.967] |
| a | exact_mrf_selective | 6.167 [6.027, 6.307] | 0.951 [0.935, 0.968] |

## Edge and first-visit audits

Mixed-household ranking averages scores for each physical edge across seeds before computing AUROC and average precision. The table pools those distinct edge observations. Household-mean ranking estimates and their intervals are in the JSON summary. Mean absolute cross-edge strength uses model-specific units and distinguishes overlapping legal sites. The shuffled and independent Bayesian controls use pairwise mutual information of the deployed belief. All analytic Bayesian edge scores tie at zero.

| Panel | Method | Within-block mixed AUROC | Within-block mixed AP | Positive prevalence | Cross mean absolute score, overlapping | Cross mean absolute score, disjoint |
|---|---|---:|---:|---:|---:|---:|
| a | clean_flow | 0.7924 | 0.7649 | 40.00% | n/a | n/a |
| a | clean_ar | 0.7817 | 0.7591 | 40.00% | n/a | n/a |
| a | vanilla_blind_flow | 0.6447 | 0.5590 | 40.00% | n/a | n/a |
| a | vanilla_blind_ar | 0.5825 | 0.4874 | 40.00% | n/a | n/a |
| a | blind_chow_liu | 0.5921 | 0.5496 | 40.00% | n/a | n/a |
| a | exact_mrf_ungated | 0.6952 | 0.6276 | 40.00% | n/a | n/a |
| a | exact_mrf_selective | 0.7636 | 0.7273 | 40.00% | n/a | n/a |
| a | blind_bayesian | 0.5000 | 0.4000 | 40.00% | n/a | n/a |
| a | clean_flow_shuffled | 0.5063 | 0.4054 | 40.00% | n/a | n/a |
| b | clean_flow | 0.8026 | 0.7702 | 40.00% | n/a | n/a |
| b | clean_ar | 0.7915 | 0.7625 | 40.00% | n/a | n/a |
| b | vanilla_blind_flow | 0.6576 | 0.5774 | 40.00% | n/a | n/a |
| b | vanilla_blind_ar | 0.5767 | 0.4965 | 40.00% | n/a | n/a |
| b | blind_chow_liu | 0.6015 | 0.5638 | 40.00% | n/a | n/a |
| b | blind_bayesian | 0.5000 | 0.4000 | 40.00% | n/a | n/a |
| b | clean_flow_shuffled | 0.4917 | 0.3969 | 40.00% | n/a | n/a |
| q12 | clean_flow | 0.8023 | 0.7480 | 40.00% | 0.19304 | 0.18110 |
| q12 | clean_ar | 0.8051 | 0.7585 | 40.00% | 0.19264 | 0.18123 |
| q12 | vanilla_blind_flow | 0.6511 | 0.5678 | 40.00% | 1.13104 | 1.11149 |
| q12 | vanilla_blind_ar | 0.5796 | 0.4918 | 40.00% | 0.75589 | 0.74112 |
| q12 | blind_chow_liu | 0.5968 | 0.5567 | 40.00% | 0.13338 | 0.11804 |
| q12 | blind_bayesian | 0.5000 | 0.4000 | 40.00% | 0.00000 | 0.00000 |
| q12 | clean_flow_shuffled | 0.4976 | 0.3949 | 40.00% | 0.00381 | 0.00381 |
| q12 | block_product | 0.7976 | 0.7676 | 40.00% | 0.00000 | 0.00000 |

Q12 all-pair rankings include all 30 within-block and 36 cross-block edges. Independent-only households contain no positive edge.

| Predictor | Family | All-pair AUROC | AP | Positive / total | Within true mean | Within false mean |
|---|---|---:|---:|---:|---:|---:|
| blind_bayesian | all_66 | 0.5000 | 0.2121 | 16128 / 76032 | 0.00000 | 0.00000 |
| blind_bayesian | linked_66 | 0.5000 | 0.4545 | 11520 / 25344 | — | — |
| blind_bayesian | mixed_66 | 0.5000 | 0.1818 | 4608 / 25344 | — | — |
| blind_bayesian | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| blind_chow_liu | all_66 | 0.5814 | 0.3486 | 16128 / 76032 | 0.16731 | 0.11923 |
| blind_chow_liu | linked_66 | 0.5771 | 0.5837 | 11520 / 25344 | — | — |
| blind_chow_liu | mixed_66 | 0.5844 | 0.3188 | 4608 / 25344 | — | — |
| blind_chow_liu | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| block_product | all_66 | 0.9615 | 0.8900 | 16128 / 76032 | 0.35194 | 0.17946 |
| block_product | linked_66 | 1.0000 | 1.0000 | 11520 / 25344 | — | — |
| block_product | mixed_66 | 0.9325 | 0.7676 | 4608 / 25344 | — | — |
| block_product | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| clean_ar | all_66 | 0.7944 | 0.5626 | 16128 / 76032 | 0.26946 | 0.16447 |
| clean_ar | linked_66 | 0.7163 | 0.6814 | 11520 / 25344 | — | — |
| clean_ar | mixed_66 | 0.7661 | 0.4613 | 4608 / 25344 | — | — |
| clean_ar | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| clean_flow | all_66 | 0.7911 | 0.5526 | 16128 / 76032 | 0.25950 | 0.16774 |
| clean_flow | linked_66 | 0.7226 | 0.6892 | 11520 / 25344 | — | — |
| clean_flow | mixed_66 | 0.7644 | 0.4490 | 4608 / 25344 | — | — |
| clean_flow | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| clean_flow_shuffled | all_66 | 0.5029 | 0.2128 | 16128 / 76032 | 0.00382 | 0.00381 |
| clean_flow_shuffled | linked_66 | 0.4995 | 0.4543 | 11520 / 25344 | — | — |
| clean_flow_shuffled | mixed_66 | 0.4995 | 0.1807 | 4608 / 25344 | — | — |
| clean_flow_shuffled | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| vanilla_blind_ar | all_66 | 0.5790 | 0.2910 | 16128 / 76032 | 0.82732 | 0.73940 |
| vanilla_blind_ar | linked_66 | 0.5712 | 0.5404 | 11520 / 25344 | — | — |
| vanilla_blind_ar | mixed_66 | 0.5745 | 0.2465 | 4608 / 25344 | — | — |
| vanilla_blind_ar | independent_66 | n/a | n/a | 0 / 25344 | — | — |
| vanilla_blind_flow | all_66 | 0.6475 | 0.3523 | 16128 / 76032 | 1.28522 | 1.11324 |
| vanilla_blind_flow | linked_66 | 0.6469 | 0.6118 | 11520 / 25344 | — | — |
| vanilla_blind_flow | mixed_66 | 0.6446 | 0.3112 | 4608 / 25344 | — | — |
| vanilla_blind_flow | independent_66 | n/a | n/a | 0 / 25344 | — | — |

Within each panel, methods condition on the same first-site evidence. The audit excludes every owner of the visited site, including misses. Q6 has five nonowner peers. Q12 has ten. Its cross diagnostic measures the change from the peer's own-block evidence to both owners' evidence.

| Panel | Method | Peer count | Mean TV | Mean true-location log gain | Additional cross-block TV | Additional cross-block log gain |
|---|---|---:|---:|---:|---:|---:|
| a | blind_bayesian | 17280 | 0.00000 | 0.00000 | n/a | n/a |
| a | blind_chow_liu | 17280 | 0.04035 | 0.04422 | n/a | n/a |
| a | clean_ar | 17280 | 0.08577 | 0.13719 | n/a | n/a |
| a | clean_flow | 17280 | 0.08545 | 0.12063 | n/a | n/a |
| a | clean_flow_shuffled | 17280 | 0.01392 | -0.00727 | n/a | n/a |
| a | exact_mrf_selective | 17280 | 0.07627 | 0.15673 | n/a | n/a |
| a | exact_mrf_ungated | 17280 | 0.07423 | 0.14338 | n/a | n/a |
| a | vanilla_blind_ar | 17280 | 0.07300 | 0.07555 | n/a | n/a |
| a | vanilla_blind_flow | 17280 | 0.12220 | 0.11189 | n/a | n/a |
| b | blind_bayesian | 17280 | 0.00000 | 0.00000 | n/a | n/a |
| b | blind_chow_liu | 17280 | 0.03969 | 0.04209 | n/a | n/a |
| b | clean_ar | 17280 | 0.08499 | 0.14063 | n/a | n/a |
| b | clean_flow | 17280 | 0.08447 | 0.12436 | n/a | n/a |
| b | clean_flow_shuffled | 17280 | 0.01333 | -0.00993 | n/a | n/a |
| b | vanilla_blind_ar | 17280 | 0.07166 | 0.07297 | n/a | n/a |
| b | vanilla_blind_flow | 17280 | 0.12011 | 0.09970 | n/a | n/a |
| q12 | blind_bayesian | 34560 | 0.00000 | 0.00000 | 0.000000 | 0.000000 |
| q12 | blind_chow_liu | 34560 | 0.05276 | -0.04369 | 0.033970 | -0.059680 |
| q12 | block_product | 34560 | 0.07646 | 0.10968 | 0.000000 | 0.000000 |
| q12 | clean_ar | 34560 | 0.09554 | 0.07563 | 0.057673 | -0.022659 |
| q12 | clean_flow | 34560 | 0.09790 | 0.07936 | 0.058877 | -0.015513 |
| q12 | clean_flow_shuffled | 34560 | 0.02749 | -0.04717 | 0.021146 | -0.036557 |
| q12 | vanilla_blind_ar | 34560 | 0.09628 | 0.03699 | 0.059278 | -0.030326 |
| q12 | vanilla_blind_flow | 34560 | 0.14500 | 0.06417 | 0.087839 | -0.042843 |

The scaling measurements are archived alongside this summary in [b2_mrf_q12_scaling.json](b2_mrf_q12_scaling.json).
