# Benchmark 2 blind Joint-VoI confirmation

192 households, 1152 distinct tasks, 3456 paired seed–task records.

All four forecasters were trained from scratch with the same deterministic 48-dimensional public-context and patrol-history features. Both cost mechanisms use the same prediction draws. The Shuffled arms preserve every sampled marginal. SLaTe-PRO-style marginal entropy reduction uses the Clean Flow belief and a separate validation-selected threshold for each map and price.

Positive DiD measures how much more net value a question adds with Clean Flow than with its shuffled counterpart. Intervals resample paired households within each dynamics family.

| Mechanism | Ask price | No-ask cost | Navigation gain | Net query gain | Flow DiD [95% CI] | AR DiD [95% CI] | Ask rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| unit_check | 1 | 11.372 | 0.867 [0.747, 0.988] | 0.164 [0.094, 0.235] | 0.061 [-0.027, 0.151] | 0.032 [-0.051, 0.120] | 98.0% |
| unit_check | 1.5 | 11.372 | 0.867 [0.747, 0.988] | -0.184 [-0.249, -0.114] | 0.190 [0.093, 0.278] | 0.141 [0.056, 0.228] | 89.7% |
| unit_check | **2** | 11.372 | 0.867 [0.747, 0.988] | -0.313 [-0.368, -0.250] | 0.055 [-0.025, 0.130] | -0.078 [-0.151, 0.004] | 64.5% |
| unit_check | 3 | 11.372 | 0.867 [0.747, 0.988] | -0.324 [-0.367, -0.285] | -0.249 [-0.294, -0.208] | -0.276 [-0.326, -0.228] | 22.1% |
| unit_check | 4 | 11.372 | 0.867 [0.747, 0.988] | -0.159 [-0.187, -0.135] | -0.136 [-0.165, -0.109] | -0.190 [-0.225, -0.159] | 6.7% |
| room_travel | 2 | 77.939 | 6.104 [5.478, 6.719] | 3.967 [3.496, 4.388] | -0.170 [-0.669, 0.366] | 0.014 [-0.472, 0.525] | 100.0% |
| room_travel | 4 | 77.939 | 6.104 [5.478, 6.719] | 1.966 [1.501, 2.394] | -0.157 [-0.652, 0.379] | 0.074 [-0.434, 0.586] | 99.5% |
| room_travel | **6** | 77.939 | 6.104 [5.478, 6.719] | -0.032 [-0.487, 0.396] | -0.166 [-0.649, 0.334] | 0.135 [-0.370, 0.651] | 97.9% |
| room_travel | 8 | 77.939 | 6.104 [5.478, 6.719] | -1.678 [-2.083, -1.256] | 0.251 [-0.223, 0.740] | 0.437 [-0.070, 0.956] | 91.3% |
| room_travel | 12 | 77.939 | 6.104 [5.478, 6.719] | -2.960 [-3.305, -2.656] | -0.782 [-1.162, -0.438] | -0.517 [-0.896, -0.135] | 50.6% |

| Predictor and question policy | Unit cost at 2 | Unit ask rate | Room cost at 6 | Room ask rate |
|---|---:|---:|---:|---:|
| clean_flow | 11.686 [11.516, 11.865] | 64.5% | 77.971 [77.138, 78.865] | 97.9% |
| clean_flow_shuffled | 12.608 [12.384, 12.821] | 50.0% | 83.908 [82.979, 84.926] | 99.7% |
| slate_entropy | 11.372 [11.200, 11.554] | 0.0% | 78.345 [77.595, 79.168] | 99.6% |
| clean_ar | 11.651 [11.481, 11.834] | 61.3% | 77.585 [76.740, 78.475] | 96.7% |
| clean_ar_shuffled | 12.510 [12.299, 12.731] | 42.6% | 83.639 [82.653, 84.652] | 99.2% |
| vanilla_blind_flow | 11.750 [11.598, 11.926] | 71.2% | 77.809 [76.943, 78.705] | 98.4% |
| vanilla_blind_ar | 12.142 [11.969, 12.326] | 61.7% | 80.293 [79.429, 81.209] | 99.0% |
| blind_chow_liu | 12.492 [12.286, 12.699] | 52.9% | 82.785 [81.764, 83.843] | 98.2% |
| blind_bayesian | 12.388 [12.194, 12.594] | 0.0% | 83.660 [82.680, 84.683] | 99.9% |

The matched probe substitute physically locates the queried object before following the matched answer continuation. Under unit checks its uniform-order expected extra checks are bounded by 1.5 before deducting the question price. At unit price 2 the measured substitute minus paid cost is -0.333 [-0.344, -0.322] checks across all tasks (including ties without a trigger); under room travel at price 6 m the measured substitute minus paid cost is 9.569 [9.428, 9.717] m. The room metric has no 1.5 m bound. All measured gains concern the implemented finite route library.

| Family / timing | Unit DiD at 2 | Room DiD at 6 |
|---|---:|---:|
| overall | 0.055 [-0.025, 0.130] | -0.166 [-0.649, 0.334] |
| all/redraw | 0.134 [0.003, 0.260] | 0.135 [-0.725, 1.008] |
| all/ordinary | -0.024 [-0.098, 0.053] | -0.467 [-1.094, 0.093] |
| linked/all | -0.022 [-0.138, 0.095] | -0.284 [-1.089, 0.463] |
| linked/redraw | 0.099 [-0.116, 0.319] | 0.223 [-1.163, 1.653] |
| linked/ordinary | -0.142 [-0.260, -0.028] | -0.792 [-1.855, 0.193] |
| mixed/all | 0.162 [0.014, 0.298] | 0.252 [-0.727, 1.260] |
| mixed/redraw | 0.306 [0.061, 0.517] | 0.674 [-0.921, 2.286] |
| mixed/ordinary | 0.019 [-0.127, 0.163] | -0.170 [-1.327, 0.910] |
| independent/all | 0.024 [-0.109, 0.155] | -0.466 [-1.323, 0.388] |
| independent/redraw | -0.003 [-0.236, 0.207] | -0.493 [-1.888, 1.012] |
| independent/ordinary | 0.052 [-0.113, 0.212] | -0.439 [-1.487, 0.564] |

| Mixed-edge score | AUROC | AUPRC | Positive fraction |
|---|---:|---:|---:|
| clean_flow | 0.783 | 0.756 | 0.400 |
| clean_ar | 0.774 | 0.753 | 0.400 |

| Seed | Model | Validation-selected update | Selected hazard | Final hazard |
|---:|---|---:|---:|---:|
| 41 | clean_flow | 1000 | 0.2681 | 0.2834 |
| 41 | clean_ar | 4000 | 0.2852 | 0.2852 |
| 42 | clean_flow | 4000 | 0.2878 | 0.2878 |
| 42 | clean_ar | 4000 | 0.2899 | 0.2899 |
| 43 | clean_flow | 4000 | 0.2843 | 0.2843 |
| 43 | clean_ar | 3000 | 0.2826 | 0.2855 |
