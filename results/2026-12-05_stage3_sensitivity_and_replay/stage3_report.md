# Stage 3 public topology sensitivity

Frozen B2 households and native-closed HOMER+ test days.

Only hub–room edges scale. Each inspection costs one equivalent metre. Validation-selected thresholds transfer unchanged from the original geometry.

| Benchmark | Scale | Navigation gain | Net calibrated VoI, c=1 | Net calibrated VoI, c=6 | Entropy minus VoI walk at 25% | At 50% |
|---|---:|---:|---:|---:|---:|---:|
| b2 | 0.5 | 5.410 [4.808, 6.007] | 4.862 [4.469, 5.261] | 0.300 [-0.058, 0.665] | 0.431 [0.281, 0.579] | 0.875 [0.677, 1.076] |
| b2 | 0.75 | 5.651 [4.982, 6.316] | 4.768 [4.384, 5.163] | 0.161 [-0.189, 0.511] | 0.432 [0.250, 0.610] | 0.763 [0.528, 0.989] |
| b2 | 1.0 | 6.131 [5.485, 6.785] | 4.734 [4.280, 5.196] | -0.124 [-0.500, 0.263] | 0.362 [0.182, 0.544] | 0.559 [0.329, 0.792] |
| b2 | 1.25 | 6.360 [5.620, 7.085] | 4.961 [4.414, 5.538] | 0.300 [-0.142, 0.751] | 0.433 [0.242, 0.625] | 0.714 [0.437, 0.986] |
| b2 | 1.5 | 6.452 [5.760, 7.146] | 5.303 [4.772, 5.831] | 0.439 [-0.011, 0.904] | 0.412 [0.172, 0.647] | 0.548 [0.251, 0.833] |
| homer | 0.5 | -0.010 [-0.051, 0.029] | 0.562 [0.330, 0.862] | -0.013 [-0.026, -0.002] | 0.282 [0.171, 0.401] | 0.136 [0.009, 0.255] |
| homer | 0.75 | -0.006 [-0.044, 0.033] | 0.608 [0.342, 0.944] | -0.002 [-0.019, 0.015] | 0.320 [0.201, 0.443] | 0.180 [0.041, 0.312] |
| homer | 1.0 | -0.011 [-0.044, 0.023] | 0.645 [0.352, 1.009] | -0.035 [-0.074, -0.005] | 0.330 [0.200, 0.453] | 0.186 [0.039, 0.329] |
| homer | 1.25 | -0.019 [-0.070, 0.029] | 0.691 [0.372, 1.079] | -0.052 [-0.112, -0.002] | 0.344 [0.206, 0.463] | 0.201 [0.059, 0.336] |
| homer | 1.5 | -0.007 [-0.056, 0.041] | 0.703 [0.382, 1.107] | -0.054 [-0.102, -0.007] | 0.330 [0.201, 0.454] | 0.209 [0.060, 0.355] |

Pointwise paired 95% intervals resample B2 homes within family or HOMER+ days within household. Matched-rate interpolation is repeated inside each paired bootstrap. The JSON summary includes travel, inspections and question fees for the calibrated and original c=6 policies.

## Selected episodes

- b2 — house=7900033, step=30, seed=42
- homer — household=HouseholdA, day=0, step=21, episode_id=11, seed=42
- homer_motion — household=HouseholdA, day=5, step=63, episode_id=105, seed=42

Schematic Public-Topology Coordinates. Frame manifests contain the metric costs, observations and updated probabilities. The maximum-gain VirtualHome illustration is selected by outcome.

VirtualHome export status: {'representative': {'status': 'exported', 'household': 'HouseholdA', 'day': 0, 'step': 21, 'episode_id': 11, 'seed': 42}, 'active_cross_room': {'status': 'exported', 'household': 'HouseholdA', 'day': 5, 'step': 63, 'episode_id': 105, 'seed': 42}}.
