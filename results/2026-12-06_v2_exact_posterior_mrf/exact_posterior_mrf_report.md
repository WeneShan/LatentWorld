# Exact-Posterior MRF & Analytic-Product Paired Q6 Replay (Part A Homes 8000000+)

- Episodes: 3456 (192 paired households × 3 seeds × 6 steps)
- Planner: identical shared-route-library no-ask planner (`voi_query_planner.run_episode`, `B_ask=0`)

## Per-Method Means

| Method | Deployed NLL ↓ | Deployed Brier ↓ | Unit Checks ↓ | Topo Walk (m) ↓ | Room Visits ↓ | Total Cost (eq-m) ↓ | Peer Log Gain ↑ | Peer TV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean_flow | 8.045 | 0.9383 | 11.160 | 65.710 | 11.693 | 77.403 [76.519, 78.278] | +0.1206 | 0.0855 |
| clean_flow_analytic_product | 8.359 | 0.9562 | 12.119 | 70.000 | 12.953 | 82.953 [81.891, 84.049] | +0.0000 | 0.0000 |
| clean_flow_shuffled | 9.607 | 0.9569 | 12.222 | 71.068 | 13.058 | 84.126 [83.061, 85.179] | -0.0073 | 0.0139 |
| exact_mrf_selective_posterior | 6.167 | 0.9515 | 10.767 | 62.689 | 11.431 | 74.120 [73.296, 74.937] | +0.1834 | 0.0808 |
| exact_mrf_selective_sampled | 8.509 | 0.9509 | 11.332 | 66.192 | 11.814 | 78.006 [77.016, 78.983] | +0.1567 | 0.0763 |
| exact_mrf_ungated_posterior | 6.238 | 0.9509 | 10.825 | 62.686 | 11.471 | 74.157 [73.309, 74.994] | +0.1679 | 0.0780 |
| exact_mrf_ungated_sampled | 8.621 | 0.9503 | 11.437 | 66.393 | 11.858 | 78.251 [77.268, 79.247] | +0.1434 | 0.0742 |

## Paired Contrasts (10,000-rep Stratified Household Bootstrap, positive = second method lower cost)

| Contrast (A − B) | Room Total Cost Δ (eq-m) | 95% CI | p | Unit Checks Δ |
|---|---:|---|---:|---:|
| exact_mrf_selective_sampled_minus_posterior | +3.886 | [+3.352, +4.425] | 0.0001 | +0.565 [+0.468, +0.663] |
| exact_mrf_ungated_sampled_minus_posterior | +4.094 | [+3.556, +4.650] | 0.0001 | +0.612 [+0.524, +0.701] |
| exact_mrf_ungated_posterior_minus_clean_flow | -3.246 | [-3.886, -2.619] | 0.0001 | -0.335 [-0.423, -0.245] |
| exact_mrf_selective_posterior_minus_clean_flow | -3.283 | [-3.892, -2.678] | 0.0001 | -0.393 [-0.484, -0.300] |
| exact_mrf_ungated_posterior_minus_selective_posterior | +0.037 | [-0.387, +0.450] | 0.8667 | +0.058 [-0.012, +0.128] |
| clean_flow_analytic_product_minus_clean_flow | +5.550 | [+4.872, +6.253] | 0.0001 | +0.959 [+0.840, +1.081] |
| clean_flow_shuffled_minus_clean_flow | +6.723 | [+6.068, +7.383] | 0.0001 | +1.062 [+0.951, +1.175] |
| clean_flow_analytic_product_minus_shuffled | -1.173 | [-1.559, -0.770] | 0.0001 | -0.103 [-0.162, -0.045] |
