# Benchmark 2 Test Set (192 Households) Unsupervised Per-Edge Gate & |g*R| Diagnostics

192 unseen test households (64 linked / 64 mixed / 64 independent) · seeds [41, 42, 43]. Zero family or coupling supervision.

| Method | Edge Category | Decision | Mean g_ij | Mean |g*R| | Step 9/10 g | Step 29/30 g | Step 59/60 g |
|---|---|---|---:|---:|---:|---:|---:|
| v4_flow | linked_all | redraw | 0.6185 | 0.6021 | 0.3718 | 0.6447 | 0.8389 |
| v4_flow | linked_all | ordinary | 0.5354 | 0.5052 | 0.3175 | 0.5270 | 0.7615 |
| v4_flow | mixed_coupled_edge | redraw | 0.4096 | 0.3516 | 0.3108 | 0.4209 | 0.4971 |
| v4_flow | mixed_coupled_edge | ordinary | 0.3635 | 0.3016 | 0.2771 | 0.3718 | 0.4417 |
| v4_flow | mixed_uncoupled_edge | redraw | 0.3031 | 0.2068 | 0.2871 | 0.3042 | 0.3181 |
| v4_flow | mixed_uncoupled_edge | ordinary | 0.2706 | 0.1826 | 0.2503 | 0.2895 | 0.2722 |
| v4_flow | independent_all | redraw | 0.2485 | 0.1577 | 0.2552 | 0.2654 | 0.2248 |
| v4_flow | independent_all | ordinary | 0.2209 | 0.1415 | 0.2346 | 0.2307 | 0.1974 |
| v4_ar | linked_all | redraw | 0.6202 | 0.5789 | 0.3554 | 0.6457 | 0.8595 |
| v4_ar | linked_all | ordinary | 0.5445 | 0.4951 | 0.2924 | 0.5455 | 0.7957 |
| v4_ar | mixed_coupled_edge | redraw | 0.3977 | 0.3295 | 0.2881 | 0.4107 | 0.4942 |
| v4_ar | mixed_coupled_edge | ordinary | 0.3642 | 0.2930 | 0.2495 | 0.3832 | 0.4598 |
| v4_ar | mixed_uncoupled_edge | redraw | 0.2794 | 0.1838 | 0.2631 | 0.2821 | 0.2930 |
| v4_ar | mixed_uncoupled_edge | ordinary | 0.2622 | 0.1708 | 0.2294 | 0.2929 | 0.2643 |
| v4_ar | independent_all | redraw | 0.2221 | 0.1367 | 0.2287 | 0.2388 | 0.1988 |
| v4_ar | independent_all | ordinary | 0.2102 | 0.1309 | 0.2160 | 0.2280 | 0.1867 |
| v3d_flow | linked_all | redraw | 0.5979 | 0.5759 | 0.4068 | 0.6134 | 0.7733 |
| v3d_flow | linked_all | ordinary | 0.5826 | 0.5710 | 0.4194 | 0.5825 | 0.7459 |
| v3d_flow | mixed_coupled_edge | redraw | 0.4049 | 0.3401 | 0.3367 | 0.4160 | 0.4620 |
| v3d_flow | mixed_coupled_edge | ordinary | 0.4150 | 0.3612 | 0.3582 | 0.4297 | 0.4570 |
| v3d_flow | mixed_uncoupled_edge | redraw | 0.3194 | 0.2148 | 0.3126 | 0.3191 | 0.3267 |
| v3d_flow | mixed_uncoupled_edge | ordinary | 0.3265 | 0.2326 | 0.3160 | 0.3459 | 0.3177 |
| v3d_flow | independent_all | redraw | 0.2753 | 0.1745 | 0.2823 | 0.2898 | 0.2537 |
| v3d_flow | independent_all | ordinary | 0.2712 | 0.1831 | 0.2989 | 0.2782 | 0.2364 |
| v3b_flow | linked_all | redraw | 0.6604 | 0.6117 | 0.4239 | 0.6869 | 0.8705 |
| v3b_flow | linked_all | ordinary | 0.6429 | 0.6067 | 0.4355 | 0.6433 | 0.8498 |
| v3b_flow | mixed_coupled_edge | redraw | 0.4219 | 0.3503 | 0.3314 | 0.4288 | 0.5054 |
| v3b_flow | mixed_coupled_edge | ordinary | 0.4280 | 0.3680 | 0.3453 | 0.4377 | 0.5010 |
| v3b_flow | mixed_uncoupled_edge | redraw | 0.3476 | 0.2323 | 0.3122 | 0.3448 | 0.3859 |
| v3b_flow | mixed_uncoupled_edge | ordinary | 0.3518 | 0.2481 | 0.3114 | 0.3653 | 0.3787 |
| v3b_flow | independent_all | redraw | 0.2754 | 0.1756 | 0.2712 | 0.2914 | 0.2635 |
| v3b_flow | independent_all | ordinary | 0.2662 | 0.1804 | 0.2887 | 0.2702 | 0.2395 |
