# Diagnostic: v3b_flow Full vs Unary-Only (Relation Residual Disabled) vs Single-Object Bayesian

48 validation households · seeds [41, 42, 43]. Isolates whether mixed/independent Brier gap comes from unary filtering or relation coupling.

| Cell | Variant | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Joint NLL ↓ |
|---|---|---:|---:|---:|---:|
| linked_redraw | full | 23.61% | 0.9156 | 8.54 | 4.3220 |
| linked_redraw | unary_only | 0.05% | 0.9996 | 14.62 | 12.9003 |
| linked_redraw | bayesian | 0.00% | 0.9999 | — | — |
| linked_ordinary | full | 75.69% | 0.3865 | 6.69 | 1.5621 |
| linked_ordinary | unary_only | 52.78% | 0.9377 | 7.97 | 4.9604 |
| linked_ordinary | bayesian | 54.17% | 0.8630 | — | — |
| mixed_redraw | full | 2.78% | 1.0040 | 11.53 | 9.4462 |
| mixed_redraw | unary_only | 0.00% | 0.9997 | 14.83 | 13.1968 |
| mixed_redraw | bayesian | 0.14% | 0.9998 | — | — |
| mixed_ordinary | full | 11.81% | 0.9944 | 9.43 | 6.0937 |
| mixed_ordinary | unary_only | 15.97% | 0.9743 | 9.92 | 7.3186 |
| mixed_ordinary | bayesian | 15.62% | 0.9489 | — | — |
| independent_redraw | full | 0.00% | 1.0010 | 14.82 | 13.4780 |
| independent_redraw | unary_only | 0.00% | 0.9998 | 14.81 | 13.4355 |
| independent_redraw | bayesian | 0.00% | 0.9996 | — | — |
| independent_ordinary | full | 4.17% | 1.0051 | 9.80 | 7.3088 |
| independent_ordinary | unary_only | 4.17% | 0.9866 | 9.88 | 7.0194 |
| independent_ordinary | bayesian | 5.56% | 0.9857 | — | — |
