# Bridge B blind changepoint forecasting

Active search used κ₀ = 0 (active_search_locked.json). Forecasting and search use 1,024 samples per query and three seeds across 192 test houses.

## Forecasting

| Predictor | 6-cell Brier ↓ | Ord-3 Brier ↓ | Hit@4 ↑ | Joint NLL ↓ |
| --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | 0.9369 | 0.8453 | 0.2975 | 8.2310 |
| clean_flow_shuffled (Ablation: Shuffled) | 0.9590 | 0.9135 | 0.2617 | 9.4515 |
| clean_ar (Ours-AR) | 0.9361 | 0.8287 | 0.3040 | 8.1862 |
| clean_ar_shuffled (Ablation: Shuffled) | 0.9514 | 0.8904 | 0.2677 | 9.3871 |
| blind_chow_liu (Baseline: Chow-Liu) | 0.9496 | 0.8725 | 0.2419 | 9.3416 |
| blind_bayesian (Baseline: Single-Obj Bayes) | 0.9741 | 0.9194 | 0.2253 | 9.9225 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | 0.9755 | 0.8696 | 0.2587 | 8.7836 |
| vanilla_blind_ar (Baseline: Vanilla AR) | 0.9550 | 0.8797 | 0.2494 | 9.1312 |

## Hidden edges in mixed houses (seed-averaged scores)

| Predictor | AUROC ↑ | AUPRC ↑ |
| --- | --- | --- |
| clean_flow (g_ij) | 0.5707 | 0.5166 |
| clean_flow (\|g*R\|) | 0.7717 | 0.7397 |
| clean_ar (g_ij) | 0.5586 | 0.5069 |
| clean_ar (\|g*R\|) | 0.7705 | 0.7430 |
| blind_chow_liu (MI) | 0.5830 | 0.5415 |
| vanilla_blind_flow (\|K*K\|) | 0.6230 | 0.5267 |
| vanilla_blind_ar (\|K*K\|) | 0.5954 | 0.4987 |

## Overall six-cell macro average

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 10.7917 | 0.1985 | 0.3840 | 0.5266 | 0.6591 | 75.0000 |
| clean_flow (Ours-Flow) | active | 10.9604 | 0.1895 | 0.3767 | 0.5327 | 0.6574 | 77.0833 |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 11.8354 | 0.1820 | 0.3235 | 0.4418 | 0.5530 | 75.0000 |
| clean_flow_shuffled (Ablation: Shuffled) | active | 12.0541 | 0.1840 | 0.3255 | 0.4459 | 0.5495 | 63.7153 |
| clean_ar (Ours-AR) | raw_greedy | 10.8209 | 0.2017 | 0.3889 | 0.5333 | 0.6626 | 75.5208 |
| clean_ar (Ours-AR) | active | 10.9774 | 0.1965 | 0.3805 | 0.5344 | 0.6545 | 76.8229 |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 11.8151 | 0.1872 | 0.3293 | 0.4531 | 0.5492 | 75.5208 |
| clean_ar_shuffled (Ablation: Shuffled) | active | 12.0208 | 0.1892 | 0.3313 | 0.4473 | 0.5518 | 66.1458 |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 11.6247 | 0.1707 | 0.3157 | 0.4537 | 0.5694 | 76.2153 |
| blind_chow_liu (Baseline: Chow-Liu) | active | 11.7300 | 0.1725 | 0.3174 | 0.4624 | 0.5836 | 69.1840 |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 12.0229 | 0.1435 | 0.2899 | 0.4225 | 0.5408 | 66.1458 |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 12.1768 | 0.1424 | 0.2885 | 0.4213 | 0.5385 | 66.1458 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 10.9696 | 0.1649 | 0.3556 | 0.5200 | 0.6444 | 65.0174 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 11.0987 | 0.1635 | 0.3521 | 0.5156 | 0.6455 | 70.1389 |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 11.4404 | 0.1589 | 0.3304 | 0.4748 | 0.5926 | 70.0521 |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 11.6160 | 0.1542 | 0.3244 | 0.4699 | 0.5914 | 66.3194 |

## linked_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 7.1997 | 0.6667 | 0.8576 | 0.9080 | 0.9323 | — |
| clean_flow (Ours-Flow) | active | 7.4410 | 0.6198 | 0.8403 | 0.9080 | 0.9306 | — |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 8.3108 | 0.5972 | 0.7240 | 0.7899 | 0.8420 | — |
| clean_flow_shuffled (Ablation: Shuffled) | active | 8.4219 | 0.6007 | 0.7292 | 0.7934 | 0.8455 | — |
| clean_ar (Ours-AR) | raw_greedy | 7.2847 | 0.6667 | 0.8490 | 0.8976 | 0.9358 | — |
| clean_ar (Ours-AR) | active | 7.4792 | 0.6372 | 0.8351 | 0.8837 | 0.9219 | — |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 8.3698 | 0.5990 | 0.7135 | 0.7934 | 0.8368 | — |
| clean_ar_shuffled (Ablation: Shuffled) | active | 8.4410 | 0.6076 | 0.7135 | 0.8038 | 0.8420 | — |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 7.9601 | 0.5729 | 0.7778 | 0.8490 | 0.8837 | — |
| blind_chow_liu (Baseline: Chow-Liu) | active | 8.0035 | 0.5851 | 0.7743 | 0.8403 | 0.8733 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 9.2413 | 0.3889 | 0.5920 | 0.6997 | 0.7969 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 9.2847 | 0.3872 | 0.5816 | 0.6892 | 0.7847 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 7.6389 | 0.5052 | 0.7604 | 0.8924 | 0.9375 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 7.8733 | 0.4896 | 0.7413 | 0.8767 | 0.9253 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 8.0052 | 0.4757 | 0.7326 | 0.8490 | 0.9028 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 8.2431 | 0.4514 | 0.7135 | 0.8333 | 0.8872 | — |

## linked_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 10.8889 | 0.1823 | 0.4115 | 0.5538 | 0.6493 | — |
| clean_flow (Ours-Flow) | active | 11.4236 | 0.1753 | 0.3924 | 0.5469 | 0.6267 | — |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 14.4549 | 0.1493 | 0.1823 | 0.2153 | 0.2743 | — |
| clean_flow_shuffled (Ablation: Shuffled) | active | 15.4583 | 0.1528 | 0.1771 | 0.2118 | 0.2552 | — |
| clean_ar (Ours-AR) | raw_greedy | 10.8333 | 0.1823 | 0.4219 | 0.5660 | 0.6580 | — |
| clean_ar (Ours-AR) | active | 11.4236 | 0.1806 | 0.4062 | 0.5538 | 0.6354 | — |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 14.3403 | 0.1597 | 0.1806 | 0.2135 | 0.2569 | — |
| clean_ar_shuffled (Ablation: Shuffled) | active | 15.3889 | 0.1615 | 0.1806 | 0.2101 | 0.2448 | — |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 13.6285 | 0.1597 | 0.2083 | 0.2674 | 0.3403 | — |
| blind_chow_liu (Baseline: Chow-Liu) | active | 14.2222 | 0.1545 | 0.1962 | 0.2639 | 0.3472 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 14.7344 | 0.1111 | 0.1441 | 0.1753 | 0.2326 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 15.4132 | 0.1111 | 0.1458 | 0.1840 | 0.2135 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 11.1181 | 0.1406 | 0.3472 | 0.5226 | 0.6250 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 11.6667 | 0.1372 | 0.3333 | 0.4861 | 0.6007 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 12.9271 | 0.1285 | 0.2517 | 0.3368 | 0.4253 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 13.7274 | 0.1267 | 0.2326 | 0.3212 | 0.3924 | — |

## mixed_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 8.5278 | 0.2517 | 0.6146 | 0.7969 | 0.9010 | 72.5694 |
| clean_flow (Ours-Flow) | active | 8.5312 | 0.2535 | 0.6076 | 0.7986 | 0.9045 | 76.0417 |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 8.9583 | 0.2413 | 0.5885 | 0.7656 | 0.8455 | 72.5694 |
| clean_flow_shuffled (Ablation: Shuffled) | active | 8.8802 | 0.2431 | 0.5972 | 0.7639 | 0.8507 | 68.7500 |
| clean_ar (Ours-AR) | raw_greedy | 8.5330 | 0.2639 | 0.6198 | 0.8021 | 0.8889 | 73.6111 |
| clean_ar (Ours-AR) | active | 8.4983 | 0.2569 | 0.6163 | 0.8021 | 0.8993 | 75.6944 |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 8.9010 | 0.2552 | 0.6024 | 0.7656 | 0.8490 | 73.6111 |
| clean_ar_shuffled (Ablation: Shuffled) | active | 8.8785 | 0.2587 | 0.6111 | 0.7465 | 0.8542 | 65.7986 |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 8.9010 | 0.2153 | 0.5469 | 0.7587 | 0.8785 | 76.3889 |
| blind_chow_liu (Baseline: Chow-Liu) | active | 8.8750 | 0.2240 | 0.5608 | 0.7760 | 0.8889 | 65.7986 |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 9.1458 | 0.2448 | 0.5451 | 0.7361 | 0.8368 | 65.1042 |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 9.0816 | 0.2396 | 0.5451 | 0.7309 | 0.8524 | 65.6250 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 8.8906 | 0.2413 | 0.5677 | 0.7674 | 0.8750 | 64.2361 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 8.8247 | 0.2500 | 0.5764 | 0.7569 | 0.8819 | 69.9653 |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 8.9288 | 0.2483 | 0.5503 | 0.7604 | 0.8628 | 69.0972 |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 8.8663 | 0.2465 | 0.5538 | 0.7448 | 0.8715 | 67.7083 |

## mixed_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 13.2743 | 0.0156 | 0.1146 | 0.2517 | 0.4444 | 77.4306 |
| clean_flow (Ours-Flow) | active | 13.6319 | 0.0139 | 0.1059 | 0.2622 | 0.4375 | 78.1250 |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 14.7656 | 0.0104 | 0.0833 | 0.1649 | 0.2726 | 77.4306 |
| clean_flow_shuffled (Ablation: Shuffled) | active | 15.1962 | 0.0122 | 0.0833 | 0.1719 | 0.2535 | 58.6806 |
| clean_ar (Ours-AR) | raw_greedy | 13.4653 | 0.0156 | 0.1128 | 0.2674 | 0.4271 | 77.4306 |
| clean_ar (Ours-AR) | active | 13.8628 | 0.0139 | 0.0990 | 0.2656 | 0.4010 | 77.9514 |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 14.7188 | 0.0122 | 0.0955 | 0.1806 | 0.2656 | 77.4306 |
| clean_ar_shuffled (Ablation: Shuffled) | active | 15.1198 | 0.0122 | 0.0885 | 0.1736 | 0.2622 | 66.4931 |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 14.0399 | 0.0139 | 0.0903 | 0.2014 | 0.3194 | 76.0417 |
| blind_chow_liu (Baseline: Chow-Liu) | active | 14.4045 | 0.0104 | 0.0885 | 0.1979 | 0.3403 | 72.5694 |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 14.6458 | 0.0104 | 0.0608 | 0.1667 | 0.2691 | 67.1875 |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 15.1181 | 0.0104 | 0.0590 | 0.1545 | 0.2517 | 66.6667 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 13.3628 | 0.0104 | 0.1181 | 0.2604 | 0.4080 | 65.7986 |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 13.8090 | 0.0104 | 0.1146 | 0.2500 | 0.4028 | 70.3125 |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 14.0990 | 0.0104 | 0.0972 | 0.2014 | 0.3247 | 71.0069 |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 14.5278 | 0.0087 | 0.0938 | 0.1875 | 0.3281 | 64.9306 |

## independent_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 10.1128 | 0.0747 | 0.3003 | 0.5885 | 0.8090 | — |
| clean_flow (Ours-Flow) | active | 9.9097 | 0.0747 | 0.3073 | 0.6181 | 0.8403 | — |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 9.7274 | 0.0938 | 0.3507 | 0.6458 | 0.8663 | — |
| clean_flow_shuffled (Ablation: Shuffled) | active | 9.5938 | 0.0955 | 0.3559 | 0.6597 | 0.8750 | — |
| clean_ar (Ours-AR) | raw_greedy | 9.9253 | 0.0816 | 0.3281 | 0.6076 | 0.8385 | — |
| clean_ar (Ours-AR) | active | 9.7014 | 0.0903 | 0.3160 | 0.6493 | 0.8733 | — |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 9.6233 | 0.0972 | 0.3750 | 0.6840 | 0.8611 | — |
| clean_ar_shuffled (Ablation: Shuffled) | active | 9.5104 | 0.0955 | 0.3854 | 0.6806 | 0.8837 | — |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 10.2743 | 0.0625 | 0.2622 | 0.5816 | 0.8108 | — |
| blind_chow_liu (Baseline: Chow-Liu) | active | 9.9601 | 0.0608 | 0.2743 | 0.6302 | 0.8524 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 9.5191 | 0.1059 | 0.3889 | 0.6788 | 0.8837 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 9.3785 | 0.1059 | 0.3906 | 0.6892 | 0.9010 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 10.0816 | 0.0920 | 0.3403 | 0.6094 | 0.7951 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 9.7691 | 0.0938 | 0.3455 | 0.6406 | 0.8524 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 9.8524 | 0.0903 | 0.3490 | 0.6319 | 0.8455 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 9.5885 | 0.0920 | 0.3490 | 0.6597 | 0.8698 | — |

## independent_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow (Ours-Flow) | raw_greedy | 14.7465 | 0.0000 | 0.0052 | 0.0608 | 0.2188 | — |
| clean_flow (Ours-Flow) | active | 14.8247 | 0.0000 | 0.0069 | 0.0625 | 0.2049 | — |
| clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 14.7951 | 0.0000 | 0.0122 | 0.0694 | 0.2170 | — |
| clean_flow_shuffled (Ablation: Shuffled) | active | 14.7743 | 0.0000 | 0.0104 | 0.0747 | 0.2170 | — |
| clean_ar (Ours-AR) | raw_greedy | 14.8837 | 0.0000 | 0.0017 | 0.0590 | 0.2274 | — |
| clean_ar (Ours-AR) | active | 14.8993 | 0.0000 | 0.0104 | 0.0521 | 0.1962 | — |
| clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 14.9375 | 0.0000 | 0.0087 | 0.0816 | 0.2257 | — |
| clean_ar_shuffled (Ablation: Shuffled) | active | 14.7865 | 0.0000 | 0.0087 | 0.0694 | 0.2240 | — |
| blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 14.9444 | 0.0000 | 0.0087 | 0.0642 | 0.1840 | — |
| blind_chow_liu (Baseline: Chow-Liu) | active | 14.9149 | 0.0000 | 0.0104 | 0.0660 | 0.1997 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 14.8507 | 0.0000 | 0.0087 | 0.0781 | 0.2257 | — |
| blind_bayesian (Baseline: Single-Obj Bayes) | active | 14.7847 | 0.0000 | 0.0087 | 0.0799 | 0.2274 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 14.7257 | 0.0000 | 0.0000 | 0.0677 | 0.2257 | — |
| vanilla_blind_flow (Baseline: Vanilla Flow) | active | 14.6493 | 0.0000 | 0.0017 | 0.0833 | 0.2101 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 14.8299 | 0.0000 | 0.0017 | 0.0694 | 0.1944 | — |
| vanilla_blind_ar (Baseline: Vanilla AR) | active | 14.7431 | 0.0000 | 0.0035 | 0.0729 | 0.1997 | — |

## Independent ordinary negative transfer

| Model | Policy | Excess checks vs shuffled | 95% lower | 95% upper | Eliminated in sample? |
| --- | --- | --- | --- | --- | --- |
| clean_flow | raw_greedy | 0.3854 | 0.2122 | 0.5586 | no |
| clean_flow | active | 0.3160 | 0.1616 | 0.4704 | no |
| clean_ar | raw_greedy | 0.3021 | 0.1546 | 0.4496 | no |
| clean_ar | active | 0.1910 | 0.0532 | 0.3287 | no |

Each diagnostic row conditions on that predictor and policy missing its first check. The shift is the mean total variation distance for the other objects.

## First-check misses at unannounced redraws

| Cell | Predictor | Policy | Episodes | Misses | Other-object shift | Avg checks | FA@8 | FA@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linked_redraw | clean_flow (Ours-Flow) | raw_greedy | 576 | 440 | 0.4238 | 12.1477 | 0.2659 | 0.4409 |
| linked_redraw | clean_flow (Ours-Flow) | active | 576 | 453 | 0.3949 | 12.7616 | 0.2494 | 0.4349 |
| mixed_redraw | clean_flow (Ours-Flow) | raw_greedy | 576 | 430 | 0.2461 | 14.4674 | 0.0372 | 0.1186 |
| mixed_redraw | clean_flow (Ours-Flow) | active | 576 | 440 | 0.2262 | 14.7227 | 0.0364 | 0.1295 |
| linked_redraw | clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 576 | 440 | 0.0335 | 16.6364 | 0.0000 | 0.0205 |
| linked_redraw | clean_flow_shuffled (Ablation: Shuffled) | active | 576 | 452 | 0.0183 | 17.7345 | 0.0066 | 0.0221 |
| mixed_redraw | clean_flow_shuffled (Ablation: Shuffled) | raw_greedy | 576 | 430 | 0.0335 | 16.2721 | 0.0070 | 0.0186 |
| mixed_redraw | clean_flow_shuffled (Ablation: Shuffled) | active | 576 | 439 | 0.0175 | 16.4533 | 0.0296 | 0.0706 |
| linked_redraw | clean_ar (Ours-AR) | raw_greedy | 576 | 440 | 0.4629 | 12.0886 | 0.2773 | 0.4523 |
| linked_redraw | clean_ar (Ours-AR) | active | 576 | 450 | 0.4336 | 12.8089 | 0.2622 | 0.4356 |
| mixed_redraw | clean_ar (Ours-AR) | raw_greedy | 576 | 425 | 0.2533 | 14.7506 | 0.0353 | 0.1271 |
| mixed_redraw | clean_ar (Ours-AR) | active | 576 | 443 | 0.2248 | 14.9661 | 0.0384 | 0.1445 |
| linked_redraw | clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 576 | 440 | 0.0344 | 16.4886 | 0.0023 | 0.0159 |
| linked_redraw | clean_ar_shuffled (Ablation: Shuffled) | active | 576 | 450 | 0.0207 | 17.6689 | 0.0000 | 0.0222 |
| mixed_redraw | clean_ar_shuffled (Ablation: Shuffled) | raw_greedy | 576 | 425 | 0.0362 | 16.3294 | 0.0094 | 0.0259 |
| mixed_redraw | clean_ar_shuffled (Ablation: Shuffled) | active | 576 | 433 | 0.0181 | 16.5312 | 0.0208 | 0.0600 |
| linked_redraw | blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 576 | 441 | 0.2185 | 15.6259 | 0.0181 | 0.0658 |
| linked_redraw | blind_chow_liu (Baseline: Chow-Liu) | active | 576 | 461 | 0.1624 | 16.0759 | 0.0260 | 0.0954 |
| mixed_redraw | blind_chow_liu (Baseline: Chow-Liu) | raw_greedy | 576 | 438 | 0.1756 | 15.3973 | 0.0091 | 0.0708 |
| mixed_redraw | blind_chow_liu (Baseline: Chow-Liu) | active | 576 | 453 | 0.1287 | 15.4216 | 0.0419 | 0.1236 |
| linked_redraw | blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 576 | 441 | 0.0427 | 16.5941 | 0.0000 | 0.0068 |
| linked_redraw | blind_bayesian (Baseline: Single-Obj Bayes) | active | 576 | 440 | 0.0189 | 17.2909 | 0.0091 | 0.0273 |
| mixed_redraw | blind_bayesian (Baseline: Single-Obj Bayes) | raw_greedy | 576 | 439 | 0.0432 | 15.8747 | 0.0137 | 0.0433 |
| mixed_redraw | blind_bayesian (Baseline: Single-Obj Bayes) | active | 576 | 429 | 0.0197 | 16.4219 | 0.0093 | 0.0443 |
| linked_redraw | vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 576 | 442 | 0.4607 | 12.3009 | 0.2059 | 0.4050 |
| linked_redraw | vanilla_blind_flow (Baseline: Vanilla Flow) | active | 576 | 452 | 0.4314 | 12.9204 | 0.1969 | 0.3717 |
| mixed_redraw | vanilla_blind_flow (Baseline: Vanilla Flow) | raw_greedy | 576 | 440 | 0.3807 | 14.3591 | 0.0591 | 0.1568 |
| mixed_redraw | vanilla_blind_flow (Baseline: Vanilla Flow) | active | 576 | 419 | 0.3401 | 15.0119 | 0.0406 | 0.1384 |
| linked_redraw | vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 576 | 442 | 0.2491 | 14.6154 | 0.0882 | 0.1697 |
| linked_redraw | vanilla_blind_ar (Baseline: Vanilla AR) | active | 576 | 445 | 0.2270 | 15.4629 | 0.0854 | 0.1775 |
| mixed_redraw | vanilla_blind_ar (Baseline: Vanilla AR) | raw_greedy | 576 | 433 | 0.1976 | 15.3972 | 0.0277 | 0.0693 |
| mixed_redraw | vanilla_blind_ar (Baseline: Vanilla AR) | active | 576 | 431 | 0.1710 | 15.6125 | 0.0394 | 0.0974 |

Differences are left minus right. Each house contributes one mean across its paired seeds and steps. Intervals use the household standard error and a 1.96 multiplier.

## Paired household differences

| Left | Policy | Right | Policy | Metric | Houses | Delta | 95% lower | 95% upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_flow | raw_greedy | clean_flow_shuffled | raw_greedy | checks | 192 | -1.0437 | -1.2340 | -0.8533 |
| clean_flow | raw_greedy | clean_flow_shuffled | raw_greedy | found_at_8 | 192 | 0.0605 | 0.0414 | 0.0795 |
| clean_flow | raw_greedy | clean_flow_shuffled | raw_greedy | found_at_10 | 192 | 0.0848 | 0.0623 | 0.1073 |
| clean_flow | raw_greedy | blind_chow_liu | raw_greedy | checks | 192 | -0.8330 | -0.9892 | -0.6769 |
| clean_flow | raw_greedy | blind_chow_liu | raw_greedy | found_at_8 | 192 | 0.0683 | 0.0518 | 0.0847 |
| clean_flow | raw_greedy | blind_chow_liu | raw_greedy | found_at_10 | 192 | 0.0729 | 0.0531 | 0.0928 |
| clean_flow | raw_greedy | blind_bayesian | raw_greedy | checks | 192 | -1.2312 | -1.4575 | -1.0049 |
| clean_flow | raw_greedy | blind_bayesian | raw_greedy | found_at_8 | 192 | 0.0940 | 0.0690 | 0.1190 |
| clean_flow | raw_greedy | blind_bayesian | raw_greedy | found_at_10 | 192 | 0.1042 | 0.0774 | 0.1309 |
| clean_flow | raw_greedy | vanilla_blind_flow | raw_greedy | checks | 192 | -0.1780 | -0.3043 | -0.0516 |
| clean_flow | raw_greedy | vanilla_blind_flow | raw_greedy | found_at_8 | 192 | 0.0284 | 0.0122 | 0.0445 |
| clean_flow | raw_greedy | vanilla_blind_flow | raw_greedy | found_at_10 | 192 | 0.0067 | -0.0091 | 0.0225 |
| clean_flow | raw_greedy | vanilla_blind_ar | raw_greedy | checks | 192 | -0.6487 | -0.7991 | -0.4984 |
| clean_flow | raw_greedy | vanilla_blind_ar | raw_greedy | found_at_8 | 192 | 0.0535 | 0.0359 | 0.0711 |
| clean_flow | raw_greedy | vanilla_blind_ar | raw_greedy | found_at_10 | 192 | 0.0518 | 0.0337 | 0.0699 |
| clean_flow | active | clean_flow | raw_greedy | checks | 192 | 0.1687 | 0.0940 | 0.2434 |
| clean_flow | active | clean_flow | raw_greedy | found_at_8 | 192 | -0.0072 | -0.0144 | -0.0000 |
| clean_flow | active | clean_flow | raw_greedy | found_at_10 | 192 | 0.0061 | -0.0011 | 0.0133 |
| clean_flow | active | clean_flow_shuffled | active | checks | 192 | -1.0938 | -1.2912 | -0.8963 |
| clean_flow | active | clean_flow_shuffled | active | found_at_8 | 192 | 0.0512 | 0.0332 | 0.0692 |
| clean_flow | active | clean_flow_shuffled | active | found_at_10 | 192 | 0.0868 | 0.0657 | 0.1079 |
| clean_flow | active | blind_chow_liu | active | checks | 192 | -0.7697 | -0.9581 | -0.5812 |
| clean_flow | active | blind_chow_liu | active | found_at_8 | 192 | 0.0593 | 0.0424 | 0.0763 |
| clean_flow | active | blind_chow_liu | active | found_at_10 | 192 | 0.0703 | 0.0515 | 0.0892 |
| clean_flow | active | blind_bayesian | active | checks | 192 | -1.2164 | -1.4480 | -0.9848 |
| clean_flow | active | blind_bayesian | active | found_at_8 | 192 | 0.0883 | 0.0645 | 0.1120 |
| clean_flow | active | blind_bayesian | active | found_at_10 | 192 | 0.1114 | 0.0853 | 0.1375 |
| clean_flow | active | vanilla_blind_flow | active | checks | 192 | -0.1383 | -0.2808 | 0.0042 |
| clean_flow | active | vanilla_blind_flow | active | found_at_8 | 192 | 0.0246 | 0.0074 | 0.0418 |
| clean_flow | active | vanilla_blind_flow | active | found_at_10 | 192 | 0.0171 | 0.0009 | 0.0332 |
| clean_flow | active | vanilla_blind_ar | active | checks | 192 | -0.6557 | -0.8230 | -0.4884 |
| clean_flow | active | vanilla_blind_ar | active | found_at_8 | 192 | 0.0524 | 0.0351 | 0.0696 |
| clean_flow | active | vanilla_blind_ar | active | found_at_10 | 192 | 0.0628 | 0.0441 | 0.0815 |
| clean_flow | — | clean_flow_shuffled | — | joint_brier | 192 | -0.0221 | -0.0299 | -0.0143 |
| clean_flow | — | clean_flow_shuffled | — | hit_at_4 | 192 | 0.0358 | 0.0218 | 0.0498 |
| clean_flow | — | clean_flow_shuffled | — | joint_nll | 192 | -1.2205 | -1.4717 | -0.9693 |
| clean_flow | — | blind_chow_liu | — | joint_brier | 192 | -0.0127 | -0.0192 | -0.0062 |
| clean_flow | — | blind_chow_liu | — | hit_at_4 | 192 | 0.0556 | 0.0399 | 0.0712 |
| clean_flow | — | blind_chow_liu | — | joint_nll | 192 | -1.1107 | -1.3161 | -0.9052 |
| clean_flow | — | blind_bayesian | — | joint_brier | 192 | -0.0372 | -0.0474 | -0.0270 |
| clean_flow | — | blind_bayesian | — | hit_at_4 | 192 | 0.0722 | 0.0518 | 0.0926 |
| clean_flow | — | blind_bayesian | — | joint_nll | 192 | -1.6915 | -1.9888 | -1.3943 |
| clean_flow | — | vanilla_blind_flow | — | joint_brier | 192 | -0.0386 | -0.0476 | -0.0296 |
| clean_flow | — | vanilla_blind_flow | — | hit_at_4 | 192 | 0.0388 | 0.0238 | 0.0537 |
| clean_flow | — | vanilla_blind_flow | — | joint_nll | 192 | -0.5526 | -0.7155 | -0.3897 |
| clean_flow | — | vanilla_blind_ar | — | joint_brier | 192 | -0.0181 | -0.0254 | -0.0108 |
| clean_flow | — | vanilla_blind_ar | — | hit_at_4 | 192 | 0.0481 | 0.0325 | 0.0637 |
| clean_flow | — | vanilla_blind_ar | — | joint_nll | 192 | -0.9002 | -1.0872 | -0.7132 |
| clean_ar | raw_greedy | clean_ar_shuffled | raw_greedy | checks | 192 | -0.9942 | -1.1811 | -0.8073 |
| clean_ar | raw_greedy | clean_ar_shuffled | raw_greedy | found_at_8 | 192 | 0.0596 | 0.0398 | 0.0794 |
| clean_ar | raw_greedy | clean_ar_shuffled | raw_greedy | found_at_10 | 192 | 0.0802 | 0.0576 | 0.1027 |
| clean_ar | raw_greedy | blind_chow_liu | raw_greedy | checks | 192 | -0.8038 | -0.9610 | -0.6466 |
| clean_ar | raw_greedy | blind_chow_liu | raw_greedy | found_at_8 | 192 | 0.0732 | 0.0568 | 0.0896 |
| clean_ar | raw_greedy | blind_chow_liu | raw_greedy | found_at_10 | 192 | 0.0796 | 0.0592 | 0.1000 |
| clean_ar | raw_greedy | blind_bayesian | raw_greedy | checks | 192 | -1.2020 | -1.4267 | -0.9772 |
| clean_ar | raw_greedy | blind_bayesian | raw_greedy | found_at_8 | 192 | 0.0990 | 0.0746 | 0.1234 |
| clean_ar | raw_greedy | blind_bayesian | raw_greedy | found_at_10 | 192 | 0.1108 | 0.0846 | 0.1370 |
| clean_ar | raw_greedy | vanilla_blind_flow | raw_greedy | checks | 192 | -0.1487 | -0.2742 | -0.0232 |
| clean_ar | raw_greedy | vanilla_blind_flow | raw_greedy | found_at_8 | 192 | 0.0333 | 0.0179 | 0.0487 |
| clean_ar | raw_greedy | vanilla_blind_flow | raw_greedy | found_at_10 | 192 | 0.0133 | -0.0026 | 0.0292 |
| clean_ar | raw_greedy | vanilla_blind_ar | raw_greedy | checks | 192 | -0.6195 | -0.7670 | -0.4720 |
| clean_ar | raw_greedy | vanilla_blind_ar | raw_greedy | found_at_8 | 192 | 0.0584 | 0.0415 | 0.0754 |
| clean_ar | raw_greedy | vanilla_blind_ar | raw_greedy | found_at_10 | 192 | 0.0584 | 0.0400 | 0.0769 |
| clean_ar | active | clean_ar | raw_greedy | checks | 192 | 0.1565 | 0.0773 | 0.2358 |
| clean_ar | active | clean_ar | raw_greedy | found_at_8 | 192 | -0.0084 | -0.0147 | -0.0021 |
| clean_ar | active | clean_ar | raw_greedy | found_at_10 | 192 | 0.0012 | -0.0063 | 0.0086 |
| clean_ar | active | clean_ar_shuffled | active | checks | 192 | -1.0434 | -1.2346 | -0.8522 |
| clean_ar | active | clean_ar_shuffled | active | found_at_8 | 192 | 0.0492 | 0.0298 | 0.0686 |
| clean_ar | active | clean_ar_shuffled | active | found_at_10 | 192 | 0.0871 | 0.0668 | 0.1074 |
| clean_ar | active | blind_chow_liu | active | checks | 192 | -0.7526 | -0.9381 | -0.5671 |
| clean_ar | active | blind_chow_liu | active | found_at_8 | 192 | 0.0631 | 0.0457 | 0.0804 |
| clean_ar | active | blind_chow_liu | active | found_at_10 | 192 | 0.0720 | 0.0540 | 0.0901 |
| clean_ar | active | blind_bayesian | active | checks | 192 | -1.1994 | -1.4269 | -0.9718 |
| clean_ar | active | blind_bayesian | active | found_at_8 | 192 | 0.0920 | 0.0681 | 0.1159 |
| clean_ar | active | blind_bayesian | active | found_at_10 | 192 | 0.1131 | 0.0880 | 0.1383 |
| clean_ar | active | vanilla_blind_flow | active | checks | 192 | -0.1212 | -0.2627 | 0.0202 |
| clean_ar | active | vanilla_blind_flow | active | found_at_8 | 192 | 0.0284 | 0.0118 | 0.0449 |
| clean_ar | active | vanilla_blind_flow | active | found_at_10 | 192 | 0.0188 | 0.0027 | 0.0349 |
| clean_ar | active | vanilla_blind_ar | active | checks | 192 | -0.6386 | -0.8022 | -0.4750 |
| clean_ar | active | vanilla_blind_ar | active | found_at_8 | 192 | 0.0561 | 0.0388 | 0.0735 |
| clean_ar | active | vanilla_blind_ar | active | found_at_10 | 192 | 0.0645 | 0.0466 | 0.0825 |
| clean_ar | — | clean_ar_shuffled | — | joint_brier | 192 | -0.0153 | -0.0226 | -0.0079 |
| clean_ar | — | clean_ar_shuffled | — | hit_at_4 | 192 | 0.0363 | 0.0226 | 0.0500 |
| clean_ar | — | clean_ar_shuffled | — | joint_nll | 192 | -1.2009 | -1.4424 | -0.9595 |
| clean_ar | — | blind_chow_liu | — | joint_brier | 192 | -0.0135 | -0.0209 | -0.0062 |
| clean_ar | — | blind_chow_liu | — | hit_at_4 | 192 | 0.0621 | 0.0468 | 0.0773 |
| clean_ar | — | blind_chow_liu | — | joint_nll | 192 | -1.1554 | -1.3560 | -0.9548 |
| clean_ar | — | blind_bayesian | — | joint_brier | 192 | -0.0380 | -0.0495 | -0.0266 |
| clean_ar | — | blind_bayesian | — | hit_at_4 | 192 | 0.0788 | 0.0588 | 0.0987 |
| clean_ar | — | blind_bayesian | — | joint_nll | 192 | -1.7363 | -2.0284 | -1.4442 |
| clean_ar | — | vanilla_blind_flow | — | joint_brier | 192 | -0.0395 | -0.0484 | -0.0305 |
| clean_ar | — | vanilla_blind_flow | — | hit_at_4 | 192 | 0.0453 | 0.0305 | 0.0601 |
| clean_ar | — | vanilla_blind_flow | — | joint_nll | 192 | -0.5974 | -0.7584 | -0.4363 |
| clean_ar | — | vanilla_blind_ar | — | joint_brier | 192 | -0.0190 | -0.0272 | -0.0108 |
| clean_ar | — | vanilla_blind_ar | — | hit_at_4 | 192 | 0.0546 | 0.0393 | 0.0700 |
| clean_ar | — | vanilla_blind_ar | — | joint_nll | 192 | -0.9450 | -1.1331 | -0.7568 |
| clean_flow | — | clean_flow_shuffled | — | ordinary_brier | 192 | -0.0682 | -0.0827 | -0.0537 |
| clean_flow | — | blind_chow_liu | — | ordinary_brier | 192 | -0.0272 | -0.0387 | -0.0158 |
| clean_flow | — | blind_bayesian | — | ordinary_brier | 192 | -0.0742 | -0.0932 | -0.0551 |
| clean_flow | — | vanilla_blind_flow | — | ordinary_brier | 192 | -0.0243 | -0.0392 | -0.0094 |
| clean_flow | — | vanilla_blind_ar | — | ordinary_brier | 192 | -0.0344 | -0.0470 | -0.0218 |
| clean_ar | — | clean_ar_shuffled | — | ordinary_brier | 192 | -0.0618 | -0.0757 | -0.0478 |
| clean_ar | — | blind_chow_liu | — | ordinary_brier | 192 | -0.0439 | -0.0572 | -0.0305 |
| clean_ar | — | blind_bayesian | — | ordinary_brier | 192 | -0.0908 | -0.1124 | -0.0691 |
| clean_ar | — | vanilla_blind_flow | — | ordinary_brier | 192 | -0.0409 | -0.0558 | -0.0260 |
| clean_ar | — | vanilla_blind_ar | — | ordinary_brier | 192 | -0.0510 | -0.0657 | -0.0362 |
