# Bridge A active joint search

Validation selected κ₀ = 0 on 48 houses. Test results cover 192 houses and three seeds, with 1,024 shared draws per neural/shuffled pair.
FA@b is the fraction of episodes with all objects found within b checks.

## Overall six-cell macro average

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 10.3284 | 0.1997 | 0.4074 | 0.5787 | 0.7161 | 72.3958 |
| v4_flow | reg_greedy | 10.3244 | 0.1997 | 0.4068 | 0.5784 | 0.7199 | 72.3958 |
| v4_flow | active | 10.3660 | 0.2002 | 0.4028 | 0.5764 | 0.7185 | 83.3333 |
| v4_flow_shuffled | raw_greedy | 11.9523 | 0.1716 | 0.3056 | 0.4288 | 0.5362 | 72.3958 |
| v4_flow_shuffled | reg_greedy | 11.9971 | 0.1736 | 0.3073 | 0.4314 | 0.5512 | 72.3958 |
| v4_flow_shuffled | active | 12.0576 | 0.1742 | 0.3053 | 0.4219 | 0.5417 | 67.2743 |
| v4_ar | raw_greedy | 10.2801 | 0.2005 | 0.4106 | 0.5845 | 0.7193 | 70.3125 |
| v4_ar | reg_greedy | 10.2859 | 0.2005 | 0.4112 | 0.5819 | 0.7251 | 70.3125 |
| v4_ar | active | 10.2983 | 0.1982 | 0.4089 | 0.5773 | 0.7159 | 84.6354 |
| v4_ar_shuffled | raw_greedy | 11.9123 | 0.1664 | 0.3009 | 0.4219 | 0.5376 | 70.3125 |
| v4_ar_shuffled | reg_greedy | 12.0194 | 0.1690 | 0.3047 | 0.4225 | 0.5553 | 70.3125 |
| v4_ar_shuffled | active | 12.0541 | 0.1690 | 0.3012 | 0.4210 | 0.5472 | 66.9271 |
| chow_liu_forest | raw_greedy | 10.8712 | 0.1508 | 0.3247 | 0.5200 | 0.6794 | 74.5660 |
| chow_liu_forest | reg_greedy | 10.8689 | 0.1508 | 0.3241 | 0.5321 | 0.6942 | 74.5660 |
| chow_liu_forest | active | 10.8626 | 0.1528 | 0.3281 | 0.5272 | 0.6875 | 71.6146 |
| bayesian | raw_greedy | 12.1053 | 0.1236 | 0.2601 | 0.3915 | 0.5119 | 67.1875 |
| bayesian | reg_greedy | 12.0388 | 0.1236 | 0.2610 | 0.3883 | 0.5231 | 67.1875 |
| bayesian | active | 12.0582 | 0.1256 | 0.2619 | 0.3863 | 0.5246 | 66.8403 |

## linked_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 7.3819 | 0.6510 | 0.8438 | 0.8976 | 0.9184 | — |
| v4_flow | reg_greedy | 7.5295 | 0.6510 | 0.8438 | 0.8941 | 0.9132 | — |
| v4_flow | active | 7.5677 | 0.6354 | 0.8316 | 0.8993 | 0.9132 | — |
| v4_flow_shuffled | raw_greedy | 8.2674 | 0.6198 | 0.7309 | 0.8003 | 0.8368 | — |
| v4_flow_shuffled | reg_greedy | 8.4062 | 0.6233 | 0.7309 | 0.7969 | 0.8490 | — |
| v4_flow_shuffled | active | 8.3854 | 0.6267 | 0.7326 | 0.7934 | 0.8455 | — |
| v4_ar | raw_greedy | 7.3021 | 0.6476 | 0.8507 | 0.9062 | 0.9271 | — |
| v4_ar | reg_greedy | 7.4132 | 0.6476 | 0.8524 | 0.9028 | 0.9271 | — |
| v4_ar | active | 7.4601 | 0.6250 | 0.8420 | 0.8941 | 0.9219 | — |
| v4_ar_shuffled | raw_greedy | 8.2309 | 0.5972 | 0.7344 | 0.7917 | 0.8507 | — |
| v4_ar_shuffled | reg_greedy | 8.4253 | 0.5972 | 0.7326 | 0.7934 | 0.8524 | — |
| v4_ar_shuffled | active | 8.4444 | 0.6024 | 0.7361 | 0.7969 | 0.8490 | — |
| chow_liu_forest | raw_greedy | 7.8646 | 0.5851 | 0.7795 | 0.8472 | 0.8837 | — |
| chow_liu_forest | reg_greedy | 8.1181 | 0.5851 | 0.7812 | 0.8438 | 0.8681 | — |
| chow_liu_forest | active | 8.1285 | 0.5851 | 0.7795 | 0.8368 | 0.8681 | — |
| bayesian | raw_greedy | 9.2413 | 0.3941 | 0.5903 | 0.7083 | 0.7882 | — |
| bayesian | reg_greedy | 9.2240 | 0.3941 | 0.5868 | 0.7083 | 0.7969 | — |
| bayesian | active | 9.2257 | 0.3976 | 0.5851 | 0.7135 | 0.7986 | — |

## linked_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 9.1458 | 0.1753 | 0.5330 | 0.7448 | 0.8368 | — |
| v4_flow | reg_greedy | 9.2257 | 0.1753 | 0.5312 | 0.7396 | 0.8385 | — |
| v4_flow | active | 9.3767 | 0.1858 | 0.5278 | 0.7326 | 0.8281 | — |
| v4_flow_shuffled | raw_greedy | 14.7882 | 0.0399 | 0.1059 | 0.1858 | 0.2760 | — |
| v4_flow_shuffled | reg_greedy | 15.3438 | 0.0434 | 0.1111 | 0.1823 | 0.2604 | — |
| v4_flow_shuffled | active | 15.3212 | 0.0451 | 0.1163 | 0.1806 | 0.2743 | — |
| v4_ar | raw_greedy | 9.0278 | 0.1771 | 0.5382 | 0.7587 | 0.8646 | — |
| v4_ar | reg_greedy | 9.0816 | 0.1771 | 0.5399 | 0.7552 | 0.8576 | — |
| v4_ar | active | 9.2639 | 0.1806 | 0.5278 | 0.7396 | 0.8281 | — |
| v4_ar_shuffled | raw_greedy | 14.6094 | 0.0365 | 0.0903 | 0.1736 | 0.2847 | — |
| v4_ar_shuffled | reg_greedy | 15.1562 | 0.0503 | 0.1007 | 0.1788 | 0.3003 | — |
| v4_ar_shuffled | active | 15.3090 | 0.0399 | 0.0920 | 0.1597 | 0.2778 | — |
| chow_liu_forest | raw_greedy | 9.9149 | 0.0434 | 0.3194 | 0.6528 | 0.8611 | — |
| chow_liu_forest | reg_greedy | 9.9062 | 0.0434 | 0.3194 | 0.6562 | 0.8524 | — |
| chow_liu_forest | active | 9.8681 | 0.0486 | 0.3438 | 0.6667 | 0.8490 | — |
| bayesian | raw_greedy | 15.0069 | 0.0000 | 0.0017 | 0.0556 | 0.2014 | — |
| bayesian | reg_greedy | 14.9306 | 0.0000 | 0.0087 | 0.0503 | 0.1944 | — |
| bayesian | active | 14.9288 | 0.0000 | 0.0104 | 0.0556 | 0.1997 | — |

## mixed_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 8.5243 | 0.2639 | 0.6181 | 0.8003 | 0.8993 | 75.1736 |
| v4_flow | reg_greedy | 8.5017 | 0.2639 | 0.6181 | 0.8038 | 0.8958 | 75.1736 |
| v4_flow | active | 8.4826 | 0.2604 | 0.6128 | 0.8003 | 0.9201 | 78.2986 |
| v4_flow_shuffled | raw_greedy | 8.9809 | 0.2639 | 0.5955 | 0.7639 | 0.8472 | 75.1736 |
| v4_flow_shuffled | reg_greedy | 8.8403 | 0.2674 | 0.5955 | 0.7639 | 0.8663 | 75.1736 |
| v4_flow_shuffled | active | 8.8403 | 0.2656 | 0.5990 | 0.7726 | 0.8663 | 64.7569 |
| v4_ar | raw_greedy | 8.4913 | 0.2691 | 0.6215 | 0.8160 | 0.8976 | 76.7361 |
| v4_ar | reg_greedy | 8.4323 | 0.2691 | 0.6215 | 0.8160 | 0.9097 | 76.7361 |
| v4_ar | active | 8.4740 | 0.2656 | 0.6128 | 0.8090 | 0.9062 | 79.8611 |
| v4_ar_shuffled | raw_greedy | 9.0330 | 0.2656 | 0.5833 | 0.7465 | 0.8368 | 76.7361 |
| v4_ar_shuffled | reg_greedy | 8.8576 | 0.2674 | 0.5885 | 0.7465 | 0.8750 | 76.7361 |
| v4_ar_shuffled | active | 8.8698 | 0.2691 | 0.5764 | 0.7569 | 0.8715 | 65.4514 |
| chow_liu_forest | raw_greedy | 9.0278 | 0.2240 | 0.5382 | 0.7448 | 0.8611 | 77.9514 |
| chow_liu_forest | reg_greedy | 8.9844 | 0.2240 | 0.5347 | 0.7778 | 0.8924 | 77.9514 |
| chow_liu_forest | active | 8.8889 | 0.2205 | 0.5521 | 0.7847 | 0.8924 | 67.1875 |
| bayesian | raw_greedy | 9.1059 | 0.2448 | 0.5417 | 0.7326 | 0.8420 | 65.6250 |
| bayesian | reg_greedy | 9.0833 | 0.2431 | 0.5417 | 0.7257 | 0.8438 | 65.6250 |
| bayesian | active | 9.0990 | 0.2465 | 0.5434 | 0.7257 | 0.8472 | 66.1458 |

## mixed_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 12.0590 | 0.0139 | 0.1111 | 0.3403 | 0.6024 | 69.6181 |
| v4_flow | reg_greedy | 12.0990 | 0.0139 | 0.1111 | 0.3368 | 0.6007 | 69.6181 |
| v4_flow | active | 12.1910 | 0.0226 | 0.1146 | 0.3177 | 0.5816 | 88.3681 |
| v4_flow_shuffled | raw_greedy | 14.9184 | 0.0017 | 0.0295 | 0.0903 | 0.2205 | 69.6181 |
| v4_flow_shuffled | reg_greedy | 14.9462 | 0.0035 | 0.0243 | 0.0972 | 0.2378 | 69.6181 |
| v4_flow_shuffled | active | 15.1927 | 0.0052 | 0.0122 | 0.0625 | 0.2066 | 69.7917 |
| v4_ar | raw_greedy | 11.9861 | 0.0139 | 0.1059 | 0.3229 | 0.6094 | 63.8889 |
| v4_ar | reg_greedy | 12.0747 | 0.0139 | 0.1059 | 0.3194 | 0.6042 | 63.8889 |
| v4_ar | active | 12.0885 | 0.0226 | 0.1181 | 0.3038 | 0.5851 | 89.4097 |
| v4_ar_shuffled | raw_greedy | 14.9253 | 0.0000 | 0.0139 | 0.0729 | 0.2118 | 63.8889 |
| v4_ar_shuffled | reg_greedy | 15.0920 | 0.0000 | 0.0139 | 0.0799 | 0.2240 | 63.8889 |
| v4_ar_shuffled | active | 15.1997 | 0.0035 | 0.0208 | 0.0747 | 0.2049 | 68.4028 |
| chow_liu_forest | raw_greedy | 12.7344 | 0.0035 | 0.0694 | 0.2569 | 0.5208 | 71.1806 |
| chow_liu_forest | reg_greedy | 12.7535 | 0.0035 | 0.0677 | 0.2708 | 0.5399 | 71.1806 |
| chow_liu_forest | active | 12.8177 | 0.0087 | 0.0434 | 0.2378 | 0.5174 | 76.0417 |
| bayesian | raw_greedy | 14.9045 | 0.0000 | 0.0122 | 0.0660 | 0.1806 | 68.7500 |
| bayesian | reg_greedy | 14.8420 | 0.0017 | 0.0122 | 0.0573 | 0.2031 | 68.7500 |
| bayesian | active | 14.9045 | 0.0000 | 0.0069 | 0.0642 | 0.2101 | 67.5347 |

## independent_ordinary

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 9.9115 | 0.0938 | 0.3299 | 0.6337 | 0.8507 | — |
| v4_flow | reg_greedy | 9.7274 | 0.0938 | 0.3281 | 0.6389 | 0.8681 | — |
| v4_flow | active | 9.6979 | 0.0972 | 0.3247 | 0.6615 | 0.8576 | — |
| v4_flow_shuffled | raw_greedy | 9.6927 | 0.1042 | 0.3646 | 0.6858 | 0.8403 | — |
| v4_flow_shuffled | reg_greedy | 9.4826 | 0.1042 | 0.3698 | 0.6979 | 0.8906 | — |
| v4_flow_shuffled | active | 9.5000 | 0.1024 | 0.3663 | 0.6875 | 0.8889 | — |
| v4_ar | raw_greedy | 9.9444 | 0.0955 | 0.3385 | 0.6389 | 0.8229 | — |
| v4_ar | reg_greedy | 9.7431 | 0.0955 | 0.3385 | 0.6406 | 0.8576 | — |
| v4_ar | active | 9.6753 | 0.0955 | 0.3438 | 0.6528 | 0.8698 | — |
| v4_ar_shuffled | raw_greedy | 9.6024 | 0.0990 | 0.3767 | 0.6892 | 0.8576 | — |
| v4_ar_shuffled | reg_greedy | 9.4844 | 0.0972 | 0.3837 | 0.6858 | 0.8976 | — |
| v4_ar_shuffled | active | 9.4427 | 0.0990 | 0.3715 | 0.6927 | 0.8924 | — |
| chow_liu_forest | raw_greedy | 10.4844 | 0.0486 | 0.2344 | 0.5677 | 0.7726 | — |
| chow_liu_forest | reg_greedy | 10.1319 | 0.0486 | 0.2361 | 0.5990 | 0.8524 | — |
| chow_liu_forest | active | 10.1094 | 0.0538 | 0.2448 | 0.5972 | 0.8490 | — |
| bayesian | raw_greedy | 9.3837 | 0.1024 | 0.4080 | 0.7344 | 0.8924 | — |
| bayesian | reg_greedy | 9.2552 | 0.1024 | 0.4132 | 0.7465 | 0.9062 | — |
| bayesian | active | 9.2882 | 0.1094 | 0.4201 | 0.7170 | 0.8993 | — |

## independent_redraw

| Predictor | Policy | Avg Checks ↓ | FA@6 ↑ | FA@8 ↑ | FA@10 ↑ | FA@12 ↑ | Mixed 1st-check coupled hub % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 14.9479 | 0.0000 | 0.0087 | 0.0556 | 0.1892 | — |
| v4_flow | reg_greedy | 14.8628 | 0.0000 | 0.0087 | 0.0573 | 0.2031 | — |
| v4_flow | active | 14.8802 | 0.0000 | 0.0052 | 0.0469 | 0.2101 | — |
| v4_flow_shuffled | raw_greedy | 15.0660 | 0.0000 | 0.0069 | 0.0469 | 0.1962 | — |
| v4_flow_shuffled | reg_greedy | 14.9635 | 0.0000 | 0.0122 | 0.0503 | 0.2031 | — |
| v4_flow_shuffled | active | 15.1059 | 0.0000 | 0.0052 | 0.0347 | 0.1684 | — |
| v4_ar | raw_greedy | 14.9288 | 0.0000 | 0.0087 | 0.0642 | 0.1944 | — |
| v4_ar | reg_greedy | 14.9705 | 0.0000 | 0.0087 | 0.0573 | 0.1944 | — |
| v4_ar | active | 14.8281 | 0.0000 | 0.0087 | 0.0642 | 0.1840 | — |
| v4_ar_shuffled | raw_greedy | 15.0729 | 0.0000 | 0.0069 | 0.0573 | 0.1840 | — |
| v4_ar_shuffled | reg_greedy | 15.1007 | 0.0017 | 0.0087 | 0.0503 | 0.1823 | — |
| v4_ar_shuffled | active | 15.0590 | 0.0000 | 0.0104 | 0.0451 | 0.1875 | — |
| chow_liu_forest | raw_greedy | 15.2014 | 0.0000 | 0.0069 | 0.0503 | 0.1771 | — |
| chow_liu_forest | reg_greedy | 15.3194 | 0.0000 | 0.0052 | 0.0451 | 0.1597 | — |
| chow_liu_forest | active | 15.3628 | 0.0000 | 0.0052 | 0.0399 | 0.1493 | — |
| bayesian | raw_greedy | 14.9896 | 0.0000 | 0.0069 | 0.0521 | 0.1667 | — |
| bayesian | reg_greedy | 14.8976 | 0.0000 | 0.0035 | 0.0417 | 0.1944 | — |
| bayesian | active | 14.9028 | 0.0000 | 0.0052 | 0.0417 | 0.1927 | — |

## Independent ordinary negative transfer

| Model | Policy | Excess checks vs shuffled | 95% lower | 95% upper | Eliminated in sample? |
| --- | --- | --- | --- | --- | --- |
| v4_flow | raw_greedy | 0.2188 | 0.0563 | 0.3812 | no |
| v4_flow | reg_greedy | 0.2448 | 0.1115 | 0.3781 | no |
| v4_flow | active | 0.1979 | 0.0754 | 0.3205 | no |
| v4_ar | raw_greedy | 0.3420 | 0.1936 | 0.4904 | no |
| v4_ar | reg_greedy | 0.2587 | 0.1483 | 0.3691 | no |
| v4_ar | active | 0.2326 | 0.1333 | 0.3320 | no |

Differences are left minus right. Each house contributes one mean across its paired seeds and steps. Intervals use the household standard error and a 1.96 multiplier.

## Paired household differences

| Left | Policy | Right | Policy | Metric | Houses | Delta | 95% lower | 95% upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4_flow | active | v4_flow | raw_greedy | checks | 192 | 0.0376 | -0.0259 | 0.1011 |
| v4_flow | active | v4_flow | raw_greedy | found_at_6 | 192 | 0.0006 | -0.0063 | 0.0075 |
| v4_flow | active | v4_flow | raw_greedy | found_at_8 | 192 | -0.0046 | -0.0114 | 0.0021 |
| v4_flow | active | v4_flow | raw_greedy | found_at_10 | 192 | -0.0023 | -0.0105 | 0.0059 |
| v4_flow | active | v4_flow | raw_greedy | found_at_12 | 192 | 0.0023 | -0.0089 | 0.0136 |
| v4_flow | active | v4_flow_shuffled | active | checks | 192 | -1.6916 | -1.9247 | -1.4584 |
| v4_flow | active | v4_flow_shuffled | active | found_at_6 | 192 | 0.0260 | 0.0164 | 0.0357 |
| v4_flow | active | v4_flow_shuffled | active | found_at_8 | 192 | 0.0975 | 0.0754 | 0.1196 |
| v4_flow | active | v4_flow_shuffled | active | found_at_10 | 192 | 0.1545 | 0.1291 | 0.1799 |
| v4_flow | active | v4_flow_shuffled | active | found_at_12 | 192 | 0.1768 | 0.1512 | 0.2024 |
| v4_flow | active | chow_liu_forest | active | checks | 192 | -0.4965 | -0.6449 | -0.3481 |
| v4_flow | active | chow_liu_forest | active | found_at_6 | 192 | 0.0475 | 0.0325 | 0.0624 |
| v4_flow | active | chow_liu_forest | active | found_at_8 | 192 | 0.0747 | 0.0545 | 0.0948 |
| v4_flow | active | chow_liu_forest | active | found_at_10 | 192 | 0.0492 | 0.0309 | 0.0675 |
| v4_flow | active | chow_liu_forest | active | found_at_12 | 192 | 0.0310 | 0.0114 | 0.0505 |
| v4_flow | active | bayesian | active | checks | 192 | -1.6921 | -1.9455 | -1.4387 |
| v4_flow | active | bayesian | active | found_at_6 | 192 | 0.0747 | 0.0546 | 0.0947 |
| v4_flow | active | bayesian | active | found_at_8 | 192 | 0.1409 | 0.1104 | 0.1714 |
| v4_flow | active | bayesian | active | found_at_10 | 192 | 0.1901 | 0.1591 | 0.2211 |
| v4_flow | active | bayesian | active | found_at_12 | 192 | 0.1939 | 0.1645 | 0.2232 |
| v4_ar | active | v4_ar | raw_greedy | checks | 192 | 0.0182 | -0.0466 | 0.0831 |
| v4_ar | active | v4_ar | raw_greedy | found_at_6 | 192 | -0.0023 | -0.0097 | 0.0051 |
| v4_ar | active | v4_ar | raw_greedy | found_at_8 | 192 | -0.0017 | -0.0088 | 0.0053 |
| v4_ar | active | v4_ar | raw_greedy | found_at_10 | 192 | -0.0072 | -0.0165 | 0.0021 |
| v4_ar | active | v4_ar | raw_greedy | found_at_12 | 192 | -0.0035 | -0.0140 | 0.0071 |
| v4_ar | active | v4_ar_shuffled | active | checks | 192 | -1.7558 | -2.0017 | -1.5099 |
| v4_ar | active | v4_ar_shuffled | active | found_at_6 | 192 | 0.0292 | 0.0191 | 0.0394 |
| v4_ar | active | v4_ar_shuffled | active | found_at_8 | 192 | 0.1076 | 0.0848 | 0.1305 |
| v4_ar | active | v4_ar_shuffled | active | found_at_10 | 192 | 0.1562 | 0.1299 | 0.1826 |
| v4_ar | active | v4_ar_shuffled | active | found_at_12 | 192 | 0.1687 | 0.1431 | 0.1943 |
| v4_ar | active | chow_liu_forest | active | checks | 192 | -0.5642 | -0.7033 | -0.4251 |
| v4_ar | active | chow_liu_forest | active | found_at_6 | 192 | 0.0454 | 0.0310 | 0.0599 |
| v4_ar | active | chow_liu_forest | active | found_at_8 | 192 | 0.0807 | 0.0609 | 0.1005 |
| v4_ar | active | chow_liu_forest | active | found_at_10 | 192 | 0.0501 | 0.0325 | 0.0676 |
| v4_ar | active | chow_liu_forest | active | found_at_12 | 192 | 0.0284 | 0.0102 | 0.0465 |
| v4_ar | active | bayesian | active | checks | 192 | -1.7598 | -2.0157 | -1.5040 |
| v4_ar | active | bayesian | active | found_at_6 | 192 | 0.0726 | 0.0528 | 0.0924 |
| v4_ar | active | bayesian | active | found_at_8 | 192 | 0.1470 | 0.1166 | 0.1774 |
| v4_ar | active | bayesian | active | found_at_10 | 192 | 0.1910 | 0.1597 | 0.2222 |
| v4_ar | active | bayesian | active | found_at_12 | 192 | 0.1913 | 0.1618 | 0.2207 |
