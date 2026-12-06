# V4 Targeted Experiments: Blind Pre-Gate Ablation & Q=12 Public 2-Coloring Baseline

## 1. Blind B2 Pre-Gate Ablation (192 Part A Homes 8000000+, 3 Seeds, 3,456 Episodes)
- Clean Flow (with pre-gate g0): Room Total = **77.403** [76.519, 78.278] eq-m, Unit Checks = 11.160
- Clean Flow w/o Pre-Gate (g0=1): Room Total = **78.253** [77.304, 79.197] eq-m, Unit Checks = 11.336
- Paired Δ (No-PreGate − Clean): **+0.850** [+0.366, +1.342] eq-m (p=0.0006); Unit Checks Δ = +0.176
- Mixed Homes (64 homes): Room Δ = **-0.022** [-0.885, +0.829] eq-m; Edge AUROC = **0.785** vs **0.751** (Δ=+0.034 [+0.029, +0.039]); Peer Log Gain = +0.0446 vs +0.0416

## 2. Q=12 Public-Support 2-Coloring Block-Product Baseline (192 Homes 8000000+, 3 Seeds)
- Connected bipartite recovery from public support alone: **1148/1152 (99.65%)**
- SRF Zero-Shot Q=12: **103.040** [102.404, 103.696] eq-m
- Public 2-Coloring Block-Product: **99.798** [99.212, 100.405] eq-m (Walk 83.464 m, Visits 16.334)
- Paired Δ (SRF Q=12 − Public 2-Coloring): **+3.242** [+2.766, +3.731] eq-m
