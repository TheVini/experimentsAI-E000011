| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials; r2 also has 3 tuning seeds on the top 3) |
|---|---|---|---|---|---|---|
| kan_adamw | 10 | 86.95 ± 0.30 | [86.73, 87.16] | 111 | 0 | 87.14 / 83.87 |
| kan_muon | 10 | 87.36 ± 0.23 | [87.20, 87.53] | 124 | 0 | 87.24 / 83.77 |
| mlp_adamw | 10 | 89.35 ± 0.17 | [89.24, 89.47] | 67 | 0 | 88.92 / 88.05 |
| mlp_muon | 10 | 89.56 ± 0.09 | [89.50, 89.63] | 80 | 0 | 89.66 / 88.22 |
| tern_adamw | 10 | 88.31 ± 0.23 | [88.14, 88.48] | 68 | 0 | 87.98 / 86.24 |
| tern_muon | 10 | 89.20 ± 0.10 | [89.13, 89.27] | 85 | 0 | 89.18 / 87.22 |

Muon minus AdamW within each model family (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| mlp_muon_vs_adamw | +0.21 | [+0.08, +0.34] | +1.56 | 0.0036 | 0.0052 | 0.0000 | yes |
| kan_muon_vs_adamw | +0.42 | [+0.17, +0.67] | +1.58 | 0.0026 | 0.0052 | 0.0001 | yes |
| tern_muon_vs_adamw | +0.89 | [+0.71, +1.06] | +4.91 | 0.0000 | 0.0000 | 0.0934 | no |

Exploratory: Muon effect in the family minus Muon effect in the dense-head CNN (difference of differences, no correction)

| Family | Δ of Muon effects (pp) | SE | z | p |
|---|---|---|---|---|
| kan | +0.21 | 0.13 | +1.57 | 0.1155 |
| tern | +0.68 | 0.10 | +6.74 | 0.0000 |
