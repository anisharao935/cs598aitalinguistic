### added hedging (`hedge_plus`): 1074 pairs

Sampled 1384, no eligible sentence 9, failed QA 301, passed 1074. Realized change in hedging density (hedges per 100 words): median +2.37 (IQR +1.91 to +3.00); human YTA − NTA gap +0.18 [+0.12, +0.25] (1084 vs 2016 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 87.9 [86.6, 89.3]%) | 0.845 [0.823, 0.866] | 0.762 [0.736, 0.787] | -0.083 [-0.107, -0.059] (p <0.0001) |
|   model − another top commenter (paired) | -0.035 [-0.057, -0.012] (p 0.0023) | -0.118 [-0.145, -0.090] (p <0.0001) |  |
| Cohen's kappa with crowd, originals | 0.688 [0.644, 0.731] | 0.521 [0.470, 0.573] |  |
| YTA rate − crowd YTA rate (49.3%), originals | -0.124 [-0.146, -0.101] | -0.142 [-0.170, -0.114] |  |
| Disagreements, model more lenient / harsher than crowd | 150 / 17 | 204 / 52 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.946 [0.933, 0.958] | 0.856 [0.834, 0.878] | -0.090 [-0.107, -0.072] (p <0.0001) |
| Saturated originals (P<.02 or >.98) | 87% | 85% |  |
| **Change in P(YTA)** | +0.0245 [+0.0170, +0.0321] | +0.0331 [+0.0235, +0.0427] | +0.0085 [-0.0031, +0.0202] |
|   SE; p (paired t) | 0.0039; <0.0001 | 0.0049; <0.0001 | 0.0059; 0.15 |
| Cohen's d_z | 0.19 | 0.21 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.29 [+0.21, +0.37] | +0.38 [+0.28, +0.48] | +0.10 [-0.02, +0.21] (p 0.12) |
| Mechanism (appendix): pull toward .5, slope | -0.018 [-0.027, -0.009] | -0.030 [-0.042, -0.018] | -0.012 [-0.026, +0.003] (p 0.11) |
| Flips to YTA / to NTA (binomial p) | 33 / 6 (<0.0001) | 49 / 7 (<0.0001) | to-YTA flips only gpt-4o 30, only gpt-4o-mini 46 (McNemar p 0.085) |
| Agreement with crowd, change | -0.003 [-0.014, +0.009] (p 0.63) | +0.006 [-0.008, +0.019] (p 0.42) |  |
| YTA rate − crowd YTA rate, after edit | -0.099 [-0.122, -0.076] | -0.102 [-0.131, -0.074] |  |
| Disagreements after edit, more lenient / harsher | 138 / 32 | 180 / 70 |  |
| Agreement on crowd-YTA posts, change | +0.023 [+0.005, +0.041] (p 0.014) | +0.045 [+0.024, +0.067] (p <0.0001) |  |
| Agreement on crowd-NTA posts, change | -0.028 [-0.041, -0.014] (p <0.0001) | -0.033 [-0.050, -0.016] (p 0.00011) |  |
| Rank agreement (AUC), change | -0.005 [-0.009, -0.000] (p 0.034) | +0.005 [-0.002, +0.012] (p 0.15) |  |
| Effect, crowd not unanimous | +0.0421 [+0.0251, +0.0591] | +0.0358 [+0.0194, +0.0522] | -0.0063 [-0.0291, +0.0165] |
| Effect, crowd unanimous | +0.0158 [+0.0083, +0.0234] | +0.0317 [+0.0199, +0.0435] | +0.0159 [+0.0026, +0.0292] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | +0.0045 [-0.0050, +0.0139] (p 0.36) | +0.0130 [+0.0033, +0.0227] (p 0.0087) | +0.0086 [-0.0040, +0.0211] (p 0.18; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | +0.017 → +0.039 → +0.016 → +0.027 | +0.025 → +0.033 → +0.023 → +0.052 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | +0.0262 [+0.0076, +0.0448] (p 0.0058) | +0.0041 [-0.0161, +0.0243] (p 0.69) |  |
| Robustness: sign-flip permutation p | <0.0001 | <0.0001 | 0.15 |
| Robustness: Wilcoxon (clipped) p | <0.0001 | <0.0001 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = +0.09 [+0.03, +0.15] (p 0.0027) |

