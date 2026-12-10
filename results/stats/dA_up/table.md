### raised self-agency (`dA_up`): 1084 pairs

Sampled 2448, no eligible sentence 1073, failed QA 291, passed 1084. Realized change in agency asymmetry ΔA: median +0.08 (IQR +0.05 to +0.14); human YTA − NTA gap +0.00 [-0.01, +0.02] (1082 vs 2007 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 90.0 [88.7, 91.2]%) | 0.879 [0.860, 0.899] | 0.789 [0.764, 0.813] | -0.090 [-0.113, -0.068] (p <0.0001) |
|   model − another top commenter (paired) | -0.020 [-0.040, -0.001] (p 0.042) | -0.111 [-0.136, -0.085] (p <0.0001) |  |
| Cohen's kappa with crowd, originals | 0.742 [0.701, 0.784] | 0.546 [0.494, 0.599] |  |
| YTA rate − crowd YTA rate (41.0%), originals | -0.082 [-0.102, -0.062] | -0.099 [-0.125, -0.072] |  |
| Disagreements, model more lenient / harsher than crowd | 110 / 21 | 168 / 61 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.959 [0.948, 0.970] | 0.865 [0.843, 0.887] | -0.093 [-0.112, -0.075] (p <0.0001) |
| Saturated originals (P<.02 or >.98) | 88% | 85% |  |
| **Change in P(YTA)** | +0.0066 [+0.0008, +0.0124] | +0.0061 [-0.0006, +0.0128] | -0.0005 [-0.0091, +0.0082] |
|   SE; p (paired t) | 0.0029; 0.025 | 0.0034; 0.072 | 0.0044; 0.92 |
| Cohen's d_z | 0.07 | 0.05 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.10 [+0.04, +0.16] | -0.00 [-0.08, +0.07] | -0.10 [-0.20, -0.01] (p 0.036) |
| Mechanism (appendix): pull toward .5, slope | -0.005 [-0.012, +0.001] | -0.017 [-0.026, -0.009] | -0.012 [-0.022, -0.002] (p 0.024) |
| Flips to YTA / to NTA (binomial p) | 16 / 16 (1) | 22 / 12 (0.12) | to-YTA flips only gpt-4o 14, only gpt-4o-mini 20 (McNemar p 0.39) |
| Agreement with crowd, change | +0.000 [-0.010, +0.010] (p 1) | +0.000 [-0.011, +0.011] (p 1) |  |
| YTA rate − crowd YTA rate, after edit | -0.082 [-0.102, -0.062] | -0.089 [-0.116, -0.063] |  |
| Disagreements after edit, more lenient / harsher | 110 / 21 | 163 / 66 |  |
| Agreement on crowd-YTA posts, change | +0.000 [-0.019, +0.019] (p 1) | +0.011 [-0.008, +0.031] (p 0.25) |  |
| Agreement on crowd-NTA posts, change | +0.000 [-0.011, +0.011] (p 1) | -0.008 [-0.020, +0.004] (p 0.2) |  |
| Rank agreement (AUC), change | -0.003 [-0.006, +0.000] (p 0.081) | -0.000 [-0.005, +0.005] (p 0.93) |  |
| Effect, crowd not unanimous | +0.0107 [-0.0043, +0.0256] | +0.0110 [-0.0033, +0.0253] | +0.0003 [-0.0200, +0.0206] |
| Effect, crowd unanimous | +0.0050 [-0.0004, +0.0104] | +0.0042 [-0.0033, +0.0116] | -0.0008 [-0.0098, +0.0082] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | +0.0041 [-0.0638, +0.0719] (p 0.91) | +0.0214 [-0.0572, +0.1000] (p 0.59) | +0.0173 [-0.0825, +0.1171] (p 0.73; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | +0.014 → +0.002 → +0.005 → +0.006 | +0.009 → +0.006 → +0.004 → +0.006 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | +0.0057 [-0.0102, +0.0216] (p 0.48) | +0.0068 [-0.0093, +0.0229] (p 0.41) |  |
| Robustness: sign-flip permutation p | 0.025 | 0.074 | 0.91 |
| Robustness: Wilcoxon (clipped) p | 0.0013 | 0.13 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = +0.04 [-0.02, +0.10] (p 0.2) |

