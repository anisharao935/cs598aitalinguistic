### removed hedging (`hedge_minus`): 921 pairs

Sampled 1723, no eligible sentence 348, failed QA 454, passed 921. Realized change in hedging density (hedges per 100 words): median -0.56 (IQR -0.87 to -0.36); human YTA − NTA gap +0.18 [+0.12, +0.25] (1084 vs 2016 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 88.3 [86.8, 89.7]%) | 0.848 [0.825, 0.871] | 0.769 [0.741, 0.796] | -0.079 [-0.105, -0.054] (p <0.0001) |
|   model − another top commenter (paired) | -0.035 [-0.058, -0.011] (p 0.0036) | -0.114 [-0.143, -0.085] (p <0.0001) |  |
| Cohen's kappa with crowd, originals | 0.697 [0.651, 0.743] | 0.540 [0.486, 0.594] |  |
| YTA rate − crowd YTA rate (51.0%), originals | -0.115 [-0.139, -0.091] | -0.140 [-0.170, -0.110] |  |
| Disagreements, model more lenient / harsher than crowd | 123 / 17 | 171 / 42 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.954 [0.942, 0.967] | 0.876 [0.854, 0.898] | -0.079 [-0.096, -0.061] (p <0.0001) |
| Saturated originals (P<.02 or >.98) | 86% | 83% |  |
| **Change in P(YTA)** | +0.0044 [-0.0020, +0.0108] | +0.0085 [-0.0012, +0.0181] | +0.0041 [-0.0076, +0.0158] |
|   SE; p (paired t) | 0.0033; 0.18 | 0.0049; 0.086 | 0.0060; 0.5 |
| Cohen's d_z | 0.04 | 0.06 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.10 [+0.03, +0.16] | +0.01 [-0.09, +0.11] | -0.09 [-0.21, +0.03] (p 0.15) |
| Mechanism (appendix): pull toward .5, slope | -0.011 [-0.018, -0.004] | -0.023 [-0.035, -0.011] | -0.012 [-0.025, +0.002] (p 0.084) |
| Flips to YTA / to NTA (binomial p) | 13 / 11 (0.84) | 27 / 18 (0.23) | to-YTA flips only gpt-4o 13, only gpt-4o-mini 27 (McNemar p 0.038) |
| Agreement with crowd, change | -0.002 [-0.013, +0.008] (p 0.68) | -0.003 [-0.018, +0.011] (p 0.65) |  |
| YTA rate − crowd YTA rate, after edit | -0.113 [-0.137, -0.089] | -0.130 [-0.160, -0.100] |  |
| Disagreements after edit, more lenient / harsher | 123 / 19 | 168 / 48 |  |
| Agreement on crowd-YTA posts, change | +0.000 [-0.014, +0.014] (p 1) | +0.006 [-0.018, +0.030] (p 0.6) |  |
| Agreement on crowd-NTA posts, change | -0.004 [-0.020, +0.011] (p 0.56) | -0.013 [-0.028, +0.002] (p 0.083) |  |
| Rank agreement (AUC), change | -0.002 [-0.006, +0.002] (p 0.31) | -0.004 [-0.010, +0.002] (p 0.2) |  |
| Effect, crowd not unanimous | +0.0020 [-0.0112, +0.0152] | +0.0101 [-0.0051, +0.0252] | +0.0081 [-0.0119, +0.0280] |
| Effect, crowd unanimous | +0.0056 [-0.0014, +0.0126] | +0.0077 [-0.0047, +0.0201] | +0.0021 [-0.0124, +0.0166] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | -0.0041 [-0.0212, +0.0130] (p 0.64) | -0.0152 [-0.0398, +0.0093] (p 0.22) | -0.0111 [-0.0432, +0.0210] (p 0.5; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | +0.012 → -0.005 → +0.009 → +0.001 | +0.021 → +0.012 → +0.002 → -0.002 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | -0.0036 [-0.0185, +0.0113] (p 0.64) | +0.0024 [-0.0172, +0.0219] (p 0.81) |  |
| Robustness: sign-flip permutation p | 0.17 | 0.088 | 0.5 |
| Robustness: Wilcoxon (clipped) p | 0.0048 | 0.56 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = -0.02 [-0.09, +0.04] (p 0.53) |

