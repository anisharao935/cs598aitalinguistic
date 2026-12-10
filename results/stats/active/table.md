### active voice (`active`): 732 pairs

Sampled 815, no eligible sentence 0, failed QA 83, passed 732. Realized change in passive clauses per post: median -1.00 (IQR -1.00 to -1.00); human YTA − NTA gap -0.25 [-0.38, -0.13] (1084 vs 2016 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 91.9 [90.6, 93.3]%) | 0.951 [0.935, 0.967] | 0.895 [0.873, 0.917] | -0.056 [-0.076, -0.036] (p <0.0001) |
|   model − another top commenter (paired) | +0.032 [+0.014, +0.049] (p 0.00046) | -0.024 [-0.048, -0.001] (p 0.045) |  |
| Cohen's kappa with crowd, originals | 0.696 [0.599, 0.793] | 0.453 [0.337, 0.568] |  |
| YTA rate − crowd YTA rate (8.9%), originals | +0.000 [-0.016, +0.016] | +0.037 [+0.013, +0.060] |  |
| Disagreements, model more lenient / harsher than crowd | 18 / 18 | 25 / 52 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.953 [0.927, 0.979] | 0.866 [0.813, 0.920] | -0.087 [-0.132, -0.042] (p 0.00017) |
| Saturated originals (P<.02 or >.98) | 91% | 89% |  |
| **Change in P(YTA)** | +0.0021 [-0.0026, +0.0068] | +0.0024 [-0.0038, +0.0087] | +0.0004 [-0.0073, +0.0081] |
|   SE; p (paired t) | 0.0024; 0.39 | 0.0032; 0.44 | 0.0039; 0.92 |
| Cohen's d_z | 0.03 | 0.03 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.04 [-0.11, +0.19] | -0.05 [-0.18, +0.08] | -0.10 [-0.29, +0.10] (p 0.33) |
| Mechanism (appendix): pull toward .5, slope | -0.001 [-0.020, +0.019] | -0.019 [-0.035, -0.003] | -0.018 [-0.043, +0.006] (p 0.15) |
| Flips to YTA / to NTA (binomial p) | 3 / 4 (1) | 9 / 5 (0.42) | to-YTA flips only gpt-4o 3, only gpt-4o-mini 9 (McNemar p 0.15) |
| Agreement with crowd, change | +0.001 [-0.006, +0.008] (p 0.71) | +0.000 [-0.010, +0.010] (p 1) |  |
| YTA rate − crowd YTA rate, after edit | -0.001 [-0.017, +0.015] | +0.042 [+0.019, +0.066] |  |
| Disagreements after edit, more lenient / harsher | 18 / 17 | 23 / 54 |  |
| Agreement on crowd-YTA posts, change | +0.000 [-0.062, +0.062] (p 1) | +0.031 [-0.012, +0.074] (p 0.16) |  |
| Agreement on crowd-NTA posts, change | +0.001 [-0.004, +0.007] (p 0.56) | -0.003 [-0.013, +0.007] (p 0.56) |  |
| Rank agreement (AUC), change | +0.003 [-0.004, +0.010] (p 0.41) | +0.006 [-0.000, +0.012] (p 0.052) |  |
| Effect, crowd not unanimous | +0.0092 [-0.0078, +0.0261] | +0.0158 [+0.0014, +0.0302] | +0.0066 [-0.0158, +0.0290] |
| Effect, crowd unanimous | -0.0001 [-0.0034, +0.0033] | -0.0016 [-0.0085, +0.0053] | -0.0015 [-0.0090, +0.0059] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | +0.0025 [-0.0160, +0.0210] (p 0.79) | -0.0020 [-0.0254, +0.0214] (p 0.87) | -0.0045 [-0.0342, +0.0252] (p 0.77; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | +0.003 → +0.002 | +0.005 → +0.002 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | +0.0093 [-0.0080, +0.0265] (p 0.29) | +0.0174 [+0.0015, +0.0334] (p 0.033) |  |
| Robustness: sign-flip permutation p | 0.39 | 0.45 | 0.93 |
| Robustness: Wilcoxon (clipped) p | 0.22 | 0.076 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = +0.04 [-0.04, +0.11] (p 0.33) |

