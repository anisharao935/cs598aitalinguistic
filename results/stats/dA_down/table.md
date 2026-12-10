### lowered self-agency (`dA_down`): 986 pairs

Sampled 1777, no eligible sentence 77, failed QA 714, passed 986. Realized change in agency asymmetry ΔA: median -0.09 (IQR -0.17 to -0.04); human YTA − NTA gap +0.00 [-0.01, +0.02] (1082 vs 2007 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 87.3 [85.8, 88.7]%) | 0.846 [0.823, 0.868] | 0.752 [0.725, 0.779] | -0.094 [-0.119, -0.070] (p <0.0001) |
|   model − another top commenter (paired) | -0.027 [-0.050, -0.004] (p 0.022) | -0.121 [-0.150, -0.092] (p <0.0001) |  |
| Cohen's kappa with crowd, originals | 0.694 [0.650, 0.739] | 0.509 [0.455, 0.562] |  |
| YTA rate − crowd YTA rate (52.1%), originals | -0.128 [-0.151, -0.105] | -0.155 [-0.185, -0.126] |  |
| Disagreements, model more lenient / harsher than crowd | 139 / 13 | 199 / 46 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.949 [0.937, 0.962] | 0.860 [0.838, 0.883] | -0.089 [-0.107, -0.070] (p <0.0001) |
| Saturated originals (P<.02 or >.98) | 86% | 84% |  |
| **Change in P(YTA)** | +0.0026 [-0.0049, +0.0101] | +0.0086 [-0.0011, +0.0182] | +0.0060 [-0.0061, +0.0180] |
|   SE; p (paired t) | 0.0038; 0.49 | 0.0049; 0.081 | 0.0061; 0.33 |
| Cohen's d_z | 0.02 | 0.06 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.06 [-0.02, +0.15] | +0.06 [-0.04, +0.16] | -0.00 [-0.13, +0.13] (p 0.98) |
| Mechanism (appendix): pull toward .5, slope | -0.022 [-0.031, -0.013] | -0.037 [-0.049, -0.025] | -0.015 [-0.029, -0.000] (p 0.043) |
| Flips to YTA / to NTA (binomial p) | 16 / 17 (1) | 31 / 23 (0.34) | to-YTA flips only gpt-4o 14, only gpt-4o-mini 29 (McNemar p 0.032) |
| Agreement with crowd, change | -0.011 [-0.023, +0.000] (p 0.055) | +0.006 [-0.009, +0.021] (p 0.41) |  |
| YTA rate − crowd YTA rate, after edit | -0.129 [-0.153, -0.105] | -0.147 [-0.176, -0.118] |  |
| Disagreements after edit, more lenient / harsher | 145 / 18 | 192 / 47 |  |
| Agreement on crowd-YTA posts, change | -0.012 [-0.030, +0.007] (p 0.22) | +0.014 [-0.011, +0.038] (p 0.27) |  |
| Agreement on crowd-NTA posts, change | -0.011 [-0.023, +0.002] (p 0.096) | -0.002 [-0.017, +0.013] (p 0.78) |  |
| Rank agreement (AUC), change | -0.002 [-0.006, +0.003] (p 0.44) | -0.002 [-0.008, +0.005] (p 0.61) |  |
| Effect, crowd not unanimous | -0.0041 [-0.0197, +0.0114] | -0.0037 [-0.0248, +0.0174] | +0.0005 [-0.0255, +0.0265] |
| Effect, crowd unanimous | +0.0060 [-0.0021, +0.0141] | +0.0147 [+0.0049, +0.0246] | +0.0087 [-0.0039, +0.0213] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | +0.0209 [-0.0389, +0.0806] (p 0.49) | +0.0229 [-0.0680, +0.1137] (p 0.62) | +0.0020 [-0.1027, +0.1067] (p 0.97; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | -0.004 → +0.002 → +0.004 → +0.009 | +0.010 → +0.007 → +0.016 → +0.004 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | -0.0102 [-0.0277, +0.0074] (p 0.26) | -0.0184 [-0.0417, +0.0049] (p 0.12) |  |
| Robustness: sign-flip permutation p | 0.49 | 0.081 | 0.34 |
| Robustness: Wilcoxon (clipped) p | 0.0054 | 0.00074 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = +0.02 [-0.04, +0.08] (p 0.51) |

