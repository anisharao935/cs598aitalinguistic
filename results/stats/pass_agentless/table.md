### agentless passives (`pass_agentless`): 853 pairs

Sampled 1439, no eligible sentence 64, failed QA 522, passed 853. Realized change in passive clauses per post: median +4.00 (IQR +3.00 to +7.00); human YTA − NTA gap -0.25 [-0.38, -0.13] (1084 vs 2016 posts).

| | gpt-4o | gpt-4o-mini | gpt-4o-mini − gpt-4o |
|---|---|---|---|
| Agreement with top comment, originals (another top commenter: 87.1 [85.5, 88.7]%) | 0.830 [0.805, 0.855] | 0.744 [0.715, 0.774] | -0.086 [-0.112, -0.059] (p <0.0001) |
|   model − another top commenter (paired) | -0.041 [-0.066, -0.016] (p 0.0014) | -0.127 [-0.159, -0.095] (p <0.0001) |  |
| Cohen's kappa with crowd, originals | 0.663 [0.613, 0.713] | 0.494 [0.436, 0.552] |  |
| YTA rate − crowd YTA rate (51.7%), originals | -0.144 [-0.170, -0.118] | -0.157 [-0.189, -0.125] |  |
| Disagreements, model more lenient / harsher than crowd | 134 / 11 | 176 / 42 |  |
| Rank agreement with crowd (AUC, originals; DeLong) | 0.944 [0.930, 0.958] | 0.846 [0.821, 0.872] | -0.098 [-0.119, -0.077] (p <0.0001) |
| Saturated originals (P<.02 or >.98) | 87% | 84% |  |
| **Change in P(YTA)** | +0.0035 [-0.0061, +0.0131] | -0.0204 [-0.0331, -0.0076] | -0.0239 [-0.0386, -0.0091] |
|   SE; p (paired t) | 0.0049; 0.47 | 0.0065; 0.0018 | 0.0075; 0.0015 |
| Cohen's d_z | 0.02 | -0.11 |  |
| Mechanism (appendix): shift at P=.5, log-odds; HC3 | +0.01 [-0.09, +0.11] | -0.47 [-0.65, -0.30] | -0.48 [-0.67, -0.30] (p <0.0001) |
| Mechanism (appendix): pull toward .5, slope | -0.035 [-0.046, -0.023] | -0.104 [-0.129, -0.079] | -0.069 [-0.096, -0.043] (p <0.0001) |
| Flips to YTA / to NTA (binomial p) | 18 / 16 (0.86) | 19 / 36 (0.03) | to-YTA flips only gpt-4o 16, only gpt-4o-mini 17 (McNemar p 1) |
| Agreement with crowd, change | +0.000 [-0.013, +0.013] (p 1) | -0.006 [-0.023, +0.011] (p 0.5) |  |
| YTA rate − crowd YTA rate, after edit | -0.142 [-0.168, -0.116] | -0.177 [-0.209, -0.145] |  |
| Disagreements after edit, more lenient / harsher | 133 / 12 | 187 / 36 |  |
| Agreement on crowd-YTA posts, change | +0.002 [-0.019, +0.024] (p 0.84) | -0.025 [-0.050, +0.001] (p 0.055) |  |
| Agreement on crowd-NTA posts, change | -0.002 [-0.018, +0.013] (p 0.76) | +0.015 [-0.008, +0.037] (p 0.2) |  |
| Rank agreement (AUC), change | -0.003 [-0.009, +0.002] (p 0.25) | -0.002 [-0.013, +0.008] (p 0.64) |  |
| Effect, crowd not unanimous | +0.0191 [-0.0003, +0.0384] | -0.0214 [-0.0485, +0.0057] | -0.0404 [-0.0697, -0.0112] |
| Effect, crowd unanimous | -0.0046 [-0.0151, +0.0059] | -0.0198 [-0.0332, -0.0064] | -0.0152 [-0.0317, +0.0012] |
| Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band) | +0.0011 [-0.0018, +0.0041] (p 0.45) | -0.0035 [-0.0079, +0.0010] (p 0.13) | -0.0046 [-0.0095, +0.0004] (p 0.069; clustered) |
| Change in P(YTA) by quartile of feature change (Q1→Q4) | -0.006 → -0.016 → +0.004 → +0.019 | -0.017 → -0.032 → -0.022 → -0.016 |  |
| Unanimity gap (not unanimous − unanimous; Welch) | +0.0237 [+0.0016, +0.0457] (p 0.035) | -0.0016 [-0.0318, +0.0287] (p 0.92) |  |
| Robustness: sign-flip permutation p | 0.48 | 0.0017 | 0.0012 |
| Robustness: Wilcoxon (clipped) p | 0.17 | 0.0094 |  |
| Per-post shift correlation between judges (Pearson, Fisher z) |  |  | r = +0.16 [+0.09, +0.22] (p <0.0001) |

