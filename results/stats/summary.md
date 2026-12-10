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

