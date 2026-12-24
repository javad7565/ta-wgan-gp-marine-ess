# Phase 2 tests

Seeds 0-2. Paired over (site, seed): Wilcoxon signed-rank on log(model/ref); ratio = exp(median log ratio), < 1 means the model has the lower (better) value. With 9 pairs the smallest two-sided p is 0.0039 (0.031 with 6). p (Holm) is corrected within the family; p (Holm, all) over all 43 tests (supplement). Cliff = Cliff's delta of model vs ref (< 0: model lower). Wins = sites where the model's seed median is lower.

| family | comparison | metric | n | ratio | Cliff | p | p (Holm) | p (Holm, all) | wins |
|---|---|---|---|---|---|---|---|---|---|
| H1-seam | V1 vs V0, W=12 | seam_ratio | 9 | 0.46 | -1.00 | 0.0039 | 0.016 | 0.168 | 3/3 |
| H1-seam | V1 vs V0, W=24 | seam_ratio | 9 | 0.46 | -1.00 | 0.0039 | 0.016 | 0.168 | 3/3 |
| H1-seam | V1 vs V0, W=48 | seam_ratio | 9 | 0.59 | -0.88 | 0.0039 | 0.016 | 0.168 | 3/3 |
| H1-seam | V1 vs V0, M5 | seam_ratio | 6 | 0.48 | -1.00 | 0.0312 | 0.031 | 0.906 | 2/2 |
| H1-other | V1 vs V0, W=12 | fold_harmonic_err | 9 | 0.35 | -0.60 | 0.0391 | 0.352 | 0.977 | 2/3 |
| H1-other | V1 vs V0, W=12 | psd_2-6h | 9 | 0.36 | -0.51 | 0.0977 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=12 | lull_w1_h | 9 | 0.55 | -0.56 | 0.0039 | 0.043 | 0.168 | 3/3 |
| H1-other | V1 vs V0, W=24 | fold_harmonic_err | 9 | 0.39 | -0.65 | 0.0547 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=24 | psd_2-6h | 9 | 0.29 | -0.70 | 0.0547 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=24 | lull_w1_h | 9 | 0.57 | -0.26 | 0.0547 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=48 | fold_harmonic_err | 9 | 0.36 | -0.70 | 0.0547 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=48 | psd_2-6h | 9 | 0.42 | -0.58 | 0.0547 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, W=48 | lull_w1_h | 9 | 0.66 | -0.11 | 0.3594 | 0.438 | 1.000 | 2/3 |
| H1-other | V1 vs V0, M5 | fold_harmonic_err | 6 | 0.47 | -0.72 | 0.0625 | 0.438 | 1.000 | 2/2 |
| H1-other | V1 vs V0, M5 | lull_w1_h | 6 | 0.66 | -1.00 | 0.0312 | 0.312 | 0.906 | 2/2 |
| I5 | V1 vs V0, I5 | psd_<2h | 6 | 0.47 | -1.00 | 0.0312 | 0.094 | 0.906 | 2/2 |
| I5 | V1 vs V0, I5 | psd_2-6h | 6 | 0.90 | -0.61 | 0.1562 | 0.156 | 1.000 | 2/2 |
| I5 | V1 vs V0, I5 | seam_ratio | 6 | 0.69 | -1.00 | 0.0312 | 0.094 | 0.906 | 2/2 |
| H2 | rf13 vs r=29 | psd_2-6h | 9 | 1.07 | +0.23 | 0.2031 | 1.000 | 1.000 | 1/3 |
| H2 | rf13 vs r=29 | psd_6-12h | 9 | 1.42 | +0.53 | 0.0977 | 0.977 | 1.000 | 1/3 |
| H2 | rf13 vs r=29 | psd_12-24h | 9 | 1.40 | +0.33 | 0.3594 | 1.000 | 1.000 | 1/3 |
| H2 | rf13 vs r=29 | psd_24-48h | 9 | 1.09 | +0.14 | 0.4258 | 1.000 | 1.000 | 0/3 |
| H2 | rf13 vs r=29 | lull_w1_h | 9 | 0.96 | -0.01 | 1.0000 | 1.000 | 1.000 | 1/3 |
| H2 | rf61 vs r=29 | psd_2-6h | 9 | 1.02 | -0.06 | 0.9102 | 1.000 | 1.000 | 2/3 |
| H2 | rf61 vs r=29 | psd_6-12h | 9 | 0.96 | +0.11 | 1.0000 | 1.000 | 1.000 | 1/3 |
| H2 | rf61 vs r=29 | psd_12-24h | 9 | 1.10 | +0.26 | 0.2500 | 1.000 | 1.000 | 1/3 |
| H2 | rf61 vs r=29 | psd_24-48h | 9 | 0.97 | -0.01 | 0.9102 | 1.000 | 1.000 | 1/3 |
| H2 | rf61 vs r=29 | lull_w1_h | 9 | 1.09 | +0.14 | 0.3594 | 1.000 | 1.000 | 0/3 |
| Exp2.5 | V14 vs V0 | seam_ratio | 9 | 0.21 | -1.00 | 0.0039 | 0.039 | 0.168 | 3/3 |
| Exp2.5 | V14 vs V0 | psd_2-6h | 9 | 1.04 | +0.26 | 0.7344 | 1.000 | 1.000 | 2/3 |
| Exp2.5 | V14 vs V0 | psd_>48h | 9 | 9.32 | +1.00 | 0.0039 | 0.039 | 0.168 | 0/3 |
| Exp2.5 | V14 vs V0 | acf_err_48h | 9 | 10.24 | +1.00 | 0.0039 | 0.039 | 0.168 | 0/3 |
| Exp2.5 | V14 vs V0 | lull_w1_h | 9 | 0.98 | +0.01 | 0.8203 | 1.000 | 1.000 | 1/3 |
| Exp2.5 | V14 vs V1 | seam_ratio | 9 | 0.45 | -0.95 | 0.0039 | 0.039 | 0.168 | 3/3 |
| Exp2.5 | V14 vs V1 | psd_2-6h | 9 | 1.89 | +0.70 | 0.0039 | 0.039 | 0.168 | 0/3 |
| Exp2.5 | V14 vs V1 | psd_>48h | 9 | 8.03 | +1.00 | 0.0039 | 0.039 | 0.168 | 0/3 |
| Exp2.5 | V14 vs V1 | acf_err_48h | 9 | 10.65 | +1.00 | 0.0039 | 0.039 | 0.168 | 0/3 |
| Exp2.5 | V14 vs V1 | lull_w1_h | 9 | 1.40 | +0.46 | 0.0195 | 0.059 | 0.586 | 0/3 |
| Exp2.5-layout | V14 vs V9 (code V12) | seam_ratio | 9 | 0.76 | -0.80 | 0.0078 | 0.039 | 0.250 | 3/3 |
| Exp2.5-layout | V14 vs V9 (code V12) | psd_2-6h | 9 | 1.51 | +0.48 | 0.0078 | 0.039 | 0.250 | 0/3 |
| Exp2.5-layout | V14 vs V9 (code V12) | psd_>48h | 9 | 0.77 | -0.06 | 0.8203 | 0.820 | 1.000 | 1/3 |
| Exp2.5-layout | V14 vs V9 (code V12) | acf_err_48h | 9 | 1.34 | +0.21 | 0.1641 | 0.328 | 1.000 | 0/3 |
| Exp2.5-layout | V14 vs V9 (code V12) | lull_w1_h | 9 | 1.22 | +0.38 | 0.0977 | 0.293 | 1.000 | 1/3 |

## I5 with all seeds (check)

- psd_<2h: n=10, ratio 0.48, p=0.0020
- psd_2-6h: n=10, ratio 0.84, p=0.0137
- seam_ratio: n=10, ratio 0.69, p=0.0020
