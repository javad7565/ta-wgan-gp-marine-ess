# Phase 4: every model vs WGAN-SD (V1), H8, 8 sites, seeds 0-2

Pooled log-ratio test over (site, seed) pairs; ratio > 1 means the model has the larger (worse) error. Holm over the 45 tests of the table.

```
    model          metric  n   ratio  dominance      p  wins  sites  p_holm
       V0              w1 24  1.3554    -0.5000 0.0011     1      8  0.0208
       V0     acf_err_48h 24  0.9620     0.0833 0.3449     5      8  1.0000
       V0        psd_2-6h 24  2.1408    -0.5000 0.0179     2      8  0.2502
       V0        psd_>48h 24  0.9146     0.1667 0.4223     5      8  1.0000
       V0      ramp_w1_1h 24  2.7591    -0.7500 0.0000     1      8  0.0004
       V0       lull_w1_h 24  1.8061    -0.5000 0.0025     2      8  0.0453
       V0      seam_ratio 24  3.3986    -1.0000 0.0000     0      8  0.0000
       V0 variogram_score 24  1.0001    -0.1667 0.5838     3      8  1.0000
       V0      disc_score 24  1.1079    -0.0833 0.2405     3      8  1.0000
  B1_hist              w1 24  1.0330    -0.0833 0.6634     5      8  1.0000
  B1_hist     acf_err_48h 24  0.9635     0.0833 0.2405     5      8  1.0000
  B1_hist        psd_2-6h 24  0.7598     0.9167 0.0000     8      8  0.0001
  B1_hist        psd_>48h 24  1.0434    -0.0833 0.8115     3      8  1.0000
  B1_hist      ramp_w1_1h 24  0.8626     0.6667 0.0179     7      8  0.2502
  B1_hist       lull_w1_h 24  0.7288     0.5000 0.0004     6      8  0.0075
  B1_hist      seam_ratio 24  0.5700     0.7500 0.0000     7      8  0.0001
  B1_hist variogram_score 24  0.9996     0.4167 0.0150     6      8  0.2257
  B1_hist      disc_score 24  0.9267     0.0000 0.6431     4      8  1.0000
    B1_sb              w1 24  0.8917     0.2500 0.3165     5      8  1.0000
    B1_sb     acf_err_48h 24  5.8046    -1.0000 0.0000     0      8  0.0000
    B1_sb        psd_2-6h 24 10.3242    -1.0000 0.0000     0      8  0.0000
    B1_sb        psd_>48h 24  5.3000    -1.0000 0.0000     0      8  0.0000
    B1_sb      ramp_w1_1h 24  5.0799    -1.0000 0.0000     0      8  0.0000
    B1_sb       lull_w1_h 24  3.1089    -0.7500 0.0000     2      8  0.0003
    B1_sb      seam_ratio 24  0.5173     0.8333 0.0000     7      8  0.0000
    B1_sb variogram_score 24  1.0510    -1.0000 0.0000     0      8  0.0000
    B1_sb      disc_score 24  8.3818    -1.0000 0.0000     0      8  0.0000
B2_copula              w1 24  0.7642     0.2500 0.0526     4      8  0.5790
B2_copula     acf_err_48h 24  5.4493    -1.0000 0.0000     0      8  0.0000
B2_copula        psd_2-6h 24 16.8852    -1.0000 0.0000     0      8  0.0000
B2_copula        psd_>48h 24  1.7632    -0.5833 0.0003     2      8  0.0058
B2_copula      ramp_w1_1h 24 26.4389    -1.0000 0.0000     0      8  0.0000
B2_copula       lull_w1_h 24  6.0679    -1.0000 0.0000     0      8  0.0000
B2_copula      seam_ratio 24  0.5643     0.7500 0.0000     7      8  0.0000
B2_copula variogram_score 24  1.0269    -1.0000 0.0000     0      8  0.0000
B2_copula      disc_score 24 14.7249    -1.0000 0.0000     0      8  0.0000
    B3_ar              w1 24  1.2114    -0.0833 0.1875     4      8  1.0000
    B3_ar     acf_err_48h 24  2.3347    -0.3333 0.0028     3      8  0.0478
    B3_ar        psd_2-6h 24  3.8676    -0.7500 0.0001     1      8  0.0020
    B3_ar        psd_>48h 24  1.2636    -0.2500 0.0395     3      8  0.4738
    B3_ar      ramp_w1_1h 24  6.3709    -1.0000 0.0000     0      8  0.0000
    B3_ar       lull_w1_h 24  3.5886    -0.7500 0.0000     1      8  0.0001
    B3_ar      seam_ratio 24  0.5688     0.9167 0.0000     7      8  0.0000
    B3_ar variogram_score 24  1.0055    -1.0000 0.0000     0      8  0.0000
    B3_ar      disc_score 24  3.3395    -0.4167 0.0039     2      8  0.0624
```

Friedman over 8 sites on the mean rank over ['w1', 'acf_err_48h', 'psd_2-6h', 'psd_>48h', 'ramp_w1_1h', 'lull_w1_h', 'variogram_score']: p = 1.455e-06, Nemenyi CD = 2.67

V1           2.19
V0           2.69
B1_hist      1.25
B1_sb        5.19
B2_copula    5.62
B3_ar        4.06
