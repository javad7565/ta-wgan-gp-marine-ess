# Phase 5 tests

Runs: {'B1_hist': 24, 'B1_sb': 24, 'B2_copula': 24, 'B3_ar': 24, 'V0': 24, 'V1': 24, 'V10': 24, 'V11': 24, 'V12': 24, 'V13': 24, 'V2': 24, 'V5': 24, 'V7': 24, 'V8': 24, 'V9': 24}

Per-run regret = mean over 9 operating cases (3 loads x 3 penetrations). Paired over (site, seed); Wilcoxon on the difference (log-ratios are undefined because many regrets are 0).

| model | ref | n | median diff (pp) | p | sites lower |
|---|---|---|---|---|---|
| V1 | V0 | 24 | -0.069 | 0.0001755 | 7/8 |
| B1_hist | V1 | 24 | +0.009 | 0.1676 | 2/8 |
| B1_hist | V0 | 24 | -0.061 | 0.008905 | 7/8 |
| V1 | B3_ar | 24 | -0.335 | 5.126e-06 | 7/8 |
| V1 | B1_sb | 24 | -0.663 | 1.192e-07 | 8/8 |
| V1 | B2_copula | 24 | -2.550 | 1.192e-07 | 8/8 |

Share of (run, case) with regret > 0: 0.456

Regret by model (all cases, median over sites of seed means, %):

```
model
V1           0.062
B1_hist      0.070
V9           0.072
V2           0.072
V10          0.083
V6           0.086
V7           0.108
V5           0.109
V3           0.139
V4           0.146
V0           0.152
V8           0.176
B3_ar        0.401
B1_sb        0.622
B2_copula    2.617
```

| metric | rho all [95 % CI] | rho GAN only |
|---|---|---|
| ramp_w1_1h | 0.752 [0.640, 0.842] | 0.544 [0.309, 0.726] |
| lull_w1_h | 0.682 [0.517, 0.794] | 0.450 [0.157, 0.659] |
| psd_2-6h | 0.619 [0.532, 0.709] | 0.261 [0.093, 0.431] |
| surplus_w1_h | 0.479 [0.336, 0.619] | 0.004 [-0.271, 0.247] |
| variogram_score | 0.390 [0.333, 0.444] | -0.012 [-0.060, 0.036] |
| acf_err_48h | 0.317 [0.218, 0.414] | -0.045 [-0.153, 0.065] |
| energy_score | 0.231 [0.085, 0.364] | -0.096 [-0.239, 0.045] |
| psd_>48h | 0.182 [-0.012, 0.372] | -0.091 [-0.239, 0.059] |
| w1 | -0.128 [-0.290, 0.032] | 0.159 [-0.055, 0.355] |
| cf_err | -0.041 [-0.158, 0.088] | -0.041 [-0.160, 0.089] |
| coverage | -0.623 [-0.723, -0.508] | -0.333 [-0.483, -0.178] |
