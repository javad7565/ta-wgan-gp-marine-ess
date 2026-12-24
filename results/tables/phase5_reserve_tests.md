# Reserve and firming-storage errors (Phase 5)

Exploratory tests added on 2026-12-22 (not in the analysis plan, no Holm correction). Wilcoxon signed-rank on the
difference of absolute relative errors, paired over (site, seed), n = 24.

| model | ref | decision | median diff (pp) | p | sites lower |
|---|---|---|---|---|---|
| WGAN-SD (V1) | F-WGAN (V0) | R1 | -6.72 | 0.0039 | 6/8 |
| WGAN-SD (V1) | F-WGAN (V0) | R3 | -1.11 | 0.0150 | 5/8 |
| WGAN-SD (V1) | F-WGAN (V0) | Ereq95 | +0.91 | 0.0315 | 1/8 |
| TCN (V2) | F-WGAN (V0) | R1 | -4.53 | 0.0604 | 6/8 |
| TCN (V2) | F-WGAN (V0) | R3 | -0.76 | 0.1688 | 5/8 |
| TCN (V2) | F-WGAN (V0) | Ereq95 | -0.51 | 0.3596 | 5/8 |
| History (B1a) | F-WGAN (V0) | R1 | -4.55 | 0.0269 | 6/8 |
| History (B1a) | F-WGAN (V0) | R3 | -0.99 | 0.0395 | 6/8 |
| History (B1a) | F-WGAN (V0) | Ereq95 | -0.54 | 0.1780 | 4/8 |
| WGAN-SD (V1) | History (B1a) | R1 | -0.90 | 0.5271 | 5/8 |
| WGAN-SD (V1) | History (B1a) | R3 | -0.22 | 0.4389 | 5/8 |
| WGAN-SD (V1) | History (B1a) | Ereq95 | +0.98 | 0.0194 | 1/8 |

Median over sites of the per-site mean absolute error (%):

| model | R1 | R3 | Ereq95 |
|---|---|---|---|
| F-WGAN (V0) | 9.1 | 3.6 | 5.0 |
| WGAN-SD (V1) | 5.0 | 3.1 | 6.5 |
| TCN (V2) | 8.7 | 3.9 | 4.0 |
| History (B1a) | 4.6 | 3.5 | 5.2 |

Signed error of R1 by site (%, mean over seeds; negative = too small):

| site | F-WGAN (V0) | WGAN-SD (V1) | TCN (V2) | History (B1a) |
|---|---|---|---|---|
| S1 | +16.8 | +3.3 | -0.4 | +0.9 |
| S2 | +24.4 | +9.3 | +8.9 | +4.6 |
| S3 | +10.9 | -3.3 | -8.7 | -4.5 |
| S4 | +7.4 | -0.6 | -4.0 | -3.0 |
| S5 | -5.1 | -9.4 | -11.2 | -12.2 |
| S6 | -1.5 | -7.3 | -8.7 | -9.3 |
| S7 | +4.6 | -3.8 | -3.4 | -3.0 |
| S8 | +16.6 | +6.2 | +8.7 | +8.6 |

Signed error of R3 by site (%, mean over seeds; negative = too small):

| site | F-WGAN (V0) | WGAN-SD (V1) | TCN (V2) | History (B1a) |
|---|---|---|---|---|
| S1 | +2.1 | +2.5 | +0.8 | +4.5 |
| S2 | +4.3 | +4.0 | +3.7 | +1.9 |
| S3 | -1.0 | -5.0 | -4.2 | -2.5 |
| S4 | -9.0 | -5.3 | -6.2 | -6.3 |
| S5 | -7.3 | -2.9 | -5.0 | -5.3 |
| S6 | -5.4 | -3.4 | -5.0 | -5.0 |
| S7 | -2.7 | +1.8 | +1.8 | +1.5 |
| S8 | +3.0 | +0.8 | +2.8 | +1.8 |

Signed error of Ereq95 by site (%, mean over seeds; negative = too small):

| site | F-WGAN (V0) | WGAN-SD (V1) | TCN (V2) | History (B1a) |
|---|---|---|---|---|
| S1 | -10.9 | -11.1 | -11.4 | -7.8 |
| S2 | -5.8 | -7.0 | -4.7 | -5.6 |
| S3 | -3.3 | -2.7 | -2.2 | -2.5 |
| S4 | -7.8 | -8.8 | -5.5 | -7.0 |
| S5 | -0.1 | -1.4 | -3.3 | -4.8 |
| S6 | +2.7 | +3.8 | +1.0 | +4.4 |
| S7 | -3.0 | -6.0 | -3.3 | +1.1 |
| S8 | -11.4 | -12.8 | -13.7 | -12.8 |
