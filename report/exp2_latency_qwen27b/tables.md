# Campaign 002 Evaluation Summary

All retrieval metrics are reported as percentages (0–100).

## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | Macro nDCG@20 | Macro R-Prec | Macro R@20 | Calls | Prompt Tok | Err%
--- | --- | --- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 44.4 / 35.2 | 57.7 / 51.4 | 51.0 | 43.3 | 58.9 | 5.56 | 14946 | 17.0%
fixed_b0 | 31.4 / 21.3 | 41.5 / 32.9 | 36.4 | 27.1 | 49.9 | 0.00 | 0 | 0.0%
full_sac_b6 | 51.8 / 42.0 | 66.4 / 58.7 | 59.1 | 50.4 | 66.5 | 4.62 | 18448 | 23.0%
ircot_b6 | 34.3 / 24.5 | 41.0 / 33.5 | 37.7 | 29.0 | 48.5 | 5.75 | 11806 | 3.0%
llmcompiler_b6 | 32.2 / 26.4 | 53.0 / 47.5 | 42.6 | 36.9 | 45.2 | 5.70 | 14979 | 59.0%
react_accum_b6 | 37.4 / 23.8 | 52.2 / 44.6 | 44.8 | 34.2 | 51.1 | 5.78 | 16230 | 0.0%
react_b6 | 38.4 / 27.1 | 58.3 / 50.9 | 48.3 | 39.0 | 53.0 | 5.78 | 16586 | 0.0%
react_par_b6 | 35.0 / 27.2 | 56.4 / 51.5 | 45.7 | 39.3 | 50.0 | 5.53 | 16722 | 1.0%
rewoo_b1 | 31.6 / 22.3 | 63.5 / 56.2 | 47.5 | 39.2 | 52.5 | 1.00 | 1218 | 0.0%

## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | Macro nDCG@20 | Macro R-Prec | Macro R@20
--- | --- | --- | --- | --- | ---
dag_sac_b6 | 48.4 / 35.2 | 62.2 / 52.5 | 55.3 | 43.8 | 69.4
fixed_b0 | 31.4 / 21.3 | 41.5 / 32.9 | 36.4 | 27.1 | 49.9
full_sac_b6 | 56.5 / 42.8 | 70.3 / 60.4 | 63.4 | 51.6 | 75.6
ircot_b6 | 34.3 / 24.5 | 41.0 / 33.5 | 37.7 | 29.0 | 48.5
llmcompiler_b6 | 33.1 / 26.4 | 55.6 / 48.0 | 44.4 | 37.2 | 49.1
react_accum_b6 | 39.4 / 23.8 | 56.3 / 45.4 | 47.9 | 34.6 | 58.0
react_b6 | 40.4 / 27.1 | 62.4 / 51.5 | 51.4 | 39.3 | 61.6
react_par_b6 | 39.7 / 29.2 | 60.3 / 53.0 | 50.0 | 41.1 | 58.6
rewoo_b1 | 33.1 / 22.3 | 67.3 / 57.7 | 50.2 | 40.0 | 58.1

## Table 1c: Macro Anytime nDCG@20 by LLM Calls
Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 29.7 | 37.6 | 39.0 | 46.6 | 51.0 | 55.3
fixed_b0 | 36.4 | 36.4 | 36.4 | 36.4 | 36.4 | 36.4
full_sac_b6 | 46.2 | 52.8 | 54.3 | 58.8 | 59.1 | 63.4
ircot_b6 | 17.1 | 23.8 | 25.8 | 27.9 | 37.7 | 37.7
llmcompiler_b6 | 16.3 | 21.2 | 27.3 | 36.4 | 42.6 | 44.4
react_accum_b6 | 17.2 | 22.7 | 28.0 | 42.9 | 44.8 | 47.9
react_b6 | 16.6 | 21.6 | 24.0 | 40.8 | 48.3 | 51.4
react_par_b6 | 19.9 | 23.9 | 27.1 | 42.3 | 45.7 | 50.0
rewoo_b1 | 47.5 | 47.5 | 47.5 | 47.5 | 47.5 | 50.2

## Paired Significance Tests (full_sac_b6 minus baseline, percentage points)
Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p
--- | --- | --- | --- | --- | --- | ---
full_sac_b6 - dag_sac_b6 | stark_prime | 50 | +7.4 [-5.4, +20.7] | 0.2885 | +6.7 [-5.8, +19.8] | 0.3324
full_sac_b6 - dag_sac_b6 | stark_mag | 50 | +8.7 [-0.3, +17.7] | 0.06729 | +7.4 [-1.5, +15.9] | 0.108
full_sac_b6 - dag_sac_b6 | overall | 100 | +8.1 [-0.0, +16.1] | 0.05549 | +7.1 [-0.8, +15.0] | 0.08739
full_sac_b6 - fixed_b0 | stark_prime | 50 | +20.4 [+7.5, +33.2] | 0.003 | +20.7 [+7.7, +34.0] | 0.0036
full_sac_b6 - fixed_b0 | stark_mag | 50 | +25.0 [+11.1, +38.4] | 0.0017 | +25.9 [+11.1, +40.0] | 0.0018
full_sac_b6 - fixed_b0 | overall | 100 | +22.7 [+13.1, +32.2] | 9.999e-05 | +23.3 [+13.6, +33.1] | 9.999e-05
full_sac_b6 - ircot_b6 | stark_prime | 50 | +17.5 [+3.6, +31.0] | 0.0151 | +17.5 [+3.3, +31.4] | 0.0188
full_sac_b6 - ircot_b6 | stark_mag | 50 | +25.4 [+11.3, +39.1] | 0.0015 | +25.2 [+10.5, +39.4] | 0.0019
full_sac_b6 - ircot_b6 | overall | 100 | +21.4 [+11.5, +31.3] | 0.0002 | +21.4 [+11.1, +31.4] | 0.0003
full_sac_b6 - llmcompiler_b6 | stark_prime | 50 | +19.6 [+6.6, +32.8] | 0.005099 | +15.6 [+2.0, +29.6] | 0.0357
full_sac_b6 - llmcompiler_b6 | stark_mag | 50 | +13.4 [+0.3, +26.3] | 0.05649 | +11.3 [-1.4, +23.7] | 0.1015
full_sac_b6 - llmcompiler_b6 | overall | 100 | +16.5 [+6.8, +25.8] | 0.0006999 | +13.4 [+3.6, +22.9] | 0.007699
full_sac_b6 - react_accum_b6 | stark_prime | 50 | +14.3 [+2.3, +27.3] | 0.0278 | +18.2 [+5.9, +31.4] | 0.006999
full_sac_b6 - react_accum_b6 | stark_mag | 50 | +14.2 [+1.4, +27.1] | 0.039 | +14.2 [+2.3, +26.3] | 0.0262
full_sac_b6 - react_accum_b6 | overall | 100 | +14.3 [+5.3, +23.3] | 0.0034 | +16.2 [+7.6, +25.0] | 0.0004
full_sac_b6 - react_b6 | stark_prime | 50 | +13.3 [+0.0, +27.2] | 0.06349 | +14.9 [+1.1, +29.0] | 0.0468
full_sac_b6 - react_b6 | stark_mag | 50 | +8.2 [-4.1, +20.8] | 0.211 | +7.9 [-5.3, +21.0] | 0.252
full_sac_b6 - react_b6 | overall | 100 | +10.8 [+1.4, +20.0] | 0.0274 | +11.4 [+1.6, +21.0] | 0.0265
full_sac_b6 - react_par_b6 | stark_prime | 50 | +16.7 [+4.3, +29.3] | 0.011 | +14.8 [+2.1, +27.9] | 0.0333
full_sac_b6 - react_par_b6 | stark_mag | 50 | +10.1 [-2.2, +22.3] | 0.1257 | +7.2 [-5.9, +20.5] | 0.3001
full_sac_b6 - react_par_b6 | overall | 100 | +13.4 [+4.5, +22.2] | 0.0049 | +11.0 [+1.5, +20.3] | 0.0247
full_sac_b6 - rewoo_b1 | stark_prime | 50 | +20.2 [+4.8, +35.8] | 0.0132 | +19.7 [+4.2, +35.5] | 0.0184
full_sac_b6 - rewoo_b1 | stark_mag | 50 | +3.0 [-10.6, +16.5] | 0.6715 | +2.6 [-10.5, +15.8] | 0.7101
full_sac_b6 - rewoo_b1 | overall | 100 | +11.6 [+0.8, +22.1] | 0.0358 | +11.1 [+0.4, +21.6] | 0.046
