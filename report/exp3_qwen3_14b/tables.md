# Campaign 002 Evaluation Summary

All retrieval metrics are reported as percentages (0–100).

## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20 | Calls | Prompt Tok | Err%
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 25.9 / 19.5 | 44.1 / 36.3 | 51.2 / 38.6 | 40.4 | 31.4 | 45.7 | 5.62 | 11542 | 49.5%
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9 | 0.00 | 0 | 0.0%
full_sac_b6 | 28.2 / 20.4 | 39.9 / 33.2 | 61.8 / 48.4 | 43.3 | 34.0 | 47.5 | 5.45 | 14963 | 17.5%
llmcompiler_b6 | 21.0 / 15.0 | 39.4 / 33.5 | 59.4 / 45.8 | 40.0 | 31.4 | 43.0 | 4.95 | 10643 | 22.1%
react_accum_b6 | 23.7 / 16.5 | 39.2 / 32.3 | 59.0 / 45.1 | 40.6 | 31.3 | 45.0 | 5.41 | 13424 | 3.8%
react_b6 | 24.8 / 18.2 | 40.8 / 33.6 | 60.7 / 45.6 | 42.1 | 32.5 | 47.1 | 5.51 | 14485 | 4.4%
react_par_b6 | 24.8 / 17.6 | 34.4 / 29.3 | 55.4 / 41.4 | 38.2 | 29.4 | 42.8 | 3.51 | 7748 | 7.8%
rewoo_b1 | 22.3 / 16.8 | 46.5 / 41.1 | 35.0 / 25.9 | 34.6 | 28.0 | 38.6 | 1.00 | 1172 | 19.4%

## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 30.2 / 19.9 | 48.3 / 37.5 | 55.9 / 40.7 | 44.8 | 32.7 | 54.9
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9
full_sac_b6 | 33.0 / 21.5 | 43.5 / 34.0 | 73.9 / 55.5 | 50.2 | 37.0 | 61.2
llmcompiler_b6 | 24.9 / 15.8 | 44.3 / 35.1 | 71.7 / 51.1 | 47.0 | 34.0 | 56.7
react_accum_b6 | 26.4 / 16.8 | 41.8 / 32.5 | 69.4 / 49.6 | 45.9 | 33.0 | 56.1
react_b6 | 26.9 / 18.6 | 42.2 / 34.1 | 69.4 / 49.0 | 46.1 | 33.9 | 55.9
react_par_b6 | 28.1 / 18.2 | 38.6 / 30.7 | 65.9 / 44.3 | 44.2 | 31.1 | 56.1
rewoo_b1 | 24.2 / 17.0 | 49.4 / 42.3 | 41.1 / 28.3 | 38.2 | 29.2 | 45.9

## Table 1c: Macro Anytime nDCG@20 by LLM Calls
Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 17.7 | 21.6 | 22.3 | 30.4 | 40.4 | 44.8
fixed_b0 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3
full_sac_b6 | 20.1 | 25.8 | 25.4 | 30.5 | 43.3 | 50.2
llmcompiler_b6 | 19.6 | 22.7 | 25.1 | 29.0 | 40.0 | 47.0
react_accum_b6 | 28.9 | 25.2 | 27.5 | 32.6 | 40.6 | 45.9
react_b6 | 29.5 | 25.2 | 28.8 | 33.9 | 42.1 | 46.1
react_par_b6 | 21.0 | 20.9 | 22.1 | 25.6 | 38.2 | 44.2
rewoo_b1 | 34.6 | 34.6 | 34.6 | 34.6 | 34.6 | 38.2

## Paired Significance Tests (full_sac_b6 minus baseline, percentage points)
Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p
--- | --- | --- | --- | --- | --- | ---
full_sac_b6 - dag_sac_b6 | stark_prime | 280 | +2.3 [-2.5, +7.1] | 0.3459 | +0.9 [-3.7, +5.4] | 0.6859
full_sac_b6 - dag_sac_b6 | stark_mag | 266 | -4.1 [-10.2, +2.0] | 0.1817 | -3.1 [-8.9, +2.7] | 0.2955
full_sac_b6 - dag_sac_b6 | multihop_rag | 300 | +10.6 [+5.7, +15.3] | 9.999e-05 | +9.9 [+5.6, +14.2] | 0.0002
full_sac_b6 - dag_sac_b6 | overall | 846 | +3.2 [+0.2, +6.2] | 0.0355 | +2.8 [-0.0, +5.6] | 0.0468
full_sac_b6 - fixed_b0 | stark_prime | 280 | -2.2 [-7.0, +2.5] | 0.3679 | -0.5 [-4.8, +3.9] | 0.8229
full_sac_b6 - fixed_b0 | stark_mag | 266 | -5.4 [-10.7, -0.3] | 0.0446 | -1.6 [-6.8, +3.4] | 0.5337
full_sac_b6 - fixed_b0 | multihop_rag | 300 | -13.3 [-16.4, -10.3] | 9.999e-05 | -5.0 [-8.1, -1.8] | 0.0021
full_sac_b6 - fixed_b0 | overall | 846 | -7.1 [-9.7, -4.6] | 9.999e-05 | -2.4 [-4.9, +0.0] | 0.05079
full_sac_b6 - llmcompiler_b6 | stark_prime | 280 | +7.2 [+2.3, +12.2] | 0.0047 | +5.4 [+1.0, +9.9] | 0.0186
full_sac_b6 - llmcompiler_b6 | stark_mag | 266 | +0.5 [-5.5, +6.4] | 0.8715 | -0.3 [-5.9, +5.2] | 0.9245
full_sac_b6 - llmcompiler_b6 | multihop_rag | 300 | +2.4 [-1.2, +5.9] | 0.19 | +2.7 [-0.7, +6.0] | 0.1267
full_sac_b6 - llmcompiler_b6 | overall | 846 | +3.4 [+0.5, +6.2] | 0.0151 | +2.6 [+0.0, +5.2] | 0.0429
full_sac_b6 - react_accum_b6 | stark_prime | 280 | +4.6 [-0.2, +9.5] | 0.06399 | +3.9 [-0.4, +8.4] | 0.08829
full_sac_b6 - react_accum_b6 | stark_mag | 266 | +0.7 [-5.0, +6.3] | 0.8186 | +0.9 [-4.8, +6.4] | 0.7518
full_sac_b6 - react_accum_b6 | multihop_rag | 300 | +2.8 [-0.8, +6.4] | 0.132 | +3.3 [-0.2, +6.8] | 0.06969
full_sac_b6 - react_accum_b6 | overall | 846 | +2.7 [-0.1, +5.4] | 0.05 | +2.8 [+0.1, +5.4] | 0.0387
full_sac_b6 - react_b6 | stark_prime | 280 | +3.5 [-1.1, +8.1] | 0.1336 | +2.2 [-2.1, +6.6] | 0.3056
full_sac_b6 - react_b6 | stark_mag | 266 | -0.9 [-6.7, +4.9] | 0.753 | -0.4 [-6.1, +5.1] | 0.8818
full_sac_b6 - react_b6 | multihop_rag | 300 | +1.1 [-2.4, +4.7] | 0.54 | +2.8 [-0.6, +6.2] | 0.1159
full_sac_b6 - react_b6 | overall | 846 | +1.3 [-1.5, +4.0] | 0.3569 | +1.6 [-1.0, +4.2] | 0.2206
full_sac_b6 - react_par_b6 | stark_prime | 280 | +3.4 [-1.8, +8.8] | 0.2053 | +2.8 [-2.0, +7.7] | 0.2687
full_sac_b6 - react_par_b6 | stark_mag | 266 | +5.5 [-0.4, +11.4] | 0.07629 | +3.9 [-1.8, +9.6] | 0.1848
full_sac_b6 - react_par_b6 | multihop_rag | 300 | +6.4 [+2.5, +10.2] | 0.0008999 | +7.0 [+3.4, +10.6] | 0.0004
full_sac_b6 - react_par_b6 | overall | 846 | +5.1 [+2.1, +8.1] | 0.0005 | +4.6 [+1.8, +7.4] | 0.0007999
full_sac_b6 - rewoo_b1 | stark_prime | 280 | +5.9 [+1.0, +10.8] | 0.0192 | +3.6 [-0.8, +8.0] | 0.109
full_sac_b6 - rewoo_b1 | stark_mag | 266 | -6.6 [-13.8, +0.2] | 0.06799 | -7.9 [-14.9, -1.3] | 0.0247
full_sac_b6 - rewoo_b1 | multihop_rag | 300 | +26.8 [+21.8, +31.5] | 9.999e-05 | +22.5 [+18.1, +26.8] | 9.999e-05
full_sac_b6 - rewoo_b1 | overall | 846 | +9.4 [+5.9, +12.7] | 9.999e-05 | +6.7 [+3.5, +9.8] | 9.999e-05
