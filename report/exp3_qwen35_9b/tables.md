# Campaign 002 Evaluation Summary

All retrieval metrics are reported as percentages (0–100).

## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20 | Calls | Prompt Tok | Err%
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 30.7 / 23.9 | 43.6 / 38.1 | 71.7 / 52.5 | 48.7 | 38.1 | 55.2 | 5.75 | 15273 | 63.9%
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9 | 0.00 | 0 | 0.0%
full_sac_b6 | 30.1 / 23.6 | 43.3 / 38.3 | 68.5 / 54.5 | 47.3 | 38.8 | 51.4 | 5.11 | 20458 | 42.7%
llmcompiler_b6 | 28.2 / 19.2 | 36.2 / 30.4 | 65.2 / 46.7 | 43.2 | 32.1 | 50.2 | 5.75 | 16473 | 65.0%
react_accum_b6 | 31.9 / 24.6 | 45.5 / 38.4 | 66.0 / 47.6 | 47.8 | 36.8 | 54.6 | 5.83 | 17149 | 4.3%
react_b6 | 30.3 / 20.6 | 45.1 / 37.6 | 68.3 / 50.2 | 47.9 | 36.1 | 55.9 | 5.85 | 17737 | 5.1%
react_par_b6 | 31.6 / 24.1 | 46.4 / 39.7 | 66.7 / 47.9 | 48.2 | 37.2 | 55.2 | 5.37 | 16337 | 21.4%
rewoo_b1 | 26.3 / 19.8 | 35.7 / 29.1 | 64.4 / 48.2 | 42.2 | 32.3 | 47.6 | 1.00 | 1210 | 13.0%

## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 34.5 / 24.6 | 46.8 / 38.9 | 76.9 / 54.4 | 52.7 | 39.3 | 63.8
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9
full_sac_b6 | 35.3 / 24.9 | 46.8 / 38.8 | 78.4 / 58.9 | 53.5 | 40.8 | 64.0
llmcompiler_b6 | 31.6 / 19.8 | 39.2 / 30.9 | 72.3 / 49.1 | 47.7 | 33.2 | 60.2
react_accum_b6 | 33.6 / 25.1 | 47.7 / 39.2 | 69.4 / 48.4 | 50.3 | 37.5 | 60.3
react_b6 | 31.1 / 20.7 | 46.6 / 37.8 | 71.0 / 51.4 | 49.6 | 36.6 | 59.4
react_par_b6 | 32.7 / 24.1 | 47.8 / 40.4 | 71.8 / 49.2 | 50.8 | 37.9 | 61.0
rewoo_b1 | 28.3 / 20.0 | 39.6 / 30.2 | 70.8 / 50.2 | 46.2 | 33.5 | 56.3

## Table 1c: Macro Anytime nDCG@20 by LLM Calls
Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 32.5 | 35.7 | 37.8 | 41.7 | 48.7 | 52.7
fixed_b0 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3
full_sac_b6 | 32.7 | 38.5 | 41.2 | 42.5 | 47.3 | 53.5
llmcompiler_b6 | 31.9 | 32.6 | 33.8 | 36.7 | 43.2 | 47.7
react_accum_b6 | 34.2 | 35.6 | 34.0 | 41.2 | 47.8 | 50.3
react_b6 | 34.4 | 36.1 | 36.3 | 42.4 | 47.9 | 49.6
react_par_b6 | 28.6 | 35.5 | 35.5 | 42.4 | 48.2 | 50.8
rewoo_b1 | 42.2 | 42.2 | 42.2 | 42.2 | 42.2 | 46.2

## Paired Significance Tests (full_sac_b6 minus baseline, percentage points)
Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p
--- | --- | --- | --- | --- | --- | ---
full_sac_b6 - dag_sac_b6 | stark_prime | 280 | -0.6 [-5.8, +4.6] | 0.8056 | -0.3 [-5.4, +5.0] | 0.9196
full_sac_b6 - dag_sac_b6 | stark_mag | 266 | -0.3 [-6.0, +5.3] | 0.9184 | +0.2 [-5.3, +5.8] | 0.9315
full_sac_b6 - dag_sac_b6 | multihop_rag | 300 | -3.2 [-6.2, -0.2] | 0.0319 | +2.0 [-0.8, +5.0] | 0.1797
full_sac_b6 - dag_sac_b6 | overall | 846 | -1.5 [-4.1, +1.2] | 0.2875 | +0.7 [-1.9, +3.4] | 0.5934
full_sac_b6 - fixed_b0 | stark_prime | 280 | -0.3 [-5.3, +4.6] | 0.8905 | +2.7 [-2.1, +7.6] | 0.2678
full_sac_b6 - fixed_b0 | stark_mag | 266 | -1.9 [-7.7, +3.7] | 0.5088 | +3.5 [-2.3, +9.2] | 0.2318
full_sac_b6 - fixed_b0 | multihop_rag | 300 | -6.7 [-9.4, -4.0] | 9.999e-05 | +1.1 [-1.8, +4.1] | 0.4891
full_sac_b6 - fixed_b0 | overall | 846 | -3.1 [-5.7, -0.4] | 0.0196 | +2.4 [-0.2, +5.1] | 0.07629
full_sac_b6 - llmcompiler_b6 | stark_prime | 280 | +1.8 [-3.5, +7.3] | 0.4874 | +4.4 [-0.4, +9.4] | 0.07169
full_sac_b6 - llmcompiler_b6 | stark_mag | 266 | +7.1 [+1.2, +13.0] | 0.0195 | +7.9 [+2.3, +13.7] | 0.008199
full_sac_b6 - llmcompiler_b6 | multihop_rag | 300 | +3.3 [+0.1, +6.4] | 0.0412 | +7.8 [+4.7, +10.9] | 9.999e-05
full_sac_b6 - llmcompiler_b6 | overall | 846 | +4.0 [+1.3, +6.8] | 0.0049 | +6.7 [+4.1, +9.4] | 9.999e-05
full_sac_b6 - react_accum_b6 | stark_prime | 280 | -1.9 [-7.1, +3.4] | 0.4891 | -0.9 [-6.1, +4.2] | 0.731
full_sac_b6 - react_accum_b6 | stark_mag | 266 | -2.2 [-8.0, +3.5] | 0.4632 | -0.1 [-5.8, +5.6] | 0.9761
full_sac_b6 - react_accum_b6 | multihop_rag | 300 | +2.5 [-0.7, +5.8] | 0.1309 | +6.9 [+3.9, +10.1] | 9.999e-05
full_sac_b6 - react_accum_b6 | overall | 846 | -0.4 [-3.3, +2.4] | 0.7667 | +2.1 [-0.6, +4.9] | 0.1295
full_sac_b6 - react_b6 | stark_prime | 280 | -0.2 [-4.9, +4.5] | 0.9256 | +3.0 [-1.7, +7.9] | 0.2187
full_sac_b6 - react_b6 | stark_mag | 266 | -1.8 [-7.5, +3.7] | 0.5282 | +0.7 [-4.9, +6.2] | 0.7956
full_sac_b6 - react_b6 | multihop_rag | 300 | +0.1 [-3.0, +3.3] | 0.9339 | +4.3 [+1.3, +7.4] | 0.007199
full_sac_b6 - react_b6 | overall | 846 | -0.6 [-3.2, +1.9] | 0.65 | +2.8 [+0.1, +5.4] | 0.033
full_sac_b6 - react_par_b6 | stark_prime | 280 | -1.5 [-6.3, +3.2] | 0.53 | -0.5 [-5.5, +4.4] | 0.8444
full_sac_b6 - react_par_b6 | stark_mag | 266 | -3.1 [-8.8, +2.6] | 0.2955 | -1.4 [-7.1, +4.0] | 0.6118
full_sac_b6 - react_par_b6 | multihop_rag | 300 | +1.8 [-1.4, +5.0] | 0.2695 | +6.6 [+3.5, +9.8] | 9.999e-05
full_sac_b6 - react_par_b6 | overall | 846 | -0.8 [-3.5, +1.8] | 0.5344 | +1.7 [-1.0, +4.4] | 0.1953
full_sac_b6 - rewoo_b1 | stark_prime | 280 | +3.8 [-1.1, +8.6] | 0.1304 | +3.9 [-0.8, +8.5] | 0.1081
full_sac_b6 - rewoo_b1 | stark_mag | 266 | +7.6 [+1.4, +13.8] | 0.0162 | +9.2 [+3.0, +15.3] | 0.0028
full_sac_b6 - rewoo_b1 | multihop_rag | 300 | +4.0 [+0.4, +7.5] | 0.0286 | +6.3 [+3.0, +9.7] | 0.0004
full_sac_b6 - rewoo_b1 | overall | 846 | +5.1 [+2.2, +7.9] | 0.0004 | +6.4 [+3.7, +9.2] | 9.999e-05
