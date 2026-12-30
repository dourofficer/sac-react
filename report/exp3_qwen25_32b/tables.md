# Campaign 002 Evaluation Summary

All retrieval metrics are reported as percentages (0–100).

## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20 | Calls | Prompt Tok | Err%
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 28.8 / 22.8 | 36.2 / 29.8 | 69.9 / 54.9 | 44.9 | 35.8 | 49.6 | 4.87 | 10271 | 18.6%
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9 | 0.00 | 0 | 0.0%
full_sac_b6 | 34.0 / 25.9 | 36.7 / 28.7 | 68.4 / 53.5 | 46.3 | 36.0 | 51.9 | 3.33 | 8710 | 6.2%
llmcompiler_b6 | 32.1 / 24.0 | 48.2 / 40.7 | 64.9 / 50.7 | 48.4 | 38.5 | 53.4 | 3.01 | 6265 | 4.7%
react_accum_b6 | 24.2 / 16.1 | 37.7 / 30.5 | 62.9 / 48.2 | 41.6 | 31.6 | 47.0 | 5.84 | 16039 | 3.9%
react_b6 | 24.6 / 17.7 | 41.2 / 35.5 | 62.9 / 48.8 | 42.9 | 34.0 | 46.9 | 5.85 | 16266 | 3.4%
react_par_b6 | 21.5 / 15.4 | 38.4 / 31.5 | 49.9 / 38.7 | 36.6 | 28.6 | 40.2 | 4.62 | 11319 | 11.2%
rewoo_b1 | 24.1 / 17.9 | 36.6 / 31.3 | 64.0 / 52.1 | 41.6 | 33.8 | 45.6 | 1.00 | 1168 | 1.6%

## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 33.8 / 23.6 | 40.0 / 31.1 | 76.9 / 57.6 | 50.2 | 37.4 | 60.4
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9
full_sac_b6 | 38.1 / 26.3 | 41.0 / 30.1 | 77.2 / 57.9 | 52.1 | 38.1 | 63.5
llmcompiler_b6 | 36.7 / 24.6 | 50.1 / 41.7 | 74.7 / 54.6 | 53.8 | 40.3 | 64.6
react_accum_b6 | 26.7 / 16.5 | 40.1 / 31.9 | 71.9 / 51.9 | 46.2 | 33.4 | 56.1
react_b6 | 28.6 / 18.7 | 44.2 / 36.6 | 72.2 / 52.2 | 48.3 | 35.8 | 57.8
react_par_b6 | 25.9 / 16.0 | 42.4 / 32.9 | 58.7 / 42.1 | 42.3 | 30.3 | 52.5
rewoo_b1 | 27.1 / 18.0 | 38.5 / 31.8 | 72.7 / 54.7 | 46.1 | 34.8 | 55.3

## Table 1c: Macro Anytime nDCG@20 by LLM Calls
Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 26.5 | 26.3 | 27.8 | 31.3 | 44.9 | 50.2
fixed_b0 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3
full_sac_b6 | 27.4 | 33.9 | 35.8 | 39.0 | 46.3 | 52.1
llmcompiler_b6 | 27.7 | 28.1 | 28.1 | 33.3 | 48.4 | 53.8
react_accum_b6 | 29.3 | 23.4 | 27.8 | 33.3 | 41.6 | 46.2
react_b6 | 31.2 | 26.0 | 28.5 | 32.3 | 42.9 | 48.3
react_par_b6 | 24.1 | 25.1 | 26.9 | 33.4 | 36.6 | 42.3
rewoo_b1 | 41.6 | 41.6 | 41.6 | 41.6 | 41.6 | 46.1

## Paired Significance Tests (full_sac_b6 minus baseline, percentage points)
Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p
--- | --- | --- | --- | --- | --- | ---
full_sac_b6 - dag_sac_b6 | stark_prime | 280 | +5.2 [+0.2, +10.3] | 0.0425 | +3.2 [-1.3, +8.0] | 0.1847
full_sac_b6 - dag_sac_b6 | stark_mag | 266 | +0.5 [-4.1, +5.1] | 0.8484 | -1.0 [-5.5, +3.5] | 0.6586
full_sac_b6 - dag_sac_b6 | multihop_rag | 300 | -1.5 [-4.7, +1.7] | 0.3576 | -1.4 [-4.4, +1.4] | 0.3487
full_sac_b6 - dag_sac_b6 | overall | 846 | +1.3 [-1.1, +3.8] | 0.2876 | +0.2 [-2.1, +2.5] | 0.853
full_sac_b6 - fixed_b0 | stark_prime | 280 | +3.5 [-1.8, +8.8] | 0.2003 | +5.0 [+0.2, +10.0] | 0.05089
full_sac_b6 - fixed_b0 | stark_mag | 266 | -8.6 [-13.0, -4.3] | 0.0004 | -6.1 [-10.4, -1.9] | 0.006999
full_sac_b6 - fixed_b0 | multihop_rag | 300 | -6.7 [-9.7, -3.8] | 9.999e-05 | +0.1 [-3.2, +3.4] | 0.9876
full_sac_b6 - fixed_b0 | overall | 846 | -3.9 [-6.5, -1.4] | 0.0023 | -0.2 [-2.7, +2.3] | 0.8607
full_sac_b6 - llmcompiler_b6 | stark_prime | 280 | +1.8 [-3.4, +7.1] | 0.4891 | +1.9 [-3.0, +6.8] | 0.4519
full_sac_b6 - llmcompiler_b6 | stark_mag | 266 | -11.5 [-16.6, -6.4] | 9.999e-05 | -12.0 [-16.9, -7.1] | 9.999e-05
full_sac_b6 - llmcompiler_b6 | multihop_rag | 300 | +3.5 [+0.2, +6.7] | 0.0365 | +2.7 [-0.5, +5.9] | 0.1016
full_sac_b6 - llmcompiler_b6 | overall | 846 | -1.8 [-4.5, +0.9] | 0.1932 | -2.2 [-4.7, +0.4] | 0.09729
full_sac_b6 - react_accum_b6 | stark_prime | 280 | +9.7 [+4.8, +14.7] | 0.0004 | +9.9 [+5.3, +14.5] | 0.0002
full_sac_b6 - react_accum_b6 | stark_mag | 266 | -1.0 [-5.9, +4.0] | 0.7081 | -1.8 [-6.6, +3.1] | 0.4945
full_sac_b6 - react_accum_b6 | multihop_rag | 300 | +5.5 [+2.2, +8.7] | 0.0014 | +5.3 [+2.1, +8.4] | 0.0008999
full_sac_b6 - react_accum_b6 | overall | 846 | +4.8 [+2.2, +7.4] | 0.0008999 | +4.6 [+2.1, +7.1] | 0.0004
full_sac_b6 - react_b6 | stark_prime | 280 | +9.4 [+3.9, +15.0] | 0.0008999 | +8.2 [+2.9, +13.7] | 0.0024
full_sac_b6 - react_b6 | stark_mag | 266 | -4.5 [-9.5, +0.4] | 0.08109 | -6.8 [-11.5, -2.1] | 0.005699
full_sac_b6 - react_b6 | multihop_rag | 300 | +5.5 [+2.1, +8.8] | 0.0016 | +4.7 [+1.4, +7.8] | 0.005099
full_sac_b6 - react_b6 | overall | 846 | +3.6 [+0.9, +6.4] | 0.006999 | +2.3 [-0.4, +5.0] | 0.09029
full_sac_b6 - react_par_b6 | stark_prime | 280 | +12.5 [+7.5, +17.6] | 9.999e-05 | +10.5 [+5.6, +15.6] | 0.0002
full_sac_b6 - react_par_b6 | stark_mag | 266 | -1.7 [-6.6, +3.3] | 0.4977 | -2.8 [-7.5, +1.9] | 0.2545
full_sac_b6 - react_par_b6 | multihop_rag | 300 | +18.5 [+14.3, +22.6] | 9.999e-05 | +14.8 [+11.1, +18.5] | 9.999e-05
full_sac_b6 - react_par_b6 | overall | 846 | +10.2 [+7.4, +12.9] | 9.999e-05 | +7.8 [+5.2, +10.5] | 9.999e-05
full_sac_b6 - rewoo_b1 | stark_prime | 280 | +9.8 [+5.0, +14.8] | 0.0002 | +8.1 [+3.6, +12.8] | 0.0007999
full_sac_b6 - rewoo_b1 | stark_mag | 266 | +0.1 [-5.1, +5.1] | 0.9738 | -2.6 [-7.4, +2.2] | 0.297
full_sac_b6 - rewoo_b1 | multihop_rag | 300 | +4.4 [+1.1, +7.6] | 0.008299 | +1.4 [-1.6, +4.3] | 0.3892
full_sac_b6 - rewoo_b1 | overall | 846 | +4.8 [+2.2, +7.4] | 0.0006999 | +2.3 [-0.1, +4.8] | 0.05529
