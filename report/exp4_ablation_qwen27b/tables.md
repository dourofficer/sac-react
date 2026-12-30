# Campaign 002 Evaluation Summary

All retrieval metrics are reported as percentages (0–100).

## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20 | Calls | Prompt Tok | Err%
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 42.8 / 33.1 | 58.9 / 52.1 | 77.5 / 60.7 | 59.7 | 48.7 | 66.5 | 5.34 | 15855 | 9.3%
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9 | 0.00 | 0 | 0.0%
full_sac_b6 | 48.1 / 38.4 | 72.2 / 65.0 | 77.4 / 63.7 | 65.9 | 55.7 | 71.6 | 4.81 | 20891 | 15.5%
full_sac_naive_b6 | 47.4 / 38.3 | 67.5 / 61.0 | 78.1 / 64.0 | 64.3 | 54.4 | 69.4 | 5.01 | 19577 | 20.0%
full_sac_no_graph_b6 | 27.7 / 19.7 | 35.4 / 28.4 | — | 31.5 | 24.1 | 37.1 | 5.64 | 23104 | 79.8%
full_sac_no_repl_b6 | 49.7 / 40.3 | 71.1 / 63.7 | 77.3 / 64.0 | 66.0 | 56.0 | 71.5 | 4.79 | 20484 | 15.3%
react_b6 | 36.4 / 26.6 | 59.5 / 52.5 | 71.2 / 51.7 | 55.7 | 43.6 | 63.0 | 5.69 | 17016 | 0.0%
react_par_b6 | 40.7 / 28.8 | 59.6 / 53.2 | 73.2 / 54.6 | 57.8 | 45.5 | 66.2 | 5.36 | 16782 | 0.8%

## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)
Method | stark_prime | stark_mag | multihop_rag | Macro nDCG@20 | Macro R-Prec | Macro R@20
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 47.4 / 34.4 | 63.5 / 53.1 | 80.5 / 61.4 | 63.8 | 49.6 | 75.1
fixed_b0 | 30.4 / 20.9 | 45.3 / 34.8 | 75.1 / 53.4 | 50.3 | 36.4 | 62.9
full_sac_b6 | 52.3 / 39.4 | 75.3 / 66.3 | 82.6 / 64.7 | 70.1 | 56.8 | 80.4
full_sac_naive_b6 | 53.2 / 39.8 | 72.2 / 62.2 | 83.3 / 64.9 | 69.6 | 55.6 | 80.5
full_sac_no_graph_b6 | 31.6 / 20.7 | 38.2 / 28.8 | — | 34.9 | 24.8 | 45.2
full_sac_no_repl_b6 | 53.5 / 41.4 | 74.9 / 65.0 | 82.9 / 65.0 | 70.4 | 57.1 | 81.0
react_b6 | 39.4 / 27.2 | 64.0 / 53.6 | 73.1 / 52.1 | 58.9 | 44.3 | 69.6
react_par_b6 | 44.2 / 29.1 | 64.0 / 54.6 | 77.0 / 56.0 | 61.7 | 46.5 | 74.5

## Table 1c: Macro Anytime nDCG@20 by LLM Calls
Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)
--- | --- | --- | --- | --- | --- | ---
dag_sac_b6 | 45.3 | 49.5 | 53.6 | 57.6 | 59.7 | 63.8
fixed_b0 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3 | 50.3
full_sac_b6 | 53.6 | 60.3 | 61.3 | 65.1 | 65.9 | 70.1
full_sac_naive_b6 | 46.4 | 54.4 | 58.8 | 63.3 | 64.3 | 69.6
full_sac_no_graph_b6 | 16.0 | 22.6 | 23.5 | 27.3 | 31.5 | 34.9
full_sac_no_repl_b6 | 53.4 | 60.7 | 62.8 | 65.1 | 66.0 | 70.4
react_b6 | 32.1 | 36.2 | 40.1 | 52.5 | 55.7 | 58.9
react_par_b6 | 33.2 | 36.3 | 40.8 | 55.7 | 57.8 | 61.7

## Paired Significance Tests (full_sac_b6 minus baseline, percentage points)
Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p
--- | --- | --- | --- | --- | --- | ---
full_sac_b6 - dag_sac_b6 | stark_prime | 280 | +5.4 [+1.0, +9.9] | 0.02 | +5.3 [+0.6, +10.1] | 0.0331
full_sac_b6 - dag_sac_b6 | stark_mag | 266 | +13.3 [+8.3, +18.5] | 9.999e-05 | +12.8 [+7.6, +18.2] | 9.999e-05
full_sac_b6 - dag_sac_b6 | multihop_rag | 300 | -0.0 [-2.0, +1.9] | 0.9628 | +3.0 [+0.5, +5.5] | 0.023
full_sac_b6 - dag_sac_b6 | overall | 846 | +5.9 [+3.6, +8.3] | 9.999e-05 | +6.8 [+4.4, +9.3] | 9.999e-05
full_sac_b6 - fixed_b0 | stark_prime | 280 | +17.7 [+12.3, +23.1] | 9.999e-05 | +17.5 [+12.1, +22.9] | 9.999e-05
full_sac_b6 - fixed_b0 | stark_mag | 266 | +27.0 [+21.2, +32.6] | 9.999e-05 | +30.2 [+24.0, +36.1] | 9.999e-05
full_sac_b6 - fixed_b0 | multihop_rag | 300 | +2.3 [+0.2, +4.4] | 0.034 | +10.2 [+7.4, +13.2] | 9.999e-05
full_sac_b6 - fixed_b0 | overall | 846 | +15.2 [+12.4, +17.9] | 9.999e-05 | +18.9 [+16.0, +21.8] | 9.999e-05
full_sac_b6 - full_sac_naive_b6 | stark_prime | 280 | +0.7 [-3.6, +5.0] | 0.7468 | +0.1 [-4.3, +4.6] | 0.9572
full_sac_b6 - full_sac_naive_b6 | stark_mag | 266 | +4.8 [+0.3, +9.3] | 0.0397 | +4.0 [-1.0, +9.1] | 0.1191
full_sac_b6 - full_sac_naive_b6 | multihop_rag | 300 | -0.6 [-2.3, +1.0] | 0.4627 | -0.3 [-2.4, +1.8] | 0.7962
full_sac_b6 - full_sac_naive_b6 | overall | 846 | +1.5 [-0.6, +3.6] | 0.1582 | +1.2 [-1.1, +3.5] | 0.3063
full_sac_b6 - full_sac_no_graph_b6 | stark_prime | 280 | +20.5 [+15.4, +25.6] | 9.999e-05 | +18.7 [+13.7, +23.8] | 9.999e-05
full_sac_b6 - full_sac_no_graph_b6 | stark_mag | 266 | +36.8 [+31.3, +42.2] | 9.999e-05 | +36.5 [+30.6, +42.3] | 9.999e-05
full_sac_b6 - full_sac_no_graph_b6 | overall | 546 | +28.4 [+24.6, +32.3] | 9.999e-05 | +27.4 [+23.4, +31.4] | 9.999e-05
full_sac_b6 - full_sac_no_repl_b6 | stark_prime | 280 | -1.5 [-5.3, +2.3] | 0.4357 | -1.9 [-6.0, +2.0] | 0.3673
full_sac_b6 - full_sac_no_repl_b6 | stark_mag | 266 | +1.1 [-2.8, +5.1] | 0.5671 | +1.3 [-2.8, +5.4] | 0.5413
full_sac_b6 - full_sac_no_repl_b6 | multihop_rag | 300 | +0.1 [-1.7, +1.9] | 0.8946 | -0.3 [-2.4, +1.7] | 0.7695
full_sac_b6 - full_sac_no_repl_b6 | overall | 846 | -0.1 [-2.0, +1.8] | 0.9138 | -0.4 [-2.4, +1.6] | 0.7268
full_sac_b6 - react_b6 | stark_prime | 280 | +11.7 [+6.6, +16.9] | 9.999e-05 | +11.8 [+6.7, +16.9] | 9.999e-05
full_sac_b6 - react_b6 | stark_mag | 266 | +12.7 [+7.6, +17.9] | 9.999e-05 | +12.5 [+6.9, +18.2] | 9.999e-05
full_sac_b6 - react_b6 | multihop_rag | 300 | +6.2 [+3.9, +8.6] | 9.999e-05 | +11.9 [+9.1, +14.9] | 9.999e-05
full_sac_b6 - react_b6 | overall | 846 | +10.1 [+7.6, +12.6] | 9.999e-05 | +12.1 [+9.4, +14.7] | 9.999e-05
full_sac_b6 - react_par_b6 | stark_prime | 280 | +7.4 [+2.6, +12.2] | 0.0026 | +9.6 [+4.5, +14.7] | 9.999e-05
full_sac_b6 - react_par_b6 | stark_mag | 266 | +12.7 [+8.1, +17.4] | 9.999e-05 | +11.8 [+6.8, +17.0] | 9.999e-05
full_sac_b6 - react_par_b6 | multihop_rag | 300 | +4.2 [+1.9, +6.5] | 9.999e-05 | +9.1 [+6.5, +11.8] | 9.999e-05
full_sac_b6 - react_par_b6 | overall | 846 | +7.9 [+5.6, +10.3] | 9.999e-05 | +10.1 [+7.6, +12.7] | 9.999e-05
