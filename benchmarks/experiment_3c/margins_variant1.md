| Item | Quantity | Largest difference | Gate | Fixture (source) |
| benchmark frame, n = 4000 | eta, max abs | 1.09e-07 | 1e-3 abs | `bench_large_frame_4000` (tier 1, mgcv 1.9.1) |
| benchmark frame, n = 4000 | se, max rel | 2.78e-06 | 1% rel | `bench_large_frame_4000` (tier 1, mgcv 1.9.1) |
| benchmark frame, n = 4000 | per-term edf, max abs | 1.17e-05 | 0.05 abs or 1% | `bench_large_frame_4000` (tier 1, mgcv 1.9.1) |
| cc by | eta, max abs | 6.26e-09 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_by_factor` (tier 1, mgcv 1.9.1) |
| cc by | se, max rel | 7.93e-12 | 1e-2 rel | `gam_binomial_cloglog_cc_by_factor_reml` (tier 1, mgcv 1.9.1) |
| cc by | edf, fraction of gate | 1.55e-04 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cc_by_numeric_select` (tier 1, mgcv 1.9.1) |
| cc by predict | eta, max abs | 4.68e-09 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_by_factor` (tier 1, mgcv 1.9.1) |
| cc by predict | se, max rel | 7.72e-12 | 1e-2 rel | `gam_binomial_cloglog_cc_by_factor_reml` (tier 1, mgcv 1.9.1) |
| cc by | sp, max rel (reported) | 9.58e-09 | not gated | `bam_discrete_binomial_cloglog_cc_by_numeric_select` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | knots, rel | 4.45e-16 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | BD, rel | 1.43e-15 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | X unconstrained, rel | 4.86e-15 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | S unconstrained, rel | 5.58e-16 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | X absorbed, rel | 1.38e-15 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | S absorbed, rel | 3.49e-15 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc basis (35a) | PredictMat (wrapped outside the knots), rel | 1.35e-15 | 1e-8 relative | `smoothcon_cc_k10` (tier 1, mgcv 1.9.1) |
| cc fit | eta, max abs | 1.76e-12 | 1e-3 abs | `gam_binomial_cloglog_cc_reml` (tier 1, mgcv 1.9.1) |
| cc fit | se, max rel | 2.56e-12 | 1e-2 rel | `gam_binomial_cloglog_cc_reml` (tier 1, mgcv 1.9.1) |
| cc fit | edf, fraction of gate | 4.26e-10 | 0.05 abs or 1% | `gam_binomial_cloglog_cc_reml` (tier 1, mgcv 1.9.1) |
| cc predict | eta, max abs | 1.59e-12 | 1e-3 abs | `gam_binomial_cloglog_cc_reml` (tier 1, mgcv 1.9.1) |
| cc predict | se, max rel | 2.23e-12 | 1e-2 rel | `gam_binomial_cloglog_cc_reml` (tier 1, mgcv 1.9.1) |
| cc fit | sp, max rel (reported) | 6.19e-11 | not gated | `gam_binomial_cloglog_cc_select_reml` (tier 1, mgcv 1.9.1) |
| cc discrete frame | knots, max rel | 4.45e-16 | 1e-8 rel | `bam_discrete_binomial_cloglog_cc` (tier 1, mgcv 1.9.1) |
| cc discrete frame | C Z, max abs | 1.17e-15 | 1e-8 | `bam_discrete_binomial_cloglog_cc` (tier 1, mgcv 1.9.1) |
| cc discrete | eta, max abs | 2.00e-14 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc discrete | se, max rel | 4.44e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc discrete | edf, fraction of gate | 1.22e-06 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc discrete predict | eta, max abs | 1.42e-14 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc discrete predict | se, max rel | 3.69e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc discrete | sp, max rel (reported) | 1.91e-10 | not gated | `bam_discrete_binomial_cloglog_cc_select` (tier 1, mgcv 1.9.1) |
| cc knots basis | knots, rel | 3.38e-16 | 1e-8 relative | `smoothcon_cc_k8_knots_range` (tier 1, mgcv 1.9.1) |
| cc knots basis | X absorbed, rel | 1.50e-15 | 1e-8 relative | `smoothcon_cc_k8_knots_range` (tier 1, mgcv 1.9.1) |
| cc knots basis | S absorbed, rel | 3.90e-15 | 1e-8 relative | `smoothcon_cc_k8_knots_range` (tier 1, mgcv 1.9.1) |
| cc knots | knots used, rel | 3.38e-16 | 1e-8 relative | `gam_binomial_cloglog_cc_knots_range_reml` (tier 1, mgcv 1.9.1) |
| cc knots | eta, max abs | 2.20e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_knots_full` (tier 1, mgcv 1.9.1) |
| cc knots | se, max rel | 2.33e-11 | 1e-2 rel | `gam_binomial_cloglog_cc_by_factor_knots_full_reml` (tier 1, mgcv 1.9.1) |
| cc knots | edf, fraction of gate | 5.42e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cc_by_factor_knots_full` (tier 1, mgcv 1.9.1) |
| cc knots predict | eta, max abs | 1.83e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_cc_knots_full` (tier 1, mgcv 1.9.1) |
| cc knots predict | se, max rel | 1.87e-11 | 1e-2 rel | `gam_binomial_cloglog_cc_by_factor_knots_full_reml` (tier 1, mgcv 1.9.1) |
| factor by basis | X and S, max rel | 1.67e-14 | 1e-8 rel | `smoothcon_cr_by_factor` (tier 1, mgcv 1.9.1) |
| factor by fit | eta, max abs | 8.01e-12 | 1e-3 abs | `gam_binomial_cloglog_by_factor_reml` (tier 1, mgcv 1.9.1) |
| factor by fit | se, max rel | 5.42e-11 | 1e-2 rel | `gam_binomial_cloglog_by_factor_reml` (tier 1, mgcv 1.9.1) |
| factor by fit | edf, fraction of gate | 1.79e-05 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_by_factor` (tier 1, mgcv 1.9.1) |
| factor by predict | eta, max abs | 1.24e-13 | 1e-3 abs | `bam_discrete_binomial_cloglog_by_factor_select` (tier 1, mgcv 1.9.1) |
| factor by predict | se, max rel | 1.02e-12 | 1e-2 rel | `bam_discrete_binomial_cloglog_by_factor_select` (tier 1, mgcv 1.9.1) |
| cs by | eta, max abs | 1.05e-11 | 1e-3 abs | `gam_binomial_cloglog_cs_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| cs by | se, max rel | 1.20e-11 | 1e-2 rel | `gam_binomial_cloglog_cs_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| cs by | edf, fraction of gate | 3.42e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cs_by_numeric_select` (tier 1, mgcv 1.9.1) |
| cs by predict | eta, max abs | 1.23e-11 | 1e-3 abs | `gam_binomial_cloglog_cs_by_factor_reml` (tier 1, mgcv 1.9.1) |
| cs by predict | se, max rel | 1.23e-11 | 1e-2 rel | `gam_binomial_cloglog_cs_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| cs by | sp, max rel (reported) | 1.13e-10 | not gated | `gam_binomial_cloglog_cs_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| cs by order | mgcv eta, default vs swapped | 5.35e-04 | 1e-3 abs | `gam_binomial_cloglog_cs_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | cr penalty, rel | 9.73e-15 | 1e-8 relative | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | shrinkage eigenvalues, rel | 2.48e-11 | 1e-8 relative | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | shrinkage outside null space, rel | 4.25e-11 | 1e-8 relative | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | X absorbed, rel | 4.63e-15 | 1e-8 relative | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | S absorbed from mgcv's S, rel | 9.65e-15 | 1e-8 relative | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | shrunk S, mgcv's order (reported) | 9.77e-05 | not gated | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs basis (33a) | shrunk S, swapped order (reported) | 1.35e-14 | not gated | `smoothcon_cs_k10` (tier 1, mgcv 1.9.1) |
| cs fit | eta, max abs | 1.60e-12 | 1e-3 abs | `gam_binomial_cloglog_cs_reml` (tier 1, mgcv 1.9.1) |
| cs fit | se, max rel | 2.59e-12 | 1e-2 rel | `gam_binomial_cloglog_cs_reml` (tier 1, mgcv 1.9.1) |
| cs fit | edf, fraction of gate | 8.22e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cs` (tier 1, mgcv 1.9.1) |
| cs predict | eta, max abs | 1.42e-12 | 1e-3 abs | `gam_binomial_cloglog_cs_reml` (tier 1, mgcv 1.9.1) |
| cs predict | se, max rel | 1.47e-12 | 1e-2 rel | `gam_binomial_cloglog_cs_reml` (tier 1, mgcv 1.9.1) |
| cs fit | sp, max rel (reported) | 5.74e-11 | not gated | `gam_binomial_cloglog_cs_select_reml` (tier 1, mgcv 1.9.1) |
| cs discrete summary | Chi.sq, rel | 3.11e-15 | 1e-2 rel | `bam_discrete_binomial_cloglog_cs` (tier 1, mgcv 1.9.1) |
| cs discrete summary | p-value, abs | 0.00e+00 | 1e-3 abs or 1% | `bam_discrete_binomial_cloglog_cs` (tier 1, mgcv 1.9.1) |
| cs order (33e) | mgcv eta, default vs swapped | 1.57e-03 | 1e-3 abs (exceeded) | `gam_binomial_cloglog_cs_linear_reml` (tier 1, mgcv 1.9.1) |
| cs order (33e) | hgam eta vs mgcv default (reported) | 1.03e-13 | not gated | `gam_binomial_cloglog_cs_linear_reml` (tier 1, mgcv 1.9.1) |
| cs order (33e) | hgam eta vs mgcv swapped (reported) | 1.57e-03 | not gated | `gam_binomial_cloglog_cs_linear_reml` (tier 1, mgcv 1.9.1) |
| constraint rows | padded frame, max rel | 1.37e-14 | 1e-8 rel | `bam_discrete_constraint_rows` (tier 1, mgcv 1.9.1) |
| constraint rows | constraint direction, max rel | 1.26e-15 | 1e-8 rel | `bam_discrete_constraint_rows` (tier 1, mgcv 1.9.1) |
| compact design | Xd, max rel over marginals | 5.40e-15 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| compact design | xbd(hgam design, hgam coef) vs eta, max rel | 0.00e+00 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| compact design | xbd(hgam design, mgcv coef) vs mgcv Xbd | 1.62e-15 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| xbd | X beta, max rel | 5.71e-15 | 1e-8 rel | `xbd_te_factor_by` (tier 1, mgcv 1.9.1) |
| xbd | X beta over lt, max rel | 7.52e-15 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| xbd | X B (two columns), max rel | 7.42e-15 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| xbd | vs hgam dense X @ beta, max rel | 2.14e-15 | 1e-8 rel | `xbd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwxd | X'WX, max rel | 3.33e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwyd | X'Wy, max rel | 1.52e-15 | 1e-8 rel | `xwxd_te_factor_by` (tier 1, mgcv 1.9.1) |
| xwxd | X'WX over lt = rt, max rel | 3.33e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwyd | X'Wy over lt, max rel | 4.71e-15 | 1e-8 rel | `xwxd_te_factor_by` (tier 1, mgcv 1.9.1) |
| xwyd | X'WY (two columns), max rel | 1.10e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwxd | X'WX on hgam's compact design, max rel | 3.18e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwyd | X'Wy on hgam's compact design, max rel | 1.10e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwxd | vs hgam dense X'WX, max rel | 5.79e-16 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| xwyd | vs hgam dense X'Wz, max rel | 1.53e-15 | 1e-8 rel | `xwxd_exit_formula` (tier 1, mgcv 1.9.1) |
| bam_fitd | eta, compact vs dense design | 2.16e-09 | 1e-8 rel | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| exit fit | eta, max abs | 9.24e-08 | 1e-3 abs | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| exit fit | per-term edf, max abs | 1.40e-06 | 0.05 abs or 1% | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| exit fit | se, max rel | 6.94e-07 | 1% rel | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| fs basis | X, max rel | 2.42e-14 | 1e-8 rel | `smoothcon_fs_cr` (tier 1, mgcv 1.9.1) |
| fs basis | P, max rel | 1.88e-14 | 1e-8 rel | `smoothcon_fs_cr` (tier 1, mgcv 1.9.1) |
| fs basis | S, max rel | 1.28e-14 | 1e-8 rel | `smoothcon_fs_cr` (tier 1, mgcv 1.9.1) |
| fs basis | PredictMat, max rel | 1.57e-14 | 1e-8 rel | `smoothcon_fs_cr` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | X range columns, max rel | 2.51e-14 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | X null pair, subspace sine | 4.46e-15 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | range penalty, max rel | 1.70e-16 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | summed null penalties, max rel | 1.70e-16 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | PredictMat range columns, max rel | 1.51e-14 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs basis (smoothcon_fs_tp) | PredictMat null pair, subspace sine | 3.63e-15 | 1e-8 rel | `smoothcon_fs_tp` (tier 1, mgcv 1.9.1) |
| fs fit | eta, max abs | 3.21e-11 | 1e-3 abs | `gam_binomial_cloglog_fs_reml` (tier 1, mgcv 1.9.1) |
| fs fit | se, max rel | 2.85e-11 | 1e-2 rel | `gam_binomial_cloglog_fs_reml` (tier 1, mgcv 1.9.1) |
| fs fit | edf, fraction of gate | 4.08e-10 | 0.05 abs or 1% | `gam_binomial_cloglog_fs_reml` (tier 1, mgcv 1.9.1) |
| fs predict | eta, max abs | 3.21e-11 | 1e-3 abs | `gam_binomial_cloglog_fs_reml` (tier 1, mgcv 1.9.1) |
| fs predict | se, max rel | 2.83e-11 | 1e-2 rel | `gam_binomial_cloglog_fs_reml` (tier 1, mgcv 1.9.1) |
| fs beside its null space | eta, max abs | 2.05e-11 | 1e-3 abs | `gam_binomial_cloglog_cr_fs_reml` (tier 1, mgcv 1.9.1) |
| fs beside its null space | se, max rel | 9.60e-12 | 1e-2 rel | `gam_binomial_cloglog_cr_fs_reml` (tier 1, mgcv 1.9.1) |
| fs beside its null space | edf, fraction of gate | 1.84e-08 | 0.05 abs or 1% | `gam_binomial_cloglog_cr_fs_reml` (tier 1, mgcv 1.9.1) |
| fs discrete bam | P, max rel | 1.33e-14 | 1e-8 rel | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs discrete bam | eta, max abs | 6.13e-14 | 1e-3 abs | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs discrete bam | se, max rel | 3.69e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs discrete bam | edf, fraction of gate | 9.79e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_fs_factor_first` (tier 1, mgcv 1.9.1) |
| fs discrete predict | eta, max abs | 6.31e-14 | 1e-3 abs | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs discrete predict | se, max rel | 3.66e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs discrete summary | Chi.sq, rel | 2.73e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_fs` (tier 1, mgcv 1.9.1) |
| fs select | eta, max abs | 1.77e-10 | 1e-3 abs | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| fs select | se, max rel | 8.10e-11 | 1e-2 rel | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| fs select | edf, fraction of gate | 9.79e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_fs_select` (tier 1, mgcv 1.9.1) |
| gam.check | model rank, abs | 0.00e+00 | exact | `bam_discrete_exit_gam_check` (tier 1, mgcv 1.9.1) |
| gam.check | k table k-index, max rel | 9.46e-10 | none (measured 1e-6 rel) | `bam_discrete_exit_gam_check` (tier 1, mgcv 1.9.1) |
| Gamma fit | eta, max abs | 7.74e-05 | 1e-3 abs | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma fit | se, max rel | 6.94e-04 | 1e-2 rel | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma fit | edf, fraction of gate | 4.57e-02 | 0.05 abs or 1% | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma predict | eta, max abs | 7.97e-05 | 1e-3 abs | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma predict | se, max rel | 5.34e-04 | 1e-2 rel | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma fit | scale (sig2), rel | 1.42e-06 | 1e-2 rel (se gate) | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma summary | scale, rel | 1.42e-06 | 1e-2 rel (se gate) | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma fit | REML score, abs (reported) | 5.70e-04 | not gated | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma fit | sp, max rel (reported) | 8.75e-01 | not gated | `gam_gamma_log_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma discrete fit | eta, max abs | 8.97e-13 | 1e-3 abs | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete fit | se, max rel | 1.23e-12 | 1e-2 rel | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete fit | edf, fraction of gate | 1.20e-10 | 0.05 abs or 1% | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete predict | eta, max abs | 8.50e-13 | 1e-3 abs | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete predict | se, max rel | 7.20e-13 | 1e-2 rel | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete fit | scale (sig2), rel | 3.47e-14 | 1e-2 rel (se gate) | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete summary | scale, rel | 3.47e-14 | 1e-2 rel (se gate) | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete vcov | Vp diagonal, max rel | 6.77e-12 | 1e-2 rel (se gate) | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete vcov | Ve diagonal, max rel | 3.96e-12 | 1e-2 rel (se gate) | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma discrete fit | sp, max rel (reported) | 2.38e-07 | not gated | `bam_discrete_gamma_log_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma identity fit | eta, max abs | 7.55e-06 | 1e-3 abs | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity fit | se, max rel | 5.17e-06 | 1e-2 rel | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity fit | edf, fraction of gate | 2.34e-04 | 0.05 abs or 1% | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity predict | eta, max abs | 1.05e-05 | 1e-3 abs | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity predict | se, max rel | 4.33e-06 | 1e-2 rel | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity fit | scale (sig2), rel | 1.15e-07 | 1e-2 rel (se gate) | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity summary | scale, rel | 1.15e-07 | 1e-2 rel (se gate) | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity fit | sp, max rel (reported) | 6.52e-02 | not gated | `gam_gamma_identity_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma identity vcov | Vp diagonal, max rel | 5.41e-11 | 1e-2 rel (se gate) | `bam_discrete_gamma_identity_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma identity vcov | Ve diagonal, max rel | 2.74e-11 | 1e-2 rel (se gate) | `bam_discrete_gamma_identity_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma inverse fit | eta, max abs | 3.31e-06 | 1e-3 abs | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse fit | se, max rel | 7.62e-05 | 1e-2 rel | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse fit | edf, fraction of gate | 4.19e-03 | 0.05 abs or 1% | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse predict | eta, max abs | 2.37e-06 | 1e-3 abs | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse predict | se, max rel | 2.43e-05 | 1e-2 rel | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse fit | scale (sig2), rel | 3.29e-07 | 1e-2 rel (se gate) | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse summary | scale, rel | 3.29e-07 | 1e-2 rel (se gate) | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse fit | sp, max rel (reported) | 2.34e-01 | not gated | `gam_gamma_inverse_cr_select_reml` (tier 1, mgcv 1.9.1) |
| Gamma inverse vcov | Vp diagonal, max rel | 5.28e-11 | 1e-2 rel (se gate) | `bam_discrete_gamma_inverse_cr_select` (tier 1, mgcv 1.9.1) |
| Gamma inverse vcov | Ve diagonal, max rel | 7.73e-12 | 1e-2 rel (se gate) | `bam_discrete_gamma_inverse_cr_select` (tier 1, mgcv 1.9.1) |
| gaussian fit | eta, max abs | 7.07e-06 | 1e-3 abs | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian fit | se, max rel | 1.01e-04 | 1e-2 rel | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian fit | edf, fraction of gate | 6.90e-03 | 0.05 abs or 1% | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian predict | eta, max abs | 7.39e-06 | 1e-3 abs | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian predict | se, max rel | 7.47e-05 | 1e-2 rel | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian fit | scale (sig2), rel | 3.11e-08 | 1e-2 rel (se gate) | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian fit | sp, max rel (reported) | 8.98e-01 | not gated | `gam_gaussian_cr_select_reml` (tier 1, mgcv 1.9.1) |
| gaussian vcov | Vp diagonal, max rel | 4.86e-11 | 1e-2 rel (se gate) | `bam_discrete_gaussian_cr_select` (tier 1, mgcv 1.9.1) |
| gaussian vcov | Ve diagonal, max rel | 1.80e-11 | 1e-2 rel (se gate) | `bam_discrete_gaussian_cr_select` (tier 1, mgcv 1.9.1) |
| gaussian summary | scale, rel | 8.12e-14 | 1e-2 rel (se gate) | `bam_discrete_gaussian_cr_select` (tier 1, mgcv 1.9.1) |
| k.check | k-index, max rel | 9.46e-10 | none (measured 1e-6 rel) | `bam_discrete_exit_k_check` (tier 1, mgcv 1.9.1) |
| k.check | p-value, max abs | 0.00e+00 | none (measured exact) | `bam_discrete_exit_k_check` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | eta vs mgcv default, max abs | 8.07e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | se vs mgcv default, max rel | 1.13e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | edf vs mgcv default, fraction of gate | 2.89e-09 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | predict eta vs mgcv default, max abs | 8.99e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | predict se vs mgcv default, max rel | 5.74e-11 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | iterations, abs(hgam - mgcv) (reported) | 0.00e+00 | - | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_reml | final REML score vs mgcv, abs (reported) | 1.82e-11 | - | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | eta vs mgcv default, max abs | 2.07e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | se vs mgcv default, max rel | 7.48e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | edf vs mgcv default, fraction of gate | 1.94e-08 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | predict eta vs mgcv default, max abs | 3.20e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | predict se vs mgcv default, max rel | 1.00e-09 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | iterations, abs(hgam - mgcv) (reported) | 0.00e+00 | - | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_factor_t2_select_reml | final REML score vs mgcv, abs (reported) | 7.59e-11 | - | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_sz_select_reml | eta vs mgcv default, max abs | 6.55e-05 | 1e-3 abs | `gam_binomial_cloglog_sz_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_sz_select_reml | se vs mgcv default, max rel | 3.45e-04 | 1e-2 rel | `gam_binomial_cloglog_sz_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_sz_select_reml | edf vs mgcv default, fraction of gate | 2.19e-02 | 0.05 abs or 1% | `gam_binomial_cloglog_sz_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_sz_select_reml | iterations, abs(hgam - mgcv) (reported) | 0.00e+00 | - | `gam_binomial_cloglog_sz_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_sz_select_reml | final REML score vs mgcv, abs (reported) | 8.76e-04 | - | `gam_binomial_cloglog_sz_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_cr_fs_select_reml | eta vs mgcv default, max abs | 1.77e-10 | 1e-3 abs | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_cr_fs_select_reml | se vs mgcv default, max rel | 8.10e-11 | 1e-2 rel | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_cr_fs_select_reml | edf vs mgcv default, fraction of gate | 1.82e-07 | 0.05 abs or 1% | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_cr_fs_select_reml | iterations, abs(hgam - mgcv) (reported) | 0.00e+00 | - | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_cr_fs_select_reml | final REML score vs mgcv, abs (reported) | 2.73e-12 | - | `gam_binomial_cloglog_cr_fs_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_by_numeric_reml | eta vs mgcv default, max abs | 1.15e-10 | 1e-3 abs | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_by_numeric_reml | se vs mgcv default, max rel | 6.97e-10 | 1e-2 rel | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_by_numeric_reml | edf vs mgcv default, fraction of gate | 5.30e-08 | 0.05 abs or 1% | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_by_numeric_reml | iterations, abs(hgam - mgcv) (reported) | 0.00e+00 | - | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton, gam_binomial_cloglog_by_numeric_reml | final REML score vs mgcv, abs (reported) | 2.18e-11 | - | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_reml | eta vs mgcv tight, max abs | 9.56e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_reml | se vs mgcv tight, max rel | 1.28e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_reml | edf vs mgcv tight, fraction of gate | 4.60e-09 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_reml | predict eta vs mgcv tight, max abs | 1.19e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_reml | predict se vs mgcv tight, max rel | 1.25e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_select_reml | eta vs mgcv tight, max abs | 8.87e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_select_reml | se vs mgcv tight, max rel | 1.32e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_select_reml | edf vs mgcv tight, fraction of gate | 4.68e-09 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_select_reml | predict eta vs mgcv tight, max abs | 1.10e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_factor_t2_select_reml | predict se vs mgcv tight, max rel | 1.31e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_by_numeric_reml | eta vs mgcv tight, max abs | 5.42e-14 | 1e-3 abs | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_by_numeric_reml | se vs mgcv tight, max rel | 1.61e-13 | 1e-2 rel | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| mgcv newton tight, gam_binomial_cloglog_by_numeric_reml | edf vs mgcv tight, fraction of gate | 9.75e-12 | 0.05 abs or 1% | `gam_binomial_cloglog_by_numeric_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_reml | eta vs mgcv tight, max abs | 9.56e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_reml | se vs mgcv tight, max rel | 1.28e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_reml | edf vs mgcv tight, fraction of gate | 4.60e-09 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_reml | predict eta vs mgcv tight, max abs | 1.19e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_reml | predict se vs mgcv tight, max rel | 1.25e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_select_reml | eta vs mgcv tight, max abs | 8.87e-11 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_select_reml | se vs mgcv tight, max rel | 1.32e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_select_reml | edf vs mgcv tight, fraction of gate | 4.68e-09 | 0.05 abs or 1% | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_select_reml | predict eta vs mgcv tight, max abs | 1.10e-10 | 1e-3 abs | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| newton conv.tol, gam_binomial_cloglog_factor_t2_select_reml | predict se vs mgcv tight, max rel | 1.31e-10 | 1e-2 rel | `gam_binomial_cloglog_factor_t2_select_reml` (tier 1, mgcv 1.9.1) |
| exit fit, nthreads=1 | eta, max abs | 9.24e-08 | 1e-3 abs | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| exit fit, nthreads=4 | eta, max abs | 7.55e-08 | 1e-3 abs | `bam_discrete_exit_formula` (tier 1, mgcv 1.9.1) |
| predict 15a | eta, max abs | 6.61e-08 | 1e-3 abs | `bam_discrete_exit_predict_a` (tier 1, mgcv 1.9.1) |
| predict 15a | se, max rel | 7.07e-07 | 1% rel | `bam_discrete_exit_predict_a` (tier 1, mgcv 1.9.1) |
| predict 15b | eta, max abs | 3.21e-08 | 1e-3 abs | `bam_discrete_exit_predict_b` (tier 1, mgcv 1.9.1) |
| predict 15b | se, max rel | 1.57e-07 | 1% rel | `bam_discrete_exit_predict_b` (tier 1, mgcv 1.9.1) |
| ps by | eta, max abs | 1.04e-11 | 1e-3 abs | `gam_binomial_cloglog_ps_by_factor_select_reml` (tier 1, mgcv 1.9.1) |
| ps by | se, max rel | 4.47e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_ps_by_numeric_select` (tier 1, mgcv 1.9.1) |
| ps by | edf, fraction of gate | 4.90e-05 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_ps_by_numeric_select` (tier 1, mgcv 1.9.1) |
| ps by predict | eta, max abs | 1.52e-11 | 1e-3 abs | `gam_binomial_cloglog_ps_by_factor_select_reml` (tier 1, mgcv 1.9.1) |
| ps by predict | se, max rel | 5.87e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_ps_by_numeric_select` (tier 1, mgcv 1.9.1) |
| ps by | sp, max rel (reported) | 2.60e-06 | not gated | `bam_discrete_binomial_cloglog_ps_by_numeric_select` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | knots, rel | 3.11e-15 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | X unconstrained, rel | 8.33e-16 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | S unconstrained, rel | 4.44e-16 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | X absorbed, rel | 1.49e-15 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | S absorbed, rel | 1.70e-15 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps basis (34a) | PredictMat (outside the knots too), rel | 9.29e-16 | 1e-8 relative | `smoothcon_ps_k10` (tier 1, mgcv 1.9.1) |
| ps fit | eta, max abs | 1.14e-12 | 1e-3 abs | `gam_binomial_cloglog_ps_reml` (tier 1, mgcv 1.9.1) |
| ps fit | se, max rel | 2.78e-13 | 1e-2 rel | `gam_binomial_cloglog_ps_reml` (tier 1, mgcv 1.9.1) |
| ps fit | edf, fraction of gate | 1.12e-11 | 0.05 abs or 1% | `gam_binomial_cloglog_ps_reml` (tier 1, mgcv 1.9.1) |
| ps predict | eta, max abs | 7.42e-13 | 1e-3 abs | `gam_binomial_cloglog_ps_reml` (tier 1, mgcv 1.9.1) |
| ps predict | se, max rel | 2.51e-13 | 1e-2 rel | `gam_binomial_cloglog_ps_reml` (tier 1, mgcv 1.9.1) |
| ps fit | sp, max rel (reported) | 2.17e-10 | not gated | `gam_binomial_cloglog_ps_select_reml` (tier 1, mgcv 1.9.1) |
| ps discrete frame | knots, max rel | 3.11e-15 | 1e-8 rel | `bam_discrete_binomial_cloglog_ps` (tier 1, mgcv 1.9.1) |
| ps discrete frame | C Z, max abs | 4.81e-16 | 1e-8 | `bam_discrete_binomial_cloglog_ps` (tier 1, mgcv 1.9.1) |
| ps discrete | eta, max abs | 2.81e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_ps` (tier 1, mgcv 1.9.1) |
| ps discrete | se, max rel | 1.22e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_ps_select` (tier 1, mgcv 1.9.1) |
| ps discrete | edf, fraction of gate | 1.21e-06 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_ps_select` (tier 1, mgcv 1.9.1) |
| ps discrete predict | eta, max abs | 4.04e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_ps` (tier 1, mgcv 1.9.1) |
| ps discrete predict | se, max rel | 1.87e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_ps_select` (tier 1, mgcv 1.9.1) |
| ps discrete | sp, max rel (reported) | 7.27e-07 | not gated | `bam_discrete_binomial_cloglog_ps_select` (tier 1, mgcv 1.9.1) |
| ps knots basis | knots, rel | 1.04e-16 | 1e-8 relative | `smoothcon_ps_k8_knots_range` (tier 1, mgcv 1.9.1) |
| ps knots basis | X absorbed, rel | 1.67e-15 | 1e-8 relative | `smoothcon_ps_k8_knots_full` (tier 1, mgcv 1.9.1) |
| ps knots basis | S absorbed, rel | 1.55e-15 | 1e-8 relative | `smoothcon_ps_k8_knots_full` (tier 1, mgcv 1.9.1) |
| ps knots | knots used, rel | 1.04e-16 | 1e-8 relative | `gam_binomial_cloglog_ps_knots_range_reml` (tier 1, mgcv 1.9.1) |
| ps knots | eta, max abs | 2.45e-09 | 1e-3 abs | `bam_discrete_binomial_cloglog_ps_knots_range` (tier 1, mgcv 1.9.1) |
| ps knots | se, max rel | 6.24e-10 | 1e-2 rel | `gam_binomial_cloglog_ps_by_factor_knots_range_reml` (tier 1, mgcv 1.9.1) |
| ps knots | edf, fraction of gate | 2.93e-06 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_ps_by_numeric_knots_full` (tier 1, mgcv 1.9.1) |
| ps knots predict | eta, max abs | 4.09e-09 | 1e-3 abs | `bam_discrete_binomial_cloglog_ps_knots_range` (tier 1, mgcv 1.9.1) |
| ps knots predict | se, max rel | 9.80e-10 | 1e-2 rel | `gam_binomial_cloglog_ps_by_factor_knots_range_reml` (tier 1, mgcv 1.9.1) |
| psum.chisq | p, max abs (19 cases) | 4.44e-16 | 1e-3 abs or 1% | `psum_chisq_davies` (tier 1, mgcv 1.9.1) |
| quasibinomial fit | eta, max abs | 1.48e-04 | 1e-3 abs | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial fit | se, max rel | 8.00e-04 | 1e-2 rel | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial fit | edf, fraction of gate | 4.63e-02 | 0.05 abs or 1% | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial predict | eta, max abs | 1.52e-04 | 1e-3 abs | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial predict | se, max rel | 5.23e-04 | 1e-2 rel | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial fit | scale (sig2), rel | 3.78e-07 | 1e-2 rel (se gate) | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial summary | scale, rel | 3.78e-07 | 1e-2 rel (se gate) | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial fit | sp, max rel (reported) | 8.50e-01 | not gated | `gam_quasibinomial_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasibinomial vcov | Vp diagonal, max rel | 1.42e-11 | 1e-2 rel (se gate) | `bam_discrete_quasibinomial_cr_select` (tier 1, mgcv 1.9.1) |
| quasibinomial vcov | Ve diagonal, max rel | 2.40e-12 | 1e-2 rel (se gate) | `bam_discrete_quasibinomial_cr_select` (tier 1, mgcv 1.9.1) |
| quasipoisson fit | eta, max abs | 8.20e-08 | 1e-3 abs | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson fit | se, max rel | 1.12e-07 | 1e-2 rel | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson fit | edf, fraction of gate | 1.69e-05 | 0.05 abs or 1% | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson predict | eta, max abs | 1.55e-07 | 1e-3 abs | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson predict | se, max rel | 1.58e-07 | 1e-2 rel | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson fit | scale (sig2), rel | 2.68e-09 | 1e-2 rel (se gate) | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson summary | scale, rel | 2.68e-09 | 1e-2 rel (se gate) | `gam_quasipoisson_cr_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson fit | sp, max rel (reported) | 2.47e-06 | not gated | `gam_quasipoisson_cr_select_reml` (tier 1, mgcv 1.9.1) |
| quasipoisson vcov | Vp diagonal, max rel | 1.40e-14 | 1e-2 rel (se gate) | `bam_discrete_quasipoisson_cr_select` (tier 1, mgcv 1.9.1) |
| quasipoisson vcov | Ve diagonal, max rel | 1.79e-14 | 1e-2 rel (se gate) | `bam_discrete_quasipoisson_cr_select` (tier 1, mgcv 1.9.1) |
| re fit | eta, max abs | 2.33e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_cr_re` (tier 1, mgcv 1.9.1) |
| re fit | se, max rel | 6.03e-13 | 1e-2 rel | `gam_binomial_cloglog_fs_re_reml` (tier 1, mgcv 1.9.1) |
| re fit | edf, fraction of gate | 9.26e-08 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_cr_re` (tier 1, mgcv 1.9.1) |
| re predict | eta, max abs | 2.65e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_cr_re` (tier 1, mgcv 1.9.1) |
| re predict | se, max rel | 5.50e-13 | 1e-2 rel | `gam_binomial_cloglog_cr_re_reml` (tier 1, mgcv 1.9.1) |
| README fit | eta, max abs | 6.78e-08 | 1e-3 abs | `readme_gam_gaussian_sz_reml` (tier 1, mgcv 1.9.1) |
| README fit | per-term edf, max abs | 1.25e-06 | 0.05 abs or 1% | `readme_gam_gaussian_sz_reml` (tier 1, mgcv 1.9.1) |
| README fit | predict, max abs | 2.93e-08 | 1e-3 abs | `readme_gam_gaussian_sz_reml` (tier 1, mgcv 1.9.1) |
| README fit | predict se, max rel | 5.29e-08 | 1% rel | `readme_gam_gaussian_sz_reml` (tier 1, mgcv 1.9.1) |
| README big | eta, max abs | 6.44e-15 | 1e-3 abs | `readme_bam_discrete_gaussian_sz` (tier 1, mgcv 1.9.1) |
| README big | per-term edf, max abs | 2.42e-13 | 0.05 abs or 1% | `readme_bam_discrete_gaussian_sz` (tier 1, mgcv 1.9.1) |
| README big | predict, max abs | 2.33e-15 | 1e-3 abs | `readme_bam_discrete_gaussian_sz` (tier 1, mgcv 1.9.1) |
| README big | predict se, max rel | 9.33e-15 | 1% rel | `readme_bam_discrete_gaussian_sz` (tier 1, mgcv 1.9.1) |
| summary, parametric | Estimate, max abs | 4.02e-07 | 1e-3 abs | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| summary, parametric | Std. Error, max rel | 1.15e-06 | 1% rel | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| summary, smooths | edf, max abs | 1.31e-06 | 0.05 abs or 1% | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| summary, smooths | Chi.sq, max rel | 1.63e-06 | 1% rel | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| summary, smooths | p-value, max abs | 3.03e-07 | 1e-3 abs or 1% | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| summary, smooths | Ref.df (five gated terms), max abs | 0.00e+00 | exact | `bam_discrete_exit_summary` (tier 1, mgcv 1.9.1) |
| t2 basis | knots, max rel | 1.61e-15 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | margin P (signs), max rel | 8.00e-15 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | X raw (signs), max rel | 1.78e-14 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | C, max rel | 5.11e-15 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | Cp, max rel | 5.11e-15 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | X, S (fit constraint) (orthogonal map), max rel | 2.30e-14 | 1e-8 rel | `smoothcon_t2_cr` (tier 1, mgcv 1.9.1) |
| t2 basis | Xp, Sp (Cp) (orthogonal map), max rel | 2.45e-14 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 basis | PredictMat (orthogonal map), max rel | 3.66e-14 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| t2 select | X (orthogonal map), modCon 0, max rel | 1.10e-14 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 select | S, modCon 0, max rel | 2.30e-14 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 select | null-space penalty, modCon 0, max rel | 1.64e-14 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 select | X (orthogonal map), modCon 2, max rel | 7.51e-15 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 select | S, modCon 2, max rel | 1.23e-14 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 select | null-space penalty, modCon 2, max rel | 8.75e-15 | 1e-8 rel | `smoothcon_t2_cr_select` (tier 1, mgcv 1.9.1) |
| t2 discrete | eta, max abs | 1.36e-11 | 1e-3 abs | `bam_discrete_binomial_cloglog_factor_t2_select` (tier 1, mgcv 1.9.1) |
| t2 discrete | se, max rel | 3.48e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_factor_t2_select` (tier 1, mgcv 1.9.1) |
| t2 discrete | edf, fraction of gate | 4.79e-05 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_t2` (tier 1, mgcv 1.9.1) |
| t2 discrete predict | eta, max abs | 7.24e-12 | 1e-3 abs | `bam_discrete_binomial_cloglog_factor_t2_select` (tier 1, mgcv 1.9.1) |
| t2 discrete predict | se, max rel | 3.25e-11 | 1e-2 rel | `bam_discrete_binomial_cloglog_factor_t2_select` (tier 1, mgcv 1.9.1) |
| t2 discrete | |Cp| vs mgcv, max abs | 1.45e-14 | 1e-8 | `bam_discrete_binomial_cloglog_t2_binned` (tier 1, mgcv 1.9.1) |
| t2 discrete | compress.df grid rows, max rel | 2.71e-15 | 1e-8 rel | `bam_discrete_binomial_cloglog_t2_binned` (tier 1, mgcv 1.9.1) |
| t2 fit | eta, max abs | 1.96e-10 | 1e-3 abs | `gam_binomial_cloglog_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 fit | se, max rel | 3.69e-10 | 1e-2 rel | `gam_binomial_cloglog_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 fit | edf, fraction of gate | 1.22e-08 | 0.05 abs or 1% | `gam_binomial_cloglog_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 predict | eta, max abs | 1.40e-10 | 1e-3 abs | `gam_binomial_cloglog_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 predict | se, max rel | 2.53e-10 | 1e-2 rel | `gam_binomial_cloglog_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 fit | eta vs mgcv tight refit (not gated) | 1.20e-03 | reported | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 fit | eta at mgcv's sp, max rel | 8.68e-12 | 1e-8 rel | `gam_binomial_cloglog_factor_t2_reml` (tier 1, mgcv 1.9.1) |
| t2 G$P | [1, Xp] P - [1, X], max rel | 1.08e-14 | 1e-8 rel | `smoothcon_t2_cr_three` (tier 1, mgcv 1.9.1) |
| te basis | knots, max rel | 1.61e-15 | 1e-8 rel | `smoothcon_te_cr_three` (tier 1, mgcv 1.9.1) |
| te basis | X, max rel | 1.56e-14 | 1e-8 rel | `smoothcon_te_cr` (tier 1, mgcv 1.9.1) |
| te basis | S, max rel | 1.65e-14 | 1e-8 rel | `smoothcon_te_cr_three` (tier 1, mgcv 1.9.1) |
| te basis | PredictMat, max rel | 1.03e-14 | 1e-8 rel | `smoothcon_te_cr` (tier 1, mgcv 1.9.1) |
| te select | S, max rel | 3.72e-15 | 1e-8 rel | `smoothcon_te_cr_select` (tier 1, mgcv 1.9.1) |
| te select | null-space penalty, max rel | 1.56e-14 | 1e-8 rel | `smoothcon_te_cr_select` (tier 1, mgcv 1.9.1) |
| te fit | eta, max abs | 2.64e-10 | 1e-3 abs | `gam_binomial_cloglog_te_select_reml` (tier 1, mgcv 1.9.1) |
| te fit | se, max rel | 3.00e-10 | 1e-2 rel | `gam_binomial_cloglog_te_select_reml` (tier 1, mgcv 1.9.1) |
| te fit | edf, fraction of gate | 3.85e-06 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_factor_te` (tier 1, mgcv 1.9.1) |
| te predict | eta, max abs | 2.54e-10 | 1e-3 abs | `gam_binomial_cloglog_te_select_reml` (tier 1, mgcv 1.9.1) |
| te predict | se, max rel | 2.71e-10 | 1e-2 rel | `gam_binomial_cloglog_te_select_reml` (tier 1, mgcv 1.9.1) |
| te discrete | C Z, max abs | 1.06e-15 | 1e-8 rel | `bam_discrete_binomial_cloglog_te` (tier 1, mgcv 1.9.1) |
| tp by | eta, max abs | 1.76e-11 | 1e-3 abs | `gam_binomial_cloglog_tp_by_numeric_select_reml` (tier 1, mgcv 1.9.1) |
| tp by | se, max rel | 5.28e-11 | 1e-2 rel | `gam_binomial_cloglog_tp_by_numeric_select_reml` (tier 1, mgcv 1.9.1) |
| tp by | edf, fraction of gate | 2.05e-06 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_tp_by_factor_select` (tier 1, mgcv 1.9.1) |
| tp by predict | eta, max abs | 9.67e-12 | 1e-3 abs | `gam_binomial_cloglog_tp_by_numeric_select_reml` (tier 1, mgcv 1.9.1) |
| tp by predict | se, max rel | 3.24e-11 | 1e-2 rel | `gam_binomial_cloglog_tp_by_numeric_select_reml` (tier 1, mgcv 1.9.1) |
| tp by | sp, max rel (reported) | 1.11e-09 | not gated | `gam_binomial_cloglog_tp_by_numeric_select_reml` (tier 1, mgcv 1.9.1) |
| tp discrete | eta, max abs | 1.65e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_tp` (tier 1, mgcv 1.9.1) |
| tp discrete | se, max rel | 4.64e-12 | 1e-2 rel | `bam_discrete_binomial_cloglog_tp_select` (tier 1, mgcv 1.9.1) |
| tp discrete | edf, fraction of gate | 1.71e-05 | 0.05 abs or 1% | `bam_discrete_poisson_tp` (tier 1, mgcv 1.9.1) |
| tp discrete predict | eta, max abs | 2.82e-08 | 1e-3 abs | `bam_discrete_binomial_cloglog_tp` (tier 1, mgcv 1.9.1) |
| tp discrete predict | se, max rel | 2.27e-12 | 1e-2 rel | `bam_discrete_binomial_cloglog_tp_select` (tier 1, mgcv 1.9.1) |
| tp discrete | sp, max rel (reported) | 7.78e-07 | not gated | `bam_discrete_binomial_cloglog_tp_select` (tier 1, mgcv 1.9.1) |
| tp discrete frame | shift, rel | 2.88e-14 | 1e-8 rel | `bam_discrete_poisson_tp` (tier 1, mgcv 1.9.1) |
| tp discrete frame | Xu, max rel | 5.07e-15 | 1e-8 rel | `bam_discrete_poisson_tp` (tier 1, mgcv 1.9.1) |
| tp discrete summary | Chi.sq, rel | 4.21e-08 | 1e-2 rel | `bam_discrete_binomial_cloglog_tp_select` (tier 1, mgcv 1.9.1) |
| tp discrete summary | p-value, abs | 5.15e-14 | 1e-3 abs or 1% | `bam_discrete_binomial_cloglog_tp_select` (tier 1, mgcv 1.9.1) |
| tp basis (28a) | design, in mgcv's basis | 6.18e-14 | 1e-8 relative | `smoothcon_tp_k8` (tier 1, mgcv 1.9.1) |
| tp basis (28a) | penalty, in mgcv's basis | 2.98e-14 | 1e-8 relative | `smoothcon_tp_k8` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_reml | eta | 2.65e-12 | 1e-3 absolute | `gam_binomial_cloglog_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_reml | se of eta (relative) | 8.67e-12 | 1e-2 relative | `gam_binomial_cloglog_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_reml | edf per term (fraction of gate) | 1.66e-09 | 1.0 | `gam_binomial_cloglog_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_reml | eta, new data | 4.21e-12 | 1e-3 absolute | `gam_binomial_cloglog_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_reml | se of eta, new data (relative) | 1.32e-11 | 1e-2 relative | `gam_binomial_cloglog_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_poisson_tp_reml | eta | 4.01e-12 | 1e-3 absolute | `gam_poisson_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_poisson_tp_reml | se of eta (relative) | 1.91e-11 | 1e-2 relative | `gam_poisson_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_poisson_tp_reml | edf per term (fraction of gate) | 2.20e-09 | 1.0 | `gam_poisson_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_poisson_tp_reml | eta, new data | 4.71e-12 | 1e-3 absolute | `gam_poisson_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_poisson_tp_reml | se of eta, new data (relative) | 1.81e-11 | 1e-2 relative | `gam_poisson_tp_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_select_reml | eta | 7.23e-12 | 1e-3 absolute | `gam_binomial_cloglog_tp_select_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_select_reml | se of eta (relative) | 1.28e-10 | 1e-2 relative | `gam_binomial_cloglog_tp_select_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_select_reml | edf per term (fraction of gate) | 7.90e-09 | 1.0 | `gam_binomial_cloglog_tp_select_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_select_reml | eta, new data | 8.20e-12 | 1e-3 absolute | `gam_binomial_cloglog_tp_select_reml` (tier 1, mgcv 1.9.1) |
| gam_binomial_cloglog_tp_select_reml | se of eta, new data (relative) | 6.79e-11 | 1e-2 relative | `gam_binomial_cloglog_tp_select_reml` (tier 1, mgcv 1.9.1) |
| tp knots basis | design, in mgcv's basis, rel | 2.08e-11 | 1e-8 relative | `smoothcon_tp_k8_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots basis | penalty, in mgcv's basis, rel | 1.82e-10 | 1e-8 relative | `smoothcon_tp_k8_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots basis | shift, rel | 7.36e-16 | 1e-8 relative | `smoothcon_tp_k8_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots basis | Xu (unique shifted knots), rel | 6.81e-16 | 1e-8 relative | `smoothcon_tp_k8_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots | shift, rel | 1.09e-15 | 1e-8 relative | `bam_discrete_binomial_cloglog_tp_by_numeric_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots | Xu, rel | 8.40e-16 | 1e-8 relative | `bam_discrete_binomial_cloglog_tp_by_numeric_knots_many` (tier 1, mgcv 1.9.1) |
| tp knots | eta, max abs | 7.04e-12 | 1e-3 abs | `gam_binomial_cloglog_tp_by_numeric_knots_many_reml` (tier 1, mgcv 1.9.1) |
| tp knots | se, max rel | 2.22e-11 | 1e-2 rel | `gam_binomial_cloglog_tp_knots_many_reml` (tier 1, mgcv 1.9.1) |
| tp knots | edf, fraction of gate | 2.40e-05 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_tp_eight_values` (tier 1, mgcv 1.9.1) |
| tp knots predict | eta, max abs | 7.25e-12 | 1e-3 abs | `gam_binomial_cloglog_tp_knots_many_reml` (tier 1, mgcv 1.9.1) |
| tp knots predict | se, max rel | 2.22e-11 | 1e-2 rel | `gam_binomial_cloglog_tp_knots_many_reml` (tier 1, mgcv 1.9.1) |
| ts by | eta, max abs | 6.98e-11 | 1e-3 abs | `gam_binomial_cloglog_ts_by_factor_reml` (tier 1, mgcv 1.9.1) |
| ts by | se, max rel | 1.41e-10 | 1e-2 rel | `gam_binomial_cloglog_ts_by_factor_reml` (tier 1, mgcv 1.9.1) |
| ts by | edf, fraction of gate | 3.78e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_ts_by_numeric_select` (tier 1, mgcv 1.9.1) |
| ts by predict | eta, max abs | 7.39e-11 | 1e-3 abs | `gam_binomial_cloglog_ts_by_factor_reml` (tier 1, mgcv 1.9.1) |
| ts by predict | se, max rel | 1.17e-10 | 1e-2 rel | `gam_binomial_cloglog_ts_by_factor_reml` (tier 1, mgcv 1.9.1) |
| ts by | sp, max rel (reported) | 1.53e-09 | not gated | `gam_binomial_cloglog_ts_by_factor_reml` (tier 1, mgcv 1.9.1) |
| ts basis (32a) | design, in mgcv's basis | 6.18e-14 | 1e-8 relative | `smoothcon_ts_k8` (tier 1, mgcv 1.9.1) |
| ts basis (32a) | penalty, in mgcv's basis | 3.09e-14 | 1e-8 relative | `smoothcon_ts_k8` (tier 1, mgcv 1.9.1) |
| ts fit | eta, max abs | 2.75e-12 | 1e-3 abs | `gam_binomial_cloglog_ts_reml` (tier 1, mgcv 1.9.1) |
| ts fit | se, max rel | 8.84e-12 | 1e-2 rel | `gam_binomial_cloglog_ts_select_reml` (tier 1, mgcv 1.9.1) |
| ts fit | edf, fraction of gate | 6.40e-08 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_ts` (tier 1, mgcv 1.9.1) |
| ts predict | eta, max abs | 4.24e-12 | 1e-3 abs | `gam_binomial_cloglog_ts_reml` (tier 1, mgcv 1.9.1) |
| ts predict | se, max rel | 1.31e-11 | 1e-2 rel | `gam_binomial_cloglog_ts_select_reml` (tier 1, mgcv 1.9.1) |
| ts fit | sp, max rel (reported) | 8.06e-11 | not gated | `gam_binomial_cloglog_ts_select_reml` (tier 1, mgcv 1.9.1) |
| ts discrete frame | shift, rel | 5.44e-16 | 1e-8 rel | `bam_discrete_binomial_cloglog_ts` (tier 1, mgcv 1.9.1) |
| ts discrete frame | Xu, max rel | 6.98e-16 | 1e-8 rel | `bam_discrete_binomial_cloglog_ts` (tier 1, mgcv 1.9.1) |
| ts discrete summary | Chi.sq, rel | 3.57e-14 | 1e-2 rel | `bam_discrete_binomial_cloglog_ts` (tier 1, mgcv 1.9.1) |
| ts discrete summary | p-value, abs | 0.00e+00 | 1e-3 abs or 1% | `bam_discrete_binomial_cloglog_ts` (tier 1, mgcv 1.9.1) |
| unused levels | eta, max abs | 1.18e-11 | 1e-3 abs | `gam_binomial_cloglog_unused_levels_reml` (tier 1, mgcv 1.9.1) |
| unused levels | se, max rel | 2.01e-11 | 1e-2 rel | `gam_binomial_cloglog_unused_levels_reml` (tier 1, mgcv 1.9.1) |
| unused levels | edf, fraction of gate | 2.27e-07 | 0.05 abs or 1% | `bam_discrete_binomial_cloglog_unused_levels` (tier 1, mgcv 1.9.1) |
| unused levels predict | eta, max abs | 1.86e-11 | 1e-3 abs | `gam_binomial_cloglog_unused_levels_reml` (tier 1, mgcv 1.9.1) |
| unused levels predict | se, max rel | 1.76e-11 | 1e-2 rel | `gam_binomial_cloglog_unused_levels_reml` (tier 1, mgcv 1.9.1) |
| vcov | names, count differing | 0.00e+00 | exact (0) | `bam_discrete_exit_vcov` (tier 1, mgcv 1.9.1) |
| vcov | Vp diagonal, max rel | 7.12e-06 | 1% rel | `bam_discrete_exit_vcov` (tier 1, mgcv 1.9.1) |
| vcov | Ve diagonal, max rel | 3.58e-05 | 1% rel | `bam_discrete_exit_vcov` (tier 1, mgcv 1.9.1) |
