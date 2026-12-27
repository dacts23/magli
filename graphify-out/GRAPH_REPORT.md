# Graph Report - magli  (2026-12-26)

## Corpus Check
- 95 files · ~255,940 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1958 nodes · 5200 edges · 84 communities (65 shown, 19 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 213 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `78203b86`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- generate_dashboard_data.py
- _diagnostics.py
- eilers/_gam.py
- GitHub Pages CI/CD Workflow
- GAMCore
- resolve_family
- eilers/__init__.py
- _SplineTerm
- PyPI Release Workflow
- .gridsearch
- steps
- test_wood_unknown_scale_quasi_vs_r.py
- _prediction.py
- test_eilers_features.py
- Link
- test_api_parity.py
- app.mjs
- _mgcv_harness.py
- ._fitted_state
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- test_posterior_simulation.py
- magli: Generalized Additive Models (GAMs) in Python
- ndarray
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- test_wood_preml_gamma_and_proba.py
- _pirls.py
- Review Focus
- wood/_terms.py
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _pirls.py
- plot_gamcore_decomposition
- _FactorTerm
- _validation.py
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_wood_multivariate_tp_vs_r.py
- _gridsearch.py
- test_dashboard_data.py
- test_blind_spot_parity.py
- build_tp_basis
- _validate_scale
- test_pandas_na_and_missing_predict_vs_mgcv
- numpy
- test_noncanonical_and_twocol_vs_r.py
- _base.py
- test_audit7_fixed_cases_vs_r
- ndarray
- _SimpleTable
- _smooths.py
- test_wood_factor_smooth_vs_r.py
- wood/_gam.py
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- test_wood_poisson_vs_r.py
- _require_bool
- test_eilers_logistic_vs_pygam.py
- test_family_prediction.py
- _psum_chisq
- test_eilers_unknown_scale_quasi_vs_pygam.py
- test_wood_logistic_vs_r.py
- LinGAM
- _GAMBase
- _pirls.py
- _WoodTensorTerm
- ArrayLike
- test_family_inference.py
- test_audit8_fixes_vs_r
- build_smooth_basis
- Family
- test_audit12_fixes_vs_r
- test_all_bases_reml_and_gcv_vs_r
- test_mgcv_harness.py
- _TermsPrediction
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- predict_smooth_basis
- test_audit13_fixes_vs_r
- ndarray

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 137 edges
2. `_GAMBase` - 78 edges
3. `resolve_family()` - 42 edges
4. `Family` - 41 edges
5. `_require_int()` - 36 edges
6. `fit_wood_engine()` - 36 edges
7. `run_r_gam()` - 35 edges
8. `fit_wood_family_engine()` - 34 edges
9. `LinGAM` - 30 edges
10. `LinGAM` - 30 edges

## Surprising Connections (you probably didn't know these)
- `Changes` --references--> `_pirls_factors()`  [INFERRED]
  ROADMAP.md → src/magli/eilers/_solver.py
- `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)` --references--> `main()`  [INFERRED]
  ROADMAP.md → docs/generate_dashboard_data.py
- `Required methods per `Link` and `Family`` --references--> `Family`  [INFERRED]
  ROADMAP.md → src/magli/_families.py
- `Companion Usability Track *(done in v2.5.0)*` --references--> `parse_formula()`  [INFERRED]
  ROADMAP.md → src/magli/_formula.py
- `Mathematical core (Wood 2011, Section 2–3)` --references--> `_ml_range_logdet_and_inv()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_criteria.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (84 total, 19 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.05
Nodes (15): data_and_r(), test_audit11_fixes_vs_r(), test_audit4_fixed_cases_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_audit9_fixes_vs_r(), test_check_and_anova_vs_r(), test_predict_terms_and_se_fit_vs_r() (+7 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.26
Nodes (10): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+2 more)

### Community 2 - "_diagnostics.py"
Cohesion: 0.14
Nodes (8): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result(), _term_contribution_without_by()

### Community 3 - "eilers/_gam.py"
Cohesion: 0.13
Nodes (16): _eval_k_combo(), _assemble_penalty_from_bases(), _eval_k_combo(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _pirls_factors() (+8 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "GAMCore"
Cohesion: 0.14
Nodes (5): _compute_eilers_term_tests(), _fit_family(), _prepare_fit_inputs(), GAMCore, _is_constant_response()

### Community 6 - "resolve_family"
Cohesion: 0.16
Nodes (23): resolve_family(), test_binomial_deviance_and_aic_match_r(), test_binomial_loglik_matches_r_glm(), test_cloglog_extreme_eta_score_and_derivs(), test_deviance_loglik_finite_at_boundary_mu(), test_deviance_resids_nonnegative_and_matches_r(), test_gamma_invgauss_quasi_ls_and_null_match_r(), test_gamma_invgauss_quasi_validation_stirling_and_domain() (+15 more)

### Community 7 - "eilers/__init__.py"
Cohesion: 0.07
Nodes (6): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function()

### Community 8 - "_SplineTerm"
Cohesion: 0.06
Nodes (16): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, b_spline_basis(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty() (+8 more)

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - ".gridsearch"
Cohesion: 0.09
Nodes (6): Restricted Maximum Likelihood (REML) Criterion, _resolve_weights_arg(), _compile_single_copy(), _finalize_gridsearch_best(), GAMCore, _resolve_wood_k_grids()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "test_wood_unknown_scale_quasi_vs_r.py"
Cohesion: 0.19
Nodes (14): _datasets(), _is_na(), _pack_r_script(), _r_invgauss(), test_adversarial_edge_cases_vs_mgcv(), test_analytic_gradient_matches_fd(), test_complex_multi_term_gamma_model_vs_mgcv(), test_fixed_scale_override_vs_mgcv() (+6 more)

### Community 13 - "_prediction.py"
Cohesion: 0.14
Nodes (15): compute_intervals(), _draw_centered_mvnorm(), _eval_lpmatrix_and_eta(), partial_dependence_aligned(), partial_dependence_model(), posterior_samples_model(), predict_aligned(), predict_terms() (+7 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.05
Nodes (21): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning() (+13 more)

### Community 15 - "Link"
Cohesion: 0.29
Nodes (7): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link, _norm_pdf()

### Community 16 - "test_api_parity.py"
Cohesion: 0.04
Nodes (40): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots() (+32 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_mgcv_harness.py"
Cohesion: 0.12
Nodes (8): _json_default(), _parse_json(), _r_prelude(), run_r_raw(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r(), test_tensor_interaction_ti_vs_r(), test_tensor_product_vs_r()

### Community 19 - "._fitted_state"
Cohesion: 0.10
Nodes (5): Scope and Intentional Differences from R `mgcv` and `pygam`, Changes, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*, Verification (Phase 1), Verification (Phase 3)

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "test_posterior_simulation.py"
Cohesion: 0.13
Nodes (12): _fit_model(), _make_family_dataset(), _TableStub, test_edge_cases_and_guards(), test_poisson_simulate_large_offset_no_overflow(), test_posterior_samples_freq_and_unconditional(), test_posterior_samples_moments_and_reproducibility(), test_posterior_simultaneous_and_simulate_vs_r_mgcv() (+4 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (16): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), 3. Logistic GAM (Binary 0/1 Response, Logit Link), 4. Poisson GAM (Count Response, Log Link & Exposure Offset), 5. Gamma GAM (Positive Skewed Response, Default Log Link), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/) (+8 more)

### Community 30 - "test_wood_preml_gamma_and_proba.py"
Cohesion: 0.18
Nodes (17): _assert_mgcv_parity(), _build_design(), _central_fd_grad(), _make_datasets(), test_gaussian_preml_pml_analytic_grad_vs_fd(), _eval(), test_nongaussian_gamma_analytic_grad_vs_fd(), test_nongaussian_preml_pml_analytic_grad_vs_fd() (+9 more)

### Community 31 - "_pirls.py"
Cohesion: 0.11
Nodes (15): _assemble_vc_and_edf2(), _assess_fit_degeneracy(), _compute_outer_inference(), _compute_term_tests(), _edf2_per_coef(), _build_unit_penalty(), _default_optimizer_info(), _degenerate_term_tests() (+7 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "wood/_terms.py"
Cohesion: 0.11
Nodes (13): _tp_default_k(), _tp_default_m(), _tp_null_dim(), apply_side_constraints(), _augment_smooth_matrix(), _dependent_smooth_columns(), _drop_smooth_columns(), _marginal_null_dim() (+5 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (18): test_all_univariate_bases(), test_audit12_wood_fixes(), test_audit13_wood_fixes(), test_audit_cc_boundary_knots_and_nan_solver(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_multi_penalty_reml_and_gcv() (+10 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_pirls.py"
Cohesion: 0.11
Nodes (14): _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _overlap_log_det_and_grad(), _penalty_log_det_and_grad(), _preml_score_and_grad(), _reml_score_and_grad() (+6 more)

### Community 38 - "plot_gamcore_decomposition"
Cohesion: 0.18
Nodes (8): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors(), _shade_extrap()

### Community 39 - "_FactorTerm"
Cohesion: 0.14
Nodes (3): instantiate_terms(), _FactorTerm, _LinearTerm

### Community 40 - "_validation.py"
Cohesion: 0.10
Nodes (12): _check_unique_keys(), _detect_table_cat_cols(), _expand_per_axis(), _is_factor_column(), _is_missing_scalar(), _is_na_sentinel(), _missing_mask(), _normalize_wood_method() (+4 more)

### Community 43 - "test_wood_multivariate_tp_vs_r.py"
Cohesion: 0.18
Nodes (12): _assert_gam_matches_r(), _make_2d_data(), _TableStub, test_2d_default_k_and_ubre_vs_r(), test_2d_tp_explicit_knots_projection_vs_r(), test_2d_tp_extra_families_vs_r(), test_2d_tp_nongaussian_families_vs_r(), test_2d_tp_ts_all_methods_vs_r() (+4 more)

### Community 44 - "_gridsearch.py"
Cohesion: 0.13
Nodes (21): _precompute_k(), _apply_gridsearch_winner(), _build_2d_lam_combos(), build_combos(), build_k_combos(), build_lam_combos(), _build_nested_lam_combos(), check_nonempty_nested() (+13 more)

### Community 45 - "test_dashboard_data.py"
Cohesion: 0.23
Nodes (7): _assert_close_tree(), _assert_finite(), test_committed_dashboard_json_matches_generator(), test_eilers_basis_reconstructs_the_magli_partial_effect(), test_generation_is_deterministic(), test_guides_have_finite_datasets_and_required_states(), test_wood_reml_curve_contains_real_fitted_states()

### Community 46 - "test_blind_spot_parity.py"
Cohesion: 0.08
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 47 - "build_tp_basis"
Cohesion: 0.11
Nodes (11): build_tp_basis(), _eta_1d(), _eta_nd(), _eta_nd_matmul(), _finalize_tp_basis(), _top_k_eig(), _tp_poly_exponents(), _rec() (+3 more)

### Community 48 - "_validate_scale"
Cohesion: 0.16
Nodes (6): build_summary_dict(), _recompute_smooth_tests_for_dispersion(), _render_summary(), _term_rows(), _validate_scale(), wood_test_stat()

### Community 50 - "numpy"
Cohesion: 0.06
Nodes (65): run_r(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit(), test_2d_tp_structured_grid_subsampling_vs_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv() (+57 more)

### Community 51 - "test_noncanonical_and_twocol_vs_r.py"
Cohesion: 0.16
Nodes (13): _datasets(), test_cloglog_high_eta_offset_y0_vs_mgcv(), test_eilers_noncanonical_links_and_gridsearch_vs_r(), test_gaussian_inverse_negative_y_with_zero_vs_mgcv(), test_gaussian_noncanonical_fixed_scale_vs_mgcv(), test_large_eta_links_vs_mgcv(), test_noncanonical_analytic_gradient_matches_fd(), test_saturated_gaussian_noncanonical_reports_nan_tests_vs_mgcv() (+5 more)

### Community 52 - "_base.py"
Cohesion: 0.20
Nodes (6): plot_diagnostics(), _extract_table_columns(), _replace_na_sentinels(), _validate_weights(), _validate_xyw(), _validate_y()

### Community 54 - "ndarray"
Cohesion: 0.14
Nodes (11): build_cc_basis(), build_cp_basis(), build_cr_basis(), _c_spline_des(), _cwrap(), _eval_cc_basis(), _eval_cr_basis(), _get_cr_FS() (+3 more)

### Community 56 - "_smooths.py"
Cohesion: 0.20
Nodes (5): build_bs_basis(), build_ps_basis(), _nat_param(), _spline_design(), _uniform_knots_from_bounds()

### Community 57 - "test_wood_factor_smooth_vs_r.py"
Cohesion: 0.14
Nodes (29): _eval_ast(), _flatten_plus(), parse_formula(), _unwrap_factor_call(), _compare_vs_r(), _make_data(), _obj_matrix(), test_autodetect_factor_by_and_continuous_by_preserved() (+21 more)

### Community 58 - "wood/_gam.py"
Cohesion: 0.10
Nodes (8): GammaGAM, InvGaussGAM, LogisticGAM, PoissonGAM, _default_spline_m_1d(), expand_and_compile_wood_terms(), instantiate_wood_terms(), _WoodFactorTerm

### Community 59 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.14
Nodes (13): Changes, Completed, Intentional Differences to Document Up Front, Open, Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log PIRLS + analytic UBRE: done; GCV, other families, P-REML/P-ML open)*, Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*, Recommended Execution Order & Milestones (+5 more)

### Community 60 - "test_wood_poisson_vs_r.py"
Cohesion: 0.20
Nodes (8): _assert_fixed_match(), _assert_free_match(), r_poisson_suite(), test_analytic_gradient_matches_finite_differences(), test_fixed_sp_vs_mgcv(), test_free_sp_vs_mgcv(), test_small_exposure_tiny_mu_parity_vs_mgcv(), test_stress_usability_and_guards()

### Community 62 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.12
Nodes (11): _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_logistic_gam_multiterm_weights_offset(), test_outlier_offset_matches_r_mgcv() (+3 more)

### Community 63 - "test_family_prediction.py"
Cohesion: 0.21
Nodes (9): _fit_logistic(), test_confidence_intervals_on_link_scale(), test_predict_response_and_se_match_mgcv_delta_method(), test_predict_response_matches_pygam_fixed_lam(), test_prediction_intervals_raise_for_binomial(), test_residual_types_match_r_glm(), test_saturated_mu_residuals_use_eta_and_clipped_variance(), test_working_residuals_are_nan_on_zero_weight_rows() (+1 more)

### Community 64 - "_psum_chisq"
Cohesion: 0.13
Nodes (10): _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r(), wood_re_test() (+2 more)

### Community 65 - "test_eilers_unknown_scale_quasi_vs_pygam.py"
Cohesion: 0.28
Nodes (6): _datasets(), test_eilers_gamma_shape_constraints_weights_offsets_and_f_stat(), test_eilers_nonlog_gamma_and_default_invgauss_gridsearch_vs_r(), test_eilers_quasibinomial_quasipoisson_and_edge_cases(), test_gamma_gam_matches_pygam_and_gridsearch(), test_invgauss_gam_log_matches_pygam_and_default_matches_r()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.08
Nodes (16): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_invalid_y_raises_value_error() (+8 more)

### Community 67 - "LinGAM"
Cohesion: 0.06
Nodes (14): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, Simon Wood Penalized Regression Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), GammaGAM, InvGaussGAM (+6 more)

### Community 68 - "_GAMBase"
Cohesion: 0.08
Nodes (4): Formula Syntax, Companion Usability Track *(done in v2.5.0)*, Verification (Phase 2), _GAMBase

### Community 69 - "_pirls.py"
Cohesion: 0.13
Nodes (13): _assemble_penalty(), _eval_wood_family_criterion(), fit_wood_family_engine(), _eval(), _eval_fixed_phi(), _gcv_ubre_family_score_and_grad(), _laplace_outer_inference(), _laplace_reml_score_and_grad() (+5 more)

### Community 70 - "_WoodTensorTerm"
Cohesion: 0.22
Nodes (4): absorb_sum_to_zero_constraint(), _apply_tensor_select_and_sp(), _factor_by_mask(), _WoodTensorTerm

### Community 72 - "test_family_inference.py"
Cohesion: 0.24
Nodes (12): _make_glm_data(), _make_smooth_data(), test_anova_defaults_to_chisq_for_binomial(), test_check_basis_dim_uses_deviance_residuals_for_binomial(), test_deviance_explained_and_null_deviance_match_r_glm(), test_influence_and_cooks_match_r_glm(), test_loglik_aic_match_pygam_fixed_lam(), test_loglik_aic_match_r_glm() (+4 more)

### Community 74 - "build_smooth_basis"
Cohesion: 0.22
Nodes (4): build_smooth_basis(), test_cs_canonical_null_space_shrinkage(), test_m_option_validated_and_coerced(), test_wood_audit2_optimizer_re_and_knots_guards()

### Community 75 - "Family"
Cohesion: 0.10
Nodes (11): _binomial_lchoose(), _cloglog_q_terms(), Family, p_score(), score(), _gamma_ls_terms(), _inv_mills_pos(), _probit_q_terms() (+3 more)

### Community 78 - "test_mgcv_harness.py"
Cohesion: 0.40
Nodes (3): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors()

### Community 80 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 85 - "predict_smooth_basis"
Cohesion: 0.14
Nodes (7): build_fs_basis(), _eta_1d_matmul(), _eval_tp_poly(), _pair_m(), predict_fs_basis(), predict_smooth_basis(), test_audit7_pair_m_and_re_min_k()

### Community 94 - "ndarray"
Cohesion: 0.15
Nodes (8): rescale_penalty(), _append_select_null_penalty(), _apply_by_and_constraint(), _apply_spline_select_and_sp(), _by_allows_constraint(), _cached_columns(), _factor_levels(), _WoodSplineTerm

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 737 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **19 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `LinGAM`, `eilers/_gam.py`, `GAMCore`, `wood/_gam.py`, `ArrayLike`, `.gridsearch`, `._fitted_state`, `_base.py`, `ndarray`, `_require_bool`?**
  _High betweenness centrality (0.096) - this node is a cross-community bridge._
- **What connects `magli`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.05365402405180388 - nodes in this community are weakly interconnected._
- **Why does `magli: Generalized Additive Models (GAMs) in Python` connect `magli: Generalized Additive Models (GAMs) in Python` to `ndarray`, `._fitted_state`, `_GAMBase`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Should `_diagnostics.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1383399209486166 - nodes in this community are weakly interconnected._
- **Why does `solve_pirls_family()` connect `eilers/_gam.py` to `GAMCore`, `Family`, `_gridsearch.py`, `numpy`, `_smooths.py`, `test_eilers_logistic_vs_pygam.py`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Should `eilers/_gam.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12834224598930483 - nodes in this community are weakly interconnected._