# Graph Report - magli  (2026-12-26)

## Corpus Check
- 92 files · ~239,401 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1748 nodes · 4537 edges · 103 communities (64 shown, 39 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 203 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e7e4f8fd`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- generate_dashboard_data.py
- _validate_xyw
- LinGAM
- GitHub Pages CI/CD Workflow
- _require_int
- resolve_family
- wood/__init__.py
- b_spline_basis
- PyPI Release Workflow
- plot_gamcore_decomposition
- steps
- test_wood_unknown_scale_quasi_vs_r.py
- _diagnostics.py
- test_eilers_features.py
- GAMCore
- test_api_parity.py
- app.mjs
- test_eilers_logistic_vs_pygam.py
- Any
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- test_family_inference.py
- magli: Generalized Additive Models (GAMs) in Python
- ndarray
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- test_wood_preml_gamma_and_proba.py
- _prediction.py
- Review Focus
- test_pandas_na_and_missing_predict_vs_mgcv
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _criteria.py
- _solver.py
- _FactorTerm
- ndarray
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- eilers/_gam.py
- _gridsearch.py
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- _SplineTerm
- warnings
- Family
- _GAMBase
- numpy
- test_noncanonical_and_twocol_vs_r.py
- test_wood_poisson_vs_r.py
- _mgcv_harness.py
- _smooths.py
- fit_wood_engine
- _psum_chisq
- parse_formula
- Any
- instantiate_wood_terms
- predict_smooth_basis
- Scope and Intentional Differences from R `mgcv` and `pygam`
- Link
- test_family_prediction.py
- build_summary_dict
- test_wood_logistic_vs_r.py
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- b_spline_basis
- _pirls.py
- _SimpleTable
- test_usability_features.py
- build_tp_basis
- test_predict_wrong_1d_length_raises_value_error
- wood/_lingam.py
- _families.py
- _family_fit.py
- test_smoothcon_basis_and_penalty_vs_r
- 13_eilers_vs_wood_comparison.py
- _assess_fit_degeneracy
- 14_wood_basis_decomposition_plots.py
- 15_eilers_basis_decomposition_plots.py
- test_weights_both_backends
- 04_shape_constraints.py
- test_check_and_anova_both_backends
- test_audit7_validation_check_and_plots
- test_directional_shape_constraints_enforced
- test_bspline_linear_extrapolation
- test_eilers_vs_pygam_parity
- test_weighted_loglikelihood_includes_log_weights
- test_eilers_constrained_small_scale
- test_eilers_huge_lam_and_gridsearch_flat_and_tensor_orders
- test_eilers_constrained_and_high_lam_noise_pvalues
- wood/_terms.py
- test_nan_input_validation
- test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam
- test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests
- test_audit8_constrained_gridsearch_and_tiny_scale
- test_deviance_explained_accuracy
- test_audit12_eilers_gridsearch_fallback_and_dedup
- test_audit13_eilers_constrained_gridsearch_fallback
- test_eilers_gridsearch_diagonal_and_design_space

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 121 edges
2. `_GAMBase` - 75 edges
3. `resolve_family()` - 42 edges
4. `Family` - 39 edges
5. `run_r_gam()` - 35 edges
6. `fit_wood_family_engine()` - 34 edges
7. `fit_wood_engine()` - 31 edges
8. `_require_int()` - 30 edges
9. `escapeHtml()` - 27 edges
10. `mountVisual()` - 27 edges

## Surprising Connections (you probably didn't know these)
- `Changes` --references--> `_pirls_factors()`  [INFERRED]
  ROADMAP.md → src/magli/eilers/_solver.py
- `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)` --references--> `main()`  [INFERRED]
  ROADMAP.md → docs/generate_dashboard_data.py
- `Required methods per `Link` and `Family`` --references--> `Family`  [INFERRED]
  ROADMAP.md → src/magli/_families.py
- `Companion Usability Track *(done in v2.5.0)*` --references--> `parse_formula()`  [INFERRED]
  ROADMAP.md → src/magli/_formula.py
- `Changes` --references--> `_solve_penalized_system()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_criteria.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (103 total, 39 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.04
Nodes (33): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+25 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.14
Nodes (17): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+9 more)

### Community 2 - "_validate_xyw"
Cohesion: 0.12
Nodes (7): _resolve_weights_arg(), _validate_weights(), _validate_xyw(), _validate_y(), _finalize_gridsearch_best(), GAMCore, test_audit11_edge_case_validation()

### Community 3 - "LinGAM"
Cohesion: 0.07
Nodes (10): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM (+2 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "_require_int"
Cohesion: 0.09
Nodes (10): GammaGAM, InvGaussGAM, LogisticGAM, PoissonGAM, _expand_per_axis(), _require_bool(), _require_int(), _require_nonneg_float() (+2 more)

### Community 6 - "resolve_family"
Cohesion: 0.16
Nodes (23): resolve_family(), test_binomial_deviance_and_aic_match_r(), test_binomial_loglik_matches_r_glm(), test_cloglog_extreme_eta_score_and_derivs(), test_deviance_loglik_finite_at_boundary_mu(), test_deviance_resids_nonnegative_and_matches_r(), test_gamma_invgauss_quasi_ls_and_null_match_r(), test_gamma_invgauss_quasi_validation_stirling_and_domain() (+15 more)

### Community 7 - "wood/__init__.py"
Cohesion: 0.08
Nodes (3): sigmoid(), _concrete_demo(), test_lingam_conflicting_aliases_and_1d_feature_names()

### Community 8 - "b_spline_basis"
Cohesion: 0.11
Nodes (8): circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty(), instantiate_terms(), _TensorTerm, _kron_sum(), test_solve_pirls_direct()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "plot_gamcore_decomposition"
Cohesion: 0.17
Nodes (9): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+1 more)

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "test_wood_unknown_scale_quasi_vs_r.py"
Cohesion: 0.20
Nodes (13): _datasets(), _is_na(), _pack_r_script(), _r_invgauss(), test_adversarial_edge_cases_vs_mgcv(), test_analytic_gradient_matches_fd(), test_complex_multi_term_gamma_model_vs_mgcv(), test_fixed_scale_override_vs_mgcv() (+5 more)

### Community 13 - "_diagnostics.py"
Cohesion: 0.13
Nodes (8): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result(), _term_contribution_without_by()

### Community 14 - "test_eilers_features.py"
Cohesion: 0.20
Nodes (4): test_eilers_audit2_2d_lam_pinning(), test_eilers_edof_per_coef_and_wood_summary_pvalues(), test_eilers_gridsearch_partial_validation_and_parallel(), test_eilers_n_less_than_m_and_custom_gamma()

### Community 16 - "test_api_parity.py"
Cohesion: 0.07
Nodes (13): test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit12_plotting_categories_and_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit_fixes_comprehensive(), test_audit_object_complex_diag_r2_and_lingam_predict(), test_gamcore_lifecycle_and_methods(), test_gridsearch_both_backends() (+5 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.12
Nodes (11): _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_logistic_gam_multiterm_weights_offset(), test_outlier_offset_matches_r_mgcv() (+3 more)

### Community 19 - "Any"
Cohesion: 0.08
Nodes (4): Formula Syntax, Companion Usability Track *(done in v2.5.0)*, Verification (Phase 2), _active_x()

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "test_family_inference.py"
Cohesion: 0.24
Nodes (12): _make_glm_data(), _make_smooth_data(), test_anova_defaults_to_chisq_for_binomial(), test_check_basis_dim_uses_deviance_residuals_for_binomial(), test_deviance_explained_and_null_deviance_match_r_glm(), test_influence_and_cooks_match_r_glm(), test_loglik_aic_match_pygam_fixed_lam(), test_loglik_aic_match_r_glm() (+4 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (16): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), 3. Logistic GAM (Binary 0/1 Response, Logit Link), 4. Poisson GAM (Count Response, Log Link & Exposure Offset), 5. Gamma GAM (Positive Skewed Response, Default Log Link), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/) (+8 more)

### Community 30 - "test_wood_preml_gamma_and_proba.py"
Cohesion: 0.18
Nodes (17): _assert_mgcv_parity(), _build_design(), _central_fd_grad(), _make_datasets(), test_gaussian_preml_pml_analytic_grad_vs_fd(), _eval(), test_nongaussian_gamma_analytic_grad_vs_fd(), test_nongaussian_preml_pml_analytic_grad_vs_fd() (+9 more)

### Community 31 - "_prediction.py"
Cohesion: 0.12
Nodes (10): compute_intervals(), partial_dependence_aligned(), partial_dependence_model(), predict_aligned(), predict_terms(), select_term_indices(), _TermsPrediction, _iter_1d() (+2 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (20): test_all_univariate_bases(), test_audit12_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_audit_cc_boundary_knots_and_nan_solver(), test_cs_canonical_null_space_shrinkage(), test_cyclic_bases_reject_small_k(), test_gcv_method(), test_m_option_validated_and_coerced() (+12 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_criteria.py"
Cohesion: 0.14
Nodes (13): _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _overlap_log_det_and_grad(), _penalty_log_det_and_grad(), _preml_score_and_grad(), _reml_score_and_grad() (+5 more)

### Community 38 - "_solver.py"
Cohesion: 0.18
Nodes (11): _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _pirls_factors(), _solve_constrained(), _solve_constrained_grid(), solve_pirls() (+3 more)

### Community 39 - "_FactorTerm"
Cohesion: 0.16
Nodes (3): _FactorTerm, _LinearTerm, _Term

### Community 40 - "ndarray"
Cohesion: 0.23
Nodes (5): _append_select_null_penalty(), _apply_by_and_constraint(), _by_allows_constraint(), _cached_columns(), _WoodSplineTerm

### Community 43 - "eilers/_gam.py"
Cohesion: 0.17
Nodes (10): _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _precompute_k(), _init_constrained_coef(), _precompute_penalty_bases() (+2 more)

### Community 44 - "_gridsearch.py"
Cohesion: 0.19
Nodes (14): _assemble_penalty_from_bases(), build_combos(), build_k_combos(), build_lam_combos(), check_nonempty_nested(), expand_partial_grids(), normalize_nested_grids(), _precompute_penalty_bases() (+6 more)

### Community 45 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.16
Nodes (9): Changes, Completed, Intentional Differences to Document Up Front, Open, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*, Recommended Execution Order & Milestones, Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity) (+1 more)

### Community 46 - "_SplineTerm"
Cohesion: 0.20
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 47 - "warnings"
Cohesion: 0.16
Nodes (12): _poisson_data(), test_exposure_offset_and_weights_vs_pygam_and_r(), test_fixed_lam_matches_pygam(), test_gridsearch_ubre_matches_pygam_and_parallel(), test_shape_constraints_monotonic_and_convex(), test_summary_anova_intervals_zero_y_and_api_guards(), _datasets(), test_eilers_gamma_shape_constraints_weights_offsets_and_f_stat() (+4 more)

### Community 48 - "Family"
Cohesion: 0.22
Nodes (4): Family, p_score(), score(), _weighted_logsumexp()

### Community 50 - "numpy"
Cohesion: 0.06
Nodes (65): run_r(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv() (+57 more)

### Community 51 - "test_noncanonical_and_twocol_vs_r.py"
Cohesion: 0.16
Nodes (13): _datasets(), test_cloglog_high_eta_offset_y0_vs_mgcv(), test_eilers_noncanonical_links_and_gridsearch_vs_r(), test_gaussian_inverse_negative_y_with_zero_vs_mgcv(), test_gaussian_noncanonical_fixed_scale_vs_mgcv(), test_large_eta_links_vs_mgcv(), test_noncanonical_analytic_gradient_matches_fd(), test_saturated_gaussian_noncanonical_reports_nan_tests_vs_mgcv() (+5 more)

### Community 52 - "test_wood_poisson_vs_r.py"
Cohesion: 0.20
Nodes (8): _assert_fixed_match(), _assert_free_match(), r_poisson_suite(), test_analytic_gradient_matches_finite_differences(), test_fixed_sp_vs_mgcv(), test_free_sp_vs_mgcv(), test_small_exposure_tiny_mu_parity_vs_mgcv(), test_stress_usability_and_guards()

### Community 53 - "_mgcv_harness.py"
Cohesion: 0.18
Nodes (7): _json_default(), mgcv_info(), _parse_json(), _r_prelude(), run_r_raw(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors()

### Community 54 - "_smooths.py"
Cohesion: 0.12
Nodes (16): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des(), _cwrap() (+8 more)

### Community 55 - "fit_wood_engine"
Cohesion: 0.12
Nodes (10): Changes, Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log PIRLS + analytic UBRE: done; GCV, other families, P-REML/P-ML open)*, fit_wood_engine(), _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt(), test_audit13_wood_fixes() (+2 more)

### Community 56 - "_psum_chisq"
Cohesion: 0.14
Nodes (10): _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r(), wood_re_test() (+2 more)

### Community 57 - "parse_formula"
Cohesion: 0.22
Nodes (6): _eval_ast(), _flatten_plus(), parse_formula(), test_audit2_input_formula_and_zero_weight_validation(), test_audit_regressions_fixed(), test_formula_parser_named_and_mixed_errors()

### Community 58 - "Any"
Cohesion: 0.19
Nodes (5): _check_unique_keys(), _extract_table_columns(), _is_missing_scalar(), _is_na_sentinel(), _missing_mask()

### Community 59 - "instantiate_wood_terms"
Cohesion: 0.14
Nodes (5): _bind_named_configs(), _normalize_wood_method(), _pop_alias(), instantiate_wood_terms(), _WoodFactorTerm

### Community 60 - "predict_smooth_basis"
Cohesion: 0.15
Nodes (6): _khatri_rao(), _kron_blocks(), absorb_sum_to_zero_constraint(), predict_smooth_basis(), rescale_penalty(), _WoodTensorTerm

### Community 61 - "Scope and Intentional Differences from R `mgcv` and `pygam`"
Cohesion: 0.23
Nodes (3): Scope and Intentional Differences from R `mgcv` and `pygam`, Verification (Phase 1), Verification (Phase 3)

### Community 62 - "Link"
Cohesion: 0.29
Nodes (7): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link, _norm_pdf()

### Community 63 - "test_family_prediction.py"
Cohesion: 0.21
Nodes (9): _fit_logistic(), test_confidence_intervals_on_link_scale(), test_predict_response_and_se_match_mgcv_delta_method(), test_predict_response_matches_pygam_fixed_lam(), test_prediction_intervals_raise_for_binomial(), test_residual_types_match_r_glm(), test_saturated_mu_residuals_use_eta_and_clipped_variance(), test_working_residuals_are_nan_on_zero_weight_rows() (+1 more)

### Community 64 - "build_summary_dict"
Cohesion: 0.17
Nodes (6): build_summary_dict(), _recompute_smooth_tests_for_dispersion(), _render_summary(), _term_rows(), _compute_term_tests(), wood_test_stat()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.07
Nodes (17): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_invalid_y_raises_value_error() (+9 more)

### Community 67 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 68 - "b_spline_basis"
Cohesion: 0.15
Nodes (4): b_spline_basis(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids(), test_periodic_bspline_partition_of_unity_and_continuity()

### Community 69 - "_pirls.py"
Cohesion: 0.16
Nodes (14): Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*, _assemble_penalty(), _eval_wood_family_criterion(), fit_wood_family_engine(), _eval(), _eval_fixed_phi(), _gcv_ubre_family_score_and_grad(), _laplace_outer_inference() (+6 more)

### Community 71 - "test_usability_features.py"
Cohesion: 0.23
Nodes (9): _make_dataset(), test_get_set_params_and_aliases_pure_python(), test_named_columns_exact_parity_and_alignment_stub(), test_named_columns_mgcv_parity(), test_named_columns_pandas_and_plot_decomposition(), test_named_tensor_ti_by_quoted_and_gridsearch(), test_review_fixes_mgcv_parity(), test_score_and_sample_weight_pure_python() (+1 more)

### Community 72 - "build_tp_basis"
Cohesion: 0.18
Nodes (6): build_tp_basis(), _eta_1d(), _eta_1d_matmul(), _top_k_eig(), _wood_qt(), test_wood_chunked_tp_matches_direct()

### Community 73 - "test_predict_wrong_1d_length_raises_value_error"
Cohesion: 0.29
Nodes (3): test_deviance_explained_matches_stats_on_tiny_y(), test_predict_wrong_1d_length_raises_value_error(), test_zero_residual_likelihood_and_diagnostics()

### Community 74 - "wood/_lingam.py"
Cohesion: 0.14
Nodes (6): _resolve_lingam_params(), GammaGAM, InvGaussGAM, LogisticGAM, PoissonGAM, _default_spline_m_1d()

### Community 75 - "_families.py"
Cohesion: 0.11
Nodes (6): _binomial_lchoose(), _cloglog_q_terms(), _gamma_ls_terms(), _inv_mills_pos(), _probit_q_terms(), _stirling_gamma_const()

### Community 80 - "_assess_fit_degeneracy"
Cohesion: 0.13
Nodes (8): _fit_summary_stats(), _gcv_score(), _is_constant_response(), _weighted_qr(), _assemble_vc_and_edf2(), _assess_fit_degeneracy(), _compute_outer_inference(), _edf2_per_coef()

### Community 94 - "wood/_terms.py"
Cohesion: 0.15
Nodes (7): _pair_m(), apply_side_constraints(), _augment_smooth_matrix(), _dependent_smooth_columns(), _drop_smooth_columns(), _marginal_null_dim(), _select_extra_range()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows`, `Unified Dispatch API (GAM / LinGAM / GAMCore)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 652 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **39 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `ArrayLike`, `_validate_xyw`, `LinGAM`, `eilers/_gam.py`, `GAMCore`, `Any`, `ndarray`, `Scope and Intentional Differences from R `mgcv` and `pygam``, `_prediction.py`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **What connects `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.04428904428904429 - nodes in this community are weakly interconnected._
- **Why does `fit_wood_family_engine()` connect `_pirls.py` to `build_summary_dict`, `test_wood_logistic_vs_r.py`, `_criteria.py`, `_solver.py`, `_families.py`, `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)`, `warnings`, `_assess_fit_degeneracy`, `Family`, `numpy`, `fit_wood_engine`, `instantiate_wood_terms`, `_prediction.py`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14285714285714285 - nodes in this community are weakly interconnected._
- **Why does `fit_wood_engine()` connect `fit_wood_engine` to `build_summary_dict`, `run_r_gam`, `test_item44_ml_and_known_scale_ubre_vs_mgcv`, `_criteria.py`, `_solver.py`, `_pirls.py`, `GAMCore`, `_assess_fit_degeneracy`, `Family`, `numpy`, `warnings`, `instantiate_wood_terms`, `predict_smooth_basis`, `_prediction.py`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Should `_validate_xyw` be split into smaller, more focused modules?**
  _Cohesion score 0.12 - nodes in this community are weakly interconnected._