# Graph Report - magli  (2026-12-29)

## Corpus Check
- 97 files · ~269,512 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 2070 nodes · 5471 edges · 96 communities (68 shown, 28 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 229 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `7962a4d7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- _inference.py
- _validation.py
- _solver.py
- GitHub Pages CI/CD Workflow
- .gridsearch
- resolve_family
- eilers/__init__.py
- _SplineTerm
- PyPI Release Workflow
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- steps
- test_blind_spot_parity.py
- _prediction.py
- test_eilers_features.py
- eilers/_gam.py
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
- test_audit_fixes.py
- Review Focus
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _pirls.py
- LinGAM
- _FactorTerm
- _plotting.py
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_wood_multivariate_tp_vs_r.py
- _gridsearch.py
- _WoodSplineTerm
- _GAMBase
- _init_fixed_family_lingam
- .fitted
- test_pandas_na_and_missing_predict_vs_mgcv
- numpy
- test_wood_unknown_scale_quasi_vs_r.py
- build_summary_dict
- test_noncanonical_and_twocol_vs_r.py
- _smooths.py
- generate_dashboard_data.py
- warnings
- test_wood_factor_smooth_vs_r.py
- Any
- GAMCore
- test_wood_poisson_vs_r.py
- math
- test_eilers_logistic_vs_pygam.py
- test_family_prediction.py
- _tests.py
- test_eilers_unknown_scale_quasi_vs_pygam.py
- test_wood_logistic_vs_r.py
- LinGAM
- .summary
- _eval_wood_family_criterion
- test_dashboard_data.py
- Any
- build_smooth_basis
- test_eilers_poisson_vs_pygam.py
- test_mgcv_harness.py
- Family
- test_audit4_fixed_cases_vs_r
- parametrize
- _tp_poly_exponents
- _psum_chisq
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- wood/_terms.py
- test_smoothcon_basis_and_penalty_vs_r
- test_audit8_fixes_vs_r
- r_mgcv_suite
- test_wood_pirls_warmstart_reduction_and_separation_guard
- test_audit13_fixes_vs_r
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- test_audit13_wood_fixes
- test_multi_penalty_reml_and_gcv
- test_wood_constraint_validation
- test_engine_drops_stale_aic_keys
- test_tensor_mismatched_sequence_lengths_raise
- test_tensor_product_basis
- ndarray
- test_periodic_constraint

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 148 edges
2. `_GAMBase` - 76 edges
3. `resolve_family()` - 44 edges
4. `Family` - 41 edges
5. `fit_wood_family_engine()` - 41 edges
6. `fit_wood_engine()` - 39 edges
7. `_require_int()` - 36 edges
8. `run_r_gam()` - 35 edges
9. `build_smooth_basis()` - 31 edges
10. `escapeHtml()` - 27 edges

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

## Communities (96 total, 28 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.05
Nodes (15): data_and_r(), test_audit11_fixes_vs_r(), test_audit12_fixes_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_audit7_fixed_cases_vs_r(), test_audit9_fixes_vs_r(), test_check_and_anova_vs_r() (+7 more)

### Community 1 - "_inference.py"
Cohesion: 0.21
Nodes (8): _overlap_log_det_and_grad(), _assemble_vc_and_edf2(), _assess_fit_degeneracy(), _compute_outer_inference(), _edf2_per_coef(), _fd_hessian(), _laplace_outer_inference(), _vc_from_hess()

### Community 2 - "_validation.py"
Cohesion: 0.07
Nodes (18): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _diagnostic_residuals(), _format_optimizer_diag(), _term_contribution_without_by() (+10 more)

### Community 3 - "_solver.py"
Cohesion: 0.14
Nodes (17): _eval_k_combo(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _penalty_sqrt(), _pirls_factors(), _pirls_factors_from_sqrt() (+9 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (31): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, permissions (+23 more)

### Community 5 - ".gridsearch"
Cohesion: 0.12
Nodes (6): _detect_table_cat_cols(), _resolve_weights_arg(), _compile_single_copy(), _finalize_gridsearch_best(), GAMCore, _resolve_wood_k_grids()

### Community 6 - "resolve_family"
Cohesion: 0.14
Nodes (24): resolve_family(), test_family_null_deviance_large_offset_and_deviance_guards(), test_binomial_deviance_and_aic_match_r(), test_binomial_loglik_matches_r_glm(), test_cloglog_extreme_eta_score_and_derivs(), test_deviance_loglik_finite_at_boundary_mu(), test_deviance_resids_nonnegative_and_matches_r(), test_gamma_invgauss_quasi_ls_and_null_match_r() (+16 more)

### Community 7 - "eilers/__init__.py"
Cohesion: 0.07
Nodes (6): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function()

### Community 8 - "_SplineTerm"
Cohesion: 0.08
Nodes (13): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, b_spline_basis(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty() (+5 more)

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.19
Nodes (9): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link, _norm_pdf(), _estimate_family_scale() (+1 more)

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "test_blind_spot_parity.py"
Cohesion: 0.08
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 13 - "_prediction.py"
Cohesion: 0.07
Nodes (21): compute_intervals(), _draw_centered_mvnorm(), _eval_lpmatrix_and_eta(), _filter_na_rows(), _link_inv_bounds(), partial_dependence_aligned(), partial_dependence_model(), posterior_samples_model() (+13 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.05
Nodes (21): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning() (+13 more)

### Community 15 - "eilers/_gam.py"
Cohesion: 0.16
Nodes (6): _compute_eilers_term_tests(), _fit_family(), _prepare_fit_inputs(), _fit_summary_stats(), _gcv_score(), _is_constant_response()

### Community 16 - "test_api_parity.py"
Cohesion: 0.04
Nodes (36): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots(), test_audit_fixes_comprehensive() (+28 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_mgcv_harness.py"
Cohesion: 0.12
Nodes (8): _json_default(), _parse_json(), _r_prelude(), run_r_raw(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r(), test_tensor_interaction_ti_vs_r(), test_tensor_product_vs_r()

### Community 19 - "._fitted_state"
Cohesion: 0.10
Nodes (6): Scope and Intentional Differences from R `mgcv` and `pygam`, Changes, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*, Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*, Verification (Phase 1), Verification (Phase 3)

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

### Community 31 - "test_audit_fixes.py"
Cohesion: 0.08
Nodes (12): test_eilers_binding_shape_constraints_nongaussian(), test_eilers_convex_concave_and_extreme_log_links_converge(), test_eilers_nongaussian_plot_decomposition_response_scale(), test_eilers_zero_weight_unseen_factor_working_and_sandwich(), test_inv_squared_intervals_concurvity_check_and_cp_tensors(), test_inverse_and_sqrt_intervals_crossing_zero(), test_review_fixes_tiebreak_lingam_params_repr_and_single_svd(), test_summary_nan_cov_and_eilers_nan_ref_df() (+4 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.08
Nodes (12): test_audit12_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_audit_cc_boundary_knots_and_nan_solver(), test_cs_canonical_null_space_shrinkage(), test_gcv_method(), test_m_option_validated_and_coerced(), test_ti_pure_interaction(), test_ts_shrinks_null_space() (+4 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_pirls.py"
Cohesion: 0.09
Nodes (21): Changes, _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _pearson_phi_floor(), _penalty_energy(), _penalty_log_det_and_grad() (+13 more)

### Community 38 - "LinGAM"
Cohesion: 0.18
Nodes (4): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, _clone_lam_candidate(), LinGAM

### Community 39 - "_FactorTerm"
Cohesion: 0.12
Nodes (3): instantiate_terms(), _FactorTerm, _LinearTerm

### Community 40 - "_plotting.py"
Cohesion: 0.18
Nodes (9): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+1 more)

### Community 43 - "test_wood_multivariate_tp_vs_r.py"
Cohesion: 0.18
Nodes (12): _assert_gam_matches_r(), _make_2d_data(), _TableStub, test_2d_default_k_and_ubre_vs_r(), test_2d_tp_explicit_knots_projection_vs_r(), test_2d_tp_extra_families_vs_r(), test_2d_tp_nongaussian_families_vs_r(), test_2d_tp_ts_all_methods_vs_r() (+4 more)

### Community 44 - "_gridsearch.py"
Cohesion: 0.17
Nodes (19): _apply_gridsearch_winner(), _assemble_penalty_from_bases(), _build_2d_lam_combos(), build_combos(), build_k_combos(), build_lam_combos(), _build_nested_lam_combos(), check_nonempty_nested() (+11 more)

### Community 45 - "_WoodSplineTerm"
Cohesion: 0.23
Nodes (4): rescale_penalty(), _apply_spline_select_and_sp(), _WoodSplineTerm, _build()

### Community 47 - "_init_fixed_family_lingam"
Cohesion: 0.07
Nodes (14): _init_fixed_family_lingam(), GammaGAM, InvGaussGAM, LogisticGAM, PoissonGAM, _require_bool(), _require_int(), _require_nonneg_float() (+6 more)

### Community 50 - "numpy"
Cohesion: 0.04
Nodes (75): run_r(), test_bool_dataframe_column_vs_mgcv(), test_bool_factor_by_fast_path_and_lingam_subclasses_vs_mgcv(), test_cp_tensors_concurvity_check_and_iterms_vs_mgcv(), test_inv_squared_gamma_inv_poisson_sqrt_intervals_vs_mgcv(), test_laplace_warmstart_fletcher_model_matrix_and_fs_vs_mgcv(), test_log_link_extreme_eta_scale_invariance_vs_mgcv(), test_ponytail_audit_fixes_vs_mgcv() (+67 more)

### Community 51 - "test_wood_unknown_scale_quasi_vs_r.py"
Cohesion: 0.19
Nodes (14): _datasets(), _is_na(), _pack_r_script(), _r_invgauss(), test_adversarial_edge_cases_vs_mgcv(), test_analytic_gradient_matches_fd(), test_complex_multi_term_gamma_model_vs_mgcv(), test_fixed_scale_override_vs_mgcv() (+6 more)

### Community 52 - "build_summary_dict"
Cohesion: 0.21
Nodes (4): build_summary_dict(), _recompute_smooth_tests_for_dispersion(), _render_summary(), _term_rows()

### Community 53 - "test_noncanonical_and_twocol_vs_r.py"
Cohesion: 0.16
Nodes (13): _datasets(), test_cloglog_high_eta_offset_y0_vs_mgcv(), test_eilers_noncanonical_links_and_gridsearch_vs_r(), test_gaussian_inverse_negative_y_with_zero_vs_mgcv(), test_gaussian_noncanonical_fixed_scale_vs_mgcv(), test_large_eta_links_vs_mgcv(), test_noncanonical_analytic_gradient_matches_fd(), test_saturated_gaussian_noncanonical_reports_nan_tests_vs_mgcv() (+5 more)

### Community 54 - "_smooths.py"
Cohesion: 0.08
Nodes (27): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis(), _c_spline_des() (+19 more)

### Community 55 - "generate_dashboard_data.py"
Cohesion: 0.26
Nodes (10): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+2 more)

### Community 56 - "warnings"
Cohesion: 0.10
Nodes (19): _qr_compress(), _normalize_wood_method(), _assemble_penalty(), _compute_term_tests(), _build_unit_penalty(), _default_optimizer_info(), _degenerate_term_tests(), fit_wood_engine() (+11 more)

### Community 57 - "test_wood_factor_smooth_vs_r.py"
Cohesion: 0.14
Nodes (29): _eval_ast(), _flatten_plus(), parse_formula(), _unwrap_factor_call(), _compare_vs_r(), _make_data(), _obj_matrix(), test_autodetect_factor_by_and_continuous_by_preserved() (+21 more)

### Community 58 - "Any"
Cohesion: 0.14
Nodes (7): _bind_named_configs(), _check_unique_keys(), _expand_per_axis(), _extract_table_columns(), _is_missing_scalar(), _is_na_sentinel(), _require_pos_float()

### Community 59 - "GAMCore"
Cohesion: 0.21
Nodes (3): GAMCore, _precompute_k(), _resolve_n_jobs()

### Community 60 - "test_wood_poisson_vs_r.py"
Cohesion: 0.20
Nodes (8): _assert_fixed_match(), _assert_free_match(), r_poisson_suite(), test_analytic_gradient_matches_finite_differences(), test_fixed_sp_vs_mgcv(), test_free_sp_vs_mgcv(), test_small_exposure_tiny_mu_parity_vs_mgcv(), test_stress_usability_and_guards()

### Community 61 - "math"
Cohesion: 0.40
Nodes (3): _eta_nd(), _eta_nd_from_sqdist(), _chunk_mul()

### Community 62 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.08
Nodes (23): _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_logistic_gam_multiterm_weights_offset(), test_outlier_offset_matches_r_mgcv() (+15 more)

### Community 63 - "test_family_prediction.py"
Cohesion: 0.23
Nodes (9): _fit_logistic(), test_confidence_intervals_on_link_scale(), test_predict_response_and_se_match_mgcv_delta_method(), test_predict_response_matches_pygam_fixed_lam(), test_prediction_intervals_raise_for_binomial(), test_residual_types_match_r_glm(), test_saturated_mu_residuals_use_eta_and_clipped_variance(), test_working_residuals_are_nan_on_zero_weight_rows() (+1 more)

### Community 64 - "_tests.py"
Cohesion: 0.22
Nodes (6): _liu2(), _mroot_t(), _tail_r(), wood_re_test(), wood_test_stat(), test_audit5_reml_penalty_re_underdetermined_gridsearch_cache_and_order()

### Community 65 - "test_eilers_unknown_scale_quasi_vs_pygam.py"
Cohesion: 0.28
Nodes (6): _datasets(), test_eilers_gamma_shape_constraints_weights_offsets_and_f_stat(), test_eilers_nonlog_gamma_and_default_invgauss_gridsearch_vs_r(), test_eilers_quasibinomial_quasipoisson_and_edge_cases(), test_gamma_gam_matches_pygam_and_gridsearch(), test_invgauss_gam_log_matches_pygam_and_default_matches_r()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.08
Nodes (16): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_invalid_y_raises_value_error() (+8 more)

### Community 67 - "LinGAM"
Cohesion: 0.16
Nodes (6): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM

### Community 68 - ".summary"
Cohesion: 0.13
Nodes (9): Formula Syntax, Changes, Companion Usability Track *(done in v2.5.0)*, Completed, Intentional Differences to Document Up Front, Open, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*, Recommended Execution Order & Milestones (+1 more)

### Community 69 - "_eval_wood_family_criterion"
Cohesion: 0.18
Nodes (7): _eval_wood_family_criterion(), _gcv_ubre_family_score_and_grad(), _laplace_reml_score_and_grad(), _newton_hessian_factors(), _solve_reml_phi(), test_laplace_reml_gradient_matches_finite_differences(), _eval()

### Community 70 - "test_dashboard_data.py"
Cohesion: 0.23
Nodes (7): _assert_close_tree(), _assert_finite(), test_committed_dashboard_json_matches_generator(), test_eilers_basis_reconstructs_the_magli_partial_effect(), test_generation_is_deterministic(), test_guides_have_finite_datasets_and_required_states(), test_wood_reml_curve_contains_real_fitted_states()

### Community 71 - "Any"
Cohesion: 0.12
Nodes (3): _normalize_predict_kwargs(), _UnivariateGuardMixin, _check_univariate_x()

### Community 72 - "build_smooth_basis"
Cohesion: 0.13
Nodes (8): _match_levels(), _missing_mask(), build_fs_basis(), _nat_param(), _pair_m(), predict_fs_basis(), test_bool_dataframe_and_cross_dtype_level_matching(), test_wood_fs_re_and_1d_tp_basis_edges()

### Community 73 - "test_eilers_poisson_vs_pygam.py"
Cohesion: 0.36
Nodes (6): _poisson_data(), test_exposure_offset_and_weights_vs_pygam_and_r(), test_fixed_lam_matches_pygam(), test_gridsearch_ubre_matches_pygam_and_parallel(), test_shape_constraints_monotonic_and_convex(), test_summary_anova_intervals_zero_y_and_api_guards()

### Community 74 - "test_mgcv_harness.py"
Cohesion: 0.40
Nodes (3): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors()

### Community 75 - "Family"
Cohesion: 0.09
Nodes (11): _binomial_lchoose(), _cloglog_q_terms(), Family, p_score(), score(), _gamma_ls_terms(), _inv_mills_pos(), _probit_q_terms() (+3 more)

### Community 77 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 79 - "_psum_chisq"
Cohesion: 0.47
Nodes (4): _psum_chisq(), amp_cos(), amp_sin(), parts()

### Community 80 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 81 - "wood/_terms.py"
Cohesion: 0.08
Nodes (18): _kron_blocks(), _pop_alias(), _tp_default_k(), _tp_default_m(), _tp_null_dim(), apply_side_constraints(), _augment_smooth_matrix(), _default_spline_m_1d() (+10 more)

### Community 94 - "ndarray"
Cohesion: 0.10
Nodes (13): _khatri_rao(), absorb_sum_to_zero_constraint(), _append_select_null_penalty(), _apply_by_and_constraint(), _apply_tensor_select_and_sp(), _by_allows_constraint(), _cached_columns(), _expand_factor_by_terms() (+5 more)

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows`, `Simon Wood Penalized Regression Splines` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 794 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `ndarray`, `_validation.py`, `.summary`, `.gridsearch`, `Any`, `_init_fixed_family_lingam`, `.fitted`, `eilers/_gam.py`, `._fitted_state`, `ndarray`, `GAMCore`?**
  _High betweenness centrality (0.073) - this node is a cross-community bridge._
- **What connects `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.0545790934320074 - nodes in this community are weakly interconnected._
- **Why does `fit_wood_family_engine()` connect `warnings` to `_inference.py`, `_validation.py`, `test_wood_logistic_vs_r.py`, `_eval_wood_family_criterion`, `_pirls.py`, `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)`, `Family`, `_init_fixed_family_lingam`, `test_api_parity.py`, `numpy`, `test_audit_fixes.py`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `_validation.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06836158192090395 - nodes in this community are weakly interconnected._
- **Why does `LinGAM` connect `LinGAM` to `.gridsearch`, `_init_fixed_family_lingam`, `Any`, `eilers/__init__.py`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Should `_solver.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1425287356321839 - nodes in this community are weakly interconnected._