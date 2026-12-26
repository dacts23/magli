# Graph Report - magli  (2026-12-25)

## Corpus Check
- 86 files · ~213,766 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1563 nodes · 3914 edges · 82 communities (48 shown, 34 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 172 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `471cdf6b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_wood_summary_vs_r.py
- generate_dashboard_data.py
- wood/_terms.py
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- GitHub Pages CI/CD Workflow
- _Term
- _validation.py
- wood/__init__.py
- _penalty.py
- PyPI Release Workflow
- GAMCore
- steps
- Link
- _diagnostics.py
- test_eilers_features.py
- eilers/_gam.py
- test_api_parity.py
- app.mjs
- test_mgcv_harness.py
- LinGAM
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- _plotting.py
- magli: Generalized Additive Models (GAMs) in Python
- ndarray
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- test_family_prediction.py
- _SimpleTable
- Review Focus
- test_pandas_na_and_missing_predict_vs_mgcv
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _optimizer.py
- _solver.py
- LinGAM
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_family_inference.py
- _gridsearch.py
- test_audit13_wood_fixes
- _pirls.py
- resolve_family
- test_families.py
- _GAMBase
- numpy
- test_wood_constraint_validation
- _optimizer.py
- test_eilers_logistic_vs_pygam.py
- _smooths.py
- fit_wood_engine
- _summary.py
- test_multi_penalty_reml_and_gcv
- test_m_option_validated_and_coerced
- test_engine_drops_stale_aic_keys
- test_tensor_mismatched_sequence_lengths_raise
- test_wood_scale_invariance_tiny_y_and_tiny_collinear_x
- parse_formula
- .anova
- test_tensor_product_basis
- test_wood_logistic_vs_r.py
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- test_wood_audit_reml_lam0_periodic_cp_and_gridsearch_aliases
- Family
- test_usability_features.py
- ArrayLike
- parametrize
- test_audit7_pair_m_and_re_min_k
- _family_fit.py
- test_audit_cc_boundary_knots_and_nan_solver
- test_cs_canonical_null_space_shrinkage
- test_gcv_method
- test_smoothcon_basis_and_penalty_vs_r
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- test_periodic_constraint

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 85 edges
2. `_GAMBase` - 74 edges
3. `run_r_gam()` - 35 edges
4. `fit_wood_engine()` - 31 edges
5. `_require_int()` - 30 edges
6. `escapeHtml()` - 27 edges
7. `mountVisual()` - 27 edges
8. `_Term` - 26 edges
9. `fit_wood_family_engine()` - 26 edges
10. `Family` - 25 edges

## Surprising Connections (you probably didn't know these)
- `Changes` --references--> `_pirls_factors()`  [INFERRED]
  ROADMAP.md → src/magli/eilers/_solver.py
- `Required methods per `Link` and `Family`` --references--> `Family`  [INFERRED]
  ROADMAP.md → src/magli/_families.py
- `Changes` --references--> `_solve_penalized_system()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_criteria.py
- `Mathematical core (Wood 2011, Section 2–3)` --references--> `_ml_range_logdet_and_inv()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_criteria.py
- `Changes` --references--> `_pirls_wood()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_pirls.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (82 total, 34 thin omitted)

### Community 0 - "test_wood_summary_vs_r.py"
Cohesion: 0.04
Nodes (32): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+24 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.09
Nodes (21): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+13 more)

### Community 2 - "wood/_terms.py"
Cohesion: 0.07
Nodes (17): _require_bool(), _require_int(), _resolve_lingam_params(), _resolve_weights_arg(), _finalize_gridsearch_best(), GAMCore, apply_side_constraints(), _augment_smooth_matrix() (+9 more)

### Community 3 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.11
Nodes (10): Changes, Intentional Differences to Document Up Front, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit: done)*, Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_optimizer.py`) *(binomial/logit PIRLS + UBRE: done; P-REML/P-ML open)*, Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`mgcv` Default Parity) *(binomial/logit: done; `gamma != 1.0` open)*, Recommended Execution Order & Milestones, Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity), Verification (Phase 1) (+2 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "_validation.py"
Cohesion: 0.08
Nodes (18): compute_intervals(), partial_dependence_aligned(), partial_dependence_model(), predict_aligned(), predict_terms(), select_term_indices(), _TermsPrediction, _bind_named_configs() (+10 more)

### Community 7 - "wood/__init__.py"
Cohesion: 0.07
Nodes (6): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function()

### Community 8 - "_penalty.py"
Cohesion: 0.18
Nodes (6): Shape Constraints API, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, circular_second_diff_penalty(), ridge_penalty(), shape_constraint_penalty()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "GAMCore"
Cohesion: 0.11
Nodes (10): _fit_family(), _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), GAMCore, _eval_k_combo(), _init_constrained_coef() (+2 more)

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "Link"
Cohesion: 0.29
Nodes (6): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link

### Community 13 - "_diagnostics.py"
Cohesion: 0.12
Nodes (8): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result(), _term_contribution_without_by()

### Community 14 - "test_eilers_features.py"
Cohesion: 0.04
Nodes (22): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit8_constrained_gridsearch_and_tiny_scale(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced() (+14 more)

### Community 15 - "eilers/_gam.py"
Cohesion: 0.08
Nodes (10): Discrete Difference Penalty Matrix, b_spline_basis(), second_diff_penalty(), _SplineTerm, _TensorTerm, _fit_summary_stats(), _is_constant_response(), _khatri_rao() (+2 more)

### Community 16 - "test_api_parity.py"
Cohesion: 0.04
Nodes (23): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots(), test_audit_fixes_comprehensive() (+15 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "test_mgcv_harness.py"
Cohesion: 0.33
Nodes (4): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit()

### Community 19 - "LinGAM"
Cohesion: 0.14
Nodes (6): Smoothing Parameter Tuning & Grid Search, Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM, LogisticGAM

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "_plotting.py"
Cohesion: 0.11
Nodes (14): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+6 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.13
Nodes (14): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), 3. Logistic GAM (Binary 0/1 Response, Logit Link), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation, Interactive Tutorials & Demo Scripts (+6 more)

### Community 30 - "test_family_prediction.py"
Cohesion: 0.23
Nodes (9): _fit_logistic(), test_confidence_intervals_on_link_scale(), test_predict_response_and_se_match_mgcv_delta_method(), test_predict_response_matches_pygam_fixed_lam(), test_prediction_intervals_raise_for_binomial(), test_residual_types_match_r_glm(), test_saturated_mu_residuals_use_eta_and_clipped_variance(), test_working_residuals_are_nan_on_zero_weight_rows() (+1 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.18
Nodes (5): test_audit12_wood_fixes(), test_ti_pure_interaction(), test_ts_shrinks_null_space(), test_wood_basis_k_m_and_knots_validation(), test_wood_formula_kwargs_onehot_order_and_re_cases()

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_optimizer.py"
Cohesion: 0.15
Nodes (7): _qr_compress(), _weighted_qr(), _assemble_vc_and_edf2(), _compute_outer_inference(), _compute_term_tests(), _edf2_per_coef(), wood_test_stat()

### Community 38 - "_solver.py"
Cohesion: 0.20
Nodes (10): _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _pirls_factors(), _solve_constrained(), _solve_constrained_grid(), solve_pirls() (+2 more)

### Community 40 - "LinGAM"
Cohesion: 0.12
Nodes (5): Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, LinGAM, LogisticGAM

### Community 43 - "test_family_inference.py"
Cohesion: 0.24
Nodes (12): _make_glm_data(), _make_smooth_data(), test_anova_defaults_to_chisq_for_binomial(), test_check_basis_dim_uses_deviance_residuals_for_binomial(), test_deviance_explained_and_null_deviance_match_r_glm(), test_influence_and_cooks_match_r_glm(), test_loglik_aic_match_pygam_fixed_lam(), test_loglik_aic_match_r_glm() (+4 more)

### Community 44 - "_gridsearch.py"
Cohesion: 0.11
Nodes (21): _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), _assemble_penalty_from_bases(), build_combos(), build_k_combos(), build_lam_combos(), check_nonempty_nested() (+13 more)

### Community 46 - "_pirls.py"
Cohesion: 0.14
Nodes (14): _ml_range_logdet_and_inv(), _overlap_log_det_and_grad(), _assess_fit_degeneracy(), _assemble_penalty(), _dW_deta_canonical(), _eval_wood_family_criterion(), fit_wood_family_engine(), _eval() (+6 more)

### Community 47 - "resolve_family"
Cohesion: 0.20
Nodes (5): resolve_family(), test_logistic_gam_multiterm_weights_offset(), test_logit_link_derivatives_match_finite_differences(), test_invalid_y_raises_value_error(), test_ubre_gradient_matches_finite_differences()

### Community 48 - "test_families.py"
Cohesion: 0.24
Nodes (7): test_binomial_deviance_and_aic_match_r(), test_binomial_loglik_matches_r_glm(), test_deviance_loglik_finite_at_boundary_mu(), test_deviance_resids_nonnegative_and_matches_r(), test_null_deviance_with_offset_matches_r(), test_resolve_family_rejects_unimplemented(), test_validate_y_rejects_out_of_domain_and_two_column()

### Community 50 - "numpy"
Cohesion: 0.06
Nodes (63): run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv(), test_check_multidim_by_gradient_overlap_vs_mgcv() (+55 more)

### Community 52 - "_optimizer.py"
Cohesion: 0.13
Nodes (11): _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _reml_score_and_grad(), _setup_penalties(), _solve_penalized_system(), _factor_at(), test_audit6_overlap_scale_and_optimizer_helpers() (+3 more)

### Community 53 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.13
Nodes (10): _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_outlier_offset_matches_r_mgcv(), test_pirls_stall_warns_and_marks_unconverged() (+2 more)

### Community 54 - "_smooths.py"
Cohesion: 0.06
Nodes (32): absorb_sum_to_zero_constraint(), build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis() (+24 more)

### Community 55 - "fit_wood_engine"
Cohesion: 0.15
Nodes (9): Changes, _gcv_score(), _normalize_wood_method(), fit_wood_engine(), _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt() (+1 more)

### Community 56 - "_summary.py"
Cohesion: 0.21
Nodes (4): build_summary_dict(), _recompute_smooth_tests_for_dispersion(), _render_summary(), _term_rows()

### Community 63 - "parse_formula"
Cohesion: 0.43
Nodes (3): _eval_ast(), _flatten_plus(), parse_formula()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.08
Nodes (14): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_ml_free_sp_matches_mgcv() (+6 more)

### Community 67 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 70 - "test_usability_features.py"
Cohesion: 0.21
Nodes (10): _make_dataset(), test_formula_parser_named_and_mixed_errors(), test_get_set_params_and_aliases_pure_python(), test_named_columns_exact_parity_and_alignment_stub(), test_named_columns_mgcv_parity(), test_named_columns_pandas_and_plot_decomposition(), test_named_tensor_ti_by_quoted_and_gridsearch(), test_review_fixes_mgcv_parity() (+2 more)

### Community 71 - "ArrayLike"
Cohesion: 0.17
Nodes (3): Scope and Intentional Differences from R `mgcv` and `pygam`, Changes, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit: done)*

### Community 72 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 76 - "_family_fit.py"
Cohesion: 0.18
Nodes (9): _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r(), wood_re_test() (+1 more)

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 608 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **34 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `.anova`, `wood/_terms.py`, `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)`, `_validation.py`, `ArrayLike`, `LinGAM`, `._fitted_state`, `GAMCore`, `eilers/_gam.py`, `._reshape_x`, `ndarray`, `._evaluate_offset`?**
  _High betweenness centrality (0.110) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_wood_summary_vs_r.py` be split into smaller, more focused modules?**
  _Cohesion score 0.04477101845522898 - nodes in this community are weakly interconnected._
- **Why does `magli: Generalized Additive Models (GAMs) in Python` connect `magli: Generalized Additive Models (GAMs) in Python` to `.anova`, `ndarray`, `ArrayLike`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08748615725359911 - nodes in this community are weakly interconnected._
- **Why does `fit_wood_engine()` connect `fit_wood_engine` to `wood/_terms.py`, `test_item44_ml_and_known_scale_ubre_vs_mgcv`, `_optimizer.py`, `Family`, `wood/__init__.py`, `_validation.py`, `test_audit13_wood_fixes`, `_pirls.py`, `eilers/_gam.py`, `numpy`, `_optimizer.py`, `test_engine_drops_stale_aic_keys`, `._evaluate_offset`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `wood/_terms.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06838106370543542 - nodes in this community are weakly interconnected._