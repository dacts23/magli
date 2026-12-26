# Graph Report - magli  (2026-12-26)

## Corpus Check
- 88 files · ~218,321 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1599 nodes · 4035 edges · 86 communities (51 shown, 35 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 183 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d5d1c924`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- generate_dashboard_data.py
- .gridsearch
- .aic
- GitHub Pages CI/CD Workflow
- _Term
- _prediction.py
- wood/__init__.py
- _validation.py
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
- _criteria.py
- _solver.py
- ._fitted_state
- _require_bool
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- _optimizer.py
- _gridsearch.py
- test_audit13_wood_fixes
- _pirls.py
- test_families.py
- Any
- numpy
- _linalg.py
- test_wood_poisson_vs_r.py
- test_eilers_logistic_vs_pygam.py
- _smooths.py
- fit_wood_engine
- test_blind_spot_parity.py
- wood/_terms.py
- eilers/_gam.py
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- test_multi_penalty_reml_and_gcv
- test_wood_constraint_validation
- test_m_option_validated_and_coerced
- parse_formula
- test_engine_drops_stale_aic_keys
- test_tensor_mismatched_sequence_lengths_raise
- test_wood_logistic_vs_r.py
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- test_wood_scale_invariance_tiny_y_and_tiny_collinear_x
- Family
- _Term
- ArrayLike
- parametrize
- test_tensor_product_basis
- Any
- test_wood_audit_reml_lam0_periodic_cp_and_gridsearch_aliases
- _family_fit.py
- test_periodic_constraint
- test_audit7_pair_m_and_re_min_k
- test_audit_cc_boundary_knots_and_nan_solver
- test_cs_canonical_null_space_shrinkage
- test_gcv_method
- test_eilers_poisson_vs_pygam.py
- .__init__
- _fit_family
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 92 edges
2. `_GAMBase` - 74 edges
3. `run_r_gam()` - 35 edges
4. `fit_wood_engine()` - 31 edges
5. `_require_int()` - 30 edges
6. `escapeHtml()` - 27 edges
7. `mountVisual()` - 27 edges
8. `resolve_family()` - 27 edges
9. `fit_wood_family_engine()` - 27 edges
10. `Family` - 26 edges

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

## Communities (86 total, 35 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.06
Nodes (20): data_and_r(), test_audit10_fixes_vs_r(), test_audit11_fixes_vs_r(), test_audit12_fixes_vs_r(), test_audit13_fixes_vs_r(), test_audit4_fixed_cases_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r() (+12 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.06
Nodes (27): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+19 more)

### Community 3 - ".aic"
Cohesion: 0.18
Nodes (4): Changes, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*, Verification (Phase 1), Verification (Phase 3)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "_prediction.py"
Cohesion: 0.11
Nodes (12): compute_intervals(), partial_dependence_aligned(), partial_dependence_model(), predict_aligned(), predict_terms(), select_term_indices(), _TermsPrediction, _missing_mask() (+4 more)

### Community 7 - "wood/__init__.py"
Cohesion: 0.07
Nodes (6): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function()

### Community 8 - "_validation.py"
Cohesion: 0.15
Nodes (5): plot_lingam_decomposition(), _expand_per_axis(), _require_int(), _require_nonneg_float(), _resolve_lingam_params()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "GAMCore"
Cohesion: 0.16
Nodes (4): GAMCore, _precompute_k(), _precompute_penalty_bases(), _iter_1d()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "Link"
Cohesion: 0.33
Nodes (6): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link

### Community 13 - "_diagnostics.py"
Cohesion: 0.06
Nodes (25): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result(), _term_contribution_without_by() (+17 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.04
Nodes (22): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit8_constrained_gridsearch_and_tiny_scale(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced() (+14 more)

### Community 15 - "eilers/_gam.py"
Cohesion: 0.08
Nodes (11): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, b_spline_basis(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty() (+3 more)

### Community 16 - "test_api_parity.py"
Cohesion: 0.05
Nodes (33): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots() (+25 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "test_mgcv_harness.py"
Cohesion: 0.33
Nodes (4): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit()

### Community 19 - "LinGAM"
Cohesion: 0.07
Nodes (11): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM (+3 more)

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "_plotting.py"
Cohesion: 0.18
Nodes (8): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), _plot_tensor_panel(), _profile_predictors(), _shade_extrap()

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), 3. Logistic GAM (Binary 0/1 Response, Logit Link), 4. Poisson GAM (Count Response, Log Link & Exposure Offset), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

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

### Community 37 - "_criteria.py"
Cohesion: 0.14
Nodes (10): _qr_compress(), _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _reml_score_and_grad(), _setup_penalties(), _weighted_qr() (+2 more)

### Community 38 - "_solver.py"
Cohesion: 0.19
Nodes (10): _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _pirls_factors(), _solve_constrained(), _solve_constrained_grid(), solve_pirls() (+2 more)

### Community 40 - "_require_bool"
Cohesion: 0.16
Nodes (5): LogisticGAM, PoissonGAM, _require_bool(), _parse_wood_sp(), _validate_by()

### Community 43 - "_optimizer.py"
Cohesion: 0.18
Nodes (7): _overlap_log_det_and_grad(), _assemble_vc_and_edf2(), _assess_fit_degeneracy(), _compute_outer_inference(), _compute_term_tests(), _edf2_per_coef(), wood_test_stat()

### Community 44 - "_gridsearch.py"
Cohesion: 0.14
Nodes (10): _assemble_penalty_from_bases(), _precompute_penalty_bases(), run_eilers_gridsearch(), _run_family_gridsearch(), _eval_k_combo(), _precompute_k(), _set_lams_from_combo(), instantiate_terms() (+2 more)

### Community 46 - "_pirls.py"
Cohesion: 0.14
Nodes (16): Changes, Completed, Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*, _solve_penalized_system(), _assemble_penalty(), _dW_deta_canonical(), _eval_wood_family_criterion(), fit_wood_family_engine() (+8 more)

### Community 48 - "test_families.py"
Cohesion: 0.24
Nodes (13): resolve_family(), test_binomial_deviance_and_aic_match_r(), test_binomial_loglik_matches_r_glm(), test_deviance_loglik_finite_at_boundary_mu(), test_deviance_resids_nonnegative_and_matches_r(), test_log_link_derivatives_match_finite_differences(), test_logit_link_derivatives_match_finite_differences(), test_null_deviance_with_offset_matches_r() (+5 more)

### Community 50 - "numpy"
Cohesion: 0.06
Nodes (64): _dependent_smooth_columns(), run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv() (+56 more)

### Community 51 - "_linalg.py"
Cohesion: 0.18
Nodes (5): _fit_summary_stats(), _gcv_score(), _is_constant_response(), _kron_blocks(), _kron_sum()

### Community 52 - "test_wood_poisson_vs_r.py"
Cohesion: 0.18
Nodes (9): _assert_fixed_match(), _assert_free_match(), r_poisson_suite(), test_analytic_gradient_matches_finite_differences(), test_fixed_sp_vs_mgcv(), test_free_sp_vs_mgcv(), test_small_exposure_tiny_mu_parity_vs_mgcv(), test_stress_usability_and_guards() (+1 more)

### Community 53 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.12
Nodes (11): _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_logistic_gam_multiterm_weights_offset(), test_outlier_offset_matches_r_mgcv() (+3 more)

### Community 54 - "_smooths.py"
Cohesion: 0.06
Nodes (30): _khatri_rao(), absorb_sum_to_zero_constraint(), build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis() (+22 more)

### Community 55 - "fit_wood_engine"
Cohesion: 0.23
Nodes (6): fit_wood_engine(), _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt(), test_wood_audit2_optimizer_re_and_knots_guards()

### Community 56 - "test_blind_spot_parity.py"
Cohesion: 0.10
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 57 - "wood/_terms.py"
Cohesion: 0.11
Nodes (12): _pop_alias(), _pair_m(), apply_side_constraints(), _augment_smooth_matrix(), _default_spline_m_1d(), _drop_smooth_columns(), instantiate_wood_terms(), _marginal_null_dim() (+4 more)

### Community 58 - "eilers/_gam.py"
Cohesion: 0.32
Nodes (8): _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _init_constrained_coef(), _solve_constrained(), _solve_constrained_grid()

### Community 59 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.25
Nodes (7): Intentional Differences to Document Up Front, Open, Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log PIRLS + analytic UBRE: done; GCV, other families, P-REML/P-ML open)*, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*, Recommended Execution Order & Milestones, Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity), Verification (Phase 2)

### Community 63 - "parse_formula"
Cohesion: 0.36
Nodes (4): _eval_ast(), _flatten_plus(), parse_formula(), test_formula_parser_named_and_mixed_errors()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.08
Nodes (16): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_invalid_y_raises_value_error() (+8 more)

### Community 67 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 70 - "_Term"
Cohesion: 0.23
Nodes (9): _set_lams_from_combo(), build_combos(), build_k_combos(), build_lam_combos(), check_nonempty_nested(), expand_partial_grids(), normalize_nested_grids(), resolve_search_terms() (+1 more)

### Community 72 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 74 - "Any"
Cohesion: 0.17
Nodes (6): _bind_named_configs(), _check_unique_keys(), _extract_table_columns(), _is_missing_scalar(), _is_na_sentinel(), _normalize_wood_method()

### Community 76 - "_family_fit.py"
Cohesion: 0.15
Nodes (10): _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r(), wood_re_test() (+2 more)

### Community 82 - "test_eilers_poisson_vs_pygam.py"
Cohesion: 0.36
Nodes (6): _poisson_data(), test_exposure_offset_and_weights_vs_pygam_and_r(), test_fixed_lam_matches_pygam(), test_gridsearch_ubre_matches_pygam_and_parallel(), test_shape_constraints_monotonic_and_convex(), test_summary_anova_intervals_zero_y_and_api_guards()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 615 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **35 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `._fitted_state` to `.gridsearch`, `.aic`, `eilers/_gam.py`, `_prediction.py`, `ArrayLike`, `GAMCore`, `Any`, `LinGAM`, `wood/_terms.py`, `ndarray`?**
  _High betweenness centrality (0.106) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Simon Wood Penalized Regression Splines` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.05990338164251208 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `Any`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05786090005844535 - nodes in this community are weakly interconnected._
- **Should `.gridsearch` be split into smaller, more focused modules?**
  _Cohesion score 0.12615384615384614 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._