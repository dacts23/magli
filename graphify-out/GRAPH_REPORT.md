# Graph Report - magli  (2026-12-26)

## Corpus Check
- 89 files · ~225,807 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1655 nodes · 4219 edges · 91 communities (58 shown, 33 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 189 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5fa8005d`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- _mgcv_harness.py
- .gridsearch
- .aic
- GitHub Pages CI/CD Workflow
- LinGAM
- Any
- wood/__init__.py
- eilers/_terms.py
- PyPI Release Workflow
- wood/_lingam.py
- steps
- Link
- _diagnostics.py
- test_eilers_features.py
- _require_int
- test_api_parity.py
- app.mjs
- test_mgcv_harness.py
- LinGAM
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
- test_family_prediction.py
- _prediction.py
- Review Focus
- test_pandas_na_and_missing_predict_vs_mgcv
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _criteria.py
- GAMCore
- ._fitted_state
- ndarray
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- _inference.py
- _gridsearch.py
- _eval_wood_family_criterion
- _families.py
- instantiate_terms
- Any
- numpy
- test_noncanonical_and_twocol_vs_r.py
- test_wood_poisson_vs_r.py
- test_eilers_logistic_vs_pygam.py
- _smooths.py
- fit_wood_engine
- _psum_chisq
- wood/_terms.py
- eilers/_gam.py
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- parametrize
- _solver.py
- parse_formula
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- test_audit13_wood_fixes
- test_wood_logistic_vs_r.py
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- test_multi_penalty_reml_and_gcv
- Family
- _SimpleTable
- ArrayLike
- _validation.py
- test_periodic_constraint
- test_audit_cc_boundary_knots_and_nan_solver
- _pirls.py
- build_summary_dict
- test_cs_canonical_null_space_shrinkage
- test_gcv_method
- _check_univariate_x
- _assess_fit_degeneracy
- instantiate_wood_terms
- test_eilers_poisson_vs_pygam.py
- test_wood_constraint_validation
- test_m_option_validated_and_coerced
- test_engine_drops_stale_aic_keys
- test_tensor_mismatched_sequence_lengths_raise
- test_wood_scale_invariance_tiny_y_and_tiny_collinear_x
- test_tensor_product_basis
- test_wood_audit_reml_lam0_periodic_cp_and_gridsearch_aliases
- test_audit7_pair_m_and_re_min_k

## God Nodes (most connected - your core abstractions)
1. `run_r()` - 104 edges
2. `_GAMBase` - 74 edges
3. `resolve_family()` - 35 edges
4. `run_r_gam()` - 35 edges
5. `Family` - 33 edges
6. `fit_wood_engine()` - 31 edges
7. `_require_int()` - 30 edges
8. `fit_wood_family_engine()` - 30 edges
9. `escapeHtml()` - 27 edges
10. `mountVisual()` - 27 edges

## Surprising Connections (you probably didn't know these)
- `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)` --references--> `main()`  [INFERRED]
  ROADMAP.md → docs/generate_dashboard_data.py
- `Required methods per `Link` and `Family`` --references--> `Family`  [INFERRED]
  ROADMAP.md → src/magli/_families.py
- `Companion Usability Track *(done in v2.5.0)*` --references--> `parse_formula()`  [INFERRED]
  ROADMAP.md → src/magli/_formula.py
- `Changes` --references--> `_pirls_factors()`  [INFERRED]
  ROADMAP.md → src/magli/eilers/_solver.py
- `Changes` --references--> `_solve_penalized_system()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_criteria.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (91 total, 33 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.04
Nodes (28): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+20 more)

### Community 1 - "_mgcv_harness.py"
Cohesion: 0.06
Nodes (27): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+19 more)

### Community 2 - ".gridsearch"
Cohesion: 0.13
Nodes (5): Restricted Maximum Likelihood (REML) Criterion, _resolve_weights_arg(), _validate_xyw(), _finalize_gridsearch_best(), GAMCore

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "Any"
Cohesion: 0.17
Nodes (7): _active_x(), _check_unique_keys(), _extract_table_columns(), _is_missing_scalar(), _is_na_sentinel(), _missing_mask(), _replace_na_sentinels()

### Community 7 - "wood/__init__.py"
Cohesion: 0.07
Nodes (6): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function()

### Community 8 - "eilers/_terms.py"
Cohesion: 0.09
Nodes (12): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, b_spline_basis(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty() (+4 more)

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "wood/_lingam.py"
Cohesion: 0.18
Nodes (9): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+1 more)

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "Link"
Cohesion: 0.25
Nodes (7): Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*, Public API, Required methods per `Link` and `Family`, Verification (Phase 0), Link, _norm_pdf()

### Community 13 - "_diagnostics.py"
Cohesion: 0.11
Nodes (10): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result(), _term_contribution_without_by() (+2 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.04
Nodes (23): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit8_constrained_gridsearch_and_tiny_scale(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced() (+15 more)

### Community 15 - "_require_int"
Cohesion: 0.10
Nodes (7): LogisticGAM, PoissonGAM, _require_int(), _require_nonneg_float(), _resolve_lingam_params(), LogisticGAM, PoissonGAM

### Community 16 - "test_api_parity.py"
Cohesion: 0.05
Nodes (34): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots() (+26 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "test_mgcv_harness.py"
Cohesion: 0.33
Nodes (4): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit()

### Community 19 - "LinGAM"
Cohesion: 0.20
Nodes (4): Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, LinGAM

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
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), 3. Logistic GAM (Binary 0/1 Response, Logit Link), 4. Poisson GAM (Count Response, Log Link & Exposure Offset), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 30 - "test_family_prediction.py"
Cohesion: 0.21
Nodes (9): _fit_logistic(), test_confidence_intervals_on_link_scale(), test_predict_response_and_se_match_mgcv_delta_method(), test_predict_response_matches_pygam_fixed_lam(), test_prediction_intervals_raise_for_binomial(), test_residual_types_match_r_glm(), test_saturated_mu_residuals_use_eta_and_clipped_variance(), test_working_residuals_are_nan_on_zero_weight_rows() (+1 more)

### Community 31 - "_prediction.py"
Cohesion: 0.19
Nodes (7): compute_intervals(), partial_dependence_aligned(), partial_dependence_model(), predict_aligned(), predict_terms(), select_term_indices(), _TermsPrediction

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
Cohesion: 0.16
Nodes (10): _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _overlap_log_det_and_grad(), _reml_score_and_grad(), _setup_penalties(), _solve_penalized_system() (+2 more)

### Community 38 - "GAMCore"
Cohesion: 0.16
Nodes (3): _fit_family(), GAMCore, _set_lams_from_combo()

### Community 40 - "ndarray"
Cohesion: 0.13
Nodes (9): _khatri_rao(), _kron_blocks(), absorb_sum_to_zero_constraint(), rescale_penalty(), _append_select_null_penalty(), _apply_by_and_constraint(), _by_allows_constraint(), _cached_columns() (+1 more)

### Community 43 - "_inference.py"
Cohesion: 0.18
Nodes (4): _is_constant_response(), _recompute_smooth_tests_for_dispersion(), _compute_term_tests(), wood_test_stat()

### Community 44 - "_gridsearch.py"
Cohesion: 0.17
Nodes (16): _assemble_penalty_from_bases(), build_combos(), build_k_combos(), build_lam_combos(), check_nonempty_nested(), expand_partial_grids(), normalize_nested_grids(), _precompute_penalty_bases() (+8 more)

### Community 46 - "_eval_wood_family_criterion"
Cohesion: 0.17
Nodes (9): _assemble_penalty(), _eval_wood_family_criterion(), _gcv_ubre_family_score_and_grad(), _laplace_reml_score_and_grad(), _newton_hessian_factors(), _penalty_energy(), _pirls_wood(), _evaluate() (+1 more)

### Community 47 - "_families.py"
Cohesion: 0.18
Nodes (4): _binomial_lchoose(), _cloglog_q_terms(), _inv_mills_pos(), _probit_q_terms()

### Community 48 - "instantiate_terms"
Cohesion: 0.10
Nodes (4): instantiate_terms(), _FactorTerm, _LinearTerm, _pop_alias()

### Community 49 - "Any"
Cohesion: 0.10
Nodes (3): Formula Syntax, Companion Usability Track *(done in v2.5.0)*, Verification (Phase 2)

### Community 50 - "numpy"
Cohesion: 0.06
Nodes (64): run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv(), test_check_multidim_by_gradient_overlap_vs_mgcv() (+56 more)

### Community 51 - "test_noncanonical_and_twocol_vs_r.py"
Cohesion: 0.16
Nodes (13): _datasets(), test_cloglog_high_eta_offset_y0_vs_mgcv(), test_eilers_noncanonical_links_and_gridsearch_vs_r(), test_gaussian_inverse_negative_y_with_zero_vs_mgcv(), test_gaussian_noncanonical_fixed_scale_vs_mgcv(), test_large_eta_links_vs_mgcv(), test_noncanonical_analytic_gradient_matches_fd(), test_saturated_gaussian_noncanonical_reports_nan_tests_vs_mgcv() (+5 more)

### Community 52 - "test_wood_poisson_vs_r.py"
Cohesion: 0.24
Nodes (7): _assert_fixed_match(), _assert_free_match(), r_poisson_suite(), test_fixed_sp_vs_mgcv(), test_free_sp_vs_mgcv(), test_small_exposure_tiny_mu_parity_vs_mgcv(), test_stress_usability_and_guards()

### Community 53 - "test_eilers_logistic_vs_pygam.py"
Cohesion: 0.07
Nodes (31): resolve_family(), _solve(), _solver_inputs(), test_eilers_gridsearch_weighted_offset_multik_parallel(), test_first_update_does_not_increase_penalized_deviance(), test_fitted_equals_predict_extreme_offset_vs_r_mgcv(), test_fixed_lam_solver_matches_pygam(), test_logistic_gam_multiterm_weights_offset() (+23 more)

### Community 54 - "_smooths.py"
Cohesion: 0.09
Nodes (23): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis(), _c_spline_des() (+15 more)

### Community 55 - "fit_wood_engine"
Cohesion: 0.21
Nodes (7): Changes, fit_wood_engine(), _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt(), test_wood_audit2_optimizer_re_and_knots_guards()

### Community 56 - "_psum_chisq"
Cohesion: 0.16
Nodes (10): _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r(), wood_re_test() (+2 more)

### Community 57 - "wood/_terms.py"
Cohesion: 0.12
Nodes (10): _require_bool(), _pair_m(), apply_side_constraints(), _augment_smooth_matrix(), _dependent_smooth_columns(), _drop_smooth_columns(), _marginal_null_dim(), _parse_wood_sp() (+2 more)

### Community 58 - "eilers/_gam.py"
Cohesion: 0.18
Nodes (10): _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _precompute_k(), _init_constrained_coef(), _precompute_penalty_bases() (+2 more)

### Community 59 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.16
Nodes (10): Completed, Intentional Differences to Document Up Front, Open, Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log PIRLS + analytic UBRE: done; GCV, other families, P-REML/P-ML open)*, Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*, Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*, Recommended Execution Order & Milestones, Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity) (+2 more)

### Community 60 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 61 - "_solver.py"
Cohesion: 0.19
Nodes (11): Changes, Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*, _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _init_constrained_coef(), _pirls_factors(), _solve_constrained() (+3 more)

### Community 63 - "parse_formula"
Cohesion: 0.24
Nodes (4): _eval_ast(), _flatten_plus(), parse_formula(), _bind_named_configs()

### Community 66 - "test_wood_logistic_vs_r.py"
Cohesion: 0.07
Nodes (17): r_fixed_sp_suite(), r_free_sp_reml_ml_suite(), r_free_sp_ubre_suite(), test_fixed_sp_coef_fitted_deviance_match_mgcv(), test_fixed_sp_multiterm_te_match_mgcv(), test_fixed_sp_vp_ve_se_match_mgcv(), test_fixed_sp_weights_offset_match_mgcv(), test_invalid_y_raises_value_error() (+9 more)

### Community 67 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 69 - "Family"
Cohesion: 0.16
Nodes (5): solve_pirls_family(), Family, p_score(), score(), fit_wood_family_engine()

### Community 75 - "_pirls.py"
Cohesion: 0.18
Nodes (5): _fit_summary_stats(), _gcv_score(), _qr_compress(), _normalize_wood_method(), _weighted_qr()

### Community 76 - "build_summary_dict"
Cohesion: 0.24
Nodes (3): build_summary_dict(), _render_summary(), _term_rows()

### Community 79 - "_check_univariate_x"
Cohesion: 0.27
Nodes (3): Smoothing Parameter Tuning & Grid Search, GCV Curve and Effective Degrees of Freedom (EDF), _check_univariate_x()

### Community 80 - "_assess_fit_degeneracy"
Cohesion: 0.31
Nodes (4): _assemble_vc_and_edf2(), _assess_fit_degeneracy(), _compute_outer_inference(), _edf2_per_coef()

### Community 81 - "instantiate_wood_terms"
Cohesion: 0.25
Nodes (4): _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm, _WoodSplineTerm

### Community 82 - "test_eilers_poisson_vs_pygam.py"
Cohesion: 0.36
Nodes (6): _poisson_data(), test_exposure_offset_and_weights_vs_pygam_and_r(), test_fixed_lam_matches_pygam(), test_gridsearch_ubre_matches_pygam_and_parallel(), test_shape_constraints_monotonic_and_convex(), test_summary_anova_intervals_zero_y_and_api_guards()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows`, `Unified Dispatch API (GAM / LinGAM / GAMCore)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 631 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **33 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `._fitted_state` to `.gridsearch`, `.aic`, `eilers/_gam.py`, `GAMCore`, `ArrayLike`, `_validation.py`, `.is_fitted`, `_require_int`, `Any`, `LinGAM`, `ndarray`, `._reshape_x`?**
  _High betweenness centrality (0.097) - this node is a cross-community bridge._
- **What connects `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.042162698412698416 - nodes in this community are weakly interconnected._
- **Why does `magli: Generalized Additive Models (GAMs) in Python` connect `magli: Generalized Additive Models (GAMs) in Python` to `Any`, `ndarray`, `ArrayLike`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Should `_mgcv_harness.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05786090005844535 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `Any`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `.gridsearch` be split into smaller, more focused modules?**
  _Cohesion score 0.13054187192118227 - nodes in this community are weakly interconnected._