# Graph Report - magli  (2026-12-23)

## Corpus Check
- 68 files · ~182,385 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1194 nodes · 2843 edges · 67 communities (39 shown, 28 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 99 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `99796ead`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- pytest
- generate_dashboard_data.py
- predict_smooth_basis
- GitHub Pages CI/CD Workflow
- GAMCore
- b_spline_basis
- matplotlib_pyplot
- PyPI Release Workflow
- parse_formula
- steps
- _optimizer.py
- LinGAM
- test_eilers_features.py
- _base.py
- pytest
- app.mjs
- _smooths.py
- eilers/_terms.py
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- GAMCore
- magli: Generalized Additive Models (GAMs) in Python
- ndarray
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- ndarray
- _require_int
- Review Focus
- plot_gamcore_decomposition
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- test_mgcv_harness.py
- _GAMBase
- parametrize
- eilers/_gam.py
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- wood/__init__.py
- test_smoothcon_basis_and_penalty_vs_r
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- .predict
- .gridsearch
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- fit_wood_engine
- numpy
- test_multiterm_reml_vs_r
- test_tensor_product_vs_r
- ._check_fitted
- _psum_chisq
- build_tp_basis
- _SplineTerm
- LinGAM
- eilers/__init__.py
- apply_side_constraints
- 14_wood_basis_decomposition_plots.py
- 15_eilers_basis_decomposition_plots.py
- _dependent_smooth_columns
- _pair_m
- test_fixed_sp_vs_r
- test_tensor_interaction_ti_vs_r

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 63 edges
2. `run_r()` - 56 edges
3. `run_r_gam()` - 35 edges
4. `escapeHtml()` - 27 edges
5. `mountVisual()` - 27 edges
6. `_require_int()` - 27 edges
7. `fit_wood_engine()` - 26 edges
8. `build_smooth_basis()` - 25 edges
9. `GAMCore` - 23 edges
10. `plot_gamcore_decomposition()` - 22 edges

## Surprising Connections (you probably didn't know these)
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py
- `Simon Wood Penalized Regression Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/wood.rst → src/magli/wood/_lingam.py
- `test_ts_shrinks_null_space()` --calls--> `build_tp_basis()`  [INFERRED]
  tests/test_wood_bases.py → src/magli/wood/_smooths.py
- `test_audit11_edge_case_validation()` --calls--> `_require_nonneg_float()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_base.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (67 total, 28 thin omitted)

### Community 0 - "pytest"
Cohesion: 0.05
Nodes (28): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+20 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.08
Nodes (21): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+13 more)

### Community 3 - "predict_smooth_basis"
Cohesion: 0.22
Nodes (4): predict_smooth_basis(), _append_select_null_penalty(), _by_allows_constraint(), _cached_columns()

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "b_spline_basis"
Cohesion: 0.17
Nodes (3): _khatri_rao(), b_spline_basis(), test_solve_pirls_direct()

### Community 7 - "matplotlib_pyplot"
Cohesion: 0.06
Nodes (7): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), test_audit7_validation_check_and_plots(), test_check_and_anova_both_backends(), test_ponytail_audit_regression_fixes()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "parse_formula"
Cohesion: 0.43
Nodes (3): _eval_ast(), _flatten_plus(), parse_formula()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.15
Nodes (11): _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), _gcv_score_and_grad(), _ml_range_logdet_and_inv(), _overlap_log_det_and_grad(), _reml_score_and_grad(), _setup_penalties() (+3 more)

### Community 13 - "LinGAM"
Cohesion: 0.17
Nodes (4): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, _check_univariate_x(), LinGAM

### Community 14 - "test_eilers_features.py"
Cohesion: 0.05
Nodes (21): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning() (+13 more)

### Community 15 - "_base.py"
Cohesion: 0.14
Nodes (7): check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _single_model_anova_result(), _term_contribution_without_by()

### Community 16 - "pytest"
Cohesion: 0.05
Nodes (21): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit_fixes_comprehensive() (+13 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_smooths.py"
Cohesion: 0.13
Nodes (15): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des(), _cwrap() (+7 more)

### Community 19 - "eilers/_terms.py"
Cohesion: 0.13
Nodes (7): _kron_blocks(), _kron_sum(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty(), _TensorTerm

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "GAMCore"
Cohesion: 0.17
Nodes (3): _qr_compress(), GAMCore, _precompute_k()

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation, Interactive Tutorials & Demo Scripts (+7 more)

### Community 26 - "ndarray"
Cohesion: 0.15
Nodes (5): _set_lams_from_combo(), _FactorTerm, instantiate_terms(), _LinearTerm, _Term

### Community 31 - "_require_int"
Cohesion: 0.11
Nodes (10): _expand_per_axis(), _iter_1d(), _require_bool(), _require_int(), _require_nonneg_float(), _resolve_lingam_params(), _validate_scale(), _validate_xyw() (+2 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "plot_gamcore_decomposition"
Cohesion: 0.18
Nodes (9): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.06
Nodes (17): test_audit12_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_audit_cc_boundary_knots_and_nan_solver(), test_cs_canonical_null_space_shrinkage(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_periodic_constraint() (+9 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "test_mgcv_harness.py"
Cohesion: 0.33
Nodes (4): mgcv_info(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit()

### Community 39 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 40 - "eilers/_gam.py"
Cohesion: 0.17
Nodes (11): _active_x(), _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _init_constrained_coef(), _precompute_penalty_bases() (+3 more)

### Community 43 - "wood/__init__.py"
Cohesion: 0.15
Nodes (8): _pop_alias(), absorb_sum_to_zero_constraint(), rescale_penalty(), _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm, _WoodSplineTerm, _WoodTensorTerm

### Community 45 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 49 - "fit_wood_engine"
Cohesion: 0.12
Nodes (10): _fit_summary_stats(), _normalize_wood_method(), fit_wood_engine(), _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt(), test_audit13_wood_fixes() (+2 more)

### Community 50 - "numpy"
Cohesion: 0.07
Nodes (58): run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv(), test_check_multidim_by_gradient_overlap_vs_mgcv() (+50 more)

### Community 55 - "_psum_chisq"
Cohesion: 0.14
Nodes (12): _compute_term_tests(), _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r() (+4 more)

### Community 56 - "build_tp_basis"
Cohesion: 0.18
Nodes (6): build_tp_basis(), _eta_1d(), _eta_1d_matmul(), _top_k_eig(), _wood_qt(), test_wood_chunked_tp_matches_direct()

### Community 57 - "_SplineTerm"
Cohesion: 0.20
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 58 - "LinGAM"
Cohesion: 0.17
Nodes (4): Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, LinGAM

### Community 60 - "apply_side_constraints"
Cohesion: 0.33
Nodes (3): apply_side_constraints(), _augment_smooth_matrix(), _drop_smooth_columns()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 475 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `Any`, `GAMCore`, `.aic`, `eilers/_gam.py`, `.predict`, `.partial_dependence`, `._check_fitted`, `GAMCore`, `LinGAM`, `ndarray`, `_require_int`?**
  _High betweenness centrality (0.117) - this node is a cross-community bridge._
- **What connects `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `pytest` be split into smaller, more focused modules?**
  _Cohesion score 0.052429667519181586 - nodes in this community are weakly interconnected._
- **Why does `GAMCore` connect `GAMCore` to `Any`, `_GAMBase`, `eilers/_gam.py`, `LinGAM`, `eilers/__init__.py`, `_require_int`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08181818181818182 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `Any`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Should `Any` be split into smaller, more focused modules?**
  _Cohesion score 0.09666666666666666 - nodes in this community are weakly interconnected._