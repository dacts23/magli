# Graph Report - magli  (2026-12-21)

## Corpus Check
- 68 files · ~179,695 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1174 nodes · 2772 edges · 50 communities (33 shown, 17 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 98 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `cdc8eaba`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- generate_dashboard_data.py
- Any
- wood/__init__.py
- GitHub Pages CI/CD Workflow
- GAMCore
- run_r_gam
- matplotlib_pyplot
- _GAMBase
- PyPI Release Workflow
- parse_formula
- steps
- _optimizer.py
- pytest
- test_eilers_features.py
- compare_anova
- pytest
- app.mjs
- _smooths.py
- eilers/_gam.py
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- check_basis_dim
- magli: Generalized Additive Models (GAMs) in Python
- ndarray
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- ndarray
- _require_int
- Review Focus
- eilers/_terms.py
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- ._check_fitted
- _FactorTerm
- _const
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- GAMCore
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- test_wood_audit2_optimizer_re_and_knots_guards
- numpy
- _psum_chisq
- LinGAM
- ndarray

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 59 edges
2. `run_r()` - 55 edges
3. `run_r_gam()` - 35 edges
4. `escapeHtml()` - 27 edges
5. `mountVisual()` - 27 edges
6. `_require_int()` - 27 edges
7. `fit_wood_engine()` - 27 edges
8. `build_smooth_basis()` - 25 edges
9. `plot_gamcore_decomposition()` - 22 edges
10. `scatterSvg()` - 21 edges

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

## Communities (50 total, 17 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.05
Nodes (17): data_and_r(), test_audit11_fixes_vs_r(), test_audit12_fixes_vs_r(), test_audit13_fixes_vs_r(), test_audit4_fixed_cases_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_audit7_fixed_cases_vs_r() (+9 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.14
Nodes (17): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+9 more)

### Community 3 - "wood/__init__.py"
Cohesion: 0.16
Nodes (6): absorb_sum_to_zero_constraint(), rescale_penalty(), apply_side_constraints(), _augment_smooth_matrix(), _dependent_smooth_columns(), _drop_smooth_columns()

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "run_r_gam"
Cohesion: 0.07
Nodes (16): _json_default(), mgcv_info(), _parse_json(), _r_prelude(), run_r_raw(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors(), test_run_r_roundtrips_payload_and_matches_fixed_sp_fit() (+8 more)

### Community 7 - "matplotlib_pyplot"
Cohesion: 0.06
Nodes (8): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function(), _pirls_factors(), solve_pirls()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "parse_formula"
Cohesion: 0.24
Nodes (5): _eval_ast(), _flatten_plus(), parse_formula(), test_audit2_input_formula_and_zero_weight_validation(), test_audit_regressions_fixed()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.13
Nodes (15): _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), fit_wood_engine(), _eval(), _eval_opt(), _gcv_score_and_grad(), _init_rho() (+7 more)

### Community 13 - "pytest"
Cohesion: 0.10
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.05
Nodes (19): b_spline_basis(), test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced() (+11 more)

### Community 15 - "compare_anova"
Cohesion: 0.16
Nodes (6): compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _single_model_anova_result(), _term_contribution_without_by()

### Community 16 - "pytest"
Cohesion: 0.05
Nodes (27): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit12_plotting_categories_and_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots(), test_audit_fixes_comprehensive(), test_audit_object_complex_diag_r2_and_lingam_predict() (+19 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_smooths.py"
Cohesion: 0.07
Nodes (26): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis(), _c_spline_des() (+18 more)

### Community 19 - "eilers/_gam.py"
Cohesion: 0.13
Nodes (5): _active_x(), _fit_summary_stats(), _normalize_wood_method(), _qr_compress(), _validate_scale()

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "check_basis_dim"
Cohesion: 0.20
Nodes (4): _validate_weights(), _validate_y(), check_basis_dim(), test_audit11_edge_case_validation()

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation, Interactive Tutorials & Demo Scripts (+7 more)

### Community 26 - "ndarray"
Cohesion: 0.09
Nodes (10): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _khatri_rao(), instantiate_terms(), _LinearTerm, _SplineTerm (+2 more)

### Community 31 - "_require_int"
Cohesion: 0.14
Nodes (7): _expand_per_axis(), _pop_alias(), _require_bool(), _require_int(), _default_spline_m_1d(), instantiate_wood_terms(), _validate_by()

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "eilers/_terms.py"
Cohesion: 0.15
Nodes (6): _kron_blocks(), _kron_sum(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty()

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (20): test_all_univariate_bases(), test_audit12_wood_fixes(), test_audit13_wood_fixes(), test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch(), test_audit_cc_boundary_knots_and_nan_solver(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method() (+12 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 44 - "GAMCore"
Cohesion: 0.11
Nodes (13): _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), GAMCore, _eval_k_combo(), _precompute_k(), _init_constrained_coef() (+5 more)

### Community 45 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 50 - "numpy"
Cohesion: 0.08
Nodes (54): run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv(), test_check_multidim_by_gradient_overlap_vs_mgcv() (+46 more)

### Community 55 - "_psum_chisq"
Cohesion: 0.14
Nodes (12): _compute_term_tests(), _liu2(), _mroot_t(), _psum_chisq(), amp_cos(), amp_sin(), parts(), _tail_r() (+4 more)

### Community 58 - "LinGAM"
Cohesion: 0.05
Nodes (23): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), _check_univariate_x() (+15 more)

### Community 70 - "ndarray"
Cohesion: 0.20
Nodes (5): _append_select_null_penalty(), _by_allows_constraint(), _cached_columns(), _WoodSplineTerm, _WoodTensorTerm

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows`, `Discrete Difference Penalty Matrix` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 467 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `Any`, `GAMCore`, `._check_fitted`, `GAMCore`, `eilers/_gam.py`, `check_basis_dim`, `LinGAM`, `ndarray`?**
  _High betweenness centrality (0.121) - this node is a cross-community bridge._
- **What connects `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.05128205128205128 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `Any`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1396011396011396 - nodes in this community are weakly interconnected._
- **Should `Any` be split into smaller, more focused modules?**
  _Cohesion score 0.09538461538461539 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._