# Graph Report - magli  (2026-12-20)

## Corpus Check
- 65 files · ~146,355 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 979 nodes · 2256 edges · 46 communities (30 shown, 16 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 67 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `49b2b2ce`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- eilers/_terms.py
- LinGAM
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- plot_gamcore_decomposition
- GAMCore
- eilers/__init__.py
- _base.py
- PyPI Release Workflow
- parse_formula
- steps
- _optimizer.py
- _psum_chisq
- numpy
- wood/__init__.py
- numpy
- app.mjs
- wood/__init__.py
- LinGAM
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- test_wood_summary_vs_r.py
- magli: Generalized Additive Models (GAMs) in Python
- _require_nonneg_float
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- test_blind_spot_parity.py
- _pirls_factors
- Review Focus
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- 13_eilers_vs_wood_comparison.py
- 14_wood_basis_decomposition_plots.py
- eilers/_gam.py
- 15_eilers_basis_decomposition_plots.py
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_smoothcon_basis_and_penalty_vs_r
- 10_engineering_case_study.py
- matplotlib_pyplot

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 34 edges
2. `run_r_gam()` - 34 edges
3. `escapeHtml()` - 27 edges
4. `mountVisual()` - 27 edges
5. `_require_int()` - 27 edges
6. `plot_gamcore_decomposition()` - 22 edges
7. `scatterSvg()` - 21 edges
8. `_require_nonneg_float()` - 21 edges
9. `_validate_xyw()` - 21 edges
10. `GAMCore` - 21 edges

## Surprising Connections (you probably didn't know these)
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py
- `Simon Wood Penalized Regression Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/wood.rst → src/magli/wood/_lingam.py
- `test_audit11_edge_case_validation()` --calls--> `_require_nonneg_float()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_base.py
- `test_audit7_validation_check_and_plots()` --calls--> `_expand_per_axis()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_base.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (46 total, 16 thin omitted)

### Community 0 - "eilers/_terms.py"
Cohesion: 0.11
Nodes (8): _khatri_rao(), _kron_blocks(), _kron_sum(), circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty(), _TensorTerm

### Community 1 - "LinGAM"
Cohesion: 0.15
Nodes (6): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM

### Community 2 - "_GAMBase"
Cohesion: 0.06
Nodes (4): _active_x(), _GAMBase, _validate_weights(), GAMCore

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.14
Nodes (17): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+9 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "plot_gamcore_decomposition"
Cohesion: 0.17
Nodes (9): _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel(), _profile_predictors() (+1 more)

### Community 6 - "GAMCore"
Cohesion: 0.14
Nodes (8): _assemble_penalty_from_bases(), _constrained_converged(), GAMCore, _eval_k_combo(), _init_constrained_coef(), _solve_constrained(), _solve_constrained_grid(), test_audit8_constrained_gridsearch_and_tiny_scale()

### Community 8 - "_base.py"
Cohesion: 0.17
Nodes (3): _validate_y(), check_basis_dim(), compare_anova()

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
Cohesion: 0.10
Nodes (17): _fit_summary_stats(), _qr_compress(), _compute_term_tests(), _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), fit_wood_engine(), _eval() (+9 more)

### Community 13 - "_psum_chisq"
Cohesion: 0.14
Nodes (9): _liu2(), _mroot_t(), _psum_chisq(), _tail_r(), wood_re_test(), wood_test_stat(), test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch(), test_audit5_reml_penalty_re_underdetermined_gridsearch_cache_and_order() (+1 more)

### Community 14 - "numpy"
Cohesion: 0.04
Nodes (22): b_spline_basis(), test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning() (+14 more)

### Community 15 - "wood/__init__.py"
Cohesion: 0.12
Nodes (10): _iter_1d(), _pop_alias(), _require_int(), _resolve_lingam_params(), _validate_xyw(), _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm (+2 more)

### Community 16 - "numpy"
Cohesion: 0.07
Nodes (14): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit_object_complex_diag_r2_and_lingam_predict(), test_deviance_explained_matches_stats_on_tiny_y(), test_gridsearch_both_backends() (+6 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "wood/__init__.py"
Cohesion: 0.06
Nodes (27): absorb_sum_to_zero_constraint(), build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis() (+19 more)

### Community 19 - "LinGAM"
Cohesion: 0.18
Nodes (4): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, _check_univariate_x(), LinGAM

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "test_wood_summary_vs_r.py"
Cohesion: 0.07
Nodes (18): test_audit3_univariate_guard_aliases_and_live_formula(), data_and_r(), test_audit11_fixes_vs_r(), test_audit12_fixes_vs_r(), test_audit4_fixed_cases_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_audit7_fixed_cases_vs_r() (+10 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 26 - "_require_nonneg_float"
Cohesion: 0.18
Nodes (3): _expand_per_axis(), _require_nonneg_float(), _validate_by()

### Community 30 - "test_blind_spot_parity.py"
Cohesion: 0.08
Nodes (15): test_audit_fixes_comprehensive(), test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r() (+7 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (20): test_all_univariate_bases(), test_audit12_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_audit_cc_boundary_knots_and_nan_solver(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_m_option_validated_and_coerced() (+12 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 39 - "eilers/_gam.py"
Cohesion: 0.09
Nodes (12): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), _FactorTerm (+4 more)

### Community 49 - "matplotlib_pyplot"
Cohesion: 0.12
Nodes (6): _concrete_demo(), test_audit7_validation_check_and_plots(), test_check_and_anova_both_backends(), test_gamcore_lifecycle_and_methods(), test_lingam_conflicting_aliases_and_1d_feature_names(), test_lingam_lifecycle_and_methods()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 410 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **16 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `LinGAM`, `GAMCore`, `eilers/_gam.py`, `_base.py`, `wood/__init__.py`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **What connects `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `eilers/_terms.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10582010582010581 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.055944055944055944 - nodes in this community are weakly interconnected._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14285714285714285 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._