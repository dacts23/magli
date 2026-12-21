# Graph Report - magli  (2026-12-21)

## Corpus Check
- 65 files · ~148,313 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 993 nodes · 2246 edges · 56 communities (36 shown, 20 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 70 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0eabd977`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _penalty.py
- LinGAM
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- plot_gamcore_decomposition
- GAMCore
- eilers/__init__.py
- b_spline_basis
- PyPI Release Workflow
- parse_formula
- steps
- _optimizer.py
- wood/__init__.py
- numpy
- _base.py
- pytest
- app.mjs
- wood/__init__.py
- LinGAM
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- pytest
- magli: Generalized Additive Models (GAMs) in Python
- _tests.py
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- _WoodSplineTerm
- _SplineTerm
- Review Focus
- eilers/_gam.py
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _TensorTerm
- eilers/__init__.py
- ndarray
- parametrize
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_smoothcon_basis_and_penalty_vs_r
- test_wood_audit2_optimizer_re_and_knots_guards
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- test_audit13_wood_fixes
- test_wood_constraint_validation
- test_m_option_validated_and_coerced
- test_engine_drops_stale_aic_keys
- test_ti_pure_interaction
- test_periodic_constraint
- test_cs_canonical_null_space_shrinkage
- test_blind_spot_parity.py
- _Term
- test_predict_wrong_1d_length_raises_value_error

## God Nodes (most connected - your core abstractions)
1. `run_r_gam()` - 35 edges
2. `_GAMBase` - 34 edges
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
- `test_ts_shrinks_null_space()` --calls--> `build_tp_basis()`  [INFERRED]
  tests/test_wood_bases.py → src/magli/wood/_smooths.py
- `test_audit11_edge_case_validation()` --calls--> `_require_nonneg_float()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_base.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (56 total, 20 thin omitted)

### Community 0 - "_penalty.py"
Cohesion: 0.24
Nodes (3): circular_second_diff_penalty(), ridge_penalty(), shape_constraint_penalty()

### Community 1 - "LinGAM"
Cohesion: 0.14
Nodes (7): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), _check_univariate_x(), LinGAM

### Community 2 - "_GAMBase"
Cohesion: 0.07
Nodes (5): _GAMBase, _validate_weights(), _validate_y(), check_basis_dim(), compare_anova()

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.12
Nodes (17): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+9 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "plot_gamcore_decomposition"
Cohesion: 0.17
Nodes (10): _validate_xyw(), _categorical_only_cols(), _import_pyplot(), _plot_category_bars(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _plot_tensor_panel() (+2 more)

### Community 7 - "eilers/__init__.py"
Cohesion: 0.08
Nodes (7): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), test_summary_inference_vs_r(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r()

### Community 8 - "b_spline_basis"
Cohesion: 0.13
Nodes (5): b_spline_basis(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids(), test_periodic_bspline_partition_of_unity_and_continuity(), test_solve_pirls_direct()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "parse_formula"
Cohesion: 0.31
Nodes (3): _eval_ast(), _flatten_plus(), parse_formula()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.12
Nodes (15): _fit_summary_stats(), _qr_compress(), _compute_term_tests(), _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), fit_wood_engine(), _eval() (+7 more)

### Community 13 - "wood/__init__.py"
Cohesion: 0.10
Nodes (5): _active_x(), GAMCore, _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm

### Community 14 - "numpy"
Cohesion: 0.05
Nodes (18): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam() (+10 more)

### Community 15 - "_base.py"
Cohesion: 0.12
Nodes (8): _expand_per_axis(), _iter_1d(), _kron_blocks(), _pop_alias(), _require_int(), _require_nonneg_float(), _resolve_lingam_params(), _validate_by()

### Community 16 - "pytest"
Cohesion: 0.06
Nodes (20): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit11_edge_case_validation(), test_audit12_plotting_categories_and_validation(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots() (+12 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "wood/__init__.py"
Cohesion: 0.09
Nodes (23): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis(), _c_spline_des() (+15 more)

### Community 19 - "LinGAM"
Cohesion: 0.20
Nodes (3): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "pytest"
Cohesion: 0.05
Nodes (21): data_and_r(), test_audit10_fixes_vs_r(), test_audit11_fixes_vs_r(), test_audit12_fixes_vs_r(), test_audit13_fixes_vs_r(), test_audit4_fixed_cases_vs_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r() (+13 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 26 - "_tests.py"
Cohesion: 0.17
Nodes (8): _liu2(), _mroot_t(), _psum_chisq(), _tail_r(), wood_re_test(), wood_test_stat(), test_audit5_reml_penalty_re_underdetermined_gridsearch_cache_and_order(), test_wood_audit4_weights_gcv_tensor_re_tp_plot_liu2_and_method()

### Community 30 - "_WoodSplineTerm"
Cohesion: 0.13
Nodes (7): _khatri_rao(), absorb_sum_to_zero_constraint(), rescale_penalty(), _append_select_null_penalty(), _cached_columns(), _WoodSplineTerm, _WoodTensorTerm

### Community 31 - "_SplineTerm"
Cohesion: 0.20
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "eilers/_gam.py"
Cohesion: 0.21
Nodes (9): _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _init_constrained_coef(), _solve_constrained(), _solve_constrained_grid() (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.08
Nodes (12): test_audit12_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_audit_cc_boundary_knots_and_nan_solver(), test_gcv_method(), test_multi_penalty_reml_and_gcv(), test_tensor_mismatched_sequence_lengths_raise(), test_tensor_product_basis(), test_ts_shrinks_null_space() (+4 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_TensorTerm"
Cohesion: 0.25
Nodes (3): _kron_sum(), second_diff_penalty(), _TensorTerm

### Community 38 - "eilers/__init__.py"
Cohesion: 0.14
Nodes (4): wood_test_function(), wood_test_function(), _pirls_factors(), solve_pirls()

### Community 40 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 53 - "test_blind_spot_parity.py"
Cohesion: 0.10
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 54 - "_Term"
Cohesion: 0.22
Nodes (5): _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), instantiate_terms(), _Term

### Community 55 - "test_predict_wrong_1d_length_raises_value_error"
Cohesion: 0.29
Nodes (3): test_deviance_explained_matches_stats_on_tiny_y(), test_predict_wrong_1d_length_raises_value_error(), test_zero_residual_likelihood_and_diagnostics()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 418 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **20 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `LinGAM`, `eilers/_gam.py`, `GAMCore`, `wood/__init__.py`, `_base.py`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **What connects `magli`, `Simon Wood Penalized Regression Splines`, `Restricted Maximum Likelihood (REML) Criterion` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `LinGAM` be split into smaller, more focused modules?**
  _Cohesion score 0.14039408866995073 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.06568832983927324 - nodes in this community are weakly interconnected._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11693548387096774 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._