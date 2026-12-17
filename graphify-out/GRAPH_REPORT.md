# Graph Report - magli  (2026-12-17)

## Corpus Check
- 63 files · ~137,260 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 8, .ipynb 3, .css 2)

## Summary
- 900 nodes · 2017 edges · 49 communities (32 shown, 17 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 48 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b738ffb3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _SplineTerm
- _TensorTerm
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- eilers/_gam.py
- GAMCore
- eilers/__init__.py
- b_spline_basis
- PyPI Release Workflow
- test_smoothcon_basis_and_penalty_vs_r
- steps
- _optimizer.py
- run_r_gam
- numpy
- ndarray
- test_api_parity.py
- app.mjs
- _smooths.py
- parse_formula
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- test_wood_summary_vs_r.py
- magli: Generalized Additive Models (GAMs) in Python
- LinGAM
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- pytest
- wood/__init__.py
- Review Focus
- predict_smooth_basis
- test_wood_bases.py
- build_tp_basis
- Interactive Learning Dashboard and Documentation Design
- eilers/_terms.py
- eilers/__init__.py
- test_cyclic_bases_reject_small_k
- test_predict_wrong_1d_length_raises_value_error
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- 13_eilers_vs_wood_comparison.py
- 14_wood_basis_decomposition_plots.py
- 15_eilers_basis_decomposition_plots.py
- test_audit4_fixed_cases_vs_r
- test_lingam_lifecycle_and_methods
- test_check_and_anova_both_backends

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 34 edges
2. `run_r_gam()` - 28 edges
3. `escapeHtml()` - 26 edges
4. `mountVisual()` - 26 edges
5. `scatterSvg()` - 21 edges
6. `GAMCore` - 21 edges
7. `_require_int()` - 20 edges
8. `LinGAM` - 20 edges
9. `LinGAM` - 19 edges
10. `_require_nonneg_float()` - 18 edges

## Surprising Connections (you probably didn't know these)
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py
- `Simon Wood Penalized Regression Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/wood.rst → src/magli/wood/_lingam.py
- `test_audit_fixes_comprehensive()` --calls--> `build_tp_basis()`  [INFERRED]
  tests/test_api_parity.py → src/magli/wood/_smooths.py
- `test_wood_chunked_tp_matches_direct()` --calls--> `predict_smooth_basis()`  [INFERRED]
  tests/test_wood_bases.py → src/magli/wood/_smooths.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (49 total, 17 thin omitted)

### Community 0 - "_SplineTerm"
Cohesion: 0.20
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 1 - "_TensorTerm"
Cohesion: 0.25
Nodes (3): _kron_blocks(), _kron_sum(), _TensorTerm

### Community 2 - "_GAMBase"
Cohesion: 0.07
Nodes (4): _active_x(), _GAMBase, _validate_weights(), _validate_xyw()

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.12
Nodes (15): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+7 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "eilers/_gam.py"
Cohesion: 0.18
Nodes (8): _assemble_penalty_from_bases(), _eval_k_combo(), _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), _solve_constrained(), instantiate_terms(), _Term

### Community 6 - "GAMCore"
Cohesion: 0.09
Nodes (5): Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GAMCore, LinGAM

### Community 7 - "eilers/__init__.py"
Cohesion: 0.07
Nodes (3): plot_fit(), sigmoid(), _concrete_demo()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 11 - "steps"
Cohesion: 0.10
Nodes (22): runs-on, steps, jobs, docs, test, python-version, name, on (+14 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.07
Nodes (24): _fit_summary_stats(), _compute_term_tests(), _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), fit_wood_engine(), _eval(), _gcv_score_and_grad() (+16 more)

### Community 13 - "run_r_gam"
Cohesion: 0.12
Nodes (6): r_mgcv_suite(), run_r_gam(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r(), test_tensor_interaction_ti_vs_r(), test_tensor_product_vs_r()

### Community 14 - "numpy"
Cohesion: 0.07
Nodes (19): test_audit_fixes_comprehensive(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids() (+11 more)

### Community 16 - "test_api_parity.py"
Cohesion: 0.08
Nodes (11): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_gamcore_lifecycle_and_methods(), test_gridsearch_both_backends(), test_import_and_factory(), test_lingam_conflicting_aliases_and_1d_feature_names() (+3 more)

### Community 17 - "app.mjs"
Cohesion: 0.07
Nodes (70): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+62 more)

### Community 18 - "_smooths.py"
Cohesion: 0.12
Nodes (16): absorb_sum_to_zero_constraint(), build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des() (+8 more)

### Community 19 - "parse_formula"
Cohesion: 0.24
Nodes (5): _eval_ast(), _flatten_plus(), parse_formula(), test_audit2_input_formula_and_zero_weight_validation(), test_audit_regressions_fixed()

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "test_wood_summary_vs_r.py"
Cohesion: 0.09
Nodes (10): data_and_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_check_and_anova_vs_r(), test_predict_terms_and_se_fit_vs_r(), test_random_effects_re_vs_r(), test_review_fixes_vs_r(), test_select_shrinkage_smooths() (+2 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 26 - "LinGAM"
Cohesion: 0.16
Nodes (6): Smoothing Parameter Tuning & Grid Search, Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, GCV Curve and Effective Degrees of Freedom (EDF), _check_univariate_x(), LinGAM

### Community 30 - "pytest"
Cohesion: 0.14
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 31 - "wood/__init__.py"
Cohesion: 0.06
Nodes (18): _pop_alias(), _require_int(), _require_nonneg_float(), _import_pyplot(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _profile_predictors() (+10 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "predict_smooth_basis"
Cohesion: 0.29
Nodes (3): _eta_1d_matmul(), _pair_m(), predict_smooth_basis()

### Community 34 - "test_wood_bases.py"
Cohesion: 0.07
Nodes (13): test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_periodic_constraint(), test_tensor_mismatched_sequence_lengths_raise(), test_tensor_product_basis(), test_ti_pure_interaction() (+5 more)

### Community 35 - "build_tp_basis"
Cohesion: 0.20
Nodes (6): build_tp_basis(), _eta_1d(), _top_k_eig(), _wood_qt(), test_ts_shrinks_null_space(), test_wood_chunked_tp_matches_direct()

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "eilers/_terms.py"
Cohesion: 0.18
Nodes (4): circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty()

### Community 39 - "test_cyclic_bases_reject_small_k"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 40 - "test_predict_wrong_1d_length_raises_value_error"
Cohesion: 0.29
Nodes (3): test_deviance_explained_matches_stats_on_tiny_y(), test_predict_wrong_1d_length_raises_value_error(), test_zero_residual_likelihood_and_diagnostics()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `Simon Wood Penalized Regression Splines` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 371 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `eilers/_gam.py`, `GAMCore`, `wood/__init__.py`?**
  _High betweenness centrality (0.087) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.06666666666666667 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12183908045977011 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._
- **Should `GAMCore` be split into smaller, more focused modules?**
  _Cohesion score 0.09191919191919191 - nodes in this community are weakly interconnected._