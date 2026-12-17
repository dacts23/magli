# Graph Report - magli  (2026-12-17)

## Corpus Check
- 64 files · ~139,200 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 8, .ipynb 3, .css 2)

## Summary
- 921 nodes · 2085 edges · 53 communities (32 shown, 21 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `8d3c797e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- ndarray
- eilers/_gam.py
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- eilers/__init__.py
- GAMCore
- eilers/__init__.py
- _WoodSplineTerm
- PyPI Release Workflow
- test_smoothcon_basis_and_penalty_vs_r
- steps
- _optimizer.py
- run_r_gam
- numpy
- wood/_terms.py
- test_api_parity.py
- app.mjs
- _smooths.py
- LinGAM
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- test_wood_summary_vs_r.py
- magli: Generalized Additive Models (GAMs) in Python
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- pytest
- _validate_xyw
- Review Focus
- plot_gamcore_decomposition
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _TensorTerm
- build_tp_basis
- wood/_gam.py
- test_predict_wrong_1d_length_raises_value_error
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- b_spline_basis
- _penalty.py
- parse_formula
- test_audit4_fixed_cases_vs_r
- _Term
- _pair_m
- .build_constraint_penalty
- 14_wood_basis_decomposition_plots.py
- 15_eilers_basis_decomposition_plots.py
- .build_penalty

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 34 edges
2. `run_r_gam()` - 29 edges
3. `escapeHtml()` - 27 edges
4. `mountVisual()` - 27 edges
5. `_require_int()` - 26 edges
6. `scatterSvg()` - 21 edges
7. `_require_nonneg_float()` - 21 edges
8. `GAMCore` - 21 edges
9. `LinGAM` - 20 edges
10. `LinGAM` - 19 edges

## Surprising Connections (you probably didn't know these)
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py
- `Simon Wood Penalized Regression Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/wood.rst → src/magli/wood/_lingam.py
- `test_audit7_validation_check_and_plots()` --calls--> `_expand_per_axis()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_base.py
- `test_audit2_input_formula_and_zero_weight_validation()` --calls--> `parse_formula()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_formula.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (53 total, 21 thin omitted)

### Community 1 - "eilers/_gam.py"
Cohesion: 0.11
Nodes (8): _expand_per_axis(), _pop_alias(), _require_int(), _require_nonneg_float(), _precompute_k(), _precompute_penalty_bases(), instantiate_terms(), _SplineTerm

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.13
Nodes (17): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+9 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 6 - "GAMCore"
Cohesion: 0.09
Nodes (8): Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, _assemble_penalty_from_bases(), GAMCore, _eval_k_combo(), _solve_constrained(), LinGAM

### Community 7 - "eilers/__init__.py"
Cohesion: 0.10
Nodes (4): plot_fit(), sigmoid(), _concrete_demo(), run_comparison()

### Community 8 - "_WoodSplineTerm"
Cohesion: 0.22
Nodes (4): _append_select_null_penalty(), _cached_columns(), _validate_by(), _WoodSplineTerm

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 11 - "steps"
Cohesion: 0.10
Nodes (22): runs-on, steps, jobs, docs, test, python-version, name, on (+14 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.08
Nodes (22): _fit_summary_stats(), _compute_term_tests(), _edf2_per_coef(), _eigh_pinv_solve(), _eval_wood_criterion(), fit_wood_engine(), _eval(), _gcv_score_and_grad() (+14 more)

### Community 13 - "run_r_gam"
Cohesion: 0.12
Nodes (6): r_mgcv_suite(), run_r_gam(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r(), test_tensor_interaction_ti_vs_r(), test_tensor_product_vs_r()

### Community 14 - "numpy"
Cohesion: 0.08
Nodes (17): test_audit_fixes_comprehensive(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam(), test_eilers_constrained_and_high_lam_noise_pvalues() (+9 more)

### Community 15 - "wood/_terms.py"
Cohesion: 0.16
Nodes (7): _khatri_rao(), absorb_sum_to_zero_constraint(), rescale_penalty(), _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm, _WoodTensorTerm

### Community 16 - "test_api_parity.py"
Cohesion: 0.08
Nodes (16): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_audit7_validation_check_and_plots(), test_audit_regressions_fixed(), test_check_and_anova_both_backends() (+8 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_smooths.py"
Cohesion: 0.13
Nodes (15): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des(), _cwrap() (+7 more)

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "test_wood_summary_vs_r.py"
Cohesion: 0.08
Nodes (11): data_and_r(), test_audit5_fixed_cases_vs_r(), test_audit6_fixed_cases_vs_r(), test_audit7_fixed_cases_vs_r(), test_check_and_anova_vs_r(), test_predict_terms_and_se_fit_vs_r(), test_random_effects_re_vs_r(), test_review_fixes_vs_r() (+3 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 30 - "pytest"
Cohesion: 0.10
Nodes (9): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+1 more)

### Community 31 - "_validate_xyw"
Cohesion: 0.10
Nodes (8): Smoothing Parameter Tuning & Grid Search, Restricted Maximum Likelihood (REML) Criterion, GCV Curve and Effective Degrees of Freedom (EDF), _active_x(), _check_univariate_x(), _validate_weights(), _validate_xyw(), GAMCore

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "plot_gamcore_decomposition"
Cohesion: 0.23
Nodes (6): _import_pyplot(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _profile_predictors(), _shade_extrap()

### Community 34 - "test_wood_bases.py"
Cohesion: 0.06
Nodes (17): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_nan_prediction_propagates_for_bspline_bases(), test_periodic_constraint() (+9 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_TensorTerm"
Cohesion: 0.20
Nodes (4): _kron_blocks(), _kron_sum(), second_diff_penalty(), _TensorTerm

### Community 38 - "build_tp_basis"
Cohesion: 0.17
Nodes (7): build_tp_basis(), _eta_1d(), _place_knots(), _top_k_eig(), _wood_qt(), test_ts_shrinks_null_space(), test_wood_chunked_tp_matches_direct()

### Community 40 - "test_predict_wrong_1d_length_raises_value_error"
Cohesion: 0.29
Nodes (3): test_deviance_explained_matches_stats_on_tiny_y(), test_predict_wrong_1d_length_raises_value_error(), test_zero_residual_likelihood_and_diagnostics()

### Community 43 - "b_spline_basis"
Cohesion: 0.18
Nodes (4): b_spline_basis(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids(), test_periodic_bspline_partition_of_unity_and_continuity(), test_solve_pirls_direct()

### Community 44 - "_penalty.py"
Cohesion: 0.24
Nodes (3): circular_second_diff_penalty(), ridge_penalty(), shape_constraint_penalty()

### Community 45 - "parse_formula"
Cohesion: 0.43
Nodes (3): _eval_ast(), _flatten_plus(), parse_formula()

### Community 49 - ".build_constraint_penalty"
Cohesion: 0.50
Nodes (3): Shape Constraints API, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 383 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **21 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `eilers/_gam.py`, `_validate_xyw`, `GAMCore`, `wood/_gam.py`?**
  _High betweenness centrality (0.082) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `eilers/_gam.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11051693404634581 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.0851063829787234 - nodes in this community are weakly interconnected._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12873563218390804 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._