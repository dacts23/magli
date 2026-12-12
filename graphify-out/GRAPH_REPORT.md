# Graph Report - magli  (2026-12-11)

## Corpus Check
- 63 files · ~130,735 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 8, .ipynb 3, .css 2)

## Summary
- 849 nodes · 1836 edges · 47 communities (30 shown, 17 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 35 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9a2723b4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- GAMCore
- plots.mjs
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- Wood Multi-term GAMCore & REML
- LinGAM
- eilers/__init__.py
- eilers/_gam.py
- PyPI Release Workflow
- test_smoothcon_basis_and_penalty_vs_r
- steps
- ndarray
- run_r_gam
- numpy
- _penalty.py
- test_api_parity.py
- app.mjs
- _smooths.py
- ndarray
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- _WoodSplineTerm
- magli: Generalized Additive Models (GAMs) in Python
- build_tp_basis
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- pytest
- _SplineTerm
- Review Focus
- wood/__init__.py
- test_wood_bases.py
- Interactive Learning Dashboard and Documentation Design
- b_spline_basis
- _FactorTerm
- predict_smooth_basis
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- _Term
- _TensorTerm
- .build_constraint_penalty

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 32 edges
2. `mountVisual()` - 26 edges
3. `run_r_gam()` - 23 edges
4. `scatterSvg()` - 21 edges
5. `LinGAM` - 20 edges
6. `GAMCore` - 19 edges
7. `LinGAM` - 19 edges
8. `plot_gamcore_decomposition()` - 18 edges
9. `build_smooth_basis()` - 18 edges
10. `escapeHtml()` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py
- `Simon Wood Penalized Regression Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/wood.rst → src/magli/wood/_lingam.py
- `test_audit2_input_formula_and_zero_weight_validation()` --calls--> `parse_formula()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_formula.py
- `test_audit_regressions_fixed()` --calls--> `parse_formula()`  [INFERRED]
  tests/test_api_parity.py → src/magli/_formula.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (47 total, 17 thin omitted)

### Community 0 - "GAMCore"
Cohesion: 0.18
Nodes (4): _assemble_penalty_from_bases(), GAMCore, _eval_k_combo(), _solve_constrained()

### Community 1 - "plots.mjs"
Cohesion: 0.19
Nodes (38): basisModel(), centeringModel(), conditioningModel(), constraintsModel(), curveSvg(), diagnosticsModel(), differencePenaltyNorm(), emptySvg() (+30 more)

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.13
Nodes (15): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+7 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "Wood Multi-term GAMCore & REML"
Cohesion: 0.18
Nodes (4): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, _check_univariate_x(), LinGAM

### Community 6 - "LinGAM"
Cohesion: 0.17
Nodes (6): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM

### Community 7 - "eilers/__init__.py"
Cohesion: 0.05
Nodes (8): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function(), _pirls_factors(), solve_pirls()

### Community 8 - "eilers/_gam.py"
Cohesion: 0.05
Nodes (22): _fit_summary_stats(), _eval_ast(), _flatten_plus(), parse_formula(), _import_pyplot(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition() (+14 more)

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 11 - "steps"
Cohesion: 0.10
Nodes (22): runs-on, steps, jobs, docs, test, python-version, name, on (+14 more)

### Community 13 - "run_r_gam"
Cohesion: 0.08
Nodes (12): data_and_r(), test_predict_terms_and_se_fit_vs_r(), test_random_effects_re_vs_r(), test_select_shrinkage_smooths(), test_summary_inference_vs_r(), test_varying_coefficient_by_vs_r(), r_mgcv_suite(), run_r_gam() (+4 more)

### Community 14 - "numpy"
Cohesion: 0.08
Nodes (17): test_gridsearch_both_backends(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids(), test_eilers_constrained_and_high_lam_noise_pvalues(), test_eilers_constrained_small_scale() (+9 more)

### Community 15 - "_penalty.py"
Cohesion: 0.24
Nodes (3): circular_second_diff_penalty(), ridge_penalty(), shape_constraint_penalty()

### Community 16 - "test_api_parity.py"
Cohesion: 0.06
Nodes (16): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit_fixes_comprehensive(), test_audit_regressions_fixed(), test_deviance_explained_matches_stats_on_tiny_y(), test_gamcore_lifecycle_and_methods() (+8 more)

### Community 17 - "app.mjs"
Cohesion: 0.09
Nodes (33): bindLesson(), browserProgress(), checksMarkup(), escapeHtml(), guideCache, GUIDES, hasGuide(), homeMarkup() (+25 more)

### Community 18 - "_smooths.py"
Cohesion: 0.14
Nodes (14): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des(), _cwrap() (+6 more)

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "_WoodSplineTerm"
Cohesion: 0.20
Nodes (4): _append_select_null_penalty(), _cached_columns(), _validate_by(), _WoodSplineTerm

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 26 - "build_tp_basis"
Cohesion: 0.18
Nodes (6): build_tp_basis(), _eta_1d(), _eta_1d_matmul(), _top_k_eig(), _wood_qt(), test_wood_chunked_tp_matches_direct()

### Community 30 - "pytest"
Cohesion: 0.12
Nodes (10): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+2 more)

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "wood/__init__.py"
Cohesion: 0.14
Nodes (8): _pop_alias(), GAMCore, absorb_sum_to_zero_constraint(), rescale_penalty(), _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm, _WoodTensorTerm

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (18): test_all_univariate_bases(), test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_nan_prediction_propagates_for_bspline_bases() (+10 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 40 - "predict_smooth_basis"
Cohesion: 0.22
Nodes (4): _khatri_rao(), _kron_blocks(), _pair_m(), predict_smooth_basis()

### Community 43 - "_Term"
Cohesion: 0.22
Nodes (5): _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), instantiate_terms(), _Term

### Community 44 - "_TensorTerm"
Cohesion: 0.22
Nodes (3): _kron_sum(), second_diff_penalty(), _TensorTerm

### Community 46 - ".build_constraint_penalty"
Cohesion: 0.50
Nodes (3): Shape Constraints API, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows`, `Discrete Difference Penalty Matrix` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 348 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `GAMCore`, `wood/__init__.py`, `._parse_search_terms`, `eilers/_gam.py`, `ndarray`, `._build_model_matrix`?**
  _High betweenness centrality (0.089) - this node is a cross-community bridge._
- **What connects `magli`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.13043478260869565 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1349206349206349 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._
- **Should `eilers/__init__.py` be split into smaller, more focused modules?**
  _Cohesion score 0.054901960784313725 - nodes in this community are weakly interconnected._