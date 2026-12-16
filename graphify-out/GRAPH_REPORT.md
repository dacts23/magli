# Graph Report - magli  (2026-12-15)

## Corpus Check
- 63 files · ~132,562 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 8, .ipynb 3, .css 2)

## Summary
- 860 nodes · 1865 edges · 41 communities (29 shown, 12 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 40 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `a48ac4f3`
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
- wood/__init__.py
- PyPI Release Workflow
- test_smoothcon_basis_and_penalty_vs_r
- steps
- _optimizer.py
- run_r_gam
- numpy
- eilers/_gam.py
- test_api_parity.py
- app.mjs
- _smooths.py
- parse_formula
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- ndarray
- magli: Generalized Additive Models (GAMs) in Python
- eilers/_terms.py
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- pytest
- plot_gamcore_decomposition
- Review Focus
- _tests.py
- test_wood_bases.py
- ._fit_internal
- Interactive Learning Dashboard and Documentation Design
- eilers/_gam.py
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 32 edges
2. `mountVisual()` - 26 edges
3. `run_r_gam()` - 24 edges
4. `scatterSvg()` - 21 edges
5. `GAMCore` - 21 edges
6. `LinGAM` - 20 edges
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

## Communities (41 total, 12 thin omitted)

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
Cohesion: 0.20
Nodes (3): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM

### Community 6 - "LinGAM"
Cohesion: 0.17
Nodes (6): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM

### Community 7 - "eilers/__init__.py"
Cohesion: 0.05
Nodes (8): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function(), _pirls_factors(), solve_pirls()

### Community 8 - "wood/__init__.py"
Cohesion: 0.20
Nodes (4): GAMCore, _default_spline_m_1d(), instantiate_wood_terms(), _WoodFactorTerm

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 11 - "steps"
Cohesion: 0.10
Nodes (22): runs-on, steps, jobs, docs, test, python-version, name, on (+14 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.16
Nodes (9): _fit_summary_stats(), _compute_term_tests(), _edf2_per_coef(), _eval_wood_criterion(), fit_wood_engine(), _eval(), _init_rho(), _setup_penalties() (+1 more)

### Community 13 - "run_r_gam"
Cohesion: 0.07
Nodes (13): data_and_r(), test_audit4_fixed_cases_vs_r(), test_predict_terms_and_se_fit_vs_r(), test_random_effects_re_vs_r(), test_select_shrinkage_smooths(), test_summary_inference_vs_r(), test_varying_coefficient_by_vs_r(), r_mgcv_suite() (+5 more)

### Community 14 - "numpy"
Cohesion: 0.07
Nodes (18): test_gridsearch_both_backends(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam(), test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids(), test_eilers_constrained_and_high_lam_noise_pvalues() (+10 more)

### Community 15 - "eilers/_gam.py"
Cohesion: 0.05
Nodes (15): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _kron_sum(), b_spline_basis(), _set_lams_from_combo(), circular_second_diff_penalty() (+7 more)

### Community 16 - "test_api_parity.py"
Cohesion: 0.06
Nodes (16): Observation Weights for Outlier Handling, test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit2_input_formula_and_zero_weight_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit_fixes_comprehensive(), test_audit_regressions_fixed(), test_deviance_explained_matches_stats_on_tiny_y(), test_gamcore_lifecycle_and_methods() (+8 more)

### Community 17 - "app.mjs"
Cohesion: 0.09
Nodes (33): bindLesson(), browserProgress(), checksMarkup(), escapeHtml(), guideCache, GUIDES, hasGuide(), homeMarkup() (+25 more)

### Community 18 - "_smooths.py"
Cohesion: 0.06
Nodes (29): absorb_sum_to_zero_constraint(), build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis() (+21 more)

### Community 19 - "parse_formula"
Cohesion: 0.31
Nodes (3): _eval_ast(), _flatten_plus(), parse_formula()

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.12
Nodes (15): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation (+7 more)

### Community 26 - "eilers/_terms.py"
Cohesion: 0.17
Nodes (4): _check_univariate_x(), _khatri_rao(), _kron_blocks(), _pop_alias()

### Community 30 - "pytest"
Cohesion: 0.12
Nodes (10): test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r() (+2 more)

### Community 31 - "plot_gamcore_decomposition"
Cohesion: 0.23
Nodes (6): _import_pyplot(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _profile_predictors(), _shade_extrap()

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "_tests.py"
Cohesion: 0.22
Nodes (5): _liu2(), _mroot_t(), _psum_chisq(), wood_re_test(), wood_test_stat()

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (18): test_all_univariate_bases(), test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch(), test_cyclic_bases_reject_small_k(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_nan_prediction_propagates_for_bspline_bases() (+10 more)

### Community 35 - "._fit_internal"
Cohesion: 0.19
Nodes (3): _assemble_penalty_from_bases(), _eval_k_combo(), _solve_constrained()

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "eilers/_gam.py"
Cohesion: 0.18
Nodes (4): _precompute_k(), _precompute_penalty_bases(), _FactorTerm, instantiate_terms()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 353 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `GAMCore`, `._fit_internal`, `eilers/_gam.py`, `.fit`, `wood/__init__.py`, `ndarray`, `eilers/_terms.py`?**
  _High betweenness centrality (0.090) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.12333333333333334 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Should `generate_dashboard_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1349206349206349 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._
- **Should `eilers/__init__.py` be split into smaller, more focused modules?**
  _Cohesion score 0.054901960784313725 - nodes in this community are weakly interconnected._