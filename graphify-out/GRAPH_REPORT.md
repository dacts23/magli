# Graph Report - interactive-learning-dashboard  (2026-12-11)

## Corpus Check
- 61 files · ~85,971 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 5, .ipynb 3, .css 2)

## Summary
- 797 nodes · 1668 edges · 41 communities (31 shown, 10 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 33 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `031c3263`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- fit_wood_engine
- plots.mjs
- _GAMBase
- generate_dashboard_data.py
- GitHub Pages CI/CD Workflow
- Wood Multi-term GAMCore & REML
- LinGAM
- eilers/__init__.py
- plot_gamcore_decomposition
- PyPI Release Workflow
- test_smoothcon_basis_and_penalty_vs_r
- steps
- eilers/_terms.py
- pytest
- numpy
- eilers/_terms.py
- test_api_parity.py
- test_wood_summary_vs_r.py
- _smooths.py
- ndarray
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- wood/__init__.py
- magli: Generalized Additive Models (GAMs) in Python
- build_tp_basis
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- predict_smooth_basis
- _SplineTerm
- Review Focus
- _TensorTerm
- pytest
- test_wood_vs_r.py
- Interactive Learning Dashboard and Documentation Design
- b_spline_basis
- test_cyclic_bases_reject_small_k
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 34 edges
2. `mountVisual()` - 22 edges
3. `run_r_gam()` - 21 edges
4. `LinGAM` - 18 edges
5. `LinGAM` - 18 edges
6. `build_smooth_basis()` - 18 edges
7. `GAMCore` - 17 edges
8. `fit_wood_engine()` - 16 edges
9. `predict_smooth_basis()` - 16 edges
10. `_Term` - 15 edges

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

## Communities (41 total, 10 thin omitted)

### Community 0 - "fit_wood_engine"
Cohesion: 0.09
Nodes (12): _compute_term_tests(), _edf2_per_coef(), fit_wood_engine(), _init_rho(), _setup_penalties(), _liu2(), _mroot_t(), _psum_chisq() (+4 more)

### Community 1 - "plots.mjs"
Cohesion: 0.09
Nodes (50): bindLesson(), browserProgress(), escapeHtml(), guideCache, GUIDES, homeMarkup(), lessonMarkup(), loadGuide() (+42 more)

### Community 2 - "_GAMBase"
Cohesion: 0.05
Nodes (7): _GAMBase, _validate_weights(), _validate_xyw(), _assemble_penalty_from_bases(), GAMCore, _eval_k_combo(), _solve_constrained()

### Community 3 - "generate_dashboard_data.py"
Cohesion: 0.17
Nodes (13): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+5 more)

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "Wood Multi-term GAMCore & REML"
Cohesion: 0.18
Nodes (3): Simon Wood Penalized Regression Splines, Restricted Maximum Likelihood (REML) Criterion, LinGAM

### Community 6 - "LinGAM"
Cohesion: 0.16
Nodes (6): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), LinGAM

### Community 7 - "eilers/__init__.py"
Cohesion: 0.06
Nodes (8): plot_fit(), sigmoid(), _concrete_demo(), run_comparison(), wood_test_function(), wood_test_function(), _pirls_factors(), solve_pirls()

### Community 8 - "plot_gamcore_decomposition"
Cohesion: 0.23
Nodes (6): _import_pyplot(), plot_diagnostics(), plot_gamcore_decomposition(), plot_lingam_decomposition(), _profile_predictors(), _shade_extrap()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 11 - "steps"
Cohesion: 0.10
Nodes (22): runs-on, steps, jobs, docs, test, python-version, name, on (+14 more)

### Community 13 - "pytest"
Cohesion: 0.15
Nodes (8): test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam(), test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r(), test_wood_weighted_reml_score_and_gcv_boundary_vs_r()

### Community 14 - "numpy"
Cohesion: 0.08
Nodes (16): test_audit_fixes_comprehensive(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning(), test_eilers_constrained_and_high_lam_noise_pvalues(), test_eilers_constrained_small_scale(), test_eilers_edof_per_coef_and_wood_summary_pvalues() (+8 more)

### Community 15 - "eilers/_terms.py"
Cohesion: 0.22
Nodes (4): circular_second_diff_penalty(), ridge_penalty(), second_diff_penalty(), shape_constraint_penalty()

### Community 16 - "test_api_parity.py"
Cohesion: 0.05
Nodes (18): Observation Weights for Outlier Handling, _eval_ast(), _flatten_plus(), parse_formula(), test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit2_input_formula_and_zero_weight_validation(), test_audit_regressions_fixed(), test_deviance_explained_matches_stats_on_tiny_y() (+10 more)

### Community 17 - "test_wood_summary_vs_r.py"
Cohesion: 0.14
Nodes (6): data_and_r(), test_predict_terms_and_se_fit_vs_r(), test_random_effects_re_vs_r(), test_select_shrinkage_smooths(), test_summary_inference_vs_r(), test_varying_coefficient_by_vs_r()

### Community 18 - "_smooths.py"
Cohesion: 0.15
Nodes (13): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), _c_spline_des(), _cwrap() (+5 more)

### Community 19 - "ndarray"
Cohesion: 0.14
Nodes (7): _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), _FactorTerm, instantiate_terms(), _LinearTerm, _Term

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "wood/__init__.py"
Cohesion: 0.09
Nodes (11): GAMCore, absorb_sum_to_zero_constraint(), rescale_penalty(), _append_select_null_penalty(), _cached_columns(), _default_spline_m_1d(), instantiate_wood_terms(), _validate_by() (+3 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.14
Nodes (13): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Documentation, Features, Formula Syntax, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation, Interactive Tutorials & Demo Scripts (+5 more)

### Community 26 - "build_tp_basis"
Cohesion: 0.17
Nodes (7): build_tp_basis(), _eta_1d(), _place_knots(), _top_k_eig(), _wood_qt(), test_ts_shrinks_null_space(), test_wood_chunked_tp_matches_direct()

### Community 30 - "predict_smooth_basis"
Cohesion: 0.29
Nodes (3): _eta_1d_matmul(), _pair_m(), predict_smooth_basis()

### Community 31 - "_SplineTerm"
Cohesion: 0.18
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 33 - "_TensorTerm"
Cohesion: 0.22
Nodes (3): _kron_blocks(), _kron_sum(), _TensorTerm

### Community 34 - "pytest"
Cohesion: 0.08
Nodes (11): test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_periodic_constraint(), test_tensor_mismatched_sequence_lengths_raise(), test_tensor_product_basis(), test_ti_pure_interaction(), test_wood_basis_k_m_and_knots_validation() (+3 more)

### Community 35 - "test_wood_vs_r.py"
Cohesion: 0.11
Nodes (6): r_mgcv_suite(), run_r_gam(), test_fixed_sp_vs_r(), test_multiterm_reml_vs_r(), test_tensor_interaction_ti_vs_r(), test_tensor_product_vs_r()

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 38 - "test_cyclic_bases_reject_small_k"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)`, `magli Quickstart Workflows` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 338 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `wood/__init__.py`, `eilers/_terms.py`, `LinGAM`?**
  _High betweenness centrality (0.101) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Identifiability Constraints (Sum-to-Zero)` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `fit_wood_engine` be split into smaller, more focused modules?**
  _Cohesion score 0.09274193548387097 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `_GAMBase`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Should `plots.mjs` be split into smaller, more focused modules?**
  _Cohesion score 0.08757062146892655 - nodes in this community are weakly interconnected._
- **Should `_GAMBase` be split into smaller, more focused modules?**
  _Cohesion score 0.0519311911716975 - nodes in this community are weakly interconnected._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._