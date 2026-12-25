# Graph Report - magli  (2026-12-25)

## Corpus Check
- 71 files · ~197,206 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .css 2)

## Summary
- 1316 nodes · 3168 edges · 69 communities (43 shown, 26 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 137 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f6686a79`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- run_r_gam
- generate_dashboard_data.py
- eilers/_terms.py
- GAMCore
- GitHub Pages CI/CD Workflow
- Any
- b_spline_basis
- matplotlib_pyplot
- ndarray
- PyPI Release Workflow
- parse_formula
- steps
- _optimizer.py
- _diagnostics.py
- test_eilers_features.py
- _SplineTerm
- test_api_parity.py
- app.mjs
- _smooths.py
- _validate_xyw
- Section-by-Section Guide
- Identifiability & Sum-to-Zero Constraints
- Wood Basis Functions Catalog
- Generalized Additive Models (GAMs)
- eilers/_gam.py
- magli: Generalized Additive Models (GAMs) in Python
- Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)
- Quickstart Documentation
- 2D Tensor Interaction Surface Visualization
- magli Root Package Overview
- pytest
- .__init__
- Review Focus
- test_pandas_na_and_missing_predict_vs_mgcv
- test_wood_bases.py
- SKILL.md
- Interactive Learning Dashboard and Documentation Design
- _base.py
- wood/__init__.py
- _GAMBase
- _Term
- Unified Dispatch API (GAM / LinGAM / GAMCore)
- GAMCore Additive Term Decomposition Plot
- test_ponytail_audit2_fixes_vs_mgcv
- _penalty.py
- _mgcv_harness.py
- _SimpleTable
- ndarray
- eilers/__init__.py
- _optimize_wood_rho
- numpy
- parametrize
- _solve_penalized_system
- test_predict_wrong_1d_length_raises_value_error
- ._check_fitted
- _psum_chisq
- test_smoothcon_basis_and_penalty_vs_r
- test_item44_ml_and_known_scale_ubre_vs_mgcv
- LinGAM
- 14_wood_basis_decomposition_plots.py
- test_wood_audit4_weights_gcv_tensor_re_tp_plot_liu2_and_method
- 15_eilers_basis_decomposition_plots.py
- _WoodFactorTerm
- test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch
- test_weights_both_backends
- 04_shape_constraints.py
- 10_engineering_case_study.py
- test_audit12_wood_fixes
- _const

## God Nodes (most connected - your core abstractions)
1. `_GAMBase` - 72 edges
2. `run_r()` - 63 edges
3. `run_r_gam()` - 35 edges
4. `escapeHtml()` - 27 edges
5. `mountVisual()` - 27 edges
6. `_require_int()` - 27 edges
7. `fit_wood_engine()` - 27 edges
8. `build_smooth_basis()` - 25 edges
9. `GAMCore` - 23 edges
10. `plot_gamcore_decomposition()` - 22 edges

## Surprising Connections (you probably didn't know these)
- `Changes` --references--> `_pirls_factors()`  [INFERRED]
  ROADMAP.md → src/magli/eilers/_solver.py
- `Changes` --references--> `_solve_penalized_system()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_optimizer.py
- `Mathematical core (Wood 2011, Section 2–3)` --references--> `_ml_range_logdet_and_inv()`  [INFERRED]
  ROADMAP.md → src/magli/wood/_optimizer.py
- `Observation Weights for Outlier Handling` --conceptually_related_to--> `test_weights_both_backends()`  [INFERRED]
  docs/_static/images/observation_weights_outliers.png → tests/test_api_parity.py
- `Eilers & Marx P-Splines` --implements--> `LinGAM`  [EXTRACTED]
  docs/math/eilers.rst → src/magli/eilers/_lingam.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Eilers & Marx P-Spline System** — docs_math_eilers_psplines, docs_math_eilers_difference_penalty, docs_math_eilers_shape_constraints, docs_static_images_eilers_bspline_decomposition [INFERRED 0.85]
- **Wood Penalized Regression Spline System** — docs_math_wood_penalized_regression_splines, docs_math_wood_basis_zoo, docs_math_wood_reml, src_magli_wood_lingam_lingam [INFERRED 0.85]

## Communities (69 total, 26 thin omitted)

### Community 0 - "run_r_gam"
Cohesion: 0.04
Nodes (30): test_wood_advanced_combinations_vs_r(), test_wood_large_n_and_custom_knots_vs_r(), test_wood_oos_and_extrapolation_vs_r(), test_wood_spline_order_te_advanced_and_terms_vs_r(), test_wood_ti_all_bases_and_oos_vs_r(), test_wood_weighted_reml_score_and_gcv_boundary_vs_r(), data_and_r(), test_audit10_fixes_vs_r() (+22 more)

### Community 1 - "generate_dashboard_data.py"
Cohesion: 0.20
Nodes (10): _bsplines(), _dataset(), _diagnostics(), _eilers(), _foundations(), generate_all(), main(), _prediction_state() (+2 more)

### Community 2 - "eilers/_terms.py"
Cohesion: 0.17
Nodes (4): _expand_per_axis(), _kron_blocks(), _kron_sum(), _pop_alias()

### Community 4 - "GitHub Pages CI/CD Workflow"
Cohesion: 0.07
Nodes (30): runs-on, steps, concurrency, cancel-in-progress, group, environment, needs, runs-on (+22 more)

### Community 5 - "Any"
Cohesion: 0.11
Nodes (5): Formula Syntax, _check_unique_keys(), _is_missing_scalar(), _missing_mask(), _TermsPrediction

### Community 6 - "b_spline_basis"
Cohesion: 0.15
Nodes (4): b_spline_basis(), second_diff_penalty(), _TensorTerm, test_solve_pirls_direct()

### Community 9 - "PyPI Release Workflow"
Cohesion: 0.11
Nodes (17): jobs, publish, name, on, release, workflow_dispatch, permissions, contents (+9 more)

### Community 10 - "parse_formula"
Cohesion: 0.22
Nodes (6): _eval_ast(), _flatten_plus(), parse_formula(), test_audit2_input_formula_and_zero_weight_validation(), test_audit_regressions_fixed(), test_formula_parser_named_and_mixed_errors()

### Community 11 - "steps"
Cohesion: 0.09
Nodes (25): runs-on, steps, MPLBACKEND, jobs, docs, test, python-version, name (+17 more)

### Community 12 - "_optimizer.py"
Cohesion: 0.14
Nodes (13): _fit_summary_stats(), _assess_fit_degeneracy(), _compute_outer_inference(), _edf2_per_coef(), _eval_wood_criterion(), fit_wood_engine(), _gcv_score_and_grad(), _ml_range_logdet_and_inv() (+5 more)

### Community 13 - "_diagnostics.py"
Cohesion: 0.13
Nodes (9): _validate_scale(), check_basis_dim(), compare_anova(), concurvity(), _concurvity_measures(), _ConcurvityResult, _format_optimizer_diag(), _single_model_anova_result() (+1 more)

### Community 14 - "test_eilers_features.py"
Cohesion: 0.05
Nodes (21): test_audit12_eilers_gridsearch_fallback_and_dedup(), test_audit13_eilers_constrained_gridsearch_fallback(), test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests(), test_audit_fixes_edf_aliases_njobs_and_periodic_inf(), test_bspline_linear_extrapolation(), test_deviance_explained_accuracy(), test_directional_shape_constraints_enforced(), test_eilers_audit2_2d_lam_pinning() (+13 more)

### Community 15 - "_SplineTerm"
Cohesion: 0.20
Nodes (5): Shape Constraints API, Discrete Difference Penalty Matrix, Asymmetric Difference Penalty for Shape Constraints, Shape Constraints Showcase, _SplineTerm

### Community 16 - "test_api_parity.py"
Cohesion: 0.08
Nodes (11): test_audit7_validation_check_and_plots(), test_audit_fixes_comprehensive(), test_audit_object_complex_diag_r2_and_lingam_predict(), test_check_and_anova_both_backends(), test_gamcore_lifecycle_and_methods(), test_gridsearch_both_backends(), test_import_and_factory(), test_lingam_conflicting_aliases_and_1d_feature_names() (+3 more)

### Community 17 - "app.mjs"
Cohesion: 0.06
Nodes (71): bindLesson(), browserProgress(), checksMarkup(), guideCache, GUIDES, hasGuide(), homeMarkup(), isNonEmptyString() (+63 more)

### Community 18 - "_smooths.py"
Cohesion: 0.09
Nodes (23): build_bs_basis(), build_cc_basis(), build_cp_basis(), build_cr_basis(), build_ps_basis(), build_smooth_basis(), build_tp_basis(), _c_spline_des() (+15 more)

### Community 19 - "_validate_xyw"
Cohesion: 0.12
Nodes (4): Restricted Maximum Likelihood (REML) Criterion, _active_x(), _resolve_weights_arg(), _validate_xyw()

### Community 20 - "Section-by-Section Guide"
Cohesion: 0.09
Nodes (20): Example 10: Engineering Case Study README, How to Adapt This for Your Own Data, Key Takeaways, Quick Start, Section 10: Weighted vs Standard Comparison, Section 1: Data Summary, Section 2: Baseline Fit, Section 3: Grid Search (with new partial-grid flexibility) (+12 more)

### Community 23 - "Generalized Additive Models (GAMs)"
Cohesion: 0.50
Nodes (4): Generalized Additive Models (GAMs), Penalized Splines & Regularization, Regularization Penalty Lambda Effect, Why GAMs: The Interpretability-Flexibility Sweet Spot

### Community 24 - "eilers/_gam.py"
Cohesion: 0.19
Nodes (10): _gcv_score(), _assemble_penalty_from_bases(), _chol_edf(), _chol_solve_guarded(), _constrained_converged(), _eval_k_combo(), _init_constrained_coef(), _solve_constrained() (+2 more)

### Community 25 - "magli: Generalized Additive Models (GAMs) in Python"
Cohesion: 0.13
Nodes (14): 1. Wood (2011) Engine (Automatic REML Smoothing), 2. Eilers & Marx (1996) Engine (B-Splines & Constraints), Backend Guides, Documentation, [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/), Installation, Interactive Tutorials & Demo Scripts, License (+6 more)

### Community 26 - "Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)"
Cohesion: 0.09
Nodes (15): Changes, Intentional Differences to Document Up Front, Mathematical core (Wood 2011, Section 2–3), Phase 0 — Family & Link Architecture (`src/magli/_families.py`), Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity), Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_optimizer.py`), Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`mgcv` Default Parity), Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) (+7 more)

### Community 30 - "pytest"
Cohesion: 0.10
Nodes (17): test_3d_predict_lam_reset_gamma_validation_and_docstrings(), test_audit12_plotting_categories_and_validation(), test_audit3_univariate_guard_aliases_and_live_formula(), test_audit6_validation_plot_guard_and_design_matrix_retention(), test_wood_gridsearch_preserves_gamma_and_validates_nested_grids(), test_adversarial_and_edge_cases(), test_eilers_multiterm_weights_intervals_orders_vs_pygam(), test_eilers_untested_combinations_vs_pygam() (+9 more)

### Community 31 - ".__init__"
Cohesion: 0.25
Nodes (4): _marginal_null_dim(), _parse_wood_sp(), _select_extra_range(), _validate_by()

### Community 32 - "Review Focus"
Cohesion: 0.20
Nodes (9): Global Constraints, Interactive Learning Dashboard Implementation Plan, Review Focus, Task 1: Documentation correctness, readability, comparison removal, and Furo rendering, Task 2: Verified numerical teaching data, Task 3: Standalone application shell, visual system, routing, and safe stored state, Task 4: Shared foundations lessons and interactions, Task 5: Dedicated Eilers and Wood guides (+1 more)

### Community 34 - "test_wood_bases.py"
Cohesion: 0.05
Nodes (17): test_audit13_wood_fixes(), test_audit7_pair_m_and_re_min_k(), test_cs_canonical_null_space_shrinkage(), test_engine_drops_stale_aic_keys(), test_gcv_method(), test_m_option_validated_and_coerced(), test_multi_penalty_reml_and_gcv(), test_periodic_constraint() (+9 more)

### Community 36 - "Interactive Learning Dashboard and Documentation Design"
Cohesion: 0.22
Nodes (8): Approaches, Architecture, Documentation changes, Goals, Intent, Interactive Learning Dashboard and Documentation Design, Non-goals and anti-goals, Verification

### Community 37 - "_base.py"
Cohesion: 0.11
Nodes (10): _bind_named_configs(), _iter_1d(), _normalize_wood_method(), _require_bool(), _require_int(), _require_nonneg_float(), _resolve_lingam_params(), _finalize_gridsearch_best() (+2 more)

### Community 38 - "wood/__init__.py"
Cohesion: 0.11
Nodes (13): _khatri_rao(), absorb_sum_to_zero_constraint(), rescale_penalty(), _append_select_null_penalty(), apply_side_constraints(), _augment_smooth_matrix(), _by_allows_constraint(), _cached_columns() (+5 more)

### Community 40 - "_Term"
Cohesion: 0.18
Nodes (6): _qr_compress(), _precompute_k(), _precompute_penalty_bases(), _set_lams_from_combo(), instantiate_terms(), _Term

### Community 43 - "test_ponytail_audit2_fixes_vs_mgcv"
Cohesion: 0.40
Nodes (3): test_ponytail_audit14_fixes_vs_mgcv(), test_ponytail_audit2_fixes_vs_mgcv(), _is_nan()

### Community 44 - "_penalty.py"
Cohesion: 0.24
Nodes (3): circular_second_diff_penalty(), ridge_penalty(), shape_constraint_penalty()

### Community 45 - "_mgcv_harness.py"
Cohesion: 0.16
Nodes (9): _json_default(), mgcv_info(), _parse_json(), _r_prelude(), run_r_raw(), test_generation_is_deterministic(), test_mgcv_info_records_versions(), test_run_r_raw_exposes_warnings_and_errors() (+1 more)

### Community 47 - "ndarray"
Cohesion: 0.10
Nodes (6): _extract_table_columns(), _is_na_sentinel(), _replace_na_sentinels(), _validate_weights(), _validate_y(), test_audit11_edge_case_validation()

### Community 49 - "_optimize_wood_rho"
Cohesion: 0.22
Nodes (6): Changes, _eval(), _init_rho(), _optimize_wood_rho(), _eval_opt(), test_wood_audit2_optimizer_re_and_knots_guards()

### Community 50 - "numpy"
Cohesion: 0.07
Nodes (59): run_r(), test_accessors_diagnostics_and_sp_vcov_vs_mgcv(), test_accessors_zero_weights_and_eilers_vs_mgcv(), test_anova_response_identity_negative_f_and_options_vs_mgcv(), test_by_negative_random_and_zero_extension(), test_cc_two_boundary_knots_match_mgcv(), test_cc_unordered_boundary_knots_sorted_like_mgcv(), test_check_multidim_by_gradient_overlap_vs_mgcv() (+51 more)

### Community 51 - "parametrize"
Cohesion: 0.29
Nodes (3): test_all_univariate_bases(), test_cyclic_bases_reject_small_k(), test_nan_prediction_propagates_for_bspline_bases()

### Community 52 - "_solve_penalized_system"
Cohesion: 0.33
Nodes (3): _eigh_pinv_solve(), _solve_penalized_system(), test_audit_cc_boundary_knots_and_nan_solver()

### Community 53 - "test_predict_wrong_1d_length_raises_value_error"
Cohesion: 0.29
Nodes (3): test_deviance_explained_matches_stats_on_tiny_y(), test_predict_wrong_1d_length_raises_value_error(), test_zero_residual_likelihood_and_diagnostics()

### Community 54 - "._check_fitted"
Cohesion: 0.13
Nodes (4): Features, Changes, Companion Usability Track (Independent of Non-Gaussian Families), Verification (Phase 2)

### Community 55 - "_psum_chisq"
Cohesion: 0.07
Nodes (21): build_summary_dict(), _recompute_smooth_tests_for_dispersion(), _render_summary(), _term_rows(), _compute_term_tests(), _liu2(), _mroot_t(), _psum_chisq() (+13 more)

### Community 57 - "test_item44_ml_and_known_scale_ubre_vs_mgcv"
Cohesion: 1.00
Nodes (3): test_item44_ml_and_known_scale_ubre_vs_mgcv(), _cmp(), _perm_mgcv()

### Community 58 - "LinGAM"
Cohesion: 0.05
Nodes (18): Smoothing Parameter Tuning & Grid Search, Eilers & Marx P-Splines, Simon Wood Penalized Regression Splines, LinGAM Diagnostics 4-Panel Plot, Eilers B-Spline Basis & P-Spline Decomposition, GCV Curve and Effective Degrees of Freedom (EDF), _check_univariate_x(), LinGAM (+10 more)

## Knowledge Gaps
- **19 isolated node(s):** `magli`, `Discrete Difference Penalty Matrix`, `Restricted Maximum Likelihood (REML) Criterion`, `Identifiability Constraints (Sum-to-Zero)`, `Wood Basis Zoo (cr, cs, tp, ps, te, ti)` (+14 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 529 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **26 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_GAMBase` connect `_GAMBase` to `GAMCore`, `LinGAM`, `_base.py`, `Any`, `ndarray`, `_validate_xyw`, `._check_fitted`, `eilers/_gam.py`, `Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)`?**
  _High betweenness centrality (0.114) - this node is a cross-community bridge._
- **What connects `magli`, `Discrete Difference Penalty Matrix`, `Restricted Maximum Likelihood (REML) Criterion` to the rest of the system?**
  _19 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `run_r_gam` be split into smaller, more focused modules?**
  _Cohesion score 0.03843226788432268 - nodes in this community are weakly interconnected._
- **Why does `Scripts` connect `Section-by-Section Guide` to `._check_fitted`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Should `GitHub Pages CI/CD Workflow` be split into smaller, more focused modules?**
  _Cohesion score 0.06881720430107527 - nodes in this community are weakly interconnected._
- **Should `Any` be split into smaller, more focused modules?**
  _Cohesion score 0.10591133004926108 - nodes in this community are weakly interconnected._
- **Should `matplotlib_pyplot` be split into smaller, more focused modules?**
  _Cohesion score 0.08615384615384615 - nodes in this community are weakly interconnected._