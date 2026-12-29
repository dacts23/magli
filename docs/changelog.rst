Changelog
=========

Version 2.12.3
--------------
*Released 2026-12-29*

* **Wood Backend Fixes**:
  - Included ``offset`` in ``_assess_fit_degeneracy()`` so non-Gaussian Wood models with constant ``y`` and a varying offset are no longer falsely flagged as ``constant_response=True`` (matching Eilers and R ``mgcv``).
  - Scaled the ``zero_scale`` deviance reference sum by family in ``_assess_fit_degeneracy()`` (``sum(w)`` for Gamma/binomial/quasi, ``sum(w / max(|y|, tiny))`` for Inverse Gaussian, ``sum(w * max(|y|, 1))`` for Poisson) so large-magnitude Gamma and Inverse Gaussian fits no longer zero out ``scale``, ``Vp``, ``Ve``, and ``se``.
  - Added warm-started PIRLS in ``fit_wood_family_engine()`` with a reset guard (``coef_init_fallback`` and ``|eta| < 20`` on bounded-``eta`` links) so multi-term binomial REML runs with far fewer inner iterations (454 vs 1264 on 4-smooth binomial) while matching cold-start exactly on nearly-separated fits.
  - Switched ``_resolve_family_sp()`` to ``family.clip_pirls_eta()``, removed unreachable ``NotImplementedError`` branches in ``wood/_pirls.py``, and validated known-scale overrides eagerly in ``wood.GAMCore.__init__()``.
* **Shared Core, Diagnostics, Plotting & Tooling Fixes**:
  - Matched ``plot_diagnostics()`` panel 4 deviance explained to ``wood/_pirls.py`` for no-intercept Wood non-Gaussian models (using ``fit_intercept=True, offset=None`` in ``null_deviance()``).
  - Fixed ``_GAMBase._overall_plot_title()`` to label known-scale Eilers plots with ``UBRE=`` instead of ``GCV=``.
  - Extracted shared ``_require_pos_float()`` / ``_validate_gamma()`` in ``_validation.py`` to reject bools, strings, and complex values consistently across constructors, gridsearch, and engines.
  - Replaced unreachable ``deviance_from_eta()`` fallback with ``ValueError``, removed unused ``df_residuals`` alias, and added ``pythonpath = ["src"]`` to ``pyproject.toml`` under ``[tool.pytest.ini_options]``.
  - Added unit and R ``mgcv 1.9.4`` parity tests in ``tests/test_audit_fixes.py`` and ``tests/test_audit_fixes_vs_r.py`` covering all audit/review edge cases.

Version 2.12.2
--------------
*Released 2026-12-28*

* **Eilers Backend Fixes**:
  - Eliminated catastrophic cancellation in constrained PIRLS hinge energy (``_hinge_energy``), unified ``clip_pirls_eta()`` with consistent ``eta``/``mu`` on log links, replaced inner ``O(m^3)`` Cholesky solves with ``O(m^2)`` ``_pirls_solve_from_sqrt()``, reused a single SVD across inner active-set iterations in ``_solve_constrained()``, tightened convergence checks with coefficient step norms, and removed unused ``fit_intercept`` parameters from ``_solve_constrained_grid()`` and ``solve_pirls_family()``.
  - Enabled parallel ``n_jobs != 1`` execution in ``eilers.GAMCore.gridsearch()`` when ``n_k == 1`` with deterministic smallest-``l_idx`` tie-breaking, synchronized ``_init_params`` after ``eilers.LinGAM.gridsearch()``, and used ``type(self).__name__`` in ``eilers.LinGAM.__repr__()``.
* **Wood Backend Fixes**:
  - Guarded non-finite knots/extrapolation in ``_place_knots()`` and ``_spline_design()``, accelerated even-dimensional ``bs='tp'``/``bs='ts'`` bases with ``sqeuclidean`` distances (``_eta_nd_from_sqdist``), vectorized ``bs='fs'`` scatter, skipped ``XP`` reparameterization for ``bs='cp'`` (matching R ``mgcv``), and simplified ``_factor_by_mask()`` to share ``_match_levels()``.
  - Added ``_pearson_phi_floor()`` and Gaussian ``P-ML`` ``cho_solve`` gradient in ``_criteria.py``; guarded ``opt_jac is None`` and used ``raw_grad / opt_scale`` for ``outward_lo`` in ``_optimizer.py``; unified ``clip_pirls_eta()``, upfront ``coef_init0`` fallback, ``zero_scale`` covariance/SE zeroing, and FD Hessian warm-starting in ``_pirls.py``.
  - Preserved ``fit_intercept`` in ``_build_gridsearch_candidate_terms()``, synced ``_init_params["gamma"]`` and ``wood.LinGAM.gridsearch()`` ``_init_params``, and used ``type(self).__name__`` in ``wood.LinGAM.__repr__()``.
* **Shared Core, Diagnostics, Prediction, CI & Dashboard Fixes**:
  - Added shared ``clip_pirls_eta()`` and widened log-link offset clamping in ``_families.py``; preserved ``bool`` columns in ``_extract_table_columns()``, separated ``bool`` from ``int`` in shared ``_match_levels()``, formatted boolean factor levels as ``False``/``True`` in ``_summary.py``, and kept ``bool`` dtype in ``partial_dependence_model()``.
  - Fixed ``inv_squared`` zero-crossing interval bounds and ``O(n p_j^2)`` ``iterms`` SE computation in ``_prediction.py``; filtered self-neighbors on tied 2D+ grids in ``check_basis_dim()`` and used truncated-SVD ``_concurvity_measures()`` bounded in ``[0, 1]`` in ``_diagnostics.py``; preferred term features over offset/unused columns and disambiguated factor-``by`` ``bs='re'`` titles in ``_plotting.py``; cleared ``feature_names_in_``/``n_features_in_`` in ``_GAMBase.set_params()`` and added ``check()``/``plot_diagnostics()`` to ``_UnivariateGuardMixin``.
  - Scoped ``.github/workflows/pages.yml`` to least-privilege top-level ``contents: read`` (``pages: write``/``id-token: write`` on ``deploy`` job only); fixed ``docs/_extra/dashboard/plots.mjs`` (``n·RSS`` GCV criterion and ``autoX: optimum.lam`` log-axis guard) and ``docs/_extra/dashboard/app.mjs`` (``#toggle-complete`` syncing ``#checks-solved-count`` in both directions).
  - Added R ``mgcv 1.9.4`` numerical parity tests covering audit fixes and ``v2.12.0``/``v2.12.1`` features in ``tests/test_audit_fixes_vs_r.py``, plus expanded regression tests in ``tests/test_audit_fixes.py`` and ``tests/dashboard_app.test.mjs``.

Version 2.12.1
--------------
*Released 2026-12-28*

* **Eilers Backend Fixes**:
  - Added smooth quadratic hinge energy (``l2_con=0.0``) to ``solve_pirls_family()`` step-halving when ``constraint`` is active so binding monotonicity/convexity constraints converge and hold on binomial, Poisson, and Gamma models (including constrained ``gridsearch()``).
  - Fixed the working-weight floor guard for constrained PIRLS, added near-convergence stall handling to eliminate spurious warnings, precomputed ``_penalty_sqrt(P)`` outside unconstrained PIRLS, and dropped unused ``block_diag``/``fit_intercept`` from ``_solve_constrained()``.
  - Fixed ``offset(0)`` no-intercept ``_build_penalty()`` returning shape ``(1, 0)``, included ``offset_vec`` in non-Gaussian ``constant_response``, aligned ``_gcv_score()`` in ``_family_fit.py``, added ``"deviance"`` and ``"scale_estimated": True`` to Gaussian ``statistics_``, and made ``gridsearch()`` tie-breaking deterministic across ``n_jobs``.
  - Reduced peak memory in non-Gaussian ``gridsearch()`` by inlining ``_precompute_k()`` into ``_eval_k_combo()``, rejected explicit ``lam`` grids matching zero terms, returned constant ``knots_`` when ``ek[1] == ek[0]``, and added ``lam_grids``/``n_splines_grids`` aliases and single-column 2D ``lam`` handling in ``eilers.LinGAM.gridsearch()``.
* **Wood Backend Fixes**:
  - Fixed ``wood.LinGAM.gridsearch()`` candidate cloning to keep ``_base_terms`` in sync (preserving tuned ``lam`` and subsequent ``.lam``/``.n_splines`` edits on refit), reset ``_penalty_user_sp`` in ``lam.setter``, rejected ``n_splines`` for ``bs='re'`` gridsearch, and made ``gridsearch()`` winner selection ``NaN``-safe.
  - Diagonally balanced ``H_final`` in ``_assess_fit_degeneracy()`` so healthy multi-smooth GAMs with linear effects are no longer falsely flagged rank-deficient, required ``R.shape[0] >= p`` for finite ``condition_number``, warned and returned ``NaN`` on ``LinAlgError`` in ``_compute_term_tests()``, and warned on jitter-inflated ``Vc``.
  - Fixed Fletcher dispersion blowup when zero-weight rows fall outside the link domain (``_estimate_family_scale()``), added the smooth GCV barrier in ``_gcv_ubre_family_score_and_grad()``, aligned ``scale_df = gamma * log_df`` and ``eff_mp`` clamping for small-sample ``gamma > 1`` REML/ML, and kept ``eta``/``mu`` consistent past ``|eta| = 50`` for ``log`` link.
  - Precomputed ``coef_init`` once before non-Gaussian optimization, skipped inner ``need_inv=True`` inversions and redundant final PIRLS solves (reusing ``opt.jac``), guarded all-zero penalty matrices in ``_init_rho()`` and non-finite scores in ``_optimize_wood_rho()``, fixed ``_liu2()`` underflow/cancellation, and removed the algebraic no-op ``const`` in ``_psum_chisq()``.
  - Made ``_nat_param()`` raise a clear ``ValueError`` for ``n < k`` or rank-deficient ``bs='fs'`` bases, raveled ``(n, 1)`` inputs for ``bs='re'`` and ``bs='fs'``, replaced dense 3D Khatri-Rao allocation in ``bs='fs'`` with direct block assignment, propagated ``NaN`` across all columns in 1D ``tp``/``ts`` ``predict_smooth_basis()``, set ``max_knots = max(2000, k_val)``, fixed factor-``by`` ``cc`` + ``select=True`` with flat per-level ``sp``, rejected duplicate features in ``te``/``ti``, and vectorized ``_factor_by_mask()``.
* **Shared Core, Inference, Diagnostics & Plotting Fixes**:
  - Added ``_link_inv_bounds()`` so response-scale confidence and simultaneous intervals stay valid when ``sqrt`` or ``inverse`` links straddle ``eta = 0``; chunked ``simultaneous_intervals_model()`` to bound memory on large datasets; cached ``cmX`` for ``type='iterms', se_fit=True``; accepted 1D ``np.ndarray`` in ``select_term_indices()``; and shared ``_validate_width()`` and ``_filter_na_rows()``.
  - Guarded read-only properties in ``_GAMBase._restore_fit_state()`` (fixing ``eilers.LinGAM`` rollback), fixed non-Gaussian ``eilers`` ``plot_decomposition()`` to plot response-scale curves, added ``_diagnostic_residuals()`` with family domain validation and zero-weight deviance masking, and computed non-Gaussian ``plot_diagnostics()`` deviance explained on the passed data.
  - Made reversed ``compare_anova()`` calls return positive F/Chi-square statistics and p-values matching R ``mgcv::anova``, rejected mismatched family/link in ``compare_anova()``, guarded non-finite covariance blocks in ``_param_term_row()`` and ``NaN`` ``ref_df`` in Eilers ``summary(dispersion=...)``, and narrowed ``try/except`` in ``check_basis_dim()``.
  - Scaled the lower-bound nudge in ``Family.null_deviance()`` for large offsets, masked zero-weight/non-finite ``eta`` in ``deviance_from_eta()``, switched Wood ``bic()`` and Gaussian-identity ``loglikelihood()`` to active ``nobs()`` (matching R ``mgcv``), fixed Eilers zero-weight unseen factor levels in ``residuals(type='working')`` and ``vcov(sandwich=True)``, delegated ``model_matrix(x=None, **kwargs)`` to ``predict()``, rejected invalid non-factor ``by=`` in ``parse_formula()``, added ``StringDType``/``BooleanDtype``/``NaT`` validation improvements, and accelerated ``_FactorTerm.build_columns()`` and ``_missing_mask()``.
  - Deduplicated ``_UnivariateGuardMixin``, ``_init_fixed_family_lingam()``, ``_expand_factor_by_terms()``, ``_tp_project()``, ``_fd_hessian()``/``_vc_from_hess()``/``_laplace_outer_inference()``, and ``_assemble_penalty()``/``_penalty_energy()``; removed dead helpers in ``_base.py`` and unused re-exports; and added regression tests in ``tests/test_audit_fixes.py``.

Version 2.12.0
--------------
*Released 2026-12-26*

* **Posterior Simulation, Simultaneous Confidence Bands & Response Simulation**:
  - Added ``posterior_samples()``, ``simultaneous_intervals()`` (Wood 2017 max-*t* bands with row sorting for decreasing links), and ``simulate()`` (generative response-level posterior predictive draws for Gaussian, binomial with scalar/array ``trials``, Poisson with large-mean normal fallback, Gamma, and Inverse Gaussian; ``NotImplementedError`` for quasi families) on ``_GAMBase`` in ``src/magli/_base.py`` and ``src/magli/_prediction.py``, with concise univariate forwarding wrappers on both ``magli.wood.LinGAM`` and ``magli.eilers.LinGAM``.
  - Uses clamped symmetric eigendecomposition (``eigh``) so rank-deficient or near-singular ``Vp``/``Ve``/``Vc`` covariances never fail Cholesky, supports ``unconditional=True`` fallback warning, ``freq=True``, offsets, ``na_action``, empty inputs, and ``seed``/``Generator`` reproducibility.
  - Refactored ``_eval_lpmatrix_and_eta()`` and ``_sample_posterior_from_design()`` so each call builds the model matrix exactly once, and added ``tests/test_posterior_simulation.py`` covering unit, edge-case, and R ``mgcv 1.9.4`` parity checks.
* **Multivariate Isotropic Thin-Plate Regression Splines (``magli.wood``)**:
  - Extended ``bs='tp'`` and ``bs='ts'`` in ``src/magli/wood/_smooths.py`` and ``src/magli/wood/_terms.py`` to support *d* >= 2 covariates (``s(x1, x2, ...)``) matching R ``mgcv 1.9.4`` (default ``m = (d + 3) // 2``, default ``k = M + c(8, 27, 100)[min(d, 3)]``, monomial ordering, explicit ``knots=``, fixed-seed 2,000-knot subsampling avoiding grid stride aliasing, shared ``_finalize_tp_basis()``, and strict shape validation).
  - Updated formula parsing (``src/magli/_formula.py``), Eilers rejection (``src/magli/eilers/_terms.py``), side constraints, labels (``src/magli/_base.py``), default ``gridsearch()`` grids (``src/magli/wood/_gam.py``), and decomposition plotting (``src/magli/_plotting.py``) plus ``README.md``.
  - Added ``tests/test_wood_multivariate_tp_vs_r.py`` verifying R ``mgcv 1.9.4`` parity across ``REML``/``ML``/``P-REML``/``P-ML``/``GCV.Cp``/``UBRE``, 3D ``tp``, ``m=3``, explicit ``knots=``, 19,991-row structured grid subsampling, side constraints, continuous/factor ``by=``, ``select=True``, weights/offsets, ``Ve``/``Vc``/``terms``/``iterms``, and all supported families.

Version 2.11.1
--------------
*Released 2026-12-26*

* **Two-Column ``quasibinomial`` Fixes**:
  - Fixed ``magli.wood.LinGAM.fit()`` and ``gridsearch()`` to accept 2-column ``(successes, failures)`` ``quasibinomial`` responses via ``supports_2col_binomial`` (matching ``GAMCore``).
  - Fixed ``wood.GAMCore.fit()`` and ``eilers.GAMCore.fit()`` to retain ``_training_binom_trials`` for 2-column ``quasibinomial`` so ``check(x, y2)`` without ``weights=`` preserves training weights.
  - Added standalone regression tests for ``wood.LinGAM``, ``wood.GAMCore``, and ``eilers.GAMCore`` 2-column ``quasibinomial`` parity and ``check()`` weight retention in ``tests/test_wood_unknown_scale_quasi_vs_r.py``.
* **Eilers Backend Deduplication & Performance**:
  - Removed ~420 lines of duplicated solver and grid-search helpers from ``src/magli/eilers/_gam.py`` (re-exporting canonical helpers from ``_solver.py`` and ``_gridsearch.py``).
  - Flattened ``build_k_combos()`` and ``build_lam_combos()`` and shared grid-search orchestration in ``src/magli/eilers/_gridsearch.py`` (removing the redundant ``_run_family_gridsearch`` wrapper).
  - Unified fit setup and centered per-term Wald/F tests in ``src/magli/eilers/_family_fit.py`` while preserving exact Gaussian vs. non-Gaussian precedence on degenerate fits.
  - Added ``weighted=False`` to ``GAMCore._hstack_weighted_terms()`` to skip unused ``(n, p)`` weighted design-matrix copies on non-Gaussian fits and grid searches.
* **Wood Backend Maintainability**:
  - Extracted shared Gaussian/non-Gaussian engine helpers (``_validate_offset_vec``, ``_valid_sp_opt``, ``_default_optimizer_info``, ``_build_unit_penalty``, ``_degenerate_term_tests``) in ``src/magli/wood/_optimizer.py``.
  - Extracted ``_resolve_family_sp`` and ``_estimate_family_scale`` in ``src/magli/wood/_pirls.py``, and decomposed ``GAMCore.gridsearch()`` / ``LinGAM.gridsearch()`` candidate caching and cloning in ``src/magli/wood/_gam.py`` and ``src/magli/wood/_lingam.py``.
  - Replaced runtime ``assert`` statements across ``wood/_optimizer.py``, ``wood/_pirls.py``, ``wood/_gam.py``, and ``wood/_lingam.py`` with explicit ``RuntimeError`` / ``ValueError`` checks.
* **Lint & Type Hygiene**:
  - Cleared all 240 ``ruff`` warnings across ``src/`` and ``tests/`` and all 12 ``mypy`` errors in ``src/`` (0 errors repo-wide).

Version 2.11.0
--------------
*Released 2026-12-26*

* **Wood Factor-``by`` Smooths (``s``, ``te``, ``ti``)**:
  - Auto-detected categorical, string, bool, and pandas ``Categorical`` ``by`` columns as factor ``by`` (plus explicit ``by=f(g)`` / ``by_factor=True`` for integer-coded categories and ``by_factor=False`` to keep continuous numeric ``by`` unambiguous) in ``src/magli/_formula.py`` and ``src/magli/_validation.py``.
  - Expanded factor-``by`` terms into per-level smooths via ``expand_factor_by()`` and ``expand_and_compile_wood_terms()`` in ``src/magli/wood/_terms.py`` matching R ``mgcv::smoothCon`` order (unmasked basis -> ``rescale_penalty`` -> global ``absorb_sum_to_zero_constraint`` -> per-level masking -> ``select=True`` null-space penalty and per-level/broadcast ``sp``).
  - Updated ``apply_side_constraints()`` to key by ``(feature, by, by_level)``, formatted labels as ``s(x):g<level>`` / ``te(...):g<level>`` / ``ti(...):g<level>`` (integer-valued floats formatted cleanly without ``.0``), and zeroed unseen factor levels cleanly at ``predict()`` time.
* **Wood Random Factor-Smooth Interactions (``s(x, g, bs='fs')``)**:
  - Extended ``parse_formula()`` and ``_WoodSplineTerm`` to accept 2 positional features ``(x, g)`` with case-insensitive ``bs='fs'`` / ``'FS'``, optional ``f(g)`` disambiguation (``fs_factor``), ``xt=`` marginal basis control (default ``'tp'``), and ``spline_order`` propagation to ``xt``.
  - Added ``_nat_param()`` (using ``scipy.linalg.eigh(..., driver='evr')`` to match R ``eigen(..., symmetric=TRUE)`` orientation), ``build_fs_basis()`` (uncentered Khatri-Rao product with shared wiggliness and null-space random slope/intercept penalties), and ``predict_fs_basis()`` (all-zero rows for unseen levels, ``NaN`` for missing values) in ``src/magli/wood/_smooths.py``.
  - Rejected ``bs='fs'`` and ``by_factor`` cleanly in ``magli.eilers`` (``src/magli/eilers/_terms.py``).
* **Lifecycle Fixes, Plotting, Tests & Docs**:
  - Fixed ``GAMCore.gridsearch()`` in ``src/magli/wood/_gam.py`` to rebuild ``_base_terms`` from the winning ``_term_configs`` so subsequent ``fit()`` calls preserve the tuned ``k``.
  - Fixed ``check()`` / ``check_basis_dim()`` in ``src/magli/_diagnostics.py`` to evaluate ``bs='fs'`` on its continuous predictor column only (matching R ``mgcv::k.check``).
  - Rejected misplaced ``xt=``, ``fs_factor=``, and ``by_factor=`` options in ``_WoodSplineTerm`` / ``_WoodTensorTerm``, updated ``_plotting.py`` for factor-``by`` and per-level ``bs='fs'`` curves, and updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md``.
  - Added ``tests/test_wood_factor_smooth_vs_r.py`` (59 unit and R ``mgcv 1.9.4`` parity tests across methods, 6 non-Gaussian families, edge cases, and review regressions).

Version 2.10.0
--------------
*Released 2026-12-26*

* **Wood ``P-REML`` & ``P-ML`` Smoothing Selection**:
  - Enabled ``method='P-REML'`` and ``method='P-ML'`` in ``src/magli/_validation.py`` on both the Gaussian single-QR fast path (``_preml_score_and_grad()`` in ``src/magli/wood/_criteria.py``) and non-Gaussian PIRLS/Laplace (``_laplace_reml_score_and_grad()`` and ``fit_wood_family_engine()`` in ``src/magli/wood/_pirls.py``).
  - Implemented Pearson-scale ``phi = P / (n_obs - M_p)`` with exact analytic ``dphi/drho`` gradients (through ``dbeta/drho`` for non-Gaussian families), ``(n_free_sp, n_free_sp)`` outer Hessian / ``Vc`` / ``edf2`` / ``sp_vcov()`` without a ``log(phi)`` block (``None`` when all ``sp`` are fixed), automatic conversion of known-scale ``P-REML``/``P-ML`` to ``REML``/``ML`` (matching ``mgcv:::estimate.gam``), and ``P-REML``/``P-ML`` summary labels without a leading ``-``.
  - Added ``1e-150`` floor fallbacks to ``max(Dp / denom_p, phi_floor)`` and skipped floored ``dphi`` gradient terms to prevent ``NaN``/``LinAlgError`` crashes and ``1e+52``+ score explosions on exact-zero and constant-response fits, guarded zero-scale/failed outer Hessians against negative ``sp_vcov()`` variances, and fixed ``len(free_indices) == 0`` in ``src/magli/wood/_optimizer.py`` to preserve ``reml_scale`` (stored only for ``P-REML``/``P-ML`` on Gaussian fits).
* **Non-Gaussian Wood Laplace ``gamma != 1.0``**:
  - Extended ``_solve_reml_phi()``, ``_laplace_reml_score_and_grad()``, and ``_laplace_outer_inference()`` in ``src/magli/wood/_pirls.py`` to support ``gamma != 1.0`` (score, gradient, profiled dispersion ``phi``, and joint ``(rho, log phi)`` outer Hessian / ``Vc`` / ``edf2`` / ``sp_vcov()`` matching R ``mgcv 1.9.4``).
* **``predict_proba()`` Helper**:
  - Added ``predict_proba(x, *, offset=None, na_action='pass')`` on ``_GAMBase`` (and univariate ``_check_univariate_x()`` wrappers on both ``magli.wood.LinGAM`` and ``magli.eilers.LinGAM``), returning ``(n_samples, 2)`` ``[1 - p, p]`` probabilities for ``binomial`` and ``quasibinomial`` models and raising ``ValueError`` for other families.
* **Cleanup, Tests & Docs**:
  - Extracted shared ``_penalty_log_det_and_grad()`` (reused by ``_reml_score_and_grad()``, ``_preml_score_and_grad()``, and ``_laplace_reml_score_and_grad()``) and local ``_fd_hessian()`` inside ``_compute_outer_inference()``.
  - Added ``tests/test_wood_preml_gamma_and_proba.py`` (77 tests covering analytic gradients vs central FD, conversions/invariance/zero-scale/constant-response guards, ``predict_proba()``, and R ``mgcv 1.9.4`` differential parity including weighted non-Gaussian and 2-column ``gamma != 1.0`` edge cases), updated method-rejection tests in ``tests/test_wood_bases.py`` and ``tests/test_wood_parity_roadmap.py``, and updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md``.

Version 2.9.0
-------------
*Released 2026-12-26*

* **Gamma, Inverse Gaussian & Quasi Families**:
  - Added ``gamma`` (links ``'log'`` default, ``'inverse'``, ``'identity'``), ``inverse_gaussian`` / alias ``'inv_gauss'`` (links ``'inv_squared'`` / alias ``'1/mu^2'`` default, ``'log'``, ``'inverse'``, ``'identity'``), ``quasibinomial`` (``'logit'``, ``'probit'``, ``'cloglog'``; 1D and 2-column ``(successes, failures)``), and ``quasipoisson`` (``'log'``, ``'sqrt'``, ``'identity'``) in ``src/magli/_families.py``.
  - Added and exported ``GammaGAM`` and ``InvGaussGAM`` convenience wrappers on both ``magli.wood`` and ``magli.eilers``, separated default links from canonical links, and added ``supports_2col_binomial`` / ``_base_family`` across entry points, ``score()``, ``check()``, and plotting helpers.
  - Added exact ``deviance_from_eta()`` domain/overflow guards, offset-aware ``null_deviance()`` (log-sum-exp for ``gamma``/``inverse_gaussian`` log links and ``brentq`` for algebraic links), ``NaN`` ``loglik``/``AIC``/``BIC`` for quasi families, and ``_stirling_gamma_const()`` deduplication.
* **Wood Laplace REML/ML Outer Scale, Fletcher Dispersion & Inference**:
  - Added ``_solve_reml_phi()`` for profiled Laplace ``REML``/``ML`` dispersion (closed-form for Inverse Gaussian/quasi, damped Newton + ``brentq`` for Gamma) and Stirling-safe ``ls_sat_and_derivs()`` with overflow-safe scale flooring (``max(1e-150, max_w / 1e150)``).
  - Updated ``_laplace_outer_inference()`` to differentiate ``H_rho`` at fixed ``phi = phi_hat`` and assemble the exact ``(m+1, m+1)`` (or ``(1, 1)`` for fixed ``sp``) joint ``(rho, log phi)`` outer Hessian for ``Vc``, ``edf2``, and ``sp_vcov()``.
  - Switched unknown-scale dispersion to ``mgcv 1.9.4``'s default Fletcher estimator (total ``n`` denominator, total ``n`` in ``GCV``), used ``reml_scale`` and ``scale_known`` in ``loglikelihood()``/``aic()``/``bic()``, and added ``canonical_q`` (``-1.0`` for ``gamma('inverse')``, ``-0.5`` for ``inverse_gaussian('inv_squared')``) to weights/scores and ``vcov(sandwich=True)``.
  - Fixed edge cases: masked ``scale_``/``Vp``/``Ve``/``se`` to ``NaN`` on saturated zero-weight fits, passed ``scale=None`` on saturated Gamma/InverseGaussian ``loglikelihood()`` so ``logLik``/``AIC``/``BIC`` remain finite, masked zero-weight rows in ``deviance_resids()`` and ``residuals('deviance')``, preserved precomputed ``ls_sat`` (including 2-column binomial ``trials``) in ``_eval_wood_family_criterion()``, and fixed non-Gaussian ``w_scale=1.0`` in ``summary(dispersion=...)`` for weighted ``bs='re'`` terms.
* **Eilers Backend, Tests & Docs**:
  - Fixed unknown-scale smooth ``f_stat_per_term`` to divide by ``rank`` when ``df2_test > 0`` in ``src/magli/eilers/_family_fit.py``.
  - Added ``tests/test_wood_unknown_scale_quasi_vs_r.py`` and ``tests/test_eilers_unknown_scale_quasi_vs_pygam.py`` verifying numerical parity against R ``mgcv 1.9.4`` and ``pygam 0.12.0`` (including edge cases and review regressions), expanded ``tests/test_families.py``, and updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md``.

Version 2.8.0
-------------
*Released 2026-12-26*

* **Non-Canonical Links (``binomial`` ``probit``/``cloglog``, ``poisson`` ``sqrt``/``identity``, ``gaussian`` ``log``/``inverse``)**:
  - Extended ``Link`` and ``Family`` in ``src/magli/_families.py`` with ``probit``, ``cloglog``, ``sqrt``, and ``inverse`` link functions and their first through third derivatives, exact ``deviance_from_eta()`` domain handling, tail-safe ``probit`` / ``cloglog`` weights and score formulas (``_probit_q_terms``, ``_cloglog_q_terms``), and general offset-aware ``null_deviance()``.
  - Added selective linear-predictor clamping (``Link.has_exp_eta_cap`` / ``Link.clip_eta``) so ``identity``, ``sqrt``, and ``inverse`` links stay accurate past ``|eta| = 50``, sign-aware ``gaussian("inverse")`` zero-replacement initialization, and shared domain-safe constant-intercept PIRLS fallback helpers (``fallback_const_eta``, ``fallback_init_coef``).
* **Two-Column Binomial Responses ``(successes, failures)``**:
  - Added ``Family.normalize_y_weights()``, ``_binomial_lchoose()``, and ``allow_2col`` validation across ``fit()``, ``gridsearch()``, ``score()``, ``check()``, ``plot_diagnostics()``, ``plot_decomposition()``, ``loglikelihood()``, ``aic()``, ``bic()``, and ``ls_sat()`` while preserving trial counts under extra row weights.
  - Added ``_training_binom_trials`` lifecycle tracking across fit state, snapshots, ``_adopt_fit()``, and ``gridsearch()`` candidates/early-exits, plus explicit weight validation and training-weight reuse in ``check()`` and ``plot_diagnostics()``.
* **Exact Newton Hessian & Unknown-Scale Non-Gaussian Support**:
  - Upgraded Wood (2011) non-Gaussian estimation in ``src/magli/wood/_pirls.py`` to use the exact signed Newton Hessian (``H_N = X' W_N X + S_lambda`` with positive-definiteness fallback) and universal implicit weight derivatives (``dW_F/deta``, ``dW_N/deta``) in Laplace ``REML`` / ``ML`` and ``GCV`` / ``UBRE``.
  - Added profiled unknown-scale Laplace ``REML`` / ``ML`` with ``Vc`` / ``edf2`` / ``sp_vcov()`` and Pearson dispersion / ``GCV`` on both Wood and Eilers backends, saturated unknown-scale ``NaN`` term tests in Wood, Student-:math:`t` intervals on unknown-scale Eilers fits, and sorted response-scale bounds for decreasing links (``inverse``).
  - Updated ``plot_lingam_decomposition()`` to plot non-identity fits on the response scale when ``show_weighted=False``.
* **Tests & Docs**:
  - Added ``tests/test_noncanonical_and_twocol_vs_r.py`` verifying numerical parity against R ``mgcv`` / ``glm`` / ``optim`` across all 6 non-canonical links, ``|eta| > 50``, high-``eta`` ``cloglog`` offsets, weighted 2-column ``REML`` / ``ML``, negative ``gaussian("inverse")`` with zeros, saturated fits, fixed ``scale=2.0``, ``gridsearch()``, ``check()``, and ``plot_decomposition()``.
  - Expanded ``tests/test_families.py`` and updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md``.

Version 2.7.0
-------------
*Released 2026-12-26*

* **Poisson GAMs (``family="poisson"``, log link, non-negative responses)**:
  - Added ``magli.wood.PoissonGAM`` and ``magli.eilers.PoissonGAM``, plus ``family="poisson"`` support on ``GAMCore`` and ``LinGAM`` across both backends (with optional prior weights, additive ``offset(col)`` / ``offset=`` log-exposure offsets, and Eilers shape constraints).
  - Extended shared ``src/magli/_families.py`` with the ``log`` link (``link``, ``link_inv``, ``dmu_deta``, ``d2mu_deta2``, ``d3mu_deta3`` reusing ``link_inv`` clipped to ``[-700, 700]``) and Poisson family methods (non-negative finite validation, ``y + 0.1`` initialization, variance ``mu``, exact ``deviance_from_eta`` returning ``inf`` on active-row overflow, closed-form log-sum-exp ``null_deviance``, ``gammaln``-based ``loglik``, and saturated log-likelihood ``ls_sat()``).
  - Extended Wood (2011) non-Gaussian PIRLS in ``src/magli/wood/_pirls.py`` with the canonical Poisson ``dW/deta = W`` derivative in ``_dW_deta_canonical`` and ``ls_sat`` subtraction in Laplace ``REML`` / ``ML`` scoring for exact R ``mgcv`` parity.
* **Numerical Precision Fixes**:
  - Lowered Poisson's ``clip_mu()`` floor from ``1e-12`` to ``np.finfo(float).tiny`` and preserved exact unclipped ``deviance_from_eta()`` results in ``wood/_pirls.py``, ``eilers/_solver.py``, and ``eilers/_family_fit.py``, matching R ``mgcv`` to machine precision on rare-event / tiny-exposure offsets (e.g. ``mu ~ 4e-15``) and keeping analytic ``REML`` / ``UBRE`` gradients exact.
* **Tests & Docs**:
  - Added ``tests/test_eilers_poisson_vs_pygam.py`` and ``tests/test_wood_poisson_vs_r.py`` (including ``wood.PoissonGAM.gridsearch()``, no-intercept ``null_deviance``, and tiny-exposure R ``mgcv`` parity tests), expanded ``tests/test_families.py``, and updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md``.

Version 2.6.0
-------------
*Released 2026-12-25*

* **Logistic GAMs (``family="binomial"``, logit link, binary ``0/1``)**:
  - Added ``magli.wood.LogisticGAM`` and ``magli.eilers.LogisticGAM``, plus ``family=`` / ``link=`` constructor parameters (defaulting to ``family="gaussian"``, ``link=None``, preserved in ``get_params()`` / ``clone()``) on ``GAMCore`` and ``LinGAM`` for both backends.
  - Added shared ``src/magli/_families.py`` (``Family``, ``Link``, ``resolve_family``) with overflow-free exact logit deviance (``deviance_from_eta``), clipped boundary deviance/log-likelihood, bracketed null deviance with link-scale offsets, and non-negative ``deviance_resids`` floor.
  - Added Wood (2011) non-Gaussian PIRLS engine in ``src/magli/wood/_pirls.py`` with raw prior weights, unclipped canonical Newton scores past ``|eta| = 50``, outer UBRE optimization (including the ``dW/deta`` term in ``d(edf)/d(rho)``), and Laplace ``REML`` / ``ML`` with ``Vc``, ``edf2``, and ``sp_vcov()`` via shared ``_assemble_vc_and_edf2()``.
  - Added Eilers non-Gaussian PIRLS solver (``solve_pirls_family``) with penalized-deviance step-halving, stall/non-finite ``RuntimeWarning`` detection, final-iterate factor recomputation, and UBRE gridsearch (``src/magli/eilers/_gridsearch.py``).
  - Updated shared inference to be family-aware while keeping Gaussian fast paths isolated: ``predict(type="response")`` returns probabilities with delta-method SEs (``type="link"`` for log-odds), link-scale ``confidence_intervals()`` mapped through ``link_inv``, ``prediction_intervals()`` raising ``NotImplementedError`` for non-Gaussian families, all five ``residuals()`` types (with ``NaN`` working residuals on zero-weight rows), ``loglikelihood()`` / ``aic()`` / ``bic()``, ``summary()`` / ``summary_dict()`` (``Family: binomial``, ``Link function: logit``, ``UBRE``, ``z`` / ``Chi.sq``), ``influence()`` / ``cooks_distance()``, ``vcov(sandwich=True)`` matching ``mgcv:::gam.sandwich``, ``anova()`` defaulting to ``"Chisq"``, ``check()``, and ``plot_diagnostics()``.
* **Packaging & Cleanup**:
  - Committed modular v2.5/v2.6 package splits (``_linalg.py``, ``_validation.py``, ``_terms.py``, ``_prediction.py``, ``wood/_criteria.py``, ``wood/_inference.py``, ``wood/_pirls.py``, ``py.typed``) and updated ``pyproject.toml`` with ``dev`` extras, ``py.typed`` package data, and tool configuration.
  - Removed the unreachable duplicate Gaussian gridsearch runner from ``eilers/_gridsearch.py``, deduplicated ``Vc`` / ``edf2`` assembly between ``wood/_inference.py`` and ``wood/_pirls.py``, skipped unused ``_qr_cache`` on non-Gaussian Wood gridsearch, and rejected invalid ``scale=`` overrides for known-scale families and non-binomial overrides in ``LogisticGAM``.
* **Tests & Docs**:
  - Added ``tests/test_families.py``, ``tests/test_family_prediction.py``, ``tests/test_family_inference.py``, ``tests/test_eilers_logistic_vs_pygam.py``, and ``tests/test_wood_logistic_vs_r.py`` verifying numerical parity against ``pygam`` and R ``mgcv 1.9.4`` (with CI-safe ``Rscript`` / ``pygam`` skip guards).
  - Updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, and ``ROADMAP.md`` with worked examples and intentional differences.

Version 2.5.0
-------------
*Released 2026-12-25*

* **Named DataFrame Columns in Formulas**:
  - ``parse_formula()`` now accepts string column names (including quoted names with spaces such as ``s('gross margin', by=exposure)``) in ``s()``, ``te()``, ``ti()``, ``f()``, ``l()``, ``offset()``, and ``by=`` while rejecting mixed integer/string formulas and empty/whitespace names.
  - Duck-typed extraction via ``.columns`` (and 1-row ``.index`` Series) with zero new dependencies aligns reordered/extra columns at predict time, rejects missing or duplicate referenced columns, records ``feature_names_in_`` (including ``wood.LinGAM(bs='re').gridsearch()`` on DataFrames), and supports pandas column/grid ``Series`` sweeps in ``partial_dependence()``.
  - Displays human-readable labels (``s(age)``, ``f(region)mid``, ``l(income)``, ``ti(age,income)``, etc.) across ``summary()``, ``summary_dict()``, ``predict(type='terms'|'lpmatrix')``, ``model_matrix()``, ``concurvity()``, ``check()``, ``anova()``, and ``plot_decomposition()``, with integer-formula labels unchanged and bit-for-bit numerical parity with integer formulas.
* **Practical ``scikit-learn`` Estimator Compatibility**:
  - Added ``get_params()``, rollback-safe ``set_params()`` (with alias switching for ``n_splines``/``k`` and ``lam``/``sp``), weighted-:math:`R^2` ``score()``, ``sample_weight=`` alias on ``fit()`` and ``gridsearch()``, ``_estimator_type = 'regressor'``, and lazy ``__sklearn_tags__()`` across ``wood.LinGAM``, ``wood.GAMCore``, ``eilers.LinGAM``, and ``eilers.GAMCore`` for ``clone()``, ``Pipeline``, ``cross_val_score()``, and ``GridSearchCV`` without adding ``scikit-learn`` as a dependency.
* **Tests & Docs**:
  - Added ``tests/test_usability_features.py`` covering zero-dependency table/row stubs, ``pandas``, ``scikit-learn``, and R ``mgcv`` numerical parity (``digits=16``), and updated ``README.md`` and ``docs/quickstart.rst``.

Version 2.4.5
-------------
*Released 2026-12-25*

* **Audit Fixes & R ``mgcv`` Parity**:
  - Fixed ``predict(..., type="lpmatrix", exclude=...)`` and ``model_matrix(..., exclude=...)`` to zero out excluded term columns (matching ``response`` predictions and R ``mgcv``).
  - Fixed ``wood_test_stat()`` and multi-column ``_param_term_row()`` (``freq=True``) on bit-exact zero-RSS fits (``V == 0``) to return ``(inf, 0.0, rank)`` instead of ``F=0, p=1`` / ``NaN``.
  - Fixed constant-response parametric inference (``l()``, ``f()``) in both Wood and Eilers to report ``p=1.0`` for non-intercept terms (while keeping ``(Intercept)`` significant), and checked ``is_saturated`` before ``constant_response`` / ``zero_scale`` so saturated Wood models return ``NaN`` for ``scale``, ``Vp``, ``Ve``, ``se``, intervals, and term tests (matching Eilers and R ``mgcv``).
  - Fixed ``select=True`` with fixed ``sp`` on zero-null-space bases (``cc``, ``cp``, ``cs``, ``ts``, ``re``, full-rank ``te()``/``ti()``, low-penalty ``m``, constant/varying ``by=``, and partial-zero ``te()``), matching R ``mgcv`` penalty counts and raising ``ValueError`` instead of silently dropping extra ``sp``.
  - Added zero-dependency ``NAType``/``NaTType`` (``pd.NA`` / ``pd.NaT``) support in ``_missing_mask()``, ``_validate_xyw()``, ``_reshape_x()``, ``_FactorTerm.build_columns()``, and ``predict_smooth_basis()`` (``bs='re'``) so pandas nullable ``StringDtype``/``Float64`` DataFrames work cleanly in ``fit()`` and ``predict(..., na_action="pass"|"omit")``.
* **Cleanup**:
  - Extracted summary-table building/rendering from ``_base.py`` into ``src/magli/_summary.py``, shared ``_is_constant_response()`` and ``_gcv_score()`` helpers across both backends, split ``_format_optimizer_diag()`` out of ``check_basis_dim()``, and deduplicated ``exclude=`` column zeroing in ``predict()``.
* **Tests**:
  - Added ``test_ponytail_audit14_fixes_vs_mgcv`` and ``test_pandas_na_and_missing_predict_vs_mgcv`` in ``tests/test_wood_parity_roadmap.py`` verifying numerical parity against R ``mgcv``.

Version 2.4.4
-------------
*Released 2026-12-25*

* **Audit Fixes & R ``mgcv`` Parity**:
  - Fixed ``_eigh_pinv_solve()`` to restrict balanced eigendecomposition to active positive-diagonal indices (``diag_H > tiny``), preventing ``1e138`` coefficient/SE/prediction blowups on zero-weight factor levels and all-zero columns while preserving diagonal balancing for small-scale predictors.
  - Fixed ``apply_side_constraints()`` to exclude unpenalized (``fx=True`` / ``sp=0``) penalties when augmenting smooth matrices, matching R ``mgcv::gam.side`` on overlapping ``fx=True`` smooth/tensor models.
  - Fixed ``_param_row()`` and ``_param_term_row()`` in ``_base.py`` to return ``NaN`` on saturated models (``est_disp=True``) and zero-coef/zero-SE columns, and ``±inf`` / ``p=0`` on noiseless exact fits (including ``freq=True`` ``p_terms_table``).
  - Added constant-response detection to ``magli.eilers.GAMCore._fit_internal()`` (``F=0``, ``p=1``, ``ref_df=0`` for smooths and ``constant_response`` in ``statistics_``), preventing spurious smooth significance on flat targets.
  - Fixed ``_categorical_only_cols()`` and ``_profile_predictors()`` in ``_plotting.py`` so ``plot_decomposition()`` handles factors and smooths sharing the same discrete numeric column without passing unseen levels to ``FactorTerm``.
  - Added ``_GAMBase._clear_fit_state()`` and updated ``LinGAM.lam`` / ``LinGAM.n_splines`` setters on both backends to clear all stale fit outputs (``statistics_``, ``design_matrix_``, ``knots_``, ``edge_knots_``, ``_training_*``).
  - Validated ``offset`` upfront in ``wood.GAMCore.gridsearch()`` and ``wood.LinGAM.gridsearch()`` so invalid offsets fail fast with their real ``ValueError``.
* **Performance & Cleanup**:
  - Extracted ``_weighted_qr()`` and private ``_qr_cache`` + lightweight per-``lam`` clones in ``wood.LinGAM.gridsearch()`` to avoid deep-copying cached basis arrays and repeating QR across ``lam`` candidates.
  - Extracted ``_parse_wood_sp()`` in ``wood/_terms.py``, split ``_predict_terms()`` and ``_recompute_smooth_tests_for_dispersion()`` in ``_base.py``, and simplified ``statistics_`` assembly in ``wood.GAMCore._fit_compiled()``.
* **Tests**:
  - Added ``test_ponytail_audit2_fixes_vs_mgcv`` in ``tests/test_wood_parity_roadmap.py`` verifying all fixes against R ``mgcv``.

Version 2.4.3
-------------
*Released 2026-12-24*

* **Audit Fixes & R ``mgcv`` Parity**:
  - Updated ``influence()`` to use ``Vp_unscaled`` directly so leverage values remain exact on zero-scale, constant, and saturated fits matching R ``mgcv``.
  - Added saturated-model detection (``n_obs <= edof + 1e-5 * max(1, n_obs)``) to ``magli.eilers`` (setting ``scale``, ``cov``, ``Vp``, ``se``, ``f_stat``, and ``p_value`` to ``NaN`` and ``ref_df_per_term`` to ``0.0`` while keeping ``Vp_unscaled``/``Ve_unscaled`` finite), kept ``loglikelihood()``/``aic()``/``bic()`` finite using ``rss / n``, and stored ``_term_rank`` for known-dispersion ``summary_dict(dispersion=...)``.
  - Fixed Wood ``summary_dict(dispersion=...)`` on saturated/constant fits to recompute ``ref_df`` instead of reusing ``0.0``, and gated all degeneracy notes (``constant_response``, ``saturated``, ``zero_scale``) in ``_render_summary()`` on ``est_disp=True`` so known-dispersion summaries never print contradictory notes.
  - Aligned Eilers ``vcov()`` and ``vcov(sandwich=True)`` with default frequentist covariance ``Ve`` (``Ve_unscaled``) to match ``summary()`` and ``predict()`` without collinear ``Vp`` blowup.
  - Fixed ``_select_term_indices()`` so ``predict(..., terms=...)`` and ``predict(..., exclude=...)`` match all occurrences of repeated term labels instead of only the first.
  - Implemented ``cmX`` centering-mean uncertainty SEs for ``predict(type="iterms", se_fit=True)`` with ``iterms_type`` / ``iterms.type`` (``None``/``1`` full ``cmX``, ``2`` zeroing smooth columns, tracked via ``_has_centering_cons``) matching R ``mgcv::predict.gam``.
  - Floored ``GCV.Cp`` ``opt_scale`` relative to response energy (``1e-12 * y_energy``) in ``_optimize_wood_rho()`` for clean convergence on noiseless linear and constant data without losing scale invariance.
  - Updated Wood ``LinGAM.n_splines`` setter to reset ``_term.sp`` back to ``_user_sp`` (or ``None``) when changing ``k``, and fixed the dashboard ``#copy-code`` async click handler to capture ``event.currentTarget`` before ``await``.
* **Performance & Cleanup**:
  - Screened Wood optimizer restart candidates with ``compute_grad=False`` to skip discarded ``H_inv``/gradient evaluations.
  - Skipped ``_build_training_model_matrix()`` in ``predict(type="iterms", se_fit=True)`` when no selected term has an absorbed centering constraint.
  - Extracted ``_assess_fit_degeneracy()`` and keyword-only ``_compute_outer_inference()`` from ``fit_wood_engine()``.
* **Tests**:
  - Added ``test_ponytail_audit3_fixes_and_mgcv_parity`` in ``tests/test_wood_parity_roadmap.py`` (verified against R 4.6.2 / ``mgcv`` 1.9.4, including weighted/zero-weight ``iterms``, saturated Eilers IC, Eilers sandwich ``vcov()``, and known-dispersion summary notes) and a ``copy-code`` async handler test in ``tests/dashboard_app.test.mjs``.

Version 2.4.2
-------------
*Released 2026-12-23*

* **CI & PyPI Release Stability**:
  - Updated ``test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch`` in ``tests/test_wood_bases.py`` to guard its single-start assertion against legitimate SciPy 1.15+ C L-BFGS-B ``stuck_interior`` / ``at_lo`` restarts and added a deterministic 1D pure-noise upper-bound no-restart check.
  - Updated ``test_audit13_wood_fixes`` in ``tests/test_wood_bases.py`` to spy on ``fit_wood_engine`` directly (asserting 0 ``optimize.minimize`` calls on the final ``compute_inference=True, sp_opt=...`` pass) instead of assuming zero multistart restarts across all Python/SciPy versions (fixes Python 3.9 Linux CI and ``v2.4.1`` PyPI publish).

Version 2.4.1
-------------
*Released 2026-12-23*

* **Audit Fixes & R ``mgcv`` Parity**:
  - Fixed ``_khatri_rao()`` 0-row reshape crash for ``te()``/``ti()`` predictions when ``na_action="omit"`` drops all rows, and limited ``predict(..., na_action="omit")`` missing-row checks to columns referenced by the model.
  - Stored ``Vp_unscaled`` and ``Ve_unscaled`` (normalized by ``w_scale`` in Wood) so ``vcov(dispersion=...)`` and ``summary_dict(dispersion=...)`` return exact finite results on noiseless (``zero_scale=True``) fits matching R ``mgcv``, validated ``dispersion`` via ``_validate_scale()`` across ``vcov()``, ``summary_dict()``, and ``anova()``, and aligned Eilers ``summary_dict()`` default covariance with ``Ve`` so ``se``, ``cov_scaled``, and ``dispersion=`` remain consistent.
  - Fixed Eilers ``summary()`` scale display (``Scale est. (sd)``), Eilers ``summary_dict(dispersion=...)`` smooth Chi.sq/p-value recomputation, near-saturated Eilers ``residual_df`` consistency, and ``cooks_distance()`` / ``vcov(sandwich=True)`` zero-scale handling on exact and constant fits.
  - Fixed ``_dependent_smooth_columns()`` rank truncation of ``Q1`` and ``apply_side_constraints()`` ``aug_cache`` updates for overlapping smooths, preserved winning optimizer diagnostics and GCV/UBRE finite-difference Hessian across Wood ``GAMCore.gridsearch()`` / ``LinGAM.gridsearch()``, rejected mismatched observation weights in ``anova()`` (while keeping nested offset tests supported), and guarded ``p == 0`` offset-only no-intercept models against false collinearity warnings.
  - Hardened state rollback on failed Eilers ``fit()``/``gridsearch()`` and Wood ``gridsearch()`` (``gamma``), handled zero-weight unseen factor categories in Eilers ``fit()``/``gridsearch()``/accessors, enforced univariate input checks on ``LinGAM.model_matrix()`` and ``LinGAM.partial_dependence()``, fixed ``LinGAM.plot_decomposition()`` with ``fit_intercept=False``, removed dead ``sp_vcov(edge_correct=...)``, and fixed ``predict()`` warning behavior for unknown/empty ``terms``/``exclude``.
* **Performance & Cleanup**:
  - Replaced triple-loop ``np.einsum`` in ``influence()`` with BLAS ``np.sum((X @ Vp) * X, axis=1)`` (~11x faster), extracted ``_optimize_wood_rho()`` and ``_finalize_gridsearch_best()``, deduplicated ``_FIT_STATE_ATTRS`` and ``_validate_scale``, and removed redundant rendering/copying in ``summary()``, ``wood.LinGAM.gridsearch()``, and ``eilers.GAMCore.fit()``.
* **Tests**:
  - Added ``test_ponytail_audit_regression_fixes`` and ``test_ponytail_audit2_fixes_and_mgcv_parity`` verifying all edge cases against R ``mgcv``.

Version 2.4.0
-------------
*Released 2026-12-21*

* **Wood ↔ R ``mgcv`` Gaussian Parity Roadmap (Items 1–44)**:
  - **Core Numerics & Optimizer**: Reported REML scale always uses ``RSS/(n - edf)``; separated ``hess_scale`` and ``vc_scale`` in ``_edf2_per_coef``; implemented REML ``gamma``; scale-normalized GCV objective/gradient; iterative lower-bound widening and multistart restarts with stored convergence diagnostics in ``statistics_['optimizer']``; transactional ``fit()`` rollback and deep ``__copy__`` isolation; exact duplicate smooth deduplication; rank-deficiency and near-collinearity diagnostics/warnings.
  - **Bases, Constraints & Identifiability**: Matched ``mgcv`` ``cc`` boundary knot placement, ``cr``/``cs`` unique-x guards with explicit knots, custom-knot bounds validation (``ps``/``bs``/``cp``/``cc``), tensor ``np=TRUE`` SVD threshold, ``select=True`` partial-zero handling and vector ``sp``, constant nonnegative numeric ``by`` constraint absorption, ``cp k=3`` and ``m_pen >= k`` validation, ``fx=True`` alias for unpenalized smooths, ``mgcv``-style no-intercept smooth constraints and first dummy factor promotion, all-row zero-weight Wood compilation/scale (keeping finite ``logLik``/AIC), and ``gam.side``-equivalent identifiability constraints for overlapping smooths.
  - **Inference, Diagnostics & Accessors**: Weight-aware ``check()`` and ``plot_diagnostics()`` in ``mgcv::gam.check`` order; fixed multi-dimensional ``by`` gradient overlap in ``check()``; constant/exact-fit/saturated response handling; unclamped ``deviance_explained()`` (NaN for constant ``y``); expanded ``anova()`` (response check, ``test='F'/'Chisq'/'LRT'``, ``dispersion``, ``freq``, structured single-model tables); structured ``summary_dict()``/``summary(structured=True, freq=, dispersion=)``; ``predict()`` expansion (``link``, ``iterms``, ``lpmatrix``, ``terms``, ``exclude``, ``unconditional`` using stored ``Vc``, ``se_with_mean``, ``na_action``, ``offset``) with mgcv-ordered term columns and ``.names``/``.columns``/``.constant`` metadata; standard accessors (``fitted()``, ``residuals()``, ``vcov()``, ``model_matrix()``, ``deviance()``, ``nobs()``, ``df_residual()``, ``influence()``, ``cooks_distance()``, ``concurvity()``, ``sp_vcov()``); oscillatory-quadrature Imhof tail accuracy with Liu fallback; validation cleanup and ``fit_intercept`` on ``LinGAM``.
  - **Offsets, ML, and Known Scale / UBRE**: Added Gaussian identity-link ``offset(j)`` formula terms and explicit ``offset=`` support (rejecting non-column 2D arrays) across ``fit()``, ``gridsearch()``, ``predict()``, ``fitted()``, intervals, ``check()``, and ``plot_diagnostics()`` on both backends; implemented ``method='ML'`` (range-space Laplace determinant, analytic gradient, outer Hessian, ``edf2``, ``Vc``, ``sp_vcov()``); added known residual variance ``scale=`` support switching ``GCV.Cp`` to ``UBRE`` (with weighted/zero-weight parity, ``z``/``Chi.sq`` summary inference including ``wood_re_test`` for ``bs='re'``/``'ts'`` and saturated known-scale safety, and known-scale ``logLik``/AIC/BIC). Deferred criteria (``P-REML``, ``P-ML``, ``GACV.Cp``, ``NCV``) raise clear ``ValueError`` errors.
  - **Documentation & Tests**: Updated ``README.md``, ``docs/quickstart.rst``, ``docs/api.rst``, ``docs/math/wood.rst``, and parity tests covering items 1–44 against R 4.6.2 / ``mgcv`` 1.9.4.

Version 2.3.9
-------------
*Released 2026-12-20*

* **Deterministic ``bs="cs"`` Shrinkage**:
  - Canonicalized the 2D null-space shrinkage basis (constant, centered linear) for ``bs="cs"`` in ``magli.wood._smooths.build_cr_basis``, removing LAPACK eigenvector-rotation drift across platforms and Python 3.13 CI.
  - Updated ``docs/_extra/dashboard/data/wood.json`` (``states.basis.families.cs``), added ``test_cs_canonical_null_space_shrinkage``, and aligned ``cs`` tolerances in ``tests/test_wood_vs_r.py`` with R ``mgcv``'s rotation ambiguity band.

Version 2.3.8
-------------
*Released 2026-12-20*

* **Linux CI & PyPI Publish Fixes**:
  - Guarded ``cho_factor`` pivots in ``magli.eilers`` ``gridsearch()`` against numerically rank-deficient normal matrices (matching ``magli.wood._optimizer``) so ill-conditioned collinear grids always fall back to ``_pirls_factors(R, P_buf)`` across OpenBLAS/LAPACK builds.
  - Compared ``columns`` via their orthogonal column-space projector ``Q @ Q.T`` instead of ``A @ A.T`` in ``tests/test_dashboard_data.py`` so Householder sign flips on symmetric thin-plate bases across LAPACK versions do not cause spurious Linux CI failures.

Version 2.3.7
-------------
*Released 2026-12-20*

* **Audit Fixes, Diagnostics Extraction & R ``mgcv`` Parity**:
  - Extracted ``check()`` and ``anova()`` into ``magli._diagnostics`` and shared ``_resolve_lingam_params()`` and ``_uniform_knots_from_bounds()`` helpers across backends.
  - Guarded ``_edf2_per_coef()`` against ``scale_val <= 0.0`` (preventing ``ZeroDivisionError`` on constant/exact fits with mixed fixed and free ``sp``), and added a non-finite normal-matrix guard in ``_solve_penalized_system()``.
  - Replaced the squared-normal-equation ``lstsq``/``pinv`` Cholesky fallback in ``magli.eilers`` ``gridsearch()`` with ``_pirls_factors(R, P_buf)``, deduplicated 1D ``lam`` grids, and enforced strict ``n_jobs``, alias conflict, complex-input, and constant-domain validation.
  - Skipped ``select=True`` null-space penalties on unpenalized (``sp=0``) Wood terms, preserved ``self.n_splines`` and the REML criterion in ``magli.wood.LinGAM.gridsearch(lam=...)``, kept 2-element ``bs='cc'`` knots on ``[a, b]``, and supported shared 1D ``knots`` lists in ``te()``/``ti()``.
  - Fixed ``plot_gamcore_decomposition()`` for integer-coded ``f()`` and ``bs='re'`` columns (snapping held levels to the nearest observed value to the median), extracted ``_plot_category_bars()`` and ``_plot_tensor_panel()``, validated ``(x, y)`` via ``_validate_xyw()`` across all plotting functions, and added ``.superpowers/`` to ``.gitignore``.
  - Added ``test_audit11_fixes_vs_r``, ``test_audit12_fixes_vs_r``, and unit regression tests covering all edge cases against R ``mgcv``.

Version 2.3.6
-------------
*Released 2026-12-18*

* **Audit & Review Fixes**:
  - Extracted shared ``_validate_y()`` helper and rejected complex, non-1D/``(n, 1)``, and non-finite inputs in ``_validate_xyw()`` and ``_GAMBase.check()``; guarded ``check()`` against non-finite ``v_obs`` / ``ms_rsd`` so ``NaN`` never produces ``p_value = 0.0``.
  - Validated ``sp_fixed`` length in ``fit_wood_engine()`` instead of silently ignoring mismatched lengths.
  - Aligned ``magli.wood.LinGAM.n_coefs`` with ``magli.eilers.LinGAM.n_coefs`` (smooth basis columns only, excluding intercept), reset ``_term.n_coefs = 0`` when mutating ``n_splines``, and updated ``examples/15_eilers_basis_decomposition_plots.py``.
  - Rejected explicit ``n_splines``/``k`` in ``gridsearch()`` when no smooth terms are selected across both backends.
  - Made ``_gcv_score_and_grad()`` return the same finite barrier with and without gradients when ``n - gamma * edf <= 1e-6``, and report exact ``GCV`` (or ``inf`` when ``<= 0``) in the final fit statistics.
  - Extracted shared ``_qr_compress()`` helper across ``eilers/_gam.py`` and ``wood/_optimizer.py``, narrowed broad ``except Exception:`` handlers to ``LinAlgError`` (and ``ValueError`` in ``_edf2_per_coef``), and escaped ``lesson.equation`` in ``docs/_extra/dashboard/app.mjs``.
  - Documented ``partial_dependence()`` 1D sweep semantics for single-column terms vs. single-row multi-column terms.
  - Added ``test_audit10_fixes_vs_r`` verifying edge cases directly against R ``mgcv`` 1.9-4 and an escaping check in ``tests/dashboard_static.test.mjs``.

Version 2.3.5
-------------
*Released 2026-12-18*

* **Audit Fixes & R ``mgcv`` Parity**:
  - Guarded ``_GAMBase.check()`` against zero and floating-point-dust residuals (``ms_rsd <= eps * mean(y_sub**2)``), returning ``NaN`` for ``k_index`` and ``p_value`` on exact/constant fits instead of a false ``p_value = 0.0`` warning.
  - Switched ``magli.eilers`` QR factorization in ``_fit_internal`` and ``_precompute_k`` to augmented ``scipy.linalg.qr(..., mode="r", check_finite=False)`` when ``n > p`` (matching ``magli.wood``) to avoid allocating unused ``n × p`` ``Q`` matrices.
  - Kept ``_term_configs`` in sync with the winning ``n_splines`` and ``lam`` after ``magli.eilers`` ``gridsearch()``, and dropped stale ``k``/``sp`` aliases.
  - Defaulted explicit ``k=None`` / ``n_splines=None`` in ``instantiate_wood_terms`` to ``10`` for ``s()`` and ``5`` for ``te()``/``ti()``, matching ``magli.eilers`` and R ``mgcv``.
  - Extracted shared ``GAMCore._adopt_fit()`` helper used by both ``magli.wood.GAMCore.gridsearch()`` and ``magli.wood.LinGAM.gridsearch()``, and fixed the ``n_jobs`` docstring in ``magli.eilers.LinGAM.gridsearch()`` from "processes" to "threads".
  - Added ``test_audit9_fixes_vs_r`` in ``tests/test_wood_summary_vs_r.py`` verifying edge cases directly against R ``mgcv`` 1.9.4.

Version 2.3.4
-------------
*Released 2026-12-18*

* **Cross-Platform CI Fixture Tolerance**:
  - Updated ``test_committed_dashboard_json_matches_generator`` in ``tests/test_dashboard_data.py`` to use ``atol=1e-4, rtol=1e-4`` so Windows-generated dashboard fixtures match Linux OpenBLAS/SciPy IRLS/L-BFGS-B convergence across all CI Python versions.

Version 2.3.3
-------------
*Released 2026-12-18*

* **CI & Cross-Platform Test Tolerances**:
  - Relaxed ``test_committed_dashboard_json_matches_generator`` in ``tests/test_dashboard_data.py`` from ``1e-10`` to ``1e-7`` so Windows-generated dashboard fixtures match Linux OpenBLAS/SciPy builds.
  - Checked gauge-invariant fitted predictions (``X_d @ coef``) and ``edf`` instead of collinear raw spline coefficients in ``tests/test_eilers_features.py`` so Linux OpenBLAS CI and PyPI release automation pass cleanly.

Version 2.3.2
-------------
*Released 2026-12-18*

* **Wood Numerical Parity & Performance**:
  - Rescaled ``wood_test_stat`` eigenvalues by ``ev[0]`` to prevent ``NaN``/``inf`` overflow on zero or tiny-scale (``1e-150``–``1e-155``) responses.
  - Switched ``wood_re_test`` eigenvalue computation to the unsquared ``L_R @ (Vp[:, start:end] @ Rm.T) / scale`` SVD factor, removed the unused ``Ve`` parameter from ``wood_re_test`` and ``_compute_term_tests``, and sped up ``_psum_chisq`` by collapsing duplicate weights with scalar ``math`` while keeping ``epsabs=1e-12, epsrel=1e-10``.
  - Replaced the finite-difference REML Hessian and ``O(m^2 p^3)`` ``Vb_corr`` loop in ``_edf2_per_coef`` with the exact analytical ``(rho, log phi)`` REML Hessian (including ``d2logS`` in ``_overlap_log_det_and_grad``), ``O(m p^3)`` ``np.tensordot``, and R ``mgcv``-matching parametric-first Cholesky ordering.
* **Eilers, Plotting, Validation & CI**:
  - Added ``_solve_constrained_grid`` (cached ``RtR`` Cholesky IRLS with non-finite guard and single SVD fallback) to accelerate shape-constrained Eilers ``gridsearch()``.
  - Fixed ``plot_gamcore_decomposition()`` for ``s(..., bs='re', by=...)`` (evaluating at ``by=1.0``), 3D+ ``te()`` projections with numeric or string ``re`` margins, and all-``re`` 3D+ tensors.
  - Added zero-scan integer and vectorized float fast paths in ``_validate_xyw``, fixed ``examples/12_concrete_demo.py`` selective gridsearch ``lam_grids``, added a CI example smoke-test step in ``.github/workflows/test.yml``, and expanded R ``mgcv`` and Eilers regression tests.

Version 2.3.1
-------------
*Released 2026-12-17*

* **Audit & Review Fixes**:
  - Normalized ``bs='cc'`` before computing default ``m`` in ``instantiate_wood_terms`` for non-cubic periodic ``wood.GAMCore`` models (``bs='ps'`` / ``bs='bs'``), and allowed ``k >= 1`` on ``bs='re'`` random-effect terms.
  - Hardened ``_GAMBase.check()`` for string-typed (``<U``) mixed arrays, ``by``-multiplied terms, flat/zero-gradient tensor smooths, ``subsample``/``n_rep`` integer validation, and ``te(..., bs=[..., 're'])`` terms (returning ``NaN``).
  - Fixed ``plot_gamcore_decomposition()`` for integer-coded ``te(..., 're')`` heatmaps/curves and binary ``by`` smooths (evaluating at ``by=1.0`` and showing ``by=`` in titles).
  - Enforced strict integer/float validation (rejecting floats and mixed booleans) in ``gridsearch()`` and ``_pair_m()``, extracted shared ``_expand_per_axis`` and ``_iter_1d`` helpers, unified ``_spline_design(..., deriv=m2)``, and switched ``_edf2_per_coef`` to ``scipy.linalg.solve_triangular``.
* **Dashboard & Test Coverage**:
  - Fixed ``basisModel`` in ``docs/_extra/dashboard/plots.mjs`` so switching basis functions or clicking Reset preserves exact generated coefficients, extracted ``svgGridLines()``, and added tests for ``solve_pirls()``, dashboard JSON sync, and R ``mgcv`` parity.

Version 2.3.0
-------------
*Released 2026-12-17*

* **Model Diagnostics & Comparison**:
  - Added ``model.check(x, y, ...)`` on ``_GAMBase`` (matching ``mgcv::k.check``) for 1D smooths and gradient-rescaled 2D+ ``te()``/``ti()`` smooths, including float-safe coordinate perturbation on integer inputs.
  - Added ``model.anova(*others)`` on ``_GAMBase`` (matching ``mgcv::anova.gam``) for nested Gaussian deviance F-tests, storing ``edof1`` in ``statistics_``.
* **Wood & Eilers Audit Fixes**:
  - Normalized overlapping penalty subspaces in ``_setup_penalties`` and implemented Wood (2011) Appendix B similarity-transform block rotation (``_overlap_log_det_and_grad``) for ill-conditioned multi-penalty REML.
  - Fixed ``is_re`` random-effect misclassification on small ``sp`` in ``_compute_term_tests``, replaced the ``1e-12`` jitter fallback with diagonally balanced ``_eigh_pinv_solve``, and split ``_eval_wood_criterion`` into focused helpers.
  - Enforced strict integer/float validation for ``k``/``n_splines``, ``spline_order``, and ``lam``/``sp``, guarded unfitted ``wood.LinGAM.plot_decomposition()``, avoided retaining ``_design_matrix_`` on ``GAMCore``, and single-sourced version metadata in ``pyproject.toml`` and ``docs/conf.py``.

Version 2.2.2
-------------
*Released 2026-12-16*

* **Wood Backend Numerical & Gridsearch Fixes**:
  - Computed REML penalty quadratic forms via positive-eigenvalue square-root factors (``pen_sqrt``) in ``_setup_penalties``, ``_eval_wood_criterion``, and ``_edf2_per_coef``, fixing negative ``Dp`` cancellation that collapsed ``scale_`` and confidence intervals on high-scale or low-noise near-linear data.
  - Fixed ``wood_re_test`` QR tail slicing (``_tail_r``) to zero-pad when ``LRB`` has fewer rows than columns (``n + rank(S) < p``).
  - Fixed ``wood.GAMCore.gridsearch`` and ``wood.LinGAM.gridsearch`` when all valid candidates have ``GCV = inf``, deferred ``edf2`` and smooth p-value computation to the winning candidate via ``compute_inference``, cleared transient ``_cached_X`` / ``_cached_cols`` term caches after fit, and validated ``spline_order >= 1``.
* **Eilers Backend & Dashboard Cleanup**:
  - Reused the compact QR factor ``R`` instead of allocating full ``N x q`` centered blocks in ``eilers.GAMCore._fit_internal`` smooth significance tests, simplified ``penalty_bases()`` to return plain matrices, and added regression coverage for shape constraints with ``fit_intercept=False``.
  - Deduplicated ``escapeHtml`` across ``docs/_extra/dashboard/plots.mjs``, ``app.mjs``, and ``docs/render_dashboard_fallback.mjs``.

Version 2.2.1
-------------
*Released 2026-12-15*

* **Wood Backend Numerical & Parity Fixes**:
  - Normalized positive observation weights internally by their mean in ``fit_wood_engine`` for exact invariance under extreme inverse-variance weights, and dynamically widened ``rho_bounds`` and per-coordinate restart centers for extreme ``by`` scales.
  - Added ``np.inf`` GCV saturation handling with a smooth optimizer barrier when ``gamma * edf >= n``.
  - Supported string ``"re"`` margins in ``te()`` and ``ti()`` with R ``mgcv``-matching constraint absorption, validated ``method`` in ``GAMCore.__init__``, skipped thin-plate knot lines in ``LinGAM.plot_decomposition(show_weighted=True)``, and removed the unreachable ``s1**2 > s2`` branch in ``_liu2``.
* **Eilers Backend & Plotting Fixes**:
  - Eliminated floating-point cancellation in ``eilers.GAMCore._gridsearch`` ``ss_orth`` on large-offset targets and returned ``np.inf`` for saturated GCV (``gamma * edf >= n``).
  - Deduplicated nested grid normalization, rejected wrong-length length-1 nested ``lam`` grids, and removed redundant ``_compile()`` calls in ``_gridsearch``.
  - Added categorical curve/grid rendering in ``plot_gamcore_decomposition`` for 2D mixed/categorical ``TensorTerm`` smooths and labeled ``summary()`` scale units (``Scale est. (var)`` vs ``Scale est. (sd)``).
* **Interactive Learning Dashboard**:
  - Overhauled to 27 lessons with balanced coaching checks, fixed centered Wood solver design for full-rank Cholesky, and synced the quiz solved counter when revisiting or unmarking completed lessons.

Version 2.2.0
-------------
*Released 2026-12-11*

* **Interactive Learning Dashboard & Documentation Overhaul**:
  - Added a standalone 22-lesson interactive HTML learning dashboard (``foundations``, ``eilers``, ``wood``) using deterministic ``magli``-generated numerical states, MathJax rendering, a 22-lesson ``<noscript>`` fallback, and Furo light/dark theme alignment.
  - Improved documentation readability across guides and removed the dedicated side-by-side backend comparison chapter in favor of independent backend guides.
* **Wood Backend Audit & Numerical Hardening**:
  - Fixed noiseless linear p-values and ``wood_re_test`` overflow handling, excluded fixed ``sp=0.0`` terms from REML ``log_det_S`` and ``M_p``, returned unshifted ``knots_`` for ``tp``/``ts`` smooths, and supported ``spline_order=1`` with ``bs='bs'``.
  - Preserved fixed ``sp`` in ``wood.LinGAM.gridsearch``, switched REML ``gridsearch`` to GCV when ``lam`` mixes ``0.0`` with positive values, kept ``bs='cp'`` when ``constraint='periodic'`` is set on ``wood.LinGAM``, matched GCV score parity when ``n - gamma * edf < 1``, skipped redundant REML restarts at the upper bound, and reused the full QR factor ``R`` in ``_compute_term_tests``.
* **Eilers Backend & API Parity Hardening**:
  - Scaled shape-constraint penalties (``lam_con``, ``l2_con``) by the active observation-weight mean in ``_solve_constrained``, enforced ``n_splines >= 2 * spline_order`` in periodic ``b_spline_basis``, and aligned ``eilers.GAMCore.gridsearch`` nested ``n_splines`` length validation with ``wood.GAMCore``.
  - Enforced the univariate input guard on ``LinGAM``, kept ``LinGAM.formula`` synchronized with live hyperparameters, rejected conflicting ``k``/``n_splines`` and ``sp``/``lam`` aliases in ``LinGAM.__init__`` and ``wood.GAMCore.gridsearch``, removed pass-through plotting wrappers from ``_GAMBase``, and honored ``feature_names`` on 1D overall decomposition plots.

Version 2.1.0
-------------
*Released 2026-11-24*

* **Optional Plotting Dependency & Module Split**:
  - Moved ``matplotlib>=3.5`` from core dependencies to ``[project.optional-dependencies]`` (``pip install magli[plot]``) and extracted plotting helpers into ``magli._plotting`` with lazy ``pyplot`` imports.
  - Fixed the unreachable ``"tab10"`` colormap branch in ``plot_lingam_decomposition`` and routed ``bs='re'`` terms in ``WoodLinGAM.plot_decomposition`` to bar plots.
* **Numerical Parity, Memory & Performance Fixes**:
  - Added chunked thin-plate radial kernel evaluation (``_eta_1d_matmul``) to avoid large dense intermediates during fit and predict.
  - Excluded zero-weight observations (``weights == 0``) consistently from ``n_obs``, degrees of freedom, ``GCV``, ``REML``, ``loglikelihood()``, and fit summary statistics across both backends.
  - Fixed Eilers PIRLS covariance to use ``Vp = V_inv * scale**2`` (fixing spurious small p-values on constrained/heavily penalized noise), fixed ``is_unpen`` for penalized ``l()`` terms and ``_TensorTerm.lam`` synchronization, and added ``ThreadPoolExecutor`` chunking over ``lam`` grid candidates when ``n_jobs != 1``.
  - Hardened Wood REML/GCV optimization with per-block ``Dp`` computation, ``S_unit`` penalty rank in term tests, scale-relative Cholesky / ``lstsq``+``eigvalsh`` fallbacks, and removal of artificial variance/SE floors.
* **Input Validation Hardening**:
  - Validated ``k``, ``m``, and strictly increasing ``knots`` across Wood spline builders, rejected ``ndim > 2`` inputs in ``_reshape_x()``, rejected invalid kwargs on ``l()``/``f()``, validated finite positive ``gamma`` and non-empty/finite ``lam``/``n_splines`` grids, fixed ``fit_intercept=False`` with one-hot factors regardless of term order, and cleared stale ``coef_`` on ``LinGAM.lam`` mutation.

Version 2.0.0
-------------
*Released 2026-11-15*

* **Breaking: Explicit Backend Modules (``magli.wood`` & ``magli.eilers``)**:
  - Removed the top-level ``magli.GAM``, ``magli.LinGAM``, ``magli.GAMCore``, and ``backend=`` dispatcher; users now import directly from :mod:`magli.wood` or :mod:`magli.eilers`.
  - Achieved full numerical parity with R ``mgcv`` across ``te()``/``ti()`` ``np=TRUE`` marginal reparameterization, ``select=True`` null-space penalty ($H = U_0 U_0^T$) on both ``s()`` and ``te()``/``ti()``, mixed fixed/free ``sp`` scale estimation, ``ps``/``bs`` out-of-range linear extrapolation, ``k=3`` ``cr`` splines, and scalar ``m`` coercion.
  - Hardened ``parse_formula()`` and ``_validate_xyw()`` against non-string formulas, ``**kwargs`` unpacking, invalid array dimensions/empty shapes, and mixed-type object categorical ``NaN``/``None`` values.
  - Hardened ``solve_pirls`` against ``LinAlgError`` at huge ``lam``, fixed ``gridsearch()`` flat-list and per-marginal ``te()`` order handling, surfaced errors when all ``wood`` grid candidates fail, fixed leading categorical ``plot_decomposition()`` panels, and accelerated large thin-plate (``tp``/``ts``) eigendecompositions with ``eigsh``.

Version 1.1.3
-------------
*Released 2026-11-14*

* **Audit Fixes, Input Validation & Backend Consistency**:
  - Validated non-negative integer feature indices in ``parse_formula()`` and consistent ``_validate_xyw()`` / ``_reshape_x()`` handling across ``fit()``, ``gridsearch()``, ``predict()``, ``partial_dependence()``, and ``plot_diagnostics()`` while preserving string factor/``re`` columns.
  - Added ``edf_``, ``scale_``, and ``intercept_`` properties on ``_GAMBase``, removed mutable class-level defaults, validated interval ``width`` in ``(0, 1)``, routed ``bs='re'`` terms to discrete bar plots, and updated ``GAM``/``GAMCore`` docstrings and doctests.
  - Hardened Eilers and Wood parameter validation (``k``/``n_splines``, ``lam``/``sp``, ``spline_order``, ``by``, ``coding``, tensor tuple lengths, and ``f(..., coding='one-hot')`` with ``fit_intercept=True``), synced ``_user_sp`` on Wood refits, and passed ``S_final`` into REML ``edf2`` calculation.
  - Fixed Wood ``te()``/``ti()`` defaults (``k=5``, ``bs='cr'``), preserved ``constraint`` in ``WoodLinGAM.gridsearch()``, and cleared stale fitted state when mutating ``n_splines``.
  - Updated ``pyproject.toml`` (``requires-python = ">=3.9"``, removed unused ``hypothesis`` test extra) and added regression coverage in ``tests/test_api_parity.py``.

Version 1.1.2
-------------
*Released 2026-10-30*

* **Audit Fixes, Knot Capping & CI Automation**:
  - Fixed ``fit_intercept=False`` handling in Wood backend by omitting the sum-to-zero identifiability constraint on the primary smooth term.
  - Added support for documented shape constraint aliases (``monotonic_inc`` and ``monotonic_dec``) in Eilers backend.
  - Added robust 0D scalar and 1D vector evaluation support across ``predict()``, ``confidence_intervals()``, and ``partial_dependence()``.
  - Enforced formula validation disallowing extraneous positional arguments in univariate terms (``s()``, ``l()``, ``f()``).
  - Capped thin plate regression spline unique knots to 2,000 via ``_place_knots`` to prevent memory and compute explosion on large sample sizes.
  - Handled categorical string factor variables in model fitting, float casting, and summary reports.
  - Resolved multi-term partial decomposition plotting for categorical factors.
  - Added automated GitHub Actions test matrix across Python 3.9–3.12 and automated Sphinx documentation builds with ``-W`` warnings enforcement.
  - Added test dependencies to ``pyproject.toml`` optional dependencies.

Version 1.1.1
-------------
*Released 2026-10-30*

* **Comprehensive NumPy-style API Documentation**:
  - Full NumPy Docstring Standard (numpydoc) explanations across all public classes: :class:`GAM`, :class:`LinGAM`, and :class:`GAMCore`.
  - Detailed parameter tables with shapes, default values, valid options, and algorithmic implications.
  - Complete attributes specifications (:attr:`coef_`, :attr:`intercept_`, :attr:`scale_`, :attr:`edf_`, :attr:`statistics_`).
  - Mathematical formulations and algorithmic notes for penalized least squares, REML/GCV criteria, identifiability constraints, and covariance matrices.
  - Copy-pasteable doctest examples for model initialization, fitting, prediction, confidence intervals, and diagnostics.
  - Overhauled :doc:`api` reference structure with detailed term constructor guides (``s()``, ``te()``, ``ti()``, ``l()``, ``f()``).

Version 1.1.0
-------------
*Released 2026-10-30*

* **mgcv Gaussian Inference & Term Parity (Wood backend)**:
  - Added pure tensor interaction terms ``ti()`` with marginal centering for functional ANOVA decompositions (e.g. ``s(0) + s(1) + ti(0, 1)``).
  - Ported Wood (2013) ``testStat`` approximate F/Chi-square tests and p-values matching R's ``summary.gam``.
  - Implemented ``edf2`` (smoothing parameter uncertainty correction) for AIC degrees of freedom and Gaussian ML deviance scaling.
  - Added varying-coefficient terms ``s(x, by=z)`` and ``te(x0, x1, by=z)`` with unconstrained bases.
  - Added random effects smooths ``s(g, bs='re')`` without sum-to-zero identifiability constraints.
  - Added ``m`` and ``knots`` options to ``te()`` and ``ti()``.
  - Added ``select=True`` model selection in ``GAMCore`` to shrink null spaces via ``ts`` and ``cs`` bases.
  - Added ``predict(type='terms', se_fit=True)`` and ``partial_dependence(..., se_fit=True)`` for per-term effect estimation and standard errors.
  - Unsupported options now raise instead of being silently ignored: shape constraints other than ``periodic`` (use the eilers backend for ``mono_inc`` etc.) and ``m`` on bases that ignore it (``m`` is honored by ``ps``/``cp``/``bs`` only). ``fit_wood_engine`` no longer returns the stale ``aic``/``bic``/``loglik`` keys — use ``GAMCore.aic()``/``bic()``/``loglikelihood()``.

* **Self-checking teaching notebooks** (documentation only, no library changes):
  two executed notebooks now walk through the mathematics and the workflow of
  each backend, with every derivation followed by an assertion and a closing
  pass/fail audit:
  `examples/wood_backend_math_tutorial.ipynb
  <https://github.com/dacts23/magli/blob/main/examples/wood_backend_math_tutorial.ipynb>`_
  and
  `examples/eilers_backend_math_tutorial.ipynb
  <https://github.com/dacts23/magli/blob/main/examples/eilers_backend_math_tutorial.ipynb>`_.
  They are linked from
  :doc:`quickstart`, :doc:`examples`, :doc:`math` and the backend math chapters.

Version 1.0.0
-------------
*Released 2026-10-18*

* **Reference Parity with R ``mgcv`` & ``pyGAM``**:
  Full numerical and mathematical alignment against reference implementations.
* **Exact Integrated Derivative B-Spline Penalties**:
  Upgraded Wood backend ``bs`` basis penalty to Gauss-Legendre quadrature of
  integrated squared derivatives matching R's ``smooth.construct.bs.smooth.spec``.
* **REML Null Space Dimension**:
  Corrected REML calculation of unpenalised null space dimension
  :math:`M_p = p - \operatorname{rank}(S_{\text{total}})` and added coarse-grid
  seeding before L-BFGS-B optimization.
* **Active-Set Shape Constraints**:
  Enforced ``pyGAM`` active-set asymmetric penalty formulation with
  :math:`\lambda_{\text{con}} = 10^9`, :math:`\lambda_{L2} = 10^{-3} I`, and
  exact periodic basis column wrapping.
* **Verification & Test Suite**:
  55 automated tests verifying numerical tolerances against R ``mgcv`` and mathematical invariants.

Version 0.3.1
-------------
*Released 2026-10-17*

* Updated documentation styling and replaced em dashes across all guides and examples.
* Added comparative overview with R mgcv and pygam.
* Enhanced package keywords, canonical metadata, and repository discoverability.

Version 0.3.0
-------------
*Released 2026-10-15*

New features
^^^^^^^^^^^^^

* **Wood (2011) backend**: Native implementation of Simon Wood's GAM methods
  supporting thin plate splines (``'tp'``, ``'ts'``), cubic regression splines
  (``'cr'``, ``'cs'``), cyclic cubic splines (``'cc'``), P-splines (``'ps'``,
  ``'cp'``), B-splines (``'bs'``), random effects / ridge (``'re'``), and tensor
  products (``'te'``).
* **Automatic REML smoothing optimization**: Smoothing parameters are solved
  continuously via Newton-Raphson / BFGS minimization of REML or GCV criteria
  without needing discrete grid searches.
* **Summary tables**: ``model.summary()`` provides parametric coefficients,
  effective degrees of freedom (EDF), approximate F-tests, and p-values matching
  Wood (2013).
* **Symmetric dual-engine architecture**: Symmetrically organized into
  ``magli.eilers`` and ``magli.wood`` with unified ``LinGAM`` and ``GAMCore``
  factory dispatchers.

Improvements
^^^^^^^^^^^^

* **Shared ``_GAMBase`` lifecycle**: ``magli._base`` now holds the
  code both engines inherit (``predict``, ``partial_dependence``,
  confidence/prediction intervals, ``loglikelihood``/``aic``/``bic``/
  ``deviance_explained``, and all decomposition/diagnostic plotting).
  Note the scale convention it abstracts, where Eilers-Marx stores ``scale`` as
  σ (uses ``s**2`` as variance) and Wood stores it as σ² directly.
* **Observation weights across both backends**: ``fit(x, y, weights=w)`` and
  ``gridsearch(x, y, weights=w)`` scale observations by :math:`\sqrt{w_i}` in
  both the Eilers-Marx and Wood backends (replacing the earlier ``robust=True``
  IRLS option).
* **Cyclic P-splines (``'cp'``)**: dedicated basis with wrapped knots and a wrapped difference penalty.
* **Thin-plate shrinkage (``'ts'``)**: now charges the null-space
  (smallest) eigenvalues as in Wood (2017), instead of the largest ones.
* **Fixed R² computation**: Corrected deviance explained calculation against the
  sample mean null deviance.
* **Input validation**: Enforced NaN and Inf validation across all fit methods.
* **Extrapolation**: Explicit linear extrapolation for predictions beyond boundary knots.

Version 0.2.0
-------------
*Released 2026-05-01*

New features
^^^^^^^^^^^^^

* **Shape constraints** for ``s()`` terms and ``LinGAM``:
  ``mono_inc``, ``mono_dec``, ``convex``, ``concave``, ``periodic``.
* **Fast path is now the only path**: removed ``fast`` parameter from
  ``gridsearch()``.  All grid searches use QR+Cholesky by default.
* **Robust grid search** uses dedicated IRLS path with threaded evaluation.
* **Statistics methods** added to both ``GAMCore`` and ``LinGAM``:
  ``loglikelihood()``, ``aic()``, ``bic()``, ``deviance_explained()``.
* **Selective grid search** (via ``search_terms`` parameter): restrict tuning
  to specific term indices or types.

Improvements
^^^^^^^^^^^^^

* Modular ``src/magli/`` package layout with ``__slots__`` for memory
  efficiency.
* PEP8 naming: ``b_spline_basis``, ``solve_pirls``, ``irls_solve``, etc.
* ``b_spline_basis`` supports periodic wrapping.
* Penalty builders split into dedicated module with new
  ``first_diff_penalty`` and ``circular_second_diff_penalty``.

Version 0.1.0
-------------
*Released earlier*

* Initial release with ``LinGAM`` (single-term) and ``GAMCore`` (multi-term
  formula interface).
* B-spline basis via vectorised De Boor recursion.
* SVD data-augmentation solver (PIRLS).
* Huber IRLS robust fitting.
* GCV grid search with QR+Cholesky fast path and SVD basic path.
* Partial dependence, confidence/prediction intervals, and decomposition
  plotting.
