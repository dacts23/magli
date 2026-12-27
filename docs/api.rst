API Reference
=============

Welcome to the **magli** API reference. This document provides in-depth, NumPy-style
technical specifications, mathematical formulations, parameter tables, and runnable
examples for all public classes, methods, formula terms, and backend engines.

.. currentmodule:: magli

Choose an engine explicitly by importing from :mod:`magli.wood` or
:mod:`magli.eilers`. The formula grammar and shared model methods below apply
to both; engine-specific options are identified in their descriptions.


Formula Grammar & Term Constructors
-----------------------------------

The formula parser :func:`magli._formula.parse_formula` allows specifying multi-term models
using concise expressions joined by ``+``:

.. code-block:: python

    from magli.wood import GAMCore
    model = GAMCore("s(0, k=12, bs='cr') + te(1, 2) + l(3) + f(4)")

Term Constructors
^^^^^^^^^^^^^^^^^

.. rubric:: 1. Univariate Smooths: ``s(feature, ...)``

Fits an unconstrained or constrained smooth curve :math:`f(x_j)` using penalized splines:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Type & Default
     - Description
   * - ``feature``
     - ``int``
     - 0-based column index of the input feature in :math:`X`.
   * - ``k`` / ``n_splines``
     - ``int``, default=10
     - Maximum basis dimension (number of spline functions). Must be :math:`\ge 3`.
   * - ``bs``
     - ``str``, default=``'tp'``
     - Basis family: ``'tp'`` (thin plate), ``'ts'`` (shrinkage TP), ``'cr'`` (cubic regression), ``'cs'`` (shrinkage cubic), ``'cc'`` (cyclic cubic), ``'ps'`` (P-spline), ``'cp'`` (cyclic P-spline), ``'bs'`` (B-spline), ``'re'`` (random effect), ``'fs'`` (random factor-smooth interaction ``s(x, g, bs='fs')``).
   * - ``xt``
     - ``str`` or ``dict``, optional
     - Marginal basis name (default ``'tp'``) for ``bs='fs'`` interactions (rejects ``'re'`` and ``'fs'``).
   * - ``m``
     - ``tuple`` or ``int``, optional
     - Spline and derivative penalty order (e.g. ``m=(3, 2)`` for cubic spline with 2nd difference penalty).
   * - ``sp`` / ``lam``
     - ``float`` or sequence, optional
     - Fixed smoothing parameter :math:`\lambda` (or per-level/per-penalty sequence for factor-``by`` / ``bs='fs'`` smooths). If omitted, estimated automatically. Set to ``0`` to fit an unpenalized smooth with fixed degrees of freedom (equivalent to ``fx=TRUE`` in R's ``mgcv``).
   * - ``by``
     - ``int`` or ``str``, optional
     - Covariate column for varying-coefficient smooths :math:`z \cdot f(x_j)` (continuous) or factor-``by`` smooths (auto-detected for categorical/string/bool columns; use ``by=f(g)`` or ``by_factor=True`` for integer-coded categories). Expands into one smooth per level labelled ``s(x):g<level>`` (or ``te``/``ti`` equivalent) with global sum-to-zero constraint absorption before masking; unseen levels contribute ``0`` at prediction time.
   * - ``by_factor``
     - ``bool``, optional
     - Explicitly force factor-``by`` (``True``) or continuous numeric ``by`` (``False``).
   * - ``constraint``
     - ``str``, optional
     - Eilers shape constraint: ``'periodic'``, ``'mono_inc'`` (or ``'monotonic_inc'``), ``'mono_dec'`` (or ``'monotonic_dec'``), ``'convex'``, ``'concave'``. Wood supports periodic smooths through cyclic bases.

.. note::
   For ``bs='cs'``, magli fixes the 2D null-space shrinkage orientation to the
   canonical (constant, centered-linear) basis. R ``mgcv`` uses the LAPACK
   eigenvector basis, whose null-space orientation is arbitrary, so single and
   tensor ``cs`` fits can differ by that rotation while penalty eigenvalues match.
   Similarly, ``s(x, g, bs='fs', xt='tp')`` inherits minor 2D null-space
   basis-orientation differences from the underlying ``tp`` basis (``xt='cr'``,
   ``'ps'``, and ``'cc'`` match R ``mgcv`` closely). Factor-``by`` smooths
   expand one level smooth per unique level (``s(x):g<level>``,
   ``te(x1,x2):g<level>``, ``ti(x1,x2):g<level>``), matching R
   ``mgcv::smoothCon``'s order of penalty rescaling and global sum-to-zero
   constraint absorption before masking, and ``bs='fs'`` matches
   ``mgcv:::smooth.construct.fs.smooth.spec`` (uncentered Khatri-Rao basis,
   shared wiggliness + null-space random slope/intercept penalties, and Wood
   2013 ``reTest`` p-values). Unseen factor levels return ``0`` contribution at
   ``predict()`` time.
   For ``bs='tp'`` with more than 2000 unique covariate values, magli places 2000
   deterministic quantile knots, whereas R ``mgcv`` draws a seeded random
   2000-subset of unique values.
   With ``fit_intercept=False``, every Wood smooth remains sum-to-zero
   constrained (matching R ``mgcv``'s ``-1``/``0+`` formulas); a smooth-only
   no-intercept model therefore cannot fit a nonzero mean unless a linear term
   is included. In that mode the first Wood dummy-coded ``f()`` term uses all
   levels (like ``mgcv``'s ``0 + g``), while later dummy factors drop their
   reference level; explicit ``coding='one-hot'`` stays all-levels.
   Zero-weight rows still participate in Wood basis/knot compilation, summary
   ``n``, and REML residual degrees of freedom (matching R ``mgcv``), while
   optimization and Eilers exclude inactive rows; Wood ``logLik``/AIC stay
   finite by omitting zero-weight rows from the log-weight term where R
   ``mgcv`` returns ``-Inf``/``Inf``.
   Overlapping or repeated smooths receive ``mgcv::gam.side``-equivalent
   identifiability constraints: identical smooth configurations are
   deduplicated, and dependent columns of later smooths (processed by smooth
   dimension then formula order) are dropped together with matching penalty
   rows and columns.
   Model ``check()`` uses weighted residuals ``sqrt(w) * (y - mu)``, defaulting
   to stored training weights (zero-weight rows contribute zero residuals while
   retaining all rows), matching R ``mgcv::k.check``. Its ``summary`` includes
   ``gam.check``-style method, optimizer, convergence, gradient, Hessian, and
   model-rank diagnostics; ``plot_diagnostics`` and ``check(plot=True)`` follow
   ``mgcv::gam.check`` panel order and use weighted residuals. Numerically zero
   residuals (exact fits or constant responses) return NaN k-index and p-value
   by design instead of R ``mgcv``'s roundoff-driven ``p=0``/``NaN`` values.
   Shared accessors include ``fitted()``, ``residuals(type=...)`` (deviance,
   pearson, scaled.pearson, working, response), ``vcov()`` (``Vp``/``Ve``/``Vc``,
   dispersion scaling, Gaussian sandwich), ``model_matrix()``, ``deviance()``,
   ``nobs()``, ``df_residual()``, ``influence()``/``hat_values()``,
   ``cooks_distance()``, ``concurvity()``, and ``sp_vcov()``. Covariance and
   model-matrix outputs stay in ``coef_`` order (formula terms then intercept);
   ``concurvity()`` matches mgcv 1.9.4 (including its ``para`` column quirk);
   ``sp_vcov()`` matches mgcv 1.9.4's REML/ML outer Hessian including the final
   log-scale block when scale is estimated (omitted when ``scale=`` is supplied,
   and returns ``None`` for fixed-sp + known scale or GCV/UBRE/Eilers).
   Validation and reporting notes: boolean parameters reject strings and other
   silent coercions (``fit_intercept`` retains 0/1 compatibility); mixed-type
   factor/``bs='re'`` columns, out-of-range feature indices, and single-level
   ``bs='re'`` columns raise clear ``ValueError`` messages; predictions and
   partial dependence use only the leading columns required by the formula so
   unused training columns do not block them; Wood ``statistics_['sp']`` reports
   free/estimated smoothing parameters like mgcv ``m$sp`` (empty when fixed),
   while ``statistics_['full_sp']`` (alias ``free_sp`` for the free subset)
   retains every penalty value; ``partial_dependence`` returns raw term
   contributions without re-centering unabsorbed terms.
   Method semantics: Wood models default to ``method='REML'`` (R ``mgcv::gam``
   defaults to ``'GCV.Cp'``). Accepted case-insensitive values are ``'REML'``,
   ``'ML'``, ``'P-REML'``, ``'P-ML'``, ``'GCV.Cp'``, and the ``'GCV'`` alias (normalized to ``'GCV.CP'``);
   supplying a known positive residual variance ``scale=`` (or a known-scale family) converts
   ``'P-REML'``/``'P-ML'`` to ``'REML'``/``'ML'`` and switches
   ``'GCV.Cp'`` to ``'UBRE'`` (matching ``mgcv``) using fixed-scale
   ``z``/``Chi.sq`` inference without the ``+1`` scale df in AIC/BIC.
   Deferred criteria such as ``'GACV.Cp'``/``'NCV'``/``'FREML'``
   raise clear ``ValueError`` messages. Wood ``GAMCore.gridsearch`` always ranks
   candidate ``k`` configurations by GCV while each candidate uses
   ``self.method`` for continuous smoothing-parameter estimation; Wood
   ``LinGAM.gridsearch`` ranks fixed-``k`` positive-``lam`` grids under
   ``method='REML'``/``'ML'`` by criterion score, but uses GCV when varying
   ``k`` or when ``lam`` includes zero. Eilers gridsearch always uses GCV.
   Both ``LinGAM`` classes are univariate and now accept ``fit_intercept``
   (matching ``GAMCore``; Wood smooths remain sum-to-zero constrained when it
   is ``False``).
   ``predict(type='terms')`` orders columns like R ``mgcv`` (parametric terms
   first in formula order, then smooths in formula order) and carries ``names``,
   ``columns``, and ``constant`` metadata; ``coef_`` itself remains in
   formula-term order with the intercept last.
   Smooth-term p-values use Imhof inversion with oscillatory quadrature and the
   Liu-Tang-Zhang fallback when quadrature is unreliable or cancellation
   dominates. This is more accurate than R ``mgcv``'s Davies default tolerance
   (``tol=2e-5``), which can truncate or lose precision in small tails; magli
   matches tight-tolerance Davies (e.g. ``tol=1e-12`` where Davies is stable)
   and exact chi-square tails for equal-eigenvalue terms.
   Constant responses report zero scale/score, ``F=0``, ``p=1``, ``Ref.df=0``,
   finite information criteria via a deterministic zero-scale likelihood floor,
   and a summary note; exact non-constant fits report zero scale while keeping
   term significance; saturated models (``n <= edof``) report NaN term tests and
   scale with a summary note while retaining finite information criteria.
   Family and link support: ``GAMCore`` and ``LinGAM`` on both backends accept
   ``family='gaussian'`` (default; links ``'identity'``, ``'log'``,
   ``'inverse'``), ``family='binomial'`` (binary 0/1 or 2-column
   ``(successes, failures)``; links ``'logit'``, ``'probit'``, ``'cloglog'``),
   ``family='poisson'`` (non-negative responses; links ``'log'``,
   ``'sqrt'``, ``'identity'``), ``family='gamma'`` (positive responses; links
   ``'log'`` default, ``'inverse'``, ``'identity'``),
   ``family='inverse_gaussian'`` / ``'inv_gauss'`` (positive responses; links
   ``'inv_squared'`` / ``'1/mu^2'`` default, ``'log'``, ``'inverse'``,
   ``'identity'``), ``family='quasibinomial'`` (1D or 2-column), or
   ``family='quasipoisson'`` with optional prior weights/offsets; both
   backends also export ``LogisticGAM``, ``PoissonGAM``, ``GammaGAM``, and
   ``InvGaussGAM``. Quasi families return ``NaN`` for ``loglikelihood()``,
   ``aic()``, and ``bic()``. For binomial models: ``predict(x)`` /
   ``predict(x, type='response')`` returns probabilities in ``(0, 1)`` (unlike
   ``pygam.LogisticGAM.predict``, which returns class labels; use
   ``type='link'`` for log-odds); ``confidence_intervals()`` are computed on
   the link scale and mapped through ``link_inv``; ``prediction_intervals()``
   raises ``NotImplementedError``; Eilers ``gridsearch()`` and Wood
   ``method='GCV.Cp'`` select smoothing by UBRE (matching ``mgcv``, shifted by
   constant ``-scale`` relative to ``pygam``, and using positive-weight count
   ``n_obs`` in the denominator when ``weights=0`` rows exist — same optimum as
   ``mgcv``); Wood ``method='REML'``/``'ML'`` uses Laplace REML/ML (supporting
   ``gamma != 1.0`` matching ``mgcv 1.9.4``); ``predict_proba(x)`` returns
   ``(n_samples, 2)`` ``[1 - p, p]`` probabilities for ``binomial`` and
   ``quasibinomial`` models on both backends (raising ``ValueError`` for other
   families); Bernoulli log-likelihood and deviance use exact
   unrounded fractional weights (unlike R ``glm``'s ``dbinom`` rounding); and
   separation triggers step-halving and an ``|eta| <= 50`` cap rather than
   ``NaN`` coefficients or a hang: both ``magli.wood`` and ``magli.eilers``
   emit a ``RuntimeWarning`` on stall or ``max_iter`` exhaustion;
   ``magli.wood`` also sets ``statistics_['optimizer']['success'] = False``,
   while ``magli.eilers`` does not record ``success`` in ``statistics_``.

.. rubric:: 2. Tensor Product Smooths: ``te(feat1, feat2, ...)``

Constructs multidimensional interaction smooths :math:`f(x_1, x_2)` invariant to coordinate scaling:

.. math::

    B_{\text{tensor}} = B_1 \otimes B_2, \quad S_{\text{tensor}} = \lambda_1 (S_1 \otimes I_{k_2}) + \lambda_2 (I_{k_1} \otimes S_2)

.. rubric:: 3. Pure Tensor Interactions: ``ti(feat1, feat2, ...)``

Constructs pure interaction smooths with marginal main effects projected out, enabling classical functional ANOVA decompositions:

.. math::

    y = \beta_0 + f_1(x_1) + f_2(x_2) + f_{12}(x_1, x_2) + \epsilon

specified as ``formula="s(0) + s(1) + ti(0, 1)"``.

.. rubric:: 4. Parametric Linear Terms: ``l(feature)``

Includes a standard linear covariate :math:`\beta_j x_j` without a non-linear spline penalty.

.. rubric:: 5. Categorical Factors: ``f(feature, coding='dummy')``

Includes categorical variables with reference-level dummy coding.

.. rubric:: 6. Additive Offsets: ``offset(feature)``

Adds numeric column ``feature`` directly to the linear predictor with no
coefficients or penalty. An explicit ``offset=`` vector may
also be passed to ``fit()``, ``gridsearch()``, ``predict()``, ``fitted()``,
intervals, ``check()``, and ``plot_diagnostics()``; formula ``offset(j)`` is
evaluated automatically on response/link predictions, while an explicit
``offset=`` is excluded at predict time unless passed again (matching R
``mgcv``). Offsets are omitted from ``type='terms'``/``'iterms'``/``'lpmatrix'``.


Shared Model Methods & Lifecycle
--------------------------------

All models in ``magli`` inherit from :class:`magli._base._GAMBase`, providing a unified
method interface across both backends:

.. autoclass:: magli._base._GAMBase
   :members: predict, predict_proba, fitted, residuals, vcov, model_matrix, deviance, nobs, df_residual, influence, cooks_distance, concurvity, sp_vcov, check, anova, partial_dependence, confidence_intervals, prediction_intervals, posterior_samples, simultaneous_intervals, simulate, summary, summary_dict, aic, bic, loglikelihood, deviance_explained, plot_decomposition, plot_diagnostics
   :noindex:


Engine Implementations
----------------------

Direct access to engine-specific classes:

Wood Engine (:mod:`magli.wood`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Simon Wood's GAM methods (Wood 2011, 2017) with multiple basis types,
null-space constraint absorption, and continuous REML / GCV smoothing optimization.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   wood.LinGAM
   wood.LogisticGAM
   wood.PoissonGAM
   wood.GammaGAM
   wood.InvGaussGAM
   wood.GAMCore

Eilers-Marx Engine (:mod:`magli.eilers`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

B-spline additive models with discrete GCV grid search and soft shape constraints
following Eilers & Marx (1996).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   eilers.LinGAM
   eilers.LogisticGAM
   eilers.PoissonGAM
   eilers.GammaGAM
   eilers.InvGaussGAM
   eilers.GAMCore
