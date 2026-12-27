Quick Start
===========

Installation
------------

magli requires Python ≥3.9 and the following packages:

* ``numpy >= 1.20``
* ``scipy >= 1.7``
* ``matplotlib >= 3.5`` *(optional, for plotting via ``pip install magli[plot]``)*

Install from PyPI::

   pip install magli

Or install from the repository root::

   pip install -e .

For building documentation locally::

   pip install -e .[docs]
   cd docs
   make html

Running the tutorial notebooks needs the Jupyter stack (``pip install -e .[notebooks]``).

.. tip::

   **Interactive learning.** Start with the
   `visual learning dashboard <dashboard/index.html>`_ if you want regression,
   linear algebra, and the fitting workflow explained step by step. It includes
   separate Eilers & Marx and Wood guides.

   If you learn best by executing code cell-by-cell, the repository also ships
   three self-checking notebooks:

   * `examples/gam_tutorial.ipynb`_: a hands-on tour of underfitting vs. overfitting,
     EDF interpretation, 2-D tensor products, and physical shape constraints.
   * `examples/wood_backend_math_tutorial.ipynb`_: the Wood backend from the inside,
     covering the basis zoo, identifiability absorption, continuous REML/GCV optimisation,
     Wood (2013) inference, and an end-to-end workflow.
   * `examples/eilers_backend_math_tutorial.ipynb`_: the Eilers-Marx backend from the
     inside, covering De Boor B-splines, difference penalties, the SVD solver, GCV grid search,
     shape constraints, and the same workflow end to end.

   Every formula in the two backend notebooks is followed by code that asserts it
   numerically, and each ends with a pass/fail audit of its identities.

.. _examples/gam_tutorial.ipynb: https://github.com/dacts23/magli/blob/main/examples/gam_tutorial.ipynb
.. _examples/wood_backend_math_tutorial.ipynb: https://github.com/dacts23/magli/blob/main/examples/wood_backend_math_tutorial.ipynb
.. _examples/eilers_backend_math_tutorial.ipynb: https://github.com/dacts23/magli/blob/main/examples/eilers_backend_math_tutorial.ipynb


Scope and Known Differences
---------------------------

magli fits **Gaussian** (``identity``, ``log``, ``inverse``), **binomial** (``logit``, ``probit``, ``cloglog``; binary 0/1 or 2-column ``(successes, failures)``), **Poisson** (``log``, ``sqrt``, ``identity``), **Gamma** (``log``, ``inverse``, ``identity``), **Inverse Gaussian** (``inv_squared`` / ``1/mu^2``, ``log``, ``inverse``, ``identity``), **quasibinomial** (1D or 2-column), and **quasipoisson**
models with observation weights and additive offsets (``offset(i)`` /
``offset=``).  ``GACV.Cp``/``NCV``/``FREML``, ``t2()``, multivariate ``tp``/``ts``, and
``bam``/``gamm`` are not implemented and raise clear ``ValueError`` errors where
applicable.  Wood supports factor ``by`` smooths (``s``/``te``/``ti(..., by=g)`` and
``by=f(g)`` / ``by_factor=True`` for integer-coded categories) and random
factor-smooth interactions (``s(x, g, bs='fs')``, default ``xt='tp'``).  Wood models default to ``method='REML'`` whereas R ``mgcv::gam``
defaults to ``GCV.Cp``; ``'REML'``, ``'ML'``, ``'P-REML'``, ``'P-ML'``, ``'GCV.Cp'``, and the ``'GCV'``
alias (normalized to ``'GCV.CP'``) are accepted case-insensitively.  Passing a
known positive residual variance ``scale=`` (or using a known-scale family) converts
``P-REML``/``P-ML`` to ``REML``/``ML`` and switches ``GCV.Cp`` to ``UBRE``
(matching R ``mgcv``).  Non-Gaussian Wood ``REML``/``ML`` supports ``gamma != 1.0``
matching ``mgcv 1.9.4``, and ``predict_proba(x)`` returns ``(n_samples, 2)``
``[1 - p, p]`` probabilities for ``binomial`` and ``quasibinomial`` models.  Intentional divergences (binomial ``predict()`` returning
probabilities instead of ``pygam`` class labels, non-Gaussian
``prediction_intervals()`` raising ``NotImplementedError``, UBRE constant shift
vs ``pygam`` and ``n_obs`` denominator vs ``mgcv``, exact unrounded fractional
binomial weights, separation ``|eta| <= 50`` cap (both ``magli.wood`` and
``magli.eilers`` emit ``RuntimeWarning`` on stall or ``max_iter`` exhaustion;
``magli.wood`` also sets ``statistics_['optimizer']['success'] = False``, while
``magli.eilers`` does not record ``success`` in ``statistics_``), zero weights, no-intercept smooth constraints, no-intercept
offset ``null_deviance``, ``cs`` canonical orientation, ``tp`` >2000
deterministic knots, ``sp=0``/``fx=True``, optimizer plateaus, near-collinearity,
and small-tail p-values) are summarized in the README and API notes.


Explicit Engine Modules
-----------------------

magli provides two backends via the unified :class:`GAM` (alias :class:`LinGAM`) and :class:`GAMCore` classes:

* :mod:`magli.wood`: Simon Wood's GAM algorithm with continuous ``REML``, ``ML``, ``P-REML``, ``P-ML``, ``GCV.Cp``, or known-scale ``UBRE`` optimization, multiple basis families, and Wood 2013 summary tables.
* :mod:`magli.eilers`: B-spline basis with discrete GCV grid search and soft shape constraints (Eilers & Marx 1996).


1. Wood (2011) Backend (Automatic REML)
---------------------------------------

In the Wood engine, smoothing parameters are estimated automatically during fit via REML
(Restricted Maximum Likelihood) by default, ML (``method='ML'``), GCV (``method='GCV.Cp'``;
``'GCV'`` is an alias), or UBRE (``method='GCV.Cp', scale=...``), so no discrete grid search
is necessary.  This default differs from R ``mgcv``'s ``GCV.Cp`` default.

.. code-block:: python

   import numpy as np
   from magli.wood import LinGAM, GAMCore

   np.random.seed(42)
   n = 200
   x = np.linspace(0, 1, n)
   y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.2, n)

   # Single-term model with cubic regression splines (cr)
   model = LinGAM(k=10, bs="cr")
   model.fit(x, y)

   # Print summary table with F-tests & p-values (Wood 2013)
   print(model.summary())

   # Predictions & Bayesian confidence intervals
   y_hat = model.predict(x)
   ci = model.confidence_intervals(x, width=0.95)

Multi-term formula with tensor products:

.. code-block:: python

   X = np.random.uniform(0, 10, (200, 3))
   y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 1.2 * X[:, 2] + np.random.normal(0, 0.2, 200)

   gam = GAMCore("te(0, 1, k=5, bs='cr') + l(2)")
   gam.fit(X, y)
   print(gam.summary())


2. Eilers & Marx (1996) Backend (GCV Grid Search)
-------------------------------------------------

The Eilers-Marx engine uses B-splines and GCV grid search over candidate lambda and spline count grids:

.. code-block:: python

   from magli.eilers import LinGAM, GAMCore

   model = LinGAM(n_splines=12)
   model.gridsearch(x, y)          # Fast QR+Cholesky GCV evaluation
   model.plot_decomposition(x, y)  # Visualise basis decomposition

Shape constraints:

.. code-block:: python

   model = LinGAM(n_splines=12, constraint='mono_inc')
   model.fit(x, y)

Observation weights (precision weights or down-weighted outliers, supported by both backends):

.. code-block:: python

   model = LinGAM(n_splines=12)
   model.fit(x, y, weights=w)


3. Logistic GAM (Binary 0/1, Logit Link)
----------------------------------------

Both backends support ``family='binomial'`` (default ``link='logit'``) via
``LogisticGAM``, ``LinGAM(..., family='binomial')``, and
``GAMCore(..., family='binomial')``:

.. code-block:: python

   import numpy as np
   from scipy.special import expit
   import magli.eilers
   import magli.wood

   rng = np.random.default_rng(42)
   x = np.linspace(0.0, 1.0, 200)
   y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)

   # Eilers & Marx: gridsearch selects smoothing parameter by UBRE
   eilers_model = magli.eilers.LogisticGAM(n_splines=10).gridsearch(x, y)
   probs = eilers_model.predict(x)          # probabilities in (0, 1)
   log_odds = eilers_model.predict(x, type="link")
   print(eilers_model.summary())

   # Wood: Laplace REML by default (also method='ML' or 'GCV.Cp')
   wood_model = magli.wood.GAMCore("s(0)", family="binomial").fit(x, y)
   probs_wood = wood_model.predict(x)
   print(wood_model.summary())

``predict(x)`` returns probabilities in ``(0, 1)`` (unlike
``pygam.LogisticGAM.predict``, which returns class labels).  Use
``type='link'`` for log-odds.  ``confidence_intervals()`` are computed on the
link scale and mapped through ``link_inv``; ``prediction_intervals()`` raises
``NotImplementedError`` for non-Gaussian families.


4. Poisson GAM (Counts, Log Link & Exposure Offset)
---------------------------------------------------

Both backends support ``family='poisson'`` (default ``link='log'``) via
``PoissonGAM``, ``LinGAM(..., family='poisson')``, and
``GAMCore(..., family='poisson')``:

.. code-block:: python

   import numpy as np
   import magli.eilers
   import magli.wood

   rng = np.random.default_rng(42)
   x = np.linspace(0.0, 1.0, 160)
   log_exposure = np.log(rng.uniform(0.5, 3.0, len(x)))
   y = rng.poisson(np.exp(0.5 + np.sin(2.0 * np.pi * x) + log_exposure)).astype(float)
   X = np.column_stack([x, log_exposure])

   # Eilers & Marx: UBRE gridsearch with log-exposure offset
   eilers_pois = magli.eilers.GAMCore(
       "s(0, n_splines=10) + offset(1)", family="poisson"
   ).gridsearch(X, y)
   rates = eilers_pois.predict(X)

   # Wood: Laplace REML by default (also method='ML' or 'GCV.Cp')
   wood_pois = magli.wood.GAMCore("s(0) + offset(1)", family="poisson").fit(X, y)
   print(wood_pois.summary())


5. Gamma GAM (Positive Skewed Responses, Default Log Link)
----------------------------------------------------------

Both backends also support ``family='gamma'`` (default ``link='log'``),
``family='inverse_gaussian'`` (alias ``'inv_gauss'``, default
``link='inv_squared'`` / ``'1/mu^2'``), ``family='quasibinomial'`` (1D or
2-column), and ``family='quasipoisson'``, plus ``GammaGAM`` and ``InvGaussGAM``
wrappers:

.. code-block:: python

   import numpy as np
   import magli.eilers
   import magli.wood

   rng = np.random.default_rng(42)
   x = np.linspace(0.0, 1.0, 160)
   y = rng.gamma(shape=5.0, scale=np.exp(1.0 + 0.6 * np.sin(2.0 * np.pi * x)) / 5.0)

   # Eilers & Marx: GCV gridsearch
   eilers_gam = magli.eilers.GammaGAM(n_splines=10).gridsearch(x, y)

   # Wood: Laplace REML with joint (rho, log phi) outer inference
   wood_gam = magli.wood.GammaGAM(k=10, bs="cr").fit(x, y)
   print(wood_gam.summary())


Formula syntax
--------------

Terms are separated by ``+``. Each term has the form ``type(features, options)``, where
features are either 0-indexed column numbers (for NumPy arrays) or column names (for
pandas DataFrames or any table-like object exposing ``.columns``; do not mix integers
and names in the same formula). Quote names containing spaces, e.g.
``"s('gross margin', by=exposure) + f(region) + offset(exp)"``. Both backends accept
the Wood names (``k``, ``sp``) and the Eilers names (``n_splines``, ``lam``) as aliases.

scikit-learn compatibility
--------------------------

``LinGAM`` and ``GAMCore`` on both backends support ``get_params()``, ``set_params()``,
``score()`` (weighted :math:`R^2`), ``sample_weight=``, and lazy ``__sklearn_tags__()``
with zero extra required dependencies, so they work directly with ``clone()``,
``Pipeline``, ``cross_val_score()``, and ``GridSearchCV``::

   from sklearn.model_selection import GridSearchCV
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import StandardScaler
   from magli.wood import LinGAM

   pipe = Pipeline([("scale", StandardScaler()), ("gam", LinGAM(k=10))])
   pipe.fit(X, y, gam__sample_weight=w)
   gs = GridSearchCV(LinGAM(), {"k": [6, 10], "method": ["REML", "GCV"]}, cv=5)
   gs.fit(X, y)

``s(i, ...)``: univariate smooth
   * ``k`` / ``n_splines`` (default 10): basis dimension (max flexibility).
   * ``sp`` / ``lam``: fixed smoothing parameter; omit to estimate it (REML/GCV), or set ``0`` for an unpenalized smooth (equivalent to ``fx=TRUE`` in R's ``mgcv``).
   * ``bs`` (wood only, default ``'tp'``): ``tp``, ``ts``, ``cr``, ``cs``, ``cc``, ``ps``, ``cp``, ``bs``, ``re`` (random effects), ``fs`` (random factor-smooth interaction ``s(x, g, bs='fs', xt='cr')``).
   * ``xt`` (wood ``bs='fs'`` only, default ``'tp'``): marginal basis name (or dict with ``'bs'``) for random factor-smooth interactions.
   * ``m`` (wood only, ``ps``/``cp``/``bs`` bases): basis and penalty order, as in mgcv.
   * ``knots`` (wood only): user-supplied knot locations.
   * ``by`` (wood only): continuous varying-coefficient multiplier or categorical/string/bool factor column (expands into one level smooth per category, labelled ``s(x):g<level>``; wrap integer-coded categories as ``by=f(g)`` or pass ``by_factor=True``). Unseen factor levels contribute ``0`` at prediction time.
   * ``by_factor`` (wood only, optional bool): explicitly force factor-``by`` (``True``) or continuous numeric ``by`` (``False``) when auto-detection is ambiguous.
   * ``constraint`` (eilers only): ``mono_inc``, ``mono_dec``, ``convex``, ``concave``, ``periodic``. The wood backend supports ``periodic`` only (fitted with a cyclic ``cc``/``cp`` basis).
   * ``spline_order`` (eilers only, default 3): B-spline degree.

``te(i, j, ...)``: full tensor product (main effects **and** interaction)
   * ``k`` / ``n_splines`` (default 5): one int for all margins, or a list ``[5, 8]``.
   * ``bs`` (wood only): one string or a list, one per margin.
   * ``sp`` / ``lam``: fixed smoothing parameter(s), one per margin.
   * ``m`` (wood only): penalty/basis order or list of orders per margin.
   * ``knots`` (wood only): user-supplied knots per margin.
   * ``by`` (wood only): varying-coefficient covariate column.
   * ``te`` includes main effects and interaction. Adding ``s(i)``/``s(j)`` alongside ``te(i,j)`` is handled by mgcv-style identifiability constraints; use ``ti`` when you want only the interaction.

``ti(i, j, ...)``: pure tensor interaction (wood backend only)
   Same options as ``te``. Each margin is centred (sum-to-zero) before the product, so
   the term contains only the interaction, ``(k_i - 1) * (k_j - 1)`` coefficients, like
   mgcv's ``ti``. Use it with the main effects:
   ``s(0) + s(1) + ti(0, 1)``, which gives an ANOVA-style decomposition.

``f(i, coding='dummy' | 'one-hot')``: categorical factor
   ``dummy`` (wood default) drops the first level; ``one-hot`` (eilers default) keeps all
   levels and is ridge-penalised. With Wood ``fit_intercept=False``, the first dummy-coded
   factor uses all levels (like mgcv's ``0 + g``).

``l(i)``: linear term
   Unpenalised by default; ``lam`` adds a ridge penalty (eilers backend).

``offset(i)``: additive offset
   Adds numeric column ``i`` directly to the linear predictor with no
   coefficients or penalty.  An explicit ``offset=`` vector may also be passed
   to ``fit()``, ``gridsearch()``, ``predict()``, ``fitted()``,
   ``confidence_intervals()``, ``prediction_intervals()``, ``check()``, and
   ``plot_diagnostics()``; if both are given, they are summed.

Model-level options in ``GAMCore`` and ``LinGAM`` (both backends):
   * ``family='gaussian' | 'binomial' | 'poisson' | 'gamma' | 'inverse_gaussian' | 'inv_gauss' | 'quasibinomial' | 'quasipoisson'`` (default ``'gaussian'``): response distribution (including 2-column ``(successes, failures)`` for binomial and quasibinomial). Other families raise ``ValueError``.
   * ``link=None``: link function (``gaussian``: ``'identity'``, ``'log'``, ``'inverse'``; ``binomial``/``quasibinomial``: ``'logit'``, ``'probit'``, ``'cloglog'``; ``poisson``/``quasipoisson``: ``'log'``, ``'sqrt'``, ``'identity'``; ``gamma``: ``'log'``, ``'inverse'``, ``'identity'``; ``inverse_gaussian``: ``'inv_squared'``/``'1/mu^2'``, ``'log'``, ``'inverse'``, ``'identity'``; unsupported links raise ``ValueError``).

Model-level options in ``GAMCore`` (wood backend):
   * ``method='REML' | 'ML' | 'GCV.Cp' | 'GCV'``: smoothing selection criterion (default ``'REML'``; Laplace ``REML``/``ML`` for binomial currently uses ``gamma=1.0``).
   * ``scale=<float>``: optional known positive residual variance. Switches ``GCV.Cp`` to ``UBRE``, fixes the variance in ``REML``/``ML`` (and removes the log-scale block from ``sp_vcov()``), switches summary tables to ``z``/``Chi.sq`` inference, and omits the ``+1`` scale parameter from AIC/BIC.
   * ``select=True``: adds mgcv-style null-space shrinkage penalties (``H = U0 U0^T``) to smooth terms so unneeded terms can shrink toward zero; it does not substitute shrinkage bases. Fixed positive scalar ``sp`` with ``select=True`` raises; use per-penalty vectors (length 2 for ``s``, ``d+1`` for ``te``/``ti``) or ``sp=0``/``fx=True``.
   * ``predict(X, type='terms', se_fit=True)``: returns per-term component fits (and standard errors as the second tuple element) ordered like mgcv (parametric terms first, then smooths). The returned arrays carry ``.names``, ``.columns``, and ``.constant``; ``coef_`` remains in formula-term order with the intercept last.
   * ``LinGAM`` (both backends) is univariate and accepts ``fit_intercept=True/False``; with Wood ``fit_intercept=False`` the smooth remains sum-to-zero constrained.

Unknown options raise ``ValueError`` in both backends.

Partial dependence, Decomposition & Diagnostics
-----------------------------------------------

Inspect the additive contribution of individual terms and validate model residuals:

.. code-block:: python

   pdep_0 = gam.partial_dependence(0, X)  # Component effect of term 0
   pdep_1 = gam.partial_dependence(1, X)  # Component effect of term 1

   # Multi-panel additive decomposition (one panel per term)
   fig, axes = gam.plot_decomposition(X, y)

   # 4-panel residual and fit diagnostics
   fig_diag, axes_diag = gam.plot_diagnostics(X, y)

.. figure:: _static/images/gamcore_decomposition.png
   :alt: GAMCore multi-panel decomposition plot
   :align: center
   :width: 100%

   Multi-term ``GAMCore.plot_decomposition`` output showing overall fit (top) and isolated partial
   dependence panels for ``s()``, ``te()``, ``f()``, and ``l()`` terms.

