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


Explicit Engine Modules
-----------------------

magli provides two backends via the unified :class:`GAM` (alias :class:`LinGAM`) and :class:`GAMCore` classes:

* :mod:`magli.wood`: Simon Wood's GAM algorithm with continuous REML or GCV optimization, multiple basis families, and Wood 2013 summary tables.
* :mod:`magli.eilers`: B-spline basis with discrete GCV grid search and soft shape constraints (Eilers & Marx 1996).


1. Wood (2011) Backend (Automatic REML)
---------------------------------------

In the Wood engine, smoothing parameters are estimated automatically during fit via REML
(Restricted Maximum Likelihood) or GCV, so no discrete grid search is necessary.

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


Formula syntax
--------------

Terms are separated by ``+``. Each term has the form ``type(features, options)``, where
features are 0-indexed column numbers. Both backends accept the Wood names (``k``, ``sp``) and
the Eilers names (``n_splines``, ``lam``) as aliases.

``s(i, ...)``: univariate smooth
   * ``k`` / ``n_splines`` (default 10): basis dimension (max flexibility).
   * ``sp`` / ``lam``: fixed smoothing parameter; omit to estimate it (REML/GCV), or set ``0`` for an unpenalized smooth (equivalent to ``fx=TRUE`` in R's ``mgcv``).
   * ``bs`` (wood only, default ``'tp'``): ``tp``, ``ts``, ``cr``, ``cs``, ``cc``, ``ps``, ``cp``, ``bs``, ``re`` (random effects).
   * ``m`` (wood only, ``ps``/``cp``/``bs`` bases): basis and penalty order, as in mgcv.
   * ``knots`` (wood only): user-supplied knot locations.
   * ``by`` (wood only): 0-indexed column index of a continuous varying-coefficient multiplier.
   * ``constraint`` (eilers only): ``mono_inc``, ``mono_dec``, ``convex``, ``concave``, ``periodic``. The wood backend supports ``periodic`` only (fitted with a cyclic ``cc``/``cp`` basis).
   * ``spline_order`` (eilers only, default 3): B-spline degree.

``te(i, j, ...)``: full tensor product (main effects **and** interaction)
   * ``k`` / ``n_splines`` (default 5): one int for all margins, or a list ``[5, 8]``.
   * ``bs`` (wood only): one string or a list, one per margin.
   * ``sp`` / ``lam``: fixed smoothing parameter(s), one per margin.
   * ``m`` (wood only): penalty/basis order or list of orders per margin.
   * ``knots`` (wood only): user-supplied knots per margin.
   * ``by`` (wood only): varying-coefficient covariate column.
   * Use ``te`` *instead of* ``s(i) + s(j)``. Combining them is collinear.

``ti(i, j, ...)``: pure tensor interaction (wood backend only)
   Same options as ``te``. Each margin is centred (sum-to-zero) before the product, so
   the term contains only the interaction, ``(k_i - 1) * (k_j - 1)`` coefficients, like
   mgcv's ``ti``. Use it with the main effects:
   ``s(0) + s(1) + ti(0, 1)``, which gives an ANOVA-style decomposition.

``f(i, coding='dummy' | 'one-hot')``: categorical factor
   ``dummy`` (wood default) drops the first level; ``one-hot`` (eilers default) keeps all
   levels and is ridge-penalised.

``l(i)``: linear term
   Unpenalised by default; ``lam`` adds a ridge penalty (eilers backend).

Model-level options in ``GAMCore`` (wood backend):
   * ``select=True``: automatically substitutes shrinkage bases (``'ts'``, ``'cs'``) to penalize null spaces and shrink unneeded smooth terms to zero.
   * ``predict(X, type='terms', se_fit=True)``: returns component fits and standard errors per term matching mgcv.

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

