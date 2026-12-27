# magli: Generalized Additive Models (GAMs) in Python

**magli (Modelo Aditivo Generalizado Lineal)**: Modern Pythonic Generalized Additive Models (GAMs) based on classical statistical literature. Choose your engine explicitly via `magli.wood` (Simon Wood's `mgcv` splines + REML/GCV) or `magli.eilers` (Eilers & Marx P-splines + shape constraints), each providing single-term (`LinGAM` / `GAM`) and multi-term formula (`GAMCore`) models.

> **Scope:** magli fits **Gaussian** (`identity`, `log`, `inverse`), **binomial** (`logit`, `probit`, `cloglog`; binary `0/1` or 2-column `(successes, failures)`), **Poisson** (`log`, `sqrt`, `identity`), **Gamma** (`log`, `inverse`, `identity`), **Inverse Gaussian** (`inv_squared` / `1/mu^2`, `log`, `inverse`, `identity`), **quasibinomial** (`logit`, `probit`, `cloglog`; 1D or 2-column), and **quasipoisson** (`log`, `sqrt`, `identity`) models with observation weights, additive offsets (`offset(j)` / `offset=`), `REML`/`ML`/`P-REML`/`P-ML`/`GCV.Cp` (and known-`scale` `UBRE`), `gamma != 1.0` in non-Gaussian Wood Laplace `REML`/`ML`, `predict_proba()` for binomial/quasibinomial, Wood factor `by` smooths (`s`/`te`/`ti(..., by=g)` and `by=f(g)`), Wood random factor-smooth interactions (`s(x, g, bs="fs")`), Wood multivariate isotropic thin-plate smooths (`s(x1, x2, ..., bs="tp"|"ts")`), posterior simulation (`posterior_samples()`, `simultaneous_intervals()`, `simulate()`), smooth/parametric/tensor/factor terms, and Eilers shape constraints. Non-Gaussian families/links outside these, `GACV.Cp`/`NCV`, `t2()`, and `bam`/`gamm` workflows are not implemented.
>
> **Full documentation:** [https://dacts23.github.io/magli/](https://dacts23.github.io/magli/)

---

## Backend Guides

### `magli.wood`

Wood's engine provides thin plate, cubic, cyclic, P-spline, B-spline, and random-effect bases; automatic REML/GCV smoothing optimization; and summary tables with approximate F-tests and p-values. Follow the [interactive Wood guide](https://dacts23.github.io/magli/dashboard/#/wood/workflow) or read the [Wood mathematical chapter](https://dacts23.github.io/magli/math/wood.html).

### `magli.eilers`

The Eilers & Marx engine provides uniform B-splines, difference penalties, GCV grid search, observation weights, and soft monotonicity, convexity, concavity, and periodic constraints. Follow the [interactive Eilers & Marx guide](https://dacts23.github.io/magli/dashboard/#/eilers/workflow) or read the [Eilers & Marx mathematical chapter](https://dacts23.github.io/magli/math/eilers.html).

---

## Why magli?

* **R's `mgcv` parity for Gaussian, binomial, Poisson, Gamma, Inverse Gaussian, quasibinomial, and quasipoisson GAMs in pure Python**: `magli` implements Simon Wood's continuous REML/GCV smoothing parameter selection (including Laplace `REML`/`ML` with signed Newton Hessians and joint outer `(rho, log phi)` inference), Wood 2013 approximate F/chi-square tests and p-values, thin plate splines, and cyclic cubic bases without requiring an R runtime or rpy2. Intentional differences are documented below.
* **Shape constraints**: Soft shape constraints (monotonic increasing, monotonic decreasing, convex, concave) via the Eilers-Marx B-spline engine.
* **Fast and numerically stable**: SVD data augmentation and cached QR with Cholesky factorization avoid squaring condition numbers.
* **Interpretable machine learning**: Every term produces clean component decomposition plots and Bayesian confidence intervals.

---

## Features

- **Dual backend engines**: choose between `wood` (Wood 2011) and `eilers` (Eilers & Marx 1996)
- **Automatic hyperparameter tuning**: continuous `REML`/`ML`/`P-REML`/`P-ML`/`GCV.Cp` (and known-`scale` `UBRE`) optimization or cached QR+Cholesky GCV grid search
- **Rich basis suite**: thin plate splines, cubic regression splines, cyclic cubic splines, P-splines, B-splines, random effects
- **Tensor-product interactions**: multidimensional smooths (`te`, `ti`) with Kronecker sum penalties
- **Shape constraints**: monotonic increasing/decreasing, convex, concave, and periodic
- **Observation weights and offsets**: prior weights (`weights=...`) and additive offsets (`offset(col)` / `offset=...`) in `fit()`, `gridsearch()`, and prediction
- **Uncertainty quantification, accessors, and diagnostics**: Bayesian/frequentist/unconditional (`Vc`) covariance, confidence/prediction intervals, `fitted()`, `residuals()`, `vcov()`, `model_matrix()`, `influence()`, `cooks_distance()`, `concurvity()`, `sp_vcov()`, `check()`, and `anova()`
- **Summary tables**: parametric coefficients, EDF, approximate F/chi-square tests, and p-values (Wood 2013)

---

## Installation

```bash
pip install magli
pip install magli[plot]  # optional: includes matplotlib for plotting helpers
```

Or install from source for development:

```bash
git clone https://github.com/dacts23/magli.git
cd magli
pip install -e .
```

---

## Quick Start

### 1. Wood (2011) Engine (Automatic REML Smoothing)

In the Wood engine, smoothing parameters are estimated continuously during fit via REML (no manual grid search required):

```python
import numpy as np
from magli.wood import GAM, GAMCore

np.random.seed(42)
x = np.linspace(0, 1, 200)
y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.2, len(x))

# Single-term model with cubic regression splines
model = GAM(k=10, bs="cr")
model.fit(x, y)

print(model.summary())
y_pred = model.predict(x)
ci = model.confidence_intervals(x, width=0.95)
```

Multi-term formula with tensor-product interactions and linear terms:

```python
# Multi-term dataset: 2 interactive variables + 1 linear variable
X = np.random.uniform(0, 10, (200, 3))
y_multi = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 1.2 * X[:, 2] + np.random.normal(0, 0.2, 200)

gam = GAMCore("te(0, 1, bs='cr', k=4) + l(2)")
gam.fit(X, y_multi)
print(gam.summary())
```

### 2. Eilers & Marx (1996) Engine (B-Splines & Constraints)

The Eilers-Marx engine provides discrete GCV grid searches and shape constraints:

```python
import numpy as np
from magli.eilers import GAM

# Reusing synthetic data x, y or generating new series
x = np.linspace(0, 1, 200)
y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.2, len(x))

# Fast B-spline grid search over candidate lambda and spline counts
model = GAM()
model.gridsearch(x, y)

y_pred = model.predict(x)
ci = model.confidence_intervals(x, width=0.95)
model.plot_decomposition(x, y)
```

Enforcing soft shape constraints (e.g. monotonic increasing dose-response):

```python
# Enforce monotonic increasing trend
mono_model = GAM(n_splines=12, constraint="mono_inc")
mono_model.fit(x, y)
```

Fitting with observation weights (e.g. inverse variance or down-weighted outliers):

```python
# Weighted penalized least-squares
weighted_model = GAM(n_splines=12)
weighted_model.fit(x, y, weights=w)
```

### 3. Logistic GAM (Binary 0/1 Response, Logit Link)

Both backends support `family="binomial"` (default `link="logit"`) via `LogisticGAM`, `LinGAM(..., family="binomial")`, and `GAMCore(..., family="binomial")`:

```python
import numpy as np
from scipy.special import expit
import magli.eilers
import magli.wood

rng = np.random.default_rng(42)
x = np.linspace(0.0, 1.0, 200)
y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)

# Eilers & Marx: gridsearch selects smoothing parameter by UBRE
eilers_model = magli.eilers.LogisticGAM(n_splines=10).gridsearch(x, y)
probs = eilers_model.predict(x)          # probabilities in (0, 1), not class labels
log_odds = eilers_model.predict(x, type="link")
print(eilers_model.summary())

# Wood: Laplace REML by default (also method="ML" or "GCV.Cp")
wood_model = magli.wood.GAMCore("s(0)", family="binomial").fit(x, y)
probs_wood = wood_model.predict(x)
print(wood_model.summary())
```

### 4. Poisson GAM (Count Response, Log Link & Exposure Offset)

Both backends also support `family="poisson"` (default `link="log"`) via `PoissonGAM`, `LinGAM(..., family="poisson")`, and `GAMCore(..., family="poisson")`:

```python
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
rates = eilers_pois.predict(X)  # expected counts (exposure * rate)

# Wood: Laplace REML by default (also method="ML" or "GCV.Cp")
wood_pois = magli.wood.GAMCore(
    "s(0) + offset(1)", family="poisson"
).fit(X, y)
print(wood_pois.summary())
```

### 5. Gamma GAM (Positive Skewed Response, Default Log Link)

Both backends also support `family="gamma"` (default `link="log"`, plus `"inverse"` and `"identity"`), `family="inverse_gaussian"` / `"inv_gauss"` (default `link="inv_squared"` / `"1/mu^2"`, plus `"log"`, `"inverse"`, `"identity"`), `family="quasibinomial"`, and `family="quasipoisson"`, with `GammaGAM` and `InvGaussGAM` convenience wrappers:

```python
import numpy as np
import magli.eilers
import magli.wood

rng = np.random.default_rng(42)
x = np.linspace(0.0, 1.0, 160)
y = rng.gamma(shape=5.0, scale=np.exp(1.0 + 0.6 * np.sin(2.0 * np.pi * x)) / 5.0)

# Eilers & Marx: GCV gridsearch on positive skewed data
eilers_gam = magli.eilers.GammaGAM(n_splines=10).gridsearch(x, y)

# Wood: Laplace REML with joint (rho, log phi) outer inference and Fletcher dispersion
wood_gam = magli.wood.GammaGAM(k=10, bs="cr").fit(x, y)
print(wood_gam.summary())
```

---

## Formula Syntax

`GAMCore` uses an intuitive additive formula specification:

| Term Syntax | Meaning | Example |
| :--- | :--- | :--- |
| `s(col, ...)` | Univariate smooth spline (or factor-smooth `bs='fs'`) | `s(0, k=10, bs='cr')`, `s(0, by=g)`, or `s(x, g, bs='fs')` |
| `te(c1, c2, ...)` | Full tensor product (main effects + interaction) | `te(0, 1, k=5, bs='cr')` |
| `ti(c1, c2, ...)` | Pure interaction only, for use with `s()` main effects | `s(0) + s(1) + ti(0, 1)` |
| `f(col, ...)` | Categorical factor | `f(2, coding='dummy')` or `f(2, coding='one-hot')` |
| `l(col, ...)` | Parametric linear effect | `l(3)` |
| `offset(col)` | Fixed additive linear-predictor offset | `offset(4)` |

*Options: `k`/`n_splines` (basis size), `sp`/`lam` (fixed smoothing), `fx` (wood fixed unpenalized smooth, equivalent to `sp=0`), `bs` (wood basis type), `m` (wood, `ps`/`cp`/`bs` bases), `by` (wood), `constraint` (eilers only; wood: `periodic`), `coding` (f only). `GAMCore(..., select=True)` adds Wood null-space shrinkage penalties (`H = U0 U0^T`); it does not switch basis types. See the [Quick Start](https://dacts23.github.io/magli/quickstart.html) for the full list.*

*Note: Predictor variables can be 0-indexed column numbers (for NumPy arrays) or column names (for pandas DataFrames or any table-like object exposing `.columns`), e.g. `"s(age) + f(region) + l(income) + offset(exposure)"` or `"s('gross margin', by=exposure)"`. All four model classes (`LinGAM`/`GAM` and `GAMCore` on both backends) also implement `get_params()`, `set_params()`, `score()`, `sample_weight=`, and lazy `__sklearn_tags__()` for `scikit-learn` `clone()`, `Pipeline`, `cross_val_score()`, and `GridSearchCV` without requiring `pandas` or `scikit-learn` as dependencies.*

---

## Scope and Intentional Differences from R `mgcv` and `pygam`

magli targets Gaussian identity-link, binomial logit-link, and Poisson log-link GAMs and documents deliberate divergences where R `mgcv` or `pygam` behavior differs, is unstable, or is outside the current scope:

- **Default method:** magli defaults to `REML`; R `mgcv::gam` defaults to `GCV.Cp`. Accepted case-insensitive values are `REML`, `ML`, `P-REML`, `P-ML`, `GCV.Cp`, and the `GCV` alias (normalized to `GCV.CP`). Supplying a known positive residual variance `scale=` (or using a known-scale family like `binomial`/`poisson`) converts `P-REML`/`P-ML` to `REML`/`ML` (matching `mgcv`) and switches `GCV.Cp` to `UBRE`, using normal/chi-square summary inference and omitting the `+1` scale parameter from AIC/BIC. `P-REML`/`P-ML` use Pearson scale `phi = P / (n_obs - M_p)`, ignore `gamma != 1.0`, report `summary_dict()["method"]` without a leading `-`, and return `(n_free_sp, n_free_sp)` `sp_vcov()` (or `None` when all `sp` are fixed). `GACV.Cp`/`NCV`/`FREML` raise clear `ValueError` errors.
- **Non-Gaussian scope:** `gaussian` (`identity`, `log`, `inverse`), `binomial` (`logit`, `probit`, `cloglog`, binary `0/1` or 2-column `(successes, failures)`), `poisson` (`log`, `sqrt`, `identity`), `gamma` (`log` default, `inverse`, `identity`), `inverse_gaussian` / `inv_gauss` (`inv_squared` / `1/mu^2` default, `log`, `inverse`, `identity`), `quasibinomial` (`logit`, `probit`, `cloglog`, 1D or 2-column), and `quasipoisson` (`log`, `sqrt`, `identity`) are implemented with optional prior weights and offsets. `Gamma` defaults to `"log"` (matching `pygam`; use `link="inverse"` for `mgcv`'s canonical default) while `InverseGaussian` defaults to `"inv_squared"` (matching `mgcv`; use `link="log"` for `pygam`'s default). `magli.eilers` reports unscaled deviance and true-dispersion `logLik`/`AIC` (rather than `pygam`'s `sqrt(phi)` scaling). Quasi families return `NaN` for `loglikelihood()`, `aic()`, and `bic()`. Non-Gaussian Wood `method="REML"`/`"ML"` supports `gamma != 1.0` matching `mgcv 1.9.4` (including profiled `phi` and outer `(rho, log phi)` Hessian/`Vc`/`edf2`/`sp_vcov`). Working residuals use the exact `(y - mu) / dmu_deta(eta)` definition (matching R `stats::glm`, whereas R `mgcv::gam.fit3` retains a stale-iterate factor in `obj$residuals`).
- **Binomial `predict()` / `predict_proba()` and intervals:** `predict(x)` / `predict(x, type="response")` returns probabilities in `(0, 1)`, unlike `pygam.LogisticGAM.predict()` which returns class labels (use `type="link"` for log-odds). `predict_proba(x)` returns `(n_samples, 2)` `[1 - p, p]` probabilities for `binomial` and `quasibinomial` models across both backends (and raises `ValueError` for other families). Non-Gaussian `prediction_intervals()` raises `NotImplementedError`; `confidence_intervals()` are computed on the link scale and mapped through `link_inv`.
- **Binomial UBRE shift and denominator:** Eilers/Wood UBRE matches `mgcv` (`dev / n_obs - scale + 2 * gamma * edf * scale / n_obs`), which differs from `pygam`'s UBRE by a constant `+scale` shift. When `weights=0` rows exist, magli uses positive-weight count `n_obs` in the UBRE denominator instead of `mgcv`'s total row count `n`; the smoothing optimum (`sp`/`coef`/`fitted`/`deviance`/`edf`) is identical.
- **Fractional binomial weights:** magli computes exact unrounded Bernoulli log-likelihood and deviance, whereas R `glm(..., family=binomial())` rounds fractional weights inside `dbinom`.
- **Binomial separation policy:** Both backends use step-halving and cap `|eta| <= 50` rather than returning `NaN` coefficients or hanging. On stall or `max_iter` exhaustion, both `magli.wood` and `magli.eilers` emit a `RuntimeWarning`; `magli.wood` also sets `statistics_['optimizer']['success'] = False`, while `magli.eilers` does not record `success` in `statistics_`.
- **Offsets:** Both formula `offset(col)` and explicit `offset=` arguments are supported on the linear-predictor scale (and sum if both are given). Formula `offset(col)` is evaluated automatically during response/link prediction, while an explicit `offset=` supplied at fit time is not stored into `predict()` unless passed again (matching `mgcv`). Offsets are excluded from `type='terms'`/`'iterms'`/`'lpmatrix'`. For no-intercept models with offsets, magli uses the centered working response `y - offset` in `null_deviance` rather than `mgcv`'s REML quirk of dropping the offset.
- **Zero weights:** Wood keeps all-row basis/knots/summary `n` and REML residual df like `mgcv`, but keeps `logLik`/AIC finite by omitting zero-weight rows from the log-weight sum (R `mgcv` returns `-Inf`/`Inf`); Eilers uses active-row semantics.
- **No-intercept models:** With `fit_intercept=False`, Wood smooths remain sum-to-zero constrained (matching `mgcv`'s `-1`/`0+` formulas), and the first dummy factor uses all levels; smooth-only no-intercept models therefore cannot fit a nonzero mean.
- **`cs` shrinkage:** magli uses a deterministic canonical (constant, centered-linear) null-space orientation, whereas `mgcv` uses LAPACK eigenvectors; penalty eigenvalues match, but fits can differ by that rotation. Similarly, `s(x, g, bs='fs', xt='tp')` inherits minor 2D null-space basis-orientation differences from the underlying `tp` basis (`xt='cr'`, `'ps'`, and `'cc'` match `mgcv` closely).
- **Factor `by` and `bs='fs'`:** Wood auto-detects categorical/string/bool `by` columns as factor `by` (use `by=f(g)` or `by_factor=True` for integer-coded categories; `by_factor=False` forces continuous numeric `by`). Factor-`by` terms expand into one smooth per level (`s(x):g<level>`, `te(x1,x2):g<level>`, `ti(x1,x2):g<level>`) with global sum-to-zero constraint absorption before masking, matching `mgcv::smoothCon`. Random factor-smooth `s(x, g, bs='fs', xt='cr')` uses an uncentered Khatri-Rao basis with shared wiggliness and null-space random intercept/slope penalties and Wood (2013) `reTest` p-values. Unseen factor levels predict `0` contribution cleanly.
- **`tp` > 2000 unique x:** magli places 2000 deterministic quantile knots; `mgcv` draws a seeded random 2000-subset of unique values. Fits remain close in practice.
- **`sp=0` / `fx=True`:** magli treats both as fully unpenalized (`fx=TRUE` semantics). Literal `mgcv` `sp=0` uses a tiny-penalty optimization artifact with a different REML score.
- **Optimizer:** magli uses L-BFGS-B with analytic gradients, multistart, and dynamic rho bounds; flat/multimodal smoothing-parameter surfaces can yield different exact `sp` than `mgcv`'s Newton optimizer. Convergence diagnostics are retained in `statistics_['optimizer']`.
- **Near-collinearity / rank deficiency:** magli keeps finite fits/SEs using a stable min-norm/eigen cutoff and emits diagnostics/warnings rather than copying `mgcv`'s unstable score/SE behavior.
- **Small-tail p-values:** magli uses accurate Imhof inversion (with Liu fallback) rather than `mgcv` Davies default `tol=2e-5`, which can truncate small tails; it matches tight-tolerance R where stable.
- **Zero-residual `check()`:** numerically zero residuals return NaN k-index/p-values by design instead of `mgcv`'s roundoff-driven values.

---

## Documentation

Full documentation, mathematical foundations, and end-to-end tutorials are available at:

### [→ https://dacts23.github.io/magli/](https://dacts23.github.io/magli/)

- **[Interactive Learning Dashboard](https://dacts23.github.io/magli/dashboard/)**: beginner-friendly visual guides to regression, linear algebra, and each backend's fitting workflow
- **[Quick Start](https://dacts23.github.io/magli/quickstart.html)**: installation and basic workflows
- **[Mathematical Foundations](https://dacts23.github.io/magli/math.html)**: theory behind both engines:
  - *Part I:* [Shared Foundations & Additive Decomposition](https://dacts23.github.io/magli/math/foundations.html)
  - *Part II:* [Eilers & Marx B-Splines, Penalties, & SVD Solver](https://dacts23.github.io/magli/math/eilers.html)
  - *Part III:* [Wood Basis Suite, Identifiability, & REML Optimization](https://dacts23.github.io/magli/math/wood.html)
- **[Shape Constraints](https://dacts23.github.io/magli/constraints.html)**: monotonic, convex, concave, and periodic splines
- **[Smoothing Optimization](https://dacts23.github.io/magli/gridsearch.html)**: continuous REML and discrete GCV grid search
- **[Examples & Case Studies](https://dacts23.github.io/magli/examples.html)**: worked examples across diverse problems
- **[API Reference](https://dacts23.github.io/magli/api.html)**: full class and method documentation
- **[Changelog](https://dacts23.github.io/magli/changelog.html)**: release history and version notes

---

## Interactive Tutorials & Demo Scripts

Step through the interactive Jupyter notebooks in [`examples/`](examples):

| Notebook | What it covers |
| :--- | :--- |
| [`gam_tutorial.ipynb`](examples/gam_tutorial.ipynb) | Hands-on GAM tour exploring underfitting vs. overfitting, EDF interpretation, 2-D tensor interactions, and shape constraints |
| [`wood_backend_math_tutorial.ipynb`](examples/wood_backend_math_tutorial.ipynb) | The Wood backend from the inside, covering the basis zoo, `S.scale` and sum-to-zero absorption, continuous REML/GCV optimisation, Wood (2013) approximate F-tests, and an end-to-end workflow |
| [`eilers_backend_math_tutorial.ipynb`](examples/eilers_backend_math_tutorial.ipynb) | The Eilers-Marx backend from the inside, covering De Boor B-splines, difference penalties, the SVD data-augmentation solver, GCV grid search, shape constraints, and an end-to-end workflow |

Every formula in the two backend notebooks is followed by code that asserts it
numerically, and each closes with a pass/fail audit of its identities.
(Running notebooks requires the Jupyter stack via `pip install -e .[notebooks]`.)

Or run any of the self-contained demo scripts:

```bash
python examples/01_basic_lingam.py
python examples/10_engineering_case_study.py
python examples/11_wood_backend.py
python examples/12_concrete_demo.py
python examples/13_eilers_vs_wood_comparison.py
python examples/14_wood_basis_decomposition_plots.py
python examples/15_eilers_basis_decomposition_plots.py
```

---

## License

GNU General Public License v3.0 (GPL-3.0-or-later) © 2026 David Ávila Cortés.
See [LICENSE](LICENSE) for full terms and third-party attributions (Simon N. Wood / `mgcv` and Daniel Serven / `pygam`).
