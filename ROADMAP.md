# Roadmap: Non-Gaussian Exponential-Family GAMs (`magli` ↔ `mgcv` & `pygam` Parity)

This roadmap extends both `magli.wood` (targeting R `mgcv` parity) and `magli.eilers` (targeting `pygam` parity) from Gaussian identity-link to **core exponential families**: `Gaussian`, `Binomial`, `Poisson`, `Gamma`, `InverseGaussian`, plus `QuasiBinomial` and `QuasiPoisson` (~95–96% of real-world GAM usage).

> **Status (`v2.11.0` on `main`):**
> - **Done (`v2.5.0`):** Companion Usability Track — named DataFrame columns in formulas and practical `scikit-learn` estimator compatibility.
> - **Done (`v2.6.0`):** Full **`binomial(logit)` vertical slice** (binary `0/1` responses + prior weights, `LogisticGAM` / `family="binomial"` on both backends, Eilers PIRLS + UBRE `gridsearch()`, Wood PIRLS + analytic-gradient UBRE + Laplace `REML`/`ML` with `Vc`/`edf2`/`sp_vcov`, family-aware inference/diagnostics/summary, parity tests, and docs).
> - **Done (`v2.7.0`):** Full **`poisson(log)` + `PoissonGAM` vertical slice** (non-negative responses + prior weights + log-exposure offsets, Eilers PIRLS + UBRE `gridsearch()` + shape constraints, Wood PIRLS + analytic-gradient UBRE + Laplace `REML`/`ML` with `ls_sat` and `Vc`/`edf2`/`sp_vcov`, `pygam` and R `mgcv` parity tests, and docs).
> - **Done (`v2.8.0` / Milestone 4):** Non-canonical links (`gaussian` `log`/`inverse`, `binomial` `probit`/`cloglog`, `poisson` `sqrt`/`identity`), 2-column `(successes, failures)` binomial responses, signed Newton Hessian with PD fallback in Wood Laplace `REML`/`ML` and `GCV.Cp`/`UBRE`, and unknown-scale non-Gaussian support (`gaussian(log/inverse)` Pearson dispersion, `GCV`, profiled Laplace `REML`/`ML` with `Vc`/`edf2`).
> - **Done (`v2.9.0` / Milestone 5):** Unknown-scale & quasi families (`gamma`/`GammaGAM`, `inverse_gaussian`/`inv_gauss`/`InvGaussGAM` with `inv_squared`/`1/mu^2`, `quasibinomial` 1D & 2-col, `quasipoisson`), Stirling-safe Gamma `ls_sat_and_derivs`, exact joint `(rho, log phi)` outer Hessian (`Vc`/`edf2`/`sp_vcov`), Fletcher dispersion matching `mgcv 1.9.4`, `NaN` `logLik`/`AIC`/`BIC` for quasi families, `pygam` and R `mgcv` parity/edge-case suites, and docs.
> - **Done (`v2.10.0` / Milestone 6):** Wood `P-REML`/`P-ML` (Gaussian fast path and non-Gaussian PIRLS/Laplace with analytic gradients, `Vc`/`edf2`/`sp_vcov`, and known-scale conversion to `REML`/`ML`), `gamma != 1.0` in non-Gaussian Wood Laplace `REML`/`ML` (including profiled `phi` and outer `(rho, log phi)` Hessian), `predict_proba()` for `binomial`/`quasibinomial` on both backends, R `mgcv 1.9.4` parity tests, and docs.
> - **Done (`v2.11.0`):** Wood factor-smooth interactions — factor `by` smooths (`s`/`te`/`ti(..., by=g)` with auto-detection, `by=f(g)` / `by_factor=True`, `mgcv::smoothCon` global constraint order, `s(x):g<level>` labels, unseen-level zeroing) and random factor-smooth interactions (`s(x, g, bs="fs")` with `xt=`, Khatri-Rao basis, `nat.param` `driver="evr"`, shared wiggliness + null-space penalties, Wood 2013 `reTest`, unseen-level zeroing) with R `mgcv 1.9.4` parity suite (`tests/test_wood_factor_smooth_vs_r.py`).

**Design constraint:** Keep the existing Gaussian identity-link fast path (single up-front QR factorization) completely intact so Gaussian speed and parity do not regress. Zero new required dependencies (`numpy` + `scipy` only).

---

## Companion Usability Track *(done in v2.5.0)*

Shipped with zero new required dependencies (no `import pandas` or `import sklearn` in `src/magli/`); tested in `tests/test_usability_features.py`:

1. **Named DataFrame columns in formulas** (`"s(age) + f(region)"`):
   - `parse_formula()` accepts non-empty `str` column names (including quoted names with spaces) alongside non-negative `int` indices in `s()`, `te()`, `ti()`, `f()`, `l()`, `offset()`, and `by=` (rejecting mixed int/name formulas).
   - Duck-typed `.columns` (and 1-row `.index` Series) extraction resolves names to 0-based indices at compile time, aligns/selects columns at `predict()` time, preserves `gridsearch()` on both backends, and displays human-readable labels in `summary()`, `predict(type="terms"|"lpmatrix")`, `model_matrix()`, `concurvity()`, `check()`, `anova()`, and `plot_decomposition()`.
2. **Practical `scikit-learn` estimator interface** (`Pipeline`, `cross_val_score`, `GridSearchCV`):
   - Added `get_params(deep=True)` / rollback-safe `set_params(**params)`, weighted-$R^2$ `score(X, y, sample_weight=None, offset=None)`, `sample_weight=` alias on `fit()`/`gridsearch()`, `_estimator_type = "regressor"`, and lazy `__sklearn_tags__()` for `scikit-learn >= 1.6`.
   - Stored raw unfitted init args on `LinGAM` so `get_params()` avoids conflicting aliases (`n_splines`/`k`, `lam`/`sp`) and `sklearn.base.clone()` returns a clean unfitted copy while `model.lam` still returns the fitted smoothing parameter.

---

## Phase 0 — Family & Link Architecture (`src/magli/_families.py`) *(binomial/logit + poisson/log: done)*

**Goal:** One small, pure-NumPy/SciPy family + link module shared by both backends, carrying all derivatives needed by PIRLS, deviance/logLik/AIC, and Wood (2011) Laplace REML/ML.

### Public API
- Accept `family=` and optional `link=` on `GAMCore` and `LinGAM` in both `magli.wood` and `magli.eilers`:
  - String shortcuts: `family="gaussian"` (default), `"binomial"`, `"poisson"`, `"gamma"`, `"inverse_gaussian"` (alias `"inv_gauss"`), `"quasibinomial"`, `"quasipoisson"`.
  - Default canonical/standard links:
    - `gaussian`: `"identity"` (also `"log"`, `"inverse"`)
    - `binomial` / `quasibinomial`: `"logit"` (also `"probit"`, `"cloglog"`)
    - `poisson` / `quasipoisson`: `"log"` (also `"identity"`, `"sqrt"`)
    - `gamma`: `"log"` (default in `pygam` / safer for extrapolation; also `"inverse"` — `mgcv`'s default, clearly documented — and `"identity"`)
    - `inverse_gaussian`: `"inv_squared"` (`1/mu^2`, `mgcv` default; also `"log"`, `"inverse"`)
  - Optional convenience aliases (thin wrappers, like `GAM = LinGAM`): `LogisticGAM`, `PoissonGAM`, `GammaGAM`, `InvGaussGAM` (keep `GAMCore(formula, family=...)` as the primary API).

### Required methods per `Link` and `Family`
- **`Link`**: `link(mu)`, `link_inv(eta)`, `dmu_deta(eta)`, `d2mu_deta2(eta)`, `d3mu_deta3(eta)`, plus safe clipping bounds on `eta` to prevent `exp`/sigmoid overflow.
- **`Family`**:
  - `validate_y(y, weights)` — domain checks (`0 <= y <= 1` for binomial, `y >= 0` for Poisson, `y > 0` for Gamma/InvGauss) and 2-column `(successes, failures)` binomial support (converting to `y_prop = s / (s + f)` with `weights = s + f` like `mgcv`).
  - `init_mu(y, weights)` — `mgcv`-style safe starting values (`(w*y + 0.5)/(w + 1)` for binomial, `y + 0.1` for Poisson, `np.maximum(y, 1e-6)` for Gamma/InvGauss).
  - `variance(mu)`, `dvar_dmu(mu)`, `d2var_dmu2(mu)` — needed for PIRLS working weights and Wood (2011) Laplace REML gradients.
  - `deviance_resids(y, mu, weights)` and `deviance(y, mu, weights)` — exact unit deviance $d_i(y_i, \mu_i)$ (handling $y_i = 0$ and $y_i = 1$ via `0 * log(0) = 0`).
  - `null_deviance(y, weights, offset, fit_intercept)` — weighted deviance against intercept-only GLM fit (note: with `offset` and non-identity link, the null model is a 1-parameter intercept GLM $\hat\beta_0 + \text{offset}$, **not** $\bar y$).
  - `loglik(y, mu, weights, scale)` and `ls_sat(y, weights, scale)` — exact saturated & fitted log-likelihoods matching R `mgcv`'s `gaussian/binomial/poisson/Gamma/inverse.gaussian()$aic` (using `scipy.special.gammaln` for Poisson/Binomial/Gamma). Returns `NaN` for quasi families.
  - `known_scale: bool` (`True` with `default_scale = 1.0` for Binomial/Poisson; `False` for Gaussian/Gamma/InvGauss/Quasi).
  - `canonical_link: str` — simplifies PIRLS and Wood REML formulas when `link == canonical_link` (where $d\theta/d\eta = 1$).

### Verification (Phase 0)
- Unit tests checking finite-difference derivatives (`dmu_deta`, `d2mu_deta2`, `d3mu_deta3`, `dvar_dmu`, `d2var_dmu2`) to `< 1e-7`, boundary stability (`eta = ±50`, `y = 0`, `y = 1`), and exact unit deviance / `logLik` / `AIC` formulas against R `stats::family()$dev.resids` and `$aic`.

---

## Phase 1 — Core PIRLS Solver & Eilers Backend (`pygam` Parity) *(binomial/logit + poisson/log: done)*

**Goal:** Full non-Gaussian support in `magli.eilers` (`fit`, `gridsearch`, shape constraints, weights, offsets, intervals, diagnostics) matching `pygam` (`LogisticGAM`, `PoissonGAM`, `GammaGAM`, `InvGaussGAM`).

### Changes
1. **Shared PIRLS core (`src/magli/eilers/_solver.py` + `src/magli/eilers/_gridsearch.py`)**:
   - Keep the existing single-QR path for `Gaussian(identity)` with zero overhead.
   - Add `_solve_pirls_family(X, y, weights, offset, P, family, terms, coef_slices, fit_intercept, max_iter=100, tol=1e-8)`:
     - Initialize $\mu^{(0)} = \text{family.init\_mu}(y, w)$, $\eta^{(0)} = g(\mu^{(0)})$ (or warm-start $\beta^{(0)}$ in `gridsearch`).
     - At each iteration:
       1. Working weights: $W_i = w_i \frac{(d\mu_i / d\eta_i)^2}{V(\mu_i)}$, clipped from below at `eps` to avoid division by zero.
       2. Working response: $z_i = (\eta_i - \text{offset}_i) + \frac{y_i - \mu_i}{d\mu_i / d\eta_i}$.
       3. If shape constraints are present, assemble active-set penalty $C(\beta)$ scaled by mean working weight (same loop — no nested outer/inner loop needed, matching `pygam`).
       4. Solve weighted penalized system $(X^T W X + P + C)\beta_{\text{new}} = X^T W z$ via QR+SVD (`_pirls_factors`) with **step-halving**: if penalized deviance $\frac{1}{2} D(y, \mu_{\text{new}}) + \frac{1}{2}\beta_{\text{new}}^T P \beta_{\text{new}}$ increases or becomes non-finite, halve step $\beta \leftarrow \beta + 2^{-s}(\beta_{\text{new}} - \beta)$ up to 25 times.
       5. Stop when relative penalized-deviance change and coefficient step are `< tol`.
     - Compute `F_mat = B_q @ R_w`, `edof = trace(F_mat)`, `edf1`, `Vp_unscaled = V_inv`, `Ve_unscaled = B_q @ B_q.T`.
   - **Scale estimation (`eilers` ↔ `pygam`)**:
     - Known scale (Binomial, Poisson): `scale = 1.0`, `scale_estimated = False`.
     - Unknown scale (Gamma, InvGauss, Quasi): Pearson dispersion $\hat\phi = \frac{1}{n - \text{edf}} \sum w_i (y_i - \mu_i)^2 / V(\mu_i)$ (document any deliberate choice vs `pygam`'s deviance dispersion `dev / (n - edof)`).
   - **Gridsearch (`src/magli/eilers/_gridsearch.py`)**:
     - For known-scale families, rank candidates by **UBRE** (`dev / n - scale + 2 * gamma * edf * scale / n` — same argmin as `pygam`'s `add_scale=True` UBRE, shifted by constant `-scale`).
     - For unknown-scale families, rank by **GCV** (`n * dev / (n - gamma * edf)^2`).
     - Warm-start $\beta$ along sorted $\lambda$ candidates (largest $\lambda$ → smallest $\lambda$) for faster PIRLS convergence in `gridsearch()`.

### Verification (Phase 1)
- New parity suite `tests/test_eilers_families_vs_pygam.py` comparing `magli.eilers` against `pygam.LogisticGAM`, `PoissonGAM`, `GammaGAM`, `InvGaussGAM` on:
  - Fixed `lam`: `coef_`, `predict(type="response")` vs `predict_mu`, `predict(type="link")`, `edf_`, `deviance()`, `loglikelihood()`, `aic()`, `confidence_intervals()` (`rtol=1e-4`).
  - `gridsearch()` selecting optimal `lam` via UBRE/GCV.
  - Shape constraints (`mono_inc`, `convex`) on Binomial and Poisson (e.g. monotonic dose-response probability curve).
  - Weights and offsets (e.g. Poisson rate modeling with `offset(log_exposure)`).

---

## Phase 2 — Wood Backend PIRLS + Outer GCV / UBRE + P-REML (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log PIRLS + analytic UBRE: done; GCV, other families, P-REML/P-ML open)*

**Goal:** Get all non-Gaussian families working end-to-end in `magli.wood` with `GCV.Cp` / `UBRE` and `P-REML` / `P-ML` first, establishing exact PIRLS parity with R `mgcv` at fixed `sp`.

### Changes
1. **Wood PIRLS inner solver (`_pirls_wood`) in `src/magli/wood/_pirls.py`**:
   - For fixed `sp`, run PIRLS with Fisher scoring weights $W_i = w_i (g'(\mu_i))^{-2} V(\mu_i)^{-1}$ (identical to Newton weights for canonical links; Newton weights enter the Laplace Hessian in Phase 3 for non-canonical links).
   - QR-compress $(W^{1/2} X, W^{1/2} z)$ at each PIRLS iteration, solve via `_solve_penalized_system()` (Cholesky with balanced `eigh` fallback), with deviance step-halving and separation guard (`|eta|` cap + warning if PIRLS hits `max_iter`).
   - Match `mgcv`'s Pearson scale estimate for unknown-scale families: $\hat\phi = \frac{1}{n - \text{edf}} \sum_{w_i > 0} w_i \frac{(y_i - \mu_i)^2}{V(\mu_i)}$.
2. **Outer GCV / UBRE optimization**:
   - Analytic UBRE gradient (`_ubre_score_and_grad`, including the `dW/deta` term via `_dW_deta_canonical`) is **done for `binomial(logit)`**.
   - **Open:** Extend `_dW_deta_canonical` (and add non-canonical weight derivatives) to other families, and add outer `GCV.Cp` optimization for unknown-scale families (`Gamma`, `InvGauss`, `Quasi`) over $\rho = \log(\text{sp})$ via L-BFGS-B.
   - Initial $\rho_0$ via `_init_rho()` using initial PIRLS $X^T W^{(0)} X$.
3. **Optional `P-REML` / `P-ML` support** *(open; raises `NotImplementedError`)*:
   - Alternating PIRLS + existing Gaussian REML/ML on working $(W^{1/2} X, W^{1/2} z)$ to unlock `method="P-REML"` / `"P-ML"` for `mgcv` parity.

### Verification (Phase 2)
- Parity tests vs R `mgcv` at **fixed `sp`** across `binomial(logit/probit/cloglog)`, `poisson(log)`, `Gamma(log/inverse)`, `inverse.gaussian(1/mu^2)`, `quasibinomial`, `quasipoisson` — asserting `coef_`, `fitted()`, `deviance()`, `edf_`, `scale_`, `Vp`, `Ve`, `summary()` `z`/`Chi.sq`/`F`/p-values match R `mgcv` to `1e-8–1e-12`.
- Parity tests for `method="GCV.Cp"` (UBRE on Binomial/Poisson, GCV on Gamma/InvGauss) vs R `mgcv`.

---

## Phase 3 — Wood (2011) Laplace `REML` / `ML` with Analytic Gradients (`src/magli/wood/_pirls.py`) *(binomial/logit + poisson/log: done; non-canonical weights, outer `log(phi)`, `gamma != 1.0` open)*

**Goal:** Match R `mgcv::gam(..., family=..., method="REML"|"ML")` accurately and fast using Wood (2011, JRSS-B) Laplace approximation. Implemented in `src/magli/wood/_pirls.py` (`_laplace_reml_score_and_grad`, `_laplace_outer_inference`); `binomial(logit)` analytic gradient and outer Hessian (`Vc`/`edf2`/`sp_vcov`) are **done**, while non-canonical Newton weights, joint outer `log(phi)` for unknown-scale families, and `gamma != 1.0` remain **open**.

### Mathematical core (Wood 2011, Section 2–3)
For non-Gaussian exponential families, the negative Laplace-approximated REML criterion is:

$$\mathcal{V}_{\text{REML}}(\rho, \phi) = \frac{D(y, \hat\mu) + \hat\beta^T S_\lambda \hat\beta}{2 \phi} + \frac{1}{2}\log|H| - \frac{1}{2}\log|S_\lambda|_+ - \ell_{\text{sat}}(y, \phi) + \frac{M_p}{2}\log(2\pi\phi)$$

where:
- $H = X^T W_{\text{Newton}} X + S_\lambda$ is the exact negative penalized log-likelihood Hessian at $\hat\beta(\rho)$.
  - Canonical links (`binomial(logit)`, `poisson(log)`, `Gamma(inverse)`, `inv_gauss(1/mu^2)`): $W_{\text{Newton}} = W_{\text{Fisher}}$.
  - Non-canonical links (`Gamma(log)`, `binomial(probit/cloglog)`, `poisson(sqrt)`): $W_{\text{Newton}, i} = W_{\text{Fisher}, i} - w_i (y_i - \mu_i) \alpha_i$, where $\alpha_i = \frac{g''(\mu_i)}{g'(\mu_i)^3 V(\mu_i)} + \frac{V'(\mu_i)}{g'(\mu_i)^2 V(\mu_i)^2}$ (positive-weight safeguard if $W_{\text{Newton}, i} < 0$, matching `mgcv`'s `newton` / `gdi`).
- **Analytic gradient $\frac{\partial \mathcal{V}_{\text{REML}}}{\partial \rho_j}$** (exact implicit differentiation through PIRLS):
  1. Direct penalty & log-det terms (identical to Gaussian):
     $$\frac{1}{2\phi}\lambda_j \hat\beta^T S_j \hat\beta + \frac{1}{2}\lambda_j \operatorname{tr}(H^{-1} S_j) - \frac{1}{2}\frac{\partial \log|S_\lambda|_+}{\partial \rho_j}$$
  2. **Non-Gaussian implicit weight derivative term**:
     - From $\partial \hat\beta / \partial \rho_j = -H^{-1} (\lambda_j S_j \hat\beta)$, compute $\frac{\partial \hat\eta}{\partial \rho_j} = X \frac{\partial \hat\beta}{\partial \rho_j}$.
     - Compute $\frac{\partial W_{\text{Newton}, i}}{\partial \eta_i} \cdot \frac{\partial \hat\eta_i}{\partial \rho_j}$ using `dmu_deta`, `d2mu_deta2`, `d3mu_deta3`, `dvar_dmu`, `d2var_dmu2`.
     - Add $+\frac{1}{2} \sum_i \left(\frac{\partial W_{\text{Newton}, i}}{\partial \rho_j}\right) h_{ii}$, where $h_{ii} = (X H^{-1} X^T)_{ii} = \sum_k (X_i H^{-1})_k X_{ik}$ (computed in $O(np^2)$ with BLAS — no $n \times n$ matrix).
- **Outer scale $\phi$** (for unknown-scale families `Gamma`, `InvGauss` under REML/ML):
  - Optimize $\log\phi$ jointly with $\rho$ in L-BFGS-B (1 extra scalar parameter in `rho_vec`, matching `mgcv`'s `(rho, log phi)` Newton vector).
- **Outer Hessian, `Vc`, `edf2`, `sp_vcov()`**:
  - Compute outer Hessian of $\mathcal{V}_{\text{REML}}$ by central finite differences of the **exact analytic gradient** ($2m$ gradient evaluations — accurate to `~1e-8`, uniform across families, feeds directly into existing `Vc = Vp + J V_rho J^T + phi * Vb_corr`, `edf2`, and `sp_vcov()`).
- **ML (`method="ML"`)**:
  - Same as REML except $\log|H|$ uses range-space $\log|U_r^T H U_r|$ (already implemented in `_ml_range_logdet_and_inv`) and drops the $\frac{M_p}{2}\log(2\pi\phi)$ term.

### Verification (Phase 3)
- Extensive R `mgcv` parity tests across `binomial(logit/probit/cloglog)`, `poisson(log)`, `Gamma(log/inverse)`, `inverse.gaussian(1/mu^2)`:
  - Single smooth, multi-smooth, `te`/`ti`, `f()`, `l()`, `s(..., bs='re')`, `select=True`, `weights`, `offset(col)` + explicit `offset=`.
  - Assert `sp` (`rtol=1e-2`), `score` (`rtol=1e-4`), `edf_` (`atol=1e-3`), `fitted()` (`rtol=1e-4`), `se` (`rtol=1e-3`), `Vc` / `edf2` / `aic()` / `bic()` / `sp_vcov()`.
  - Adversarial stress tests: quasi-complete separation in Binomial, high-zero-count Poisson, extreme right-skew Gamma, saturated/constant binary (`all 0` or `all 1`).

---

## Phase 4 — Shared Inference, Prediction, Diagnostics & Plotting (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`) *(binomial/logit + poisson/log: done; `predict_proba()` & Gamma docs open)*

**Goal:** Make every downstream method family-aware and parity-tested against R `mgcv` and `pygam`.

### Changes
1. **`predict()` (`src/magli/_prediction.py`)**:
   - `type="link"`: linear predictor $\eta = X\beta + \text{offset}$; `se_fit`: $\sqrt{X_i V X_i^T}$.
   - `type="response"`: $\hat\mu = g^{-1}(\eta)$; `se_fit`: delta-method $|d\mu/d\eta| \cdot \text{SE}_\eta$ (matching `mgcv::predict.gam(type="response", se.fit=TRUE)`).
   - `type="terms"` / `"iterms"` / `"lpmatrix"`: stay on link scale (matching `mgcv`), with `.constant` equal to intercept $\hat\beta_0$.
   - Optional `predict_proba(x)` helper for Binomial *(open, not implemented)*.
2. **`confidence_intervals()` & `prediction_intervals()` (`src/magli/_prediction.py`)**:
   - `confidence_intervals()`: compute `eta ± q * se_link` on the link scale (normal $z$ when `known_scale=True` or Wood; Student-$t$ when unknown scale in Eilers), then map endpoints through `family.link_inv(...)` (sorting `[lo, hi]` for monotone-decreasing links like `inverse`).
   - `prediction_intervals()`: keep Gaussian formula for Gaussian; for non-Gaussian families raise `NotImplementedError` with a clear message (matches `mgcv`, which has no closed-form non-Gaussian PI) unless parametric quantile intervals are added later.
3. **`residuals()` (`src/magli/_prediction.py`)**:
   - `"deviance"`: $\text{sign}(y - \mu)\sqrt{d_i(y_i, \mu_i) w_i}$
   - `"pearson"`: $\sqrt{w_i}(y_i - \mu_i) / \sqrt{V(\mu_i)}$
   - `"scaled.pearson"`: Pearson divided by $\sqrt{\hat\phi}$
   - `"working"`: $(y_i - \mu_i) / (d\mu_i / d\eta_i)$ (`NaN` where $w_i == 0$)
   - `"response"`: $y_i - \mu_i$
   - Match all 5 types to `1e-10` against R `residuals.gam(type=...)`.
4. **`influence()`, `cooks_distance()`, `vcov(sandwich=True)`, `concurvity()`, `anova()`, `check()`**:
   - `influence()`: diagonal of weighted hat matrix $W^{1/2} X V_{p,\text{unsc}} X^T W^{1/2}$ using final **PIRLS working weights $W$** (not prior weights $w$).
   - `cooks_distance()`: same formula using Pearson residuals + PIRLS hat values (matching `mgcv`).
   - `vcov(sandwich=True)`: uses working weights $W$ and score $(y - \mu)/(V(\mu) g'(\mu) \phi)$ (matching `mgcv::gam.sandwich`).
   - `concurvity()`: uses weighted training matrix $W^{1/2} X$ (matching `mgcv::concurvity` on non-Gaussian fits).
   - `anova()`: uses model `deviance()` (family deviance), defaulting to `test="Chisq"` / `"LRT"` when `known_scale=True` (Binomial/Poisson) and `"F"` when scale is estimated (Gamma/Gaussian).
   - `check()` & `plot_diagnostics()`: use **deviance residuals** (`mgcv::gam.check`), plotting $\hat\eta$ (link scale) vs deviance residuals and $\hat\mu$ (response scale) vs response.
5. **`summary()` (`src/magli/_summary.py`)**:
   - Header prints actual `Family: <name>` and `Link function: <link>`.
   - `z value` / `Pr(>|z|)` and `Chi.sq` for known-scale families (`Binomial`, `Poisson`); `t value` / `F` for estimated-scale (`Gaussian`, `Gamma`, `InvGauss`, `Quasi`).
   - `Deviance explained = 1 - deviance / null_deviance`, `UBRE` / `-REML` / `-ML` / `GCV` score label.
6. **Documentation & Examples**:
   - `binomial(logit)` (`v2.6.0`) and `poisson(log)` docs and examples are done.
   - **Open:** Add worked Gamma examples and update `README.md`, `docs/quickstart.rst`, `docs/api.rst`, and `docs/math/` as new families land.

---

## Intentional Differences to Document Up Front

1. **`Binomial` `predict()` return value:** `magli` returns probabilities $\hat\mu \in (0, 1)$ for `predict(x, type="response")` (matching `mgcv` and `statsmodels`), whereas `pygam.LogisticGAM.predict()` returns boolean class labels `mu > 0.5` (`predict_mu()` returns probabilities).
2. **`Gamma` default link:** Default to `"log"` (`pygam` default, guarantees $\mu > 0$ everywhere), with `link="inverse"` available for exact `mgcv` canonical default parity.
3. **`UBRE` constant shift vs `pygam`:** `magli` matches `mgcv`'s `dev/n - scale + 2*gamma*edf*scale/n`; `pygam` shifts UBRE by `+scale` (identical optimum in `gridsearch()`).
4. **Separation / boundary responses:** Document finite coefficient/SE clamping behavior when logistic regression hits complete separation (consistent with existing rank-deficiency / exact-fit policy).
5. **Out of scope:** `pygam.ExpectileGAM` and extended families requiring extra nonlinear dispersion/shape parameters (`Negative Binomial`, `Tweedie`, `Beta`, `Multinomial`, `Cox`).

---

## Recommended Execution Order & Milestones

### Completed
1. **[x] `v2.5.0` — Companion Usability Track:** Named DataFrame columns in formulas + practical `scikit-learn` estimator compatibility (`tests/test_usability_features.py`).
2. **[x] `v2.6.0` — `binomial(logit)` vertical slice (Phases 0–4):** `src/magli/_families.py`, Eilers PIRLS + UBRE gridsearch (`_solver.py`, `_gridsearch.py`), Wood PIRLS + analytic-gradient UBRE + Laplace `REML`/`ML` with `Vc`/`edf2`/`sp_vcov` (`_pirls.py`), family-aware shared inference/prediction/residuals/diagnostics/summary (`_prediction.py`, `_base.py`, `_summary.py`, `_diagnostics.py`, `_plotting.py`), `pygam` + R `mgcv` parity tests, and docs.
3. **[x] `v2.7.0` — `poisson(log)` + `PoissonGAM` vertical slice:** Added `poisson(log)` + `ls_sat()` in `_families.py`, extended `_dW_deta_canonical` and subtracted `ls_sat` in `wood/_pirls.py`, exported `PoissonGAM` on both backends, added `tests/test_eilers_poisson_vs_pygam.py` and `tests/test_wood_poisson_vs_r.py`, and updated docs.
4. **[x] Non-canonical links & 2-column binomial input:** Added `binomial` (`probit`, `cloglog`), `poisson` (`sqrt`, `identity`), `gaussian` (`log`, `inverse`), and 2-column `(successes, failures)` binomial responses in `_families.py` + entry points; signed Newton Hessian with PD fallback and profiled unknown-scale Laplace `REML`/`ML` + `GCV` in `wood/_pirls.py`; unknown-scale GCV + Student-$t$ intervals in Eilers; parity suite in `tests/test_noncanonical_and_twocol_vs_r.py`.

### Open
5. **[x] Unknown-scale & quasi families (`Gamma`/`GammaGAM`, `InverseGaussian`/`InvGaussGAM`, `quasibinomial`, `quasipoisson`):** Stirling-safe Gamma saturated log-likelihood & derivatives, `inv_squared`/`1/mu^2` link, `canonical_q` weights/sandwich fix, exact `(rho, log phi)` outer Hessian (`Vc`/`edf2`/`sp_vcov`), Fletcher dispersion matching `mgcv 1.9.4`, `NaN` `logLik`/`AIC`/`BIC` for quasi families, Eilers unknown-scale F-stat fix, R `mgcv` + `pygam` parity and edge-case suites (`tests/test_wood_unknown_scale_quasi_vs_r.py`, `tests/test_eilers_unknown_scale_quasi_vs_pygam.py`), and worked Gamma docs.
6. **[x] Remaining Wood optimizer gaps & optional helper:** Implemented `method="P-REML"` / `"P-ML"`, `gamma != 1.0` support in non-Gaussian Wood Laplace `REML`/`ML`, and `predict_proba()` helper for Binomial/QuasiBinomial (`v2.10.0`).
7. **[x] Wood factor-smooth interactions:** Factor `by` smooths (`s`/`te`/`ti(..., by=g)`, `by=f(g)`, `by_factor=True`) and random factor-smooth interactions (`s(x, g, bs="fs", xt=...)`) with R `mgcv 1.9.4` parity tests (`tests/test_wood_factor_smooth_vs_r.py`).
