"""Fixed-smoothing Eilers logistic PIRLS parity and numerical-stability tests."""

import warnings

import numpy as np
import pytest
from scipy.special import expit

import magli.eilers as eilers
import magli.eilers._solver as solver
from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family
from magli.eilers import GAMCore, LinGAM
from magli.eilers._solver import solve_pirls_family


def _solver_inputs(x, lam=0.6):
    model = LinGAM(n_splines=10, lam=lam)
    x_2d = np.asarray(x, dtype=float).reshape(-1, 1)
    model._compile(x_2d)
    X, _ = model._hstack_weighted_terms(model._terms, x_2d, None, True)
    P = model._build_penalty()
    model._compute_coef_slices()
    return X, P, model._terms, model._coef_slices


def _solve(X, y, weights, P, terms, coef_slices, **kwargs):
    return solve_pirls_family(
        X,
        y,
        weights,
        None,
        P,
        resolve_family("binomial"),
        terms,
        coef_slices,
        True,
        **kwargs,
    )


def test_fixed_lam_solver_matches_pygam():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    eta_true = 2.0 * np.sin(2.0 * np.pi * x)
    y = rng.binomial(1, expit(eta_true)).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)

    result = _solve(X, y, np.ones_like(y), P, terms, coef_slices)
    pg = pygam.LogisticGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(result["coef"], pg.coef_, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(result["edf"], pg.statistics_["edof"], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(result["deviance"], pg.statistics_["deviance"], rtol=1e-4, atol=1e-8)


def test_first_update_does_not_increase_penalized_deviance(monkeypatch):
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)
    weights = np.ones_like(y)
    family = resolve_family("binomial")
    start_eta = family.link.link(family.init_mu(y, weights))
    start_coef = np.linalg.lstsq(X, start_eta, rcond=None)[0]
    start_mu = family.clip_mu(family.link.link_inv(np.clip(X @ start_coef, -50.0, 50.0)))
    initial_objective = 0.5 * family.deviance(y, start_mu, weights)
    initial_objective += 0.5 * start_coef @ P @ start_coef

    real_factors = solver._pirls_factors

    def overshooting_factors(R, P):
        U1, B_q, V_inv = real_factors(R, P)
        return U1, B_q * 1e12, V_inv

    monkeypatch.setattr(solver, "_pirls_factors", overshooting_factors)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = _solve(X, y, weights, P, terms, coef_slices, max_iter=1)

    result_objective = 0.5 * result["deviance"] + 0.5 * result["coef"] @ P @ result["coef"]
    assert result_objective <= initial_objective


def test_step_halving_handles_separation():
    x = np.linspace(0.0, 1.0, 200)
    y = (x > 0.5).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _solve(X, y, np.ones_like(y), P, terms, coef_slices)

    assert np.all(np.isfinite(result["coef"]))
    assert np.all(np.isfinite(result["eta"]))
    assert np.all((result["mu"] > 0.0) & (result["mu"] < 1.0))
    assert result["n_iter"] <= 100
    if not result["converged"]:
        assert any(issubclass(item.category, RuntimeWarning) for item in caught)
    else:
        assert caught == []


@pytest.mark.parametrize("mode", ["stall", "nonfinite"])
def test_pirls_stall_warns_and_marks_unconverged(monkeypatch, mode):
    x = np.linspace(0.0, 1.0, 120)
    y = (x > 0.5).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)
    real_factors = solver._pirls_factors

    def _bad_factors(R, P_mat):
        U1, B_q, V_inv = real_factors(R, P_mat)
        if mode == "nonfinite":
            return U1, np.full_like(B_q, np.nan), V_inv
        # Negate B_q so the step moves uphill and all 26 halvings fail.
        return U1, -B_q, V_inv

    monkeypatch.setattr(solver, "_pirls_factors", _bad_factors)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _solve(X, y, np.ones_like(y), P, terms, coef_slices, max_iter=5)

    assert result["converged"] is False
    assert np.all(np.isfinite(result["coef"]))
    assert any(issubclass(item.category, RuntimeWarning) for item in caught)


def test_zero_weight_rows_excluded():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 120)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)
    weights = np.ones_like(y)
    zero_rows = np.array([3, 17, 51, 89, 110])
    weights[zero_rows] = 0.0

    full = _solve(X, y, weights, P, terms, coef_slices)
    keep = weights > 0.0
    reduced = _solve(X[keep], y[keep], weights[keep], P, terms, coef_slices)

    np.testing.assert_allclose(full["coef"], reduced["coef"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(full["deviance"], reduced["deviance"], rtol=1e-8, atol=1e-10)


def test_logistic_gam_fit_matches_pygam_fixed_lam():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)

    model = eilers.LogisticGAM(n_splines=10, lam=0.6).fit(x, y)
    pg = pygam.LogisticGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(model.coef_, pg.coef_, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(model.edf_, pg.statistics_["edof"], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(
        model.deviance(), pg.statistics_["deviance"], rtol=1e-4, atol=1e-8
    )
    np.testing.assert_allclose(model.fitted(), pg.predict_mu(x), rtol=1e-4, atol=1e-8)


def test_logistic_gridsearch_matches_pygam():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    grid = np.logspace(-2, 2, 9)

    model = eilers.LogisticGAM(n_splines=10).gridsearch(x, y, lam=grid)
    pg = pygam.LogisticGAM(pygam.s(0, n_splines=10)).gridsearch(
        x, y, lam=grid, progress=False
    )

    np.testing.assert_array_equal(model.lam, pg.lam)
    np.testing.assert_allclose(model.coef_, pg.coef_, rtol=1e-3)


def test_logistic_gridsearch_ubre_value():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    gamma = 1.4

    model = eilers.LogisticGAM(n_splines=10).gridsearch(
        x, y, lam=np.logspace(-2, 2, 9), gamma=gamma
    )

    n = len(y)
    expected = model.deviance() / n - 1.0 + 2.0 * gamma * model.edf_ / n
    np.testing.assert_allclose(model.statistics_["UBRE"], expected, rtol=1e-12, atol=1e-12)


def test_logistic_gam_multiterm_weights_offset():
    rng = np.random.default_rng(11)
    n = 160
    X = rng.uniform(0.0, 1.0, (n, 2))
    offset = rng.normal(0.0, 0.2, n)
    eta = 1.5 * np.sin(2.0 * np.pi * X[:, 0]) + X[:, 1] + offset
    y = rng.binomial(1, expit(eta)).astype(float)
    weights = rng.uniform(0.5, 2.0, n)
    zero_rows = np.array([2, 19, 77, 130])
    weights[zero_rows] = 0.0
    y[zero_rows] = 1.0
    offset[zero_rows] = -20.0

    model = GAMCore("s(0) + l(1)", family="binomial").fit(
        X, y, weights=weights, offset=offset
    )
    fitted = model.fitted()

    assert np.all((fitted > 0.0) & (fitted < 1.0))
    keep = weights > 0.0
    expected_deviance = resolve_family("binomial").deviance(
        y[keep], fitted[keep], weights[keep]
    )
    np.testing.assert_allclose(
        model.deviance(), expected_deviance, rtol=1e-12, atol=1e-12
    )
    st = model.statistics_
    assert st["rss"] == model.deviance()
    assert st["scale"] == 1.0
    assert st["scale_estimated"] is False
    assert np.all(st["working_weights"][zero_rows] == 0.0)
    expected_ubre = (
        model.deviance() / model.nobs() - 1.0 + 2.0 * 1.4 * model.edf_ / model.nobs()
    )
    np.testing.assert_allclose(st["UBRE"], expected_ubre, rtol=1e-12, atol=1e-12)
    assert st["GCV"] == st["UBRE"]


def test_logistic_gam_constant_response():
    x = np.linspace(0.0, 1.0, 80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = eilers.LogisticGAM(n_splines=8, lam=0.6).fit(x, np.zeros_like(x))

    assert np.all(np.isfinite(model.coef_))
    deviance_explained = model.statistics_["deviance_explained"]
    assert np.isnan(deviance_explained) or deviance_explained == 0.0


def test_gaussian_fit_statistics_unchanged():
    x = np.linspace(0.0, 1.0, 60)
    y = np.sin(2.0 * np.pi * x)

    model = LinGAM(n_splines=8, lam=0.6).fit(x, y)

    assert model._fam.is_gaussian_identity
    assert model.family == "gaussian"


def test_sklearn_clone_logistic():
    sklearn = pytest.importorskip("sklearn")

    model = eilers.LogisticGAM(n_splines=8, lam=0.4)
    cloned = sklearn.base.clone(model)

    assert cloned.get_params() == model.get_params()
    assert cloned.family == "binomial"
    assert not cloned.is_fitted


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_outlier_offset_matches_r_mgcv():
    from magli.wood import GAMCore as WoodGAMCore

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 80)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.0 * np.sin(2.0 * np.pi * x)))).astype(float)
    r = run_r(
        """
        library(mgcv)
        x <- as.numeric(payload$x)
        y <- as.numeric(payload$y)
        out <- list()
        for (ov in c(20.0, 35.0, 55.0)) {
          off <- rep(0.0, length(x)); off[1] <- ov
          yo <- y; yo[1] <- 0.0
          mo <- gam(yo ~ x + offset(off), family=binomial(),
                    control=list(epsilon=1e-12, maxit=200))
          out[[as.character(ov)]] <- list(
            coef=as.numeric(coef(mo)), dev=as.numeric(deviance(mo))
          )
        }
        cat(toJSON(out, auto_unbox=TRUE, digits=NA))
        """,
        {"x": x, "y": y},
    )
    for ov in [20.0, 35.0, 55.0]:
        off = np.zeros_like(x)
        off[0] = ov
        yo = y.copy()
        yo[0] = 0.0
        me = GAMCore("l(0)", family="binomial").fit(x, yo, offset=off)
        mw = WoodGAMCore("l(0)", family="binomial").fit(x, yo, offset=off)
        ro = r[str(int(ov))]
        r_coef = np.array([ro["coef"][1], ro["coef"][0]])
        np.testing.assert_allclose(me.coef_, r_coef, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(mw.coef_, r_coef, rtol=1e-5, atol=1e-6)
        if ov == 20.0:
            np.testing.assert_allclose(me.deviance(), ro["dev"], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(mw.deviance(), ro["dev"], rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_fitted_equals_predict_extreme_offset_vs_r_mgcv():
    from magli.wood import GAMCore as WoodGAMCore

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 60)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    r = run_r(
        """
        library(mgcv)
        x <- as.numeric(payload$x)
        y <- as.numeric(payload$y)
        out <- list()
        for (ov in c(20.0, 45.0)) {
          off <- rep(ov, length(x))
          mo <- gam(y ~ x + offset(off), family=binomial(),
                    control=list(epsilon=1e-12, maxit=200))
          out[[as.character(ov)]] <- list(fitted=as.numeric(fitted(mo)))
        }
        cat(toJSON(out, auto_unbox=TRUE, digits=NA))
        """,
        {"x": x, "y": y},
    )
    for ov in [20.0, 45.0]:
        off = np.full_like(x, ov)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            me = GAMCore("l(0)", family="binomial").fit(x, y, offset=off)
            mw = WoodGAMCore("l(0)", family="binomial").fit(x, y, offset=off)
        np.testing.assert_array_equal(me.fitted(), me.predict(x, offset=off))
        np.testing.assert_array_equal(mw.fitted(), mw.predict(x, offset=off))
        np.testing.assert_allclose(me.fitted(), r[str(int(ov))]["fitted"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(mw.fitted(), r[str(int(ov))]["fitted"], rtol=1e-6, atol=1e-6)


def test_eilers_logistic_gam_rejects_non_binomial_family():
    with pytest.raises(ValueError, match="binomial"):
        eilers.LogisticGAM(family="gaussian")
    m = eilers.LogisticGAM(n_splines=8, family="binomial")
    assert m.family == "binomial"


def test_eilers_gridsearch_weighted_offset_multik_parallel():
    rng = np.random.default_rng(123)
    n = 100
    x = np.linspace(0.0, 1.0, n)
    off = 0.4 * np.cos(2.0 * np.pi * x)
    eta = 1.8 * np.sin(2.0 * np.pi * x) + off
    y = rng.binomial(1, expit(eta)).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    w[[3, 41]] = 0.0

    m_seq = eilers.LogisticGAM().gridsearch(
        x, y, lam=[0.1, 1.0, 10.0], n_splines=[6, 8], weights=w, offset=off, n_jobs=1
    )
    m_par = eilers.LogisticGAM().gridsearch(
        x, y, lam=[0.1, 1.0, 10.0], n_splines=[6, 8], weights=w, offset=off, n_jobs=2
    )
    np.testing.assert_allclose(m_par.coef_, m_seq.coef_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        m_par.statistics_["UBRE"], m_seq.statistics_["UBRE"], rtol=1e-12, atol=1e-12
    )
    assert m_par._terms[0].n_splines == m_seq._terms[0].n_splines
    assert m_par._terms[0].lam == m_seq._terms[0].lam

    if RSCRIPT_PATH is not None:
        # Check weighted + offset GLM UBRE and deviance parity against R mgcv.
        r = run_r(
            """
            library(mgcv)
            x <- as.numeric(payload$x); y <- as.numeric(payload$y)
            w <- as.numeric(payload$w); off <- as.numeric(payload$off)
            m <- gam(y ~ x + offset(off), family=binomial(), weights=w,
                     control=list(epsilon=1e-12, maxit=200))
            cat(toJSON(list(
              coef=as.numeric(coef(m)),
              dev=as.numeric(deviance(m)),
              edf=as.numeric(sum(m$edf)),
              n=nrow(model.frame(m))
            ), auto_unbox=TRUE, digits=NA))
            """,
            {"x": x, "y": y, "w": w, "off": off},
        )
        m_glm = GAMCore("l(0)", family="binomial").fit(x, y, weights=w, offset=off)
        r_coef = np.array([r["coef"][1], r["coef"][0]])
        np.testing.assert_allclose(m_glm.coef_, r_coef, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(m_glm.deviance(), r["dev"], rtol=1e-6, atol=1e-6)
        n_obs = int(np.sum(w > 0.0))
        expected_ubre = r["dev"] / n_obs - 1.0 + 2.0 * 1.4 * r["edf"] / n_obs
        np.testing.assert_allclose(m_glm.statistics_["UBRE"], expected_ubre, rtol=1e-6, atol=1e-6)
