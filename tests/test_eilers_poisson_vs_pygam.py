"""Parity and stability tests for Eilers Poisson GAMs against pygam and R mgcv."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import magli.eilers as eilers
import magli.wood as wood
from _mgcv_harness import RSCRIPT_PATH, run_r
from magli.eilers import GAMCore, PoissonGAM


def _poisson_data(seed: int = 42, n: int = 160):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    eta = 0.6 + 1.1 * np.sin(2.0 * np.pi * x)
    y = rng.poisson(np.exp(eta)).astype(float)
    return x, y


def test_fixed_lam_matches_pygam():
    pygam = pytest.importorskip("pygam")
    x, y = _poisson_data()

    model = PoissonGAM(n_splines=10, lam=0.6).fit(x, y)
    pg = pygam.PoissonGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(model.coef_, pg.coef_, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(model.predict(x), pg.predict_mu(x), rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(
        model.predict(x, type="link"), np.log(pg.predict_mu(x)), rtol=1e-4, atol=1e-8
    )
    np.testing.assert_allclose(model.edf_, pg.statistics_["edof"], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(
        model.deviance(), pg.statistics_["deviance"], rtol=1e-4, atol=1e-8
    )
    np.testing.assert_allclose(
        model.loglikelihood(), pg.statistics_["loglikelihood"], rtol=1e-4, atol=1e-8
    )
    np.testing.assert_allclose(model.aic(), pg.statistics_["AIC"], rtol=1e-4, atol=1e-8)

    ci = model.confidence_intervals(x, width=0.95)
    pg_ci = pg.confidence_intervals(x, width=0.95)
    np.testing.assert_allclose(ci, pg_ci, rtol=1e-3, atol=1e-6)


def test_gridsearch_ubre_matches_pygam_and_parallel():
    pygam = pytest.importorskip("pygam")
    x, y = _poisson_data(seed=7, n=140)
    grid = np.logspace(-2, 4, 13)

    m_seq = PoissonGAM(n_splines=10).gridsearch(x, y, lam=grid)
    pg = pygam.PoissonGAM(pygam.s(0, n_splines=10)).gridsearch(
        x[:, None], y, lam=grid, objective="UBRE", progress=False
    )
    assert np.isclose(m_seq.lam, pg.lam[0][0], rtol=1e-12)
    n = len(y)
    expected_ubre = m_seq.deviance() / n - 1.0 + 2.0 * 1.4 * m_seq.edf_ / n
    np.testing.assert_allclose(
        m_seq.statistics_["UBRE"], expected_ubre, rtol=1e-12, atol=1e-12
    )

    m_k_seq = PoissonGAM().gridsearch(
        x, y, lam=np.logspace(-1, 2, 5), n_splines=[8, 10], n_jobs=1
    )
    m_k_par = PoissonGAM().gridsearch(
        x, y, lam=np.logspace(-1, 2, 5), n_splines=[8, 10], n_jobs=2
    )
    assert m_k_seq.n_splines == m_k_par.n_splines
    assert m_k_seq.lam == m_k_par.lam
    np.testing.assert_allclose(m_k_seq.coef_, m_k_par.coef_, rtol=1e-10, atol=1e-10)


def test_shape_constraints_monotonic_and_convex():
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 150)
    y_mono = rng.poisson(np.exp(0.3 + 2.0 * x)).astype(float)
    m_inc = GAMCore(
        "s(0, n_splines=10, lam=0.8, constraint='monotonic_inc')", family="poisson"
    ).fit(x, y_mono)
    pred_inc = m_inc.predict(x)
    assert np.all(np.isfinite(pred_inc)) and np.all(pred_inc > 0.0)
    assert np.all(np.diff(pred_inc) >= -1e-6)

    y_conv = rng.poisson(np.exp(0.2 + 3.0 * (x - 0.3) ** 2)).astype(float)
    m_conv = GAMCore(
        "s(0, n_splines=10, lam=0.8, constraint='convex')", family="poisson"
    ).fit(x, y_conv)
    pred_conv_link = m_conv.predict(x, type="link")
    assert np.all(np.isfinite(pred_conv_link))
    assert np.all(np.diff(pred_conv_link, n=2) >= -1e-5)


def test_exposure_offset_and_weights_vs_pygam_and_r():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(99)
    n = 120
    x = np.linspace(-1.0, 1.0, n)
    exposure = rng.uniform(0.5, 4.0, n)
    log_exp = np.log(exposure)
    y = rng.poisson(exposure * np.exp(0.4 + 0.8 * x)).astype(float)

    X_off = np.column_stack([x, log_exp])
    m_form = GAMCore("s(0, n_splines=10, lam=1.0) + offset(1)", family="poisson").fit(
        X_off, y
    )
    m_exp = PoissonGAM(n_splines=10, lam=1.0).fit(x, y, offset=log_exp)
    pg = pygam.PoissonGAM(pygam.s(0, n_splines=10, lam=1.0)).fit(
        x[:, None], y, exposure=exposure
    )
    np.testing.assert_allclose(m_form.coef_, m_exp.coef_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_form.coef_, pg.coef_, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(
        m_form.predict(X_off), pg.predict_mu(x[:, None]) * exposure, rtol=1e-4
    )

    if RSCRIPT_PATH is not None:
        w = rng.uniform(0.5, 2.5, n)
        w[5] = 0.0
        w[31] = 0.0
        r = run_r(
            """
            x <- payload$x; y <- payload$y; w <- payload$w; off <- payload$off
            m <- glm(y ~ x + offset(off), family=poisson(), weights=w,
                     control=glm.control(epsilon=1e-12, maxit=100))
            cat(toJSON(list(
              coef = as.numeric(coef(m)),
              fitted = as.numeric(fitted(m)),
              deviance = as.numeric(deviance(m)),
              res_dev = as.numeric(residuals(m, type="deviance")),
              res_pea = as.numeric(residuals(m, type="pearson")),
              res_wrk = as.numeric(residuals(m, type="working")),
              res_rsp = as.numeric(residuals(m, type="response"))
            ), auto_unbox=TRUE, digits=15))
            """,
            {"x": x, "y": y, "w": w, "off": log_exp},
        )
        me = GAMCore("l(0)", family="poisson").fit(x, y, weights=w, offset=log_exp)
        mw = wood.GAMCore("l(0)", family="poisson").fit(x, y, weights=w, offset=log_exp)
        for m in (me, mw):
            np.testing.assert_allclose(m.coef_, [r["coef"][1], r["coef"][0]], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(m.fitted(), r["fitted"], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(m.deviance(), r["deviance"], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(m.residuals("deviance"), r["res_dev"], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(m.residuals("pearson"), r["res_pea"], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(
                m.residuals("scaled.pearson"), r["res_pea"], rtol=1e-6, atol=1e-7
            )
            np.testing.assert_allclose(m.residuals("response"), r["res_rsp"], rtol=1e-6, atol=1e-7)
            active = w > 0.0
            np.testing.assert_allclose(
                m.residuals("working")[active],
                np.asarray(r["res_wrk"])[active],
                rtol=1e-6,
                atol=1e-7,
            )
            assert np.all(np.isnan(m.residuals("working")[~active]))


def test_summary_anova_intervals_zero_y_and_api_guards():
    x, y = _poisson_data(seed=13, n=120)
    m0 = GAMCore("l(0)", family="poisson").fit(x, y)
    m1 = PoissonGAM(n_splines=10, lam=0.8).fit(x, y)

    text = m1.summary()
    assert "Family: poisson" in text
    assert "Link function: log" in text
    assert "UBRE" in text
    assert "z value" in text
    assert "Chi.sq" in text

    tbl = m0.anova(m1)
    assert "Chisq" in tbl or tbl["test"] == "Chisq"

    with pytest.raises(NotImplementedError, match="non-Gaussian"):
        m1.prediction_intervals(x)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_zero = PoissonGAM(n_splines=8, lam=1.0).fit(x, np.zeros_like(x))
    assert np.all(np.isfinite(m_zero.coef_))
    assert np.all(np.isfinite(m_zero.predict(x)))
    assert m_zero.statistics_["constant_response"] is True

    with pytest.raises(ValueError, match="family='poisson'"):
        eilers.PoissonGAM(family="gaussian")
    m_ok = eilers.PoissonGAM(n_splines=8, family="poisson")
    assert m_ok._fam.name == "poisson"

    sklearn_base = pytest.importorskip("sklearn.base")
    cloned = sklearn_base.clone(m_ok)
    assert isinstance(cloned, eilers.PoissonGAM)
    assert cloned._fam.name == "poisson"
    assert cloned._fam.link.name == "log"
