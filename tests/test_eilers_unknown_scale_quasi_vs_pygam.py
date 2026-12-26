"""Parity and edge-case tests for Eilers Gamma, InvGauss, and quasi GAMs vs pygam and R."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import magli.eilers as eilers
from _mgcv_harness import RSCRIPT_PATH, run_r


def _datasets(seed: int = 42, n: int = 160):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    f = 0.5 * np.sin(2.0 * np.pi * x)
    y_gam = rng.gamma(shape=5.0, scale=np.exp(0.9 + f) / 5.0)
    mu_ig = np.exp(0.5 + 0.6 * f)
    v = rng.normal(size=n) ** 2
    lam = 10.0
    y_ig = mu_ig + (mu_ig**2 * v) / (2.0 * lam) - (mu_ig / (2.0 * lam)) * np.sqrt(
        4.0 * mu_ig * lam * v + mu_ig**2 * v**2
    )
    y_ig = np.where(rng.uniform(size=n) <= mu_ig / (mu_ig + y_ig), y_ig, mu_ig**2 / y_ig)
    return x, y_gam, y_ig


def test_gamma_gam_matches_pygam_and_gridsearch():
    pygam = pytest.importorskip("pygam")
    x, y_gam, _ = _datasets()

    m = eilers.GammaGAM(n_splines=10, lam=0.8).fit(x, y_gam)
    pg = pygam.GammaGAM(pygam.s(0, n_splines=10, lam=0.8)).fit(x[:, None], y_gam)

    np.testing.assert_allclose(m.coef_, pg.coef_, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.predict(x), pg.predict_mu(x[:, None]), rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(
        m.predict(x, type="link"), np.log(pg.predict_mu(x[:, None])), rtol=1e-4, atol=1e-7
    )
    np.testing.assert_allclose(m.edf_, pg.statistics_["edof"], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.scale_, pg.statistics_["scale"], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.statistics_["GCV"], pg.statistics_["GCV"], rtol=1e-4, atol=1e-7)
    # Compare unscaled deviance (pygam divides scaled deviance by sqrt(phi)).
    pg_unscaled_dev = float(
        pg.distribution.deviance(y=y_gam, mu=pg.predict_mu(x[:, None]), scaled=False).sum()
    )
    np.testing.assert_allclose(m.deviance(), pg_unscaled_dev, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(
        m.confidence_intervals(x, width=0.95),
        pg.confidence_intervals(x[:, None], width=0.95),
        rtol=1e-3,
        atol=1e-6,
    )

    grid = np.logspace(-2, 4, 13)
    m_gs = eilers.GammaGAM(n_splines=10).gridsearch(x, y_gam, lam=grid)
    pg_gs = pygam.GammaGAM(pygam.s(0, n_splines=10)).gridsearch(
        x[:, None], y_gam, lam=grid, objective="GCV", progress=False
    )
    assert np.isclose(m_gs.lam, pg_gs.lam[0][0], rtol=1e-12)

    m_par = eilers.GammaGAM().gridsearch(
        x, y_gam, lam=np.logspace(-1, 2, 5), n_splines=[8, 10], n_jobs=2
    )
    m_seq = eilers.GammaGAM().gridsearch(
        x, y_gam, lam=np.logspace(-1, 2, 5), n_splines=[8, 10], n_jobs=1
    )
    assert m_par.lam == m_seq.lam and m_par.n_splines == m_seq.n_splines
    np.testing.assert_allclose(m_par.coef_, m_seq.coef_, rtol=1e-10, atol=1e-10)


def test_invgauss_gam_log_matches_pygam_and_default_matches_r():
    pygam = pytest.importorskip("pygam")
    x, _, y_ig = _datasets(seed=17)

    m = eilers.InvGaussGAM(n_splines=10, lam=1.2, link="log").fit(x, y_ig)
    pg = pygam.InvGaussGAM(pygam.s(0, n_splines=10, lam=1.2)).fit(x[:, None], y_ig)

    np.testing.assert_allclose(m.coef_, pg.coef_, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.predict(x), pg.predict_mu(x[:, None]), rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.edf_, pg.statistics_["edof"], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.scale_, pg.statistics_["scale"], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(m.statistics_["GCV"], pg.statistics_["GCV"], rtol=1e-4, atol=1e-7)
    pg_unscaled_dev = float(
        pg.distribution.deviance(y=y_ig, mu=pg.predict_mu(x[:, None]), scaled=False).sum()
    )
    np.testing.assert_allclose(m.deviance(), pg_unscaled_dev, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(
        m.confidence_intervals(x, width=0.95),
        pg.confidence_intervals(x[:, None], width=0.95),
        rtol=1e-3,
        atol=1e-6,
    )

    if RSCRIPT_PATH is not None:
        r = run_r(
            """
            x <- payload$x; y <- payload$y
            m <- glm(y ~ x, family=inverse.gaussian("1/mu^2"), control=glm.control(epsilon=1e-12, maxit=100))
            cat(toJSON(list(coef=as.numeric(coef(m)), dev=deviance(m), fitted=as.numeric(fitted(m))),
                       auto_unbox=TRUE, digits=15))
            """,
            {"x": x, "y": y_ig},
        )
        m_lin = eilers.GAMCore("l(0)", family="inverse_gaussian").fit(x, y_ig)
        assert m_lin._fam.link.name == "inv_squared"
        np.testing.assert_allclose(m_lin.coef_, [r["coef"][1], r["coef"][0]], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(m_lin.deviance(), r["dev"], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(m_lin.fitted(), r["fitted"], rtol=1e-7, atol=1e-8)
        ci = m_lin.confidence_intervals(x, width=0.95)
        assert np.all(ci[:, 0] <= ci[:, 1])


def test_eilers_gamma_shape_constraints_weights_offsets_and_f_stat():
    rng = np.random.default_rng(21)
    n = 140
    x = np.linspace(0.0, 1.0, n)
    off = 0.1 * (x - 0.5)
    y_mono = rng.gamma(shape=8.0, scale=np.exp(0.4 + 1.5 * x + off) / 8.0)
    w = rng.uniform(0.5, 2.0, n)

    m_inc = eilers.GAMCore(
        "s(0, n_splines=10, lam=0.8, constraint='monotonic_inc')", family="gamma"
    ).fit(x, y_mono, weights=w, offset=off)
    pred_no_off = m_inc.predict(x)
    assert np.all(np.isfinite(pred_no_off)) and np.all(pred_no_off > 0.0)
    assert np.all(np.diff(pred_no_off) >= -1e-6)

    # Verify unknown-scale smooth f_stat_per_term is an F-stat (not chi-sq)
    m_s = eilers.GammaGAM(n_splines=10, lam=0.8).fit(x, y_mono)
    sd = m_s.summary_dict()
    assert "t value" in sd["summary"] and "F p-value" in sd["summary"]
    assert "GCV" in sd["summary"]
    row = sd["s_table"][0]
    np.testing.assert_allclose(row["chi_sq"], row["f"] * row["ref_df"], rtol=1e-12)
    assert row["f"] < row["chi_sq"]  # ref_df > 1


def test_eilers_quasibinomial_quasipoisson_and_edge_cases():
    rng = np.random.default_rng(33)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    p = 1.0 / (1.0 + np.exp(-(2.0 * x - 1.0)))
    succ = rng.binomial(10, p).astype(float)
    fail = 10.0 - succ
    y2 = np.column_stack([succ, fail])
    y_qp = rng.poisson(np.exp(0.5 + 1.2 * x)).astype(float)

    mqb0 = eilers.GAMCore("l(0)", family="quasibinomial").fit(x, y2)
    mqb1 = eilers.GAMCore("s(0, n_splines=8, lam=1.0)", family="quasibinomial").gridsearch(
        x, y2, lam=np.logspace(-1, 3, 7)
    )
    assert np.isnan(mqb1.loglikelihood()) and np.isnan(mqb1.aic()) and np.isnan(mqb1.bic())
    assert mqb0.anova(mqb1)["test"] == "F"
    assert "Family: quasibinomial" in mqb1.summary()
    assert "t value" in mqb1.summary() and "GCV" in mqb1.summary()

    mqp = eilers.GAMCore(
        "s(0, n_splines=8, lam=0.8, constraint='monotonic_inc')", family="quasipoisson"
    ).fit(x, y_qp)
    assert np.all(np.diff(mqp.predict(x)) >= -1e-6)
    assert np.isnan(mqp.loglikelihood()) and np.isnan(mqp.aic())

    # Saturated Eilers fit -> NaN scale & term tests
    x_sat = np.linspace(0.0, 1.0, 6)
    y_sat = np.array([1.2, 2.0, 1.7, 3.1, 2.5, 2.8])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_sat = eilers.GammaGAM(n_splines=8, lam=0.0).fit(x_sat, y_sat)
    assert np.isnan(m_sat.scale_)
    assert np.all(np.isnan(m_sat.statistics_["p_values_per_term"]))

    # Wrappers & sklearn clone
    with pytest.raises(ValueError, match="family='gamma'"):
        eilers.GammaGAM(family="poisson")
    with pytest.raises(ValueError, match="family='inverse_gaussian'"):
        eilers.InvGaussGAM(family="gamma")

    sk = pytest.importorskip("sklearn.base")
    for obj, cls, fam_name in [
        (eilers.GammaGAM(n_splines=8), eilers.GammaGAM, "gamma"),
        (eilers.InvGaussGAM(n_splines=8), eilers.InvGaussGAM, "inverse_gaussian"),
    ]:
        cloned = sk.clone(obj)
        assert isinstance(cloned, cls) and cloned._fam.name == fam_name


def test_eilers_nonlog_gamma_and_default_invgauss_gridsearch_vs_r():
    """Finding 7: exercise Eilers Gamma(inverse/identity) and default InvGaussGAM(inv_squared)."""
    rng = np.random.default_rng(42)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    f = 0.4 * np.sin(2.0 * np.pi * x)
    y_gam = rng.gamma(shape=6.0, scale=np.exp(0.9 + f) / 6.0)
    mu_ig = (1.5 + 0.8 * f) ** -0.5
    v = rng.normal(size=n) ** 2
    y_ig = mu_ig + (mu_ig**2 * v) / 24.0 - (mu_ig / 24.0) * np.sqrt(
        48.0 * mu_ig * v + mu_ig**2 * v**2
    )
    y_ig = np.where(rng.uniform(size=n) <= mu_ig / (mu_ig + y_ig), y_ig, mu_ig**2 / y_ig)

    for model_cls, kwargs, y in [
        (eilers.GammaGAM, {"n_splines": 8, "link": "inverse"}, y_gam),
        (eilers.GammaGAM, {"n_splines": 8, "link": "identity"}, y_gam),
        (eilers.InvGaussGAM, {"n_splines": 8}, y_ig),
    ]:
        m = model_cls(**kwargs).gridsearch(x, y, lam=[0.1, 1.0, 10.0])
        preds = m.predict(x)
        assert np.all(np.isfinite(m.coef_))
        assert np.all(np.isfinite(preds)) and np.all(preds > 0.0)
        assert np.isfinite(m.statistics_["GCV"])
        assert np.isfinite(m.loglikelihood())
        ci = m.confidence_intervals(x, width=0.95)
        assert np.all(ci[:, 0] <= ci[:, 1])

    if RSCRIPT_PATH is not None:
        for fam_name, lnk_name, y, r_fam in [
            ("gamma", "inverse", y_gam, 'Gamma("inverse")'),
            ("gamma", "identity", y_gam, 'Gamma("identity")'),
            ("inverse_gaussian", "inv_squared", y_ig, 'inverse.gaussian("1/mu^2")'),
        ]:
            r = run_r(
                f"""
                x <- payload$x; y <- payload$y
                m <- glm(y ~ x, family={r_fam}, control=glm.control(epsilon=1e-12, maxit=100))
                cat(toJSON(list(coef=as.numeric(coef(m)), fitted=as.numeric(fitted(m)),
                                dev=deviance(m),
                                pear_scale=sum((y - fitted(m))^2 / m$family$variance(fitted(m))) / (length(y) - 2),
                                res_dev=as.numeric(residuals(m, type='deviance')),
                                res_pea=as.numeric(residuals(m, type='pearson'))),
                           auto_unbox=TRUE, digits=15))
                """,
                {"x": x, "y": y},
            )
            m_lin = eilers.GAMCore("l(0)", family=fam_name, link=lnk_name).fit(x, y)
            # Eilers uses a fixed sqrt(eps) ridge for pygam parity (~1e-6 rel diff on identity link).
            np.testing.assert_allclose(m_lin.coef_, [r["coef"][1], r["coef"][0]], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(m_lin.fitted(), r["fitted"], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(m_lin.deviance(), r["dev"], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(m_lin.scale_**2, r["pear_scale"], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(m_lin.residuals("deviance"), r["res_dev"], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(m_lin.residuals("pearson"), r["res_pea"], rtol=1e-5, atol=1e-6)
