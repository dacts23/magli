"""Differential parity tests against R mgcv 1.9.4 for audit fixes and v2.12.x features."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r, run_r_raw
from magli import eilers, wood

pytestmark = pytest.mark.skipif(
    RSCRIPT_PATH is None, reason="Rscript not installed."
)


def test_log_link_extreme_eta_scale_invariance_vs_mgcv():
    """Wood Gamma/Poisson/Gaussian(log) at |eta| >= 50 match R mgcv and stay scale-invariant."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 60)
    y5 = np.exp(5.0 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 60))
    y55 = y5 * np.exp(50.0)
    off50 = np.full(60, 50.0)

    r = run_r(
        """
        d <- data.frame(x = payload$x, y5 = payload$y5, y55 = payload$y55, off = payload$off)
        m5 <- gam(y5 ~ s(x, k = 8, bs = "cr"), data = d, family = Gamma(link = "log"), method = "REML")
        m55 <- gam(y55 ~ s(x, k = 8, bs = "cr"), data = d, family = Gamma(link = "log"), method = "REML")
        moff <- gam(y5 ~ s(x, k = 8, bs = "cr") + offset(off), data = d, family = Gamma(link = "log"), method = "REML")
        mp <- gam(round(y55) ~ s(x, k = 8, bs = "cr"), data = d, family = poisson(link = "log"), method = "REML")
        mg <- gam(y55 ~ s(x, k = 8, bs = "cr"), data = d, family = gaussian(link = "log"), method = "REML")
        cat(toJSON(list(
          g5_sp = as.numeric(m5$sp), g5_edf = sum(m5$edf), g5_dev = m5$deviance,
          g5_eta = as.numeric(predict(m5, type = "link")),
          g55_sp = as.numeric(m55$sp), g55_edf = sum(m55$edf), g55_dev = m55$deviance,
          g55_eta = as.numeric(predict(m55, type = "link")),
          g55_vc = as.matrix(m55$Vc), g55_sp_vcov = as.matrix(sp.vcov(m55)),
          goff_eta = as.numeric(predict(moff, type = "link")),
          goff_sp = as.numeric(moff$sp),
          p_eta = as.numeric(predict(mp, type = "link")), p_edf = sum(mp$edf),
          gl_eta = as.numeric(predict(mg, type = "link")), gl_edf = sum(mg$edf)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y5": y5, "y55": y55, "off": off50},
    )

    m5 = wood.GAMCore("s(0, k=8, bs='cr')", family="gamma", link="log").fit(x, y5)
    m55 = wood.GAMCore("s(0, k=8, bs='cr')", family="gamma", link="log").fit(x, y55)
    moff = wood.GAMCore("s(0, k=8, bs='cr')", family="gamma", link="log").fit(x, y5, offset=off50)

    # Exact scale invariance in magli itself
    assert np.isclose(m5._terms[0].sp[0], m55._terms[0].sp[0], rtol=1e-4)
    assert np.allclose(m55.predict(x, type="link") - 50.0, m5.predict(x, type="link"), atol=1e-5)
    assert np.allclose(moff.predict(x, type="link", offset=off50), m5.predict(x, type="link"), atol=1e-5)
    assert np.allclose(moff.predict(x, type="link"), m5.predict(x, type="link") - 50.0, atol=1e-5)

    # Parity vs R mgcv
    assert np.isclose(m55._terms[0].sp[0], r["g55_sp"], rtol=5e-2)
    assert np.isclose(m55.edf_, r["g55_edf"], atol=1e-2)
    assert np.isclose(m55.deviance(), r["g55_dev"], rtol=1e-5)
    assert np.allclose(m55.predict(x, type="link"), r["g55_eta"], atol=1e-3)
    assert np.allclose(moff.predict(x, type="link", offset=off50), r["goff_eta"], atol=1e-3)
    assert np.isclose(moff._terms[0].sp[0], r["goff_sp"], rtol=5e-2)

    # Poisson and Gaussian log links at eta ~ 55
    y55_int = np.round(y55)
    mp = wood.GAMCore("s(0, k=8, bs='cr')", family="poisson", link="log").fit(x, y55_int)
    mg = wood.GAMCore("s(0, k=8, bs='cr')", family="gaussian", link="log").fit(x, y55)
    assert np.allclose(mp.predict(x, type="link"), r["p_eta"], atol=1e-2)
    assert np.isclose(mp.edf_, r["p_edf"], atol=5e-2)
    assert np.allclose(mg.predict(x, type="link"), r["gl_eta"], atol=1e-2)
    assert np.isclose(mg.edf_, r["gl_edf"], atol=5e-2)

    # Eilers fixed-lam log-link matches scale-shifted fit to machine precision
    me5 = eilers.GammaGAM(n_splines=8, lam=1.0).fit(x, y5)
    me55 = eilers.GammaGAM(n_splines=8, lam=1.0).fit(x, y55)
    assert np.allclose(me55.predict(x, type="link") - 50.0, me5.predict(x, type="link"), atol=1e-6)


def test_bool_dataframe_column_vs_mgcv():
    """DataFrame bool column in f(flag) and s(x, by=flag) matches R logical column."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(14)
    x = np.linspace(0.0, 1.0, 80)
    flag = x > 0.5
    y = np.sin(2.0 * np.pi * x) + 1.2 * flag.astype(float) + rng.normal(0.0, 0.15, 80)
    df = pd.DataFrame({"x": x, "flag": flag})

    r = run_r(
        """
        d <- data.frame(x = payload$x, flag = as.logical(payload$flag), y = payload$y)
        mf <- gam(y ~ s(x, k = 8, bs = "cr") + flag, data = d, method = "REML")
        mb <- gam(y ~ s(x, by = as.factor(flag), k = 8, bs = "cr") + as.factor(flag), data = d, method = "REML")
        cat(toJSON(list(
          mf_fit = as.numeric(fitted(mf)),
          mf_edf = sum(mf$edf),
          mf_p = as.numeric(summary(mf)$p.coeff),
          mb_fit = as.numeric(fitted(mb)),
          mb_edf = sum(mb$edf),
          mb_sp = as.numeric(mb$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "flag": flag.astype(int), "y": y},
    )
    mf = wood.GAMCore("s(x, k=8, bs='cr') + f(flag)").fit(df, y)
    assert np.allclose(mf.fitted(), r["mf_fit"], atol=1e-4)
    assert np.isclose(mf.edf_, r["mf_edf"], atol=1e-2)
    assert np.allclose(mf.summary_dict()["p_coeff"], r["mf_p"], atol=1e-4)
    assert np.allclose(mf.partial_dependence(1, df), mf.predict(df, type="terms")[:, 0], atol=1e-12)

    mb = wood.GAMCore("s(x, by=flag, k=8, bs='cr') + f(flag)").fit(df, y)
    assert np.allclose(mb.fitted(), r["mb_fit"], atol=1e-3)
    assert np.isclose(mb.edf_, r["mb_edf"], atol=2e-2)
    assert np.allclose(sorted(mb.statistics_["sp"]), sorted(r["mb_sp"]), rtol=0.1)


def test_inv_squared_gamma_inv_poisson_sqrt_intervals_vs_mgcv():
    """Link-scale eta/se and response CI crossing eta=0 match R mgcv."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 40)
    y_ig = rng.wald(2.0 + 3.0 * x, 2.0)
    y_g = rng.gamma(shape=1.5, scale=1.0 / (0.2 + 0.5 * x) / 1.5)
    y_p = rng.poisson((0.35 + 2.0 * x) ** 2).astype(float)
    xp_g = np.array([-2.0, 0.0])
    xp_p = np.array([-0.1, 0.0])

    r = run_r(
        """
        d <- data.frame(x = payload$x, y_ig = payload$y_ig, y_g = payload$y_g, y_p = payload$y_p)
        m_ig <- gam(y_ig ~ s(x, k = 6, bs = "cr"), data = d,
                    family = inverse.gaussian(link = "1/mu^2"), method = "REML")
        p_ig <- predict(m_ig, type = "link", se.fit = TRUE)
        m_g <- gam(y_g ~ x, data = d, family = Gamma(link = "inverse"), method = "REML")
        p_g <- predict(m_g, newdata = data.frame(x = payload$xp_g), type = "link", se.fit = TRUE)
        m_p <- gam(y_p ~ x, data = d, family = poisson(link = "sqrt"), method = "REML")
        p_p <- predict(m_p, newdata = data.frame(x = payload$xp_p), type = "link", se.fit = TRUE)
        cat(toJSON(list(
          ig_eta = as.numeric(p_ig$fit), ig_se = as.numeric(p_ig$se.fit),
          g_eta = as.numeric(p_g$fit), g_se = as.numeric(p_g$se.fit),
          p_eta = as.numeric(p_p$fit), p_se = as.numeric(p_p$se.fit)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y_ig": y_ig, "y_g": y_g, "y_p": y_p, "xp_g": xp_g, "xp_p": xp_p},
    )

    m_ig = wood.GAMCore("s(0, k=6, bs='cr')", family="inverse_gaussian", link="inv_squared").fit(x, y_ig)
    eta_ig, se_ig = m_ig.predict(x, type="link", se_fit=True)
    assert np.allclose(eta_ig, r["ig_eta"], atol=1e-3)
    assert np.allclose(se_ig, r["ig_se"], atol=5e-3)
    ci_ig = m_ig.confidence_intervals(x, width=0.9999)
    assert not np.any(np.isnan(ci_ig[:, 1])) and np.all(ci_ig[:, 0] > 0.0)

    m_g = wood.GAMCore("l(0)", family="gamma", link="inverse").fit(x, y_g)
    eta_g, se_g = m_g.predict(xp_g, type="link", se_fit=True)
    assert np.allclose(eta_g, r["g_eta"], atol=1e-5)
    assert np.allclose(se_g, r["g_se"], atol=1e-4)

    m_p = wood.GAMCore("l(0)", family="poisson", link="sqrt").fit(x, y_p)
    eta_p, se_p = m_p.predict(xp_p, type="link", se_fit=True)
    assert np.allclose(eta_p, r["p_eta"], atol=1e-5)
    assert np.allclose(se_p, r["p_se"], atol=1e-5)
    ci_p = m_p.confidence_intervals(xp_p, width=0.999)
    assert np.all(ci_p[:, 0] >= 0.0)


def test_cp_tensors_concurvity_check_and_iterms_vs_mgcv():
    """te/ti(..., bs='cp'), concurvity, tied-grid check(), and iterms SE match R mgcv."""
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, (80, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * np.cos(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.15, 80)

    g = np.linspace(0.0, 1.0, 5)
    gx, gy = np.meshgrid(g, g)
    Xg = np.repeat(np.column_stack([gx.ravel(), gy.ravel()]), 4, axis=0)
    yg = rng.normal(0.0, 1.0, len(Xg))

    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        m_te <- gam(y ~ te(x0, x1, bs = "cp", k = 5), data = d, method = "REML")
        m_ti <- gam(y ~ s(x0, bs = "cp", k = 5) + s(x1, bs = "cp", k = 5) + ti(x0, x1, bs = "cp", k = 5),
                    data = d, method = "REML")
        m_mix <- gam(y ~ te(x0, x1, bs = c("cp", "cr"), k = 5), data = d, method = "REML")
        m_add <- gam(y ~ s(x0, k = 8, bs = "cr") + s(x1, k = 8, bs = "cr"), data = d, method = "REML")
        it1 <- predict(m_add, type = "iterms", se.fit = TRUE)
        it2 <- predict(m_add, type = "iterms", se.fit = TRUE, iterms.type = 2)
        dg <- data.frame(x0 = payload$gx0, x1 = payload$gx1, y = payload$gy)
        mg <- gam(y ~ te(x0, x1, k = 4), data = dg, method = "REML")
        kc <- k.check(mg)
        cat(toJSON(list(
          te_sp = as.numeric(m_te$sp), te_edf = sum(m_te$edf),
          te_fit = as.numeric(fitted(m_te)), te_dev = m_te$deviance, te_score = as.numeric(m_te$gcv.ubre),
          ti_sp = as.numeric(m_ti$sp), ti_edf = sum(m_ti$edf),
          ti_fit = as.numeric(fitted(m_ti)), ti_dev = m_ti$deviance,
          mix_sp = as.numeric(m_mix$sp), mix_edf = sum(m_mix$edf), mix_fit = as.numeric(fitted(m_mix)),
          conc_full = concurvity(m_add, full = TRUE),
          conc_pw = concurvity(m_add, full = FALSE),
          it1_se = as.matrix(it1$se.fit),
          it2_se = as.matrix(it2$se.fit),
          kc_ki = as.numeric(kc[, "k-index"])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": X[:, 0], "x1": X[:, 1], "y": y, "gx0": Xg[:, 0], "gx1": Xg[:, 1], "gy": yg},
    )

    with warnings.catch_warnings(record=True) as w_cp:
        warnings.simplefilter("always")
        m_te = wood.GAMCore("te(0, 1, bs='cp', k=5)", method="REML").fit(X, y)
        m_ti = wood.GAMCore("s(0, bs='cp', k=5) + s(1, bs='cp', k=5) + ti(0, 1, bs='cp', k=5)", method="REML").fit(X, y)
        m_mix = wood.GAMCore("te(0, 1, bs=['cp', 'cr'], k=5)", method="REML").fit(X, y)
    assert not any("reparameterization skipped" in str(w.message) for w in w_cp)
    assert np.allclose(m_te.fitted(), r["te_fit"], atol=1e-4)
    assert np.isclose(m_te.edf_, r["te_edf"], atol=1e-2)
    assert np.isclose(m_te.deviance(), r["te_dev"], atol=1e-4)
    assert np.isclose(m_te.statistics_["score"], r["te_score"], atol=1e-4)
    assert np.allclose(m_ti.fitted(), r["ti_fit"], atol=5e-4)
    assert np.isclose(m_ti.edf_, r["ti_edf"], atol=2e-2)
    assert np.allclose(m_mix.fitted(), r["mix_fit"], atol=1e-4)
    assert np.isclose(m_mix.edf_, r["mix_edf"], atol=1e-2)

    m_add = wood.GAMCore("s(0, k=8, bs='cr') + s(1, k=8, bs='cr')", method="REML").fit(X, y)
    assert np.allclose(m_add.concurvity(full=True), np.asarray(r["conc_full"]), atol=1e-5)
    c_pw = m_add.concurvity(full=False)
    for key in ("worst", "observed", "estimate"):
        assert np.allclose(c_pw[key], np.asarray(r["conc_pw"][key]), atol=1e-5)
    _, se1 = m_add.predict(X, type="iterms", se_fit=True)
    _, se2 = m_add.predict(X, type="iterms", se_fit=True, iterms_type=2)
    assert np.allclose(se1, np.asarray(r["it1_se"]), atol=1e-4)
    assert np.allclose(se2, np.asarray(r["it2_se"]), atol=1e-4)

    mg = wood.GAMCore("te(0, 1, k=4)", method="REML").fit(Xg, yg)
    kc_py = mg.check(Xg, yg, seed=0)
    # Both magli and mgcv avoid self-neighbor bias (k-index stays well above 0.85 on pure noise).
    assert kc_py["k_index"][0] > 0.85 and r["kc_ki"] > 0.85


def test_v2121_and_pml_and_zero_scale_vs_mgcv():
    """Verify P-ML cho_solve, zero-scale constant responses, healthy rank, anova, zero-w BIC, and gamma>1."""
    rng = np.random.default_rng(22)
    n = 120
    X = rng.uniform(0.0, 1.0, (n, 2))
    y_lin = np.sin(2.0 * np.pi * X[:, 0]) + 2.0 * X[:, 1] + rng.normal(0.0, 0.2, n)
    w = np.r_[np.ones(90), np.zeros(30)]
    x_s = np.linspace(0.0, 1.0, 15)
    y_s = rng.normal(size=15)
    g = np.tile(["a", "b", "c"], 20)[:60]
    X_by = np.column_stack([X[:60, 0], g])
    y_by = y_lin[:60]

    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y, w = payload$w)
        m_pml <- gam(y ~ s(x0, k = 10) + s(x1, k = 10), data = d, method = "P-ML")
        m_l0 <- gam(y ~ x0, data = d, method = "REML")
        m_s0 <- gam(y ~ s(x0, k = 10), data = d, method = "REML")
        an_fwd <- anova(m_l0, m_s0, test = "F")
        m_sub <- gam(y ~ x0, data = d[d$w > 0, ], method = "REML")
        ds <- data.frame(x = payload$xs, y = payload$ys)
        ms <- gam(y ~ s(x, k = 6, bs = "cr"), data = ds, method = "REML", gamma = 2.2)
        d_by <- data.frame(x = payload$xby, g = factor(payload$g), y = payload$yby)
        m_by <- gam(y ~ s(x, bs = "cc", by = g), data = d_by, select = TRUE,
                    sp = c(1, 2, 3), method = "REML")
        cat(toJSON(list(
          pml_sp = as.numeric(m_pml$sp), pml_edf = sum(m_pml$edf),
          pml_score = as.numeric(m_pml$gcv.ubre), pml_rank = m_pml$rank,
          pml_sp_vcov = as.matrix(sp.vcov(m_pml)),
          an_f = as.numeric(an_fwd$F[2]), an_p = as.numeric(an_fwd$`Pr(>F)`[2]),
          sub_ll = as.numeric(logLik(m_sub)), sub_bic = as.numeric(BIC(m_sub)),
          ms_edf = sum(ms$edf), ms_score = as.numeric(ms$gcv.ubre), ms_scale = ms$sig2,
          by_fit = as.numeric(fitted(m_by)), by_edf = sum(m_by$edf)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "x0": X[:, 0], "x1": X[:, 1], "y": y_lin, "w": w,
            "xs": x_s, "ys": y_s, "xby": X[:60, 0], "g": g.tolist(), "yby": y_by,
        },
    )

    m_pml = wood.GAMCore("s(0, k=10) + s(1, k=10)", method="P-ML").fit(X, y_lin)
    assert m_pml.statistics_["optimizer"]["rank"] == len(m_pml.coef_) == r["pml_rank"]
    assert np.isclose(m_pml.edf_, r["pml_edf"], atol=1e-2)
    assert np.isclose(m_pml.statistics_["score"], r["pml_score"], atol=1e-3)
    assert np.allclose(m_pml.sp_vcov(), np.asarray(r["pml_sp_vcov"]), rtol=5e-2, atol=1e-3)

    m_l0 = wood.GAMCore("l(0)", method="REML").fit(X, y_lin)
    m_s0 = wood.GAMCore("s(0, k=10)", method="REML").fit(X, y_lin)
    an_fwd = m_l0.anova(m_s0, test="F")
    an_rev = m_s0.anova(m_l0, test="F")
    assert np.isclose(an_fwd["f_stat"][1], r["an_f"], rtol=1e-2)
    assert np.isclose(an_rev["f_stat"][1], r["an_f"], rtol=1e-2)
    assert np.isclose(an_fwd["p_value"][1], r["an_p"], rtol=5e-2, atol=1e-8)

    m_zw = wood.GAMCore("l(0)", method="REML").fit(X, y_lin, weights=w)
    assert np.isclose(m_zw.loglikelihood(), r["sub_ll"], atol=1e-8)
    assert np.isclose(m_zw.bic(), r["sub_bic"], atol=1e-8)

    ms = wood.GAMCore("s(0, k=6, bs='cr')", method="REML", gamma=2.2).fit(x_s, y_s)
    assert np.isclose(ms.edf_, r["ms_edf"], atol=1e-2)
    assert np.isclose(ms.statistics_["score"], r["ms_score"], atol=1e-2)
    assert np.isclose(ms.scale_, r["ms_scale"], rtol=1e-2)

    m_by = wood.GAMCore("s(0, bs='cc', by=f(1), sp=[1.0, 2.0, 3.0])", select=True).fit(X_by, y_by)
    assert np.allclose(m_by.fitted(), r["by_fit"], atol=1e-4)
    assert np.isclose(m_by.edf_, r["by_edf"], atol=1e-3)

    mq = wood.GAMCore("s(0, k=6, bs='cr')", family="quasipoisson", method="REML").fit(
        np.linspace(0.0, 1.0, 40), np.zeros(40)
    )
    assert np.allclose(mq.fitted(), 0.0, atol=1e-10)
    assert np.isclose(mq.deviance(), 0.0, atol=1e-10)
    assert mq.scale_ == 0.0 and np.all(mq.statistics_["se"] == 0.0)
    # Document that both free-sp and fixed-sp R mgcv error in gam.reparam on all-zero quasipoisson.
    r_zero = run_r_raw(
        'gam(rep(0, 40) ~ s(x, k = 6, bs = "cr"), '
        'data = data.frame(x = seq(0, 1, length.out = 40)), '
        'family = quasipoisson(), method = "REML")'
    )
    assert r_zero["returncode"] != 0 and "gam.reparam" in r_zero["stderr"]


def test_v2120_posterior_simulation_and_multivariate_tp_vs_mgcv():
    """Verify posterior_samples, simultaneous_intervals, simulate across all 5 families and 2D tp/ts/fs."""
    rng = np.random.default_rng(101)
    n = 120
    X = rng.uniform(0.0, 1.0, (n, 2))
    eta = 0.6 * np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * np.cos(2.0 * np.pi * X[:, 1])
    y_g = eta + rng.normal(0.0, 0.25, n)
    trials = rng.integers(5, 15, size=n)
    y_b = rng.binomial(trials, expit(eta))
    y_p = rng.poisson(np.exp(0.8 + eta)).astype(float)
    y_gam = rng.gamma(shape=6.0, scale=np.exp(0.5 + 0.5 * eta) / 6.0)
    y_ig = rng.wald(np.exp(0.3 + 0.3 * eta), 12.0)

    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1,
                        y_g = payload$y_g, succ = payload$succ, fail = payload$fail,
                        y_p = payload$y_p, y_gam = payload$y_gam, y_ig = payload$y_ig)
        m_g <- gam(y_g ~ s(x0, x1, bs = "tp", k = 15), data = d, method = "REML")
        m_ts <- gam(y_g ~ s(x0, x1, bs = "ts", k = 15), data = d, method = "REML")
        m_b <- gam(cbind(succ, fail) ~ s(x0, x1, bs = "tp", k = 12), data = d,
                   family = binomial(), method = "REML")
        m_p <- gam(y_p ~ s(x0, x1, bs = "tp", k = 12), data = d,
                   family = poisson(), method = "REML")
        m_gam <- gam(y_gam ~ s(x0, x1, bs = "tp", k = 12), data = d,
                     family = Gamma(link = "log"), method = "REML")
        m_ig <- gam(y_ig ~ s(x0, x1, bs = "tp", k = 12), data = d,
                    family = inverse.gaussian(link = "log"), method = "REML")
        m_g2 <- gam(y_g ~ s(x0, k = 8) + s(x1, k = 8), data = d, method = "REML")
        cat(toJSON(list(
          g_fit = as.numeric(fitted(m_g)), g_edf = sum(m_g$edf), g_sig2 = m_g$sig2,
          g_se = as.numeric(predict(m_g, se.fit = TRUE)$se.fit),
          g_vc_se = as.numeric(predict(m_g, se.fit = TRUE, unconditional = TRUE)$se.fit),
          ts_fit = as.numeric(fitted(m_ts)), ts_edf = sum(m_ts$edf),
          b_mu = as.numeric(fitted(m_b)), b_se = as.numeric(predict(m_b, type = "link", se.fit = TRUE)$se.fit),
          p_mu = as.numeric(fitted(m_p)), p_se = as.numeric(predict(m_p, type = "link", se.fit = TRUE)$se.fit),
          gam_mu = as.numeric(fitted(m_gam)), gam_sig2 = m_gam$sig2,
          ig_mu = as.numeric(fitted(m_ig)), ig_sig2 = m_ig$sig2,
          g2_conc = concurvity(m_g2, full = TRUE),
          g2_kc = as.numeric(k.check(m_g)[, "k-index"])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "x0": X[:, 0], "x1": X[:, 1], "y_g": y_g,
            "succ": y_b, "fail": trials - y_b, "y_p": y_p, "y_gam": y_gam, "y_ig": y_ig,
        },
    )

    m_g = wood.GAMCore("s(0, 1, bs='tp', k=15)", method="REML").fit(X, y_g)
    m_ts = wood.GAMCore("s(0, 1, bs='ts', k=15)", method="REML").fit(X, y_g)
    assert np.allclose(m_g.fitted(), r["g_fit"], atol=1e-4)
    assert np.isclose(m_g.edf_, r["g_edf"], atol=1e-2)
    assert np.allclose(m_ts.fitted(), r["ts_fit"], atol=1e-4)
    assert np.isclose(m_ts.edf_, r["ts_edf"], atol=1e-2)

    # Posterior samples match R mgcv mean and Vp/Vc SEs
    draws_g = m_g.posterior_samples(X, n_draws=4000, seed=0)
    assert np.allclose(draws_g.mean(axis=0), r["g_fit"], atol=0.02)
    assert np.allclose(draws_g.std(axis=0), r["g_se"], rtol=0.08, atol=0.01)
    draws_vc = m_g.posterior_samples(X, n_draws=4000, unconditional=True, seed=1)
    assert np.allclose(draws_vc.std(axis=0), r["g_vc_se"], rtol=0.08, atol=0.01)
    sim_g = m_g.simulate(X, n_draws=3000, seed=2)
    assert np.allclose(sim_g.mean(axis=0), r["g_fit"], atol=0.03)
    assert np.isclose(np.mean(sim_g.var(axis=0)), r["g_sig2"] + float(np.mean(np.square(r["g_se"]))), rtol=0.08)

    # Non-Gaussian simulate() across binomial (array trials), poisson, gamma, inverse_gaussian
    m_b = wood.GAMCore("s(0, 1, bs='tp', k=12)", family="binomial", method="REML").fit(
        X, np.column_stack([y_b, trials - y_b])
    )
    sim_b = m_b.simulate(X, n_draws=2500, trials=trials, seed=3)
    assert np.allclose(sim_b.mean(axis=0), trials * np.asarray(r["b_mu"]), atol=0.4)

    m_p = wood.GAMCore("s(0, 1, bs='tp', k=12)", family="poisson", method="REML").fit(X, y_p)
    sim_p = m_p.simulate(X, n_draws=2500, seed=4)
    assert np.allclose(sim_p.mean(axis=0), r["p_mu"], rtol=0.12, atol=0.25)

    m_gam = wood.GAMCore("s(0, 1, bs='tp', k=12)", family="gamma", link="log", method="REML").fit(X, y_gam)
    sim_gam = m_gam.simulate(X, n_draws=2500, seed=5)
    assert np.allclose(sim_gam.mean(axis=0), r["gam_mu"], rtol=0.12, atol=0.15)
    assert np.isclose(m_gam.scale_, r["gam_sig2"], rtol=5e-2)

    m_ig = wood.GAMCore("s(0, 1, bs='tp', k=12)", family="inverse_gaussian", link="log", method="REML").fit(X, y_ig)
    sim_ig = m_ig.simulate(X, n_draws=2500, seed=6)
    assert np.allclose(sim_ig.mean(axis=0), r["ig_mu"], rtol=0.12, atol=0.15)
    assert np.isclose(m_ig.scale_, r["ig_sig2"], rtol=5e-2)

    # Simultaneous intervals contain pointwise mean and are strictly wider than pointwise CIs
    ci = m_g.confidence_intervals(X, width=0.95)
    si = m_g.simultaneous_intervals(X, width=0.95, n_draws=2000, seed=7)
    assert np.all(si[:, 0] <= ci[:, 0] + 1e-6) and np.all(si[:, 1] >= ci[:, 1] - 1e-6)

    # 2D tp check() and 2-smooth concurvity() vs R mgcv
    m_g2 = wood.GAMCore("s(0, k=8) + s(1, k=8)", method="REML").fit(X, y_g)
    assert np.allclose(m_g2.concurvity(full=True), np.asarray(r["g2_conc"]), atol=1e-5)
    kc = m_g.check(X, y_g, seed=0)
    assert np.isclose(kc["k_index"][0], r["g2_kc"], atol=0.2)


def test_laplace_warmstart_fletcher_model_matrix_and_fs_vs_mgcv():
    """Verify Vc/sp_vcov warm-start, zero-weight Fletcher scale, model_matrix(na.action), and bs='fs'."""
    rng = np.random.default_rng(77)
    n = 100
    x = rng.uniform(0.0, 1.0, n)
    eta = 0.7 * np.sin(2.0 * np.pi * x)
    y_bin = rng.binomial(1, expit(eta)).astype(float)
    y_pois = rng.poisson(np.exp(0.8 + eta)).astype(float)
    y_gam = rng.gamma(shape=6.0, scale=np.exp(0.4 + 0.5 * eta) / 6.0)
    y_ig = rng.wald(np.exp(0.3 + 0.3 * eta), 10.0)
    w_zw = np.ones(n)
    w_zw[0] = 0.0

    # model_matrix with NA row omitted
    x_na = x.copy()
    x_na[3] = np.nan
    y_na = eta + rng.normal(0.0, 0.2, n)
    y_na[3] = 0.0

    # bs='fs' dataset (xt='cr' and xt='ps')
    g_fs = np.tile(["a", "b", "c"], 34)[:n]
    y_fs = (
        np.sin(2.0 * np.pi * x)
        + np.where(g_fs == "a", 0.5, np.where(g_fs == "b", -0.3, 0.1))
        + np.where(g_fs == "a", 0.4, -0.2) * x
        + rng.normal(0.0, 0.2, n)
    )

    r = run_r(
        """
        d <- data.frame(x = payload$x, yb = payload$yb, yp = payload$yp,
                        yg = payload$yg, yig = payload$yig, w = payload$w)
        mb <- gam(yb ~ s(x, k = 8, bs = "cr"), data = d, family = binomial(), method = "REML")
        mp <- gam(yp ~ s(x, k = 8, bs = "cr"), data = d, family = poisson(), method = "REML")
        mg <- gam(yg ~ s(x, k = 8, bs = "cr"), data = d, family = Gamma(link = "log"), method = "REML")
        mig <- gam(yig ~ s(x, k = 8, bs = "cr"), data = d, family = inverse.gaussian(link = "log"), method = "REML")
        mg_zw <- gam(yg ~ s(x, k = 8, bs = "cr"), data = d, weights = w,
                     family = Gamma(link = "log"), method = "REML")
        mig_zw <- gam(yig ~ s(x, k = 8, bs = "cr"), data = d, weights = w,
                      family = inverse.gaussian(link = "log"), method = "REML")
        dna <- data.frame(x = payload$x, y = payload$y_na)
        mna <- gam(y ~ s(x, k = 8, bs = "cr"), data = dna, method = "REML")
        x_na_r <- payload$x; x_na_r[4] <- NA
        mm_na <- model.matrix(mna, newdata = data.frame(x = x_na_r), na.action = na.omit)
        dfs <- data.frame(x = payload$x, g = factor(payload$g_fs), y = payload$y_fs)
        mfs_cr <- gam(y ~ s(x, g, bs = "fs", xt = "cr", k = 6), data = dfs, method = "REML")
        mfs_ps <- gam(y ~ s(x, g, bs = "fs", xt = "ps", k = 6), data = dfs, method = "REML")
        cat(toJSON(list(
          mb_vc_se = as.numeric(predict(mb, type = "link", se.fit = TRUE, unconditional = TRUE)$se.fit),
          mb_spvc = as.matrix(sp.vcov(mb)),
          mp_vc_se = as.numeric(predict(mp, type = "link", se.fit = TRUE, unconditional = TRUE)$se.fit),
          mp_spvc = as.matrix(sp.vcov(mp)),
          mg_vc_se = as.numeric(predict(mg, type = "link", se.fit = TRUE, unconditional = TRUE)$se.fit),
          mg_spvc = as.matrix(sp.vcov(mg)),
          mig_vc_se = as.numeric(predict(mig, type = "link", se.fit = TRUE, unconditional = TRUE)$se.fit),
          mig_spvc = as.matrix(sp.vcov(mig)),
          mg_zw_sig2 = mg_zw$sig2, mig_zw_sig2 = mig_zw$sig2,
          mm_nrow = nrow(mm_na), mm_ncol = ncol(mm_na),
          fscr_fit = as.numeric(fitted(mfs_cr)), fscr_edf = sum(mfs_cr$edf),
          fscr_kc = as.numeric(k.check(mfs_cr)[, "k-index"]),
          fsps_fit = as.numeric(fitted(mfs_ps)), fsps_edf = sum(mfs_ps$edf),
          fsps_kc = as.numeric(k.check(mfs_ps)[, "k-index"])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "x": x, "yb": y_bin, "yp": y_pois, "yg": y_gam, "yig": y_ig,
            "w": w_zw, "y_na": y_na, "g_fs": g_fs.tolist(), "y_fs": y_fs,
        },
    )

    for fam, link, y_fam, vc_key, spvc_key in (
        ("binomial", "logit", y_bin, "mb_vc_se", "mb_spvc"),
        ("poisson", "log", y_pois, "mp_vc_se", "mp_spvc"),
        ("gamma", "log", y_gam, "mg_vc_se", "mg_spvc"),
        ("inverse_gaussian", "log", y_ig, "mig_vc_se", "mig_spvc"),
    ):
        m = wood.GAMCore("s(0, k=8, bs='cr')", family=fam, link=link, method="REML").fit(x, y_fam)
        _, se_vc = m.predict(x, type="link", se_fit=True, unconditional=True)
        assert np.allclose(se_vc, r[vc_key], rtol=2e-2, atol=5e-3)
        assert np.allclose(m.sp_vcov(), np.asarray(r[spvc_key]), rtol=5e-2, atol=5e-3)

    mg_zw = wood.GAMCore("s(0, k=8, bs='cr')", family="gamma", link="log", method="REML").fit(x, y_gam, weights=w_zw)
    mig_zw = wood.GAMCore("s(0, k=8, bs='cr')", family="inverse_gaussian", link="log", method="REML").fit(x, y_ig, weights=w_zw)
    assert np.isclose(mg_zw.scale_, r["mg_zw_sig2"], rtol=2e-2)
    assert np.isclose(mig_zw.scale_, r["mig_zw_sig2"], rtol=2e-2)

    mna = wood.GAMCore("s(0, k=8, bs='cr')", method="REML").fit(x, y_na)
    mm_na = mna.model_matrix(x_na, **{"na.action": "omit"})
    assert mm_na.shape == (r["mm_nrow"], r["mm_ncol"])

    X_fs = np.column_stack([x, g_fs])
    for xt, fit_k, edf_k, kc_k in (
        ("cr", "fscr_fit", "fscr_edf", "fscr_kc"),
        ("ps", "fsps_fit", "fsps_edf", "fsps_kc"),
    ):
        mfs = wood.GAMCore(f"s(0, f(1), bs='fs', xt='{xt}', k=6)", method="REML").fit(X_fs, y_fs)
        assert np.allclose(mfs.fitted(), r[fit_k], atol=1e-3)
        assert np.isclose(mfs.edf_, r[edf_k], atol=2e-2)
        kc = mfs.check(X_fs, y_fs, seed=0)
        assert np.isclose(kc["k_index"][0], r[kc_k], atol=0.15)
        unseen_pred = mfs.predict(np.array([[0.5, "unseen"]], dtype=object))
        assert np.isclose(unseen_pred[0], mfs.intercept_, atol=1e-12)


def test_bool_factor_by_fast_path_and_lingam_subclasses_vs_mgcv():
    """Verify bool-array _factor_by_mask fast path (s and te) and wood subclass models vs R mgcv."""
    rng = np.random.default_rng(88)
    n = 90
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    flag_b = x0 > 0.5
    y = (
        np.sin(2.0 * np.pi * x0) * np.where(flag_b, 1.5, -0.5)
        + 0.4 * np.cos(2.0 * np.pi * x1)
        + rng.normal(0.0, 0.15, n)
    )
    y_bin = rng.binomial(1, expit(1.2 * np.sin(2.0 * np.pi * x0))).astype(float)
    y_gam = rng.gamma(shape=8.0, scale=np.exp(0.5 + 0.6 * np.sin(2.0 * np.pi * x0)) / 8.0)

    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, flag = factor(as.logical(payload$flag)),
                        y = payload$y, yb = payload$yb, yg = payload$yg)
        ms <- gam(y ~ s(x0, by = flag, k = 8, bs = "cr") + flag, data = d, method = "REML")
        mt <- gam(y ~ te(x0, x1, by = flag, k = 4, bs = "cr") + flag, data = d, method = "REML")
        mb <- gam(yb ~ s(x0, k = 8, bs = "tp"), data = d, family = binomial(), method = "REML")
        mg <- gam(yg ~ s(x0, k = 8, bs = "tp"), data = d, family = Gamma(link = "log"), method = "REML")
        cat(toJSON(list(
          ms_sp = as.numeric(ms$sp), ms_fit = as.numeric(fitted(ms)), ms_edf = sum(ms$edf),
          ms_vp = as.matrix(ms$Vp), ms_terms = as.matrix(predict(ms, type = "terms")),
          mt_sp = as.numeric(mt$sp), mt_fit = as.numeric(fitted(mt)), mt_edf = sum(mt$edf),
          mt_vp = as.matrix(mt$Vp),
          mb_fit = as.numeric(fitted(mb)), mb_edf = sum(mb$edf),
          mg_fit = as.numeric(fitted(mg)), mg_edf = sum(mg$edf)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "flag": flag_b.astype(int), "y": y, "yb": y_bin, "yg": y_gam},
    )

    from magli.wood._terms import _factor_by_mask

    # Direct dtype=bool, object, and int mismatch checks on _factor_by_mask
    assert np.array_equal(_factor_by_mask(flag_b, np.bool_(True)), flag_b.astype(float))
    assert np.all(_factor_by_mask(flag_b.astype(int), np.bool_(True)) == 0.0)
    obj_b = np.array([False, True, None], dtype=object)
    m_obj = _factor_by_mask(obj_b, np.bool_(True))
    assert m_obj[0] == 0.0 and m_obj[1] == 1.0 and np.isnan(m_obj[2])

    # Homogeneous object matrix carrying bool + float + float
    X_obj = np.empty((n, 3), dtype=object)
    X_obj[:, 0] = x0
    X_obj[:, 1] = x1
    X_obj[:, 2] = flag_b

    ms = wood.GAMCore("s(0, by=2, k=8, bs='cr') + f(2)", method="REML").fit(X_obj, y)
    assert np.allclose(ms.fitted(), r["ms_fit"], atol=1e-4)
    assert np.isclose(ms.edf_, r["ms_edf"], atol=1e-2)
    assert np.allclose(sorted(ms.statistics_["sp"]), sorted(r["ms_sp"]), rtol=5e-2)
    assert np.allclose(np.diag(ms.vcov())[-1], np.asarray(r["ms_vp"])[0, 0], rtol=1e-2)
    assert np.allclose(ms.predict(X_obj, type="terms"), np.asarray(r["ms_terms"]), atol=1e-3)

    mt = wood.GAMCore("te(0, 1, by=2, k=4, bs='cr') + f(2)", method="REML").fit(X_obj, y)
    assert np.allclose(mt.fitted(), r["mt_fit"], atol=1e-3)
    assert np.isclose(mt.edf_, r["mt_edf"], atol=2e-2)
    assert np.allclose(sorted(mt.statistics_["sp"]), sorted(r["mt_sp"]), rtol=0.1)
    assert np.allclose(np.diag(mt.vcov())[-1], np.asarray(r["mt_vp"])[0, 0], rtol=2e-2)

    mb = wood.LogisticGAM(k=8, bs="tp", method="REML").fit(x0, y_bin)
    mg = wood.GammaGAM(k=8, bs="tp", method="REML").fit(x0, y_gam)
    assert repr(mb).startswith("LogisticGAM(") and repr(mg).startswith("GammaGAM(")
    assert np.allclose(mb.fitted(), r["mb_fit"], atol=1e-3)
    assert np.isclose(mb.edf_, r["mb_edf"], atol=2e-2)
    assert np.allclose(mg.fitted(), r["mg_fit"], atol=1e-3)
    assert np.isclose(mg.edf_, r["mg_edf"], atol=2e-2)


def test_ponytail_audit_fixes_vs_mgcv():
    """Verify numerical parity vs R mgcv 1.9.4 on all ponytail-audit edge cases."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 80)
    off = 1.2 * np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, 80)
    y_const = np.full(80, 2.0)

    x2 = np.linspace(0.0, 1.0, 100)
    mu2 = np.exp(1.0 + 0.5 * np.sin(2.0 * np.pi * x2))
    y_g1 = rng.gamma(shape=5.0, scale=mu2 / 5.0)
    y_g16 = y_g1 * 1e16
    y_g25 = y_g1 * 1e25
    y_ig1 = rng.wald(mean=mu2, scale=20.0)
    y_ig11 = y_ig1 * 1e11

    rng7 = np.random.default_rng(7)
    y_pois_noint = rng7.poisson(np.exp(0.5 + np.sin(2.0 * np.pi * x))).astype(float)
    y_gam_noint = rng7.gamma(shape=5.0, scale=np.exp(0.5 + np.sin(2.0 * np.pi * x)) / 5.0)
    x_lin = rng7.normal(0.0, 1.0, 80)
    y_an = np.sin(2.0 * np.pi * x) + 0.8 * x_lin + off + rng7.normal(0.0, 0.25, 80)

    n_multi = 300
    Xm = rng7.uniform(0.0, 1.0, (n_multi, 4))
    etam = (
        np.sin(2.0 * np.pi * Xm[:, 0])
        + 0.5 * np.cos(2.0 * np.pi * Xm[:, 1])
        + 0.3 * Xm[:, 2]
        - 0.4 * Xm[:, 3]
    )
    yb_m = rng7.binomial(1, expit(etam)).astype(float)
    yg_m = rng7.gamma(shape=6.0, scale=np.exp(0.5 + 0.5 * etam) / 6.0)

    r = run_r(
        """
        d1 <- data.frame(
          x = payload$x, off = payload$off, y_const = payload$y_const,
          y_pois_noint = payload$y_pois_noint, y_gam_noint = payload$y_gam_noint,
          x_lin = payload$x_lin, y_an = payload$y_an
        )
        d2 <- data.frame(
          x2 = payload$x2, y_g1 = payload$y_g1, y_g16 = payload$y_g16,
          y_g25 = payload$y_g25, y_ig1 = payload$y_ig1, y_ig11 = payload$y_ig11
        )
        dm <- data.frame(
          x0 = payload$Xm[, 1], x1 = payload$Xm[, 2],
          x2 = payload$Xm[, 3], x3 = payload$Xm[, 4],
          yb = payload$yb_m, yg = payload$yg_m
        )
        pack <- function(m) {
          sm <- summary(m)
          list(
            sp = as.numeric(m$sp),
            scale = as.numeric(m$sig2),
            dev = as.numeric(deviance(m)),
            dev_expl = as.numeric(sm$dev.expl),
            edf = as.numeric(sm$edf),
            stat = as.numeric(sm$s.table[, 3]),
            pval = as.numeric(sm$s.table[, 4]),
            se = as.numeric(sqrt(diag(m$Vp))),
            fit = as.numeric(fitted(m)),
            score = as.numeric(m$gcv.ubre),
            edf2 = if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc_diag = if (!is.null(m$Vc)) as.numeric(diag(m$Vc)) else NULL
          )
        }
        m_pois_co <- gam(y_const ~ s(x, k = 10, bs = "cr") + offset(off), data = d1, family = poisson(), method = "REML")
        m_gam_co  <- gam(y_const ~ s(x, k = 10, bs = "cr") + offset(off), data = d1, family = Gamma("log"), method = "GCV.Cp")
        m_qp_co   <- gam(y_const ~ s(x, k = 10, bs = "cr") + offset(off), data = d1, family = quasipoisson(), method = "GCV.Cp")

        m_g1  <- gam(y_g1 ~ s(x2, k = 8, bs = "cr"), data = d2, family = Gamma("log"), method = "REML")
        m_g16 <- gam(y_g16 ~ s(x2, k = 8, bs = "cr"), data = d2, family = Gamma("log"), method = "REML")
        m_g25 <- gam(y_g25 ~ s(x2, k = 8, bs = "cr"), data = d2, family = Gamma("log"), method = "REML")
        m_ig1  <- gam(y_ig1 ~ s(x2, k = 8, bs = "cr"), data = d2, family = inverse.gaussian("log"), method = "REML")
        m_ig11 <- gam(y_ig11 ~ s(x2, k = 8, bs = "cr"), data = d2, family = inverse.gaussian("log"), method = "REML")

        m_an1 <- gam(y_an ~ s(x, k = 8, bs = "cr") + offset(off), data = d1, method = "REML")
        m_an2 <- gam(y_an ~ s(x, k = 8, bs = "cr") + x_lin + offset(off), data = d1, method = "REML")
        an <- anova(m_an1, m_an2, test = "F")

        m_np <- gam(y_pois_noint ~ 0 + s(x, k = 8, bs = "cr"), data = d1, family = poisson(), method = "REML")
        m_ng <- gam(y_gam_noint ~ 0 + s(x, k = 8, bs = "cr"), data = d1, family = Gamma("log"), method = "REML")

        m_mb <- gam(yb ~ s(x0, k = 10, bs = "cr") + s(x1, k = 10, bs = "cr") + s(x2, k = 10, bs = "cr") + s(x3, k = 10, bs = "cr"),
                    data = dm, family = binomial(), method = "REML")
        m_mg <- gam(yg ~ s(x0, k = 10, bs = "cr") + s(x1, k = 10, bs = "cr") + s(x2, k = 10, bs = "cr") + s(x3, k = 10, bs = "cr"),
                    data = dm, family = Gamma("log"), method = "REML")

        cat(toJSON(list(
          pois_co = pack(m_pois_co),
          gam_co = pack(m_gam_co),
          qp_co = pack(m_qp_co),
          g1 = pack(m_g1),
          g16 = pack(m_g16),
          g25 = pack(m_g25),
          ig1 = pack(m_ig1),
          ig11 = pack(m_ig11),
          an = list(
            res_df = as.numeric(an$`Resid. Df`),
            res_dev = as.numeric(an$`Resid. Dev`),
            df = as.numeric(an$Df[2]),
            dev = as.numeric(an$Deviance[2]),
            f = as.numeric(an$F[2]),
            p = as.numeric(an$`Pr(>F)`[2])
          ),
          noint_p = pack(m_np),
          noint_g = pack(m_ng),
          multi_b = pack(m_mb),
          multi_g = pack(m_mg)
        ), digits = 16, auto_unbox = TRUE))
        """,
        payload={
            "x": x, "off": off, "y_const": y_const,
            "x2": x2, "y_g1": y_g1, "y_g16": y_g16, "y_g25": y_g25,
            "y_ig1": y_ig1, "y_ig11": y_ig11,
            "y_pois_noint": y_pois_noint, "y_gam_noint": y_gam_noint,
            "x_lin": x_lin, "y_an": y_an,
            "Xm": Xm, "yb_m": yb_m, "yg_m": yg_m,
        },
    )

    X_off = np.column_stack([x, off])
    # 1. Constant y + varying offset
    for fam, link, meth, key, check_vc in (
        ("poisson", "log", "REML", "pois_co", True),
        ("gamma", "log", "GCV.Cp", "gam_co", False),
        ("quasipoisson", "log", "GCV.Cp", "qp_co", False),
    ):
        m = wood.GAMCore("s(0, k=10, bs='cr') + offset(1)", family=fam, link=link, method=meth).fit(X_off, y_const)
        rr = r[key]
        assert m.statistics_["constant_response"] is False
        assert m.statistics_["zero_scale"] is False
        assert np.isclose(m.statistics_["sp"][0], rr["sp"], rtol=5e-2)
        assert np.isclose(m.scale_, rr["scale"], rtol=2e-2)
        assert np.isclose(m.deviance(), rr["dev"], rtol=1e-4)
        assert np.isclose(m.edf_, rr["edf"] + 1.0, atol=2e-2)
        assert np.isclose(m.statistics_["f_stat_per_term"][0], rr["stat"], rtol=5e-2)
        assert np.isclose(m.statistics_["p_values_per_term"][0], rr["pval"], atol=1e-6)
        assert np.isclose(m.statistics_["se"][-1], rr["se"][0], rtol=2e-2)
        if check_vc:
            assert m.statistics_["Vc"] is not None
            assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], atol=5e-2)

    # 2. Large-magnitude Gamma and Inverse Gaussian
    for cls, link, y_cur, key in (
        (wood.GammaGAM, "log", y_g1, "g1"),
        (wood.GammaGAM, "log", y_g16, "g16"),
        (wood.GammaGAM, "log", y_g25, "g25"),
        (wood.InvGaussGAM, "log", y_ig1, "ig1"),
        (wood.InvGaussGAM, "log", y_ig11, "ig11"),
    ):
        m = cls(k=8, bs="cr", link=link, method="REML").fit(x2, y_cur)
        rr = r[key]
        assert m.statistics_["zero_scale"] is False
        assert np.isclose(m.statistics_["sp"][0], rr["sp"], rtol=5e-2)
        assert np.isclose(m.scale_, rr["scale"], rtol=2e-2)
        assert np.isclose(m.deviance(), rr["dev"], rtol=1e-4)
        assert np.isclose(m.edf_, rr["edf"] + 1.0, atol=2e-2)
        assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], atol=5e-2)
        assert np.isclose(m.statistics_["f_stat_per_term"][0], rr["stat"], rtol=5e-2)
        assert np.isclose(m.statistics_["p_values_per_term"][0], rr["pval"], atol=1e-5)
        assert np.isclose(m.statistics_["se"][-1], rr["se"][0], rtol=2e-2)
        assert np.isclose(m.statistics_["Vc"][-1, -1], rr["vc_diag"][0], rtol=5e-2)

    # 3. ANOVA with matching offsets vs R mgcv::anova.gam()
    X_an = np.column_stack([x, x_lin, off])
    m_an1 = wood.GAMCore("s(0, k=8, bs='cr') + offset(2)", method="REML").fit(X_an, y_an)
    m_an2 = wood.GAMCore("s(0, k=8, bs='cr') + l(1) + offset(2)", method="REML").fit(X_an, y_an)
    an_py = m_an1.anova(m_an2, test="F")
    assert np.allclose(an_py["res_df"], r["an"]["res_df"], atol=5e-2)
    assert np.allclose(an_py["res_dev"], r["an"]["res_dev"], rtol=1e-4)
    assert np.isclose(an_py["df"][1], r["an"]["df"], atol=5e-2)
    assert np.isclose(an_py["deviance"][1], r["an"]["dev"], rtol=1e-3)
    assert np.isclose(an_py["f_stat"][1], r["an"]["f"], rtol=2e-2)
    assert np.isclose(an_py["p_value"][1], r["an"]["p"], rtol=5e-2, atol=1e-6)

    # 4. No-intercept non-Gaussian deviance explained (plot_diagnostics & summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for fam, link, y_n, key in (
        ("poisson", "log", y_pois_noint, "noint_p"),
        ("gamma", "log", y_gam_noint, "noint_g"),
    ):
        m = wood.GAMCore("s(0, k=8, bs='cr')", family=fam, link=link, fit_intercept=False, method="REML").fit(x, y_n)
        assert np.isclose(m.deviance_explained(), r[key]["dev_expl"], atol=1e-3)
        fig, axes = m.plot_diagnostics(x, y_n)
        assert f"Dev. expl.={r[key]['dev_expl'] * 100:.1f}%" in axes[3].get_title()
        plt.close(fig)

    # 5. Multi-term 4-smooth binomial & Gamma REML (warm-started PIRLS)
    for fam, link, y_m, key in (
        ("binomial", "logit", yb_m, "multi_b"),
        ("gamma", "log", yg_m, "multi_g"),
    ):
        m = wood.GAMCore(
            "s(0, k=10, bs='cr') + s(1, k=10, bs='cr') + s(2, k=10, bs='cr') + s(3, k=10, bs='cr')",
            family=fam, link=link, method="REML",
        ).fit(Xm, y_m)
        rr = r[key]
        assert np.allclose(m.fitted(), rr["fit"], rtol=2e-3, atol=2e-3)
        assert np.isclose(m.edf_, sum(rr["edf"]) + 1.0, atol=5e-2)
        assert np.isclose(m.statistics_["score"], rr["score"], rtol=1e-3, atol=1e-2)
        assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], atol=0.1)
        assert np.isclose(m.statistics_["Vc"][-1, -1], rr["vc_diag"][0], rtol=5e-2)


def test_ponytail_review_warmstart_edge_cases_vs_mgcv():
    """Verify separated 2-smooth binomial and non-canonical warm-started REML fits match R mgcv."""
    rng123 = np.random.default_rng(123)
    X2 = rng123.uniform(0.0, 1.0, (120, 2))
    y_sep2 = ((X2[:, 0] + 0.5 * X2[:, 1] + rng123.normal(0.0, 0.05, 120)) > 0.75).astype(float)
    x = np.linspace(0.0, 1.0, 100)
    y_gi = rng123.gamma(shape=4.0, scale=(1.5 + 1.2 * np.sin(2.0 * np.pi * x)) / 4.0)
    y_ps = rng123.poisson((1.5 + 0.8 * np.sin(2.0 * np.pi * x)) ** 2).astype(float)
    y_gau_inv = 1.0 / (0.8 + 0.4 * np.sin(2.0 * np.pi * x)) + rng123.normal(0.0, 0.05, 100)

    r = run_r(
        """
        d2 <- data.frame(x0 = payload$X2[, 1], x1 = payload$X2[, 2], y_sep2 = payload$y_sep2)
        d1 <- data.frame(x = payload$x, y_gi = payload$y_gi, y_ps = payload$y_ps, y_gau_inv = payload$y_gau_inv)
        pack <- function(m) {
          list(
            sp = as.numeric(m$sp),
            scale = as.numeric(m$sig2),
            dev = as.numeric(deviance(m)),
            edf = sum(m$edf),
            fit = as.numeric(fitted(m)),
            score = as.numeric(m$gcv.ubre),
            edf2 = if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc0 = if (!is.null(m$Vc)) as.numeric(diag(m$Vc)[1]) else NULL
          )
        }
        cat(toJSON(list(
          sep_2d_bin = pack(gam(y_sep2 ~ s(x0, k=8, bs="cr") + s(x1, k=8, bs="cr"), data=d2, family=binomial(), method="REML")),
          gamma_id   = pack(gam(y_gi ~ s(x, k=8, bs="cr"), data=d1, family=Gamma("identity"), method="REML")),
          pois_sqrt  = pack(gam(y_ps ~ s(x, k=8, bs="cr"), data=d1, family=poisson("sqrt"), method="REML")),
          gauss_inv  = pack(gam(y_gau_inv ~ s(x, k=8, bs="cr"), data=d1, family=gaussian("inverse"), method="REML"))
        ), digits = 16, auto_unbox = TRUE))
        """,
        payload={"X2": X2, "y_sep2": y_sep2, "x": x, "y_gi": y_gi, "y_ps": y_ps, "y_gau_inv": y_gau_inv},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ms = wood.GAMCore(
            "s(0, k=8, bs='cr') + s(1, k=8, bs='cr')", family="binomial", method="REML"
        ).fit(X2, y_sep2)
    assert np.allclose(ms.fitted(), r["sep_2d_bin"]["fit"], atol=1e-4)
    assert ms.deviance() < 1e-4

    for fam, link, y_cur, key in (
        ("gamma", "identity", y_gi, "gamma_id"),
        ("poisson", "sqrt", y_ps, "pois_sqrt"),
        ("gaussian", "inverse", y_gau_inv, "gauss_inv"),
    ):
        m = wood.GAMCore("s(0, k=8, bs='cr')", family=fam, link=link, method="REML").fit(x, y_cur)
        rr = r[key]
        assert m.statistics_["optimizer"]["success"] is True
        assert np.isclose(m.statistics_["sp"][0], rr["sp"], rtol=1e-3)
        assert np.isclose(m.scale_, rr["scale"], rtol=1e-4)
        assert np.isclose(m.deviance(), rr["dev"], rtol=1e-4)
        assert np.isclose(m.edf_, rr["edf"], atol=1e-3)
        assert np.allclose(m.fitted(), rr["fit"], atol=1e-4)
        assert np.isclose(m.statistics_["score"], rr["score"], atol=1e-4)
        assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], atol=1e-3)
        assert np.isclose(m.statistics_["Vc"][-1, -1], rr["vc0"], rtol=1e-3)

