"""R mgcv parity tests for non-canonical links and 2-column binomial responses."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import norm

import magli.eilers as eilers
import magli.wood as wood
from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family
from magli.wood._criteria import _setup_penalties
from magli.wood._pirls import _eval_wood_family_criterion


def _datasets():
    rng = np.random.default_rng(1234)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    f = 0.8 * np.sin(2.0 * np.pi * x)
    y_bp = rng.binomial(1, norm.cdf(-0.2 + 1.2 * f)).astype(float)
    y_bc = rng.binomial(1, 1.0 - np.exp(-np.exp(-0.4 + 1.0 * f))).astype(float)
    trials = rng.integers(5, 20, size=n).astype(float)
    succ = rng.binomial(trials.astype(int), 1.0 / (1.0 + np.exp(-(-0.1 + 1.1 * f)))).astype(float)
    fail = trials - succ
    y_ps = rng.poisson((2.0 + 0.8 * f) ** 2).astype(float)
    y_pi = rng.poisson(5.0 + 2.5 * f).astype(float)
    y_gl = np.exp(1.2 + 0.6 * f) + rng.normal(0.0, 0.35, size=n)
    y_gi = 1.0 / (0.5 + 0.25 * f) + rng.normal(0.0, 0.12, size=n)
    w = rng.uniform(0.6, 2.0, size=n)
    off = 0.1 * (x - 0.5)
    return {
        "x": x,
        "y_bp": y_bp,
        "y_bc": y_bc,
        "succ": succ,
        "fail": fail,
        "y2": np.column_stack([succ, fail]),
        "y_ps": y_ps,
        "y_pi": y_pi,
        "y_gl": y_gl,
        "y_gi": y_gi,
        "w": w,
        "off": off,
    }


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize(
    ("fam_name", "link_name", "y_key", "r_fam_expr", "method"),
    [
        ("binomial", "probit", "y_bp", 'binomial("probit")', "REML"),
        ("binomial", "probit", "y_bp", 'binomial("probit")', "ML"),
        ("binomial", "probit", "y_bp", 'binomial("probit")', "GCV.Cp"),
        ("binomial", "cloglog", "y_bc", 'binomial("cloglog")', "REML"),
        ("binomial", "cloglog", "y_bc", 'binomial("cloglog")', "ML"),
        ("binomial", "cloglog", "y_bc", 'binomial("cloglog")', "GCV.Cp"),
        ("poisson", "sqrt", "y_ps", 'poisson("sqrt")', "REML"),
        ("poisson", "sqrt", "y_ps", 'poisson("sqrt")', "ML"),
        ("poisson", "sqrt", "y_ps", 'poisson("sqrt")', "GCV.Cp"),
        ("poisson", "identity", "y_pi", 'poisson("identity")', "REML"),
        ("poisson", "identity", "y_pi", 'poisson("identity")', "ML"),
        ("poisson", "identity", "y_pi", 'poisson("identity")', "GCV.Cp"),
        ("gaussian", "log", "y_gl", 'gaussian("log")', "REML"),
        ("gaussian", "log", "y_gl", 'gaussian("log")', "ML"),
        ("gaussian", "log", "y_gl", 'gaussian("log")', "GCV.Cp"),
        ("gaussian", "inverse", "y_gi", 'gaussian("inverse")', "REML"),
        ("gaussian", "inverse", "y_gi", 'gaussian("inverse")', "ML"),
        ("gaussian", "inverse", "y_gi", 'gaussian("inverse")', "GCV.Cp"),
    ],
)
def test_wood_noncanonical_links_vs_mgcv(fam_name, link_name, y_key, r_fam_expr, method):
    d = _datasets()
    y = d[y_key]
    r = run_r(
        f"""
        x <- payload$x; y <- payload$y; w <- payload$w; off <- payload$off
        ctrl <- list(epsilon=1e-12, maxit=200)
        m <- gam(y ~ s(x, bs='cr', k=8), family={r_fam_expr}, method='{method}', control=ctrl)
        m_fix <- gam(y ~ s(x, bs='cr', k=8, sp=1.0), family={r_fam_expr}, weights=w, offset=off, method='{method}', control=ctrl)
        sm <- summary(m_fix)
        pack <- function(obj) list(
          sp = as.numeric(obj$sp),
          score = as.numeric(obj$gcv.ubre),
          edf = sum(obj$edf),
          scale = as.numeric(obj$sig2),
          dev = as.numeric(deviance(obj)),
          nulldev = as.numeric(obj$null.deviance),
          ll = as.numeric(logLik(obj)),
          aic = as.numeric(AIC(obj)),
          bic = as.numeric(BIC(obj)),
          fitted = as.numeric(fitted(obj)),
          Vp = unname(obj$Vp),
          Ve = unname(obj$Ve),
          Vc = if (is.null(obj$Vc)) NULL else unname(obj$Vc),
          sandwich = unname(mgcv:::gam.sandwich(obj)),
          res_dev = as.numeric(residuals(obj, type='deviance')),
          res_pea = as.numeric(residuals(obj, type='pearson')),
          # Compare against exact (y - mu) / mu.eta(eta) (matching stats::glm);
          # mgcv::gam.fit3 leaves a stale-iterate factor in obj$residuals.
          res_wrk = as.numeric((y - fitted(obj)) / obj$family$mu.eta(obj$linear.predictors))
        )
        cat(toJSON(list(free=pack(m), fix=pack(m_fix)), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "y": y, "w": d["w"], "off": d["off"]},
    )

    m_fix = wood.GAMCore(
        "s(0, bs='cr', k=8, sp=1.0)", family=fam_name, link=link_name, method=method
    ).fit(d["x"], y, weights=d["w"], offset=d["off"])
    perm = [*range(1, len(m_fix.coef_)), 0]
    rf = r["fix"]
    np.testing.assert_allclose(m_fix.fitted(offset=d["off"]), rf["fitted"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_fix.deviance(), rf["dev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.statistics_["null_deviance"], rf["nulldev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.edf_, rf["edf"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.scale_, rf["scale"], rtol=1e-6, atol=1e-8)
    if fam_name != "binomial":
        # R's dbinom rounds fractional weights inside logLik/AIC/BIC for binomial.
        np.testing.assert_allclose(m_fix.loglikelihood(), rf["ll"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(m_fix.aic(), rf["aic"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(m_fix.bic(), rf["bic"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_fix.statistics_["score"], rf["score"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        m_fix.statistics_["Vp"], np.asarray(rf["Vp"])[np.ix_(perm, perm)], rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        m_fix.statistics_["Ve"], np.asarray(rf["Ve"])[np.ix_(perm, perm)], rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        m_fix.vcov(sandwich=True),
        np.asarray(rf["sandwich"])[np.ix_(perm, perm)],
        rtol=1e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(m_fix.residuals("deviance"), rf["res_dev"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("pearson"), rf["res_pea"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("working"), rf["res_wrk"], rtol=1e-5, atol=1e-7)

    m_free = wood.GAMCore(
        "s(0, bs='cr', k=8)", family=fam_name, link=link_name, method=method
    ).fit(d["x"], y)
    rm = r["free"]
    np.testing.assert_allclose(m_free.statistics_["free_sp"], [rm["sp"]], rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(m_free.statistics_["score"], rm["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.edf_, rm["edf"], atol=2e-3)
    np.testing.assert_allclose(m_free.fitted(), rm["fitted"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(m_free.scale_, rm["scale"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(m_free.loglikelihood(), rm["ll"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.aic(), rm["aic"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(m_free.bic(), rm["bic"], rtol=1e-3, atol=1e-3)
    if fam_name == "gaussian":
        summ = m_free.summary()
        assert "t value" in summ and "F p-value" in summ
        if method == "GCV.Cp":
            assert "GCV" in summ and "UBRE" not in summ
    else:
        summ = m_free.summary()
        assert "z value" in summ and "Chi.sq" in summ
    if method in ("REML", "ML") and rm["Vc"] is not None:
        assert np.all(np.isfinite(m_free.vcov(unconditional=True)))
        assert np.all(np.isfinite(m_free.sp_vcov()))


@pytest.mark.parametrize(
    ("fam_name", "link_name", "y_key", "method"),
    [
        ("binomial", "probit", "y_bp", "REML"),
        ("binomial", "probit", "y_bp", "ML"),
        ("binomial", "probit", "y_bp", "GCV.CP"),
        ("binomial", "cloglog", "y_bc", "REML"),
        ("binomial", "cloglog", "y_bc", "GCV.CP"),
        ("poisson", "sqrt", "y_ps", "REML"),
        ("poisson", "sqrt", "y_ps", "ML"),
        ("poisson", "sqrt", "y_ps", "GCV.CP"),
        ("gaussian", "log", "y_gl", "REML"),
        ("gaussian", "log", "y_gl", "ML"),
        ("gaussian", "log", "y_gl", "GCV.CP"),
        ("gaussian", "inverse", "y_gi", "REML"),
        ("gaussian", "inverse", "y_gi", "GCV.CP"),
    ],
)
def test_noncanonical_analytic_gradient_matches_fd(fam_name, link_name, y_key, method):
    d = _datasets()
    y = d[y_key]
    x_2d = d["x"].reshape(-1, 1)
    model = wood.GAMCore("s(0, bs='cr', k=8)", family=fam_name, link=link_name, method=method)
    model._compile(x_2d)
    model._compute_coef_slices()
    X_t = model._build_model_matrix(x_2d)
    p = X_t.shape[1]
    S_list = []
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[s0:s1, s0:s1] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, [None], p)
    fam = resolve_family(fam_name, link_name)
    w = np.ones_like(y)
    off = np.zeros_like(y)
    rho = np.array([1.5])
    _, grad = _eval_wood_family_criterion(
        rho, X_t, y, w, off, len(y), method, 1.0, pen, fam, compute_grad=True
    )
    h = 1e-5
    fp = _eval_wood_family_criterion(
        rho + h, X_t, y, w, off, len(y), method, 1.0, pen, fam
    )[0]
    fm = _eval_wood_family_criterion(
        rho - h, X_t, y, w, off, len(y), method, 1.0, pen, fam
    )[0]
    fd = (fp - fm) / (2.0 * h)
    np.testing.assert_allclose(grad[0], fd, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_signed_newton_hessian_outlier_and_indefinite_safeguard():
    d = _datasets()
    y_out = d["y_gl"].copy()
    y_out[10] = 25.0  # Forces W_Newton < 0 on row 10 while H_N stays PD.
    r = run_r(
        """
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=8, sp=10.0), family=gaussian('log'), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(score=as.numeric(m$gcv.ubre), dev=as.numeric(deviance(m)), fitted=as.numeric(fitted(m))), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "y": y_out},
    )
    m = wood.GAMCore(
        "s(0, bs='cr', k=8, sp=10.0)", family="gaussian", link="log", method="REML"
    ).fit(d["x"], y_out)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m.fitted(), r["fitted"], rtol=1e-6, atol=1e-6)

    # Extreme outlier driving indefinite H_N must fall back cleanly without raising/NaN.
    y_extreme = d["y_gl"].copy()
    y_extreme[10] = 1e4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_ext = wood.GAMCore(
            "s(0, bs='cr', k=8)", family="gaussian", link="log", method="REML"
        ).fit(d["x"], y_extreme)
    assert np.all(np.isfinite(m_ext.coef_))
    assert np.isfinite(m_ext.statistics_["score"])


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_two_column_binomial_wood_and_eilers_vs_mgcv():
    d = _datasets()
    y2 = d["y2"].copy()
    y2_zero = y2.copy()
    y2_zero[0] = [0.0, 0.0]

    r = run_r(
        """
        x <- payload$x; s <- payload$succ; f <- payload$fail; w <- payload$w
        s0 <- s; f0 <- f; s0[1] <- 0; f0[1] <- 0
        ctrl <- list(epsilon=1e-12, maxit=200)
        pack <- function(m) list(
          sp = as.numeric(m$sp), score = as.numeric(m$gcv.ubre), edf = sum(m$edf),
          dev = as.numeric(deviance(m)), nulldev = as.numeric(m$null.deviance),
          ll = as.numeric(logLik(m)), aic = as.numeric(AIC(m)),
          fitted = as.numeric(fitted(m))
        )
        m_reml <- gam(cbind(s, f) ~ s(x, bs='cr', k=8), family=binomial(), method='REML', control=ctrl)
        m_ml <- gam(cbind(s, f) ~ s(x, bs='cr', k=8), family=binomial(), method='ML', control=ctrl)
        m_ubre <- gam(cbind(s, f) ~ s(x, bs='cr', k=8), family=binomial(), method='GCV.Cp', control=ctrl)
        m_w <- gam(cbind(s, f) ~ s(x, bs='cr', k=8, sp=1.0), family=binomial(), weights=w, method='REML', control=ctrl)
        m_z <- gam(cbind(s0, f0) ~ s(x, bs='cr', k=8, sp=1.0), family=binomial(), method='REML', control=ctrl)
        m_glm <- glm(cbind(s, f) ~ x, family=binomial(), control=glm.control(epsilon=1e-12))
        cat(toJSON(list(
          reml=pack(m_reml), ml=pack(m_ml), ubre=pack(m_ubre), w=pack(m_w), z=pack(m_z),
          glm=list(dev=as.numeric(deviance(m_glm)), ll=as.numeric(logLik(m_glm)), fitted=as.numeric(fitted(m_glm)))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "succ": d["succ"], "fail": d["fail"], "w": d["w"]},
    )

    for method, key in [("REML", "reml"), ("ML", "ml"), ("GCV.Cp", "ubre")]:
        m = wood.LogisticGAM(k=8, bs="cr", method=method).fit(d["x"], y2)
        rk = r[key]
        np.testing.assert_allclose(m.statistics_["free_sp"], [rk["sp"]], rtol=1e-2, atol=1e-4)
        np.testing.assert_allclose(m.statistics_["score"], rk["score"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m.edf_, rk["edf"], atol=1e-3)
        np.testing.assert_allclose(m.deviance(), rk["dev"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m.statistics_["null_deviance"], rk["nulldev"], rtol=1e-5)
        np.testing.assert_allclose(m.loglikelihood(), rk["ll"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m.aic(), rk["aic"], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(m.fitted(), rk["fitted"], rtol=1e-4, atol=1e-6)

    mw = wood.LogisticGAM(k=8, bs="cr", sp=1.0).fit(d["x"], y2, weights=d["w"])
    np.testing.assert_allclose(mw.deviance(), r["w"]["dev"], rtol=1e-6)
    np.testing.assert_allclose(mw.fitted(), r["w"]["fitted"], rtol=1e-6)
    w_int = np.array([1.0 if i % 2 == 0 else 2.0 for i in range(len(d["x"]))])
    r_wi = run_r(
        """
        m <- gam(cbind(payload$succ, payload$fail) ~ s(payload$x, bs='cr', k=8, sp=1.0),
                 family=binomial(), weights=payload$wi, method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(ll=as.numeric(logLik(m))), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "succ": d["succ"], "fail": d["fail"], "wi": w_int},
    )
    mwi = wood.LogisticGAM(k=8, bs="cr", sp=1.0).fit(d["x"], y2, weights=w_int)
    np.testing.assert_allclose(mwi.loglikelihood(), r_wi["ll"], rtol=1e-6)
    mwi_gs = wood.LogisticGAM(k=8, bs="cr").gridsearch(
        d["x"], y2, n_splines=[8], lam=[1.0], weights=w_int
    )
    np.testing.assert_allclose(mwi_gs.loglikelihood(), mwi.loglikelihood(), rtol=1e-12)
    mg_lin_fit = wood.GAMCore("l(0)", family="binomial").fit(d["x"], y2, weights=w_int)
    mg_lin_gs = wood.GAMCore("l(0)", family="binomial").gridsearch(
        d["x"], y2, weights=w_int
    )
    np.testing.assert_allclose(mg_lin_gs.loglikelihood(), mg_lin_fit.loglikelihood(), rtol=1e-12)

    mz = wood.LogisticGAM(k=8, bs="cr", sp=1.0).fit(d["x"], y2_zero)
    np.testing.assert_allclose(mz.deviance(), r["z"]["dev"], rtol=1e-6)
    assert np.isfinite(mz.loglikelihood())
    chk = mz.check(d["x"], y2_zero)
    assert "k_index" in chk
    assert np.isfinite(mz.score(d["x"], y2_zero))

    me_glm = eilers.GAMCore("l(0)", family="binomial").fit(d["x"], y2)
    np.testing.assert_allclose(me_glm.fitted(), r["glm"]["fitted"], rtol=1e-6)
    np.testing.assert_allclose(me_glm.deviance(), r["glm"]["dev"], rtol=1e-6)
    np.testing.assert_allclose(me_glm.loglikelihood(), r["glm"]["ll"], rtol=1e-6)

    me_gs = eilers.LogisticGAM(n_splines=8).gridsearch(d["x"], y2, lam=[0.1, 1.0, 10.0])
    assert np.all(np.isfinite(me_gs.predict(d["x"])))
    assert np.isfinite(me_gs.loglikelihood())
    me_w_fit = eilers.LogisticGAM(n_splines=8, lam=1.0).fit(d["x"], y2, weights=w_int)
    me_w_gs = eilers.LogisticGAM(n_splines=8).gridsearch(
        d["x"], y2, lam=[1.0], weights=w_int
    )
    np.testing.assert_allclose(me_w_gs.loglikelihood(), me_w_fit.loglikelihood(), rtol=1e-12)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize(
    ("fam_name", "link_name", "y_key", "r_fam_expr"),
    [
        ("binomial", "probit", "y_bp", 'binomial("probit")'),
        ("binomial", "cloglog", "y_bc", 'binomial("cloglog")'),
        ("poisson", "sqrt", "y_ps", 'poisson("sqrt")'),
        ("poisson", "identity", "y_pi", 'poisson("identity")'),
        ("gaussian", "log", "y_gl", 'gaussian("log")'),
        ("gaussian", "inverse", "y_gi", 'gaussian("inverse")'),
    ],
)
def test_eilers_noncanonical_links_and_gridsearch_vs_r(fam_name, link_name, y_key, r_fam_expr):
    d = _datasets()
    y = d[y_key]
    r = run_r(
        f"""
        x <- payload$x; y <- payload$y
        m <- glm(y ~ x, family={r_fam_expr}, control=glm.control(epsilon=1e-12))
        cat(toJSON(list(
          fitted=as.numeric(fitted(m)),
          dev=as.numeric(deviance(m)),
          ll=as.numeric(logLik(m))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "y": y},
    )
    me_glm = eilers.GAMCore("l(0)", family=fam_name, link=link_name).fit(d["x"], y)
    np.testing.assert_allclose(me_glm.fitted(), r["fitted"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(me_glm.deviance(), r["dev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(me_glm.loglikelihood(), r["ll"], rtol=1e-6, atol=1e-7)

    me_gs = eilers.LinGAM(n_splines=8, family=fam_name, link=link_name).gridsearch(
        d["x"], y, lam=[0.5, 2.0, 10.0]
    )
    ci = me_gs.confidence_intervals(d["x"], width=0.95)
    assert ci.shape == (len(d["x"]), 2)
    assert np.all(np.isfinite(ci)) and np.all(ci[:, 0] <= ci[:, 1])
    if fam_name == "gaussian":
        summ = me_gs.summary()
        assert "GCV" in summ and "UBRE" not in summ and "t value" in summ
    else:
        assert "UBRE" in me_gs.summary()


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_large_eta_links_vs_mgcv():
    """Fix 1: identity/sqrt/inverse links must not clip |eta| at 50."""
    rng = np.random.default_rng(42)
    n = 80
    x = np.linspace(0.0, 1.0, n)
    y_pi = rng.poisson(100.0 + 40.0 * np.sin(2.0 * np.pi * x)).astype(float)
    y_ps = rng.poisson((60.0 + 15.0 * np.sin(2.0 * np.pi * x)) ** 2).astype(float)
    y_gi = 1.0 / (80.0 + 30.0 * np.sin(2.0 * np.pi * x)) + rng.normal(0.0, 0.0005, n)

    r = run_r(
        """
        x <- payload$x; y_pi <- payload$y_pi; y_ps <- payload$y_ps; y_gi <- payload$y_gi
        ctrl <- list(epsilon=1e-12, maxit=200)
        pack <- function(m) list(
          sp=as.numeric(m$sp), score=as.numeric(m$gcv.ubre),
          edf=sum(m$edf), dev=as.numeric(deviance(m)), fitted=as.numeric(fitted(m))
        )
        m_pi <- gam(y_pi ~ s(x, bs='cr', k=8), family=poisson('identity'), method='REML', control=ctrl)
        m_ps <- gam(y_ps ~ s(x, bs='cr', k=8), family=poisson('sqrt'), method='REML', control=ctrl)
        m_gi <- gam(y_gi ~ s(x, bs='cr', k=8), family=gaussian('inverse'), method='REML', control=ctrl)
        g_pi <- glm(y_pi ~ x, family=poisson('identity'), control=glm.control(epsilon=1e-12))
        g_ps <- glm(y_ps ~ x, family=poisson('sqrt'), control=glm.control(epsilon=1e-12))
        w_gi <- rep(1e4, length(x))
        g_gi <- glm(y_gi ~ x, family=gaussian('inverse'), weights=w_gi, control=glm.control(epsilon=1e-12))
        cat(toJSON(list(
          pi=pack(m_pi), ps=pack(m_ps), gi=pack(m_gi),
          epi=list(dev=as.numeric(deviance(g_pi)), fitted=as.numeric(fitted(g_pi))),
          eps=list(dev=as.numeric(deviance(g_ps)), fitted=as.numeric(fitted(g_ps))),
          egi=list(dev=as.numeric(deviance(g_gi)), fitted=as.numeric(fitted(g_gi)))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": x, "y_pi": y_pi, "y_ps": y_ps, "y_gi": y_gi},
    )

    for fam, link, y, key in [
        ("poisson", "identity", y_pi, "pi"),
        ("poisson", "sqrt", y_ps, "ps"),
        ("gaussian", "inverse", y_gi, "gi"),
    ]:
        m = wood.GAMCore("s(0, bs='cr', k=8)", family=fam, link=link, method="REML").fit(x, y)
        rk = r[key]
        np.testing.assert_allclose(m.statistics_["free_sp"], [rk["sp"]], rtol=2e-2, atol=1e-10)
        np.testing.assert_allclose(m.statistics_["score"], rk["score"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.edf_, rk["edf"], atol=1e-3)
        np.testing.assert_allclose(m.deviance(), rk["dev"], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(m.fitted(), rk["fitted"], rtol=1e-5, atol=1e-8)

    # Analytic vs FD gradient for poisson("identity") at y ~ 100.
    m_pi = wood.GAMCore("s(0, bs='cr', k=8)", family="poisson", link="identity", method="REML").fit(x, y_pi)
    X = m_pi.model_matrix()
    p = X.shape[1]
    S0 = np.zeros((p, p))
    s0, s1 = m_pi._coef_slices[0]
    S0[s0:s1, s0:s1] = m_pi._terms[0].build_penalties()[0]
    pen = _setup_penalties([S0], [None], p)
    fam_pi = resolve_family("poisson", "identity")
    rho = np.array([np.log(0.05)])
    _, g_an = _eval_wood_family_criterion(
        rho, X, y_pi, np.ones(n), np.zeros(n), n, "REML", 1.0, pen, fam_pi, compute_grad=True
    )
    h = 1e-5
    gp = _eval_wood_family_criterion(rho + h, X, y_pi, np.ones(n), np.zeros(n), n, "REML", 1.0, pen, fam_pi)[0]
    gm = _eval_wood_family_criterion(rho - h, X, y_pi, np.ones(n), np.zeros(n), n, "REML", 1.0, pen, fam_pi)[0]
    np.testing.assert_allclose(g_an[0], (gp - gm) / (2.0 * h), rtol=1e-5, atol=1e-6)

    # Eilers |eta| > 50 parity vs R glm (weight gaussian('inverse') so W_F >> fixed pygam ridge sqrt(eps)).
    w_gi = np.full(n, 1e4)
    for fam, link, y, key, wt in [
        ("poisson", "identity", y_pi, "epi", None),
        ("poisson", "sqrt", y_ps, "eps", None),
        ("gaussian", "inverse", y_gi, "egi", w_gi),
    ]:
        me = eilers.GAMCore("l(0)", family=fam, link=link).fit(x, y, weights=wt)
        np.testing.assert_allclose(me.deviance(), r[key]["dev"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(me.fitted(), r[key]["fitted"], rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_twocol_weighted_reml_ml_and_re_gridsearch_vs_mgcv():
    """Fix 2: ls_sat must preserve binomial trial counts under extra weights."""
    d = _datasets()
    y2 = d["y2"]
    wi = np.array([1.0 if i % 2 == 0 else 2.0 for i in range(len(d["x"]))])
    r = run_r(
        """
        x <- payload$x; s <- payload$succ; f <- payload$fail; wi <- payload$wi
        ctrl <- list(epsilon=1e-12, maxit=200)
        pack <- function(m) list(
          sp=as.numeric(m$sp), score=as.numeric(m$gcv.ubre), edf=sum(m$edf),
          dev=as.numeric(deviance(m)), ll=as.numeric(logLik(m)), aic=as.numeric(AIC(m))
        )
        m_reml <- gam(cbind(s, f) ~ s(x, bs='cr', k=8), family=binomial(), weights=wi, method='REML', control=ctrl)
        m_ml <- gam(cbind(s, f) ~ s(x, bs='cr', k=8), family=binomial(), weights=wi, method='ML', control=ctrl)
        cat(toJSON(list(reml=pack(m_reml), ml=pack(m_ml)), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "succ": d["succ"], "fail": d["fail"], "wi": wi},
    )
    for method, key in [("REML", "reml"), ("ML", "ml")]:
        m = wood.LogisticGAM(k=8, bs="cr", method=method).fit(d["x"], y2, weights=wi)
        rk = r[key]
        np.testing.assert_allclose(m.statistics_["free_sp"], [rk["sp"]], rtol=1e-2, atol=1e-4)
        np.testing.assert_allclose(m.statistics_["score"], rk["score"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.edf_, rk["edf"], atol=1e-3)
        np.testing.assert_allclose(m.deviance(), rk["dev"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.loglikelihood(), rk["ll"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.aic(), rk["aic"], rtol=1e-4, atol=1e-4)

    # Also check LinGAM(bs='re') early-exit gridsearch preserves 2-col trial weights.
    groups = np.array([f"g{i % 4}" for i in range(len(d["x"]))])
    m_re_fit = wood.LinGAM(bs="re", family="binomial").fit(groups, y2, weights=wi)
    m_re_gs = wood.LinGAM(bs="re", family="binomial").gridsearch(groups, y2, weights=wi)
    np.testing.assert_allclose(m_re_gs.loglikelihood(), m_re_fit.loglikelihood(), rtol=1e-12)
    np.testing.assert_allclose(m_re_gs.statistics_["score"], m_re_fit.statistics_["score"], rtol=1e-12)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_cloglog_high_eta_offset_y0_vs_mgcv():
    """Fix 3: cloglog score must not clip 1 - mu at 1e-12 when y=0 sits at high eta."""
    rng = np.random.default_rng(1)
    n = 80
    x = np.linspace(0.0, 1.0, n)
    off = np.zeros(n)
    off[-1] = 6.0
    p = 1.0 - np.exp(-np.exp(-1.0 + 1.5 * x + off))
    y = rng.binomial(1, p).astype(float)
    y[-1] = 0.0

    off4 = np.zeros(n)
    off4[-1] = 4.0

    # At off[-1]=6, R stats::glm clips 1-mu and stalls; compare against R's exact BFGS MLE.
    # At off[-1]=4, compare the smooth REML fit directly against R mgcv::gam.
    r = run_r(
        """
        x <- payload$x; y <- payload$y; off <- payload$off; off4 <- payload$off4
        nll <- function(b) {
          eta <- b[1] + b[2] * x + off
          u <- exp(eta)
          -sum(ifelse(y == 1, log(-expm1(-u)), -u))
        }
        opt <- optim(c(0, 0), nll, method='BFGS', control=list(reltol=1e-14, maxit=500))
        eta_opt <- opt$par[1] + opt$par[2] * x + off
        mu_opt <- -expm1(-exp(eta_opt))
        m4 <- gam(y ~ s(x, bs='cr', k=8), family=binomial('cloglog'), offset=off4, method='REML',
                  control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(
          opt_dev=2 * opt$value, opt_coef=opt$par, opt_fitted=mu_opt,
          g4=list(
            sp=as.numeric(m4$sp), score=as.numeric(m4$gcv.ubre),
            dev=as.numeric(deviance(m4)), fitted=as.numeric(fitted(m4))
          )
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": x, "y": y, "off": off, "off4": off4},
    )
    m = wood.GAMCore("l(0)", family="binomial", link="cloglog").fit(x, y, offset=off)
    assert m.statistics_["optimizer"]["success"]
    X = m.model_matrix()
    eta = X @ m.coef_ + off
    u = np.exp(eta)
    sc_true = y * (u / (-np.expm1(-u))) - u
    assert float(np.max(np.abs(X.T @ sc_true))) < 1e-7
    np.testing.assert_allclose(m.deviance(), r["opt_dev"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose([m.coef_[1], m.coef_[0]], r["opt_coef"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m.fitted(offset=off), r["opt_fitted"], rtol=1e-6, atol=1e-6)

    m4 = wood.GAMCore("s(0, bs='cr', k=8)", family="binomial", link="cloglog", method="REML").fit(
        x, y, offset=off4
    )
    g4 = r["g4"]
    np.testing.assert_allclose(m4.statistics_["free_sp"], [g4["sp"]], rtol=2e-2, atol=1e-4)
    np.testing.assert_allclose(m4.statistics_["score"], g4["score"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m4.deviance(), g4["dev"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m4.fitted(offset=off4), g4["fitted"], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_gaussian_inverse_negative_y_with_zero_vs_mgcv():
    """Fix 4: gaussian('inverse') init_mu must keep the sign of y when replacing zeros."""
    rng = np.random.default_rng(7)
    n = 80
    x = np.linspace(0.0, 1.0, n)
    y_neg = -2.0 - np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    y_neg[0] = 0.0

    r = run_r(
        """
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=8), family=gaussian('inverse'), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(
          sp=as.numeric(m$sp), score=as.numeric(m$gcv.ubre), edf=sum(m$edf),
          dev=as.numeric(deviance(m)), fitted=as.numeric(fitted(m))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": x, "y": y_neg},
    )
    m = wood.GAMCore("s(0, bs='cr', k=8)", family="gaussian", link="inverse", method="REML").fit(x, y_neg)
    np.testing.assert_allclose(m.statistics_["free_sp"], [r["sp"]], rtol=2e-2, atol=1e-4)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.edf_, r["edf"], atol=1e-3)
    np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.fitted(), r["fitted"], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize("link_name", ["log", "inverse"])
def test_saturated_gaussian_noncanonical_reports_nan_tests_vs_mgcv(link_name):
    """Fix 5: saturated unknown-scale Wood fits must report NaN F/p instead of 0/1."""
    x = np.linspace(0.0, 1.0, 6)
    y = np.exp(1.0 + 0.5 * x) if link_name == "log" else 1.0 / (1.0 + 0.5 * x)
    # summary(mgcv::gam) errors on saturated non-identity Gaussian (NaN/Inf in sig2);
    # cross-check R stats::glm dispersion/p-values and mgcv residual df.
    r = run_r(
        f"""
        x <- payload$x; y <- payload$y
        g <- glm(y ~ poly(x, 5), family=gaussian('{link_name}'))
        sg <- summary(g)
        mg <- gam(y ~ s(x, bs='cr', k=6, fx=TRUE), family=gaussian('{link_name}'))
        cat(toJSON(list(
          glm_disp_na=is.nan(sg$dispersion) || is.na(sg$dispersion),
          glm_p_all_na=all(is.na(sg$coefficients[, 4])),
          gam_df_res=as.numeric(mg$df.residual)
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": x, "y": y},
    )
    assert r["glm_disp_na"] and r["glm_p_all_na"]
    assert abs(float(r["gam_df_res"])) < 1e-12
    m = wood.GAMCore("s(0, bs='cr', k=6, sp=0.0)", family="gaussian", link=link_name).fit(x, y)
    assert np.isnan(m.scale_)
    assert np.isnan(m.statistics_["f_stat_per_term"][0])
    assert np.isnan(m.statistics_["p_values_per_term"][0])
    assert m.statistics_["ref_df_per_term"][0] == 0.0


def test_twocol_check_plot_validation_and_lingam_plot_scale():
    """Fixes 6 & 7: validate 2-col weights, reuse training weights, and plot response scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = _datasets()
    y2 = d["y2"]
    wi = np.array([1.0 if i % 2 == 0 else 3.0 for i in range(len(d["x"]))])
    mw = wood.LogisticGAM(k=8, bs="cr", sp=1.0).fit(d["x"], y2, weights=wi)

    chk_no_w = mw.check(d["x"], y2)
    chk_with_w = mw.check(d["x"], y2, weights=wi)
    np.testing.assert_allclose(chk_no_w["k_index"], chk_with_w["k_index"], rtol=1e-12)

    bad_w = np.ones(len(d["x"]))
    bad_w[0] = -5.0
    with pytest.raises(ValueError):
        mw.check(d["x"], y2, weights=bad_w)
    with pytest.raises(ValueError):
        mw.plot_diagnostics(d["x"], y2, weights=bad_w)
    with pytest.raises(ValueError):
        mw.plot_diagnostics(d["x"], y2, weights=np.ones(len(d["x"]) + 1))

    fig, axes = mw.plot_decomposition(d["x"], y2)
    try:
        line = axes[2].lines[0]
        x_grid = line.get_xdata()
        y_line = line.get_ydata()
        assert np.all((y_line >= 0.0) & (y_line <= 1.0))
        np.testing.assert_allclose(y_line, mw.predict(x_grid), rtol=1e-12)
    finally:
        plt.close(fig)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize(
    ("link_name", "y_key", "r_fam_expr"),
    [
        ("log", "y_gl", 'gaussian("log")'),
        ("inverse", "y_gi", 'gaussian("inverse")'),
    ],
)
@pytest.mark.parametrize("method", ["REML", "ML", "GCV.Cp"])
def test_gaussian_noncanonical_fixed_scale_vs_mgcv(link_name, y_key, r_fam_expr, method):
    """Fix 9: fixed scale=2.0 on gaussian('log'/'inverse') across REML/ML/UBRE."""
    d = _datasets()
    y = d[y_key]
    r = run_r(
        f"""
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=8), family={r_fam_expr}, scale=2.0, method='{method}',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(
          sp=as.numeric(m$sp), score=as.numeric(m$gcv.ubre), edf=sum(m$edf),
          ll=as.numeric(logLik(m)), aic=as.numeric(AIC(m)), dev=as.numeric(deviance(m))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "y": y},
    )
    m = wood.GAMCore(
        "s(0, bs='cr', k=8)", family="gaussian", link=link_name, scale=2.0, method=method
    ).fit(d["x"], y)
    assert not m.statistics_["scale_estimated"]
    assert m.scale_ == 2.0
    if method == "GCV.Cp":
        assert "UBRE" in m.statistics_
    np.testing.assert_allclose(m.statistics_["free_sp"], [r["sp"]], rtol=2e-2, atol=1e-4)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.edf_, r["edf"], atol=1e-3)
    np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.loglikelihood(), r["ll"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.aic(), r["aic"], rtol=1e-4, atol=1e-4)
