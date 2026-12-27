"""R mgcv parity and edge-case tests for Gamma, InverseGaussian, and quasi families."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import magli.wood as wood
from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family
from magli.wood._criteria import _setup_penalties
from magli.wood._pirls import _eval_wood_family_criterion


def _r_invgauss(rng: np.random.Generator, mu: np.ndarray, lam: float) -> np.ndarray:
    """Sample Inverse Gaussian via Michael-Schucany-Haas."""
    v = rng.normal(size=len(mu)) ** 2
    y = mu + (mu**2 * v) / (2.0 * lam) - (mu / (2.0 * lam)) * np.sqrt(
        4.0 * mu * lam * v + mu**2 * v**2
    )
    u = rng.uniform(size=len(mu))
    return np.where(u <= mu / (mu + y), y, mu**2 / y)


def _datasets():
    rng = np.random.default_rng(2026)
    n = 140
    x = np.linspace(0.0, 1.0, n)
    f = 0.45 * np.sin(2.0 * np.pi * x)
    # Gamma data with clear curvature so sp stays finite and identifiable
    y_gam = rng.gamma(shape=6.0, scale=np.exp(0.9 + 0.9 * f) / 6.0)
    # Inverse Gaussian with clear curvature for all 4 links
    mu_ig = 1.0 / np.sqrt(1.5 + 1.1 * f)
    y_ig = _r_invgauss(rng, mu_ig, lam=12.0)
    # Overdispersed quasibinomial (10 trials/row) & quasipoisson
    trials = np.full(n, 10.0)
    p_true = 1.0 / (1.0 + np.exp(-(-0.1 + 1.4 * f)))
    # Beta-binomial-like overdispersion
    alpha_b = 4.0 * p_true
    beta_b = 4.0 * (1.0 - p_true)
    p_row = rng.beta(alpha_b, beta_b)
    succ = rng.binomial(trials.astype(int), p_row).astype(float)
    fail = trials - succ
    y_qb_bin = rng.binomial(1, p_true).astype(float)
    mu_qp = np.exp(0.8 + 1.2 * f)
    # Negative-binomial-like overdispersed Poisson
    y_qp = rng.poisson(rng.gamma(shape=3.0, scale=mu_qp / 3.0)).astype(float)
    w = rng.uniform(0.6, 2.0, size=n)
    off = 0.08 * (x - 0.5)
    return {
        "x": x,
        "f": f,
        "y_gam": y_gam,
        "y_ig": y_ig,
        "succ": succ,
        "fail": fail,
        "y2": np.column_stack([succ, fail]),
        "y_qb_bin": y_qb_bin,
        "y_qp": y_qp,
        "w": w,
        "off": off,
    }


def _pack_r_script(r_fam_expr: str, method: str, extra_args: str = "") -> str:
    return f"""
    x <- payload$x; y <- payload$y; w <- payload$w; off <- payload$off
    ctrl <- list(epsilon=1e-12, maxit=200)
    m <- gam(y ~ s(x, bs='cr', k=8), family={r_fam_expr}, method='{method}'{extra_args}, control=ctrl)
    m_fix <- gam(y ~ s(x, bs='cr', k=8, sp=5.0), family={r_fam_expr}, weights=w, offset=off, method='{method}'{extra_args}, control=ctrl)
    pack <- function(obj, wt, oof) {{
      sm <- summary(obj)
      sv <- tryCatch(mgcv::sp.vcov(obj), error=function(e) NULL)
      eta <- obj$linear.predictors
      mu <- fitted(obj)
      list(
        sp = as.numeric(obj$sp),
        score = as.numeric(obj$gcv.ubre),
        edf = sum(obj$edf),
        edf2 = if (is.null(obj$edf2)) NULL else sum(obj$edf2),
        scale = as.numeric(obj$sig2),
        reml_scale = if (is.null(obj$reml.scale)) NULL else as.numeric(obj$reml.scale),
        dev = as.numeric(deviance(obj)),
        nulldev = as.numeric(obj$null.deviance),
        ll = as.numeric(logLik(obj)),
        aic = as.numeric(AIC(obj)),
        bic = as.numeric(BIC(obj)),
        fitted = as.numeric(mu),
        Vp = unname(obj$Vp),
        Ve = unname(obj$Ve),
        Vc = if (is.null(obj$Vc)) NULL else unname(obj$Vc),
        sp_vcov = if (is.null(sv)) NULL else unname(as.matrix(sv)),
        sandwich = unname(mgcv:::gam.sandwich(obj)),
        hat = as.numeric(obj$hat),
        res_dev = as.numeric(residuals(obj, type='deviance')),
        res_pea = as.numeric(residuals(obj, type='pearson')),
        res_sp = as.numeric(residuals(obj, type='scaled.pearson')),
        res_rsp = as.numeric(residuals(obj, type='response')),
        res_wrk = as.numeric((y - mu) / obj$family$mu.eta(eta)),
        p_table = unname(as.matrix(sm$p.table)),
        s_table = unname(as.matrix(sm$s.table)),
        p_col = colnames(sm$p.table)[3],
        s_col = colnames(sm$s.table)[3],
        dev_expl = as.numeric(sm$dev.expl)
      )
    }}
    cat(toJSON(list(free=pack(m, rep(1, length(y)), rep(0, length(y))),
                    fix=pack(m_fix, w, off)), auto_unbox=TRUE, digits=15, na="string"))
    """


def _is_na(v) -> bool:
    return v is None or (isinstance(v, str) and v in ("NA", "NaN"))


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize(
    ("fam_name", "link_name", "y_key", "r_fam_expr", "method"),
    [
        ("gamma", "log", "y_gam", 'Gamma("log")', "REML"),
        ("gamma", "log", "y_gam", 'Gamma("log")', "ML"),
        ("gamma", "log", "y_gam", 'Gamma("log")', "GCV.Cp"),
        ("gamma", "inverse", "y_gam", 'Gamma("inverse")', "REML"),
        ("gamma", "inverse", "y_gam", 'Gamma("inverse")', "ML"),
        ("gamma", "inverse", "y_gam", 'Gamma("inverse")', "GCV.Cp"),
        ("gamma", "identity", "y_gam", 'Gamma("identity")', "REML"),
        ("gamma", "identity", "y_gam", 'Gamma("identity")', "ML"),
        ("gamma", "identity", "y_gam", 'Gamma("identity")', "GCV.Cp"),
        ("inverse_gaussian", "inv_squared", "y_ig", 'inverse.gaussian("1/mu^2")', "REML"),
        ("inverse_gaussian", "inv_squared", "y_ig", 'inverse.gaussian("1/mu^2")', "ML"),
        ("inverse_gaussian", "inv_squared", "y_ig", 'inverse.gaussian("1/mu^2")', "GCV.Cp"),
        ("inverse_gaussian", "log", "y_ig", 'inverse.gaussian("log")', "REML"),
        ("inverse_gaussian", "log", "y_ig", 'inverse.gaussian("log")', "ML"),
        ("inverse_gaussian", "log", "y_ig", 'inverse.gaussian("log")', "GCV.Cp"),
        ("inverse_gaussian", "inverse", "y_ig", 'inverse.gaussian("inverse")', "REML"),
        ("inverse_gaussian", "inverse", "y_ig", 'inverse.gaussian("inverse")', "ML"),
        ("inverse_gaussian", "inverse", "y_ig", 'inverse.gaussian("inverse")', "GCV.Cp"),
        ("inverse_gaussian", "identity", "y_ig", 'inverse.gaussian("identity")', "REML"),
        ("inverse_gaussian", "identity", "y_ig", 'inverse.gaussian("identity")', "ML"),
        ("inverse_gaussian", "identity", "y_ig", 'inverse.gaussian("identity")', "GCV.Cp"),
        ("quasibinomial", "logit", "y_qb_bin", 'quasibinomial("logit")', "REML"),
        ("quasibinomial", "logit", "y_qb_bin", 'quasibinomial("logit")', "ML"),
        ("quasibinomial", "logit", "y_qb_bin", 'quasibinomial("logit")', "GCV.Cp"),
        ("quasibinomial", "probit", "y_qb_bin", 'quasibinomial("probit")', "REML"),
        ("quasibinomial", "probit", "y_qb_bin", 'quasibinomial("probit")', "GCV.Cp"),
        ("quasibinomial", "cloglog", "y_qb_bin", 'quasibinomial("cloglog")', "REML"),
        ("quasibinomial", "cloglog", "y_qb_bin", 'quasibinomial("cloglog")', "GCV.Cp"),
        ("quasipoisson", "log", "y_qp", 'quasipoisson("log")', "REML"),
        ("quasipoisson", "log", "y_qp", 'quasipoisson("log")', "ML"),
        ("quasipoisson", "log", "y_qp", 'quasipoisson("log")', "GCV.Cp"),
        ("quasipoisson", "sqrt", "y_qp", 'quasipoisson("sqrt")', "REML"),
        ("quasipoisson", "sqrt", "y_qp", 'quasipoisson("sqrt")', "GCV.Cp"),
        ("quasipoisson", "identity", "y_qp", 'quasipoisson("identity")', "REML"),
        ("quasipoisson", "identity", "y_qp", 'quasipoisson("identity")', "GCV.Cp"),
    ],
)
def test_wood_unknown_scale_and_quasi_matrix_vs_mgcv(
    fam_name, link_name, y_key, r_fam_expr, method
):
    d = _datasets()
    y = d[y_key]
    r = run_r(
        _pack_r_script(r_fam_expr, method),
        {"x": d["x"], "y": y, "w": d["w"], "off": d["off"]},
    )
    is_quasi = fam_name.startswith("quasi")

    # 1. Fixed sp with weights and offset
    m_fix = wood.GAMCore(
        "s(0, bs='cr', k=8, sp=5.0)", family=fam_name, link=link_name, method=method
    ).fit(d["x"], y, weights=d["w"], offset=d["off"])
    rf = r["fix"]
    perm = [*range(1, len(m_fix.coef_)), 0]

    np.testing.assert_allclose(m_fix.fitted(offset=d["off"]), rf["fitted"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_fix.deviance(), rf["dev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.statistics_["null_deviance"], rf["nulldev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.edf_, rf["edf"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.scale_, rf["scale"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_fix.statistics_["score"], rf["score"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        m_fix.statistics_["Vp"], np.asarray(rf["Vp"])[np.ix_(perm, perm)], rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        m_fix.statistics_["Ve"], np.asarray(rf["Ve"])[np.ix_(perm, perm)], rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        m_fix.vcov(sandwich=True),
        np.asarray(rf["sandwich"])[np.ix_(perm, perm)],
        rtol=1e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(m_fix.influence(), rf["hat"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("deviance"), rf["res_dev"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("pearson"), rf["res_pea"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("scaled.pearson"), rf["res_sp"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("response"), rf["res_rsp"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_fix.residuals("working"), rf["res_wrk"], rtol=1e-5, atol=1e-7)

    if is_quasi:
        assert _is_na(rf["ll"]) and np.isnan(m_fix.loglikelihood())
        assert _is_na(rf["aic"]) and np.isnan(m_fix.aic())
        assert _is_na(rf["bic"]) and np.isnan(m_fix.bic())
    else:
        np.testing.assert_allclose(m_fix.loglikelihood(), rf["ll"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(m_fix.aic(), rf["aic"], rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(m_fix.bic(), rf["bic"], rtol=1e-6, atol=1e-5)

    if method in ("REML", "ML"):
        assert m_fix.statistics_["reml_scale"] is not None
        np.testing.assert_allclose(
            m_fix.statistics_["reml_scale"], rf["reml_scale"], rtol=1e-5, atol=1e-7
        )
        sv_fix = m_fix.sp_vcov()
        assert sv_fix is not None and sv_fix.shape == (1, 1)
        np.testing.assert_allclose(
            sv_fix, np.atleast_2d(rf["sp_vcov"]), rtol=1e-3, atol=1e-5
        )
    else:
        assert m_fix.sp_vcov() is None

    # 2. Free sp optimization
    m_free = wood.GAMCore(
        "s(0, bs='cr', k=8)", family=fam_name, link=link_name, method=method
    ).fit(d["x"], y)
    rm = r["free"]
    sp_r = float(rm["sp"])
    sp_py = float(m_free.statistics_["free_sp"][0])
    # On bimodal GCV surfaces, magli's multistart can find a strictly lower minimum
    # than R mgcv's single start (e.g. quasipoisson/identity: 1.7325 vs 1.7376).
    if sp_r < 1e4 and sp_py >= 1e4 and m_free.statistics_["score"] < rm["score"] - 1e-5:
        m_at_r = wood.GAMCore(
            f"s(0, bs='cr', k=8, sp={sp_r!r})",
            family=fam_name,
            link=link_name,
            method=method,
        ).fit(d["x"], y)
        np.testing.assert_allclose(m_at_r.statistics_["score"], rm["score"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(m_at_r.edf_, rm["edf"], atol=1e-4)
        np.testing.assert_allclose(m_at_r.fitted(), rm["fitted"], rtol=1e-5, atol=1e-6)
        return
    # Huge sp means pure linear plateau where exact sp value is flat.
    if sp_r < 1e4:
        np.testing.assert_allclose(sp_py, sp_r, rtol=2e-2, atol=1e-3)
    np.testing.assert_allclose(m_free.statistics_["score"], rm["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.edf_, rm["edf"], atol=3e-3)
    np.testing.assert_allclose(m_free.fitted(), rm["fitted"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(m_free.scale_, rm["scale"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(m_free.statistics_["deviance_explained"], rm["dev_expl"], atol=2e-3)

    if is_quasi:
        assert np.isnan(m_free.loglikelihood())
        assert np.isnan(m_free.aic())
        assert np.isnan(m_free.bic())
    else:
        np.testing.assert_allclose(m_free.loglikelihood(), rm["ll"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m_free.aic(), rm["aic"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(m_free.bic(), rm["bic"], rtol=1e-3, atol=1e-3)

    sd = m_free.summary_dict()
    assert f"Family: {fam_name}" in sd["summary"]
    assert "t value" in sd["summary"] and "F p-value" in sd["summary"]
    assert rm["p_col"] == "t value" and rm["s_col"] == "F"
    if method == "GCV.Cp":
        assert "GCV" in sd["summary"] and "UBRE" not in sd["summary"]
    p_r = np.atleast_2d(rm["p_table"])
    s_r = np.atleast_2d(rm["s_table"])
    np.testing.assert_allclose(sd["p_table"][0]["estimate"], p_r[0, 0], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(sd["p_table"][0]["se"], p_r[0, 1], rtol=5e-3, atol=1e-4)
    np.testing.assert_allclose(sd["s_table"][0]["edf"], s_r[0, 0], atol=5e-3)
    np.testing.assert_allclose(sd["s_table"][0]["stat"], s_r[0, 2], rtol=2e-2, atol=2e-2)

    if method in ("REML", "ML") and rm["Vc"] is not None:
        assert m_free.statistics_["reml_scale"] is not None
        np.testing.assert_allclose(
            m_free.statistics_["reml_scale"], rm["reml_scale"], rtol=1e-3, atol=1e-5
        )
        vc = m_free.vcov(unconditional=True)
        assert vc is not None
        vc_r = np.asarray(rm["Vc"])[np.ix_(perm, perm)]
        np.testing.assert_allclose(vc, vc_r, rtol=1e-2, atol=1e-4)
        np.testing.assert_allclose(m_free.statistics_["edof_aic"], rm["edf2"], atol=1e-2)
        sv = m_free.sp_vcov()
        assert sv is not None and sv.shape == (2, 2)
        if sp_r < 1e4:
            np.testing.assert_allclose(sv, np.asarray(rm["sp_vcov"]), rtol=5e-2, atol=1e-3)


@pytest.mark.parametrize(
    ("fam_name", "link_name", "y_key", "method"),
    [
        ("gamma", "log", "y_gam", "REML"),
        ("gamma", "log", "y_gam", "ML"),
        ("gamma", "log", "y_gam", "GCV.CP"),
        ("gamma", "inverse", "y_gam", "REML"),
        ("gamma", "identity", "y_gam", "REML"),
        ("inverse_gaussian", "inv_squared", "y_ig", "REML"),
        ("inverse_gaussian", "inv_squared", "y_ig", "ML"),
        ("inverse_gaussian", "inv_squared", "y_ig", "GCV.CP"),
        ("inverse_gaussian", "log", "y_ig", "REML"),
        ("inverse_gaussian", "inverse", "y_ig", "REML"),
        ("quasibinomial", "logit", "y_qb_bin", "REML"),
        ("quasibinomial", "probit", "y_qb_bin", "REML"),
        ("quasibinomial", "cloglog", "y_qb_bin", "GCV.CP"),
        ("quasipoisson", "log", "y_qp", "REML"),
        ("quasipoisson", "sqrt", "y_qp", "ML"),
        ("quasipoisson", "identity", "y_qp", "GCV.CP"),
    ],
)
def test_analytic_gradient_matches_fd(fam_name, link_name, y_key, method):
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
    fp = _eval_wood_family_criterion(rho + h, X_t, y, w, off, len(y), method, 1.0, pen, fam)[0]
    fm = _eval_wood_family_criterion(rho - h, X_t, y, w, off, len(y), method, 1.0, pen, fam)[0]
    np.testing.assert_allclose(grad[0], (fp - fm) / (2.0 * h), rtol=1e-3, atol=5e-4)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
@pytest.mark.parametrize(
    ("fam_name", "y_key", "r_fam_expr", "method", "fixed_scale"),
    [
        ("gamma", "y_gam", 'Gamma("log")', "REML", 0.2),
        ("gamma", "y_gam", 'Gamma("log")', "GCV.Cp", 0.2),
        ("inverse_gaussian", "y_ig", 'inverse.gaussian("1/mu^2")', "REML", 0.15),
        ("quasibinomial", "y_qb_bin", 'quasibinomial("logit")', "REML", 1.5),
        ("quasipoisson", "y_qp", 'quasipoisson("log")', "REML", 2.0),
        ("quasipoisson", "y_qp", 'quasipoisson("log")', "GCV.Cp", 2.0),
    ],
)
def test_fixed_scale_override_vs_mgcv(fam_name, y_key, r_fam_expr, method, fixed_scale):
    d = _datasets()
    y = d[y_key]
    r = run_r(
        f"""
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=8), family={r_fam_expr}, method='{method}', scale={fixed_scale},
                 control=list(epsilon=1e-12, maxit=200))
        sm <- summary(m)
        sv <- tryCatch(mgcv::sp.vcov(m), error=function(e) NULL)
        cat(toJSON(list(
          sp = as.numeric(m$sp),
          score = as.numeric(m$gcv.ubre),
          edf = sum(m$edf),
          scale = as.numeric(m$sig2),
          ll = as.numeric(logLik(m)),
          aic = as.numeric(AIC(m)),
          p_col = colnames(sm$p.table)[3],
          s_col = colnames(sm$s.table)[3],
          sp_vcov_dim = if (is.null(sv)) NULL else dim(as.matrix(sv))
        ), auto_unbox=TRUE, digits=15, na="string"))
        """,
        {"x": d["x"], "y": y},
    )
    m = wood.GAMCore(
        "s(0, bs='cr', k=8)", family=fam_name, method=method, scale=fixed_scale
    ).fit(d["x"], y)
    np.testing.assert_allclose(m.scale_, fixed_scale, rtol=1e-12)
    if float(r["sp"]) < 1e4:
        np.testing.assert_allclose(m.statistics_["free_sp"], [r["sp"]], rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m.edf_, r["edf"], atol=3e-3)
    summ = m.summary()
    assert r["p_col"] == "z value" and "z value" in summ
    assert r["s_col"] == "Chi.sq" and "Chi.sq" in summ
    if method == "GCV.Cp":
        assert "UBRE" in summ
    if fam_name.startswith("quasi"):
        assert np.isnan(m.loglikelihood()) and np.isnan(m.aic())
    else:
        np.testing.assert_allclose(m.loglikelihood(), r["ll"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m.aic(), r["aic"], rtol=1e-3, atol=1e-3)
    if method in ("REML", "ML"):
        sv = m.sp_vcov()
        assert sv is not None and list(sv.shape) == r["sp_vcov_dim"] == [1, 1]


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_zero_weight_rows_gamma_and_invgauss_vs_mgcv():
    d = _datasets()
    w = d["w"].copy()
    w[[5, 19, 77]] = 0.0
    for fam_name, y_key, r_fam in [
        ("gamma", "y_gam", 'Gamma("log")'),
        ("inverse_gaussian", "y_ig", 'inverse.gaussian("1/mu^2")'),
    ]:
        for method in ("REML", "GCV.Cp"):
            r = run_r(
                f"""
                x <- payload$x; y <- payload$y; w <- payload$w
                m <- gam(y ~ s(x, bs='cr', k=8), family={r_fam}, weights=w, method='{method}',
                         control=list(epsilon=1e-12, maxit=200))
                cat(toJSON(list(
                  sp = as.numeric(m$sp),
                  score = as.numeric(m$gcv.ubre),
                  scale = as.numeric(m$sig2),
                  reml_scale = if (is.null(m$reml.scale)) NULL else as.numeric(m$reml.scale),
                  edf = sum(m$edf),
                  dev = deviance(m)
                ), auto_unbox=TRUE, digits=15, na="string"))
                """,
                {"x": d["x"], "y": d[y_key], "w": w},
            )
            m = wood.GAMCore(
                "s(0, bs='cr', k=8)", family=fam_name, method=method
            ).fit(d["x"], d[y_key], weights=w)
            np.testing.assert_allclose(m.scale_, r["scale"], rtol=1e-3, atol=1e-5)
            np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(m.edf_, r["edf"], atol=5e-3)
            np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-4, atol=1e-5)
            if method == "REML":
                np.testing.assert_allclose(
                    m.statistics_["reml_scale"], r["reml_scale"], rtol=1e-3, atol=1e-5
                )


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_quasibinomial_twocol_and_lifecycle_vs_mgcv():
    d = _datasets()
    w_extra = np.where(np.arange(len(d["x"])) % 2 == 0, 1.0, 2.0)
    r = run_r(
        """
        x <- payload$x; succ <- payload$succ; fail <- payload$fail; w <- payload$w
        m <- gam(cbind(succ, fail) ~ s(x, bs='cr', k=8), family=quasibinomial("logit"),
                 weights=w, method='REML', control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(
          sp = as.numeric(m$sp),
          scale = as.numeric(m$sig2),
          dev = deviance(m),
          edf = sum(m$edf),
          score = as.numeric(m$gcv.ubre),
          fitted = as.numeric(fitted(m))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "succ": d["succ"], "fail": d["fail"], "w": w_extra},
    )
    m = wood.GAMCore("s(0, bs='cr', k=8)", family="quasibinomial", method="REML").fit(
        d["x"], d["y2"], weights=w_extra
    )
    np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m.edf_, r["edf"], atol=5e-3)
    np.testing.assert_allclose(m.scale_, r["scale"], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m.fitted(), r["fitted"], rtol=1e-4, atol=1e-5)
    assert np.isnan(m.loglikelihood()) and np.isnan(m.aic())
    assert np.isfinite(m.score(d["x"], d["y2"], sample_weight=w_extra))
    chk = m.check(d["x"], d["y2"], weights=w_extra)
    assert "k_index" in chk

    # Gridsearch + plot smoke tests on 2-col quasibinomial
    mg = wood.GAMCore("s(0, bs='cr')", family="quasibinomial", method="REML").gridsearch(
        d["x"], d["y2"], k=[6, 8]
    )
    assert np.isfinite(mg.deviance())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig1, _ = mg.plot_diagnostics(d["x"], d["y2"])
    fig2, _ = mg.plot_decomposition(d["x"], d["y2"])
    plt.close(fig1)
    plt.close(fig2)


def test_wood_lingam_quasibinomial_twocol_matches_gamcore():
    d = _datasets()
    w_extra = np.where(np.arange(len(d["x"])) % 2 == 0, 1.0, 2.0)
    m_core = wood.GAMCore("s(0, bs='cr', k=8)", family="quasibinomial", method="REML").fit(
        d["x"], d["y2"], weights=w_extra
    )
    m_lin = wood.LinGAM(k=8, bs="cr", family="quasibinomial", method="REML").fit(
        d["x"], d["y2"], weights=w_extra
    )
    np.testing.assert_allclose(m_lin.deviance(), m_core.deviance(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_lin.edf_, m_core.edf_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_lin.scale_, m_core.scale_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_lin.fitted(), m_core.fitted(), rtol=1e-10, atol=1e-10)

    mg = wood.LinGAM(bs="cr", family="quasibinomial", method="REML").gridsearch(
        d["x"], d["y2"], n_splines=[6, 8]
    )
    assert np.isfinite(mg.deviance())

    # check() without weights= must retain training weights for weighted 2-col quasibinomial fits.
    np.testing.assert_allclose(
        m_core.check(d["x"], d["y2"], seed=0)["k_index"],
        m_core.check(d["x"], d["y2"], weights=w_extra, seed=0)["k_index"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        m_lin.check(d["x"], d["y2"], seed=0)["k_index"],
        m_lin.check(d["x"], d["y2"], weights=w_extra, seed=0)["k_index"],
        rtol=1e-12,
        atol=1e-12,
    )
    from magli import eilers

    m_eilers = eilers.GAMCore("s(0, n_splines=8)", family="quasibinomial").fit(
        d["x"], d["y2"], weights=w_extra
    )
    np.testing.assert_allclose(
        m_eilers.check(d["x"], d["y2"], seed=0)["k_index"],
        m_eilers.check(d["x"], d["y2"], weights=w_extra, seed=0)["k_index"],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_complex_multi_term_gamma_model_vs_mgcv():
    rng = np.random.default_rng(77)
    n = 180
    x0 = rng.uniform(0, 1, n)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.normal(0, 1, n)
    grp = rng.integers(0, 3, size=n)
    re_eff = np.array([-0.2, 0.0, 0.25])[grp]
    off = 0.05 * x2
    eta = 1.0 + 0.5 * np.sin(2 * np.pi * x0) + 0.4 * (x1 - 0.5) ** 2 + 0.15 * x2 + re_eff + off
    y = rng.gamma(shape=8.0, scale=np.exp(eta) / 8.0)
    X = np.column_stack([x0, x1, x2, grp, off])

    r = run_r(
        """
        df <- data.frame(x0=payload$x0, x1=payload$x1, x2=payload$x2,
                         grp=factor(payload$grp), off=payload$off, y=payload$y)
        m <- gam(y ~ s(x0, bs='cr', k=7) + s(x1, bs='cr', k=6) + l_x2 + grp + s(grp, bs='re'),
                 data=transform(df, l_x2=x2), offset=off, family=Gamma("log"), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(
          edf = sum(m$edf),
          scale = as.numeric(m$sig2),
          reml_scale = as.numeric(m$reml.scale),
          dev = deviance(m),
          score = as.numeric(m$gcv.ubre),
          fitted = as.numeric(fitted(m)),
          ll = as.numeric(logLik(m))
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x0": x0, "x1": x1, "x2": x2, "grp": grp, "off": off, "y": y},
    )
    m = wood.GAMCore(
        "s(0, bs='cr', k=7) + s(1, bs='cr', k=6) + l(2) + f(3) + s(3, bs='re') + offset(4)",
        family="gamma",
        method="REML",
    ).fit(X, y)
    np.testing.assert_allclose(m.edf_, r["edf"], atol=1e-2)
    np.testing.assert_allclose(m.scale_, r["scale"], rtol=1e-2)
    np.testing.assert_allclose(m.statistics_["reml_scale"], r["reml_scale"], rtol=1e-2)
    np.testing.assert_allclose(m.deviance(), r["dev"], rtol=1e-3)
    np.testing.assert_allclose(m.statistics_["score"], r["score"], rtol=1e-3)
    np.testing.assert_allclose(m.fitted(), r["fitted"], rtol=1e-3)
    np.testing.assert_allclose(m.loglikelihood(), r["ll"], rtol=1e-3)

    # Named DataFrame columns + select=True smoke/finite check
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": x0, "b": x1, "c": x2, "g": grp, "o": off})
    m_df = wood.GAMCore(
        "s(a, bs='cr', k=7) + s(b, bs='cr', k=6) + l(c) + f(g) + offset(o)",
        family="gamma",
        select=True,
        method="REML",
    ).fit(df, y)
    assert np.all(np.isfinite(m_df.predict(df)))


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_adversarial_edge_cases_vs_mgcv():
    rng = np.random.default_rng(999)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    f = 0.5 * np.sin(2.0 * np.pi * x)

    # 1. Extreme right-skew Gamma (shape=0.35)
    y_skew = rng.gamma(shape=0.35, scale=np.exp(0.5 + 0.8 * f) / 0.35)
    r_skew = run_r(
        """
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=7), family=Gamma("log"), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(score=as.numeric(m$gcv.ubre), scale=as.numeric(m$sig2),
                        reml_scale=as.numeric(m$reml.scale), edf=sum(m$edf), ll=as.numeric(logLik(m))),
                   auto_unbox=TRUE, digits=14))
        """,
        {"x": x, "y": y_skew},
    )
    m_skew = wood.GAMCore("s(0, bs='cr', k=7)", family="gamma", method="REML").fit(x, y_skew)
    np.testing.assert_allclose(m_skew.statistics_["score"], r_skew["score"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(m_skew.statistics_["reml_scale"], r_skew["reml_scale"], rtol=5e-3)
    np.testing.assert_allclose(m_skew.edf_, r_skew["edf"], atol=1e-2)
    np.testing.assert_allclose(m_skew.loglikelihood(), r_skew["ll"], rtol=1e-3)

    # 2. High-precision Gamma (shape=1e4 -> Stirling branch)
    y_hp = rng.gamma(shape=1e4, scale=np.exp(0.5 + 0.4 * f) / 1e4)
    r_hp = run_r(
        """
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=7), family=Gamma("log"), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(score=as.numeric(m$gcv.ubre), scale=as.numeric(m$sig2),
                        reml_scale=as.numeric(m$reml.scale), edf=sum(m$edf), ll=as.numeric(logLik(m))),
                   auto_unbox=TRUE, digits=14))
        """,
        {"x": x, "y": y_hp},
    )
    m_hp = wood.GAMCore("s(0, bs='cr', k=7)", family="gamma", method="REML").fit(x, y_hp)
    np.testing.assert_allclose(m_hp.statistics_["score"], r_hp["score"], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(m_hp.statistics_["reml_scale"], r_hp["reml_scale"], rtol=1e-2)
    np.testing.assert_allclose(m_hp.edf_, r_hp["edf"], atol=2e-2)
    np.testing.assert_allclose(m_hp.loglikelihood(), r_hp["ll"], rtol=1e-3, atol=1e-2)

    # 3. Large-eta inverse_gaussian("inv_squared") with |eta| > 50
    eta_big = 60.0 + 30.0 * x
    mu_big = eta_big**-0.5
    y_big = _r_invgauss(rng, mu_big, lam=50.0)
    r_big = run_r(
        """
        x <- payload$x; y <- payload$y
        m <- gam(y ~ s(x, bs='cr', k=6, sp=1.0), family=inverse.gaussian("1/mu^2"), method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(fitted=as.numeric(fitted(m)), dev=deviance(m), score=as.numeric(m$gcv.ubre),
                        sandwich=unname(mgcv:::gam.sandwich(m))), auto_unbox=TRUE, digits=14))
        """,
        {"x": x, "y": y_big},
    )
    m_big = wood.InvGaussGAM(k=6, bs="cr", sp=1.0, method="REML").fit(x, y_big)
    assert np.all(m_big.predict(x, type="link") > 50.0)
    np.testing.assert_allclose(m_big.fitted(), r_big["fitted"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_big.deviance(), r_big["dev"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_big.statistics_["score"], r_big["score"], rtol=1e-4, atol=1e-5)
    perm = [*range(1, len(m_big.coef_)), 0]
    np.testing.assert_allclose(
        m_big.vcov(sandwich=True), np.asarray(r_big["sandwich"])[np.ix_(perm, perm)], rtol=1e-4, atol=1e-6
    )

    # 4. Decreasing link confidence_intervals() are sorted [lo, hi]
    ci = m_big.confidence_intervals(x, width=0.95)
    assert np.all(ci[:, 0] <= ci[:, 1])
    with pytest.raises(NotImplementedError, match="non-Gaussian"):
        m_big.prediction_intervals(x)

    # 5. Outlier driving W_N < 0 on Gamma("log")
    y_out = rng.gamma(shape=6.0, scale=np.exp(0.9 + 0.6 * f) / 6.0)
    y_out[15] = 200.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_out = wood.GammaGAM(k=8, bs="cr", method="REML").fit(x, y_out)
    assert np.all(np.isfinite(m_out.coef_)) and np.isfinite(m_out.statistics_["score"])

    # 6. Constant responses across all 4 families
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mg_c = wood.GammaGAM(k=6, bs="cr", sp=1.0).fit(x, np.full(n, 2.5))
        mi_c = wood.InvGaussGAM(k=6, bs="cr", sp=1.0).fit(x, np.full(n, 1.5))
        mqb_c = wood.GAMCore("s(0, bs='cr', k=6, sp=1.0)", family="quasibinomial").fit(x, np.zeros(n))
        mqp_c = wood.GAMCore("s(0, bs='cr', k=6, sp=1.0)", family="quasipoisson").fit(x, np.zeros(n))
    for mc in (mg_c, mi_c, mqb_c, mqp_c):
        assert mc.statistics_["constant_response"] is True
        assert np.all(np.isfinite(mc.predict(x)))

    # 7. Saturated fit returns NaN scale / term tests
    x_sat = np.linspace(0.0, 1.0, 6)
    y_sat = np.array([1.2, 2.4, 1.8, 3.1, 2.0, 2.9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_sat = wood.GammaGAM(k=6, bs="cr", sp=0.0, method="GCV.Cp").fit(x_sat, y_sat)
    assert np.isnan(m_sat.scale_)
    assert np.all(np.isnan(m_sat.statistics_["p_values_per_term"]))


def test_wrappers_aliases_anova_and_sklearn_clone():
    d = _datasets()
    mg = wood.GammaGAM(k=8, bs="cr").fit(d["x"], d["y_gam"])
    assert mg._fam.name == "gamma" and mg._fam.link.name == "log"
    mig = wood.InvGaussGAM(k=8, bs="cr").fit(d["x"], d["y_ig"])
    assert mig._fam.name == "inverse_gaussian" and mig._fam.link.name == "inv_squared"
    mig_alias = wood.GAMCore("s(0, bs='cr', k=8)", family="inv_gauss", link="1/mu^2").fit(
        d["x"], d["y_ig"]
    )
    np.testing.assert_allclose(mig_alias.coef_, mig.coef_, rtol=1e-12)

    m0 = wood.GAMCore("l(0)", family="gamma").fit(d["x"], d["y_gam"])
    tbl = m0.anova(mg)
    assert tbl["test"] == "F"

    with pytest.raises(ValueError, match="family='gamma'"):
        wood.GammaGAM(family="poisson")
    with pytest.raises(ValueError, match="family='inverse_gaussian'"):
        wood.InvGaussGAM(family="gamma")

    sk = pytest.importorskip("sklearn.base")
    c1 = sk.clone(mg)
    c2 = sk.clone(mig)
    assert isinstance(c1, wood.GammaGAM) and c1._fam.name == "gamma"
    assert isinstance(c2, wood.InvGaussGAM) and c2._fam.name == "inverse_gaussian"


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_ponytail_review_fixes_vs_mgcv():
    """Verify Findings 1-6 edge cases and numerical parity vs R mgcv."""
    import magli.eilers as eilers

    # Findings 1 & 2: saturated fits (with/without zero weights) have NaN scale/SE
    # and finite logLik/AIC/BIC; near-saturated weighted Gamma matches R mgcv.
    x10 = np.linspace(0.0, 1.0, 10)
    y10 = np.array([1.2, 2.4, 1.8, 3.1, 2.0, 2.9, 1.5, 2.2, 1.9, 2.7])
    w10_sat = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_sat_zw = wood.GammaGAM(k=7, bs="cr", sp=0.0, method="GCV.Cp").fit(x10, y10, weights=w10_sat)
    assert m_sat_zw.statistics_["saturated"] is True
    assert np.isnan(m_sat_zw.scale_)
    assert np.all(np.isnan(m_sat_zw.statistics_["Vp"]))
    assert np.all(np.isnan(m_sat_zw.statistics_["Ve"]))
    assert np.all(np.isnan(m_sat_zw.statistics_["se"]))
    assert np.all(np.isnan(m_sat_zw.statistics_["p_values_per_term"]))
    assert np.isfinite(m_sat_zw.loglikelihood())
    assert np.isfinite(m_sat_zw.aic())
    assert np.isfinite(m_sat_zw.bic())

    x6 = np.linspace(0.0, 1.0, 6)
    y6 = np.array([1.2, 2.4, 1.8, 3.1, 2.0, 2.9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sat_models = [
            wood.GammaGAM(k=6, bs="cr", sp=0.0, method="GCV.Cp").fit(x6, y6),
            wood.InvGaussGAM(k=6, bs="cr", sp=0.0, method="GCV.Cp").fit(x6, y6),
            eilers.GammaGAM(n_splines=8, lam=0.0).fit(x6, y6),
        ]
    for ms in sat_models:
        assert np.isnan(ms.scale_)
        assert np.isfinite(ms.loglikelihood()) and np.isfinite(ms.aic()) and np.isfinite(ms.bic())

    w10_near = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=float)
    r_near = run_r(
        """
        x <- payload$x; y <- payload$y; w <- payload$w
        m <- gam(y ~ s(x, bs='cr', k=6, sp=0), family=Gamma('log'), weights=w, method='GCV.Cp',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(scale=m$sig2, dev=deviance(m), edf=sum(m$edf), fitted=as.numeric(fitted(m))),
                   auto_unbox=TRUE, digits=15))
        """,
        {"x": x10, "y": y10, "w": w10_near},
    )
    m_near = wood.GammaGAM(k=6, bs="cr", sp=0.0, method="GCV.Cp").fit(x10, y10, weights=w10_near)
    np.testing.assert_allclose(m_near.scale_, r_near["scale"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(m_near.deviance(), r_near["dev"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_near.edf_, r_near["edf"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_near.fitted(), r_near["fitted"], rtol=1e-6, atol=1e-7)

    # Finding 3: zero-deviance weighted Gamma REML emits no overflow warnings and stays finite;
    # ultra-low-dispersion weighted Gamma (shape=1e6, w=5) matches R mgcv tightly.
    xc = np.linspace(0.0, 1.0, 40)
    yc = np.full(40, 2.5)
    wc5 = np.full(40, 5.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        ml_c = wood.GAMCore("l(0)", family="gamma", method="REML").fit(xc, yc, weights=wc5)
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, [str(w.message) for w in rt_warns]
    assert np.isfinite(ml_c.statistics_["score"])
    assert np.isfinite(ml_c.statistics_["reml_scale"])
    assert np.isfinite(ml_c.loglikelihood())

    rng = np.random.default_rng(123)
    y_ulp = rng.gamma(shape=1e6, scale=np.exp(0.5 + 0.3 * np.sin(2 * np.pi * xc)) / 1e6)
    r_ulp = run_r(
        """
        x <- payload$x; y <- payload$y; w <- payload$w
        m <- gam(y ~ s(x, bs='cr', k=6), family=Gamma('log'), weights=w, method='REML',
                 control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(score=as.numeric(m$gcv.ubre), scale=m$sig2, reml_scale=m$reml.scale,
                        edf=sum(m$edf), ll=as.numeric(logLik(m)), aic=as.numeric(AIC(m))),
                   auto_unbox=TRUE, digits=15))
        """,
        {"x": xc, "y": y_ulp, "w": wc5},
    )
    m_ulp = wood.GAMCore("s(0, bs='cr', k=6)", family="gamma", method="REML").fit(xc, y_ulp, weights=wc5)
    np.testing.assert_allclose(m_ulp.statistics_["score"], r_ulp["score"], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(m_ulp.statistics_["reml_scale"], r_ulp["reml_scale"], rtol=1e-2)
    np.testing.assert_allclose(m_ulp.scale_, r_ulp["scale"], rtol=1e-2)
    np.testing.assert_allclose(m_ulp.edf_, r_ulp["edf"], atol=2e-2)
    np.testing.assert_allclose(m_ulp.loglikelihood(), r_ulp["ll"], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(m_ulp.aic(), r_ulp["aic"], rtol=1e-3, atol=1e-2)

    # Finding 4: zero-weight rows with eta <= 0 return 0.0 deviance residual without warnings;
    # in-range zero-weight rows match R mgcv.
    x20 = np.linspace(0.0, 1.0, 20)
    y20 = 1.0 / (0.5 + 1.0 * x20)
    w20 = np.ones(20)
    w20[0] = 0.0
    x20_neg = x20.copy()
    x20_neg[0] = -1.0
    for fam_name, lnk_name in (("gamma", "inverse"), ("inverse_gaussian", "inv_squared")):
        m_neg = wood.GAMCore("l(0)", family=fam_name, link=lnk_name).fit(x20_neg, y20, weights=w20)
        with warnings.catch_warnings(record=True) as caught_dev:
            warnings.simplefilter("always", RuntimeWarning)
            rdev = m_neg.residuals("deviance")
        assert not [w for w in caught_dev if issubclass(w.category, RuntimeWarning)]
        assert rdev[0] == 0.0 and np.all(np.isfinite(rdev))

        r_in = run_r(
            f"""
            x <- payload$x; y <- payload$y; w <- payload$w
            fam <- {'Gamma("inverse")' if fam_name == 'gamma' else 'inverse.gaussian("1/mu^2")'}
            m <- gam(y ~ x, family=fam, weights=w, control=list(epsilon=1e-12, maxit=200))
            cat(toJSON(list(scale=m$sig2, dev=deviance(m), fitted=as.numeric(fitted(m)),
                            res_dev=as.numeric(residuals(m, type='deviance')),
                            res_pea=as.numeric(residuals(m, type='pearson'))),
                       auto_unbox=TRUE, digits=15))
            """,
            {"x": x20, "y": y20, "w": w20},
        )
        m_in = wood.GAMCore("l(0)", family=fam_name, link=lnk_name).fit(x20, y20, weights=w20)
        np.testing.assert_allclose(m_in.scale_, r_in["scale"], rtol=1e-5, atol=1e-10)
        np.testing.assert_allclose(m_in.deviance(), r_in["dev"], rtol=1e-5, atol=1e-10)
        np.testing.assert_allclose(m_in.fitted(), r_in["fitted"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(m_in.residuals("deviance"), r_in["res_dev"], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(m_in.residuals("pearson"), r_in["res_pea"], rtol=1e-5, atol=1e-8)

    # Finding 5: 2-column binomial with extra row weights preserves trials in ls_sat.
    y2s = np.full(40, 3.0)
    y2f = np.full(40, 7.0)
    y2s[:20] = 2.0
    y2f[:20] = 8.0
    y2 = np.column_stack([y2s, y2f])
    w_ex = np.where(np.arange(40) % 2 == 0, 1.0, 2.0)
    r_2c = run_r(
        """
        x <- payload$x; s <- payload$s; f <- payload$f; w <- payload$w
        m <- gam(cbind(s, f) ~ s(x, bs='cr', k=6, sp=2.0), family=binomial('logit'),
                 weights=w, method='REML', control=list(epsilon=1e-12, maxit=200))
        cat(toJSON(list(score=as.numeric(m$gcv.ubre), dev=deviance(m), edf=sum(m$edf)),
                   auto_unbox=TRUE, digits=15))
        """,
        {"x": xc, "s": y2s, "f": y2f, "w": w_ex},
    )
    m_2c = wood.GAMCore("s(0, bs='cr', k=6, sp=2.0)", family="binomial", method="REML").fit(
        xc, y2, weights=w_ex
    )
    np.testing.assert_allclose(m_2c.statistics_["score"], r_2c["score"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_2c.deviance(), r_2c["dev"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_2c.edf_, r_2c["edf"], rtol=1e-6, atol=1e-7)
    # Direct _eval_wood_family_criterion call with precomputed ls_sat must also match R mgcv.
    fam_b = resolve_family("binomial", "logit")
    y_prop, w_eff = fam_b.normalize_y_weights(y2, w_ex)
    assert w_eff is not None
    trials = np.sum(y2, axis=1)
    ls_sat_b = fam_b.ls_sat(y_prop, w_eff, scale=1.0, trials=trials)
    X_2c = m_2c.model_matrix()
    pen_2c = _setup_penalties([m_2c.statistics_["_S_final"] / 2.0], [2.0], X_2c.shape[1])
    ev_score = _eval_wood_family_criterion(
        np.array([]), X_2c, y_prop, w_eff, np.zeros(40), 40, "REML", 1.0, pen_2c, fam_b,
        ls_sat=ls_sat_b, phi_fixed=1.0,
    )[0]
    np.testing.assert_allclose(ev_score, r_2c["score"], rtol=1e-6, atol=1e-7)

    # Finding 6: weighted bs='re' summary(dispersion=0.2) matches R mgcv::gam(..., sp=m$sp, scale=0.2)
    # (mgcv::summary.gam forgets to update object$sig2 <- dispersion before calling reTest(); see item 44).
    grp = rng.integers(0, 5, size=50)
    w50 = rng.uniform(2.0, 5.0, 50)
    re_eff = np.array([-0.2, -0.1, 0.0, 0.15, 0.25])[grp]
    y_re_g = rng.gamma(shape=5.0, scale=np.exp(0.8 + re_eff) / 5.0)
    y_re_ig = _r_invgauss(rng, np.exp(0.4 + re_eff), lam=10.0)
    y_re_qp = rng.poisson(np.exp(1.0 + re_eff)).astype(float)
    for fam_name, y_re, r_fam in [
        ("gamma", y_re_g, 'Gamma("log")'),
        ("inverse_gaussian", y_re_ig, 'inverse.gaussian("log")'),
        ("quasipoisson", y_re_qp, 'quasipoisson("log")'),
    ]:
        lnk = "log"
        r_re = run_r(
            f"""
            g <- factor(payload$g); y <- payload$y; w <- payload$w
            m <- gam(y ~ s(g, bs='re'), family={r_fam}, weights=w, method='REML',
                     control=list(epsilon=1e-12, maxit=200))
            m_ref <- gam(y ~ s(g, bs='re'), family={r_fam}, weights=w, method='REML',
                         sp=m$sp, scale=0.2, control=list(epsilon=1e-12, maxit=200))
            sm <- summary(m_ref)
            cat(toJSON(list(stat=as.numeric(sm$s.table[1,3]), pv=as.numeric(sm$s.table[1,4]),
                            sp=as.numeric(m$sp)), auto_unbox=TRUE, digits=15))
            """,
            {"g": grp, "y": y_re, "w": w50},
        )
        m_re = wood.GAMCore("s(0, bs='re')", family=fam_name, link=lnk, method="REML").fit(
            grp, y_re, weights=w50
        )
        sd_re = m_re.summary_dict(dispersion=0.2)
        np.testing.assert_allclose(sd_re["s_table"][0]["chi_sq"], r_re["stat"], rtol=5e-3, atol=1e-2)
        np.testing.assert_allclose(sd_re["s_table"][0]["p_value"], r_re["pv"], rtol=1e-2, atol=5e-5)

