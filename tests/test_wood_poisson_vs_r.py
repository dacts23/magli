"""Differential parity tests for Wood Poisson GAMs against R mgcv."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family
from magli.wood import GAMCore, PoissonGAM
from magli.wood._criteria import _setup_penalties
from magli.wood._pirls import _eval_wood_family_criterion


@pytest.fixture(scope="module")
def r_poisson_suite():
    if RSCRIPT_PATH is None:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(2026)
    n = 140
    x = np.linspace(0.0, 1.0, n)
    eta = 0.5 + 1.1 * np.sin(2.0 * np.pi * x)
    y = rng.poisson(np.exp(eta)).astype(float)

    weights = rng.uniform(0.5, 2.5, n)
    weights[7] = 0.0
    weights[42] = 0.0
    offset = 0.4 * (x - 0.5)

    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    x3 = rng.normal(0.0, 1.0, n)
    grp = rng.integers(0, 3, size=n).astype(float)
    grp_eff = np.array([0.0, 0.4, -0.3])[grp.astype(int)]
    eta_multi = (
        0.5
        + 0.7 * np.sin(2.0 * np.pi * x0)
        + 0.9 * np.sin(2.0 * np.pi * x1) * np.cos(2.0 * np.pi * x2)
        - 0.35 * x3
        + grp_eff
    )
    y_multi = rng.poisson(np.exp(eta_multi)).astype(float)

    script = """
    df <- data.frame(
      x = as.numeric(payload$x),
      y = as.numeric(payload$y),
      w = as.numeric(payload$w),
      off = as.numeric(payload$off),
      x0 = as.numeric(payload$x0),
      x1 = as.numeric(payload$x1),
      x2 = as.numeric(payload$x2),
      x3 = as.numeric(payload$x3),
      grp = factor(payload$grp),
      y_multi = as.numeric(payload$y_multi)
    )
    ctrl <- list(epsilon = 1e-12, maxit = 200)

    pack <- function(m) {
      sm <- summary(m)
      list(
        coef = as.numeric(coef(m)),
        coef_names = names(coef(m)),
        fitted = as.numeric(fitted(m)),
        deviance = as.numeric(deviance(m)),
        null_deviance = as.numeric(m$null.deviance),
        edf = as.numeric(sum(m$edf)),
        edf1 = as.numeric(sum(m$edf1)),
        scale = as.numeric(m$sig2),
        sp = as.numeric(m$sp),
        score = as.numeric(m$gcv.ubre),
        Vp = unname(m$Vp),
        Ve = unname(m$Ve),
        Vc = if (is.null(m$Vc)) NULL else unname(m$Vc),
        se = as.numeric(sm$se),
        p_table = unname(sm$p.table),
        s_table = unname(sm$s.table),
        loglik = as.numeric(logLik(m)),
        aic = as.numeric(AIC(m)),
        bic = as.numeric(BIC(m)),
        hat = as.numeric(m$hat),
        cooks = as.numeric(
          (residuals(m, type="pearson")^2 / (sum(m$edf) * m$sig2)) * (m$hat / (1 - m$hat)^2)
        ),
        sandwich = unname(mgcv:::gam.sandwich(m)),
        res_dev = as.numeric(residuals(m, type="deviance")),
        res_pea = as.numeric(residuals(m, type="pearson")),
        res_wrk = as.numeric(residuals(m, type="working")),
        res_rsp = as.numeric(residuals(m, type="response"))
      )
    }

    m_fix <- gam(y ~ s(x, bs="cr", k=10, sp=0.6), data=df, family=poisson(), method="REML", control=ctrl)
    m_fix_wo <- gam(y ~ s(x, bs="cr", k=10, sp=0.6) + offset(off), data=df, weights=w, family=poisson(), method="REML", control=ctrl)
    m_fix_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8, sp=0.5) + te(x1, x2, bs="cr", k=4, sp=c(0.8, 1.2)) + x3 + grp,
      data=df, family=poisson(), method="REML", control=ctrl
    )
    m_ubre <- gam(y ~ s(x, bs="cr", k=10), data=df, family=poisson(), method="GCV.Cp", control=ctrl)
    m_reml <- gam(y ~ s(x, bs="cr", k=10), data=df, family=poisson(), method="REML", control=ctrl)
    m_ml <- gam(y ~ s(x, bs="cr", k=10), data=df, family=poisson(), method="ML", control=ctrl)
    m_reml_wo <- gam(y ~ s(x, bs="cr", k=10) + offset(off), data=df, weights=w, family=poisson(), method="REML", control=ctrl)
    m_reml_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8) + te(x1, x2, bs="cr", k=4) + x3 + grp,
      data=df, family=poisson(), method="REML", control=ctrl
    )
    m_ml_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8) + te(x1, x2, bs="cr", k=4) + x3 + grp,
      data=df, family=poisson(), method="ML", control=ctrl
    )
    m_ti <- gam(
      y_multi ~ s(x1, bs="cr", k=5) + s(x2, bs="cr", k=5) + ti(x1, x2, bs="cr", k=4),
      data=df, family=poisson(), method="REML", control=ctrl
    )
    m_sel <- gam(y ~ s(x, bs="cr", k=10), data=df, family=poisson(), method="REML", select=TRUE, control=ctrl)
    m_re <- gam(y_multi ~ s(grp, bs="re") + x3, data=df, family=poisson(), method="REML", control=ctrl)
    m_noint <- gam(y ~ s(x, bs="cr", k=8, sp=1.0) - 1 + offset(off), data=df, family=poisson(), method="REML", control=ctrl)

    cat(toJSON(list(
      fix = pack(m_fix),
      fix_wo = pack(m_fix_wo),
      fix_multi = pack(m_fix_multi),
      ubre = pack(m_ubre),
      reml = pack(m_reml),
      ml = pack(m_ml),
      reml_wo = pack(m_reml_wo),
      reml_multi = pack(m_reml_multi),
      ml_multi = pack(m_ml_multi),
      ti = pack(m_ti),
      sel = pack(m_sel),
      re = pack(m_re),
      noint = pack(m_noint)
    ), digits=15, auto_unbox=TRUE))
    """
    r = run_r(
        script,
        payload={
            "x": x,
            "y": y,
            "w": weights,
            "off": offset,
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "grp": grp,
            "y_multi": y_multi,
        },
    )
    return {
        "x": x,
        "y": y,
        "w": weights,
        "off": offset,
        "X_multi": np.column_stack([x0, x1, x2, x3, grp]),
        "y_multi": y_multi,
        "r": r,
    }


def _assert_fixed_match(model, r_res, *, active_mask=None, check_diagnostics=False):
    # Single smooth: R puts intercept at 0, magli puts intercept last.
    n_p = len(model.coef_)
    perm = [*range(1, n_p), 0]
    np.testing.assert_allclose(model.coef_, np.asarray(r_res["coef"])[perm], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.fitted(), r_res["fitted"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.deviance(), r_res["deviance"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(
        model.statistics_["null_deviance"], r_res["null_deviance"], rtol=1e-7, atol=1e-8
    )
    np.testing.assert_allclose(model.edf_, r_res["edf"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.scale_, r_res["scale"], rtol=1e-12, atol=1e-12)
    Vp_r = np.asarray(r_res["Vp"])[np.ix_(perm, perm)]
    Ve_r = np.asarray(r_res["Ve"])[np.ix_(perm, perm)]
    np.testing.assert_allclose(model.statistics_["Vp"], Vp_r, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(model.statistics_["Ve"], Ve_r, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        model.statistics_["se"], np.asarray(r_res["se"])[perm], rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(model.loglikelihood(), r_res["loglik"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.aic(), r_res["aic"], rtol=1e-6, atol=1e-7)
    if active_mask is None:
        np.testing.assert_allclose(model.bic(), r_res["bic"], rtol=1e-6, atol=1e-7)
    else:
        # Wood stores total row count n_samples for BIC whereas R mgcv's BIC uses active n_obs.
        df_r = (r_res["aic"] + 2.0 * r_res["loglik"]) / 2.0
        expected_bic = -2.0 * r_res["loglik"] + np.log(len(active_mask)) * df_r
        np.testing.assert_allclose(model.bic(), expected_bic, rtol=1e-6, atol=1e-7)
    if check_diagnostics:
        sdict = model.summary_dict()
        p_table = np.atleast_2d(np.asarray(r_res["p_table"]))
        s_table = np.atleast_2d(np.asarray(r_res["s_table"]))
        np.testing.assert_allclose(sdict["p_table"][0]["stat"], p_table[0, 2], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(sdict["p_table"][0]["p_value"], p_table[0, 3], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(sdict["s_table"][0]["stat"], s_table[0, 2], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(sdict["s_table"][0]["p_value"], s_table[0, 3], rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(model.residuals("deviance"), r_res["res_dev"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(model.residuals("pearson"), r_res["res_pea"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(
            model.residuals("scaled.pearson"), r_res["res_pea"], rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(model.residuals("response"), r_res["res_rsp"], rtol=1e-6, atol=1e-7)
        if active_mask is None:
            np.testing.assert_allclose(model.residuals("working"), r_res["res_wrk"], rtol=1e-6, atol=1e-7)
        else:
            # jsonlite emits string tokens ("Inf"/"NA") on zero-weight rows, so parse active entries only.
            r_wrk = np.asarray([r_res["res_wrk"][i] for i in np.flatnonzero(active_mask)], dtype=float)
            np.testing.assert_allclose(
                model.residuals("working")[active_mask],
                r_wrk,
                rtol=1e-6,
                atol=1e-7,
            )
            assert np.all(np.isnan(model.residuals("working")[~active_mask]))
        np.testing.assert_allclose(model.influence(), r_res["hat"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(model.cooks_distance(), r_res["cooks"], rtol=1e-5, atol=1e-7)
        sand_r = np.asarray(r_res["sandwich"])[np.ix_(perm, perm)]
        np.testing.assert_allclose(model.vcov(sandwich=True), sand_r, rtol=1e-5, atol=1e-7)


def test_fixed_sp_vs_mgcv(r_poisson_suite):
    d = r_poisson_suite
    r = d["r"]

    m_fix = PoissonGAM(k=10, bs="cr", sp=0.6, method="REML").fit(d["x"], d["y"])
    _assert_fixed_match(m_fix, r["fix"], check_diagnostics=True)

    X_wo = np.column_stack([d["x"], d["off"]])
    m_wo = GAMCore("s(0, bs='cr', k=10, sp=0.6) + offset(1)", family="poisson", method="REML").fit(
        X_wo, d["y"], weights=d["w"]
    )
    _assert_fixed_match(m_wo, r["fix_wo"], active_mask=d["w"] > 0.0, check_diagnostics=True)

    m_multi = GAMCore(
        "s(0, bs='cr', k=8, sp=0.5) + te(1, 2, bs='cr', k=4, sp=[0.8, 1.2]) + l(3) + f(4)",
        family="poisson",
        method="REML",
    ).fit(d["X_multi"], d["y_multi"])
    np.testing.assert_allclose(m_multi.fitted(), r["fix_multi"]["fitted"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_multi.deviance(), r["fix_multi"]["deviance"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_multi.edf_, r["fix_multi"]["edf"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(m_multi.loglikelihood(), r["fix_multi"]["loglik"], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("method", ["GCV.CP", "REML", "ML"])
def test_analytic_gradient_matches_finite_differences(method):
    rng = np.random.default_rng(17)
    x = np.linspace(0.0, 1.0, 100)
    y = rng.poisson(np.exp(0.4 + 1.1 * np.sin(2.0 * np.pi * x))).astype(float)
    w = rng.uniform(0.5, 2.0, len(x))
    off = 0.25 * (x - 0.5)

    model = GAMCore("s(0, bs='cr', k=10)", family="poisson", method=method)
    x_2d = x.reshape(-1, 1)
    model._compile(x_2d)
    model._compute_coef_slices()
    X = model._build_model_matrix(x_2d)
    p = X.shape[1]
    S_list = []
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[s0:s1, s0:s1] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, [None], p)
    family = resolve_family("poisson")

    for rho in [-2.0, 0.5, 3.0]:
        rho_vec = np.array([rho])
        _, grad = _eval_wood_family_criterion(
            rho_vec, X, y, w, off, len(y), method, 1.0, pen, family, compute_grad=True
        )
        h = 1e-5
        sp_plus = _eval_wood_family_criterion(
            rho_vec + h, X, y, w, off, len(y), method, 1.0, pen, family, compute_grad=False
        )[0]
        sp_minus = _eval_wood_family_criterion(
            rho_vec - h, X, y, w, off, len(y), method, 1.0, pen, family, compute_grad=False
        )[0]
        fd = (sp_plus - sp_minus) / (2.0 * h)
        np.testing.assert_allclose(grad[0], fd, rtol=1e-5, atol=1e-6)


def _assert_free_match(model, r_res, *, check_sp=True, check_vc=True, check_bic=True):
    if check_sp:
        np.testing.assert_allclose(
            np.sort(model.statistics_["free_sp"]),
            np.sort(np.atleast_1d(r_res["sp"])),
            rtol=1e-2,
            atol=1e-4,
        )
    np.testing.assert_allclose(model.statistics_["score"], r_res["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.edf_, r_res["edf"], atol=1e-3)
    np.testing.assert_allclose(model.fitted(), r_res["fitted"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(model.deviance(), r_res["deviance"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.loglikelihood(), r_res["loglik"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(model.aic(), r_res["aic"], rtol=1e-4, atol=1e-4)
    if check_bic:
        np.testing.assert_allclose(model.bic(), r_res["bic"], rtol=1e-4, atol=1e-4)
    if check_vc and r_res["Vc"] is not None:
        vc = model.vcov(unconditional=True)
        assert vc is not None and np.all(np.isfinite(vc))
        assert np.all(np.isfinite(model.sp_vcov()))


def test_free_sp_vs_mgcv(r_poisson_suite):
    d = r_poisson_suite
    r = d["r"]

    m_ubre = PoissonGAM(k=10, bs="cr", method="GCV.Cp").fit(d["x"], d["y"])
    _assert_free_match(m_ubre, r["ubre"], check_vc=False)
    np.testing.assert_allclose(
        m_ubre.statistics_["se"][-1], r["ubre"]["se"][0], rtol=1e-3, atol=1e-5
    )

    m_reml = PoissonGAM(k=10, bs="cr", method="REML").fit(d["x"], d["y"])
    _assert_free_match(m_reml, r["reml"])
    np.testing.assert_allclose(
        m_reml.statistics_["se"][-1], r["reml"]["se"][0], rtol=1e-3, atol=1e-5
    )
    perm = [*range(1, len(m_reml.coef_)), 0]
    np.testing.assert_allclose(
        m_reml.vcov(unconditional=True),
        np.asarray(r["reml"]["Vc"])[np.ix_(perm, perm)],
        rtol=1e-2,
        atol=1e-5,
    )

    m_ml = PoissonGAM(k=10, bs="cr", method="ML").fit(d["x"], d["y"])
    _assert_free_match(m_ml, r["ml"])

    X_wo = np.column_stack([d["x"], d["off"]])
    m_reml_wo = GAMCore("s(0, bs='cr', k=10) + offset(1)", family="poisson", method="REML").fit(
        X_wo, d["y"], weights=d["w"]
    )
    _assert_free_match(m_reml_wo, r["reml_wo"], check_bic=False)

    m_reml_wo_exp = GAMCore("s(0, bs='cr', k=10)", family="poisson", method="REML").fit(
        d["x"], d["y"], weights=d["w"], offset=d["off"]
    )
    np.testing.assert_allclose(m_reml_wo_exp.coef_, m_reml_wo.coef_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        m_reml_wo_exp.predict(d["x"], offset=d["off"]), m_reml_wo.fitted(), rtol=1e-10
    )

    m_reml_multi = GAMCore(
        "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3) + f(4)",
        family="poisson",
        method="REML",
    ).fit(d["X_multi"], d["y_multi"])
    _assert_free_match(m_reml_multi, r["reml_multi"])

    m_ml_multi = GAMCore(
        "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3) + f(4)",
        family="poisson",
        method="ML",
    ).fit(d["X_multi"], d["y_multi"])
    _assert_free_match(m_ml_multi, r["ml_multi"])

    m_ti = GAMCore(
        "s(1, bs='cr', k=5) + s(2, bs='cr', k=5) + ti(1, 2, bs='cr', k=4)",
        family="poisson",
        method="REML",
    ).fit(d["X_multi"], d["y_multi"])
    _assert_free_match(m_ti, r["ti"])

    m_sel = GAMCore(
        "s(0, bs='cr', k=10)", family="poisson", method="REML", select=True
    ).fit(d["x"], d["y"])
    _assert_free_match(m_sel, r["sel"])

    m_re = GAMCore("s(4, bs='re') + l(3)", family="poisson", method="REML").fit(
        d["X_multi"], d["y_multi"]
    )
    _assert_free_match(m_re, r["re"])

    m_noint = GAMCore(
        "s(0, bs='cr', k=8, sp=1.0)", family="poisson", fit_intercept=False, method="REML"
    ).fit(d["x"], d["y"], offset=d["off"])
    np.testing.assert_allclose(
        m_noint.fitted(offset=d["off"]), r["noint"]["fitted"], rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(m_noint.deviance(), r["noint"]["deviance"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        m_noint.statistics_["null_deviance"],
        r["noint"]["null_deviance"],
        rtol=1e-7,
        atol=1e-8,
    )


def test_stress_usability_and_guards():
    rng = np.random.default_rng(55)
    x = np.linspace(0.0, 1.0, 100)

    # Sparse high-zero counts
    y_sparse = rng.poisson(np.exp(-2.2 + 1.5 * x)).astype(float)
    m_sparse = PoissonGAM(k=8, bs="cr", method="REML").fit(x, y_sparse)
    assert np.all(np.isfinite(m_sparse.coef_))
    assert np.all(np.isfinite(m_sparse.fitted())) and np.all(m_sparse.fitted() > 0.0)

    # Large counts
    y_large = rng.poisson(np.exp(6.0 + 0.6 * np.sin(2.0 * np.pi * x))).astype(float)
    m_large = PoissonGAM(k=8, bs="cr", method="REML").fit(x, y_large)
    assert np.all(np.isfinite(m_large.coef_))
    assert np.all(np.isfinite(m_large.fitted()))

    # All-zero constant response
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_zero = PoissonGAM(k=8, bs="cr", method="REML").fit(x, np.zeros_like(x))
    assert np.all(np.isfinite(m_zero.coef_))
    assert m_zero.statistics_["constant_response"] is True

    # Invalid scale & family guards
    with pytest.raises(ValueError, match="known-scale"):
        GAMCore("s(0)", family="poisson", scale=2.0).fit(x, y_sparse)
    m_scale_ok = GAMCore("s(0)", family="poisson", scale=1.0).fit(x, y_sparse)
    assert m_scale_ok.scale_ == 1.0

    with pytest.raises(ValueError, match="family='poisson'"):
        PoissonGAM(family="gaussian")

    sklearn_base = pytest.importorskip("sklearn.base")
    cloned = sklearn_base.clone(PoissonGAM(k=8, family="poisson"))
    assert isinstance(cloned, PoissonGAM)
    assert cloned._fam.name == "poisson"

    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"x": x, "log_exposure": 0.3 * (x - 0.5)})
    m_df = GAMCore("s(x, bs='cr', k=8) + offset(log_exposure)", family="poisson").fit(
        df, y_sparse
    )
    assert np.all(np.isfinite(m_df.predict(df)))
    assert "s(x)" in m_df.summary()


def test_wood_poisson_gridsearch_vs_r(r_poisson_suite):
    d = r_poisson_suite
    k_grid = [6, 8]
    lam_grid = [0.1, 1.0, 10.0]
    m_gs = PoissonGAM(bs="cr", method="GCV.Cp").gridsearch(
        d["x"], d["y"], lam=lam_grid, n_splines=k_grid
    )
    r = run_r(
        """
        df <- data.frame(x = as.numeric(payload$x), y = as.numeric(payload$y))
        ks <- as.integer(payload$ks)
        sps <- as.numeric(payload$sps)
        ctrl <- list(epsilon = 1e-12, maxit = 200)
        best <- NULL
        for (k in ks) {
          for (sp in sps) {
            m <- gam(y ~ s(x, bs="cr", k=k, sp=sp), data=df, family=poisson(),
                     method="GCV.Cp", control=ctrl)
            if (is.null(best) || m$gcv.ubre < best$ubre) {
              best <- list(
                k = k,
                sp = sp,
                ubre = as.numeric(m$gcv.ubre),
                deviance = as.numeric(deviance(m)),
                coef = as.numeric(coef(m)),
                fitted = as.numeric(fitted(m))
              )
            }
          }
        }
        cat(toJSON(best, auto_unbox=TRUE, digits=15))
        """,
        {"x": d["x"], "y": d["y"], "ks": k_grid, "sps": lam_grid},
    )
    assert m_gs.n_splines == r["k"]
    assert m_gs.lam == r["sp"]
    perm = [*range(1, len(m_gs.coef_)), 0]
    np.testing.assert_allclose(m_gs.statistics_["UBRE"], r["ubre"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(m_gs.deviance(), r["deviance"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(m_gs.coef_, np.asarray(r["coef"])[perm], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(m_gs.fitted(), r["fitted"], rtol=1e-7, atol=1e-8)


def test_small_exposure_tiny_mu_parity_vs_mgcv():
    if RSCRIPT_PATH is None:
        pytest.skip("Rscript not installed.")
    import magli.eilers as eilers

    rng = np.random.default_rng(777)
    n = 100
    x = np.linspace(0.0, 1.0, n)
    off_tiny = np.where(x > 0.7, -35.0, 0.0)
    y_tiny = np.where(x > 0.7, 0.0, rng.poisson(np.exp(0.5 + x)).astype(float))
    y_tiny[-1] = 1.0

    r = run_r(
        """
        x <- as.numeric(payload$x)
        y <- as.numeric(payload$y)
        off <- as.numeric(payload$off)
        ctrl <- list(epsilon = 1e-12, maxit = 200)
        m_fix <- gam(y ~ s(x, bs="cr", k=8, sp=1e4), family=poisson(),
                     offset=off, method="REML", control=ctrl)
        m_free <- gam(y ~ s(x, bs="cr", k=8), family=poisson(),
                      offset=off, method="REML", control=ctrl)
        m_glm <- glm(y ~ x + offset(off), family=poisson(),
                     control=glm.control(epsilon=1e-12, maxit=100))
        pack <- function(m) list(
          sp = as.numeric(m$sp),
          score = as.numeric(m$gcv.ubre),
          edf = sum(m$edf),
          deviance = as.numeric(deviance(m)),
          loglik = as.numeric(logLik(m)),
          fitted = as.numeric(fitted(m))
        )
        cat(toJSON(list(
          fix = pack(m_fix),
          free = pack(m_free),
          glm = list(
            deviance = as.numeric(deviance(m_glm)),
            loglik = as.numeric(logLik(m_glm)),
            fitted = as.numeric(fitted(m_glm))
          )
        ), auto_unbox=TRUE, digits=15))
        """,
        {"x": x, "y": y_tiny, "off": off_tiny},
    )

    m_fix = GAMCore("s(0, bs='cr', k=8, sp=10000.0)", family="poisson", method="REML").fit(
        x, y_tiny, offset=off_tiny
    )
    np.testing.assert_allclose(m_fix.fitted(offset=off_tiny), r["fix"]["fitted"], rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose(m_fix.deviance(), r["fix"]["deviance"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.loglikelihood(), r["fix"]["loglik"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.statistics_["score"], r["fix"]["score"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m_fix.edf_, r["fix"]["edf"], rtol=1e-6, atol=1e-7)

    m_free = GAMCore("s(0, bs='cr', k=8)", family="poisson", method="REML").fit(
        x, y_tiny, offset=off_tiny
    )
    np.testing.assert_allclose(m_free.fitted(offset=off_tiny), r["free"]["fitted"], rtol=1e-4, atol=1e-16)
    np.testing.assert_allclose(m_free.deviance(), r["free"]["deviance"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.loglikelihood(), r["free"]["loglik"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.statistics_["score"], r["free"]["score"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m_free.edf_, r["free"]["edf"], atol=1e-3)

    # Analytic REML and UBRE gradients at rho = log(1e4) must match FD even when mu ~ 4e-15.
    m_tmp = GAMCore("s(0, bs='cr', k=8)", family="poisson", method="REML")
    x_2d = x.reshape(-1, 1)
    m_tmp._compile(x_2d)
    m_tmp._compute_coef_slices()
    X_t = m_tmp._build_model_matrix(x_2d)
    p = X_t.shape[1]
    S_list = []
    for term, (s0, s1) in zip(m_tmp._terms, m_tmp._coef_slices):
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[s0:s1, s0:s1] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, [None], p)
    fam = resolve_family("poisson")
    w = np.ones(n, dtype=float)
    rho = np.array([np.log(1e4)])
    h = 1e-5
    for method in ("REML", "GCV.CP"):
        _, grad = _eval_wood_family_criterion(
            rho, X_t, y_tiny, w, off_tiny, n, method, 1.0, pen, fam, compute_grad=True
        )
        fp = _eval_wood_family_criterion(
            rho + h, X_t, y_tiny, w, off_tiny, n, method, 1.0, pen, fam
        )[0]
        fm = _eval_wood_family_criterion(
            rho - h, X_t, y_tiny, w, off_tiny, n, method, 1.0, pen, fam
        )[0]
        fd = (fp - fm) / (2.0 * h)
        np.testing.assert_allclose(grad[0], fd, rtol=1e-5, atol=1e-6)

    # Eilers unpenalized GLM parity on the same tiny-exposure dataset.
    me_glm = eilers.GAMCore("l(0)", family="poisson").fit(x, y_tiny, offset=off_tiny)
    np.testing.assert_allclose(me_glm.fitted(offset=off_tiny), r["glm"]["fitted"], rtol=1e-6, atol=1e-16)
    np.testing.assert_allclose(me_glm.deviance(), r["glm"]["deviance"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(me_glm.loglikelihood(), r["glm"]["loglik"], rtol=1e-6, atol=1e-7)
