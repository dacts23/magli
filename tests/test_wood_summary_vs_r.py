"""Gaussian summary/inference parity between magli.wood and R's mgcv (p-values, AIC, edf2, CI, predict terms, by, re)."""

import numpy as np
import pytest

from magli.wood import GAMCore
from test_wood_vs_r import RSCRIPT_PATH, run_r_gam

CASES = {
    # name: (magli formula, mgcv formula, method, weighted)
    "ti_factor_linear": (
        "s(0,bs='cr',k=8)+s(1,bs='cr',k=8)+ti(0,1,bs='cr',k=4)+f(2,coding='dummy')+l(3)",
        'y~s(x0,bs="cr",k=8)+s(x1,bs="cr",k=8)+ti(x0,x1,bs="cr",k=4)+g+z',
        "REML",
        False,
    ),
    "additive_weighted_gcv": (
        "s(0,bs='tp',k=8)+s(1,bs='cr',k=8)+l(3)",
        'y~s(x0,bs="tp",k=8)+s(x1,bs="cr",k=8)+z',
        "GCV.Cp",
        True,
    ),
    # weak signal so mgcv's edf2 is not capped at edf1
    "additive_reml_uncapped_edf2": (
        "s(0,bs='cr',k=10)+s(1,bs='cr',k=10)",
        'y2~s(x0,bs="cr",k=10)+s(x1,bs="cr",k=10)',
        "REML",
        False,
    ),
}


@pytest.fixture(scope="module")
def data_and_r():
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    rng = np.random.default_rng(1)
    n = 200
    x0, x1, z = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.normal(size=n)
    g = rng.integers(0, 4, n).astype(float)
    y = (
        np.sin(2 * np.pi * x0) + 0.5 * x1**2 + x0 * x1
        + np.array([0, 0.5, -0.3, 0.2])[g.astype(int)] + 0.3 * z + rng.normal(0, 0.2, n)
    )
    y2 = np.sin(3 * x0) + 0.6 * x1**2 + rng.normal(0, 0.7, n)
    w = rng.uniform(0.5, 2, n)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)
    blocks = []
    for name, (_, rf, method, weighted) in CASES.items():
        wt = ", weights=w" if weighted else ""
        blocks.append(
            f'm<-gam({rf},data=d,method="{method}"{wt}); sm<-summary(m); pr<-predict(m,se.fit=TRUE)\n'
            f'out[["{name}"]]<-list(rsq=sm$r.sq,dev=sm$dev.expl,score=as.numeric(m$gcv.ubre),'
            f"aic=AIC(m),ll=as.numeric(logLik(m)),edf=as.numeric(sm$s.table[,1]),"
            f"refdf=as.numeric(sm$s.table[,2]),F=as.numeric(sm$s.table[,3]),p=as.numeric(sm$s.table[,4]),"
            f"ptab=sm$p.table[,c(1,2,4)],pterms=if(!is.null(sm$pTerms.table)) sm$pTerms.table else NULL,"
            f"se=as.numeric(pr$se.fit),fit=as.numeric(pr$fit))"
        )
    script = (
        "suppressPackageStartupMessages({library(mgcv);library(jsonlite)})\n"
        f"d<-data.frame(x0=c({f(x0)}),x1=c({f(x1)}),g=factor(c({f(g)})),z=c({f(z)}),y=c({f(y)}),y2=c({f(y2)}),w=c({f(w)}))\n"
        "out<-list()\n" + "\n".join(blocks) + "\ncat(toJSON(out,digits=14,auto_unbox=TRUE))"
    )
    return np.column_stack([x0, x1, g, z]), {"y": y, "y2": y2}, w, run_r_gam(script)


@pytest.mark.parametrize("case", list(CASES))
def test_summary_inference_vs_r(data_and_r, case):
    X, ys, w, r = data_and_r
    formula, rform, method, weighted = CASES[case]
    y = ys["y2"] if rform.startswith("y2") else ys["y"]
    gam = GAMCore(formula, method=method).fit(X, y, weights=w if weighted else None)
    o, st = r[case], gam.statistics_
    n_s = len(o["edf"])
    smooth = [i for i, t in enumerate(gam._terms) if type(t).__name__ in ("_WoodSplineTerm", "_WoodTensorTerm")]

    assert np.max(np.abs(gam.predict(X) - np.array(o["fit"]))) < 5e-4  # REML optima agree to optimizer tolerance only
    assert np.isclose(st["r_sq_adj"], o["rsq"], atol=1e-5)
    assert np.isclose(st["deviance_explained"], o["dev"], atol=1e-6)
    assert np.isclose(gam.loglikelihood(), o["ll"], atol=1e-4)
    assert np.isclose(gam.aic(), o["aic"], atol=1e-3)
    assert np.allclose([st["edf_per_term"][i] for i in smooth], o["edf"], atol=1e-3)
    assert np.allclose([st["ref_df_per_term"][i] for i in smooth], o["refdf"], rtol=1e-3)
    assert np.allclose([st["f_stat_per_term"][i] for i in smooth], o["F"], rtol=2e-3)
    assert np.allclose([st["p_values_per_term"][i] for i in smooth], o["p"], rtol=5e-3, atol=1e-5)
    ci = gam.confidence_intervals(X)
    assert np.allclose((ci[:, 1] - ci[:, 0]) / 2 / 1.959963984540054, o["se"], rtol=1e-4)
    assert n_s == len(smooth)

    # Parametric table parity: intercept, factor levels, and linear term vs R's summary p.table.
    lines = gam.summary().splitlines()
    ptab_py = []
    for ln in lines[lines.index("Parametric coefficients:") + 2 :]:
        parts = ln.split()
        if not parts:
            break
        ptab_py.append((float(parts[1]), float(parts[2]), float(parts[4])))
    ptab_r = np.array(o["ptab"], dtype=float).reshape(len(ptab_py), 3)
    assert np.allclose(ptab_py, ptab_r, atol=2e-3)

    param = [i for i in range(len(gam._terms)) if i not in smooth]
    if param and o["pterms"] is not None:
        pterms_r = np.array(o["pterms"], dtype=float).reshape(len(param), 3)
        assert np.allclose([st["ref_df_per_term"][i] for i in param], pterms_r[:, 0], rtol=1e-6)
        assert np.allclose([st["f_stat_per_term"][i] for i in param], pterms_r[:, 1], rtol=2e-3)
        assert np.allclose([st["p_values_per_term"][i] for i in param], pterms_r[:, 2], atol=1e-4)


def test_predict_terms_and_se_fit_vs_r():
    """Verify predict(type='terms', se_fit=True) against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    rng = np.random.default_rng(42)
    n = 60
    x0, x1 = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x0) + x1**2 + rng.normal(0, 0.1, n)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)
    script = f"""
    suppressPackageStartupMessages({{library(mgcv);library(jsonlite)}})
    d <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), y=c({f(y)}))
    m <- gam(y ~ s(x0, bs="cr", k=6) + s(x1, bs="cr", k=6), data=d, method="REML")
    pr <- predict(m, type="terms", se.fit=TRUE)
    cat(toJSON(list(fit=as.matrix(pr$fit), se=as.matrix(pr$se.fit)), digits=14))
    """
    r = run_r_gam(script)
    X = np.column_stack([x0, x1])
    gm = GAMCore("s(0, bs='cr', k=6) + s(1, bs='cr', k=6)", method="REML").fit(X, y)

    terms_fit, terms_se = gm.predict(X, type="terms", se_fit=True)
    assert np.max(np.abs(terms_fit - np.array(r["fit"]))) < 1e-3
    assert np.max(np.abs(terms_se - np.array(r["se"]))) < 1e-4

    p0, s0 = gm.partial_dependence(0, X, se_fit=True)
    assert np.allclose(p0, terms_fit[:, 0])
    assert np.allclose(s0, terms_se[:, 0])


def test_varying_coefficient_by_vs_r():
    """Verify varying-coefficient smooth s(x, by=z) against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    rng = np.random.default_rng(123)
    n = 80
    x0 = rng.uniform(0, 1, n)
    z = rng.uniform(0.2, 1.5, n)
    y = np.sin(2 * np.pi * x0) * z + rng.normal(0, 0.1, n)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)
    script = f"""
    suppressPackageStartupMessages({{library(mgcv);library(jsonlite)}})
    d <- data.frame(x0=c({f(x0)}), z=c({f(z)}), y=c({f(y)}))
    m <- gam(y ~ s(x0, by=z, bs="cr", k=8), data=d, method="REML")
    sm <- summary(m)
    cat(toJSON(list(
      fit=as.numeric(fitted(m)),
      edf=as.numeric(sum(m$edf)),
      sp=as.numeric(m$sp),
      sig2=as.numeric(m$sig2),
      F=as.numeric(sm$s.table[,3]),
      p=as.numeric(sm$s.table[,4])
    ), digits=14))
    """
    r = run_r_gam(script)
    X = np.column_stack([x0, z])
    gm = GAMCore("s(0, by=1, bs='cr', k=8)", method="REML").fit(X, y)
    st = gm.statistics_

    assert np.max(np.abs(gm.predict(X) - np.array(r["fit"]))) < 5e-4
    assert np.isclose(st["edof"], r["edf"], atol=1e-3)
    assert np.isclose(st["scale"], r["sig2"], rtol=1e-3)
    assert np.allclose(st["sp"], r["sp"], rtol=5e-2)
    assert np.allclose(st["f_stat_per_term"], r["F"], rtol=5e-2)
    assert np.allclose(st["p_values_per_term"], r["p"], atol=1e-6)
    assert "s(0,by=1)" in gm.summary()


def test_random_effects_re_vs_r():
    """Verify random effect smooth s(g, bs='re') and reTest/recov against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    rng = np.random.default_rng(99)
    n = 90
    g = rng.integers(0, 5, n)
    g2 = rng.integers(0, 4, n)
    x = rng.uniform(0, 1, n)
    eff = np.array([-0.6, 0.3, 0.9, -0.4, 0.0])
    eff2 = np.array([0.2, -0.2, 0.1, -0.1])
    y = np.sin(2 * np.pi * x) + eff[g] + eff2[g2] + rng.normal(0, 0.25, n)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)
    script = f"""
    suppressPackageStartupMessages({{library(mgcv);library(jsonlite)}})
    d <- data.frame(x=c({f(x)}), g=factor(c({f(g)})), g2=factor(c({f(g2)})), y=c({f(y)}))
    m <- gam(y ~ s(x, bs="cr", k=6) + s(g, bs="re") + s(g2, bs="re"), data=d, method="REML")
    sm <- summary(m)
    cat(toJSON(list(
      fit=as.numeric(fitted(m)),
      edf=as.numeric(sum(m$edf)),
      sp=as.numeric(m$sp),
      sig2=as.numeric(m$sig2),
      refdf=as.numeric(sm$s.table[,2]),
      F=as.numeric(sm$s.table[,3]),
      p=as.numeric(sm$s.table[,4])
    ), digits=14))
    """
    r = run_r_gam(script)
    X = np.column_stack([x, g.astype(float), g2.astype(float)])
    gm = GAMCore("s(0, bs='cr', k=6) + s(1, bs='re') + s(2, bs='re')", method="REML").fit(X, y)
    st = gm.statistics_

    assert np.max(np.abs(gm.predict(X) - np.array(r["fit"]))) < 1e-3
    assert np.isclose(st["edof"], r["edf"], atol=1e-3)
    assert np.isclose(st["scale"], r["sig2"], rtol=1e-3)
    assert np.allclose(st["sp"], r["sp"], rtol=5e-2)
    assert np.allclose(st["ref_df_per_term"], r["refdf"], rtol=1e-3)
    assert np.allclose(st["f_stat_per_term"], r["F"], rtol=5e-3)
    assert np.allclose(st["p_values_per_term"], r["p"], atol=1e-4)


def test_select_shrinkage_smooths():
    """Verify select=True and null.space.dim==0 smooths (ts/cs/cc/cp) match R mgcv."""
    rng = np.random.default_rng(7)
    n = 60
    X = rng.uniform(0, 1, (n, 2))
    # pure noise on feature 1
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, n)
    gm = GAMCore("s(0, bs='tp', k=8) + s(1, bs='cr', k=8)", select=True, method="REML").fit(X, y)
    # feature 1 should shrink towards 0 edf via null-space penalty H = U_0 U_0^T
    assert gm._terms[0].bs == "tp"
    assert gm._terms[1].bs == "cr"
    assert gm.statistics_["edf_per_term"][1] < 1.5
    assert gm.statistics_["p_values_per_term"][0] < 1e-6
    assert gm.statistics_["p_values_per_term"][1] > 0.01
    gm_ps_bs = GAMCore("s(0, bs='ps', k=8) + s(1, bs='bs', k=8)", select=True, method="REML").fit(X, y)
    assert gm_ps_bs.statistics_["edf_per_term"][1] < 1.0
    assert gm_ps_bs.statistics_["p_values_per_term"][0] < 1e-6
    # R mgcv itself gives p ~ 0.0427 on this seed=7 sample (both shrunken edf < 1.0)
    assert gm_ps_bs.statistics_["p_values_per_term"][1] > 0.01
    if RSCRIPT_PATH:
        f = lambda a: ",".join(f"{v:.15g}" for v in a)
        r = run_r_gam(f"""
        suppressPackageStartupMessages({{library(mgcv);library(jsonlite)}})
        d <- data.frame(x0=c({f(X[:,0])}), x1=c({f(X[:,1])}), y=c({f(y)}))
        m_sh <- gam(y ~ s(x0, bs="tp", k=8) + s(x1, bs="cr", k=8), data=d, method="REML", select=TRUE)
        sm_sh <- summary(m_sh)
        m <- gam(y ~ s(x0, bs="cc", k=8) + s(x1, bs="cp", k=8), data=d, method="REML")
        sm <- summary(m)
        cat(toJSON(list(
          sh_edf=as.numeric(sm_sh$s.table[,1]), sh_refdf=as.numeric(sm_sh$s.table[,2]),
          sh_F=as.numeric(sm_sh$s.table[,3]), sh_p=as.numeric(sm_sh$s.table[,4]),
          refdf=as.numeric(sm$s.table[,2]), F=as.numeric(sm$s.table[,3]), p=as.numeric(sm$s.table[,4])
        ), digits=14))
        """)
        assert np.allclose(gm.statistics_["edf_per_term"], r["sh_edf"], atol=1e-4)
        assert np.allclose(
            np.array(gm.statistics_["f_stat_per_term"]) * np.array(gm.statistics_["ref_df_per_term"]),
            np.array(r["sh_F"]) * np.array(r["sh_refdf"]),
            rtol=1e-4,
            atol=1e-4,
        )
        assert np.allclose(gm.statistics_["p_values_per_term"], r["sh_p"], atol=1e-5)
        gm_cyc = GAMCore("s(0, bs='cc', k=8) + s(1, bs='cp', k=8)", method="REML").fit(X, y)
        st_cyc = gm_cyc.statistics_
        assert np.allclose(st_cyc["ref_df_per_term"], r["refdf"], rtol=1e-3)
        assert np.allclose(st_cyc["f_stat_per_term"], r["F"], rtol=2e-3)
        assert np.allclose(st_cyc["p_values_per_term"], r["p"], atol=1e-4)


def test_audit4_fixed_cases_vs_r():
    """Verify audit fixes (extreme weights, large by, te/ti with string re, _liu2) against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    from magli.wood import LinGAM
    from magli.wood._tests import _liu2

    rng = np.random.default_rng(42)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)

    x50 = np.linspace(0.0, 1.0, 50)
    y50 = (np.sin(2.0 * np.pi * x50) + rng.normal(0.0, 0.2, 50)) * 1e4
    w_var = rng.uniform(0.5, 2.0, 50)
    z_unit = rng.uniform(1.0, 5.0, 50)
    y_by = np.sin(2.0 * np.pi * x50) * z_unit + rng.normal(0.0, 0.2, 50)

    x40 = np.linspace(0.0, 1.0, 40)
    g40_str = np.tile(["a", "b", "c", "d"], 10)
    g_eff = {"a": 1.0, "b": -0.5, "c": 0.2, "d": -0.8}
    y40 = (
        np.array([np.sin(2.0 * np.pi * xi) * g_eff[gi] + g_eff[gi] for xi, gi in zip(x40, g40_str)])
        + rng.normal(0.0, 0.1, 40)
    )
    g_r = ",".join(f'"{s}"' for s in g40_str)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d50 <- data.frame(
          x=c({f(x50)}), y=c({f(y50)}),
          w_lo=rep(1e-8, 50), w_hi=rep(1e12, 50),
          w_vlo=c({f(w_var * 1e-8)}), z_hi=c({f(z_unit * 1e6)}), y_by=c({f(y_by)})
        )
        pack <- function(m) {{
          sm <- summary(m)
          list(
            fit=as.numeric(fitted(m)), edf=sum(m$edf), sp=as.numeric(m$sp),
            sig2=as.numeric(m$sig2), score=as.numeric(m$gcv.ubre),
            ll=as.numeric(logLik(m)), p=as.numeric(sm$s.table[,4])
          )
        }}
        d40 <- data.frame(x=c({f(x40)}), g=factor(c({g_r})), y=c({f(y40)}))
        out <- list(
          w_lo_reml  = pack(gam(y ~ s(x, bs="cr", k=10), data=d50, method="REML", weights=w_lo)),
          w_hi_reml  = pack(gam(y ~ s(x, bs="cr", k=10), data=d50, method="REML", weights=w_hi)),
          w_vlo_reml = pack(gam(y ~ s(x, bs="cr", k=10), data=d50, method="REML", weights=w_vlo)),
          w_vlo_gcv  = pack(gam(y ~ s(x, bs="cr", k=10), data=d50, method="GCV.Cp", weights=w_vlo)),
          by_hi      = pack(gam(y_by ~ s(x, by=z_hi, bs="cr", k=8), data=d50, method="REML")),
          te_re      = pack(gam(y ~ te(x, g, bs=c("cr", "re"), k=c(5, 4)), data=d40, method="REML")),
          ti_re      = pack(gam(y ~ s(x, bs="cr", k=5) + s(g, bs="re") + ti(x, g, bs=c("cr", "re"), k=c(5, 4)), data=d40, method="REML")),
          liu_pos    = mgcv:::liu2(2.0, c(1.0, 0.8, 0.5), c(1, 1, 1))
        )
        cat(toJSON(out, digits=14, auto_unbox=TRUE))
        """
    )

    def assert_parity(model, X_in, ro, *, fit_atol=1e-4, tol=1e-4, sp_start=0):
        st = model.statistics_
        assert np.allclose(model.predict(X_in), ro["fit"], atol=fit_atol)
        assert np.isclose(st["edof"], ro["edf"], atol=tol)
        assert np.allclose(st["sp"][sp_start:], np.atleast_1d(ro["sp"])[sp_start:], rtol=tol)
        assert np.isclose(st["scale"], ro["sig2"], rtol=tol)
        assert np.isclose(st["score"], ro["score"], atol=tol)
        assert np.isclose(model.loglikelihood(), ro["ll"], atol=tol)
        assert np.allclose(st["p_values_per_term"], np.atleast_1d(ro["p"]), atol=tol)

    assert_parity(LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=np.full(50, 1e-8)), x50, r["w_lo_reml"])
    assert_parity(LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=np.full(50, 1e12)), x50, r["w_hi_reml"])
    assert_parity(LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=w_var * 1e-8), x50, r["w_vlo_reml"])
    assert_parity(LinGAM(k=10, bs="cr", method="GCV.Cp").fit(x50, y50, weights=w_var * 1e-8), x50, r["w_vlo_gcv"])
    X_by = np.column_stack([x50, z_unit * 1e6])
    assert_parity(GAMCore("s(0, by=1, bs='cr', k=8)", method="REML").fit(X_by, y_by), X_by, r["by_hi"], fit_atol=1e-5)

    X40 = np.empty((40, 2), dtype=object)
    X40[:, 0] = x40
    X40[:, 1] = g40_str
    m_te_re = GAMCore("te(0, 1, bs=['cr', 're'], k=[5, 4])", method="REML").fit(X40, y40)
    assert m_te_re._terms[0].n_coefs == 20
    assert_parity(m_te_re, X40, r["te_re"], fit_atol=5e-4, tol=1e-3)

    m_ti_re = GAMCore("s(0, bs='cr', k=5) + s(1, bs='re') + ti(0, 1, bs=['cr', 're'], k=[5, 4])", method="REML").fit(X40, y40)
    assert m_ti_re._terms[2].n_coefs == 16
    assert m_ti_re.statistics_["sp"][0] > 1e5 and r["ti_re"]["sp"][0] > 1e5
    assert_parity(m_ti_re, X40, r["ti_re"], fit_atol=5e-4, tol=1e-3, sp_start=1)

    assert np.isclose(_liu2(2.0, np.array([1.0, 0.8, 0.5]), np.array([1.0, 1.0, 1.0])), r["liu_pos"], atol=1e-12)


def test_audit5_fixed_cases_vs_r():
    """Verify audit5 fixes (high-scale/low-noise REML, multi-RE wood_re_test, gridsearch winner) vs R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    import warnings
    from scipy import stats as scipy_stats
    from magli.wood import LinGAM

    rng = np.random.default_rng(123)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)

    x100 = np.linspace(0.0, 1.0, 100)
    y_hi_cr = 1e5 * (3.0 * x100 + 2.0) + rng.normal(0.0, 10.0, 100)
    y_lo_cr = 3.0 * x100 + 2.0 + rng.normal(0.0, 1e-4, 100)
    y_hi_bs = 1e5 * (3.0 * x100 + 2.0) + rng.normal(0.0, 10.0, 100)
    y_sin = np.sin(2.0 * np.pi * x100) + rng.normal(0.0, 0.2, 100)

    g1 = np.tile(["a", "b", "c", "d"], 15)
    g2 = np.tile(["u", "v", "w"], 20)
    x60 = np.linspace(0.0, 1.0, 60)
    y60 = (
        np.sin(2.0 * np.pi * x60)
        + np.where(g1 == "a", 1.2, np.where(g1 == "b", -0.8, 0.1))
        + np.where(g2 == "u", 0.08, -0.04)
        + rng.normal(0.0, 0.2, 60)
    )
    g1_r = ",".join(f'"{s}"' for s in g1)
    g2_r = ",".join(f'"{s}"' for s in g2)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d100 <- data.frame(
          x=c({f(x100)}), y_hi_cr=c({f(y_hi_cr)}), y_lo_cr=c({f(y_lo_cr)}),
          y_hi_bs=c({f(y_hi_bs)}), y_sin=c({f(y_sin)})
        )
        d60 <- data.frame(g1=factor(c({g1_r})), g2=factor(c({g2_r})), x=c({f(x60)}), y=c({f(y60)}))
        pack <- function(m) {{
          sm <- summary(m)
          pr <- predict(m, se.fit=TRUE)
          list(
            fit=as.numeric(pr$fit), se_fit=as.numeric(pr$se.fit),
            edf=sum(m$edf), sp=as.numeric(m$sp),
            sig2=as.numeric(m$sig2), score=as.numeric(m$gcv.ubre),
            ll=as.numeric(logLik(m)), aic=as.numeric(AIC(m)),
            refdf=as.numeric(sm$s.table[,2]),
            F=as.numeric(sm$s.table[,3]),
            p=as.numeric(sm$s.table[,4])
          )
        }}
        out <- list(
          hi_cr = pack(gam(y_hi_cr ~ s(x, k=10, bs="cr"), data=d100, method="REML")),
          lo_cr = pack(gam(y_lo_cr ~ s(x, k=10, bs="cr"), data=d100, method="REML")),
          hi_bs = pack(gam(y_hi_bs ~ s(x, k=10, bs="bs"), data=d100, method="REML")),
          re2   = pack(gam(y ~ s(g1, bs="re") + s(g2, bs="re") + s(x, k=8, bs="cr"), data=d60, method="REML")),
          gs6   = pack(gam(y_sin ~ s(x, k=6, bs="cr"), data=d100, method="REML")),
          gs10  = pack(gam(y_sin ~ s(x, k=10, bs="cr"), data=d100, method="REML"))
        )
        cat(toJSON(out, digits=14, auto_unbox=TRUE))
        """
    )

    X60 = np.empty((60, 3), dtype=object)
    X60[:, 0] = g1
    X60[:, 1] = g2
    X60[:, 2] = x60

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m_hi_cr = LinGAM(k=10, bs="cr").fit(x100, y_hi_cr)
        m_lo_cr = LinGAM(k=10, bs="cr").fit(x100, y_lo_cr)
        m_hi_bs = LinGAM(k=10, bs="bs").fit(x100, y_hi_bs)
    assert not [w for w in wrec if issubclass(w.category, RuntimeWarning)]

    z = float(scipy_stats.norm.ppf(0.975))
    for model, X_in, ro in [
        (m_hi_cr, x100, r["hi_cr"]),
        (m_lo_cr, x100, r["lo_cr"]),
        (m_hi_bs, x100, r["hi_bs"]),
    ]:
        st = model.statistics_
        pred, se = model.predict(X_in, se_fit=True)
        ci = model.confidence_intervals(X_in, width=0.95)
        assert np.allclose(pred, ro["fit"], rtol=1e-5, atol=5e-3)
        assert np.allclose(se, ro["se_fit"], rtol=2e-3, atol=1e-7)
        assert np.allclose(ci[:, 0], np.asarray(ro["fit"]) - z * np.asarray(ro["se_fit"]), rtol=1e-4, atol=5e-3)
        assert np.allclose(ci[:, 1], np.asarray(ro["fit"]) + z * np.asarray(ro["se_fit"]), rtol=1e-4, atol=5e-3)
        assert np.isclose(st["edof"], ro["edf"], atol=5e-3)
        assert np.isclose(st["scale"], ro["sig2"], rtol=1e-4)
        assert np.isclose(st["score"], ro["score"], atol=5e-3)
        assert np.isclose(model.loglikelihood(), ro["ll"], atol=5e-3)
        assert np.allclose(st["p_values_per_term"], np.atleast_1d(ro["p"]), atol=1e-4)

    m_re2 = GAMCore("s(0, bs='re') + s(1, bs='re') + s(2, k=8, bs='cr')").fit(X60, y60)
    st_re2 = m_re2.statistics_
    ro_re2 = r["re2"]
    assert np.allclose(m_re2.predict(X60), ro_re2["fit"], atol=1e-6)
    assert np.isclose(st_re2["edof"], ro_re2["edf"], atol=1e-5)
    assert np.allclose(st_re2["sp"], ro_re2["sp"], rtol=1e-4)
    assert np.isclose(st_re2["scale"], ro_re2["sig2"], rtol=1e-5)
    assert np.allclose(st_re2["ref_df_per_term"], ro_re2["refdf"], rtol=1e-4)
    assert np.allclose(st_re2["f_stat_per_term"], ro_re2["F"], rtol=1e-4)
    assert np.allclose(st_re2["p_values_per_term"], ro_re2["p"], atol=1e-4)

    m_gs = GAMCore("s(0, bs='cr')").gridsearch(x100, y_sin, k=[6, 10])
    ro_gs = r[f"gs{m_gs._terms[0].k}"]
    assert np.allclose(m_gs.predict(x100), ro_gs["fit"], atol=1e-5)
    assert np.isclose(m_gs.aic(), ro_gs["aic"], atol=1e-3)
    assert np.allclose(m_gs.statistics_["f_stat_per_term"], np.atleast_1d(ro_gs["F"]), rtol=1e-4)
    assert np.allclose(m_gs.statistics_["p_values_per_term"], np.atleast_1d(ro_gs["p"]), atol=1e-4)


def test_audit6_fixed_cases_vs_r():
    """Verify audit6 fixes (is_re on small sp, collinear/singular H, overlapping large-by penalties) vs R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(42)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)

    # Shared dataset for Cases A & B (tiny sp + bs='re')
    n_ab = 90
    x_ab = rng.uniform(0.0, 1.0, n_ab)
    g_ab = rng.integers(0, 5, n_ab).astype(float)
    eff_ab = np.array([-0.6, 0.3, 0.9, -0.4, 0.0])
    y_ab = np.sin(2.0 * np.pi * x_ab) + eff_ab[g_ab.astype(int)] + rng.normal(0.0, 0.25, n_ab)

    # Shared dataset for Cases C, D, E (singular / collinear models)
    n_cde = 60
    g_cde = rng.integers(0, 4, n_cde).astype(float)
    x_cde = rng.uniform(0.0, 1.0, n_cde)
    y_g = np.array([1.0, 2.0, 3.0, 4.0])[g_cde.astype(int)] + rng.normal(0.0, 0.2, n_cde)
    y_x = np.sin(2.0 * np.pi * x_cde) + rng.normal(0.0, 0.2, n_cde)

    # Dataset for Case F (select=True with large by scale)
    n_f = 80
    x_f = np.linspace(0.0, 1.0, n_f)
    z_f = rng.uniform(1.0, 5.0, n_f) * 1e6
    y_f = np.sin(2.0 * np.pi * x_f) * (z_f / 1e6) + rng.normal(0.0, 0.1, n_f)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        dab <- data.frame(x=c({f(x_ab)}), g=factor(c({f(g_ab)})), y=c({f(y_ab)}))
        dcde <- data.frame(g=factor(c({f(g_cde)})), x=c({f(x_cde)}), x2=c({f(x_cde)}), y_g=c({f(y_g)}), y_x=c({f(y_x)}))
        df <- data.frame(x=c({f(x_f)}), z=c({f(z_f)}), y=c({f(y_f)}))
        pack_s <- function(m) {{
          sm <- summary(m)
          list(
            fit=as.numeric(fitted(m)), edf=sum(m$edf), sp=as.numeric(m$sp),
            sig2=as.numeric(m$sig2), score=as.numeric(m$gcv.ubre),
            refdf=as.numeric(sm$s.table[,2]), F=as.numeric(sm$s.table[,3]),
            p=as.numeric(sm$s.table[,4]), ptab=sm$p.table
          )
        }}
        mD <- gam(y_x ~ x + x2, data=dcde, method="REML")
        smD <- summary(mD)
        out <- list(
          caseA = pack_s(gam(y ~ s(x, bs="cc", k=6, sp=1e-10) + s(g, bs="re"), data=dab, method="REML")),
          caseB = pack_s(gam(y ~ s(x, bs="ts", k=6, sp=1e-10) + s(g, bs="re"), data=dab, method="REML")),
          caseC = pack_s(gam(y_x ~ s(x, bs="cr", k=6, sp=0) + x2, data=dcde, method="REML")),
          caseD = list(
            fit=as.numeric(fitted(mD)), edf=sum(mD$edf), sig2=as.numeric(mD$sig2),
            coef=as.numeric(coef(mD)), ptab=smD$p.table
          ),
          caseE = pack_s(gam(y_g ~ s(g, bs="re", sp=0), data=dcde, method="REML")),
          caseF = pack_s(gam(y ~ s(x, by=z, bs="cr", k=8), select=TRUE, data=df, method="REML"))
        )
        cat(toJSON(out, digits=14, auto_unbox=TRUE))
        """
    )

    X_ab = np.column_stack([x_ab, g_ab])
    for key, form in [
        ("caseA", "s(0, bs='cc', k=6, sp=1e-10) + s(1, bs='re')"),
        ("caseB", "s(0, bs='ts', k=6, sp=1e-10) + s(1, bs='re')"),
    ]:
        gm = GAMCore(form, method="REML").fit(X_ab, y_ab)
        ro = r[key]
        st = gm.statistics_
        assert np.max(np.abs(gm.predict(X_ab) - np.array(ro["fit"]))) < 1e-4
        assert np.isclose(st["edof"], ro["edf"], atol=1e-4)
        assert np.isclose(st["scale"], ro["sig2"], rtol=1e-4)
        assert np.allclose(st["sp"][1:], np.atleast_1d(ro["sp"]), rtol=5e-2)
        assert np.allclose(st["ref_df_per_term"], ro["refdf"], rtol=1e-3)
        assert np.allclose(st["f_stat_per_term"], ro["F"], rtol=1e-3)
        assert np.allclose(st["p_values_per_term"], ro["p"], atol=1e-6)

    # Case C: collinear smooth (sp=0) + linear term
    X_xx = np.column_stack([x_cde, x_cde])
    mC = GAMCore("s(0, bs='cr', k=6, sp=0.0) + l(1)", method="REML").fit(X_xx, y_x)
    roC = r["caseC"]
    stC = mC.statistics_
    assert np.max(np.abs(mC.predict(X_xx) - np.array(roC["fit"]))) < 1e-6
    assert np.isclose(stC["edof"], roC["edf"], atol=1e-5)
    assert np.isclose(stC["scale"], roC["sig2"], rtol=1e-5)
    assert np.isclose(stC["ref_df_per_term"][0], roC["refdf"], rtol=1e-4)
    # R pivoted QR zeroes x2 while magli's min-norm pseudoinverse splits the collinear slope
    assert np.isclose(stC["f_stat_per_term"][0], roC["F"], rtol=5e-2)
    assert np.isclose(stC["p_values_per_term"][0], roC["p"], atol=1e-6)

    # Case D: collinear l(0) + l(1)
    mD = GAMCore("l(0) + l(1)", method="REML").fit(X_xx, y_x)
    roD = r["caseD"]
    stD = mD.statistics_
    assert np.max(np.abs(mD.predict(X_xx) - np.array(roD["fit"]))) < 1e-10
    assert np.isclose(stD["edof"], roD["edf"], atol=1e-8)
    assert np.isclose(stD["scale"], roD["sig2"], rtol=1e-8)
    assert np.isclose(mD.coef_[0] + mD.coef_[1], roD["coef"][1], atol=1e-8)
    assert np.isclose(mD.intercept_, roD["ptab"][0][0], atol=1e-8)
    assert np.isclose(stD["se"][-1], roD["ptab"][0][1], rtol=1e-6)
    assert np.all(np.isfinite(stD["se"])) and np.max(stD["se"]) < 10.0

    # Case E: singular s(0, bs='re', sp=0.0)
    mE = GAMCore("s(0, bs='re', sp=0.0)", method="REML").fit(g_cde, y_g)
    roE = r["caseE"]
    stE = mE.statistics_
    assert np.max(np.abs(mE.predict(g_cde) - np.array(roE["fit"]))) < 1e-10
    assert np.isclose(stE["edof"], roE["edf"], atol=1e-6)
    assert np.isclose(stE["scale"], roE["sig2"], rtol=1e-6)
    assert stE["f_stat_per_term"][0] > 100.0 and stE["p_values_per_term"][0] < 1e-10

    # Case F: select=True with large by scale
    X_f = np.column_stack([x_f, z_f])
    mF = GAMCore("s(0, by=1, bs='cr', k=8)", select=True, method="REML").fit(X_f, y_f)
    roF = r["caseF"]
    stF = mF.statistics_
    assert np.max(np.abs(mF.predict(X_f) - np.array(roF["fit"]))) < 1e-5
    assert np.isclose(stF["edof"], roF["edf"], atol=1e-4)
    assert np.isclose(stF["scale"], roF["sig2"], rtol=1e-4)
    assert np.allclose(stF["sp"], roF["sp"], rtol=1e-3)
    assert np.isclose(stF["score"], roF["score"], atol=1e-4)
    assert np.isclose(stF["f_stat_per_term"][0], roF["F"], rtol=1e-3)
    assert np.isclose(stF["p_values_per_term"][0], roF["p"], atol=1e-6)


def test_check_and_anova_vs_r():
    """Verify model.check() (mgcv::k.check) and model.anova() (mgcv::anova.gam) against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(77)
    n = 150
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    g = rng.integers(0, 4, n).astype(float)
    y = np.sin(4.0 * np.pi * x0) + 0.6 * x1**2 + 0.5 * x0 * x1 + rng.normal(0.0, 0.2, n)
    X = np.column_stack([x0, x1, g])
    f = lambda a: ",".join(f"{v:.15g}" for v in a)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), g=factor(c({f(g)})), y=c({f(y)}))
        m0 <- gam(y ~ s(x0, bs="cr", k=4), data=d, method="REML")
        m1 <- gam(y ~ s(x0, bs="cr", k=12), data=d, method="REML")
        m2 <- gam(y ~ s(x0, bs="cr", k=12) + s(x1, bs="cr", k=6) + ti(x0, x1, bs="cr", k=4) + s(g, bs="re"), data=d, method="REML")
        kc0 <- mgcv:::k.check(m0, n.rep=400)
        kc2 <- mgcv:::k.check(m2, n.rep=400)
        an012 <- anova(m0, m1, m2, test="F")
        cat(toJSON(list(
          kc0=unname(as.matrix(kc0)),
          kc2=unname(as.matrix(kc2)),
          res_df=an012$`Resid. Df`,
          res_dev=an012$`Resid. Dev`,
          df=an012$Df,
          dev=an012$Deviance,
          F=an012$F,
          p=an012$`Pr(>F)`
        ), digits=14, auto_unbox=TRUE))
        """
    )

    m0 = GAMCore("s(0, bs='cr', k=4)", method="REML").fit(X, y)
    m1 = GAMCore("s(0, bs='cr', k=12)", method="REML").fit(X, y)
    m2 = GAMCore("s(0, bs='cr', k=12) + s(1, bs='cr', k=6) + ti(0, 1, bs='cr', k=4) + s(2, bs='re')", method="REML").fit(X, y)

    # 1. k-index check: low k=4 on sin(4*pi*x0) has k-index < 1 and tiny p-value; 2D ti and re match mgcv
    c0 = m0.check(X, y, n_rep=400, seed=0)
    assert c0["k_prime"] == [3]
    assert np.isclose(c0["edf"][0], r["kc0"][0][1], atol=1e-4)
    assert np.isclose(c0["k_index"][0], r["kc0"][0][2], rtol=1e-3)
    assert c0["k_index"][0] < 0.7 and c0["p_value"][0] < 0.01

    c2 = m2.check(X, y, n_rep=400, seed=0)
    assert c2["k_prime"] == [11, 5, 9, 4]
    assert np.allclose(c2["edf"], [row[1] for row in r["kc2"]], atol=1e-3)
    assert np.allclose(c2["k_index"][:3], [r["kc2"][0][2], r["kc2"][1][2], r["kc2"][2][2]], rtol=5e-3)
    assert np.isnan(c2["k_index"][3]) and np.isnan(c2["p_value"][3])
    assert "k-index" in c2["summary"]

    # 2. Multi-model anova() matches mgcv::anova.gam(..., test="F")
    assert m0.anova() == m0.summary()
    an = m0.anova(m1, m2)
    assert np.allclose(an["res_df"], r["res_df"], atol=1e-3)
    assert np.allclose(an["res_dev"], r["res_dev"], atol=1e-4)
    assert np.allclose(an["df"][1:], r["df"][1:], atol=1e-3)
    assert np.allclose(an["deviance"][1:], r["dev"][1:], atol=1e-4)
    assert np.allclose(an["f_stat"][1:], r["F"][1:], rtol=1e-3)
    assert np.allclose(an["p_value"][1:], r["p"][1:], atol=1e-6)
    assert "Analysis of Deviance Table" in an["summary"]


def test_review_fixes_vs_r():
    """Verify mixed-scale singular H (balanced _eigh_pinv_solve) and integer-X te() check() against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(42)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)

    # 1. Mixed-scale singular H: huge sp on s(0) + collinear small-scale l(1)+l(2)
    n1 = 80
    x0 = rng.uniform(0.0, 1.0, n1)
    x1 = rng.uniform(0.0, 0.05, n1)
    y1 = np.sin(2.0 * np.pi * x0) + 20.0 * x1 + rng.normal(0.0, 0.1, n1)
    X1 = np.column_stack([x0, x1, x1])

    # 2. Integer-X te() check() where x0 is steep and x1 is flat
    n2 = 120
    X_int = np.column_stack([rng.permutation(n2), rng.integers(0, 100, n2)])
    y2 = 10.0 * np.sin(X_int[:, 0] / 12.0) + rng.normal(0.0, 0.2, n2)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d1 <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), x2=c({f(x1)}), y=c({f(y1)}))
        m1 <- gam(y ~ s(x0, bs="cr", k=8, sp=1e12) + x1 + x2, data=d1, method="REML")
        d2 <- data.frame(x0=c({f(X_int[:, 0])}), x1=c({f(X_int[:, 1])}), y=c({f(y2)}))
        m2 <- gam(y ~ te(x0, x1, bs="cr", k=4), data=d2, method="REML")
        kc2 <- mgcv:::k.check(m2, n.rep=400)
        cat(toJSON(list(
          m1=list(fit=as.numeric(fitted(m1)), edf=sum(m1$edf), sig2=m1$sig2, x_sum=coef(m1)[["x1"]]+coef(m1)[["x2"]]),
          kc2=unname(as.matrix(kc2))
        ), digits=14, auto_unbox=TRUE))
        """
    )

    m1 = GAMCore("s(0, bs='cr', k=8, sp=1e12) + l(1) + l(2)", method="REML").fit(X1, y1)
    st1 = m1.statistics_
    assert np.max(np.abs(m1.predict(X1) - np.array(r["m1"]["fit"]))) < 5e-5
    assert np.isclose(st1["edof"], r["m1"]["edf"], atol=1e-4)
    assert np.isclose(st1["scale"], r["m1"]["sig2"], rtol=1e-4)
    assert np.isclose(m1.coef_[-3] + m1.coef_[-2], r["m1"]["x_sum"], rtol=1e-4)

    m2 = GAMCore("te(0, 1, bs='cr', k=4)", method="REML").fit(X_int, y2)
    c_int = m2.check(X_int, y2, n_rep=400, seed=0)
    c_flt = m2.check(X_int.astype(float), y2, n_rep=400, seed=0)
    assert np.isclose(c_int["k_index"][0], c_flt["k_index"][0], rtol=1e-12)
    assert np.isclose(c_int["k_index"][0], r["kc2"][0][2], rtol=5e-3)
    assert c_int["k_index"][0] < 0.3 and c_int["p_value"][0] < 0.01


def test_audit7_fixed_cases_vs_r():
    """Verify audit7 edge-case fixes (periodic non-cubic GAMCore, <U32> check, by check/plot, 2-level re, bs/edf2) vs R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from magli.wood import LinGAM

    rng = np.random.default_rng(7)
    f = lambda a: ",".join(f"{v:.15g}" for v in a)
    n = 80
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.5, 2.0, n)

    y_per = np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.1, n)
    cats = np.tile(["ctrl", "treat"], n // 2)
    y_mix = (cats == "treat").astype(float) * 1.5 + np.sin(2 * np.pi * x0) * np.cos(2 * np.pi * x1) + rng.normal(0.0, 0.15, n)
    y_by_te = np.sin(2 * np.pi * x0) * np.cos(2 * np.pi * x1) * x2 + rng.normal(0.0, 0.1, n)
    grp3 = np.tile([0, 1, 2], n // 3 + 1)[:n]
    y_gre3 = np.sin(2 * np.pi * x0) * (grp3 + 1) + rng.normal(0.0, 0.1, n)
    by_bin = np.r_[np.zeros(50), np.ones(n - 50)]
    y_by = np.sin(2 * np.pi * x0) * by_bin + rng.normal(0.0, 0.1, n)
    grp2 = np.tile([0, 1], n // 2)
    y_re2 = 2.0 * grp2 + np.sin(2 * np.pi * x0) * (grp2 + 1) + rng.normal(0.0, 0.1, n)
    y_bs = np.sin(2 * np.pi * x0) + rng.normal(0.0, 0.1, n)
    y_add = np.sin(2 * np.pi * x0) + 0.8 * x1**2 + rng.normal(0.0, 0.1, n)

    cats_r = ",".join(f'"{c}"' for c in cats)
    grp3_r = ",".join(str(int(v)) for v in grp3)
    grp2_r = ",".join(str(int(v)) for v in grp2)

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d <- data.frame(
          x0=c({f(x0)}), x1=c({f(x1)}), x2=c({f(x2)}),
          f=factor(c({cats_r})), g3=factor(c({grp3_r})), g2=factor(c({grp2_r})),
          zbin=c({f(by_bin)}), y_per=c({f(y_per)}), y_mix=c({f(y_mix)}),
          y_by_te=c({f(y_by_te)}), y_gre3=c({f(y_gre3)}), y_by=c({f(y_by)}),
          y_re2=c({f(y_re2)}), y_bs=c({f(y_bs)}), y_add=c({f(y_add)})
        )
        pack <- function(m) list(
          fit=as.numeric(fitted(m)), sp=as.numeric(m$sp),
          edf=sum(m$edf), edf2=sum(m$edf2),
          sig2=as.numeric(m$sig2), score=as.numeric(m$gcv.ubre),
          aic=as.numeric(AIC(m)), dev_expl=summary(m)$dev.expl
        )
        m_mix <- gam(y_mix ~ f + te(x0, x1, bs="cr", k=4), data=d, method="REML")
        m_byte <- gam(y_by_te ~ te(x0, x1, bs="cr", k=4, by=x2), data=d, method="REML")
        m_gre3 <- gam(y_gre3 ~ te(x0, g3, bs=c("cr", "re"), k=c(6, 3)), data=d, method="REML")
        m_by <- gam(y_by ~ s(x0, by=zbin, bs="cr", k=8), data=d, method="REML")
        grid_x <- seq(0, 1, length.out=40)
        gre3_curves <- lapply(levels(d$g3), function(lv) {{
          as.numeric(predict(m_gre3, newdata=data.frame(x0=grid_x, g3=factor(rep(lv, 40), levels=levels(d$g3))), type="terms")[,1])
        }})
        by_curve <- as.numeric(predict(m_by, newdata=data.frame(x0=grid_x, zbin=rep(1, 40)), type="terms")[,1])
        out <- list(
          per = pack(gam(y_per ~ s(x0, bs="cc", k=10), data=d, method="REML")),
          mix = c(pack(m_mix), list(kc=unname(as.matrix(mgcv:::k.check(m_mix, n.rep=400))))),
          byte_kc = unname(as.matrix(mgcv:::k.check(m_byte, n.rep=400))),
          gre3 = c(pack(m_gre3), list(curves=gre3_curves, kc=unname(as.matrix(mgcv:::k.check(m_gre3, n.rep=400))))),
          s_by = c(pack(m_by), list(curve=by_curve)),
          re2_s = pack(gam(y_re2 ~ s(g2, bs="re", k=2), data=d, method="REML")),
          re2_te = pack(gam(y_re2 ~ te(x0, g2, bs=c("cr", "re"), k=c(5, 2)), data=d, method="REML")),
          bs32 = pack(gam(y_bs ~ s(x0, bs="bs", k=8, m=c(3, 2)), data=d, method="REML")),
          bs21 = pack(gam(y_bs ~ s(x0, bs="bs", k=8, m=c(2, 1)), data=d, method="REML")),
          multi = pack(gam(y_add ~ s(x0, bs="cr", k=8) + s(x1, bs="ps", k=8, m=c(2, 2)), data=d, method="REML"))
        )
        cat(toJSON(out, digits=14, auto_unbox=TRUE))
        """
    )

    def check_fit(model, X_in, ro, *, fit_tol=1e-5, sp_rtol=1e-3, edf_tol=1e-4, aic_tol=1e-2):
        assert np.allclose(model.predict(X_in), ro["fit"], atol=fit_tol)
        assert np.allclose(model.statistics_["sp"], np.atleast_1d(ro["sp"]), rtol=sp_rtol)
        assert np.isclose(model.edf_, ro["edf"], atol=edf_tol)
        assert np.isclose(model.scale_, ro["sig2"], rtol=1e-4)
        assert np.isclose(model.statistics_["score"], ro["score"], atol=1e-3)
        assert np.isclose(model.aic(), ro["aic"], atol=aic_tol)
        assert np.isclose(model.deviance_explained(), ro["dev_expl"], atol=1e-5)

    # 1. Non-cubic periodic GAMCore (bs='ps' and bs='bs' with constraint='periodic')
    for bs in ("ps", "bs"):
        m_per = GAMCore(f"s(0, bs='{bs}', constraint='periodic')", spline_order=2).fit(x0, y_per)
        check_fit(m_per, x0, r["per"])

    # 2. Mixed string-typed (<U32>) array in fit() and check()
    X_u = np.column_stack([cats, x0, x1])
    assert X_u.dtype.kind == "U"
    m_mix = GAMCore("f(0) + te(1, 2, bs='cr', k=4)").fit(X_u, y_mix)
    check_fit(m_mix, X_u, r["mix"])
    chk_mix = m_mix.check(X_u, y_mix, n_rep=400, seed=0)
    assert np.isclose(chk_mix["k_index"][0], r["mix"]["kc"][0][2], rtol=1e-3)

    # 3. te(..., by=...) check() matches R mgcv::k.check; flat zero-by te on 2D wave still detects structure
    X_byte = np.column_stack([x0, x1, x2])
    m_byte = GAMCore("te(0, 1, bs='cr', k=4, by=2)").fit(X_byte, y_by_te)
    chk_byte = m_byte.check(X_byte, y_by_te, n_rep=400, seed=0)
    assert np.isclose(chk_byte["k_index"][0], r["byte_kc"][0][2], rtol=1e-3)

    y_wave = np.sin(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * x1)
    X_z0 = np.column_stack([x0, x1, np.zeros(n)])
    chk_z0 = GAMCore("te(0, 1, bs='cr', k=4, by=2)").fit(X_z0, y_wave).check(X_z0, y_wave, n_rep=400, seed=0)
    assert chk_z0["k_index"][0] < 0.85 and chk_z0["p_value"][0] < 0.01

    # 4. Integer-coded te(cr, re) and binary s(0, by=1) parity + plot_decomposition()
    X_gre3 = np.column_stack([x0, grp3])
    m_gre3 = GAMCore("te(0, 1, bs=['cr', 're'], k=[6, 3])").fit(X_gre3, y_gre3)
    check_fit(m_gre3, X_gre3, r["gre3"])
    chk_gre3 = m_gre3.check(X_gre3, y_gre3, n_rep=400, seed=0)
    assert r["gre3"]["kc"][0][2] == "NA" or r["gre3"]["kc"][0][2] is None or np.isnan(r["gre3"]["kc"][0][2])
    assert np.isnan(chk_gre3["k_index"][0]) and np.isnan(chk_gre3["p_value"][0])
    fig_g3, axes_g3 = m_gre3.plot_decomposition(X_gre3, y_gre3, n_grid=40)
    assert len(axes_g3[1].lines) == 4  # 3 group curves + zero line
    for lv in range(3):
        assert np.allclose(axes_g3[1].lines[lv].get_ydata(), r["gre3"]["curves"][lv], atol=1e-5)
    plt.close(fig_g3)

    X_by = np.column_stack([x0, by_bin])
    m_by = GAMCore("s(0, by=1, bs='cr', k=8)").fit(X_by, y_by)
    check_fit(m_by, X_by, r["s_by"])
    fig_by, axes_by = m_by.plot_decomposition(X_by, y_by, n_grid=40)
    assert "by=1" in axes_by[1].get_title()
    assert np.allclose(axes_by[1].lines[0].get_ydata(), r["s_by"]["curve"], atol=1e-5)
    plt.close(fig_by)

    # 6. 2-level random effect with k=2
    m_re2_s = GAMCore("s(0, bs='re', k=2)").fit(grp2, y_re2)
    check_fit(m_re2_s, grp2, r["re2_s"], sp_rtol=5e-3)
    m_re2_l = LinGAM(bs="re", k=2).fit(grp2, y_re2)
    check_fit(m_re2_l, grp2, r["re2_s"], sp_rtol=5e-3)
    X_re2 = np.column_stack([x0, grp2])
    m_re2_te = GAMCore("te(0, 1, bs=['cr', 're'], k=[5, 2])").fit(X_re2, y_re2)
    check_fit(m_re2_te, X_re2, r["re2_te"])

    # 10. bs='bs' via unified _spline_design(deriv=m2)
    m_bs32 = GAMCore("s(0, bs='bs', k=8, m=(3, 2))").fit(x0, y_bs)
    check_fit(m_bs32, x0, r["bs32"])
    m_bs21 = GAMCore("s(0, bs='bs', k=8, m=(2, 1))").fit(x0, y_bs)
    check_fit(m_bs21, x0, r["bs21"])

    # 12 & 13. solve_triangular in _edf2_per_coef + deviance_explained()
    X_multi = np.column_stack([x0, x1])
    m_multi = GAMCore("s(0, bs='cr', k=8) + s(1, bs='ps', k=8, m=(2, 2))").fit(X_multi, y_add)
    check_fit(m_multi, X_multi, r["multi"])
    assert np.isclose(m_multi.statistics_["edof_aic"], r["multi"]["edf2"], atol=1e-3)



