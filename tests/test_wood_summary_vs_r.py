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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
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
        def f(a):
            return ",".join(f"{v:.15g}" for v in a)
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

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
        assert np.allclose(st["sp"], np.atleast_1d(ro["sp"]), rtol=5e-2)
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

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
    single = m0.anova()
    assert single["summary"] == m0.summary()
    assert "p_table" in single and "pTerms_table" in single and "s_table" in single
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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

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
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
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


def test_audit8_fixes_vs_r():
    """Verify ponytail-audit fixes against R mgcv across all edge-case configs."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli.wood import LinGAM

    rng = np.random.default_rng(77)
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
    n = 100
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    by_v = rng.uniform(10.0, 50.0, n)
    by_bin = np.r_[np.zeros(70), np.ones(n - 70)]
    g_re = rng.integers(0, 4, n)
    g_col = rng.integers(0, 5, n)

    y_sig = np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.1, n)
    y_te_lin = by_v * (np.sin(2.0 * np.pi * x0) + 0.5 * x1) + rng.normal(0.0, 2.0, n)
    y_re_by = np.array([1.5, -0.5, 2.0, -1.0])[g_re] * by_bin + rng.normal(0.0, 0.15, n)
    y_3d = (np.array([-1.0, 0.5, 1.2])[g_re % 3] * (np.sin(2.0 * np.pi * x0) + 0.8 * x1**2)
            + rng.normal(0.0, 0.2, n))
    y_col = 0.5 * g_col + rng.normal(0.0, 1.0, n)
    y_noise = rng.normal(0.0, 1.0, n)

    # Concrete demo formula data
    age = rng.uniform(1.0, 90.0, 120)
    wc = rng.uniform(0.30, 0.60, 120)
    cem = rng.integers(0, 3, 120)
    temp = rng.uniform(15.0, 35.0, 120)
    y_conc = (55.0 * (1.0 - np.exp(-0.09 * age)) - 35.0 * (wc - 0.30)
              + np.array([0.0, 8.0, 5.0])[cem] + 0.08 * (temp - 25.0)
              + 0.12 * age * (0.60 - wc) + rng.normal(0.0, 2.5, 120))

    # Wide n < p RE + 6 linear terms
    X_w6 = rng.uniform(0.0, 1.0, (10, 6))
    g_w6 = np.arange(10) % 5
    y_w6 = rng.normal(0.0, 1.0, 10)

    # 12-term Wood GAM (tests _psum_chisq and _edf2_per_coef)
    X12 = rng.uniform(0.0, 1.0, (250, 12))
    y12 = sum(np.sin(2.0 * np.pi * X12[:, j]) / (j + 1) for j in range(12)) + rng.normal(0.0, 0.2, 250)

    # Extra edge cases for ponytail-review fixes (separate RNG to preserve existing draws)
    rng_ext = np.random.default_rng(99)
    y_cc_small = np.sin(2.0 * np.pi * x0) + 1.25 * rng_ext.normal(0.0, 1.0, n)
    g0_s = np.array(["a", "b", "c"])[g_re % 3]
    g1_s = np.array(["u", "v", "w"])[rng_ext.integers(0, 3, n)]
    g2_s = np.array(["p", "q", "r"])[rng_ext.integers(0, 3, n)]
    eff0, eff1 = {"a": 0.8, "b": -0.6, "c": 0.2}, {"u": 0.5, "v": -0.3, "w": 0.0}
    y_all_re = np.array([eff0[a] * eff1[b] for a, b in zip(g0_s, g1_s)]) + rng_ext.normal(0.0, 0.3, n)
    med_g3 = round(float(np.median(g_re % 3)))
    def fs(a):
        return ",".join(f'"{v}"' for v in a)

    r_x12 = "\n".join(f"x12_{j} <- c({f(X12[:, j])})" for j in range(12))
    r_cols12 = ", ".join(f"x12_{j}=x12_{j}" for j in range(12))
    r_f12 = " + ".join(f"s(x12_{j}, bs='cr', k=8)" for j in range(12))

    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d <- data.frame(
          x0=c({f(x0)}), x1=c({f(x1)}), by_bin=c({f(by_bin)}),
          g_re=factor(c({f(g_re)})), g3=factor(c({f(g_re % 3)})),
          g_col1=factor(c({f(g_col)})), g_col2=factor(c({f(g_col)})), y_sig=c({f(y_sig)}),
          y_te_lin=c({f(y_te_lin)}), y_re_by=c({f(y_re_by)}),
          y_3d=c({f(y_3d)}), y_col=c({f(y_col)}), y_noise=c({f(y_noise)}),
          y_cc_small=c({f(y_cc_small)}), idx=c({f(np.arange(n))}),
          a0=factor(c({fs(g0_s)})), a1=factor(c({fs(g1_s)})), a2=factor(c({fs(g2_s)})),
          y_all_re=c({f(y_all_re)})
        )
        dc <- data.frame(age=c({f(age)}), wc=c({f(wc)}), cem=factor(c({f(cem)})), temp=c({f(temp)}), y=c({f(y_conc)}))
        dw <- data.frame(g=factor(c({f(g_w6)})), x1=c({f(X_w6[:, 0])}), x2=c({f(X_w6[:, 1])}),
                         x3=c({f(X_w6[:, 2])}), x4=c({f(X_w6[:, 3])}), x5=c({f(X_w6[:, 4])}),
                         x6=c({f(X_w6[:, 5])}), y=c({f(y_w6)}))
        {r_x12}
        d12 <- data.frame({r_cols12}, y12=c({f(y12)}))
        pack <- function(m) {{
          sm <- summary(m)
          list(
            fit=as.numeric(fitted(m)), sp=as.numeric(m$sp),
            edf=sum(m$edf), edf2=sum(m$edf2),
            sig2=as.numeric(m$sig2), aic=as.numeric(AIC(m)),
            refdf=as.numeric(sm$s.table[, 2]),
            F=as.numeric(sm$s.table[, 3]),
            p=as.numeric(sm$s.table[, 4])
          )
        }}
        m_re_by <- gam(y_re_by ~ s(g_re, bs="re", by=by_bin), data=d, method="REML")
        re_lvls <- lapply(levels(d$g_re), function(lv) {{
          as.numeric(predict(m_re_by, newdata=data.frame(g_re=factor(lv, levels=levels(d$g_re)), by_bin=1.0), type="terms")[, 1])
        }})
        m_te3d <- gam(y_3d ~ te(g3, x0, x1, bs=c("re", "cr", "cr"), k=c(3, 4, 4)), data=d, method="REML")
        te3d_slice <- as.numeric(predict(
          m_te3d,
          newdata=data.frame(g3=factor("{med_g3}", levels=levels(d$g3)),
                             x0=seq(min(d$x0), max(d$x0), length.out=30),
                             x1=median(d$x1)),
          type="terms"
        )[, 1])
        m_all_re <- gam(y_all_re ~ te(a0, a1, a2, bs=c("re", "re", "re")), data=d, method="REML")
        bars_all_re <- as.numeric(predict(
          m_all_re,
          newdata=data.frame(a0=factor(sort(unique(c({fs(g0_s)}))), levels=levels(d$a0)),
                             a1=factor("{g1_s[0]}", levels=levels(d$a1)),
                             a2=factor("{g2_s[0]}", levels=levels(d$a2))),
          type="terms"
        )[, 1])
        out <- list(
          sig=pack(gam(y_sig ~ s(x0, bs="cr", k=8), data=d, method="REML")),
          te_sel=pack(gam(y_te_lin ~ te(x0, x1, bs="cr", k=4), data=d, method="REML", select=TRUE)),
          re_col=pack(gam(y_col ~ s(g_col1, bs="re") + s(g_col2, bs="re"), data=d, method="REML")),
          cc_noise=pack(gam(y_noise ~ s(x0, bs="cc", k=6), data=d, method="REML")),
          cc_small_p=pack(gam(y_cc_small ~ s(x0, bs="cc", k=6), data=d, method="REML")),
          re_by=c(pack(m_re_by), list(bars=unlist(re_lvls))),
          te3d=c(pack(m_te3d), list(slice=te3d_slice)),
          all_re=c(pack(m_all_re), list(bars=bars_all_re)),
          conc=pack(gam(y ~ s(age, k=10) + s(wc, k=6) + ti(age, wc, k=6) + cem + temp, data=dc, method="REML")),
          wide=pack(gam(y ~ s(g, bs="re") + x1 + x2 + x3 + x4 + x5 + x6, data=dw, method="REML")),
          m_int=pack(gam(y_sig ~ s(idx, bs="cr", k=6) + g_re, data=d, method="REML")),
          m12=pack(gam(as.formula(paste("y12 ~", "{r_f12}")), data=d12, method="REML"))
        )
        cat(toJSON(out, digits=14, auto_unbox=TRUE))
        """
    )

    # 1. Scale invariance + y=0 overflow fix in wood_test_stat
    for scale_fac in (1e-50, 1e-150):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            m_tiny = LinGAM(k=8, bs="cr", method="REML").fit(x0, y_sig * scale_fac)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        st_t = m_tiny.statistics_
        assert np.isclose(st_t["edof"], r["sig"]["edf"], atol=1e-4)
        assert np.isclose(st_t["ref_df_per_term"][0], r["sig"]["refdf"], atol=1e-4)
        assert np.isclose(st_t["f_stat_per_term"][0], r["sig"]["F"], rtol=1e-3)
        assert np.isclose(st_t["p_values_per_term"][0], r["sig"]["p"], atol=1e-6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        m_y0 = GAMCore("te(0, 1, k=4)", method="REML").fit(np.column_stack([x0, x1]), np.zeros(n))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert m_y0.statistics_["f_stat_per_term"][0] == 0.0
    assert np.isclose(m_y0.statistics_["p_values_per_term"][0], 1.0, atol=1e-9)

    # 2. Concrete demo formula parity (identifiable functional ANOVA s + s + ti + f + l)
    X_conc = np.column_stack([age, wc, cem.astype(float), temp])
    m_conc = GAMCore("s(0, k=10) + s(1, k=6) + ti(0, 1, k=6) + f(2) + l(3)", method="REML").fit(X_conc, y_conc)
    assert np.allclose(m_conc.predict(X_conc), r["conc"]["fit"], atol=1e-3)
    assert np.isclose(m_conc.edf_, r["conc"]["edf"], atol=2e-3)
    assert np.isclose(m_conc.scale_, r["conc"]["sig2"], rtol=1e-3)
    assert np.allclose(m_conc.statistics_["f_stat_per_term"][:3], r["conc"]["F"], rtol=5e-3)
    assert np.allclose(m_conc.statistics_["p_values_per_term"][:3], r["conc"]["p"], atol=1e-4)
    assert np.isclose(m_conc.aic(), r["conc"]["aic"], atol=1e-2)

    # 3. wood_re_test unsquared SVD rank & multi-RE / wide parity
    X2 = np.column_stack([x0, x1])
    m_te_sel = GAMCore("te(0, 1, bs='cr', k=4)", select=True, method="REML").fit(X2, y_te_lin)
    assert np.allclose(m_te_sel.predict(X2), r["te_sel"]["fit"], atol=1e-3)
    assert np.isclose(m_te_sel.statistics_["ref_df_per_term"][0], r["te_sel"]["refdf"], atol=1e-6)
    assert np.isclose(m_te_sel.statistics_["f_stat_per_term"][0], r["te_sel"]["F"], rtol=5e-3)
    assert np.isclose(m_te_sel.statistics_["p_values_per_term"][0], r["te_sel"]["p"], atol=1e-6)

    Xg_col = np.column_stack([g_col.astype(float), g_col.astype(float)])
    m_col = GAMCore("s(0, bs='re') + s(1, bs='re')", method="REML").fit(Xg_col, y_col)
    assert np.allclose(m_col.statistics_["ref_df_per_term"], r["re_col"]["refdf"], atol=1e-6)
    assert np.allclose(m_col.statistics_["f_stat_per_term"], r["re_col"]["F"], rtol=5e-3)
    assert np.allclose(m_col.statistics_["p_values_per_term"], r["re_col"]["p"], atol=1e-4)

    m_cc_n = GAMCore("s(0, bs='cc', k=6)", method="REML").fit(x0, y_noise)
    assert np.isclose(m_cc_n.statistics_["ref_df_per_term"][0], r["cc_noise"]["refdf"], atol=1e-6)
    assert np.isclose(m_cc_n.statistics_["f_stat_per_term"][0], r["cc_noise"]["F"], rtol=5e-3, atol=1e-4)
    assert np.isclose(m_cc_n.statistics_["p_values_per_term"][0], r["cc_noise"]["p"], atol=1e-4)

    X_wide = np.column_stack([g_w6.astype(float), X_w6])
    m_wide = GAMCore("s(0, bs='re') + " + " + ".join(f"l({j})" for j in range(1, 7)), method="REML").fit(X_wide, y_w6)
    assert np.isclose(m_wide.statistics_["ref_df_per_term"][0], r["wide"]["refdf"], atol=1e-6)

    # 4. Varying-coefficient s(..., bs='re', by=...) and 3D te(re, cr, cr) parity + plot_decomposition
    X_re_by = np.column_stack([g_re.astype(float), by_bin])
    m_re_by = GAMCore("s(0, bs='re', by=1)", method="REML").fit(X_re_by, y_re_by)
    assert np.allclose(m_re_by.predict(X_re_by), r["re_by"]["fit"], atol=1e-4)
    assert np.isclose(m_re_by.statistics_["f_stat_per_term"][0], r["re_by"]["F"], rtol=5e-3)
    assert np.isclose(m_re_by.statistics_["p_values_per_term"][0], r["re_by"]["p"], atol=1e-4)
    fig_rb, ax_rb = m_re_by.plot_decomposition(X_re_by, y_re_by)
    bar_heights = [p.get_height() for p in ax_rb[1].patches]
    assert np.allclose(bar_heights, r["re_by"]["bars"], atol=1e-4)
    plt.close(fig_rb)

    X_3d = np.column_stack([(g_re % 3).astype(float), x0, x1])
    m_3d = GAMCore("te(0, 1, 2, bs=['re', 'cr', 'cr'], k=[3, 4, 4])", method="REML").fit(X_3d, y_3d)
    assert np.allclose(m_3d.predict(X_3d), r["te3d"]["fit"], atol=1e-4)
    assert np.isclose(m_3d.edf_, r["te3d"]["edf"], atol=1e-3)
    assert np.isclose(m_3d.statistics_["edof_aic"], r["te3d"]["edf2"], atol=5e-4)
    assert np.isclose(m_3d.aic(), r["te3d"]["aic"], atol=1e-3)
    assert np.isclose(
        m_3d.statistics_["f_stat_per_term"][0] * m_3d.statistics_["ref_df_per_term"][0],
        r["te3d"]["F"] * r["te3d"]["refdf"],
        rtol=1e-3,
    )
    assert np.isclose(m_3d.statistics_["p_values_per_term"][0], r["te3d"]["p"], atol=1e-6)
    X_3d_str = np.empty((n, 3), dtype=object)
    X_3d_str[:, 0] = np.array(["a", "b", "c"])[g_re % 3]
    X_3d_str[:, 1:] = X2
    m_3d_str = GAMCore("te(0, 1, 2, bs=['re', 'cr', 'cr'], k=[3, 4, 4])", method="REML").fit(X_3d_str, y_3d)
    fig_3d, ax_3d = m_3d_str.plot_decomposition(X_3d_str, y_3d, n_grid=30)
    assert np.max(np.abs(ax_3d[1].lines[0].get_ydata())) > 0.1
    plt.close(fig_3d)

    # Review fix 1a: numeric-coded re in 3D te projects along first non-re numeric column and matches R slice
    fig_3d_num, ax_3d_num = m_3d.plot_decomposition(X_3d, y_3d, n_grid=30)
    assert ax_3d_num[1].get_xlabel() == "x[1] (projection)"
    assert np.allclose(ax_3d_num[1].lines[0].get_ydata(), r["te3d"]["slice"], atol=1e-4)
    plt.close(fig_3d_num)

    # Review fix 1b: all-re 3D te fits, tests, and bar-plots vs R mgcv
    X_all_re = np.column_stack([g0_s, g1_s, g2_s]).astype(object)
    m_all_re = GAMCore("te(0, 1, 2, bs=['re', 're', 're'])", method="REML").fit(X_all_re, y_all_re)
    assert np.allclose(m_all_re.predict(X_all_re), r["all_re"]["fit"], atol=1e-5)
    assert np.isclose(m_all_re.edf_, r["all_re"]["edf"], atol=1e-4)
    assert np.isclose(m_all_re.statistics_["edof_aic"], r["all_re"]["edf2"], atol=1e-4)
    assert np.isclose(m_all_re.aic(), r["all_re"]["aic"], atol=1e-4)
    assert np.isclose(m_all_re.statistics_["f_stat_per_term"][0], r["all_re"]["F"], rtol=1e-4)
    assert np.isclose(m_all_re.statistics_["p_values_per_term"][0], r["all_re"]["p"], atol=1e-5)
    fig_ar, ax_ar = m_all_re.plot_decomposition(X_all_re, y_all_re, n_grid=30)
    assert ax_ar[1].get_xlabel() == "x[0] (projection)"
    assert np.allclose([p.get_height() for p in ax_ar[1].patches], r["all_re"]["bars"], atol=1e-4)
    plt.close(fig_ar)

    # Review fix 4: tighter _psum_chisq tolerances preserve small p-value precision vs R mgcv & exact chi2
    from scipy import stats

    from magli.wood._tests import _psum_chisq

    assert abs(_psum_chisq(50.0, np.ones(5), np.ones(5)) - float(stats.chi2.sf(50.0, 5))) < 5e-10
    m_cc_sm = GAMCore("s(0, bs='cc', k=6)", method="REML").fit(x0, y_cc_small)
    assert np.isclose(m_cc_sm.statistics_["f_stat_per_term"][0], r["cc_small_p"]["F"], rtol=1e-3)
    assert np.isclose(m_cc_sm.statistics_["p_values_per_term"][0], r["cc_small_p"]["p"], atol=1e-6)

    # 5 & 6. 12-term Wood GAM: _psum_chisq + _edf2_per_coef parity vs R mgcv
    f12 = " + ".join(f"s({j}, bs='cr', k=8)" for j in range(12))
    m12 = GAMCore(f12, method="REML").fit(X12, y12)
    assert np.allclose(m12.predict(X12), r["m12"]["fit"], atol=1e-3)
    assert np.isclose(m12.edf_, r["m12"]["edf"], atol=1e-3)
    assert np.isclose(m12.statistics_["edof_aic"], r["m12"]["edf2"], atol=1e-3)
    assert np.isclose(m12.aic(), r["m12"]["aic"], atol=2e-3)
    assert np.allclose(m12.statistics_["f_stat_per_term"], r["m12"]["F"], rtol=1e-2)
    assert np.allclose(m12.statistics_["p_values_per_term"], r["m12"]["p"], atol=1e-3)

    # 10. _validate_xyw numeric fast-path still rejects NaN/inf
    X_bad = X2.copy()
    X_bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        GAMCore("s(0) + s(1)").fit(X_bad, y_noise)
    X_int = np.column_stack([np.arange(n), g_re])
    assert X_int.dtype.kind == "i"
    m_int = GAMCore("s(0, bs='cr', k=6) + f(1)").fit(X_int, y_sig)
    X_uint = X_int.astype(np.uint8)
    assert X_uint.dtype.kind == "u"
    m_uint = GAMCore("s(0, bs='cr', k=6) + f(1)").fit(X_uint, y_sig)
    assert np.allclose(m_int.predict(X_int), r["m_int"]["fit"], atol=1e-4)
    assert np.isclose(m_int.edf_, r["m_int"]["edf"], atol=5e-4)
    assert np.isclose(m_int.statistics_["edof_aic"], r["m_int"]["edf2"], atol=1e-3)
    assert np.isclose(m_int.aic(), r["m_int"]["aic"], atol=1e-3)
    assert np.isclose(m_int.statistics_["f_stat_per_term"][0], r["m_int"]["F"], rtol=1e-3)
    assert np.isclose(m_int.statistics_["p_values_per_term"][0], r["m_int"]["p"], atol=1e-4)
    assert np.allclose(m_uint.predict(X_uint), m_int.predict(X_int), atol=1e-12)


def test_audit9_fixes_vs_r():
    """Verify ponytail-audit fixes (check() zero-rsd, k=None defaults, eilers R-only QR & _term_configs, _adopt_fit) vs R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM
    from magli.wood import LinGAM as WoodLinGAM

    rng = np.random.default_rng(9)
    n = 60
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    y_const = np.full(n, 3.0)
    y_quad = x0**2
    y_sin = np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.1, n)
    y_2d = np.sin(2.0 * np.pi * x0) + np.cos(2.0 * np.pi * x1) + 0.5 * x0 * x1 + rng.normal(0.0, 0.1, n)
    X2 = np.column_stack([x0, x1])
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

    script = f"""
    suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
    d <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), yc=c({f(y_const)}), yq=c({f(y_quad)}), ys=c({f(y_sin)}), y2=c({f(y_2d)}))
    pack <- function(m) list(fit=as.numeric(fitted(m)), edf=as.numeric(sum(m$edf)), sp=as.numeric(m$sp),
                             scale=as.numeric(m$sig2), aic=as.numeric(AIC(m)))
    m_s <- gam(ys ~ s(x0), data=d, method="REML")
    m_te <- gam(y2 ~ te(x0, x1), data=d, method="REML")
    m_q <- gam(yq ~ s(x0, k=10, sp=0), data=d, method="REML")
    m_sin <- gam(ys ~ s(x0, bs="cr", k=10), data=d, method="REML")
    m_ps0 <- gam(ys ~ s(x0, bs="ps", k=8, sp=0), data=d, method="REML")
    m_const_reml_err <- tryCatch({{ gam(yc ~ s(x0, k=6), data=d, method="REML"); NULL }}, error=function(e) conditionMessage(e))
    m_const_gcv <- gam(yc ~ s(x0, k=6), data=d, method="GCV.Cp")
    out <- list(
      def_s=pack(m_s),
      def_te=pack(m_te),
      quad=c(pack(m_q), list(kc=unname(as.matrix(mgcv:::k.check(m_q, n.rep=400))))),
      sin_cr=c(pack(m_sin), list(kc=unname(as.matrix(mgcv:::k.check(m_sin, n.rep=400))))),
      ps0=pack(m_ps0),
      const_reml_err=m_const_reml_err,
      const_gcv_kc=unname(as.matrix(mgcv:::k.check(m_const_gcv, n.rep=400)))
    )
    cat(toJSON(out, digits=14, auto_unbox=TRUE, null="null"))
    """
    r = run_r_gam(script)

    # 1. check() on constant y returns nan (no false p=0 alarm); non-zero residual fits still match mgcv::k.check
    m_wc = GAMCore("s(0, k=6)", method="REML").fit(x0, y_const)
    c_wc = m_wc.check(x0, y_const, n_rep=400, seed=0)["terms"][0]
    assert np.isnan(c_wc["k_index"]) and np.isnan(c_wc["p_value"])
    m_wcg = GAMCore("s(0, k=6)", method="GCV.Cp").fit(x0, y_const)
    c_wcg = m_wcg.check(x0, y_const, n_rep=400, seed=0)["terms"][0]
    assert np.isnan(c_wcg["k_index"]) and np.isnan(c_wcg["p_value"])
    m_ec = EilersLinGAM(n_splines=6).fit(x0, y_const)
    c_ec = m_ec.check(x0, y_const, n_rep=400, seed=0)["terms"][0]
    assert np.isnan(c_ec["k_index"]) and np.isnan(c_ec["p_value"])
    # Exact zero-residual case (zero target)
    m_z = EilersLinGAM(n_splines=6).fit(x0, np.zeros(n))
    c_z = m_z.check(x0, np.zeros(n), n_rep=100, seed=0)["terms"][0]
    assert np.isnan(c_z["k_index"]) and np.isnan(c_z["p_value"])
    # Non-zero residual fits match R mgcv::k.check
    m_q = GAMCore("s(0, k=10, sp=0)", method="REML").fit(x0, y_quad)
    c_q = m_q.check(x0, y_quad, n_rep=400, seed=0)["terms"][0]
    assert np.isclose(c_q["k_index"], r["quad"]["kc"][0][2], rtol=1e-6)
    assert c_q["p_value"] == r["quad"]["kc"][0][3]
    m_sin = GAMCore("s(0, bs='cr', k=10)", method="REML").fit(x0, y_sin)
    c_sin = m_sin.check(x0, y_sin, n_rep=400, seed=0)["terms"][0]
    assert np.isclose(c_sin["k_index"], r["sin_cr"]["kc"][0][2], rtol=1e-3)
    assert abs(c_sin["p_value"] - r["sin_cr"]["kc"][0][3]) < 0.08

    # 2. Explicit k=None in Wood matches R mgcv default s(x) (k=10) and te(x0, x1) (k=5)
    m_s_none = GAMCore("s(0, k=None)", method="REML").fit(x0, y_sin)
    assert m_s_none._terms[0].k == 10
    assert np.allclose(m_s_none.predict(x0), r["def_s"]["fit"], atol=1e-4)
    assert np.isclose(m_s_none.edf_, r["def_s"]["edf"], atol=1e-3)
    assert np.isclose(m_s_none.scale_, r["def_s"]["scale"], rtol=1e-3)
    assert np.isclose(m_s_none.aic(), r["def_s"]["aic"], atol=1e-3)

    m_te_none = GAMCore("te(0, 1, k=None)", method="REML").fit(X2, y_2d)
    assert m_te_none._terms[0].k_per == [5, 5]
    assert np.allclose(m_te_none.predict(X2), r["def_te"]["fit"], atol=1e-7)
    assert np.isclose(m_te_none.edf_, r["def_te"]["edf"], atol=1e-7)
    assert np.isclose(m_te_none.scale_, r["def_te"]["scale"], rtol=1e-7)
    assert np.isclose(m_te_none.aic(), r["def_te"]["aic"], atol=1e-6)

    # Eilers also accepts explicit k=None
    assert EilersCore("s(0, k=None)")._terms[0].n_splines == 10
    assert EilersCore("te(0, 1, k=None)")._terms[0].n_splines_per == [5, 5]

    # 3. Eilers R-only QR (n > p) matches full-Q QR and R mgcv unpenalized B-spline fit
    m_eps0 = EilersCore("s(0, n_splines=8, lam=0.0)").fit(x0, y_sin)
    X_eps = m_eps0._build_model_matrix(x0.reshape(-1, 1))
    Q_full, R_full = np.linalg.qr(X_eps)
    coef_full = np.linalg.lstsq(R_full, Q_full.T @ y_sin, rcond=None)[0]
    assert np.allclose(m_eps0.predict(x0), X_eps @ coef_full, atol=1e-6)
    assert np.allclose(m_eps0.predict(x0), r["ps0"]["fit"], atol=1e-3)
    assert np.isclose(m_eps0.edf_, r["ps0"]["edf"], atol=1e-3)

    # Eilers n <= p fallback path works cleanly
    m_ep_small = EilersLinGAM(n_splines=12, lam=1.0).fit(x0[:8], y_sin[:8])
    assert np.all(np.isfinite(m_ep_small.predict(x0[:8])))

    # 4. Eilers _term_configs stays synced after gridsearch on both LinGAM and GAMCore
    el = EilersLinGAM(n_splines=10, lam=1.0)
    el.gridsearch(x0, y_sin, n_splines=[6, 8, 12], lam=[0.01, 0.1, 1.0])
    assert el._term_configs[0]["kwargs"]["n_splines"] == el.n_splines
    assert el._term_configs[0]["kwargs"]["lam"] == el.lam
    assert "k" not in el._term_configs[0]["kwargs"] and "sp" not in el._term_configs[0]["kwargs"]
    el_ref = EilersLinGAM(n_splines=el.n_splines, lam=el.lam).fit(x0, y_sin)
    assert np.allclose(el.predict(x0), el_ref.predict(x0), atol=1e-12)

    ec = EilersCore("s(0, n_splines=5, lam=10.0) + s(1, n_splines=5, lam=10.0)")
    ec.gridsearch(X2, y_2d, n_splines=[6, 8], lam=[0.01, 1.0], search_terms=[0])
    assert ec._term_configs[0]["kwargs"]["n_splines"] == ec._terms[0].n_splines
    assert ec._term_configs[0]["kwargs"]["lam"] == ec._terms[0].lam
    assert ec._term_configs[1]["kwargs"]["n_splines"] == ec._terms[1].n_splines == 5
    assert ec._term_configs[1]["kwargs"]["lam"] == ec._terms[1].lam == 10.0

    # 5. Wood GAMCore._adopt_fit keeps GAMCore and LinGAM gridsearch state synced & matches R mgcv
    wl = WoodLinGAM(k=6, bs="cr")
    wl.gridsearch(x0, y_sin, n_splines=[6, 10])
    assert wl._term_configs[0]["kwargs"]["k"] == wl.n_splines
    assert wl.knots_ is not None and wl.edge_knots_ is not None
    if wl.n_splines == 10:
        assert np.allclose(wl.predict(x0), r["sin_cr"]["fit"], atol=1e-4)
        assert np.isclose(wl.edf_, r["sin_cr"]["edf"], atol=1e-3)
    wc = GAMCore("s(0, bs='cr', k=6)")
    wc.gridsearch(x0, y_sin, k=[10])
    assert wc._term_configs[0]["kwargs"]["k"] == 10
    assert np.allclose(wc.predict(x0), r["sin_cr"]["fit"], atol=1e-4)

    # 6. Docstring accuracy: ThreadPoolExecutor uses threads, not processes
    assert "threads" in EilersLinGAM.gridsearch.__doc__
    assert "processes" not in EilersLinGAM.gridsearch.__doc__


def test_audit10_fixes_vs_r():
    """Verify ponytail-audit fixes 1-11 against R mgcv on the exact edge-case configs."""
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM
    from magli.wood import LinGAM as WoodLinGAM
    from magli.wood import fit_wood_engine
    from magli.wood._optimizer import _gcv_score_and_grad, _setup_penalties

    rng = np.random.default_rng(10)
    n = 80
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    cat = rng.integers(0, 3, n).astype(float)
    y_2d = (
        np.sin(2.0 * np.pi * x0)
        + 0.6 * x1**2
        + np.array([0.0, 0.4, -0.3])[cat.astype(int)]
        + rng.normal(0.0, 0.15, n)
    )
    y_sin = np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.15, n)
    X2 = np.column_stack([x0, x1])
    X_cat = np.column_stack([x0, cat])
    X_tp_small = x0[:6]
    y_tp_small = y_sin[:6]
    x_sat = np.linspace(0.0, 1.0, 6)
    y_sat = np.sin(2.0 * np.pi * x_sat)
    x_gcv = np.linspace(0.0, 1.0, 12)
    y_gcv = np.sin(2.0 * np.pi * x_gcv) + rng.normal(0.0, 0.15, 12)
    x_unsat = np.linspace(0.0, 1.0, 5)
    y_unsat = np.sin(2.0 * np.pi * x_unsat)

    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
    r = run_r_gam(
        f"""
        suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
        d <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), g=factor(c({f(cat)})),
                        y2=c({f(y_2d)}), ys=c({f(y_sin)}))
        pack <- function(m) list(
          fit=as.numeric(fitted(m)), edf=sum(m$edf), scale=m$sig2,
          aic=AIC(m), score=as.numeric(m$gcv.ubre),
          ncol_smooth=ncol(model.matrix(m)) - 1L
        )
        m_add <- gam(y2 ~ s(x0, bs="cr", k=6) + s(x1, bs="cr", k=6), data=d, method="REML")
        nd_add <- data.frame(x0=0.5, x1=0.3)
        pr_add_resp <- predict(m_add, newdata=nd_add)
        pr_add_terms <- predict(m_add, newdata=nd_add, type="terms")

        m_cat <- gam(y2 ~ s(x0, bs="cr", k=6) + g, data=d, method="REML")
        nd_cat <- data.frame(x0=0.5, g=factor(1, levels=levels(d$g)))
        pr_cat_resp <- predict(m_cat, newdata=nd_cat)
        pr_cat_terms <- predict(m_cat, newdata=nd_cat, type="terms")

        m_cc <- gam(ys ~ s(x0, bs="cc", k=8), data=d, method="REML")
        m_cc12 <- gam(ys ~ s(x0, bs="cc", k=12), data=d, method="REML")
        m_tp <- gam(ys ~ s(x0, bs="tp", k=8), data=d, method="REML")
        m_ts <- gam(ys ~ s(x0, bs="ts", k=8), data=d, method="REML")
        m_fix <- gam(ys ~ s(x0, bs="cr", k=8, sp=0.5), data=d, method="REML")
        m_lin <- gam(ys ~ x0, data=d, method="REML")
        m_kchk <- gam(ys ~ s(x0, bs="cr", k=8), data=d, method="REML")
        kc <- unname(as.matrix(mgcv:::k.check(m_kchk, n.rep=400)))

        d_small <- data.frame(x0=c({f(X_tp_small)}), y=c({f(y_tp_small)}))
        m_small <- gam(y ~ s(x0, bs="tp", k=6), data=d_small, method="REML")

        d_sat <- data.frame(x0=c({f(x_sat)}), y=c({f(y_sat)}))
        m_sat_lin <- gam(y ~ s(x0, bs="cr", k=6, sp=1e6), data=d_sat, method="GCV.Cp", gamma=1.5)

        d_gcv <- data.frame(x0=c({f(x_gcv)}), y=c({f(y_gcv)}))
        m_gcv <- gam(y ~ s(x0, bs="cr", k=6), data=d_gcv, method="GCV.Cp", gamma=1.5)

        d_us <- data.frame(x0=c({f(x_unsat)}), y=c({f(y_unsat)}))
        m_us <- gam(y ~ s(x0, bs="cr", k=5, sp=0), data=d_us, method="GCV.Cp", gamma=1.4)

        cat(toJSON(list(
          add=c(pack(m_add), list(p1=as.numeric(pr_add_resp), pt=as.numeric(pr_add_terms))),
          cat=c(pack(m_cat), list(p1=as.numeric(pr_cat_resp), pt=as.numeric(pr_cat_terms))),
          cc=pack(m_cc), cc12=pack(m_cc12), tp=pack(m_tp), ts=pack(m_ts), fix=pack(m_fix), lin=pack(m_lin),
          kchk=list(kprime=kc[1,1], edf=kc[1,2], k_index=kc[1,3]),
          small=pack(m_small),
          sat_lin=pack(m_sat_lin),
          gcv=pack(m_gcv),
          us_gcv=as.numeric(m_us$gcv.ubre),
          us_edf=sum(m_us$edf)
        ), digits=14, auto_unbox=TRUE))
        """
    )

    # 1. check(): valid parity vs R mgcv:::k.check + reject NaN/inf/complex/2D y
    m_kchk = WoodLinGAM(k=8, bs="cr").fit(x0, y_sin)
    chk_ok = m_kchk.check(x0, y_sin, n_rep=400, seed=0)["terms"][0]
    assert chk_ok["k_prime"] == r["kchk"]["kprime"]
    assert np.isclose(chk_ok["edf"], r["kchk"]["edf"], atol=1e-3)
    assert np.isclose(chk_ok["k_index"], r["kchk"]["k_index"], atol=1e-2)
    for bad_x, bad_y in (
        (x0, np.r_[np.nan, y_sin[1:]]),
        (np.r_[np.nan, x0[1:]], y_sin),
        (x0, np.r_[np.inf, y_sin[1:]]),
        (x0, np.column_stack([y_sin, y_sin])),
        (x0, y_sin + 1j),
    ):
        for m in (m_kchk, EilersLinGAM(k=8).fit(x0, y_sin)):
            with pytest.raises(ValueError):
                m.check(bad_x, bad_y)

    # 2. partial_dependence() matches R mgcv for 2D single-row on univariate terms
    # and 1D sweep semantics remain unambiguous for f() with len == n_features
    m_add = GAMCore("s(0, bs='cr', k=6) + s(1, bs='cr', k=6)", method="REML").fit(X2, y_2d)
    assert np.allclose(m_add.predict([0.5, 0.3]), [r["add"]["p1"]], atol=1e-4)
    pd0 = m_add.partial_dependence(0, [[0.5, 0.3]])
    pd1 = m_add.partial_dependence(1, [[0.5, 0.3]])
    assert pd0.shape == (1,) and pd1.shape == (1,)
    assert np.allclose([pd0[0], pd1[0]], r["add"]["pt"], atol=1e-4)

    m_cat = GAMCore("s(0, bs='cr', k=6) + f(1, coding='dummy')", method="REML").fit(X_cat, y_2d)
    assert np.allclose(m_cat.predict([0.5, 1.0]), [r["cat"]["p1"]], atol=1e-4)
    pdc0 = m_cat.partial_dependence(0, [[0.5, 1.0]])
    pdc1 = m_cat.partial_dependence(1, [[0.5, 1.0]])
    assert pdc0.shape == (1,) and pdc1.shape == (1,)
    assert np.allclose([pdc1[0], pdc0[0]], r["cat"]["pt"], atol=1e-4)  # mgcv lists parametric terms before smooths

    # 1D array on single-column f(1) sweeps factor levels even when len == n_features
    X_str = np.column_stack([x0, np.where(cat == 0, "a", np.where(cat == 1, "b", "c"))])
    m_str = EilersCore("s(0, k=6) + f(1, coding='dummy')").fit(X_str, y_2d)
    assert m_str.partial_dependence(1, ["a", "b"]).shape == (2,)
    terms_str = m_str.predict(
        np.array([[0.5, "a"], [0.5, "b"]], dtype=object), type="terms"
    )
    # mgcv orders parametric terms before smooths; locate the factor column by name.
    factor_col = list(terms_str.names).index("f(1)")
    assert np.allclose(
        m_str.partial_dependence(1, ["a", "b"]),
        terms_str[:, factor_col],
        atol=1e-12,
    )

    # 3. fit_wood_engine() validates sp_fixed length and matches R mgcv when valid
    m_fix = WoodLinGAM(k=8, bs="cr", sp=0.5).fit(x0, y_sin)
    X_fix = m_fix._build_model_matrix(x0.reshape(-1, 1))
    S_fix = np.zeros((X_fix.shape[1], X_fix.shape[1]))
    S_fix[:-1, :-1] = m_fix._term.build_penalties()[0]
    res_fix = fit_wood_engine(X_fix, y_sin, [S_fix], sp_fixed=[0.5], method="REML")
    assert np.allclose(X_fix @ res_fix["coef"], r["fix"]["fit"], atol=1e-6)
    with pytest.raises(ValueError, match="sp_fixed length"):
        fit_wood_engine(X_fix, y_sin, [S_fix], sp_fixed=[0.5, 1.0], method="REML")

    # 4. _validate_xyw rejects complex x, y, and weights
    for Cls in (WoodLinGAM, EilersLinGAM):
        with pytest.raises(ValueError, match="complex"):
            Cls(k=5).fit(x0 + 1j * x1, y_sin)
        with pytest.raises(ValueError, match="complex"):
            Cls(k=5).fit(x0, y_sin + 1j)
        with pytest.raises(ValueError, match="complex"):
            Cls(k=5).fit(x0, y_sin, weights=np.ones(n) + 1j)

    # 5. n_coefs matches smooth basis dimension (excluding intercept) on both LinGAMs vs R mgcv
    m_cc = WoodLinGAM(k=8, bs="cc").fit(x0, y_sin)
    m_tp = WoodLinGAM(k=8, bs="tp").fit(x0, y_sin)
    m_ts = WoodLinGAM(k=8, bs="ts").fit(x0, y_sin)
    assert m_cc.n_coefs == m_cc._term.n_coefs == r["cc"]["ncol_smooth"]
    assert m_tp.n_coefs == m_tp._term.n_coefs == r["tp"]["ncol_smooth"]
    assert EilersLinGAM(k=8, constraint="periodic").fit(x0, y_sin).n_coefs == 5
    # Mutating n_splines resets n_coefs immediately, and refitting matches R mgcv k=12
    m_cc.n_splines = 12
    assert m_cc.n_coefs == 12
    m_cc.fit(x0, y_sin)
    assert m_cc.n_coefs == m_cc._term.n_coefs == r["cc12"]["ncol_smooth"]
    assert np.allclose(m_cc.predict(x0), r["cc12"]["fit"], atol=1e-4)
    assert np.isclose(m_cc.edf_, r["cc12"]["edf"], atol=1e-3)
    assert np.isclose(m_cc.scale_, r["cc12"]["scale"], rtol=1e-3)
    assert np.isclose(m_cc.aic(), r["cc12"]["aic"], atol=1e-3)

    # 6. Householder _wood_qt and narrow excepts preserve tp/ts/small-n parity vs R mgcv
    for m_obj, ref in ((m_tp, r["tp"]), (m_ts, r["ts"])):
        assert np.allclose(m_obj.predict(x0), ref["fit"], atol=1e-4)
        assert np.isclose(m_obj.edf_, ref["edf"], atol=1e-3)
        assert np.isclose(m_obj.scale_, ref["scale"], rtol=1e-3)
        assert np.isclose(m_obj.aic(), ref["aic"], atol=1e-3)
    m_small = WoodLinGAM(k=6, bs="tp", method="REML").fit(X_tp_small, y_tp_small)
    assert np.allclose(m_small.predict(X_tp_small), r["small"]["fit"], atol=1e-4)
    assert np.isclose(m_small.edf_, r["small"]["edf"], atol=1e-3)
    assert np.isclose(m_small.scale_, r["small"]["scale"], rtol=1e-3)

    # 7. gridsearch() rejects explicit n_splines/k when no smooth terms are selected
    with pytest.raises(ValueError, match="smooth term"):
        EilersCore("l(0) + l(1)").gridsearch(X2, y_2d, n_splines=[4, 6])
    with pytest.raises(ValueError, match="smooth term"):
        GAMCore("l(0)").gridsearch(x0, y_sin, k=[4, 6])
    with pytest.raises(ValueError, match="smooth term"):
        GAMCore("s(0, bs='cr', k=6) + l(1)").gridsearch(X2, y_2d, search_terms=[1], k=[4, 6])
    m_lin = GAMCore("l(0)").gridsearch(x0, y_sin)
    assert np.allclose(m_lin.predict(x0), r["lin"]["fit"], atol=1e-6)

    # 8. _gcv_score_and_grad barrier matches with/without grad; final GCV matches R mgcv
    pen_b = _setup_penalties([np.diag([0.0, 1.0, 1.0])], None, 3)
    s_grad, _, _, _, _ = _gcv_score_and_grad(
        np.eye(3), np.eye(3), np.ones(3), np.ones(3), 1.0, 3, 1.4, [1.0],
        None, False, np.eye(3), pen_b, np.eye(3), compute_grad=True,
    )
    s_nograd, _, _, _, _ = _gcv_score_and_grad(
        np.eye(3), np.eye(3), np.ones(3), np.ones(3), 1.0, 3, 1.4, [1.0],
        None, False, np.eye(3), pen_b, np.eye(3), compute_grad=False,
    )
    assert s_grad == s_nograd and np.isfinite(s_grad)

    m_gcv = WoodLinGAM(k=6, bs="cr", method="GCV", gamma=1.5).fit(x_gcv, y_gcv)
    assert np.allclose(m_gcv.predict(x_gcv), r["gcv"]["fit"], atol=1e-4)
    assert np.isclose(m_gcv.edf_, r["gcv"]["edf"], atol=1e-3)
    assert np.isclose(m_gcv.statistics_["GCV"], r["gcv"]["score"], rtol=1e-3)

    # Intentional barrier: when n <= gamma*k, magli avoids mgcv's degenerate 0/(-neg)^2 interpolation
    m_sat = WoodLinGAM(k=6, bs="cr", method="GCV", gamma=1.5).fit(x_sat, y_sat)
    assert np.allclose(m_sat.predict(x_sat), r["sat_lin"]["fit"], atol=1e-3)
    assert np.isclose(m_sat.edf_, r["sat_lin"]["edf"], atol=1e-2)
    assert np.isclose(m_sat.statistics_["GCV"], r["sat_lin"]["score"], rtol=1e-3)

    m_us = WoodLinGAM(k=5, bs="cr", sp=0.0, method="GCV", gamma=1.4).fit(x_unsat, y_unsat)
    assert np.isclose(m_us.edf_, r["us_edf"], atol=1e-6)
    assert not np.isfinite(m_us.statistics_["GCV"])


def test_audit11_fixes_vs_r():
    """Verify audit-11 edge-case numerical and error parity vs R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    from magli.wood import LinGAM as WoodLinGAM

    rng = np.random.default_rng(11)
    n = 60
    x0, x1 = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)
    X2 = np.column_stack([x0, x1])
    y2 = np.sin(2.0 * np.pi * x0) + 0.5 * x1 + rng.normal(0.0, 0.1, n)
    xc = np.full(n, 3.0)
    yc = np.linspace(0.0, 1.0, n)

    def f(a):
        return ",".join(f"{v:.15g}" for v in a)
    r_script = f"""
    suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
    d <- data.frame(x0=c({f(x0)}), x1=c({f(x1)}), y2=c({f(y2)}), xc=c({f(xc)}), yc=c({f(yc)}))
    cap_err <- function(expr) tryCatch({{ force(expr); FALSE }}, error=function(e) TRUE)
    m_te_ps <- gam(y2 ~ te(x0, x1, bs="ps", k=5), data=d, method="REML", knots=list(x0=c(0, 1), x1=c(0, 1)))
    m_te_bs <- gam(y2 ~ te(x0, x1, bs="bs", k=5), data=d, method="REML", knots=list(x0=c(0, 1), x1=c(0, 1)))
    m_by <- gam(y2 ~ s(x0, by=x1, bs="tp", k=8) + ti(x0, x1, bs="cr", k=4), data=d, method="REML")
    sm_by <- summary(m_by)
    kc_by <- k.check(m_by)
    m_pack <- function(m) list(fit=as.numeric(fitted(m)), edf=sum(m$edf), edf1=sum(m$edf1), reml=as.numeric(m$gcv.ubre), scale=m$sig2, aic=as.numeric(AIC(m)), ll=as.numeric(logLik(m)), sp=as.numeric(m$sp))
    out <- list(
      complex_sp_err = cap_err(gam(y2 ~ s(x0, bs="cr", k=8, sp=1+5i), data=d)),
      complex_w_err = cap_err(gam(y2 ~ s(x0, bs="cr", k=8), data=d, weights=rep(1+0i, nrow(d)))),
      const_errs = list(
        ps = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="ps", k=6), data=d))),
        cp = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="cp", k=6), data=d))),
        bs = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="bs", k=6), data=d))),
        cr = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="cr", k=6), data=d))),
        tp = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="tp", k=6), data=d))),
        cc = cap_err(suppressWarnings(gam(yc ~ s(xc, bs="cc", k=6), data=d)))
      ),
      te_ps = m_pack(m_te_ps),
      te_bs = m_pack(m_te_bs),
      by = c(m_pack(m_by), list(
        s_edf = as.numeric(sm_by$s.table[, 1]),
        s_refdf = as.numeric(sm_by$s.table[, 2]),
        s_F = as.numeric(sm_by$s.table[, 3]),
        s_p = as.numeric(sm_by$s.table[, 4]),
        s_rows = rownames(sm_by$s.table),
        kc_rows = rownames(kc_by)
      ))
    )
    cat(toJSON(out, digits=14, auto_unbox=TRUE))
    """
    r = run_r_gam(r_script)

    assert r["complex_sp_err"] is True
    assert r["complex_w_err"] is True
    for bs in ("ps", "cp", "bs", "cr", "tp", "cc"):
        assert r["const_errs"][bs] is True
        with pytest.raises(ValueError):
            WoodLinGAM(k=6, bs=bs).fit(xc, yc)

    for bs, key in (("ps", "te_ps"), ("bs", "te_bs")):
        m_list = GAMCore(f"te(0, 1, bs='{bs}', k=5, knots=[0.0, 1.0])", method="REML").fit(X2, y2)
        ref = r[key]
        assert np.allclose(m_list.predict(X2), ref["fit"], atol=5e-4)
        assert np.isclose(m_list.edf_, ref["edf"], atol=1e-3)
        assert np.isclose(m_list.statistics_["score"], ref["reml"], atol=1e-3)
        assert np.isclose(m_list.scale_, ref["scale"], rtol=2e-3)
        assert np.isclose(m_list.loglikelihood(), ref["ll"], atol=1e-3)
        # Flat x1 upper-boundary sp shifts edf2 by ~0.005 (2*0.005 = 0.010 in AIC).
        assert np.isclose(m_list.aic(), ref["aic"], atol=0.015)
        sp_r = ref["sp"]
        m_at_r = GAMCore(f"te(0, 1, bs='{bs}', k=5, knots=[0.0, 1.0], sp={sp_r!r})", method="REML").fit(X2, y2)
        assert np.isclose(m_at_r.edf_, ref["edf"], atol=1e-6)
        assert np.isclose(m_at_r.statistics_["edof1"], ref["edf1"], atol=1e-6)
        assert np.isclose(m_at_r.statistics_["score"], ref["reml"], atol=1e-6)

    m_by = GAMCore("s(0, by=1, bs='tp', k=8) + ti(0, 1, bs='cr', k=4)", method="REML").fit(X2, y2)
    ref_by = r["by"]
    assert any(":x1" in lbl for lbl in ref_by["s_rows"])
    assert any(":x1" in lbl for lbl in ref_by["kc_rows"])
    assert np.allclose(m_by.predict(X2), ref_by["fit"], atol=1e-6)
    assert np.isclose(m_by.edf_, ref_by["edf"], atol=1e-5)
    assert np.isclose(m_by.statistics_["score"], ref_by["reml"], atol=1e-6)
    assert np.isclose(m_by.scale_, ref_by["scale"], rtol=1e-6)
    assert np.isclose(m_by.loglikelihood(), ref_by["ll"], atol=1e-5)
    assert np.isclose(m_by.aic(), ref_by["aic"], atol=1e-5)
    assert np.allclose(m_by.statistics_["edf_per_term"][:2], ref_by["s_edf"], atol=1e-5)
    assert np.allclose(m_by.statistics_["ref_df_per_term"][:2], ref_by["s_refdf"], rtol=1e-5)
    assert np.allclose(m_by.statistics_["f_stat_per_term"][:2], ref_by["s_F"], rtol=1e-5)
    assert np.allclose(m_by.statistics_["p_values_per_term"][:2], ref_by["s_p"], atol=1e-10)


def test_audit12_fixes_vs_r():
    """Verify audit-12 fixes (Findings 1-5, 8) numerical parity against R mgcv."""
    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM
    from magli.wood import LinGAM as WoodLinGAM

    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

    # Finding 1 & 3 dataset
    rng1 = np.random.default_rng(123)
    n1 = 80
    X1 = rng1.uniform(0.0, 1.0, (n1, 2))
    y1_exact = 2.0 * X1[:, 0]
    y1_tiny = 2.0 * X1[:, 0] + rng1.normal(0.0, 1e-6, n1)
    y1_cos = np.cos(2.0 * np.pi * X1[:, 0]) + rng1.normal(0.0, 0.2, n1)

    # Finding 2 dataset
    rng2 = np.random.default_rng(0)
    x2 = np.linspace(0.0, 1.0, 80)
    y2_lin = 2.0 * x2 + 1.0 + rng2.normal(0.0, 0.2, 80)
    rng2b = np.random.default_rng(7)
    X2b = np.column_stack([rng2b.uniform(0.0, 1.0, 80), rng2b.uniform(1.0, 2.0, 80) * 1e12, np.zeros(80)])
    X2b[:, 2] = X2b[:, 1]
    y2b = np.sin(2.0 * np.pi * X2b[:, 0]) + 1e-12 * X2b[:, 1] + rng2b.normal(0.0, 0.05, 80)

    # Finding 4 dataset
    rng4 = np.random.default_rng(42)
    x4 = np.linspace(0.0, 1.0, 50)
    y4 = np.sin(2.0 * np.pi * x4) + rng4.normal(0.0, 0.1, 50)

    # Finding 5 & 7 dataset (build plot sweep grids upfront for R predict)
    rng5 = np.random.default_rng(7)
    n5 = 60
    grp5 = rng5.integers(0, 4, n5)
    grp5_held = int(grp5[int(np.argmin(np.abs(grp5 - float(np.median(grp5)))))])
    x5 = rng5.uniform(0.0, 1.0, n5)
    X5 = np.column_stack([grp5, x5])
    y5 = grp5 * 0.5 + np.sin(2.0 * np.pi * x5) + rng5.normal(0.0, 0.1, n5)
    m5_re = GAMCore("s(0, bs='re') + s(1, bs='cr', k=6)", method="REML").fit(X5, y5)
    fig_re, ax_re = m5_re.plot_decomposition(X5, y5, n_grid=50)
    gx_re, sw_re = ax_re[0].lines[0].get_xdata(), ax_re[0].lines[0].get_ydata()
    plt.close(fig_re)
    m5_f = GAMCore("f(0, coding='dummy') + s(1, bs='cr', k=6)", method="REML").fit(X5, y5)
    fig_f, ax_f = m5_f.plot_decomposition(X5, y5, n_grid=50)
    gx_f, sw_f = ax_f[0].lines[0].get_xdata(), ax_f[0].lines[0].get_ydata()
    plt.close(fig_f)

    # Finding 8 dataset (Eilers fixed lam vs R ps)
    m8_gs = EilersCore("s(0, n_splines=10) + l(1)").gridsearch(X1, y1_cos, lam=[0.1, 0.1, 1.0])
    m8_fit = EilersCore("s(0, n_splines=10, lam=0.1) + l(1)").fit(X1, y1_cos)
    m8_empty = EilersCore("s(0, n_splines=10, lam=1.0) + l(1)").gridsearch(X1, y1_cos, search_terms=[])
    m8_empty_fit = EilersCore("s(0, n_splines=10, lam=1.0) + l(1)").fit(X1, y1_cos)

    r_script = f"""
    suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
    pack <- function(m) list(
      fit=as.numeric(fitted(m)), edf=as.numeric(sum(m$edf)),
      scale=as.numeric(m$sig2), score=as.numeric(m$gcv.ubre),
      aic=as.numeric(AIC(m)), sp=as.numeric(m$sp),
      s_edf=as.numeric(summary(m)$s.table[,1])
    )
    d1 <- data.frame(x0=c({f(X1[:,0])}), x1=c({f(X1[:,1])}), ye=c({f(y1_exact)}), yt=c({f(y1_tiny)}), yc=c({f(y1_cos)}))
    m1_exact <- gam(ye ~ s(x0, k=6, bs="cr", fx=TRUE) + s(x1, k=6, bs="cr"), data=d1, method="REML")
    m1_tiny  <- gam(yt ~ s(x0, k=6, bs="cr", fx=TRUE) + s(x1, k=6, bs="cr"), data=d1, method="REML")

    d2 <- data.frame(x=c({f(x2)}), y=c({f(y2_lin)}))
    m2_lim <- gam(y ~ s(x, bs="ps", k=10, sp=1e20), data=d2, method="REML")
    m2_lm  <- lm(y ~ x, data=d2)

    m3_s  <- gam(yc ~ s(x0, k=8, bs="cr", fx=TRUE) + s(x1, k=8, bs="cr"), data=d1, select=TRUE, method="REML")
    m3_te <- gam(yc ~ te(x0, x1, k=4, bs="cr", fx=TRUE), data=d1, select=TRUE, method="REML")

    d4 <- data.frame(x=c({f(x4)}), y=c({f(y4)}))
    sps4 <- c(0.1, 1.0, 10.0)
    scores4 <- sapply(sps4, function(s) gam(y ~ s(x, k=6, bs="cr", sp=s), data=d4, method="REML")$gcv.ubre)
    m4_best <- gam(y ~ s(x, k=6, bs="cr", sp=sps4[which.min(scores4)]), data=d4, method="REML")

    d5 <- data.frame(g=factor(c({f(grp5)})), x1=c({f(x5)}), y=c({f(y5)}))
    nd_re <- data.frame(g=factor(rep({grp5_held}, length(c({f(gx_re)}))), levels=levels(d5$g)), x1=c({f(gx_re)}))
    nd_f  <- data.frame(g=factor(rep({grp5_held}, length(c({f(gx_f)}))), levels=levels(d5$g)), x1=c({f(gx_f)}))
    m5_re <- gam(y ~ s(g, bs="re") + s(x1, bs="cr", k=6), data=d5, method="REML")
    m5_f  <- gam(y ~ g + s(x1, bs="cr", k=6), data=d5, method="REML")

    m8_r <- gam(yc ~ s(x0, bs="ps", k=10, sp=1e20) + x1, data=d1, method="REML")

    cat(toJSON(list(
      f1_exact = pack(m1_exact),
      f1_tiny  = pack(m1_tiny),
      f2_lim   = pack(m2_lim),
      f2_lm_fit = as.numeric(fitted(m2_lm)),
      f3_s     = pack(m3_s),
      f3_te    = pack(m3_te),
      f4_best_sp = sps4[which.min(scores4)],
      f4_best  = pack(m4_best),
      f5_re    = c(pack(m5_re), list(sweep=as.numeric(predict(m5_re, newdata=nd_re)))),
      f5_f     = c(pack(m5_f), list(sweep=as.numeric(predict(m5_f, newdata=nd_f)))),
      f8_r     = pack(m8_r)
    ), digits=14, auto_unbox=TRUE))
    """
    r = run_r_gam(r_script)

    # Finding 1: exact & tiny-noise mixed fixed/free sp
    m1_e = GAMCore("s(0, k=6, bs='cr', sp=0) + s(1, k=6, bs='cr')", method="REML").fit(X1, y1_exact)
    assert np.allclose(m1_e.predict(X1), r["f1_exact"]["fit"], atol=1e-12)
    assert np.isclose(m1_e.statistics_["edf_per_term"][0], 5.0, atol=1e-6)
    m1_t = GAMCore("s(0, k=6, bs='cr', sp=0) + s(1, k=6, bs='cr')", method="REML").fit(X1, y1_tiny)
    assert np.allclose(m1_t.predict(X1), r["f1_tiny"]["fit"], atol=1e-9)
    assert np.isclose(m1_t.edf_, r["f1_tiny"]["edf"], atol=1e-4)
    assert np.isclose(m1_t.scale_, r["f1_tiny"]["scale"], rtol=1e-5)
    assert np.isclose(m1_t.statistics_["score"], r["f1_tiny"]["score"], atol=1e-6)
    assert np.isclose(m1_t.aic(), r["f1_tiny"]["aic"], atol=1e-4)
    for c_val in (0.0, 5.0):
        mc = GAMCore("s(0, k=6, bs='cr', sp=0) + s(1, k=6, bs='cr')", method="REML").fit(X1, np.full(n1, c_val))
        assert np.allclose(mc.predict(X1), c_val, atol=1e-10)

    # Finding 2: Eilers linear-limit lam=1e20 vs R mgcv ps(sp=1e20) and lm()
    m2_gs = EilersLinGAM(n_splines=10).gridsearch(x2, y2_lin, lam=[0.01, 1e20])
    assert m2_gs.lam == 1e20
    assert np.allclose(m2_gs.predict(x2), r["f2_lim"]["fit"], atol=1e-5)
    assert np.allclose(m2_gs.predict(x2), r["f2_lm_fit"], atol=1e-5)
    assert np.isclose(m2_gs.edf_, r["f2_lim"]["edf"], atol=1e-5)

    m2b_gs = EilersCore("s(0, n_splines=10) + l(1) + l(2)").gridsearch(X2b, y2b, lam=[0.1, 1e20])
    m2b_fit = EilersCore(f"s(0, n_splines=10, lam={m2b_gs._terms[0].lam}) + l(1) + l(2)").fit(X2b, y2b)
    assert np.allclose(m2b_gs.predict(X2b), m2b_fit.predict(X2b), atol=1e-10)
    assert np.isclose(m2b_gs.edf_, m2b_fit.edf_, atol=1e-10)

    # Finding 3: select=True + sp=0 (fx=TRUE) on s() and te()
    m3_s = GAMCore("s(0, k=8, bs='cr', sp=0) + s(1, k=8, bs='cr')", select=True, method="REML").fit(X1, y1_cos)
    assert np.allclose(m3_s.predict(X1), r["f3_s"]["fit"], atol=1e-6)
    assert np.allclose(m3_s.statistics_["edf_per_term"], r["f3_s"]["s_edf"], atol=1e-4)
    assert np.isclose(m3_s.edf_, r["f3_s"]["edf"], atol=1e-4)
    assert np.isclose(m3_s.scale_, r["f3_s"]["scale"], rtol=1e-5)
    assert np.isclose(m3_s.statistics_["score"], r["f3_s"]["score"], atol=1e-4)
    assert np.isclose(m3_s.aic(), r["f3_s"]["aic"], atol=1e-3)

    m3_te = GAMCore("te(0, 1, k=4, bs='cr', sp=0)", select=True, method="REML").fit(X1, y1_cos)
    assert np.allclose(m3_te.predict(X1), r["f3_te"]["fit"], atol=1e-10)
    assert np.isclose(m3_te.edf_, r["f3_te"]["edf"], atol=1e-10)
    assert np.isclose(m3_te.scale_, r["f3_te"]["scale"], rtol=1e-10)
    assert np.isclose(m3_te.statistics_["score"], r["f3_te"]["score"], atol=1e-10)
    assert np.isclose(m3_te.aic(), r["f3_te"]["aic"], atol=1e-10)

    # Finding 4: wood.LinGAM.gridsearch(lam=...) preserves k=6 and REML score
    m4 = WoodLinGAM(k=6, bs="cr", method="REML").gridsearch(x4, y4, lam=[0.1, 1.0, 10.0])
    assert m4.k == 6 and m4.lam == r["f4_best_sp"]
    assert np.allclose(m4.predict(x4), r["f4_best"]["fit"], atol=1e-10)
    assert np.isclose(m4.edf_, r["f4_best"]["edf"], atol=1e-10)
    assert np.isclose(m4.scale_, r["f4_best"]["scale"], rtol=1e-10)
    assert np.isclose(m4.statistics_["score"], r["f4_best"]["score"], atol=1e-10)
    assert np.isclose(m4.aic(), r["f4_best"]["aic"], atol=1e-10)

    # Finding 5 & 7: integer category profiling sweep matches R mgcv predict(newdata=...)
    for m_py, sw_py, ref in ((m5_re, sw_re, r["f5_re"]), (m5_f, sw_f, r["f5_f"])):
        assert np.allclose(m_py.predict(X5), ref["fit"], atol=1e-6)
        assert np.isclose(m_py.edf_, ref["edf"], atol=1e-5)
        assert np.isclose(m_py.scale_, ref["scale"], rtol=1e-6)
        assert np.isclose(m_py.statistics_["score"], ref["score"], atol=1e-8)
        assert np.isclose(m_py.aic(), ref["aic"], atol=1e-5)
        assert np.allclose(sw_py, ref["sweep"], atol=1e-6)

    # Finding 8: deduped 1D lam grid and empty search_terms match direct fit; linear limit matches R mgcv
    assert np.allclose(m8_gs.predict(X1), m8_fit.predict(X1), atol=1e-12)
    assert np.allclose(m8_empty.predict(X1), m8_empty_fit.predict(X1), atol=1e-12)
    m8_lim = EilersCore("s(0, n_splines=10, lam=1e20) + l(1)").gridsearch(X1, y1_cos, search_terms=[])
    assert np.isclose(m8_lim.edf_, r["f8_r"]["edf"], atol=1e-5)
    assert np.allclose(m8_lim.predict(X1), r["f8_r"]["fit"], atol=1e-5)


def test_audit13_fixes_vs_r():
    """Verify Fixes 1-6 edge-case numerical parity against R mgcv (and lm at the linear limit)."""
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM
    from magli.wood import LinGAM as WoodLinGAM

    if not RSCRIPT_PATH:
        pytest.skip("Rscript not installed.")
    def f(a):
        return ",".join(f"{v:.15g}" for v in a)

    rng = np.random.default_rng(42)
    n = 120
    x0 = rng.uniform(0.0, 1.0, n)
    g1 = rng.integers(0, 6, n).astype(float)
    g2 = rng.integers(0, 5, n).astype(float)
    b1_big = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 1.5]) * 1e4
    b1_mod = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 1.5])
    b2_mod = np.array([-0.5, -0.2, 0.0, 0.3, 0.6])
    X = np.column_stack([x0, g1, g2])
    yA = np.sin(2.0 * np.pi * x0) + b1_big[g1.astype(int)] + b2_mod[g2.astype(int)] + rng.normal(0.0, 0.2, n)
    yB = np.sin(2.0 * np.pi * x0) + b1_mod[g1.astype(int)] + b2_mod[g2.astype(int)] + rng.normal(0.0, 0.2, n)
    yC = 3.0 + b1_mod[g1.astype(int)] + np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.2, n)
    yC_te = yC + 0.5 * np.sin(2.0 * np.pi * x0) * b1_mod[g1.astype(int)]

    rng4 = np.random.default_rng(7)
    n4 = 80
    x_lin = np.linspace(0.0, 1.0, n4)
    y_lin = 2.0 * x_lin + 1.0 + rng4.normal(0.0, 0.2, n4)
    x0_c = rng4.uniform(0.0, 1.0, n4)
    x1_c = rng4.uniform(1.0, 2.0, n4)
    y_col = 2.0 * x0_c + 0.5 * x1_c + rng4.normal(0.0, 0.05, n4)
    X_col = np.column_stack([x0_c, x1_c * 1e12, x1_c * 1e12])

    rng6 = np.random.default_rng(99)
    n6 = 100
    X6 = rng6.uniform(0.0, 1.0, (n6, 2))
    y6 = np.sin(2.0 * np.pi * X6[:, 0]) + np.cos(2.0 * np.pi * X6[:, 1]) + rng6.normal(0.0, 0.2, n6)
    m6_gam = GAMCore("s(0, bs='cr') + s(1, bs='cr')", method="REML").gridsearch(
        X6, y6, n_splines=[[6, 8], [6, 8]]
    )
    m6_lin = WoodLinGAM(bs="cr", method="REML").gridsearch(X6[:, 0], y6, n_splines=[6, 8, 10])
    k6_0, k6_1 = m6_gam._terms[0].k, m6_gam._terms[1].k
    k6_lin = m6_lin.k

    r_script = f"""
    suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})
    pack <- function(m) {{
      sm <- summary(m)
      list(
        ncoef = length(coef(m)),
        fit = as.numeric(fitted(m)),
        sp = as.numeric(m$sp),
        scale = m$sig2,
        score = as.numeric(m$gcv.ubre),
        aic = AIC(m),
        edf = sum(m$edf),
        s_edf = as.numeric(sm$s.table[,1]),
        refdf = as.numeric(sm$s.table[,2]),
        F = as.numeric(sm$s.table[,3]),
        p = as.numeric(sm$s.table[,4])
      )
    }}
    d <- data.frame(x0=c({f(x0)}), g1=factor(c({f(g1)})), g2=factor(c({f(g2)})),
                    yA=c({f(yA)}), yB=c({f(yB)}), yC=c({f(yC)}), yC_te=c({f(yC_te)}))
    mA <- gam(yA ~ s(x0, k=8, bs="cr") + s(g1, bs="re") + s(g2, bs="re"), data=d, method="REML")
    mB10 <- gam(yB ~ s(x0, k=8, bs="cr") + s(g1, bs="re", sp=1e-10) + s(g2, bs="re"), data=d, method="REML")
    mC1 <- gam(yC ~ 0 + s(g1, bs="re") + s(x0, k=8, bs="cr"), data=d, method="REML")
    mC2 <- gam(yC ~ 0 + s(x0, k=8, bs="cr") + s(g1, bs="re"), data=d, method="REML")
    mC3 <- gam(yC_te ~ 0 + s(x0, k=8, bs="cr") + te(x0, g1, bs=c("cr", "re"), k=5), data=d, method="REML")

    d4 <- data.frame(x=c({f(x_lin)}), y=c({f(y_lin)}))
    m4_lim <- gam(y ~ s(x, bs="ps", k=10, sp=1e14), data=d4, method="REML")
    m4_lm <- lm(y ~ x, data=d4)
    d4c <- data.frame(x0=c({f(x0_c)}), x1=c({f(x1_c)}), y=c({f(y_col)}))
    m4_col_lm <- lm(y ~ x0 + x1, data=d4c)

    d6 <- data.frame(x0=c({f(X6[:, 0])}), x1=c({f(X6[:, 1])}), y=c({f(y6)}))
    m6_g <- gam(y ~ s(x0, k={k6_0}, bs="cr") + s(x1, k={k6_1}, bs="cr"), data=d6, method="REML")
    m6_l <- gam(y ~ s(x0, k={k6_lin}, bs="cr"), data=d6, method="REML")

    cat(toJSON(list(
      f1 = pack(mA),
      f2_10 = pack(mB10),
      f3_re_s = pack(mC1),
      f3_s_re = pack(mC2),
      f3_s_te = pack(mC3),
      f4_lim = pack(m4_lim),
      f4_lm_fit = as.numeric(fitted(m4_lm)),
      f4_col_lm_fit = as.numeric(fitted(m4_col_lm)),
      f6_gam = pack(m6_g),
      f6_lin = pack(m6_l)
    ), digits=14, auto_unbox=TRUE))
    """
    r = run_r_gam(r_script)

    def _assert_wood_parity(
        mod, X_in, ref, *, fit_tol=1e-4, stat_rtol=1e-4, sp_rtol=1e-3, aic_tol=1e-3, sp_idx=None
    ):
        st = mod.statistics_
        sp_py = np.asarray(st["sp"]) if sp_idx is None else np.asarray(st["sp"])[sp_idx]
        assert len(mod.coef_) == ref["ncoef"]
        assert np.max(np.abs(mod.predict(X_in) - np.asarray(ref["fit"]))) < fit_tol
        assert np.allclose(sp_py, np.atleast_1d(ref["sp"]), rtol=sp_rtol, atol=1e-12)
        assert np.isclose(mod.scale_, ref["scale"], rtol=1e-5, atol=1e-12)
        assert np.isclose(st["score"], ref["score"], atol=1e-4)
        assert np.isclose(mod.aic(), ref["aic"], atol=aic_tol)
        assert np.allclose(st["edf_per_term"], ref["s_edf"], atol=1e-4)
        assert np.allclose(st["ref_df_per_term"], ref["refdf"], atol=1e-4)
        assert np.allclose(st["f_stat_per_term"], ref["F"], rtol=stat_rtol, atol=1e-4)
        assert np.allclose(st["p_values_per_term"], ref["p"], atol=1e-4)

    # Fix 1: strong RE (scale 1e4) + moderate RE + cr smooth
    m1 = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re') + s(2, bs='re')", method="REML").fit(X, yA)
    _assert_wood_parity(m1, X, r["f1"], fit_tol=1e-3, stat_rtol=1e-3, sp_rtol=1e-2)

    # Fix 2: sp1=1e-10 matches R mgcv directly; sp1=1e-16 matches R's sp1=1e-10 limit without chol failure
    m2_10 = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re', sp=1e-10) + s(2, bs='re')", method="REML").fit(X, yB)
    _assert_wood_parity(
        m2_10, X, r["f2_10"], fit_tol=1e-4, stat_rtol=1e-4, sp_rtol=1e-3, aic_tol=1e-2
    )
    m2_16 = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re', sp=1e-16) + s(2, bs='re')", method="REML").fit(X, yB)
    r10 = r["f2_10"]
    assert np.max(np.abs(m2_16.predict(X) - np.asarray(r10["fit"]))) < 1e-4
    assert np.isclose(m2_16.scale_, r10["scale"], rtol=1e-5)
    assert np.isclose(m2_16.edf_, r10["edf"], atol=1e-4)
    assert np.isclose(m2_16.aic(), r10["aic"], atol=1e-2)
    stat2_py = m2_16.statistics_["f_stat_per_term"][2] * m2_16.statistics_["ref_df_per_term"][2]
    stat2_r = r10["F"][2] * r10["refdf"][2]
    assert np.isclose(stat2_py, stat2_r, rtol=1e-4)
    assert m2_16.statistics_["p_values_per_term"][2] < 1e-10

    # Fix 3: fit_intercept=False with constant-spanning bs='re'
    X_re_s = np.column_stack([g1, x0])
    X_s_re = np.column_stack([x0, g1])
    m3_re_s = GAMCore("s(0, bs='re') + s(1, k=8, bs='cr')", fit_intercept=False).fit(X_re_s, yC)
    m3_s_re = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re')", fit_intercept=False).fit(X_s_re, yC)
    m3_s_te = GAMCore("s(0, k=8, bs='cr') + te(0, 1, bs=['cr', 're'], k=5)", fit_intercept=False).fit(X_s_re, yC_te)
    _assert_wood_parity(m3_re_s, X_re_s, r["f3_re_s"])
    _assert_wood_parity(m3_s_re, X_s_re, r["f3_s_re"])
    _assert_wood_parity(m3_s_te, X_s_re, r["f3_s_te"])

    # Fixes 4 & 5: constrained Eilers gridsearch at linear limit & collinear 1e12 scale vs R mgcv / lm
    m4_gs = EilersLinGAM(n_splines=10, constraint="mono_inc").gridsearch(x_lin, y_lin, lam=[0.01, 1e14])
    assert m4_gs.lam == 1e14
    assert np.allclose(m4_gs.predict(x_lin), r["f4_lim"]["fit"], atol=1e-5)
    assert np.allclose(m4_gs.predict(x_lin), r["f4_lm_fit"], atol=1e-5)
    assert np.isclose(m4_gs.edf_, r["f4_lim"]["edf"], atol=1e-5)

    m4_col = EilersCore("s(0, n_splines=10, constraint='mono_inc') + l(1) + l(2)").gridsearch(
        X_col, y_col, lam=[0.01, 1e14]
    )
    m4_col_dir = EilersCore(
        f"s(0, n_splines=10, lam={m4_col._terms[0].lam}, constraint='mono_inc') + l(1) + l(2)"
    ).fit(X_col, y_col)
    assert np.allclose(m4_col.predict(X_col), m4_col_dir.predict(X_col), atol=1e-8)
    assert np.isclose(m4_col.edf_, m4_col_dir.edf_, atol=1e-8)

    X_col_unit = np.column_stack([x0_c, x1_c, x1_c])
    m4_col_unit = EilersCore("s(0, n_splines=10, constraint='mono_inc') + l(1) + l(2)").gridsearch(
        X_col_unit, y_col, lam=[0.01, 1e14]
    )
    assert np.allclose(m4_col_unit.predict(X_col_unit), r["f4_col_lm_fit"], atol=1e-5)

    # Fix 6: Wood gridsearch winner inference pass vs R mgcv
    _assert_wood_parity(m6_gam, X6, r["f6_gam"])
    _assert_wood_parity(m6_lin, X6[:, 0], r["f6_lin"])

