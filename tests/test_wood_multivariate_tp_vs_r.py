"""Unit and R mgcv 1.9.4 parity tests for multivariate isotropic tp/ts smooths."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli import eilers
from magli.wood import GAMCore
from magli.wood._smooths import build_tp_basis, predict_smooth_basis

requires_r = pytest.mark.skipif(RSCRIPT_PATH is None, reason="R/mgcv not available")


class _TableStub:
    """Minimal pandas-free DataFrame stub exposing columns, dtypes, and __getitem__."""

    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self._data = {k: np.asarray(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.dtypes = {k: v.dtype for k, v in self._data.items()}

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]


def _make_2d_data(seed: int = 42, n: int = 120) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    g = rng.choice(["a", "b"], size=n)
    f2 = np.sin(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * x1)
    y = f2 + 0.4 * x2 + rng.normal(0.0, 0.25, n)
    X = np.column_stack([x0, x1, x2])
    X_oos = rng.uniform(0.05, 0.95, (15, 3))
    return {"x0": x0, "x1": x1, "x2": x2, "g": g, "f2": f2, "y": y, "X": X, "X_oos": X_oos}


def _assert_gam_matches_r(
    model: GAMCore,
    X_fit: np.ndarray,
    X_oos: np.ndarray,
    res: dict[str, Any],
    *,
    fit_tol: float = 1e-4,
    score_tol: float = 1e-4,
    edf_tol: float = 1e-4,
    scale_tol: float = 1e-4,
    sp_rtol: float = 2e-2,
    check_sp: bool = True,
    se_tol: float = 5e-4,
    stat_tol: float = 2e-3,
    pval_tol: float = 2e-3,
) -> None:
    py_fit, py_se = model.predict(X_fit, se_fit=True)
    py_oos, py_oos_se = model.predict(X_oos, se_fit=True)
    np.testing.assert_allclose(py_fit, np.asarray(res["fitted"], dtype=float), atol=fit_tol)
    np.testing.assert_allclose(py_oos, np.asarray(res["oos"], dtype=float), atol=fit_tol)
    np.testing.assert_allclose(py_se, np.asarray(res["se"], dtype=float), atol=se_tol)
    np.testing.assert_allclose(py_oos_se, np.asarray(res["oos_se"], dtype=float), atol=se_tol)
    assert abs(float(model.edf_) - float(res["edf"])) < edf_tol
    assert abs(float(model.scale_) - float(res["scale"])) < scale_tol
    assert abs(float(model.statistics_["score"]) - float(res["score"])) < score_tol
    if check_sp:
        np.testing.assert_allclose(
            np.asarray(model.statistics_["sp"], dtype=float),
            np.atleast_1d(np.asarray(res["sp"], dtype=float)),
            rtol=sp_rtol,
            atol=1e-4,
        )
    if "deviance" in res:
        assert abs(float(model.deviance()) - float(res["deviance"])) < fit_tol
    if "s_stat" in res:
        py_stats = np.asarray(model.statistics_["f_stat_per_term"], dtype=float)
        py_pvals = np.asarray(model.statistics_["p_values_per_term"], dtype=float)
        r_stats = np.atleast_1d(np.asarray(res["s_stat"], dtype=float))
        r_pvals = np.atleast_1d(np.asarray(res["s_pval"], dtype=float))
        np.testing.assert_allclose(py_stats, r_stats, rtol=stat_tol, atol=stat_tol)
        np.testing.assert_allclose(py_pvals, r_pvals, atol=pval_tol)


@requires_r
@pytest.mark.parametrize("bs", ["tp", "ts"])
@pytest.mark.parametrize("method", ["REML", "ML", "P-REML", "P-ML", "GCV.Cp"])
def test_2d_tp_ts_all_methods_vs_r(bs: str, method: str) -> None:
    d = _make_2d_data(seed=10, n=120)
    k = 15
    model = GAMCore(f"s(0, 1, bs='{bs}', k={k})", method=method).fit(d["X"][:, :2], d["y"])

    res = run_r(
        f"""
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1)
        fit <- gam(y ~ s(x0, x1, bs="{bs}", k={k}), data=df, method="{method}")
        pf <- predict(fit, df, se.fit=TRUE)
        po <- predict(fit, df_oos, se.fit=TRUE)
        sm <- summary(fit)
        cat(toJSON(list(
          fitted=as.numeric(pf$fit),
          se=as.numeric(pf$se.fit),
          oos=as.numeric(po$fit),
          oos_se=as.numeric(po$se.fit),
          edf=sum(fit$edf),
          scale=as.numeric(fit$sig2),
          score=as.numeric(fit$gcv.ubre),
          sp=as.numeric(fit$sp),
          deviance=as.numeric(deviance(fit)),
          s_stat=as.numeric(sm$s.table[, 3]),
          s_pval=as.numeric(sm$s.table[, 4]),
          vp_trace=sum(diag(fit$Vp))
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "y": d["y"],
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
        },
    )
    _assert_gam_matches_r(model, d["X"][:, :2], d["X_oos"][:, :2], res, edf_tol=5e-4, sp_rtol=3e-2)
    assert abs(float(np.trace(model.vcov())) - float(res["vp_trace"])) < 5e-3

    if method == "REML":
        chk = model.check(d["X"][:, :2], d["y"], n_rep=80, seed=1)
        assert len(chk["terms"]) == 1
        assert chk["terms"][0]["term"] == "s(0,1)"
        assert np.isfinite(chk["k_index"][0])
        assert 0.0 <= chk["p_value"][0] <= 1.0
        conc = model.concurvity()
        assert conc.shape == (3, 2)
        assert np.all(np.isfinite(conc))


@requires_r
def test_2d_default_k_and_ubre_vs_r() -> None:
    d = _make_2d_data(seed=11, n=120)
    m_def = GAMCore("s(0, 1)", method="REML").fit(d["X"][:, :2], d["y"])
    assert m_def._terms[0].k == 30

    m_ubre = GAMCore("s(0, 1, k=15)", method="GCV.Cp", scale=0.0625).fit(d["X"][:, :2], d["y"])
    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1)
        f_def <- gam(y ~ s(x0, x1), data=df, method="REML")
        f_ub <- gam(y ~ s(x0, x1, k=15), data=df, method="GCV.Cp", scale=0.0625)
        pf_d <- predict(f_def, df, se.fit=TRUE)
        po_d <- predict(f_def, df_oos, se.fit=TRUE)
        pf_u <- predict(f_ub, df, se.fit=TRUE)
        po_u <- predict(f_ub, df_oos, se.fit=TRUE)
        cat(toJSON(list(
          def=list(
            fitted=as.numeric(pf_d$fit), se=as.numeric(pf_d$se.fit),
            oos=as.numeric(po_d$fit), oos_se=as.numeric(po_d$se.fit),
            edf=sum(f_def$edf), scale=as.numeric(f_def$sig2),
            score=as.numeric(f_def$gcv.ubre), sp=as.numeric(f_def$sp)
          ),
          ub=list(
            fitted=as.numeric(pf_u$fit), se=as.numeric(pf_u$se.fit),
            oos=as.numeric(po_u$fit), oos_se=as.numeric(po_u$se.fit),
            edf=sum(f_ub$edf), scale=as.numeric(f_ub$sig2),
            score=as.numeric(f_ub$gcv.ubre), sp=as.numeric(f_ub$sp)
          )
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "y": d["y"],
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
        },
    )
    _assert_gam_matches_r(m_def, d["X"][:, :2], d["X_oos"][:, :2], res["def"], sp_rtol=5e-2)
    _assert_gam_matches_r(m_ubre, d["X"][:, :2], d["X_oos"][:, :2], res["ub"], sp_rtol=5e-2)


@requires_r
def test_3d_tp_and_2d_m3_vs_r() -> None:
    d = _make_2d_data(seed=22, n=120)
    m_3d = GAMCore("s(0, 1, 2, bs='tp', k=20)", method="REML").fit(d["X"], d["y"])
    m_m3 = GAMCore("s(0, 1, bs='tp', k=15, m=3)", method="REML").fit(d["X"][:, :2], d["y"])
    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, x2=payload$x2, y=payload$y)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1, x2=payload$ox2)
        f3 <- gam(y ~ s(x0, x1, x2, bs="tp", k=20), data=df, method="REML")
        fm <- gam(y ~ s(x0, x1, bs="tp", k=15, m=3), data=df, method="REML")
        p3 <- predict(f3, df, se.fit=TRUE)
        p3o <- predict(f3, df_oos, se.fit=TRUE)
        pm <- predict(fm, df, se.fit=TRUE)
        pmo <- predict(fm, df_oos, se.fit=TRUE)
        cat(toJSON(list(
          d3=list(
            fitted=as.numeric(p3$fit), se=as.numeric(p3$se.fit),
            oos=as.numeric(p3o$fit), oos_se=as.numeric(p3o$se.fit),
            edf=sum(f3$edf), scale=as.numeric(f3$sig2),
            score=as.numeric(f3$gcv.ubre), sp=as.numeric(f3$sp)
          ),
          m3=list(
            fitted=as.numeric(pm$fit), se=as.numeric(pm$se.fit),
            oos=as.numeric(pmo$fit), oos_se=as.numeric(pmo$se.fit),
            edf=sum(fm$edf), scale=as.numeric(fm$sig2),
            score=as.numeric(fm$gcv.ubre), sp=as.numeric(fm$sp)
          )
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "x2": d["x2"],
            "y": d["y"],
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
            "ox2": d["X_oos"][:, 2],
        },
    )
    _assert_gam_matches_r(m_3d, d["X"], d["X_oos"], res["d3"], sp_rtol=5e-2)
    _assert_gam_matches_r(m_m3, d["X"][:, :2], d["X_oos"][:, :2], res["m3"], sp_rtol=5e-2)


@requires_r
def test_multiterm_side_constraints_by_and_select_vs_r() -> None:
    d = _make_2d_data(seed=31, n=120)
    rng = np.random.default_rng(31)
    y_side = np.sin(2.0 * np.pi * d["x0"]) + np.cos(2.0 * np.pi * d["x1"]) + 0.5 * d["x0"] * d["x1"] + rng.normal(0.0, 0.2, 120)
    X_obj = np.empty((len(d["x0"]), 3), dtype=object)
    X_obj[:, 0], X_obj[:, 1], X_obj[:, 2] = d["x0"], d["x1"], d["g"]
    X_oos_obj = np.empty((len(d["X_oos"]), 3), dtype=object)
    X_oos_obj[:, 0], X_oos_obj[:, 1], X_oos_obj[:, 2] = d["X_oos"][:, 0], d["X_oos"][:, 1], np.array(["a", "b"] * 8)[: len(d["X_oos"])]

    m_add = GAMCore("s(0, 1, k=15) + s(2, k=8)", method="REML").fit(d["X"], d["y"])
    m_side = GAMCore("s(0, k=8) + s(1, k=8) + s(0, 1, k=15)", method="REML").fit(d["X"][:, :2], y_side)
    assert m_side._terms[2].n_coefs == 12
    m_by_c = GAMCore("s(0, 1, by=2, k=12)", method="REML").fit(d["X"], d["y"])
    m_by_f = GAMCore("f(2) + s(0, 1, by=f(2), k=12)", method="REML").fit(X_obj, d["y"])
    m_sel = GAMCore("s(0, 1, k=15)", method="REML", select=True).fit(d["X"][:, :2], d["y"])
    assert len(m_sel.statistics_["sp"]) == 2

    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, x2=payload$x2, g=factor(payload$g), y=payload$y, y_side=payload$y_side)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1, x2=payload$ox2, g=factor(payload$og, levels=levels(df$g)))
        pack <- function(fit) {
          pf <- predict(fit, df, se.fit=TRUE)
          po <- predict(fit, df_oos, se.fit=TRUE)
          list(
            fitted=as.numeric(pf$fit), se=as.numeric(pf$se.fit),
            oos=as.numeric(po$fit), oos_se=as.numeric(po$se.fit),
            edf=sum(fit$edf), scale=as.numeric(fit$sig2),
            score=as.numeric(fit$gcv.ubre), sp=as.numeric(fit$sp)
          )
        }
        cat(toJSON(list(
          add=pack(gam(y ~ s(x0, x1, k=15) + s(x2, k=8), data=df, method="REML")),
          side=pack(gam(y_side ~ s(x0, k=8) + s(x1, k=8) + s(x0, x1, k=15), data=df, method="REML")),
          by_c=pack(gam(y ~ s(x0, x1, by=x2, k=12), data=df, method="REML")),
          by_f=pack(gam(y ~ g + s(x0, x1, by=g, k=12), data=df, method="REML")),
          sel=pack(gam(y ~ s(x0, x1, k=15), data=df, method="REML", select=TRUE))
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "x2": d["x2"],
            "g": d["g"].tolist(),
            "y": d["y"],
            "y_side": y_side,
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
            "ox2": d["X_oos"][:, 2],
            "og": X_oos_obj[:, 2].tolist(),
        },
    )
    # x2 is strictly linear (0.4*x2), so sp[1] sits on a flat ridge toward infinity.
    _assert_gam_matches_r(
        m_add, d["X"], d["X_oos"], res["add"], edf_tol=1e-3, check_sp=False
    )
    np.testing.assert_allclose(m_add.statistics_["sp"][0], res["add"]["sp"][0], rtol=5e-2)
    assert m_add.statistics_["sp"][1] > 1e3 and res["add"]["sp"][1] > 1e3
    _assert_gam_matches_r(m_side, d["X"][:, :2], d["X_oos"][:, :2], res["side"], edf_tol=1e-3, sp_rtol=5e-2)
    _assert_gam_matches_r(m_by_c, d["X"], d["X_oos"], res["by_c"], edf_tol=1e-3, sp_rtol=5e-2)
    _assert_gam_matches_r(m_by_f, X_obj, X_oos_obj, res["by_f"], edf_tol=1e-3, sp_rtol=5e-2)
    _assert_gam_matches_r(m_sel, d["X"][:, :2], d["X_oos"][:, :2], res["sel"], edf_tol=1e-3, sp_rtol=1e-1)
    assert m_side.concurvity().shape == (3, 4)


@requires_r
@pytest.mark.parametrize("family", ["binomial", "poisson", "gamma"])
def test_2d_tp_nongaussian_families_vs_r(family: str) -> None:
    d = _make_2d_data(seed=61, n=140)
    rng = np.random.default_rng(61)
    if family == "binomial":
        y = rng.binomial(1, expit(1.5 * d["f2"])).astype(float)
        r_fam = "binomial()"
    elif family == "poisson":
        y = rng.poisson(np.exp(0.6 + 0.6 * d["f2"])).astype(float)
        r_fam = "poisson()"
    else:
        mu = np.exp(0.5 + 0.5 * d["f2"])
        y = rng.gamma(shape=8.0, scale=mu / 8.0)
        r_fam = "Gamma(link='log')"

    model = GAMCore("s(0, 1, k=12)", family=family, method="REML").fit(d["X"][:, :2], y)
    res = run_r(
        f"""
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1)
        fit <- gam(y ~ s(x0, x1, k=12), data=df, family={r_fam}, method="REML")
        pf <- predict(fit, df, type="response", se.fit=TRUE)
        po <- predict(fit, df_oos, type="response", se.fit=TRUE)
        cat(toJSON(list(
          fitted=as.numeric(pf$fit),
          se=as.numeric(pf$se.fit),
          oos=as.numeric(po$fit),
          oos_se=as.numeric(po$se.fit),
          edf=sum(fit$edf),
          scale=as.numeric(fit$sig2),
          score=as.numeric(fit$gcv.ubre),
          sp=as.numeric(fit$sp)
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "y": y,
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
        },
    )
    _assert_gam_matches_r(
        model,
        d["X"][:, :2],
        d["X_oos"][:, :2],
        res,
        fit_tol=1e-3,
        score_tol=1e-3,
        edf_tol=5e-3,
        scale_tol=2e-3,
        se_tol=2e-3,
        sp_rtol=1e-1,
    )


def test_multivariate_tp_defaults_knots_named_nan_plot_gridsearch_and_validation() -> None:
    d = _make_2d_data(seed=73, n=120)
    X2 = d["X"][:, :2]
    X3 = d["X"]

    # Default k values matching mgcv.
    X_d2, _, meta_d2 = build_tp_basis(X2)
    assert X_d2.shape == (120, 30) and meta_d2["m"] == 2 and meta_d2["M"] == 3
    X_d2_m3, _, meta_d2_m3 = build_tp_basis(X2, m=3)
    assert X_d2_m3.shape == (120, 33) and meta_d2_m3["m"] == 3 and meta_d2_m3["M"] == 6
    X_d3, _, meta_d3 = build_tp_basis(X3)
    assert X_d3.shape == (120, 110) and meta_d3["m"] == 3 and meta_d3["M"] == 10

    # Explicit knots= on 2D tp.
    rng = np.random.default_rng(7)
    knots = rng.uniform(0.0, 1.0, (25, 2))
    X_kn, [S_kn], meta_kn = build_tp_basis(X2, k=12, knots=knots)
    assert X_kn.shape == (120, 12) and S_kn.shape == (12, 12) and len(meta_kn["Xu"]) == 25
    np.testing.assert_allclose(predict_smooth_basis(X2, meta_kn), X_kn, rtol=1e-12, atol=1e-12)

    # Named DataFrame-like table.
    tbl = _TableStub({"lon": d["x0"], "lat": d["x1"], "region": d["g"]})
    tbl_oos = _TableStub({"lon": d["X_oos"][:, 0], "lat": d["X_oos"][:, 1], "region": np.array(["a", "b"] * 8)[: len(d["X_oos"])]})
    m_named = GAMCore("s(lon, lat, k=12) + f(region)").fit(tbl, d["y"])
    assert "s(lon,lat)" in m_named.summary()
    t_pred = m_named.predict(tbl_oos, type="terms")
    assert "s(lon,lat)" in t_pred.names
    assert m_named.partial_dependence(0, tbl_oos).shape == (len(d["X_oos"]),)
    assert m_named.predict(tbl_oos).shape == (len(d["X_oos"]),)

    # NaN propagation & empty predict.
    X_nan = X2[:4].copy()
    X_nan[1, 0] = np.nan
    X_nan[2, 1] = np.nan
    m2 = GAMCore("s(0, 1, k=12)").fit(X2, d["y"])
    p_pass = m2.predict(X_nan)
    assert np.isfinite(p_pass[0]) and np.isnan(p_pass[1]) and np.isnan(p_pass[2]) and np.isfinite(p_pass[3])
    p_omit = m2.predict(X_nan, na_action="omit")
    assert p_omit.shape == (2,) and np.all(np.isfinite(p_omit))
    assert m2.predict(np.empty((0, 2))).shape == (0,)

    # plot_decomposition smoke test for 2D and 3D s().
    fig2, _ = m2.plot_decomposition(X2, d["y"], n_grid=20)
    plt.close(fig2)
    m3 = GAMCore("s(0, 1, 2, k=16)").fit(X3, d["y"])
    fig3, _ = m3.plot_decomposition(X3, d["y"], n_grid=20)
    plt.close(fig3)

    # gridsearch() both explicit and default grids.
    gs_exp = GAMCore("s(0, 1)").gridsearch(X2, d["y"], n_splines=[8, 12])
    assert gs_exp.is_fitted and gs_exp._terms[0].k in (8, 12)
    gs_def = GAMCore("s(0, 1)").gridsearch(X2, d["y"])
    assert gs_def.is_fitted and gs_def._terms[0].k >= 6

    # Validation errors.
    with pytest.raises(ValueError, match="accepts only 1 positional"):
        GAMCore("s(0, 1, bs='cr')")
    with pytest.raises(ValueError, match="Wood backend"):
        eilers.GAMCore("s(0, 1)")
    with pytest.raises(ValueError, match="distinct features"):
        GAMCore("s(0, 0)")
    with pytest.raises(ValueError, match="at least 4"):
        GAMCore("s(0, 1, k=3)")
    with pytest.raises(ValueError, match="at least 7"):
        GAMCore("s(0, 1, m=3, k=6)")
    with pytest.raises(ValueError, match="2\\*m > d"):
        GAMCore("s(0, 1, m=1)")
    with pytest.raises(ValueError, match="2\\*m > d"):
        GAMCore("s(0, 1, 2, 3, m=2)")
    with pytest.raises(ValueError, match="unique rows"):
        build_tp_basis(np.zeros((20, 2)), k=6)

    # Deterministic knot cap when nu > 2000 in 2D.
    X_big = rng.uniform(0.0, 1.0, (2050, 2))
    Xb, _, metab = build_tp_basis(X_big, k=10)
    assert Xb.shape == (2050, 10)
    assert len(metab["Xu"]) == 2000

    # Reject 3D and 0-column arrays (do not silently flatten to 1D).
    with pytest.raises(ValueError, match="Expected 1D or 2D"):
        build_tp_basis(np.zeros((10, 2, 3)), k=5)
    with pytest.raises(ValueError, match="Expected 1D or 2D"):
        build_tp_basis(np.zeros((10, 0)), k=5)


@requires_r
def test_2d_tp_structured_grid_subsampling_vs_r() -> None:
    """Fix 1: 19,991-row 2000x10 grid does not alias under fixed-seed 2000-knot sampling."""
    gx = np.linspace(0.0, 1.0, 2000)
    gy = np.linspace(0.0, 1.0, 10)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    X_grid = np.column_stack([xx.ravel(), yy.ravel()])[:19991]
    rng = np.random.default_rng(7)
    y_grid = (
        np.sin(2.0 * np.pi * X_grid[:, 1])
        + 0.3 * np.cos(2.0 * np.pi * X_grid[:, 0])
        + rng.normal(0.0, 0.1, len(X_grid))
    )
    X_test = np.column_stack([np.linspace(0.05, 0.95, 10), np.linspace(0.05, 0.95, 10)])
    model = GAMCore("s(0, 1, k=15)", method="REML").fit(X_grid, y_grid)
    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y)
        df_t <- data.frame(x0=payload$tx0, x1=payload$tx1)
        fit <- gam(y ~ s(x0, x1, k=15), data=df, method="REML")
        pt <- predict(fit, df_t, se.fit=TRUE)
        cat(toJSON(list(
          edf=sum(fit$edf),
          scale=as.numeric(fit$sig2),
          dev_expl=summary(fit)$dev.expl,
          pred=as.numeric(pt$fit),
          se=as.numeric(pt$se.fit)
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": X_grid[:, 0],
            "x1": X_grid[:, 1],
            "y": y_grid,
            "tx0": X_test[:, 0],
            "tx1": X_test[:, 1],
        },
    )
    py_pred, py_se = model.predict(X_test, se_fit=True)
    assert model.deviance_explained() > 0.96
    assert abs(model.deviance_explained() - float(res["dev_expl"])) < 2e-3
    assert abs(model.edf_ - float(res["edf"])) < 1e-2
    assert abs(model.scale_ - float(res["scale"])) < 2e-3
    # Python default_rng(1) and R's MT19937 seed=1 draw different 2000-knot subsets.
    np.testing.assert_allclose(py_pred, np.asarray(res["pred"], dtype=float), atol=5e-2)
    np.testing.assert_allclose(py_se, np.asarray(res["se"], dtype=float), atol=2e-3)


@requires_r
def test_2d_tp_explicit_knots_projection_vs_r() -> None:
    """Explicit 2D knots match R mgcv::smoothCon projection matrices to machine precision."""
    rng = np.random.default_rng(19)
    X2 = rng.uniform(0.0, 1.0, (45, 2))
    K = rng.uniform(0.0, 1.0, (25, 2))
    Xp, [Sp], _ = build_tp_basis(X2, k=12, knots=K)
    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1)
        kn <- list(x0=payload$kx0, x1=payload$kx1)
        sc <- smoothCon(s(x0, x1, bs="tp", k=12), df, knots=kn, scale.penalty=FALSE)[[1]]
        cat(toJSON(list(X=sc$X, S=sc$S[[1]]), auto_unbox=TRUE, digits=16))
        """,
        {"x0": X2[:, 0], "x1": X2[:, 1], "kx0": K[:, 0], "kx1": K[:, 1]},
    )
    Xr = np.asarray(res["X"], dtype=float)
    Sr = np.asarray(res["S"], dtype=float)
    for lam in (0.1, 10.0):
        Hp = Xp @ np.linalg.solve(Xp.T @ Xp + lam * Sp, Xp.T)
        Hr = Xr @ np.linalg.solve(Xr.T @ Xr + lam * Sr, Xr.T)
        np.testing.assert_allclose(Hp, Hr, atol=1e-12)


@requires_r
@pytest.mark.parametrize(
    "family,link,r_fam",
    [
        ("inverse_gaussian", "inv_squared", "inverse.gaussian(link='1/mu^2')"),
        ("inverse_gaussian", "log", "inverse.gaussian(link='log')"),
        ("quasibinomial", "logit", "quasibinomial()"),
        ("quasipoisson", "log", "quasipoisson()"),
    ],
)
def test_2d_tp_extra_families_vs_r(family: str, link: str, r_fam: str) -> None:
    d = _make_2d_data(seed=67, n=140)
    rng = np.random.default_rng(67)
    if family == "inverse_gaussian":
        mu = (1.0 + 0.4 * d["x0"] + 0.3 * d["x1"]) ** -0.5 if link == "inv_squared" else np.exp(0.3 + 0.3 * d["f2"])
        y = rng.wald(mu, 1.0 / 0.06)
    elif family == "quasibinomial":
        y = rng.binomial(1, expit(1.3 * d["f2"])).astype(float)
    else:
        y = rng.poisson(np.exp(0.6 + 0.6 * d["f2"])).astype(float)

    model = GAMCore("s(0, 1, k=12)", family=family, link=link, method="REML").fit(d["X"][:, :2], y)
    res = run_r(
        f"""
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1)
        fit <- gam(y ~ s(x0, x1, k=12), data=df, family={r_fam}, method="REML")
        pf <- predict(fit, df, type="response", se.fit=TRUE)
        po <- predict(fit, df_oos, type="response", se.fit=TRUE)
        cat(toJSON(list(
          fitted=as.numeric(pf$fit),
          se=as.numeric(pf$se.fit),
          oos=as.numeric(po$fit),
          oos_se=as.numeric(po$se.fit),
          edf=sum(fit$edf),
          scale=as.numeric(fit$sig2),
          score=as.numeric(fit$gcv.ubre),
          sp=as.numeric(fit$sp)
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "y": y,
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
        },
    )
    _assert_gam_matches_r(
        model,
        d["X"][:, :2],
        d["X_oos"][:, :2],
        res,
        fit_tol=2e-3,
        score_tol=2e-3,
        edf_tol=5e-3,
        scale_tol=5e-3,
        se_tol=3e-3,
        sp_rtol=1.5e-1,
    )


@requires_r
def test_2d_tp_weights_offsets_inference_and_side_select_vs_r() -> None:
    d = _make_2d_data(seed=83, n=120)
    rng = np.random.default_rng(83)
    w = rng.uniform(0.5, 2.0, 120)
    w[:6] = 0.0
    off = 0.3 * d["x2"] - 0.15
    off_oos = 0.3 * d["X_oos"][:, 2] - 0.15
    y_off = d["f2"] + off + rng.normal(0.0, 0.2, 120)
    y_side = np.sin(2.0 * np.pi * d["x0"]) + np.cos(2.0 * np.pi * d["x1"]) + 0.5 * d["x0"] * d["x1"] + rng.normal(0.0, 0.2, 120)

    X_off = np.column_stack([d["X"][:, :2], off])
    X_off_oos = np.column_stack([d["X_oos"][:, :2], off_oos])
    m_w = GAMCore("s(0, 1, k=12)", method="REML").fit(d["X"][:, :2], d["y"], weights=w)
    m_off_exp = GAMCore("s(0, 1, k=12)", method="REML").fit(d["X"][:, :2], y_off, offset=off)
    m_off_f = GAMCore("s(0, 1, k=12) + offset(2)", method="REML").fit(X_off, y_off)
    m_side_sel = GAMCore("s(0, k=6) + s(1, k=6) + s(0, 1, k=12)", method="REML", select=True).fit(
        d["X"][:, :2], y_side
    )

    res = run_r(
        """
        library(mgcv)
        df <- data.frame(x0=payload$x0, x1=payload$x1, x2=payload$x2, y=payload$y, y_off=payload$y_off, y_side=payload$y_side, w=payload$w, off=payload$off)
        df_oos <- data.frame(x0=payload$ox0, x1=payload$ox1, x2=payload$ox2, off=payload$off_oos)
        pack <- function(fit, use_off=FALSE) {
          pf <- predict(fit, df, se.fit=TRUE)
          po <- predict(fit, df_oos, se.fit=TRUE)
          p_unc <- predict(fit, df_oos, se.fit=TRUE, unconditional=TRUE)
          p_terms <- predict(fit, df_oos, type="terms")
          p_it <- predict(fit, df_oos, type="iterms", se.fit=TRUE)
          list(
            fitted=as.numeric(pf$fit), se=as.numeric(pf$se.fit),
            oos=as.numeric(po$fit), oos_se=as.numeric(po$se.fit),
            oos_se_unc=as.numeric(p_unc$se.fit),
            terms=as.matrix(p_terms),
            iterms_se=as.matrix(p_it$se.fit),
            edf=sum(fit$edf), scale=as.numeric(fit$sig2),
            score=as.numeric(fit$gcv.ubre), sp=as.numeric(fit$sp)
          )
        }
        fw <- gam(y ~ s(x0, x1, k=12), data=df, weights=w, method="REML")
        fo <- gam(y_off ~ s(x0, x1, k=12) + offset(off), data=df, method="REML")
        fs <- gam(y_side ~ s(x0, k=6) + s(x1, k=6) + s(x0, x1, k=12), data=df, method="REML", select=TRUE)
        cat(toJSON(list(
          w=pack(fw),
          off=pack(fo),
          side_sel=pack(fs),
          ve_diag=as.numeric(diag(fw$Ve))
        ), auto_unbox=TRUE, digits=16))
        """,
        {
            "x0": d["x0"],
            "x1": d["x1"],
            "x2": d["x2"],
            "y": d["y"],
            "y_off": y_off,
            "y_side": y_side,
            "w": w,
            "off": off,
            "ox0": d["X_oos"][:, 0],
            "ox1": d["X_oos"][:, 1],
            "ox2": d["X_oos"][:, 2],
            "off_oos": off_oos,
        },
    )
    _assert_gam_matches_r(m_w, d["X"][:, :2], d["X_oos"][:, :2], res["w"], edf_tol=2e-3, sp_rtol=5e-2)
    _, py_w_se_unc = m_w.predict(d["X_oos"][:, :2], se_fit=True, unconditional=True)
    np.testing.assert_allclose(py_w_se_unc, np.asarray(res["w"]["oos_se_unc"], dtype=float), atol=1e-3)
    # magli stores intercept last; R mgcv stores intercept first.
    np.testing.assert_allclose(
        np.diag(m_w.vcov(freq=True)),
        np.roll(np.asarray(res["ve_diag"], dtype=float), -1),
        rtol=2e-2,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(m_w.predict(d["X_oos"][:, :2], type="terms"), dtype=float),
        np.asarray(res["w"]["terms"], dtype=float).reshape(len(d["X_oos"]), 1),
        atol=1e-3,
    )
    _, py_it_se = m_w.predict(d["X_oos"][:, :2], type="iterms", se_fit=True)
    np.testing.assert_allclose(
        np.asarray(py_it_se, dtype=float),
        np.asarray(res["w"]["iterms_se"], dtype=float).reshape(len(d["X_oos"]), 1),
        atol=1e-3,
    )

    np.testing.assert_allclose(
        m_off_exp.predict(d["X_oos"][:, :2], offset=off_oos),
        np.asarray(res["off"]["oos"], dtype=float),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        m_off_f.predict(X_off_oos),
        np.asarray(res["off"]["oos"], dtype=float),
        atol=1e-3,
    )

    # side_sel has 3 null-space penalties on flat ridges; compare fitted/oos/se/edf/scale/score.
    _assert_gam_matches_r(
        m_side_sel, d["X"][:, :2], d["X_oos"][:, :2], res["side_sel"], edf_tol=2e-3, check_sp=False
    )
    np.testing.assert_allclose(
        m_side_sel.statistics_["sp"][:3], np.asarray(res["side_sel"]["sp"])[:3], rtol=5e-2
    )
