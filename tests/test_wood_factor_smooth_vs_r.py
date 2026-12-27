"""Unit and R mgcv 1.9.4 parity tests for factor-by smooths and bs='fs'."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli import eilers
from magli._formula import parse_formula
from magli.wood import GAMCore

requires_r = pytest.mark.skipif(RSCRIPT_PATH is None, reason="R/mgcv not available")

try:
    import pandas as pd
except ImportError:
    pd = None


def _make_data(seed: int = 123, n: int = 150) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    x2 = (np.linspace(0.0, 1.0, n) * 5.3 + 0.13) % 1.0
    g_int = rng.choice([0, 1, 2], size=n, p=[0.45, 0.35, 0.20])
    g = np.array(["a", "b", "c"])[g_int]
    g2 = np.array(["p", "q", "r", "s"])[rng.integers(0, 4, size=n)]
    # Ensure a rare but valid level for edge-case tests
    g_rare = np.array(["a", "b", "c"])[rng.choice([0, 1, 2], size=n, p=[0.50, 0.42, 0.08])]

    shift = np.where(g == "a", 0.0, np.where(g == "b", 0.6, -0.5))
    f_by = (
        shift
        + np.where(g == "a", np.sin(2.0 * np.pi * x), 0.0)
        + np.where(g == "b", np.cos(2.0 * np.pi * x), 0.0)
        + np.where(g == "c", 0.7 * (x - 0.5) ** 2 - 0.3 * x, 0.0)
    )
    f_te = f_by + 0.4 * np.sin(2.0 * np.pi * x2) * np.where(g == "b", 1.0, -0.5)
    f_fs = (
        np.where(g == "a", 0.4 + np.sin(2.0 * np.pi * x), 0.0)
        + np.where(g == "b", -0.3 + 0.8 * np.sin(2.0 * np.pi * x + 0.6), 0.0)
        + np.where(g == "c", 0.2 + 0.5 * np.cos(2.0 * np.pi * x), 0.0)
    )
    f_g2 = np.select([g2 == "p", g2 == "q", g2 == "r"], [0.3, -0.25, 0.15], default=-0.2)

    w = 0.6 + 1.4 * (np.arange(1, n + 1) / n)
    w0 = w.copy()
    # Zero weight on a subset of rows (never wiping out an entire factor level, which errors in mgcv)
    for lev in ("a", "b", "c"):
        idx = np.flatnonzero(g == lev)[:3]
        w0[idx] = 0.0
    off = 0.25 * (x - 0.5)

    yg = f_by + rng.normal(0.0, 0.22, n)
    yg_te = f_te + rng.normal(0.0, 0.22, n)
    yg_fs = f_fs + rng.normal(0.0, 0.22, n)
    yg_fs_g2 = f_fs + 0.5 * np.sin(2.0 * np.pi * x) + f_g2 + rng.normal(0.0, 0.22, n)

    yb = rng.binomial(1, expit(1.2 * f_fs)).astype(float)
    yp = rng.poisson(np.exp(0.6 + 0.6 * f_fs)).astype(float)
    ygam = rng.gamma(shape=8.0, scale=np.exp(0.4 + 0.5 * f_fs) / 8.0)
    yig = np.maximum(np.exp(0.3 + 0.35 * f_fs) + rng.normal(0.0, 0.12, n), 0.2)

    yb_by = rng.binomial(1, expit(1.2 * f_by)).astype(float)
    yp_by = rng.poisson(np.exp(0.6 + 0.6 * f_by)).astype(float)
    ygam_by = rng.gamma(shape=8.0, scale=np.exp(0.4 + 0.5 * f_by) / 8.0)
    yig_by = np.maximum(np.exp(0.3 + 0.35 * f_by) + rng.normal(0.0, 0.12, n), 0.2)

    return {
        "n": n,
        "x": x,
        "x2": x2,
        "g": g,
        "g_int": g_int,
        "g2": g2,
        "g_rare": g_rare,
        "w": w,
        "w0": w0,
        "off": off,
        "yg": yg,
        "yg_te": yg_te,
        "yg_fs": yg_fs,
        "yg_fs_g2": yg_fs_g2,
        "yb": yb,
        "yp": yp,
        "ygam": ygam,
        "yig": yig,
        "yb_by": yb_by,
        "yp_by": yp_by,
        "ygam_by": ygam_by,
        "yig_by": yig_by,
    }


def _obj_matrix(*cols: np.ndarray) -> np.ndarray:
    n = len(cols[0])
    out = np.empty((n, len(cols)), dtype=object)
    for j, c in enumerate(cols):
        out[:, j] = c
    return out


def _compare_vs_r(
    name: str,
    model: GAMCore,
    X_fit: Any,
    r_code: str,
    r_payload: dict[str, Any],
    *,
    fit_tol: float = 1e-4,
    score_tol: float = 1e-4,
    edf_tol: float = 1e-4,
    scale_tol: float = 1e-4,
    sp_rtol: float = 2e-2,
    stat_tol: float = 1e-3,
    pval_tol: float = 1e-3,
    vp_rtol: float = 5e-3,
    ll_tol: float = 1e-4,
    edf2_tol: float | None = None,
    aic_tol: float | None = None,
    check_terms: bool = True,
    check_smooth_names: bool = False,
    check_coef: bool = False,
    check_sp: bool = True,
    check_sp_vcov: bool = False,
    check_summary: bool = True,
    check_aic: bool = True,
    offset: np.ndarray | None = None,
) -> dict[str, float]:
    res = run_r(r_code, r_payload)

    py_fit = np.asarray(model.fitted(), dtype=float)
    r_fit = np.asarray(res["fitted"], dtype=float)
    fit_err = float(np.max(np.abs(py_fit - r_fit)))

    py_score = float(model.statistics_["score"])
    r_score = float(res["score"])
    score_err = abs(py_score - r_score)

    py_edf = float(model.edf_)
    r_edf = float(res["edf"])
    edf_err = abs(py_edf - r_edf)

    py_edf2 = float(model.statistics_["edof_aic"])
    r_edf2 = float(res["edf2"])
    edf2_err = abs(py_edf2 - r_edf2)

    py_scale = float(model.scale_)
    r_scale = float(res["scale"])
    scale_err = abs(py_scale - r_scale)

    py_Vp = np.asarray(model.statistics_["Vp"], dtype=float)
    py_Vc = model.statistics_.get("Vc")
    assert np.all(np.isfinite(py_Vp))
    if py_Vc is not None:
        py_Vc_arr = np.asarray(py_Vc, dtype=float)
        assert py_Vp.shape == py_Vc_arr.shape
        assert np.all(np.isfinite(py_Vc_arr))
    # Compare prediction variance diag(X Vp X^T) and diag(X Vc X^T) (invariant to column ordering)
    py_se_link = np.asarray(model.predict(X_fit, type="link", se_fit=True, offset=offset)[1], dtype=float)
    r_se_link = np.asarray(res["se_link"], dtype=float)
    se_err = float(np.max(np.abs(py_se_link - r_se_link)))
    se_rel = se_err / max(float(np.max(r_se_link)), 1e-12)

    py_se_unc = np.asarray(
        model.predict(X_fit, type="link", se_fit=True, unconditional=True, offset=offset)[1],
        dtype=float,
    )
    r_se_unc = np.asarray(res["se_unc"], dtype=float)
    se_unc_rel = float(np.max(np.abs(py_se_unc - r_se_unc))) / max(float(np.max(r_se_unc)), 1e-12)

    coef_err = 0.0
    r_coef = np.asarray(res["coef"], dtype=float)
    assert len(model.coef_) == len(r_coef), f"{name}: coef len {len(model.coef_)} vs {len(r_coef)}"
    assert np.all(np.isfinite(model.coef_))
    if check_coef:
        if model.fit_intercept:
            py_c = np.concatenate([model.coef_[-1:], model.coef_[:-1]])
        else:
            py_c = model.coef_
        coef_err = float(np.max(np.abs(py_c - r_coef)))
        assert coef_err < max(fit_tol * 10.0, 1e-3), f"{name}: coef_err={coef_err:.3e}"

    # Predict(type="terms"|"iterms")
    terms_err = 0.0
    iterms_se_err = 0.0
    if check_terms and "terms" in res:
        py_terms, py_terms_se = model.predict(X_fit, type="terms", se_fit=True)
        r_terms = np.atleast_2d(np.asarray(res["terms"], dtype=float))
        if r_terms.shape[0] != len(py_fit):
            r_terms = r_terms.T
        if check_smooth_names:
            py_sm_names = [n for n in py_terms.names if not n.startswith("f(")]
            r_names = res["term_names"]
            r_names_list = [r_names] if isinstance(r_names, str) else list(r_names)
            r_sm_names = [n for n in r_names_list if "(" in n]
            assert py_sm_names == r_sm_names, (
                f"{name}: smooth names mismatch {py_sm_names} vs {r_sm_names}"
            )
        terms_err = float(np.max(np.abs(np.asarray(py_terms) - r_terms)))
        assert terms_err < fit_tol, f"{name}: terms_err={terms_err:.3e}"
        r_terms_se = np.atleast_2d(np.asarray(res["terms_se"], dtype=float))
        if r_terms_se.shape[0] != len(py_fit):
            r_terms_se = r_terms_se.T
        assert float(np.max(np.abs(np.asarray(py_terms_se) - r_terms_se))) < max(fit_tol, 1e-3)

        py_iterms, py_iterms_se = model.predict(X_fit, type="iterms", se_fit=True)
        r_iterms = np.atleast_2d(np.asarray(res["iterms"], dtype=float))
        if r_iterms.shape[0] != len(py_fit):
            r_iterms = r_iterms.T
        assert float(np.max(np.abs(np.asarray(py_iterms) - r_iterms))) < fit_tol
        r_iterms_se = np.atleast_2d(np.asarray(res["iterms_se"], dtype=float))
        if r_iterms_se.shape[0] != len(py_fit):
            r_iterms_se = r_iterms_se.T
        iterms_se_err = float(np.max(np.abs(np.asarray(py_iterms_se) - r_iterms_se)))
        assert iterms_se_err < max(fit_tol, 2e-3), f"{name}: iterms_se_err={iterms_se_err:.3e}"

    sp_rel = 0.0
    if check_sp and res.get("sp") is not None:
        r_sp = np.atleast_1d(np.asarray(res["sp"], dtype=float))
        py_sp = np.atleast_1d(np.asarray(model.statistics_["sp"], dtype=float))
        assert len(py_sp) == len(r_sp), f"{name}: sp len {len(py_sp)} vs {len(r_sp)}"
        if len(r_sp) > 0:
            py_cmp, r_cmp = py_sp.copy(), r_sp.copy()
            if name in ("fs_xt_ps", "review_fs_spline_order_ps", "review_fs_spline_order_bs") and len(py_cmp) == 3:
                # Two null-space eigenvectors of equal eigenvalue 0 can permute between LAPACK/R.
                py_cmp[1:] = np.sort(py_cmp[1:])
                r_cmp[1:] = np.sort(r_cmp[1:])
            interior = ~((py_cmp > 1e3) & (r_cmp > 1e2))
            if np.any(interior):
                sp_rel = float(
                    np.max(
                        np.abs(py_cmp[interior] - r_cmp[interior])
                        / np.maximum(np.abs(r_cmp[interior]), 1e-8)
                    )
                )
            assert sp_rel < sp_rtol, f"{name}: sp_rel={sp_rel:.3e} py={py_sp} r={r_sp}"

    spv_rel = 0.0
    if check_sp_vcov:
        assert res.get("sp_vcov") is not None, f"{name}: R sp.vcov(m) returned NULL"
        py_spv_raw = model.sp_vcov(reg=0.001)
        assert py_spv_raw is not None, f"{name}: model.sp_vcov() returned None"
        py_spv = np.asarray(py_spv_raw, dtype=float)
        r_spv = np.atleast_2d(np.asarray(res["sp_vcov"], dtype=float))
        # Restrict sp_vcov check to interior (non-diverged) sp indices when a level hits the upper wall
        py_sp_all = np.atleast_1d(np.asarray(model.statistics_["sp"], dtype=float))
        r_sp_all = np.atleast_1d(np.asarray(res["sp"], dtype=float))
        keep = [i for i in range(len(r_sp_all)) if not (py_sp_all[i] > 1e3 and r_sp_all[i] > 1e2)]
        if py_spv.shape[0] == len(r_sp_all) + 1:
            keep.append(len(r_sp_all))
        if keep:
            p_sub = py_spv[np.ix_(keep, keep)]
            r_sub = r_spv[np.ix_(keep, keep)]
            spv_rel = float(np.max(np.abs(p_sub - r_sub))) / max(float(np.max(np.abs(r_sub))), 1e-8)
            assert spv_rel < 0.05, f"{name}: sp_vcov rel={spv_rel:.3e}"

    stat_err = 0.0
    pval_err = 0.0
    if check_summary and res.get("s_table") is not None:
        sd = model.summary_dict()
        r_tab = np.atleast_2d(np.asarray(res["s_table"], dtype=float))
        s_rows = sd["s_table"]
        assert len(s_rows) == r_tab.shape[0], f"{name}: s_table rows {len(s_rows)} vs {r_tab.shape[0]}"
        for i, row in enumerate(s_rows):
            r_stat = r_tab[i, 2]
            r_pv = r_tab[i, 3]
            py_stat = float(row["stat"])
            py_pv = float(row["p_value"])
            stat_err = max(stat_err, abs(py_stat - r_stat) / max(abs(r_stat), 1.0))
            pval_err = max(pval_err, abs(py_pv - r_pv))
        assert stat_err < stat_tol, f"{name}: stat_err={stat_err:.3e}"
        assert pval_err < pval_tol, f"{name}: pval_err={pval_err:.3e}"

    ll_err = 0.0
    aic_err = 0.0
    if check_aic and res.get("loglik") is not None and np.isfinite(float(res["loglik"])):
        ll_err = abs(float(model.loglikelihood()) - float(res["loglik"]))
        assert ll_err < ll_tol, f"{name}: ll_err={ll_err:.3e}"
    if check_aic and res.get("aic") is not None and np.isfinite(float(res["aic"])):
        aic_err = abs(float(model.aic()) - float(res["aic"]))
        assert aic_err < aic_tol if aic_tol is not None else aic_err < max(ll_tol * 4.0, 1e-3), (
            f"{name}: aic_err={aic_err:.3e}"
        )

    assert fit_err < fit_tol, f"{name}: fit_err={fit_err:.3e}"
    assert score_err < score_tol, f"{name}: score_err={score_err:.3e}"
    assert edf_err < edf_tol, f"{name}: edf_err={edf_err:.3e}"
    assert edf2_err < (edf2_tol if edf2_tol is not None else max(edf_tol, 1e-3)), (
        f"{name}: edf2_err={edf2_err:.3e}"
    )
    assert scale_err < scale_tol, f"{name}: scale_err={scale_err:.3e}"
    assert se_rel < vp_rtol, f"{name}: se_rel={se_rel:.3e}"
    assert se_unc_rel < vp_rtol, f"{name}: se_unc_rel={se_unc_rel:.3e}"

    metrics = {
        "fit": fit_err,
        "coef": coef_err,
        "score": score_err,
        "edf": edf_err,
        "edf2": edf2_err,
        "scale": scale_err,
        "se_rel": se_rel,
        "se_unc_rel": se_unc_rel,
        "sp_rel": sp_rel,
        "spv_rel": spv_rel,
        "terms": terms_err,
        "iterms_se": iterms_se_err,
        "stat": stat_err,
        "pval": pval_err,
        "ll": ll_err,
        "aic": aic_err,
    }
    print(
        f"[PARITY {name}] fit={fit_err:.2e} score={score_err:.2e} edf={edf_err:.2e} "
        f"edf2={edf2_err:.2e} scale={scale_err:.2e} se_rel={se_rel:.2e} se_u_rel={se_unc_rel:.2e} "
        f"sp_rel={sp_rel:.2e} spv={spv_rel:.2e} terms={terms_err:.2e} iterms_se={iterms_se_err:.2e} "
        f"stat={stat_err:.2e} pval={pval_err:.2e} ll={ll_err:.2e} aic={aic_err:.2e}"
    )
    return metrics


_R_EXTRACT = """
ps <- predict(m, type="link", se.fit=TRUE)
pu <- predict(m, type="link", se.fit=TRUE, unconditional=TRUE)
pt <- predict(m, type="terms", se.fit=TRUE)
pi <- predict(m, type="iterms", se.fit=TRUE)
sm <- summary(m)
sp_vals <- if (length(m$sp) > 0) unname(as.numeric(m$sp)) else numeric(0)
spv <- tryCatch(unname(as.matrix(sp.vcov(m))), error=function(e) NULL)
ll_val <- tryCatch(as.numeric(logLik(m)), error=function(e) NULL)
aic_val <- tryCatch(as.numeric(AIC(m)), error=function(e) NULL)
out <- list(
  coef = unname(as.numeric(coef(m))),
  fitted = as.numeric(fitted(m)),
  score = as.numeric(m$gcv.ubre),
  edf = as.numeric(sum(m$edf)),
  edf2 = if (!is.null(m$edf2)) as.numeric(sum(m$edf2)) else as.numeric(sum(m$edf)),
  scale = as.numeric(m$sig2),
  se_link = as.numeric(ps$se.fit),
  se_unc = as.numeric(pu$se.fit),
  terms = unname(as.matrix(pt$fit)),
  terms_se = unname(as.matrix(pt$se.fit)),
  iterms = unname(as.matrix(pi$fit)),
  iterms_se = unname(as.matrix(pi$se.fit)),
  term_names = colnames(pt$fit),
  sp = sp_vals,
  sp_vcov = spv,
  s_table = if (!is.null(sm$s.table)) unname(as.matrix(sm$s.table)) else NULL,
  loglik = ll_val,
  aic = aic_val
)
cat(toJSON(out, auto_unbox=TRUE, null="null", digits=12))
"""


# ---------------------------------------------------------------------------
# Pure-Python unit tests: formula parser, validation, Eilers rejection
# ---------------------------------------------------------------------------


def test_formula_parser_factor_by_and_fs():
    t1 = parse_formula("f(g) + s(x, by=f(g), k=8)")
    assert t1[1]["kwargs"] == {"by": "g", "by_factor": True, "k": 8}

    t2 = parse_formula("te(x1, x2, by=f(g)) + ti(x1, x2, by=f(g))")
    assert t2[0]["kwargs"] == {"by": "g", "by_factor": True}
    assert t2[1]["kwargs"] == {"by": "g", "by_factor": True}

    t3 = parse_formula("s(x, g, bs='fs', k=6, xt='cr')")
    assert t3[0]["features"] == ["x", "g"]
    assert t3[0]["kwargs"] == {"bs": "fs", "k": 6, "xt": "cr"}

    t4 = parse_formula("s(0, f(1), bs='fs', k=6)")
    assert t4[0]["features"] == [0, 1]
    assert t4[0]["kwargs"] == {"bs": "fs", "fs_factor": 1, "k": 6}

    t5 = parse_formula("s(f(g), x, bs='fs')")
    assert t5[0]["features"] == ["g", "x"]
    assert t5[0]["kwargs"] == {"bs": "fs", "fs_factor": "g"}

    for bad in [
        "s(x, by=f(g), by_factor=False)",
        "s(x, by=f(a, b))",
        "s(x, by=f(a, coding='dummy'))",
        "s(x, g, bs='cr')",
        "s(x, g, z, bs='fs')",
        "s(f(a), f(b), bs='fs')",
        "s(0, by=f(g))",
        "s(0, g, bs='fs')",
    ]:
        with pytest.raises(ValueError):
            parse_formula(bad)


def test_eilers_rejects_fs_and_by_factor():
    with pytest.raises(ValueError, match="Wood backend"):
        eilers.GAMCore("s(0, 1, bs='fs')")
    with pytest.raises(ValueError, match="Wood backend"):
        eilers.GAMCore("s(0, by=f(1))")
    with pytest.raises(ValueError, match="Wood backend"):
        eilers.GAMCore("te(0, 1, by=f(2))")


def test_wood_invalid_fs_and_by_factor_options():
    d = _make_data(n=60)
    with pytest.raises(ValueError, match="by_factor"):
        GAMCore("s(0, by_factor=True)")
    with pytest.raises(ValueError, match="by_factor"):
        GAMCore("s(0, by_factor=False)")
    with pytest.raises(ValueError, match="by_factor"):
        GAMCore("te(0, 1, by_factor=False)")
    with pytest.raises(ValueError, match="xt"):
        GAMCore("s(0, bs='cr', xt='cr')")
    with pytest.raises(ValueError, match="fs_factor"):
        GAMCore("s(0, fs_factor=1)")
    with pytest.raises(ValueError, match="Wood backend"):
        eilers.GAMCore("s(0, 1, bs='FS')")
    with pytest.raises(ValueError, match="must match number of factor levels"):
        GAMCore("f(1) + s(0, by=1, bs='cr', k=6, sp=[0.1, 0.2])").fit(
            _obj_matrix(d["x"], d["g"]), d["yg"]
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        GAMCore("s(0, 1, bs='fs', by=2)")
    with pytest.raises(ValueError, match="base_bs"):
        GAMCore("s(0, 1, bs='fs', xt='re')").fit(_obj_matrix(d["x"], d["g"]), d["yg_fs"])
    with pytest.raises(ValueError, match="base_bs"):
        GAMCore("s(0, 1, bs='fs', xt='fs')").fit(_obj_matrix(d["x"], d["g"]), d["yg_fs"])
    with pytest.raises(ValueError, match="only have one factor"):
        GAMCore("s(0, 1, bs='fs')").fit(_obj_matrix(d["g"], d["g2"]), d["yg_fs"])
    with pytest.raises(ValueError, match="wrap an integer-coded factor"):
        GAMCore("s(0, 1, bs='fs')").fit(np.column_stack([d["x"], d["g_int"]]), d["yg_fs"])
    with pytest.raises(ValueError, match="at least 2 factor levels"):
        GAMCore("s(0, 1, bs='fs')").fit(_obj_matrix(d["x"], np.full(60, "only")), d["yg_fs"])


def test_autodetect_factor_by_and_continuous_by_preserved():
    d = _make_data(n=90)
    # Continuous numeric by stays single unexpanded term
    z = d["x2"]
    m_cont = GAMCore("s(0, by=1, k=6)").fit(np.column_stack([d["x"], z]), d["yg"])
    assert m_cont.n_terms == 1
    assert not m_cont._terms[0]._by_is_factor

    # Bool column auto-detects as factor by
    gb = d["g_int"] == 0
    m_bool = GAMCore("f(1) + s(0, by=1, k=6)").fit(_obj_matrix(d["x"], gb), d["yg"])
    assert m_bool.n_terms == 3
    assert m_bool._terms[1]._by_is_factor

    # Object array containing Python bools auto-detects as factor by
    gb_obj = np.array([bool(v) for v in gb], dtype=object)
    m_bool_obj = GAMCore("f(1) + s(0, by=1, k=6)").fit(_obj_matrix(d["x"], gb_obj), d["yg"])
    assert m_bool_obj.n_terms == 3

    # Explicit by_factor=False keeps integer column continuous
    m_num_forced = GAMCore("s(0, by=1, by_factor=False, k=6)").fit(
        np.column_stack([d["x"], d["g_int"]]), d["yg"]
    )
    assert m_num_forced.n_terms == 1
    assert not m_num_forced._terms[0]._by_is_factor

    # Explicit by=f(1) forces integer column to expand as factor by
    m_int_fac = GAMCore("f(1) + s(0, by=f(1), k=6)").fit(
        np.column_stack([d["x"], d["g_int"]]), d["yg"]
    )
    assert m_int_fac.n_terms == 4
    assert [m_int_fac._term_label(t) for t in m_int_fac._terms] == [
        "f(1)",
        "s(0):10",
        "s(0):11",
        "s(0):12",
    ]


def test_unseen_levels_and_missing_values():
    d = _make_data(n=90)
    X_fit = _obj_matrix(d["x"], d["g"])

    # Factor-by unseen level -> 0 contribution, missing -> NaN / omitted
    m_by = GAMCore("s(0, by=1, k=6, bs='cr')").fit(X_fit, d["yg"])
    X_new = np.array([[0.3, "unseen"], [0.5, "a"], [0.5, np.nan], [np.nan, "a"]], dtype=object)
    t_pred = m_by.predict(X_new, type="terms")
    assert np.allclose(t_pred[0], 0.0)
    assert np.all(np.isnan(t_pred[2]))
    assert np.all(np.isnan(t_pred[3]))
    # na_action="omit" drops rows 2 and 3
    p_omit = m_by.predict(X_new, na_action="omit")
    assert p_omit.shape == (2,)
    assert np.isclose(p_omit[0], m_by.intercept_)

    # bs='fs' unseen level -> 0 contribution, missing -> NaN / omitted
    m_fs = GAMCore("s(0, 1, bs='fs', k=6, xt='cr')").fit(X_fit, d["yg_fs"])
    t_fs = m_fs.predict(X_new, type="terms")
    assert t_fs[0, 0] == 0.0
    assert np.isnan(t_fs[2, 0])
    assert np.isnan(t_fs[3, 0])
    p_fs_omit = m_fs.predict(X_new, na_action="omit")
    assert p_fs_omit.shape == (2,)
    assert np.isclose(p_fs_omit[0], m_fs.intercept_)


def test_lifecycle_methods_factor_by_and_fs():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = _make_data(n=120)
    X_by = _obj_matrix(d["x"], d["g"])
    m_by = GAMCore("f(1) + s(0, by=1, k=6, bs='cr')").fit(X_by, d["yg"])

    # Prediction types, exclude, terms, lpmatrix
    lp = m_by.predict(X_by, type="lpmatrix")
    assert lp.shape == (120, len(m_by.coef_))
    p_resp = m_by.predict(X_by, type="response")
    p_link = m_by.predict(X_by, type="link")
    assert np.allclose(p_resp, p_link)
    p_excl = m_by.predict(X_by, exclude="s(0):1b")
    t_all = m_by.predict(X_by, type="terms")
    assert np.allclose(p_excl, p_resp - t_all[:, list(t_all.names).index("s(0):1b")])
    t_sub = m_by.predict(X_by, type="terms", terms=["s(0):1a"])
    assert list(t_sub.names) == ["s(0):1a"]

    # summary, anova, concurvity, partial_dependence, plot_decomposition
    assert "s(0):1a" in m_by.summary()
    m_fs = GAMCore("s(0, 1, bs='fs', k=6, xt='cr')").fit(X_by, d["yg_fs"])
    assert "s(0,1)" in m_fs.summary()
    m_fs_same = GAMCore("s(0, 1, bs='fs', k=6, xt='cr')").fit(X_by, d["yg"])
    an = m_by.anova(m_fs_same)
    assert an is not None
    conc = m_by.concurvity(full=True)
    assert conc.shape[0] == 3
    conc_pair = m_by.concurvity(full=False)
    assert "worst" in conc_pair
    pd_by = m_by.partial_dependence(1, X_by[:10])
    assert pd_by.shape == (10,)
    pd_fs = m_fs.partial_dependence(0, X_by[:10])
    assert pd_fs.shape == (10,)

    fig1, _ = m_by.plot_decomposition(X_by, d["yg"], n_grid=30)
    plt.close(fig1)
    fig2, _ = m_fs.plot_decomposition(X_by, d["yg_fs"], n_grid=30)
    plt.close(fig2)

    # gridsearch (unfitted and already fitted)
    gs_by = GAMCore("f(1) + s(0, by=1, bs='cr')").gridsearch(X_by, d["yg"], k=[5, 7])
    assert gs_by.is_fitted and gs_by.n_terms == 4
    gs_by.gridsearch(X_by, d["yg"], k=[6, 8])
    assert gs_by.is_fitted and gs_by.n_terms == 4

    gs_fs = GAMCore("s(0, 1, bs='fs', xt='cr')").gridsearch(X_by, d["yg_fs"], k=[5, 7])
    assert gs_fs.is_fitted and gs_fs.n_terms == 1

    # set_params / clone
    m_clone = copy.deepcopy(m_by)
    assert np.allclose(m_clone.predict(X_by), m_by.predict(X_by))
    m_by.set_params(gamma=1.4)
    assert not m_by.is_fitted

    # Refit on data with different number of factor levels (2 instead of 3)
    mask2 = d["g"] != "c"
    m_by.fit(X_by[mask2], d["yg"][mask2])
    assert m_by.n_terms == 3

    # Failed fit rollback preserves previous fitted state
    prev_coef = m_by.coef_.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            m_by.fit(X_by[mask2], np.full(int(np.sum(mask2)), np.nan))
    assert np.allclose(m_by.coef_, prev_coef)


@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_dataframe_categorical_int_autodetect():
    d = _make_data(n=90)
    df = pd.DataFrame({
        "x": d["x"],
        "g": pd.Categorical(d["g_int"]),
    })
    m = GAMCore("f(g) + s(x, by=g, k=6, bs='cr')").fit(df, d["yg"])
    assert [m._term_label(t) for t in m._terms] == ["f(g)", "s(x):g0", "s(x):g1", "s(x):g2"]
    assert m.predict(df).shape == (90,)
    m_fs = GAMCore("s(x, g, bs='fs', k=6, xt='cr')").fit(df, d["yg_fs"])
    assert m_fs._term_label(m_fs._terms[0]) == "s(x,g)"
    assert m_fs.predict(df).shape == (90,)


# ---------------------------------------------------------------------------
# R mgcv 1.9.4 parity tests — Factor-by smooths
# ---------------------------------------------------------------------------


@requires_r
@pytest.mark.parametrize("method,scale", [
    ("REML", None),
    ("ML", None),
    ("P-REML", None),
    ("P-ML", None),
    ("GCV.Cp", None),
    ("GCV.Cp", 0.05),
])
def test_factor_by_s_cr_methods_vs_r(method: str, scale: float | None):
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])
    m = GAMCore("f(1) + s(0, by=1, bs='cr', k=7)", method=method, scale=scale).fit(X, d["yg"])
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ g + s(x, by=g, bs='cr', k=7), data=df, method='{method}'"
        + (f", scale={scale}" if scale is not None else "")
        + ")\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        f"by_s_cr_{method}_s{scale}",
        m,
        X,
        r_code,
        {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        check_sp_vcov=(method in ("REML", "ML") and scale is None),
    )


@requires_r
def test_factor_by_s_tp_and_int_f_vs_r():
    d = _make_data()
    X_str = _obj_matrix(d["x"], d["g"])
    m_tp = GAMCore("f(1) + s(0, by=1, bs='tp', k=7)", method="REML").fit(X_str, d["yg"])
    r_tp = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, by=g, bs='tp', k=7), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "by_s_tp_REML",
        m_tp,
        X_str,
        r_tp,
        {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        fit_tol=5e-3,
        score_tol=5e-2,
        edf_tol=5e-2,
        scale_tol=5e-3,
        sp_rtol=0.1,
        vp_rtol=5e-2,
        stat_tol=5e-2,
        pval_tol=5e-2,
        ll_tol=5e-2,
    )

    # Integer-coded factor via by=f(1)
    X_int = np.column_stack([d["x"], d["g_int"]])
    m_int = GAMCore("f(1) + s(0, by=f(1), bs='cr', k=7)", method="REML").fit(X_int, d["yg"])
    r_int = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, by=g, bs='cr', k=7), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "by_s_int_f_REML",
        m_int,
        X_int,
        r_int,
        {"y": d["yg"], "x": d["x"], "g": d["g_int"].tolist()},
        check_terms=False,  # term label is s(0):10 vs s(x):g0
    )


@requires_r
def test_factor_by_te_ti_and_shared_vs_r():
    d = _make_data()
    X = _obj_matrix(d["x"], d["x2"], d["g"])

    m_te = GAMCore("f(2) + te(0, 1, by=2, bs='cr', k=5)", method="REML").fit(X, d["yg_te"])
    r_te = (
        "df <- data.frame(y=payload$y, x=payload$x, x2=payload$x2, g=factor(payload$g))\n"
        "m <- gam(y ~ g + te(x, x2, by=g, bs='cr', k=5), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "by_te_cr_REML",
        m_te,
        X,
        r_te,
        {"y": d["yg_te"], "x": d["x"], "x2": d["x2"], "g": d["g"].tolist()},
        check_terms=False,
        sp_rtol=5e-2,
    )

    m_ti = GAMCore(
        "f(2) + s(0, bs='cr', k=6) + s(1, bs='cr', k=6) + ti(0, 1, by=2, bs='cr', k=5)",
        method="REML",
    ).fit(X, d["yg_te"])
    r_ti = (
        "df <- data.frame(y=payload$y, x=payload$x, x2=payload$x2, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, bs='cr', k=6) + s(x2, bs='cr', k=6) + ti(x, x2, by=g, bs='cr', k=5), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "by_ti_cr_REML",
        m_ti,
        X,
        r_ti,
        {"y": d["yg_te"], "x": d["x"], "x2": d["x2"], "g": d["g"].tolist()},
        check_terms=False,
        sp_rtol=5e-2,
        edf_tol=5e-4,
        ll_tol=5e-4,
    )

    # Shared smooth + factor-by smooth (rank-deficient: s(x) == sum_l s(x):g_l).
    # Identifiable quantities (fitted, edf, edf2, scale, SE, interior sp) match mgcv;
    # per-term rank-deficient F/p split and REML score depend on QR pivoting vs min-norm SVD.
    X2 = _obj_matrix(d["x"], d["g"])
    m_sh = GAMCore("f(1) + s(0, bs='cr', k=6) + s(0, by=1, bs='cr', k=6)", method="REML").fit(
        X2, d["yg"]
    )
    r_sh = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, bs='cr', k=6) + s(x, by=g, bs='cr', k=6), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "by_shared_plus_level_REML",
        m_sh,
        X2,
        r_sh,
        {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
        check_summary=False,
        check_aic=False,
        score_tol=1.0,
        edf2_tol=0.02,
        sp_rtol=5e-2,
    )


@requires_r
@pytest.mark.parametrize("case", [
    "select",
    "no_intercept",
    "fixed_sp",
    "fx",
    "weights",
    "zero_weights",
    "offset",
    "rare_level",
])
def test_factor_by_edge_cases_vs_r(case: str):
    d = _make_data()
    g_col = d["g_rare"] if case == "rare_level" else d["g"]
    X = _obj_matrix(d["x"], g_col)
    weights = d["w"] if case == "weights" else (d["w0"] if case == "zero_weights" else None)
    offset = d["off"] if case == "offset" else None
    select = case == "select"
    fit_intercept = case != "no_intercept"
    if case == "fixed_sp":
        formula = "f(1) + s(0, by=1, bs='cr', k=6, sp=[0.1, 1.0, 10.0])"
        r_smooth = "s(x, by=g, bs='cr', k=6)"
    elif case == "fx":
        formula = "f(1) + s(0, by=1, bs='cr', k=6, fx=True)"
        r_smooth = "s(x, by=g, bs='cr', k=6, fx=TRUE)"
    else:
        formula = "f(1) + s(0, by=1, bs='cr', k=6)"
        r_smooth = "s(x, by=g, bs='cr', k=6)"

    m = GAMCore(formula, method="REML", select=select, fit_intercept=fit_intercept).fit(
        X, d["yg"], weights=weights, offset=offset
    )
    r_extra = []
    if case == "fixed_sp":
        r_extra.append("sp=c(0.1, 1.0, 10.0)")
    if select:
        r_extra.append("select=TRUE")
    if weights is not None:
        r_extra.append("weights=payload$w")
    if offset is not None:
        r_extra.append("offset=payload$off")
    int_str = "" if fit_intercept else "-1 + "
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ {int_str}g + {r_smooth}, data=df, method='REML'"
        + (", " + ", ".join(r_extra) if r_extra else "")
        + ")\n"
        + _R_EXTRACT
    )
    payload: dict[str, Any] = {"y": d["yg"], "x": d["x"], "g": g_col.tolist()}
    if weights is not None:
        payload["w"] = weights
    if offset is not None:
        payload["off"] = offset
    _compare_vs_r(
        f"by_edge_{case}",
        m,
        X,
        r_code,
        payload,
        check_terms=False,
        check_sp=(case not in ("fixed_sp", "fx")),
        check_aic=(case != "zero_weights"),
        sp_rtol=5e-2,
        edf_tol=5e-4 if case == "rare_level" else 1e-4,
        edf2_tol=2.5e-3 if case == "select" else None,
        pval_tol=2e-2 if case == "select" else 1e-3,
        ll_tol=5e-4 if case == "rare_level" else 1e-4,
        aic_tol=5e-3 if case == "select" else None,
        offset=offset,
    )


@requires_r
@pytest.mark.parametrize("family,y_key,r_fam", [
    ("binomial", "yb_by", "binomial()"),
    ("poisson", "yp_by", "poisson()"),
    ("gamma", "ygam_by", "Gamma(link='log')"),
    ("inverse_gaussian", "yig_by", "inverse.gaussian(link='log')"),
    ("quasibinomial", "yb_by", "quasibinomial()"),
    ("quasipoisson", "yp_by", "quasipoisson()"),
])
def test_factor_by_families_vs_r(family: str, y_key: str, r_fam: str):
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])
    method = "P-REML" if family in ("gamma", "inverse_gaussian", "quasibinomial", "quasipoisson") else "REML"
    link = "log" if family in ("gamma", "inverse_gaussian") else None
    m = GAMCore("f(1) + s(0, by=1, bs='cr', k=6)", method=method, family=family, link=link).fit(
        X, d[y_key]
    )
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ g + s(x, by=g, bs='cr', k=6), data=df, family={r_fam}, method='{method}')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        f"by_fam_{family}",
        m,
        X,
        r_code,
        {"y": d[y_key], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
        fit_tol=5e-4,
        score_tol=5e-4,
        edf_tol=5e-3,
        scale_tol=5e-3,
        sp_rtol=5e-2,
        vp_rtol=2e-2,
        stat_tol=2e-2,
        pval_tol=2e-2 if family == "quasibinomial" else 1e-2,
        ll_tol=2e-3 if family == "binomial" else (1e-3 if family == "gamma" else 1e-4),
        check_aic=(family not in ("quasibinomial", "quasipoisson")),
    )


# ---------------------------------------------------------------------------
# R mgcv 1.9.4 parity tests — Random factor-smooth interactions (bs="fs")
# ---------------------------------------------------------------------------


@requires_r
@pytest.mark.parametrize("method,scale", [
    ("REML", None),
    ("ML", None),
    ("P-REML", None),
    ("P-ML", None),
    ("GCV.Cp", None),
    ("GCV.Cp", 0.05),
])
def test_fs_cr_methods_vs_r(method: str, scale: float | None):
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])
    m = GAMCore("s(0, 1, bs='fs', k=7, xt='cr')", method=method, scale=scale).fit(X, d["yg_fs"])
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ s(x, g, bs='fs', k=7, xt='cr'), data=df, method='{method}'"
        + (f", scale={scale}" if scale is not None else "")
        + ")\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        f"fs_cr_{method}_s{scale}",
        m,
        X,
        r_code,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=True,
        check_coef=False,
        check_sp_vcov=(method in ("REML", "ML") and scale is None),
    )


@requires_r
@pytest.mark.parametrize("xt,loose", [
    ("cr", False),
    ("ps", False),
    ("cc", False),
    ("tp", True),
])
def test_fs_marginal_bases_vs_r(xt: str, loose: bool):
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])
    m = GAMCore(f"s(0, 1, bs='fs', k=7, xt='{xt}')", method="REML").fit(X, d["yg_fs"])
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ s(x, g, bs='fs', k=7, xt='{xt}'), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        f"fs_xt_{xt}",
        m,
        X,
        r_code,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
        fit_tol=1e-2 if loose else 1e-4,
        score_tol=0.15 if loose else 1e-4,
        edf_tol=1e-2 if loose else 1e-4,
        scale_tol=1e-2 if loose else 1e-4,
        sp_rtol=0.15 if loose else 2e-2,
        vp_rtol=5e-2 if loose else 5e-3,
        stat_tol=5e-2 if loose else 1e-3,
        pval_tol=5e-2 if loose else 1e-3,
        ll_tol=0.15 if loose else 1e-4,
        edf2_tol=0.03 if xt == "ps" else None,
        aic_tol=0.06 if xt == "ps" else None,
    )


@requires_r
def test_fs_reversed_args_and_combined_re_vs_r():
    d = _make_data()
    X_rev = _obj_matrix(d["g"], d["x"])
    m_rev = GAMCore("s(0, 1, bs='fs', k=7, xt='cr')", method="REML").fit(X_rev, d["yg_fs"])
    r_rev = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ s(g, x, bs='fs', k=7, xt='cr'), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "fs_reversed_args",
        m_rev,
        X_rev,
        r_rev,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
    )

    # Combined s(x) + s(x, g, bs='fs') + s(g2, bs='re')
    X_comb = _obj_matrix(d["x"], d["g"], d["g2"])
    m_comb = GAMCore(
        "s(0, bs='cr', k=6) + s(0, 1, bs='fs', k=6, xt='cr') + s(2, bs='re')",
        method="REML",
    ).fit(X_comb, d["yg_fs_g2"])
    r_comb = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g), g2=factor(payload$g2))\n"
        "m <- gam(y ~ s(x, bs='cr', k=6) + s(x, g, bs='fs', k=6, xt='cr') + s(g2, bs='re'), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "fs_combined_s_re",
        m_comb,
        X_comb,
        r_comb,
        {"y": d["yg_fs_g2"], "x": d["x"], "g": d["g"].tolist(), "g2": d["g2"].tolist()},
        check_terms=False,
        sp_rtol=5e-2,
        stat_tol=5e-3,
        pval_tol=5e-3,
    )


@requires_r
@pytest.mark.parametrize("case", [
    "select",
    "no_intercept",
    "fixed_sp",
    "weights",
    "zero_weights",
    "offset",
    "rare_level",
    "int_factor",
])
def test_fs_edge_cases_vs_r(case: str):
    d = _make_data()
    if case == "int_factor":
        X = np.column_stack([d["x"], d["g_int"]])
        formula = "s(0, f(1), bs='fs', k=6, xt='cr')"
        g_payload = d["g_int"].tolist()
    else:
        g_col = d["g_rare"] if case == "rare_level" else d["g"]
        X = _obj_matrix(d["x"], g_col)
        formula = (
            "s(0, 1, bs='fs', k=6, xt='cr', sp=[0.1, 0.5, 2.0])"
            if case == "fixed_sp"
            else "s(0, 1, bs='fs', k=6, xt='cr')"
        )
        g_payload = g_col.tolist()

    weights = d["w"] if case == "weights" else (d["w0"] if case == "zero_weights" else None)
    offset = d["off"] if case == "offset" else None
    select = case == "select"
    fit_intercept = case != "no_intercept"

    m = GAMCore(formula, method="REML", select=select, fit_intercept=fit_intercept).fit(
        X, d["yg_fs"], weights=weights, offset=offset
    )
    r_smooth = (
        "s(x, g, bs='fs', k=6, xt='cr', sp=c(0.1, 0.5, 2.0))"
        if case == "fixed_sp"
        else "s(x, g, bs='fs', k=6, xt='cr')"
    )
    r_extra = []
    if select:
        r_extra.append("select=TRUE")
    if weights is not None:
        r_extra.append("weights=payload$w")
    if offset is not None:
        r_extra.append("offset=payload$off")
    int_str = "" if fit_intercept else "-1 + "
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ {int_str}{r_smooth}, data=df, method='REML'"
        + (", " + ", ".join(r_extra) if r_extra else "")
        + ")\n"
        + _R_EXTRACT
    )
    payload: dict[str, Any] = {"y": d["yg_fs"], "x": d["x"], "g": g_payload}
    if weights is not None:
        payload["w"] = weights
    if offset is not None:
        payload["off"] = offset
    _compare_vs_r(
        f"fs_edge_{case}",
        m,
        X,
        r_code,
        payload,
        check_terms=False,
        check_sp=(case != "fixed_sp"),
        check_aic=(case != "zero_weights"),
        sp_rtol=5e-2,
        offset=offset,
    )


@requires_r
@pytest.mark.parametrize("family,y_key,r_fam", [
    ("binomial", "yb", "binomial()"),
    ("poisson", "yp", "poisson()"),
    ("gamma", "ygam", "Gamma(link='log')"),
    ("inverse_gaussian", "yig", "inverse.gaussian(link='log')"),
    ("quasibinomial", "yb", "quasibinomial()"),
    ("quasipoisson", "yp", "quasipoisson()"),
])
def test_fs_families_vs_r(family: str, y_key: str, r_fam: str):
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])
    method = "P-REML" if family in ("gamma", "inverse_gaussian", "quasibinomial", "quasipoisson") else "REML"
    link = "log" if family in ("gamma", "inverse_gaussian") else None
    m = GAMCore("s(0, 1, bs='fs', k=6, xt='cr')", method=method, family=family, link=link).fit(
        X, d[y_key]
    )
    r_code = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ s(x, g, bs='fs', k=6, xt='cr'), data=df, family={r_fam}, method='{method}')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        f"fs_fam_{family}",
        m,
        X,
        r_code,
        {"y": d[y_key], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
        fit_tol=5e-4,
        score_tol=5e-4,
        edf_tol=5e-3,
        scale_tol=5e-3,
        sp_rtol=5e-2,
        vp_rtol=2e-2,
        stat_tol=2e-2,
        pval_tol=2e-2 if family == "quasibinomial" else 1e-2,
        ll_tol=2e-3 if family == "binomial" else (1e-3 if family == "gamma" else 1e-4),
        check_aic=(family not in ("quasibinomial", "quasipoisson")),
    )


@requires_r
@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_named_dataframe_factor_by_and_fs_vs_r():
    d = _make_data()
    df = pd.DataFrame({"x": d["x"], "grp": d["g"]})
    m_by = GAMCore("f(grp) + s(x, by=grp, bs='cr', k=7)", method="REML").fit(df, d["yg"])
    r_by = (
        "df <- data.frame(y=payload$y, x=payload$x, grp=factor(payload$grp))\n"
        "m <- gam(y ~ grp + s(x, by=grp, bs='cr', k=7), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "df_named_by",
        m_by,
        df,
        r_by,
        {"y": d["yg"], "x": d["x"], "grp": d["g"].tolist()},
        check_terms=True,
        check_smooth_names=True,
    )

    m_fs = GAMCore("s(x, grp, bs='fs', k=7, xt='cr')", method="REML").fit(df, d["yg_fs"])
    r_fs = (
        "df <- data.frame(y=payload$y, x=payload$x, grp=factor(payload$grp))\n"
        "m <- gam(y ~ s(x, grp, bs='fs', k=7, xt='cr'), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "df_named_fs",
        m_fs,
        df,
        r_fs,
        {"y": d["yg_fs"], "x": d["x"], "grp": d["g"].tolist()},
        check_terms=True,
        check_smooth_names=True,
        check_coef=False,
    )


# ---------------------------------------------------------------------------
# Ponytail review fix parity tests vs R mgcv 1.9.4
# ---------------------------------------------------------------------------


@requires_r
def test_review_gridsearch_refit_preserves_winning_k_vs_r():
    d = _make_data()
    X_by = _obj_matrix(d["x"], d["g"])

    m_by = GAMCore("f(1) + s(0, by=1, bs='cr')", method="REML").gridsearch(
        X_by, d["yg"], k=[5, 11]
    )
    k_win_by = m_by._terms[1].k
    assert k_win_by in (5, 11)
    m_by.fit(X_by, d["yg"])
    assert m_by._terms[1].k == k_win_by
    r_by = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        f"m <- gam(y ~ g + s(x, by=g, bs='cr', k={k_win_by}), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_gridsearch_refit_by",
        m_by,
        X_by,
        r_by,
        {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
    )

    # Plain smooth without factor-by also preserves winning k after refit
    m_plain = GAMCore("s(0, bs='cr')", method="REML").gridsearch(
        d["x"], d["yg_fs"], k=[5, 11]
    )
    k_win_plain = m_plain._terms[0].k
    assert k_win_plain in (5, 11)
    m_plain.fit(d["x"], d["yg_fs"])
    assert m_plain._terms[0].k == k_win_plain
    r_plain = (
        "df <- data.frame(y=payload$y, x=payload$x)\n"
        f"m <- gam(y ~ s(x, bs='cr', k={k_win_plain}), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_gridsearch_refit_plain",
        m_plain,
        d["x"].reshape(-1, 1),
        r_plain,
        {"y": d["yg_fs"], "x": d["x"]},
        check_terms=True,
    )


@requires_r
def test_review_check_fs_and_factor_by_vs_r():
    d = _make_data()
    X_obj = _obj_matrix(d["x"], d["g"])
    X_int = np.column_stack([d["x"], d["g_int"]])
    rng_te = np.random.default_rng(42)
    x1_u = rng_te.uniform(0.0, 1.0, d["n"])
    x2_u = rng_te.uniform(0.0, 1.0, d["n"])
    y_te_u = (
        np.sin(2.0 * np.pi * x1_u)
        + 0.5 * np.cos(2.0 * np.pi * x2_u) * np.where(d["g"] == "b", 1.0, -0.5)
        + rng_te.normal(0.0, 0.2, d["n"])
    )
    # Generic 2D points avoid R mgcv:::nearest lattice tie-breaking quirk.
    X_te = _obj_matrix(x1_u, x2_u, d["g"])

    cases = [
        (
            "review_check_fs_str",
            GAMCore("s(0, 1, bs='fs', k=6, xt='cr')", method="REML").fit(X_obj, d["yg_fs"]),
            X_obj,
            d["yg_fs"],
            "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
            "m <- gam(y ~ s(x, g, bs='fs', k=6, xt='cr'), data=df, method='REML')\n",
            {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        ),
        (
            "review_check_fs_int",
            GAMCore("s(0, f(1), bs='fs', k=6, xt='cr')", method="REML").fit(X_int, d["yg_fs"]),
            X_int,
            d["yg_fs"],
            "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
            "m <- gam(y ~ s(x, g, bs='fs', k=6, xt='cr'), data=df, method='REML')\n",
            {"y": d["yg_fs"], "x": d["x"], "g": d["g_int"].tolist()},
        ),
        (
            "review_check_by_s",
            GAMCore("f(1) + s(0, by=1, bs='cr', k=6)", method="REML").fit(X_obj, d["yg"]),
            X_obj,
            d["yg"],
            "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
            "m <- gam(y ~ g + s(x, by=g, bs='cr', k=6), data=df, method='REML')\n",
            {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        ),
        (
            "review_check_by_te",
            GAMCore("f(2) + te(0, 1, by=2, bs='cr', k=4)", method="REML").fit(X_te, y_te_u),
            X_te,
            y_te_u,
            "df <- data.frame(y=payload$y, x=payload$x, x2=payload$x2, g=factor(payload$g))\n"
            "m <- gam(y ~ g + te(x, x2, by=g, bs='cr', k=4), data=df, method='REML')\n",
            {"y": y_te_u, "x": x1_u, "x2": x2_u, "g": d["g"].tolist()},
        ),
    ]

    for name, mdl, X_c, y_c, r_head, payload in cases:
        py_rows = mdl.check(X_c, y_c, n_rep=600, seed=0)["terms"]
        r_res = run_r(
            r_head
            + "set.seed(0); kc <- k.check(m, n.rep=600)\n"
            + "cat(toJSON(list(kc=unname(as.matrix(kc))), auto_unbox=TRUE, digits=12))",
            payload,
        )
        r_tab = np.atleast_2d(np.asarray(r_res["kc"], dtype=float))
        assert len(py_rows) == r_tab.shape[0]
        kidx_err = 0.0
        edf_err = 0.0
        for i, row in enumerate(py_rows):
            assert row["k_prime"] == int(r_tab[i, 0])
            edf_err = max(edf_err, abs(float(row["edf"]) - float(r_tab[i, 1])))
            assert np.isfinite(row["k_index"]) and np.isfinite(row["p_value"])
            kidx_err = max(kidx_err, abs(float(row["k_index"]) - float(r_tab[i, 2])))
        assert edf_err < 1e-4, f"{name}: edf_err={edf_err:.3e}"
        assert kidx_err < 1e-4, f"{name}: kidx_err={kidx_err:.3e}"
        print(f"[PARITY {name}] edf={edf_err:.2e} k_index={kidx_err:.2e}")


@requires_r
def test_review_select_sp_2lev_3lev_and_nested_vs_r():
    d = _make_data()
    mask2 = d["g_int"] < 2
    X2 = _obj_matrix(d["x"][mask2], d["g"][mask2])
    y2 = d["yg"][mask2]
    X3 = _obj_matrix(d["x"], d["g"])

    m_2lev = GAMCore(
        "f(1) + s(0, by=1, bs='cr', k=6, sp=[0.1, 0.2])",
        method="REML",
        select=True,
    ).fit(X2, y2)
    r_2lev = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, by=g, bs='cr', k=6), data=df, method='REML', select=TRUE, sp=c(0.1, 0.2, 0.1, 0.2))\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_select_sp_2lev",
        m_2lev,
        X2,
        r_2lev,
        {"y": y2, "x": d["x"][mask2], "g": d["g"][mask2].tolist()},
        check_terms=False,
        check_sp=False,
    )

    m_3lev = GAMCore(
        "f(1) + s(0, by=1, bs='cr', k=6, sp=[0.1, 0.2])",
        method="REML",
        select=True,
    ).fit(X3, d["yg"])
    r_3lev = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, by=g, bs='cr', k=6), data=df, method='REML', select=TRUE, sp=c(0.1, 0.2, 0.1, 0.2, 0.1, 0.2))\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_select_sp_3lev",
        m_3lev,
        X3,
        r_3lev,
        {"y": d["yg"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=False,
        check_sp=False,
    )

    m_nested = GAMCore(
        "f(1) + s(0, by=1, bs='cr', k=6, sp=[(0.1, 0.5), (0.2, 1.0)])",
        method="REML",
        select=True,
    ).fit(X2, y2)
    r_nested = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ g + s(x, by=g, bs='cr', k=6), data=df, method='REML', select=TRUE, sp=c(0.1, 0.5, 0.2, 1.0))\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_select_sp_nested_2lev",
        m_nested,
        X2,
        r_nested,
        {"y": y2, "x": d["x"][mask2], "g": d["g"][mask2].tolist()},
        check_terms=False,
        check_sp=False,
    )


@requires_r
def test_review_uppercase_fs_and_spline_order_vs_r():
    d = _make_data()
    X = _obj_matrix(d["x"], d["g"])

    m_upper = GAMCore("s(0, 1, bs='FS', k=6, xt='CR')", method="REML").fit(X, d["yg_fs"])
    r_upper = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ s(x, g, bs='fs', k=6, xt='cr'), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_uppercase_fs",
        m_upper,
        X,
        r_upper,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=True,
    )

    m_ps = GAMCore("s(0, 1, bs='fs', k=6, xt='ps')", spline_order=2, method="REML").fit(
        X, d["yg_fs"]
    )
    r_ps = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ s(x, g, bs='fs', k=6, xt='ps', m=c(1, 2)), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_fs_spline_order_ps",
        m_ps,
        X,
        r_ps,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=True,
        edf2_tol=0.03,
        aic_tol=0.06,
    )

    m_bs = GAMCore("s(0, 1, bs='fs', k=6, xt='bs')", spline_order=2, method="REML").fit(
        X, d["yg_fs"]
    )
    r_bs = (
        "df <- data.frame(y=payload$y, x=payload$x, g=factor(payload$g))\n"
        "m <- gam(y ~ s(x, g, bs='fs', k=6, xt='bs', m=c(2, 2)), data=df, method='REML')\n"
        + _R_EXTRACT
    )
    _compare_vs_r(
        "review_fs_spline_order_bs",
        m_bs,
        X,
        r_bs,
        {"y": d["yg_fs"], "x": d["x"], "g": d["g"].tolist()},
        check_terms=True,
        edf2_tol=0.03,
        aic_tol=0.06,
    )
