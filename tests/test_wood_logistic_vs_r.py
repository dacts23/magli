"""Differential parity tests for fixed-sp Wood logistic GAMs against R mgcv."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family
from magli.wood import GAMCore, LogisticGAM
from magli.wood._criteria import _setup_penalties
from magli.wood._pirls import _eval_wood_family_criterion, fit_wood_family_engine


@pytest.fixture(scope="module")
def r_fixed_sp_suite():
    if RSCRIPT_PATH is None:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(123)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    eta = 1.6 * np.sin(2.0 * np.pi * x) - 0.3
    y = rng.binomial(1, expit(eta)).astype(float)

    weights = rng.uniform(0.5, 2.5, n)
    weights[7] = 0.0
    weights[42] = 0.0
    offset = 0.4 * (x - 0.5)

    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    x3 = rng.normal(0.0, 1.0, n)
    eta_multi = (
        1.2 * np.sin(2.0 * np.pi * x0)
        + 1.0 * (x1 - 0.5) * (x2 - 0.5)
        - 0.7 * x3
        + 0.2
    )
    y_multi = rng.binomial(1, expit(eta_multi)).astype(float)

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
      y_multi = as.numeric(payload$y_multi)
    )
    ctrl <- list(epsilon = 1e-12, maxit = 200)

    m1 <- gam(y ~ s(x, bs="cr", k=10, sp=0.6), data=df, family=binomial(), method="REML", control=ctrl)
    sm1 <- summary(m1)

    m_wo <- gam(
      y ~ s(x, bs="cr", k=10, sp=0.6) + offset(off),
      data=df, weights=w, family=binomial(), method="REML", control=ctrl
    )

    m_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8, sp=0.5) + te(x1, x2, bs="cr", k=4, sp=c(0.8, 1.2)) + x3,
      data=df, family=binomial(), method="REML", control=ctrl
    )

    cat(toJSON(list(
      single = list(
        coef = as.numeric(coef(m1)),
        fitted = as.numeric(fitted(m1)),
        deviance = as.numeric(deviance(m1)),
        edf = as.numeric(sum(m1$edf)),
        scale = as.numeric(m1$sig2),
        Vp = unname(m1$Vp),
        Ve = unname(m1$Ve),
        se = as.numeric(sm1$se),
        p_table = unname(sm1$p.table),
        s_table = unname(sm1$s.table),
        coef_names = names(coef(m1))
      ),
      wo = list(
        coef = as.numeric(coef(m_wo)),
        fitted = as.numeric(fitted(m_wo)),
        deviance = as.numeric(deviance(m_wo)),
        edf = as.numeric(sum(m_wo$edf))
      ),
      multi = list(
        coef = as.numeric(coef(m_multi)),
        fitted = as.numeric(fitted(m_multi)),
        deviance = as.numeric(deviance(m_multi)),
        coef_names = names(coef(m_multi))
      )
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
            "y_multi": y_multi,
        },
    )
    return {
        "x": x,
        "y": y,
        "w": weights,
        "off": offset,
        "X_multi": np.column_stack([x0, x1, x2, x3]),
        "y_multi": y_multi,
        "r": r,
    }


def _to_mgcv_order(model) -> np.ndarray:
    """Index array mapping magli's [smooths..., param..., intercept] to mgcv order."""
    param_idx: list[int] = []
    smooth_idx: list[int] = []
    if model.fit_intercept:
        param_idx.append(len(model.coef_) - 1)
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        tname = type(term).__name__
        if "SplineTerm" in tname or "TensorTerm" in tname:
            smooth_idx.extend(range(s0, s1))
        else:
            param_idx.extend(range(s0, s1))
    return np.asarray(param_idx + smooth_idx, dtype=int)


def test_fixed_sp_coef_fitted_deviance_match_mgcv(r_fixed_sp_suite):
    x, y = r_fixed_sp_suite["x"], r_fixed_sp_suite["y"]
    r = r_fixed_sp_suite["r"]["single"]
    m = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(x, y)
    perm = _to_mgcv_order(m)

    assert np.allclose(m.coef_[perm], r["coef"], rtol=1e-8, atol=1e-10)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-8, atol=1e-10)
    assert np.isclose(m.deviance(), r["deviance"], rtol=1e-8, atol=1e-10)
    assert np.isclose(m.edf_, r["edf"], rtol=1e-8, atol=1e-10)
    assert m.scale_ == 1.0
    assert m.statistics_["scale_estimated"] is False


def test_fixed_sp_vp_ve_se_match_mgcv(r_fixed_sp_suite):
    x, y = r_fixed_sp_suite["x"], r_fixed_sp_suite["y"]
    r = r_fixed_sp_suite["r"]["single"]
    m = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(x, y)
    perm = _to_mgcv_order(m)

    assert np.allclose(m.vcov()[np.ix_(perm, perm)], r["Vp"], rtol=1e-7, atol=1e-9)
    assert np.allclose(
        m.statistics_["Ve"][np.ix_(perm, perm)], r["Ve"], rtol=1e-7, atol=1e-9
    )
    assert np.allclose(m.statistics_["se"][perm], r["se"], rtol=1e-7, atol=1e-9)


def test_fixed_sp_summary_z_pvalues_match_mgcv(r_fixed_sp_suite):
    x, y = r_fixed_sp_suite["x"], r_fixed_sp_suite["y"]
    r = r_fixed_sp_suite["r"]["single"]
    m = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(x, y)
    summ = m.summary_dict()

    p_r = np.asarray(r["p_table"], dtype=float).ravel()
    p_row = summ["p_table"][0]
    assert np.isclose(p_row["estimate"], p_r[0], rtol=1e-6, atol=1e-8)
    assert np.isclose(p_row["se"], p_r[1], rtol=1e-6, atol=1e-8)
    assert np.isclose(p_row["stat"], p_r[2], rtol=1e-6, atol=1e-8)
    assert np.isclose(p_row["p_value"], p_r[3], rtol=1e-6, atol=1e-8)

    s_r = np.asarray(r["s_table"], dtype=float).ravel()
    s_row = summ["s_table"][0]
    assert np.isclose(s_row["edf"], s_r[0], rtol=1e-6, atol=1e-8)
    assert np.isclose(s_row["ref_df"], s_r[1], rtol=1e-6, atol=1e-8)
    assert np.isclose(s_row["chi_sq"], s_r[2], rtol=1e-6, atol=1e-8)
    # mgcv::psum.chisq defaults to tol=2e-5; magli uses exact Imhof quadrature.
    assert np.isclose(s_row["p_value"], s_r[3], rtol=1e-6, atol=2e-5)


def test_fixed_sp_weights_offset_match_mgcv(r_fixed_sp_suite):
    x, y = r_fixed_sp_suite["x"], r_fixed_sp_suite["y"]
    w, off = r_fixed_sp_suite["w"], r_fixed_sp_suite["off"]
    r = r_fixed_sp_suite["r"]["wo"]
    m = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(
        x, y, weights=w, offset=off
    )
    perm = _to_mgcv_order(m)

    assert np.allclose(m.coef_[perm], r["coef"], rtol=1e-8, atol=1e-10)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-8, atol=1e-10)
    assert np.isclose(m.deviance(), r["deviance"], rtol=1e-8, atol=1e-10)
    assert np.isclose(m.edf_, r["edf"], rtol=1e-8, atol=1e-10)


def test_fixed_sp_multiterm_te_match_mgcv(r_fixed_sp_suite):
    X, y = r_fixed_sp_suite["X_multi"], r_fixed_sp_suite["y_multi"]
    r = r_fixed_sp_suite["r"]["multi"]
    m = GAMCore(
        "s(0, bs='cr', k=8, sp=0.5) + te(1, 2, bs='cr', k=4, sp=[0.8, 1.2]) + l(3)",
        family="binomial",
        method="REML",
    ).fit(X, y)
    perm = _to_mgcv_order(m)

    assert np.allclose(m.coef_[perm], r["coef"], rtol=1e-7, atol=1e-9)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-7, atol=1e-9)
    assert np.isclose(m.deviance(), r["deviance"], rtol=1e-7, atol=1e-9)


def test_wood_logistic_separation_warns_finite():
    x = np.linspace(-1.0, 1.0, 60)
    y = (x > 0.0).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = LogisticGAM(k=8, bs="cr", sp=1e-6).fit(x, y)
    assert np.all(np.isfinite(m.coef_))
    assert np.all(np.isfinite(m.fitted()))
    assert np.isfinite(m.deviance())
    warned = any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert m.statistics_["optimizer"]["success"] is False
    assert warned


def test_wood_logistic_constant_response():
    x = np.linspace(0.0, 1.0, 40)
    y = np.ones(40)
    m = LogisticGAM(k=8, bs="cr", sp=1.0).fit(x, y)
    assert np.all(np.isfinite(m.coef_))
    assert np.all(np.isfinite(m.fitted()))
    assert np.isnan(m.statistics_["deviance_explained"])


def test_invalid_y_raises_value_error():
    x = np.linspace(0.0, 1.0, 10)
    X = np.column_stack([np.ones(10), x])
    fam = resolve_family("binomial")
    with pytest.raises(ValueError, match="between 0 and 1"):
        LogisticGAM(k=5, bs="cr", sp=1.0).fit(x, np.linspace(-0.1, 1.1, 10))
    with pytest.raises(ValueError, match="two-column binomial"):
        fit_wood_family_engine(
            X=X,
            y=np.column_stack([np.ones(10), np.zeros(10)]),
            S_list=[],
            family=fam,
        )


@pytest.fixture(scope="module")
def r_free_sp_ubre_suite():
    if RSCRIPT_PATH is None:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(456)
    n = 150
    x = np.linspace(0.0, 1.0, n)
    eta = 1.8 * np.sin(2.0 * np.pi * x) - 0.2
    y = rng.binomial(1, expit(eta)).astype(float)

    weights = rng.uniform(0.5, 2.5, n)
    weights[5] = 0.0
    weights[60] = 0.0
    offset = 0.35 * (x - 0.5)

    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    eta_multi = 1.5 * np.sin(2.0 * np.pi * x0) + 1.2 * (x1 - 0.5) ** 2 - 0.6 * x2 + 0.1
    y_multi = rng.binomial(1, expit(eta_multi)).astype(float)

    script = """
    df <- data.frame(
      x = as.numeric(payload$x),
      y = as.numeric(payload$y),
      w = as.numeric(payload$w),
      off = as.numeric(payload$off),
      x0 = as.numeric(payload$x0),
      x1 = as.numeric(payload$x1),
      x2 = as.numeric(payload$x2),
      y_multi = as.numeric(payload$y_multi)
    )
    ctrl <- list(epsilon = 1e-12, maxit = 200)

    m1 <- gam(y ~ s(x, bs="cr", k=10), data=df, family=binomial(), method="GCV.Cp", control=ctrl)
    m_wo <- gam(
      y ~ s(x, bs="cr", k=10) + offset(off),
      data=df, weights=w, family=binomial(), method="GCV.Cp", control=ctrl
    )
    m_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8) + s(x1, bs="cr", k=8) + x2,
      data=df, family=binomial(), method="GCV.Cp", control=ctrl
    )

    cat(toJSON(list(
      single = list(
        sp = as.numeric(m1$sp),
        fitted = as.numeric(fitted(m1)),
        edf = as.numeric(sum(m1$edf)),
        gcv_ubre = as.numeric(m1$gcv.ubre),
        deviance = as.numeric(deviance(m1))
      ),
      wo = list(
        sp = as.numeric(m_wo$sp),
        fitted = as.numeric(fitted(m_wo)),
        edf = as.numeric(sum(m_wo$edf)),
        gcv_ubre = as.numeric(m_wo$gcv.ubre),
        deviance = as.numeric(deviance(m_wo))
      ),
      multi = list(
        sp = as.numeric(m_multi$sp),
        fitted = as.numeric(fitted(m_multi)),
        edf = as.numeric(sum(m_multi$edf)),
        gcv_ubre = as.numeric(m_multi$gcv.ubre),
        deviance = as.numeric(deviance(m_multi))
      )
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
            "y_multi": y_multi,
        },
    )
    return {
        "x": x,
        "y": y,
        "w": weights,
        "off": offset,
        "X_multi": np.column_stack([x0, x1, x2]),
        "y_multi": y_multi,
        "r": r,
    }


def test_ubre_gradient_matches_finite_differences():
    rng = np.random.default_rng(789)
    n = 120
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    eta = 1.6 * np.sin(2.0 * np.pi * x0) + 1.0 * (x1 - 0.5) ** 2 - 0.2
    y = rng.binomial(1, expit(eta)).astype(float)
    w = rng.uniform(0.6, 1.8, n)
    w[10] = 0.0
    off = 0.25 * (x0 - 0.5)
    n_obs = int(np.sum(w > 0.0))

    X_multi = np.column_stack([x0, x1])
    model = GAMCore(
        "s(0, bs='cr', k=8) + s(1, bs='cr', k=8)",
        family="binomial",
        method="GCV.Cp",
        gamma=1.2,
    )
    model._compile(X_multi)
    model._compute_coef_slices()
    X_design = model._build_model_matrix(X_multi)
    p = X_design.shape[1]
    S_list = []
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[s0:s1, s0:s1] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, None, p)
    fam = resolve_family("binomial")

    rho = np.array([-0.5, 1.2], dtype=float)
    _, grad = _eval_wood_family_criterion(
        rho, X_design, y, w, off, n_obs, "GCV.CP", 1.2, pen, fam, compute_grad=True
    )

    h = 1e-4
    fd_grad = np.zeros_like(rho)
    for j in range(len(rho)):
        step = np.zeros_like(rho)
        step[j] = h
        f_plus = _eval_wood_family_criterion(
            rho + step, X_design, y, w, off, n_obs, "GCV.CP", 1.2, pen, fam
        )[0]
        f_minus = _eval_wood_family_criterion(
            rho - step, X_design, y, w, off, n_obs, "GCV.CP", 1.2, pen, fam
        )[0]
        fd_grad[j] = (f_plus - f_minus) / (2.0 * h)

    assert np.allclose(grad, fd_grad, rtol=1e-5, atol=1e-7)


def test_free_sp_ubre_match_mgcv_gcvcp(r_free_sp_ubre_suite):
    x, y = r_free_sp_ubre_suite["x"], r_free_sp_ubre_suite["y"]
    r = r_free_sp_ubre_suite["r"]["single"]
    m = GAMCore("s(0, bs='cr', k=10)", family="binomial", method="GCV.Cp").fit(x, y)

    assert np.allclose(m.statistics_["sp"], [r["sp"]], rtol=1e-2)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m.edf_, r["edf"], atol=1e-3)
    assert np.isclose(m.statistics_["UBRE"], r["gcv_ubre"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m.statistics_["GCV"], r["gcv_ubre"], rtol=1e-4, atol=1e-6)


def test_free_sp_ubre_weights_offset_match_mgcv(r_free_sp_ubre_suite):
    x, y = r_free_sp_ubre_suite["x"], r_free_sp_ubre_suite["y"]
    w, off = r_free_sp_ubre_suite["w"], r_free_sp_ubre_suite["off"]
    r = r_free_sp_ubre_suite["r"]["wo"]
    m = GAMCore("s(0, bs='cr', k=10)", family="binomial", method="GCV.Cp").fit(
        x, y, weights=w, offset=off
    )

    assert np.allclose(m.statistics_["sp"], [r["sp"]], rtol=1e-2)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m.edf_, r["edf"], atol=1e-3)
    assert np.isclose(m.deviance(), r["deviance"], rtol=1e-4, atol=1e-6)
    # mgcv reports gcv.ubre divided by total rows n; magli divides by positive-weight n_obs.
    n_total = len(y)
    n_obs = int(np.sum(w > 0.0))
    expected_ubre = (r["gcv_ubre"] + 1.0) * (n_total / n_obs) - 1.0
    assert np.isclose(m.statistics_["UBRE"], expected_ubre, rtol=1e-4, atol=1e-6)


def test_free_sp_ubre_multiterm_match_mgcv(r_free_sp_ubre_suite):
    X, y = r_free_sp_ubre_suite["X_multi"], r_free_sp_ubre_suite["y_multi"]
    r = r_free_sp_ubre_suite["r"]["multi"]
    m = GAMCore(
        "s(0, bs='cr', k=8) + s(1, bs='cr', k=8) + l(2)",
        family="binomial",
        method="GCV.Cp",
    ).fit(X, y)

    assert np.allclose(m.statistics_["sp"], r["sp"], rtol=1e-2)
    assert np.allclose(m.fitted(), r["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m.edf_, r["edf"], atol=1e-3)
    assert np.isclose(m.statistics_["UBRE"], r["gcv_ubre"], rtol=1e-4, atol=1e-6)


def test_wood_logistic_gridsearch_runs(r_free_sp_ubre_suite):
    x, y = r_free_sp_ubre_suite["x"], r_free_sp_ubre_suite["y"]
    m6 = LogisticGAM(k=6, bs="cr", method="GCV.Cp").fit(x, y)
    m10 = LogisticGAM(k=10, bs="cr", method="GCV.Cp").fit(x, y)
    expected_best = min(m6.statistics_["GCV"], m10.statistics_["GCV"])

    gs = LogisticGAM(bs="cr", method="GCV.Cp").gridsearch(x, y, n_splines=[6, 10])
    assert np.isclose(gs.statistics_["GCV"], expected_best, rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(gs.fitted()))


def test_free_sp_ubre_separation_and_constant_response():
    x = np.linspace(-1.0, 1.0, 60)
    y_sep = (x > 0.0).astype(float)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        m_sep = LogisticGAM(k=8, bs="cr", method="GCV.Cp").fit(x, y_sep)
    assert np.all(np.isfinite(m_sep.coef_))
    assert np.all(np.isfinite(m_sep.fitted()))
    assert np.isfinite(m_sep.deviance())

    y_const = np.ones(40)
    x_const = np.linspace(0.0, 1.0, 40)
    m_const = LogisticGAM(k=8, bs="cr", method="GCV.Cp").fit(x_const, y_const)
    assert np.all(np.isfinite(m_const.coef_))
    assert np.all(np.isfinite(m_const.fitted()))
    assert np.isnan(m_const.statistics_["deviance_explained"])


@pytest.fixture(scope="module")
def r_free_sp_reml_ml_suite():
    if RSCRIPT_PATH is None:
        pytest.skip("Rscript not installed.")

    rng = np.random.default_rng(321)
    n = 150
    x = np.linspace(0.0, 1.0, n)
    eta = 1.7 * np.sin(2.0 * np.pi * x) - 0.25
    y = rng.binomial(1, expit(eta)).astype(float)

    weights = rng.uniform(0.5, 2.5, n)
    weights[8] = 0.0
    weights[63] = 0.0
    offset = 0.35 * (x - 0.5)

    n_multi = 250
    x0 = rng.uniform(0.0, 1.0, n_multi)
    x1 = rng.uniform(0.0, 1.0, n_multi)
    x2 = rng.uniform(0.0, 1.0, n_multi)
    x3 = rng.normal(0.0, 1.0, n_multi)
    eta_multi = (
        1.5 * np.sin(2.0 * np.pi * x0)
        + 2.0 * np.sin(2.0 * np.pi * x1) * np.sin(2.0 * np.pi * x2)
        - 0.65 * x3
        + 0.15
    )
    y_multi = rng.binomial(1, expit(eta_multi)).astype(float)

    script = """
    df <- data.frame(
      x = as.numeric(payload$x),
      y = as.numeric(payload$y),
      w = as.numeric(payload$w),
      off = as.numeric(payload$off)
    )
    df_m <- data.frame(
      x0 = as.numeric(payload$x0),
      x1 = as.numeric(payload$x1),
      x2 = as.numeric(payload$x2),
      x3 = as.numeric(payload$x3),
      y_multi = as.numeric(payload$y_multi)
    )
    ctrl <- list(epsilon = 1e-12, maxit = 200)

    mr_fix <- gam(y ~ s(x, bs="cr", k=10, sp=0.6), data=df, family=binomial(), method="REML", control=ctrl)
    mm_fix <- gam(y ~ s(x, bs="cr", k=10, sp=0.6), data=df, family=binomial(), method="ML", control=ctrl)
    mr_wo_fix <- gam(
      y ~ s(x, bs="cr", k=10, sp=0.6) + offset(off),
      data=df, weights=w, family=binomial(), method="REML", control=ctrl
    )

    mr1 <- gam(y ~ s(x, bs="cr", k=10), data=df, family=binomial(), method="REML", control=ctrl)
    mm1 <- gam(y ~ s(x, bs="cr", k=10), data=df, family=binomial(), method="ML", control=ctrl)
    mr_wo <- gam(
      y ~ s(x, bs="cr", k=10) + offset(off),
      data=df, weights=w, family=binomial(), method="REML", control=ctrl
    )

    mr_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8) + te(x1, x2, bs="cr", k=4) + x3,
      data=df_m, family=binomial(), method="REML", control=ctrl
    )
    mm_multi <- gam(
      y_multi ~ s(x0, bs="cr", k=8) + te(x1, x2, bs="cr", k=4) + x3,
      data=df_m, family=binomial(), method="ML", control=ctrl
    )

    pack <- function(m, with_vc=FALSE) {
      out <- list(
        sp = as.numeric(m$sp),
        fitted = as.numeric(fitted(m)),
        edf = as.numeric(sum(m$edf)),
        edf2 = as.numeric(sum(m$edf2)),
        se = as.numeric(summary(m)$se),
        aic = as.numeric(AIC(m)),
        gcv_ubre = as.numeric(m$gcv.ubre),
        deviance = as.numeric(deviance(m))
      )
      if (with_vc) {
        out$Vc <- unname(vcov(m, unconditional=TRUE))
        out$sp_vcov <- unname(mgcv::sp.vcov(m))
      }
      out
    }

    cat(toJSON(list(
      reml_fix = list(gcv_ubre = as.numeric(mr_fix$gcv.ubre)),
      ml_fix = list(gcv_ubre = as.numeric(mm_fix$gcv.ubre)),
      reml_wo_fix = list(gcv_ubre = as.numeric(mr_wo_fix$gcv.ubre)),
      reml_single = pack(mr1, with_vc=TRUE),
      ml_single = pack(mm1, with_vc=TRUE),
      reml_wo = pack(mr_wo, with_vc=TRUE),
      reml_multi = pack(mr_multi, with_vc=TRUE),
      ml_multi = pack(mm_multi, with_vc=TRUE)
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
            "y_multi": y_multi,
        },
    )
    return {
        "x": x,
        "y": y,
        "w": weights,
        "off": offset,
        "X_multi": np.column_stack([x0, x1, x2, x3]),
        "y_multi": y_multi,
        "r": r,
    }


@pytest.mark.parametrize("method", ["REML", "ML"])
def test_laplace_reml_gradient_matches_finite_differences(method):
    rng = np.random.default_rng(987)
    n = 140
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    eta = 1.5 * np.sin(2.0 * np.pi * x0) + 1.4 * (x1 - 0.5) * (x2 - 0.5) - 0.2
    y = rng.binomial(1, expit(eta)).astype(float)
    w = rng.uniform(0.6, 1.8, n)
    w[12] = 0.0
    off = 0.25 * (x0 - 0.5)
    n_obs = int(np.sum(w > 0.0))

    X_multi = np.column_stack([x0, x1, x2])
    model = GAMCore(
        "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4)",
        family="binomial",
        method=method,
    )
    model._compile(X_multi)
    model._compute_coef_slices()
    X_design = model._build_model_matrix(X_multi)
    p = X_design.shape[1]
    S_list = []
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[s0:s1, s0:s1] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, None, p)
    fam = resolve_family("binomial")

    rho = np.array([-0.4, 0.7, 1.5], dtype=float)
    _, grad = _eval_wood_family_criterion(
        rho, X_design, y, w, off, n_obs, method, 1.0, pen, fam, compute_grad=True
    )

    h = 1e-4
    fd_grad = np.zeros_like(rho)
    for j in range(len(rho)):
        step = np.zeros_like(rho)
        step[j] = h
        f_plus = _eval_wood_family_criterion(
            rho + step, X_design, y, w, off, n_obs, method, 1.0, pen, fam
        )[0]
        f_minus = _eval_wood_family_criterion(
            rho - step, X_design, y, w, off, n_obs, method, 1.0, pen, fam
        )[0]
        fd_grad[j] = (f_plus - f_minus) / (2.0 * h)

    assert np.allclose(grad, fd_grad, rtol=1e-5, atol=1e-7)


def test_reml_score_at_fixed_sp_matches_mgcv(r_free_sp_reml_ml_suite):
    x, y = r_free_sp_reml_ml_suite["x"], r_free_sp_reml_ml_suite["y"]
    w, off = r_free_sp_reml_ml_suite["w"], r_free_sp_reml_ml_suite["off"]
    r = r_free_sp_reml_ml_suite["r"]

    mr = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(x, y)
    assert mr.statistics_["method"] == "REML"
    assert mr.scale_ == 1.0
    assert np.isclose(mr.statistics_["score"], r["reml_fix"]["gcv_ubre"], rtol=1e-6)

    mm = LogisticGAM(k=10, bs="cr", sp=0.6, method="ML").fit(x, y)
    assert mm.statistics_["method"] == "ML"
    assert mm.scale_ == 1.0
    assert np.isclose(mm.statistics_["score"], r["ml_fix"]["gcv_ubre"], rtol=1e-6)

    mr_wo = LogisticGAM(k=10, bs="cr", sp=0.6, method="REML").fit(
        x, y, weights=w, offset=off
    )
    assert np.isclose(
        mr_wo.statistics_["score"], r["reml_wo_fix"]["gcv_ubre"], rtol=1e-6
    )


def test_reml_free_sp_matches_mgcv(r_free_sp_reml_ml_suite):
    x, y = r_free_sp_reml_ml_suite["x"], r_free_sp_reml_ml_suite["y"]
    w, off = r_free_sp_reml_ml_suite["w"], r_free_sp_reml_ml_suite["off"]
    X_m, y_m = r_free_sp_reml_ml_suite["X_multi"], r_free_sp_reml_ml_suite["y_multi"]
    r = r_free_sp_reml_ml_suite["r"]

    m1 = LogisticGAM(k=10, bs="cr", method="REML").fit(x, y)
    r1 = r["reml_single"]
    perm1 = _to_mgcv_order(m1)
    assert m1.statistics_["method"] == "REML"
    assert m1.scale_ == 1.0
    assert np.allclose(m1.statistics_["sp"], [r1["sp"]], rtol=1e-2)
    assert np.allclose(m1.fitted(), r1["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m1.edf_, r1["edf"], atol=1e-3)
    assert np.allclose(m1.statistics_["se"][perm1], r1["se"], rtol=1e-3, atol=1e-6)
    assert np.isclose(m1.aic(), r1["aic"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m1.statistics_["score"], r1["gcv_ubre"], rtol=1e-4, atol=1e-6)

    m_wo = LogisticGAM(k=10, bs="cr", method="REML").fit(x, y, weights=w, offset=off)
    r_wo = r["reml_wo"]
    perm_wo = _to_mgcv_order(m_wo)
    assert np.allclose(m_wo.statistics_["sp"], [r_wo["sp"]], rtol=1e-2)
    assert np.allclose(m_wo.fitted(), r_wo["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m_wo.edf_, r_wo["edf"], atol=1e-3)
    assert np.allclose(m_wo.statistics_["se"][perm_wo], r_wo["se"], rtol=1e-3, atol=1e-6)
    # R binomial()$aic rounds non-integer prior weights via dbinom(round(y*w), round(w), mu);
    # magli uses exact unrounded deviance / 2 + edf2.
    assert np.isclose(
        m_wo.aic(), r_wo["deviance"] + 2.0 * r_wo["edf2"], rtol=1e-4, atol=1e-6
    )

    mm = GAMCore(
        "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3)",
        family="binomial",
        method="REML",
    ).fit(X_m, y_m)
    rm = r["reml_multi"]
    perm_m = _to_mgcv_order(mm)
    assert np.allclose(mm.statistics_["sp"], rm["sp"], rtol=1e-2)
    assert np.allclose(mm.fitted(), rm["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(mm.edf_, rm["edf"], atol=1e-3)
    assert np.allclose(mm.statistics_["se"][perm_m], rm["se"], rtol=1e-3, atol=1e-6)
    assert np.isclose(mm.aic(), rm["aic"], rtol=1e-4, atol=1e-6)


def test_ml_free_sp_matches_mgcv(r_free_sp_reml_ml_suite):
    x, y = r_free_sp_reml_ml_suite["x"], r_free_sp_reml_ml_suite["y"]
    X_m, y_m = r_free_sp_reml_ml_suite["X_multi"], r_free_sp_reml_ml_suite["y_multi"]
    r = r_free_sp_reml_ml_suite["r"]

    m1 = LogisticGAM(k=10, bs="cr", method="ML").fit(x, y)
    r1 = r["ml_single"]
    perm1 = _to_mgcv_order(m1)
    assert m1.statistics_["method"] == "ML"
    assert m1.scale_ == 1.0
    assert np.allclose(m1.statistics_["sp"], [r1["sp"]], rtol=1e-2)
    assert np.allclose(m1.fitted(), r1["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m1.edf_, r1["edf"], atol=1e-3)
    assert np.allclose(m1.statistics_["se"][perm1], r1["se"], rtol=1e-3, atol=1e-6)
    assert np.isclose(m1.aic(), r1["aic"], rtol=1e-4, atol=1e-6)
    assert np.isclose(m1.statistics_["score"], r1["gcv_ubre"], rtol=1e-4, atol=1e-6)

    mm = GAMCore(
        "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3)",
        family="binomial",
        method="ML",
    ).fit(X_m, y_m)
    rm = r["ml_multi"]
    perm_m = _to_mgcv_order(mm)
    assert np.allclose(mm.statistics_["sp"], rm["sp"], rtol=1e-2)
    assert np.allclose(mm.fitted(), rm["fitted"], rtol=1e-4, atol=1e-6)
    assert np.isclose(mm.edf_, rm["edf"], atol=1e-3)
    assert np.allclose(mm.statistics_["se"][perm_m], rm["se"], rtol=1e-3, atol=1e-6)
    assert np.isclose(mm.aic(), rm["aic"], rtol=1e-4, atol=1e-6)


def test_vc_edf2_sp_vcov_match_mgcv(r_free_sp_reml_ml_suite):
    x, y = r_free_sp_reml_ml_suite["x"], r_free_sp_reml_ml_suite["y"]
    w, off = r_free_sp_reml_ml_suite["w"], r_free_sp_reml_ml_suite["off"]
    X_m, y_m = r_free_sp_reml_ml_suite["X_multi"], r_free_sp_reml_ml_suite["y_multi"]
    r = r_free_sp_reml_ml_suite["r"]

    for model, ref in [
        (LogisticGAM(k=10, bs="cr", method="REML").fit(x, y), r["reml_single"]),
        (LogisticGAM(k=10, bs="cr", method="ML").fit(x, y), r["ml_single"]),
        (
            LogisticGAM(k=10, bs="cr", method="REML").fit(x, y, weights=w, offset=off),
            r["reml_wo"],
        ),
        (
            GAMCore(
                "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3)",
                family="binomial",
                method="REML",
            ).fit(X_m, y_m),
            r["reml_multi"],
        ),
        (
            GAMCore(
                "s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=4) + l(3)",
                family="binomial",
                method="ML",
            ).fit(X_m, y_m),
            r["ml_multi"],
        ),
    ]:
        perm = _to_mgcv_order(model)
        vc = model.vcov(unconditional=True)
        assert model.statistics_["Vc"] is not None
        assert np.allclose(vc[np.ix_(perm, perm)], ref["Vc"], rtol=1e-3, atol=1e-5)
        assert np.isclose(model.statistics_["edof_aic"], ref["edf2"], rtol=1e-3, atol=1e-3)
        sp_vcov = model.sp_vcov()
        assert sp_vcov is not None
        assert np.allclose(sp_vcov, np.atleast_2d(ref["sp_vcov"]), rtol=1e-3, atol=1e-5)


def test_reml_stress_quasi_separation_and_extreme_eta():
    x = np.linspace(-1.0, 1.0, 80)
    y = (x > 0.0).astype(float)
    # Quasi-separation: flip two boundary points so MLE is extreme but finite.
    y[39] = 1.0
    y[40] = 0.0

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        m_quasi = LogisticGAM(k=8, bs="cr", method="REML").fit(x, y)
    assert np.all(np.isfinite(m_quasi.coef_))
    assert np.all(np.isfinite(m_quasi.fitted()))
    assert np.isfinite(m_quasi.deviance())
    vc_quasi = m_quasi.vcov(unconditional=True)
    assert np.all(np.isfinite(vc_quasi))
    if m_quasi.statistics_["Vc"] is not None:
        assert np.all(np.isfinite(m_quasi.statistics_["Vc"]))

    # Pure separation + extreme offset exercises |eta| cap path.
    y_sep = (x > 0.0).astype(float)
    off = 20.0 * x
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        m_sep = LogisticGAM(k=8, bs="cr", method="REML").fit(x, y_sep, offset=off)
    assert np.all(np.isfinite(m_sep.coef_))
    assert np.all(np.isfinite(m_sep.fitted()))
    assert np.all(np.isfinite(m_sep.vcov(unconditional=True)))


def test_binomial_wood_rejects_scale_override():
    x = np.linspace(0.0, 1.0, 40)
    y = (x > 0.5).astype(float)

    with pytest.raises(ValueError, match="scale cannot be overridden"):
        GAMCore("s(0)", family="binomial", scale=2.0).fit(x, y)

    model = GAMCore("s(0)", family="binomial", scale=1.0).fit(x, y)
    assert np.all(np.isfinite(model.coef_))


def test_wood_logistic_gam_rejects_non_binomial_family():
    with pytest.raises(ValueError, match="binomial"):
        LogisticGAM(family="gaussian")
    m = LogisticGAM(k=8, family="binomial")
    assert m.family == "binomial"


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_wood_vcov_sandwich_matches_mgcv():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 100)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.0 * (x - 0.5)))).astype(float)
    w = np.where(x > 0.5, 10.0, 1.0)
    wz = w.copy()
    wz[0] = 0.0

    r = run_r(
        """
        library(mgcv)
        x <- as.numeric(payload$x); y <- as.numeric(payload$y)
        w <- as.numeric(payload$w); wz <- as.numeric(payload$wz)
        ctrl <- list(epsilon=1e-12, maxit=200)
        m1 <- gam(y ~ x, family=binomial(), control=ctrl)
        m2 <- gam(y ~ x, family=binomial(), weights=w, control=ctrl)
        m3 <- gam(y ~ x, family=binomial(), weights=wz, control=ctrl)
        ms <- gam(y ~ s(x, k=8, bs='cr'), family=binomial(),
                  weights=w, method='REML', control=ctrl)
        cat(toJSON(list(
          s1=unname(as.matrix(vcov(m1, sandwich=TRUE))),
          s1f=unname(as.matrix(vcov(m1, sandwich=TRUE, freq=TRUE))),
          s2=unname(as.matrix(vcov(m2, sandwich=TRUE))),
          s2f=unname(as.matrix(vcov(m2, sandwich=TRUE, freq=TRUE))),
          s3=unname(as.matrix(vcov(m3, sandwich=TRUE))),
          s3f=unname(as.matrix(vcov(m3, sandwich=TRUE, freq=TRUE))),
          ss=unname(as.matrix(vcov(ms, sandwich=TRUE))),
          ssf=unname(as.matrix(vcov(ms, sandwich=TRUE, freq=TRUE)))
        ), auto_unbox=TRUE, digits=NA))
        """,
        {"x": x, "y": y, "w": w, "wz": wz},
    )
    cases = [
        (GAMCore("l(0)", family="binomial").fit(x, y), "s1"),
        (GAMCore("l(0)", family="binomial").fit(x, y, weights=w), "s2"),
        (GAMCore("l(0)", family="binomial").fit(x, y, weights=wz), "s3"),
        (
            GAMCore("s(0, k=8, bs='cr')", family="binomial", method="REML").fit(
                x, y, weights=w
            ),
            "ss",
        ),
    ]
    for model, key in cases:
        perm = _to_mgcv_order(model)
        np.testing.assert_allclose(
            model.vcov(sandwich=True)[np.ix_(perm, perm)], r[key], rtol=1e-6, atol=1e-9
        )
        np.testing.assert_allclose(
            model.vcov(sandwich=True, freq=True)[np.ix_(perm, perm)],
            r[key + "f"],
            rtol=1e-6,
            atol=1e-9,
        )


def test_wood_lingam_gridsearch_skips_qr_cache_matches_mgcv(monkeypatch):
    import magli.wood._lingam as wood_lingam

    def _boom(*args, **kwargs):
        raise AssertionError("_weighted_qr must not be called for non-Gaussian gridsearch")

    monkeypatch.setattr(wood_lingam, "_weighted_qr", _boom)

    rng = np.random.default_rng(17)
    x = np.linspace(0.0, 1.0, 120)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    gs = LogisticGAM(bs="cr", method="GCV.Cp").gridsearch(
        x, y, lam=[0.1, 1.0, 10.0], n_splines=[6, 8]
    )
    if RSCRIPT_PATH is not None:
        k_best = gs._terms[0].k
        sp_best = gs._terms[0].sp[0]
        r = run_r(
            """
            library(mgcv)
            x <- as.numeric(payload$x); y <- as.numeric(payload$y)
            k <- as.integer(payload$k); sp <- as.numeric(payload$sp)
            m <- gam(y ~ s(x, k=k, bs='cr', sp=sp), family=binomial(),
                     method='GCV.Cp', control=list(epsilon=1e-12, maxit=200))
            cat(toJSON(list(
              coef=as.numeric(coef(m)),
              fitted=as.numeric(fitted(m)),
              deviance=as.numeric(deviance(m)),
              ubre=as.numeric(m$gcv.ubre)
            ), auto_unbox=TRUE, digits=NA))
            """,
            {"x": x, "y": y, "k": int(k_best), "sp": float(sp_best)},
        )
        perm = _to_mgcv_order(gs)
        np.testing.assert_allclose(gs.coef_[perm], r["coef"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(gs.fitted(), r["fitted"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(gs.deviance(), r["deviance"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(gs.statistics_["UBRE"], r["ubre"], rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_wood_null_deviance_fit_intercept_false_matches_mgcv():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 80)
    off = np.linspace(-0.5, 0.5, 80)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x) + off)).astype(float)
    X_ones = np.column_stack([x, np.ones_like(x)])

    r = run_r(
        """
        library(mgcv)
        x <- as.numeric(payload$x); y <- as.numeric(payload$y); off <- as.numeric(payload$off)
        ones <- rep(1.0, length(x))
        ctrl <- list(epsilon=1e-12, maxit=200)
        m_int_off <- gam(y ~ s(x, k=8, bs='cr', sp=1.0) + offset(off), family=binomial(), control=ctrl)
        m_no_off  <- gam(y ~ s(x, k=8, bs='cr', sp=1.0) - 1 + offset(off), family=binomial(), control=ctrl)
        m_ones_off <- gam(y ~ s(x, k=8, bs='cr', sp=1.0) + ones - 1 + offset(off), family=binomial(), control=ctrl)
        m_no_plain <- gam(y ~ s(x, k=8, bs='cr', sp=1.0) - 1, family=binomial(), control=ctrl)
        cat(toJSON(list(
          int_off=list(null=as.numeric(m_int_off$null.deviance), dev=as.numeric(deviance(m_int_off))),
          no_off=list(null=as.numeric(m_no_off$null.deviance), dev=as.numeric(deviance(m_no_off))),
          ones_off=list(null=as.numeric(m_ones_off$null.deviance), dev=as.numeric(deviance(m_ones_off))),
          no_plain=list(null=as.numeric(m_no_plain$null.deviance), dev=as.numeric(deviance(m_no_plain)))
        ), auto_unbox=TRUE, digits=NA))
        """,
        {"x": x, "y": y, "off": off},
    )
    cases = [
        (
            GAMCore("s(0, k=8, bs='cr', sp=1.0)", family="binomial", fit_intercept=True).fit(
                x, y, offset=off
            ),
            r["int_off"],
        ),
        (
            GAMCore("s(0, k=8, bs='cr', sp=1.0)", family="binomial", fit_intercept=False).fit(
                x, y, offset=off
            ),
            r["no_off"],
        ),
        (
            GAMCore(
                "s(0, k=8, bs='cr', sp=1.0) + l(1)", family="binomial", fit_intercept=False
            ).fit(X_ones, y, offset=off),
            r["ones_off"],
        ),
        (
            GAMCore("s(0, k=8, bs='cr', sp=1.0)", family="binomial", fit_intercept=False).fit(
                x, y
            ),
            r["no_plain"],
        ),
    ]
    for model, ref in cases:
        np.testing.assert_allclose(
            model.statistics_["null_deviance"], ref["null"], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(model.deviance(), ref["dev"], rtol=1e-6, atol=1e-6)
