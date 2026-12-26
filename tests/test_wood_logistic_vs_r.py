"""Differential parity tests for fixed-sp Wood logistic GAMs against R mgcv."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit
from tests._mgcv_harness import RSCRIPT_PATH, run_r

from magli._families import resolve_family
from magli.wood import GAMCore, LogisticGAM
from magli.wood._pirls import fit_wood_family_engine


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


def test_free_sp_raises_not_implemented():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 40)
    y = rng.binomial(1, 0.5, 40).astype(float)
    with pytest.raises(NotImplementedError):
        LogisticGAM(k=8, bs="cr").fit(x, y)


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
