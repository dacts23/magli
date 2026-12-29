"""Regression tests covering ponytail-audit fixes across shared core, Eilers, and Wood."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit

from magli import eilers, wood
from magli._families import resolve_family
from magli._formula import parse_formula
from magli._summary import _term_rows
from magli._validation import (
    _detect_table_cat_cols,
    _is_factor_column,
    _validate_scale,
    _validate_xyw,
)
from magli.wood._optimizer import _init_rho
from magli.wood._pirls import _estimate_family_scale
from magli.wood._smooths import build_fs_basis, build_smooth_basis, predict_smooth_basis
from magli.wood._tests import _liu2


def test_eilers_binding_shape_constraints_nongaussian():
    """Binding shape constraints converge and hold on non-Gaussian Eilers models."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 120)

    # Binomial: strictly decreasing target with monotonic_inc constraint
    y_bin = (x < 0.5).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_bin = eilers.LogisticGAM(n_splines=10, lam=0.1, constraint="monotonic_inc").fit(x, y_bin)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    preds_bin = m_bin.predict(x)
    assert np.all(np.diff(m_bin.coef_[:10]) >= -1e-5)
    assert np.all(np.diff(preds_bin) >= -1e-5)

    # Poisson: bumpy non-monotonic data with monotonic_inc constraint
    y_pois = rng.poisson(np.exp(1.0 + 2.0 * x - 1.5 * np.exp(-((x - 0.5) / 0.1) ** 2))).astype(float)
    m_pois = eilers.PoissonGAM(n_splines=12, lam=0.1, constraint="monotonic_inc").fit(x, y_pois)
    assert np.all(np.diff(m_pois.coef_[:12]) >= -1e-4)
    assert np.all(np.diff(m_pois.predict(x)) >= -1e-4)

    # Poisson constrained gridsearch
    y_gs = rng.poisson(np.exp(1.0 + np.sin(2.0 * np.pi * x))).astype(float)
    m_gs = eilers.GAMCore("s(0, constraint='monotonic_inc')", family="poisson").gridsearch(
        x, y_gs, lam=[0.1, 1.0, 10.0], n_splines=[6, 10]
    )
    assert np.all(np.diff(m_gs.coef_[: m_gs._terms[0].n_coefs]) >= -1e-4)

    # Gamma: decreasing positive data with monotonic_inc
    y_gam = np.exp(2.0 - 1.5 * x) * rng.gamma(shape=20.0, scale=1.0 / 20.0, size=len(x))
    m_gam = eilers.GammaGAM(n_splines=10, lam=0.1, constraint="monotonic_inc").fit(x, y_gam)
    assert np.all(np.diff(m_gam.coef_[:10]) >= -1e-4)


def test_eilers_lingam_rollback_preserves_state():
    """Failed eilers.LinGAM.fit/gridsearch raises original ValueError and keeps prior state."""
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x)
    m = eilers.LinGAM(n_splines=8, lam=0.5).fit(x, y)
    prev_coef = m.coef_.copy()
    prev_knots = m.knots_.copy()

    with pytest.raises(ValueError, match="offset length"):
        m.fit(x, y, offset=np.array([1.0, 2.0]))
    assert np.array_equal(m.coef_, prev_coef)
    assert np.array_equal(m.knots_, prev_knots)

    with pytest.raises(ValueError, match="offset length"):
        m.gridsearch(x, y, lam=[0.1, 1.0], offset=np.array([1.0, 2.0]))
    assert np.array_equal(m.coef_, prev_coef)


def test_wood_lingam_gridsearch_refit_and_setters():
    """Refitting or mutating lam/n_splines after wood.LinGAM.gridsearch preserves changes."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 80)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, len(x))

    m = wood.LinGAM(n_splines=10).gridsearch(x, y, lam=[0.01, 1.0, 100.0])
    lam_win = m.lam
    m.fit(x, y)
    assert np.isclose(m.lam, lam_win, rtol=1e-12)

    m.lam = 42.0
    m.fit(x, y)
    assert np.isclose(m.lam, 42.0, rtol=1e-12)

    m.n_splines = 14
    m.fit(x, y)
    assert m.n_splines == 14


def test_wood_healthy_linear_smooth_not_rank_deficient():
    """Healthy multi-smooth GAM with a linear effect is not falsely flagged rank-deficient."""
    rng = np.random.default_rng(42)
    n = 200
    X = rng.uniform(0.0, 1.0, (n, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 2.0 * X[:, 1] + rng.normal(0.0, 0.2, n)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = wood.GAMCore("s(0, k=10) + s(1, k=10)").fit(X, y)
    assert not any("Rank-deficient" in str(w.message) for w in caught)
    assert m.statistics_["optimizer"]["rank"] == len(m.coef_)


def test_inverse_and_sqrt_intervals_crossing_zero():
    """Response-scale CI/SI stay valid when inverse or sqrt link bounds straddle eta=0."""
    # Gamma(inverse) near eta=0
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 1.0, 40)
    y_g = rng.gamma(shape=1.5, scale=1.0 / (0.2 + 0.5 * x) / 1.5)
    m_g = wood.GAMCore("l(0)", family="gamma", link="inverse").fit(x, y_g)
    x_probe = np.array([-2.0, 0.0])
    mu_g = m_g.predict(x_probe)
    ci_g = m_g.confidence_intervals(x_probe, width=0.99)
    si_g = m_g.simultaneous_intervals(x_probe, width=0.99, n_draws=500, seed=0)
    for bounds in (ci_g, si_g):
        valid_pos = m_g.predict(x_probe, type="link") > 0.0
        assert np.all(bounds[valid_pos, 0] >= 0.0)
        assert np.all(mu_g[valid_pos] >= bounds[valid_pos, 0])
        assert np.all(mu_g[valid_pos] <= bounds[valid_pos, 1])

    # Poisson(sqrt) near eta=0
    y_p = rng.poisson(np.maximum(0.02 + 2.0 * x, 0.01) ** 2).astype(float)
    m_p = wood.GAMCore("l(0)", family="poisson", link="sqrt").fit(x, y_p)
    x_p0 = np.array([0.0, 0.05])
    mu_p = m_p.predict(x_p0)
    ci_p = m_p.confidence_intervals(x_p0, width=0.999)
    si_p = m_p.simultaneous_intervals(x_p0, width=0.999, n_draws=500, seed=1)
    for bounds in (ci_p, si_p):
        assert np.all(bounds[:, 0] >= 0.0)
        assert np.all(mu_p >= bounds[:, 0])
        assert np.all(mu_p <= bounds[:, 1])


def test_eilers_nongaussian_plot_decomposition_response_scale():
    """eilers non-Gaussian plot_decomposition overlays response-scale curve on data panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 80)
    y_b = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    m_b = eilers.LogisticGAM(n_splines=8, lam=1.0).fit(x, y_b)
    fig, axes = m_b.plot_decomposition(x, y_b)
    ydata = axes[2].lines[0].get_ydata()
    assert np.all((ydata >= 0.0) & (ydata <= 1.0))
    plt.close(fig)

    y_p = rng.poisson(np.exp(2.0 + np.sin(2.0 * np.pi * x))).astype(float)
    m_p = eilers.PoissonGAM(n_splines=8, lam=1.0).fit(x, y_p)
    fig, axes = m_p.plot_decomposition(x, y_p)
    ydata_p = axes[2].lines[0].get_ydata()
    assert np.max(ydata_p) > 10.0
    plt.close(fig)


def test_anova_reverse_order_and_mismatch_guards():
    """anova() matches forward/reverse order and rejects mismatched family/offset."""
    rng = np.random.default_rng(5)
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, len(x))
    m_small = wood.GAMCore("l(0)").fit(x, y)
    m_big = wood.GAMCore("s(0, k=10)").fit(x, y)
    fwd = m_small.anova(m_big)
    rev = m_big.anova(m_small)
    assert np.isclose(fwd["f_stat"][1], rev["f_stat"][1], rtol=1e-10)
    assert np.isclose(fwd["p_value"][1], rev["p_value"][1], rtol=1e-10)

    y_cnt = rng.poisson(np.exp(1.0 + 0.5 * x)).astype(float)
    m_g = wood.GAMCore("l(0)", family="gaussian").fit(x, y_cnt)
    m_p = wood.GAMCore("s(0, k=6)", family="poisson").fit(x, y_cnt)
    with pytest.raises(ValueError, match="family and link"):
        m_g.anova(m_p)


def test_estimate_family_scale_zero_weight_out_of_domain():
    """Zero-weight non-finite Fletcher terms must not inflate scale by 10x."""
    fam = resolve_family("inverse_gaussian", "inv_squared")
    y = np.array([1.0, 1.2, 0.9, 1.1, 1.0, 0.95, 1.05])
    mu = np.array([np.nan, 1.1, 0.95, 1.05, 1.0, 0.98, 1.02])
    w = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    active = w > 0.0
    s_with_zw, _ = _estimate_family_scale(y, mu, w, active, len(y), 2.0, fam)
    s_clean, _ = _estimate_family_scale(y[1:], mu[1:], w[1:], active[1:], len(y) - 1, 2.0, fam)
    assert np.isfinite(s_with_zw)
    assert s_with_zw < 2.0 * s_clean


def test_wood_nongaussian_gcv_barrier_and_large_poisson_eta():
    """Non-Gaussian Wood GCV moves sp when n <= gamma*edf; large Poisson eta converges cleanly."""
    rng = np.random.default_rng(12)
    x15 = np.linspace(0.0, 1.0, 15)
    y15 = rng.gamma(shape=10.0, scale=np.exp(0.5 + 0.5 * x15) / 10.0)
    m_gcv = wood.GammaGAM(k=13, bs="cr", method="GCV.Cp", gamma=2.0).fit(x15, y15)
    assert np.isfinite(m_gcv.coef_).all()
    assert m_gcv.lam is not None and m_gcv.lam > 0.0

    # Large counts with eta ~ 52
    x_lg = np.linspace(0.0, 1.0, 50)
    y_lg = np.exp(52.0 + 0.1 * x_lg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_lg = wood.GAMCore("l(0)", family="poisson", link="log").fit(x_lg, y_lg)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert np.allclose(m_lg.predict(x_lg, type="link"), 52.0 + 0.1 * x_lg, atol=1e-4)


def test_wood_fs_re_and_1d_tp_basis_edges():
    """bs='fs' rejects n<k/rank-deficient X; 2D (n,1) inputs return 2D; 1D tp propagates NaN."""
    rng = np.random.default_rng(9)
    x_small = np.linspace(0.0, 1.0, 6)
    g_small = np.array(["a", "a", "a", "b", "b", "b"])
    with pytest.raises(ValueError, match="not full rank"):
        build_fs_basis(x_small, g_small, k=10, base_bs="ps")

    X_dup = np.column_stack([np.tile([0.1, 0.9], 20), np.repeat([0, 1], 20)])
    y_dup = rng.normal(size=40)
    with pytest.raises(ValueError, match=r"not full rank|unique"):
        wood.GAMCore("s(0, f(1), bs='fs', xt='ps', k=10)").fit(X_dup, y_dup)

    X_re, _, _ = build_smooth_basis(np.array(["a", "b", "c", "a"]).reshape(-1, 1), bs="re")
    assert X_re.ndim == 2 and X_re.shape == (4, 3)

    x_ok = np.linspace(0.0, 1.0, 40)
    g_ok = np.repeat(["a", "b"], 20).reshape(-1, 1)
    X_fs, _, _ = build_fs_basis(x_ok, g_ok, k=6, base_bs="cr")
    assert X_fs.ndim == 2 and X_fs.shape == (40, 12)

    _, _, meta_tp = build_smooth_basis(x_ok, bs="tp", k=6)
    row_nan = predict_smooth_basis(np.array([np.nan, 0.5]), meta_tp)[0]
    assert np.all(np.isnan(row_nan))


def test_family_null_deviance_large_offset_and_deviance_guards():
    """Large offsets never yield NaN/inf null deviance; zero-weight non-finite eta is masked."""
    rng = np.random.default_rng(4)
    x = np.linspace(0.0, 1.0, 30)
    off = np.full(30, 2e4)
    for fam_name, link_name in (
        ("inverse_gaussian", "inv_squared"),
        ("poisson", "sqrt"),
        ("gamma", "identity"),
    ):
        y = np.abs(rng.normal(2.0, 0.3, 30)) + 1.0
        m = wood.GAMCore("l(0)", family=fam_name, link=link_name).fit(x, y, offset=off)
        assert np.isfinite(m.statistics_["null_deviance"])

    assert np.isfinite(
        resolve_family("binomial", "logit").deviance_from_eta(
            np.array([0.0, 1.0]), np.array([0.0, np.inf]), np.array([1.0, 0.0])
        )
    )
    assert np.isinf(
        resolve_family("poisson", "log").deviance_from_eta(
            np.array([0.0]), np.array([-np.inf]), np.array([1.0])
        )
    )
    assert resolve_family("poisson").fallback_init_coef(
        np.zeros((5, 0)), np.ones(5), np.ones(5), np.zeros(5), np.ones(5, dtype=bool), np.zeros(5)
    ).shape == (0,)


def test_wood_zero_weight_loglik_and_bic_invariant():
    """Wood Gaussian loglikelihood() and bic() use active nobs() instead of total rows."""
    rng = np.random.default_rng(14)
    x = rng.uniform(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 40)
    w = np.r_[np.ones(30), np.zeros(10)]
    m_sub = wood.GAMCore("l(0)").fit(x[:30], y[:30])
    m_zw = wood.GAMCore("l(0)").fit(x, y, weights=w)
    assert np.isclose(m_zw.loglikelihood(), m_sub.loglikelihood(), atol=1e-10)
    assert np.isclose(m_zw.bic(), m_sub.bic(), atol=1e-10)


def test_eilers_zero_weight_unseen_factor_working_and_sandwich():
    """Eilers non-Gaussian models handle unseen factor levels on weight-0 rows."""
    rng = np.random.default_rng(19)
    n = 60
    x_num = rng.uniform(0.0, 1.0, n)
    fac = np.array(["a" if i % 2 == 0 else "b" for i in range(n)], dtype=object)
    fac[0] = "unseen_zero_weight"
    X = np.column_stack([x_num, fac])
    w = np.ones(n)
    w[0] = 0.0
    y = rng.binomial(1, expit(x_num)).astype(float)
    m = eilers.GAMCore("s(0, n_splines=6) + f(1)", family="binomial", link="probit").fit(
        X, y, weights=w
    )
    res_w = m.residuals(type="working")
    assert np.isnan(res_w[0]) and np.all(np.isfinite(res_w[1:]))
    Vs = m.vcov(sandwich=True)
    assert Vs.shape == (len(m.coef_), len(m.coef_))


def test_summary_nan_cov_and_eilers_nan_ref_df():
    """NaN covariance blocks report NaN (not inf/0.0); Eilers NaN ref_df does not crash."""
    x = np.linspace(0.0, 1.0, 30)
    y = 2.0 * x + 1.0
    m = wood.GAMCore("l(0)").fit(x, y)
    cov_nan = np.full_like(m.statistics_["Vp"], np.nan)
    _, p_terms, _ = _term_rows(
        m,
        cov_scaled=cov_nan,
        est_disp=False,
        recompute_param_terms=True,
    )
    assert np.isnan(p_terms[0]["chi_sq"]) and np.isnan(p_terms[0]["p_value"])

    me = eilers.GAMCore("s(0, n_splines=6)").fit(x, y)
    me.statistics_["ref_df_per_term"] = np.array([np.nan])
    me.statistics_["_term_rank"] = np.array([np.nan])
    sd = me.summary_dict(dispersion=1.0)
    assert np.isnan(sd["s_table"][0]["p_value"])


def test_liu2_init_rho_and_reml_gamma_gt_1_small_sample():
    """_liu2 handles tiny c3/s1, _init_rho handles zero penalty, REML grad matches FD."""
    assert np.isfinite(_liu2(5.0, np.array([1.0, -1.0, 1e-60]), np.ones(3)))
    val_lim = _liu2(5.0, np.array([1.0 + 1e-15, -1.0]), np.ones(2))
    assert np.isclose(val_lim, 0.006209665, rtol=1e-3)

    rho = _init_rho(np.eye(6), [(0, 0), (0, 6)], [np.zeros((0, 0)), np.eye(6)], 2, [1], 6)
    assert rho.shape == (1,) and np.isfinite(rho[0])

    # Small-sample Gaussian REML gradient matches FD when gamma > 1 and n_obs/gamma - M_p < 1
    from magli.wood._criteria import _eval_wood_criterion, _setup_penalties, _weighted_qr

    rng = np.random.default_rng(22)
    x = np.linspace(0.0, 1.0, 10)
    y = rng.normal(size=10)
    X, S_list, _ = build_smooth_basis(x, bs="cr", k=6)
    R, qty, ss_orth = _weighted_qr(X, y, None)
    RtR = R.T @ R
    Xty = R.T @ qty
    pen = _setup_penalties(S_list, None, X.shape[1])
    pen["M_p"] = 4
    eye_p = np.eye(X.shape[1])
    r0 = np.array([0.5])
    _, g_an = _eval_wood_criterion(
        r0, R, RtR, Xty, qty, ss_orth, 10, 0.0, "REML", 2.2, pen, eye_p, compute_grad=True
    )
    eps = 1e-6
    sp = _eval_wood_criterion(
        r0 + eps, R, RtR, Xty, qty, ss_orth, 10, 0.0, "REML", 2.2, pen, eye_p
    )[0]
    sm = _eval_wood_criterion(
        r0 - eps, R, RtR, Xty, qty, ss_orth, 10, 0.0, "REML", 2.2, pen, eye_p
    )[0]
    assert np.isclose(g_an[0], (sp - sm) / (2.0 * eps), rtol=1e-4, atol=1e-6)


def test_misc_validation_and_edge_cases():
    """Cover formula, model_matrix alias, offset-only, te(0,0), factor-by cc select, tie-breaking, dtypes."""
    for bad in ("s(0, by=-1)", "s(0, by=True)", "s(0, by=1.5)", "s(0, by=[0])"):
        with pytest.raises(ValueError, match="by"):
            parse_formula(bad)

    rng = np.random.default_rng(31)
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 40)
    m = wood.GAMCore("s(0, k=6)").fit(x, y)
    mm = m.model_matrix(**{"na.action": "omit"})
    assert mm.shape == (40, len(m.coef_))

    # Offset-only Eilers no-intercept Poisson
    y_cnt = rng.poisson(np.exp(0.5 + 0.5 * x)).astype(float)
    m_off = eilers.GAMCore("offset(0)", fit_intercept=False, family="poisson").fit(x, y_cnt)
    assert m_off.coef_.shape == (0,)

    # te(0, 0) rejected
    X2 = np.column_stack([x, x])
    with pytest.raises(ValueError, match="distinct"):
        wood.GAMCore("te(0, 0, k=5)").fit(X2, y)

    # Factor-by cc with select=True and flat per-level sp
    g = np.tile(["a", "b", "c"], 20)[:40]
    X_by = np.column_stack([x, g])
    m_by = wood.GAMCore("s(0, bs='cc', by=f(1), sp=[1.0, 2.0, 3.0])", select=True).fit(X_by, y)
    assert len(m_by.coef_) > 0

    # Eilers gridsearch deterministic tie-breaking across n_jobs
    X_tie = np.column_stack([x, np.zeros(len(x))])
    lam_grid = np.array([[1000.0, 1.0], [1.0, 0.1], [1.0, 10.0], [1.0, 100.0]])
    m1 = eilers.GAMCore("s(0, n_splines=6) + l(1)").gridsearch(
        X_tie, y, lam=lam_grid, search_terms="all", n_jobs=1
    )
    m2 = eilers.GAMCore("s(0, n_splines=6) + l(1)").gridsearch(
        X_tie, y, lam=lam_grid, search_terms="all", n_jobs=2
    )
    assert [t.lam for t in m1._terms] == [t.lam for t in m2._terms]

    # Eilers gridsearch rejects explicit lam grid when search_terms matches nothing;
    # empty search_terms with lam=None keeps all default_fixed terms.
    with pytest.raises(ValueError, match="search_terms matched no terms"):
        eilers.GAMCore("s(0) + s(1)").gridsearch(
            X_tie, y, search_terms="l", lam=[0.1, 1.0]
        )
    eilers.GAMCore("s(0, lam=1.0) + s(1, lam=1.0)").gridsearch(
        X_tie, y, search_terms=[], lam=None
    )

    # Eilers constant y + non-constant offset is NOT constant_response
    m_co = eilers.GAMCore("s(0, n_splines=8, lam=0.1)", family="poisson").fit(
        x, np.full(len(x), 5.0), offset=2.0 * np.sin(2.0 * np.pi * x)
    )
    assert m_co.statistics_["constant_response"] is False
    assert m_co.statistics_["f_stat_per_term"][0] > 1.0

    # Positional family in fixed-family subclasses
    for cls, fam in (
        (eilers.LogisticGAM, "binomial"),
        (eilers.PoissonGAM, "poisson"),
        (eilers.GammaGAM, "gamma"),
        (eilers.InvGaussGAM, "inverse_gaussian"),
    ):
        inst = cls(6, 1.0, 3, None, None, None, True, fam)
        assert inst.family == fam
        with pytest.raises(ValueError):
            cls(6, 1.0, 3, None, None, None, True, "gaussian")

    # _validate_scale rejects bool and strings; _validate_xyw handles datetime NaT and string "inf"
    for bad_s in (True, np.bool_(True), "1.5"):
        with pytest.raises(ValueError):
            _validate_scale(bad_s)
    x_str_inf, _, _ = _validate_xyw(np.array([["inf"], ["1.0"]], dtype="<U3"), np.array([1.0, 2.0]))
    assert x_str_inf.shape == (2, 1)
    with pytest.raises(ValueError):
        _validate_xyw(
            np.array(["2020-01-01", "NaT"], dtype="datetime64[ns]").reshape(-1, 1),
            np.array([1.0, 2.0]),
        )

    # NumPy 2 StringDType and pandas StringDtype detection
    if hasattr(np.dtypes, "StringDType"):
        assert _is_factor_column(np.array(["a", "b"], dtype=np.dtypes.StringDType()))
    try:
        import pandas as pd

        df = pd.DataFrame({"x": [1.0, 2.0], "g": ["a", "b"]})
        assert 1 in _detect_table_cat_cols(df)
    except ImportError:
        pass

    # plot_diagnostics rejects out-of-domain y for Gamma
    y_pos = np.abs(y) + 1.0
    mg = wood.GammaGAM(k=6).fit(x, y_pos)
    with pytest.raises(ValueError):
        mg.plot_diagnostics(x, np.zeros_like(y_pos))


def test_eilers_convex_concave_and_extreme_log_links_converge():
    """Eilers shape-constrained non-Gaussian and |eta| > 50 log-link fits converge cleanly."""
    rng = np.random.default_rng(123)
    x = np.linspace(0.0, 1.0, 60)

    # Convex binomial (previously stalled from _hinge_energy catastrophic cancellation)
    y_bin = rng.binomial(1, 0.2 + 0.6 * x).astype(float)
    with warnings.catch_warnings(record=True) as w_bin:
        warnings.simplefilter("always")
        m_bin = eilers.LinGAM(n_splines=8, lam=1.0, family="binomial", constraint="convex").fit(x, y_bin)
    assert not any(issubclass(w.category, RuntimeWarning) for w in w_bin)
    assert np.all(np.diff(m_bin.coef_[:8], n=2) >= -1e-5)

    # Multi-term constrained Poisson and Gamma
    X2 = rng.uniform(0.0, 1.0, (80, 2))
    y_p = rng.poisson(np.exp(1.0 + 0.5 * X2[:, 0] + 0.5 * np.sin(2.0 * np.pi * X2[:, 1]))).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_p = eilers.GAMCore(
            "s(0, n_splines=7, lam=1.0, constraint='mono_inc') + s(1, n_splines=7, lam=1.0, constraint='concave')",
            family="poisson",
        ).fit(X2, y_p)
    assert np.all(np.diff(m_p.coef_[:7], n=1) >= -1e-4)
    assert np.all(np.diff(m_p.coef_[7:14], n=2) <= 1e-4)

    # Log links with |eta| = 60 (positive, negative, and large offset)
    x50 = np.linspace(0.0, 1.0, 50)
    true_eta = 60.0 + 0.5 * np.sin(2.0 * np.pi * x50)
    y_hi = np.exp(true_eta) * rng.gamma(100.0, 0.01, size=50)
    y_lo = np.exp(-60.0 + 0.5 * np.sin(2.0 * np.pi * x50)) * rng.gamma(100.0, 0.01, size=50)
    with warnings.catch_warnings(record=True) as w_g:
        warnings.simplefilter("always")
        m_hi = eilers.GammaGAM(n_splines=8, lam=1.0).fit(x50, y_hi)
        m_lo = eilers.GammaGAM(n_splines=8, lam=1.0).fit(x50, y_lo)
        m_off = eilers.GammaGAM(n_splines=8, lam=1.0).fit(x50, np.exp(-60.0) * y_hi, offset=np.full(50, -60.0))
    assert not any(issubclass(w.category, RuntimeWarning) for w in w_g)
    assert np.allclose(m_hi.predict(x50, type="link"), m_off.predict(x50, type="link"), atol=1e-6)
    assert np.max(np.abs(m_lo.predict(x50, type="link") - (-60.0 + 0.5 * np.sin(2.0 * np.pi * x50)))) < 0.25
    assert np.max(np.abs(m_hi.predict(x50, type="link") - true_eta)) < 0.25
    # Inverse Gaussian(log) at eta=60 hits Eilers' fixed pygam sqrt(eps) ridge (ww ~ e^-60 < 1.5e-8);
    # with matching lam it still tracks the true curve accurately without overflow.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_ig = eilers.InvGaussGAM(n_splines=8, lam=1e-26, link="log").fit(x50, y_hi)
        m_gl = eilers.GAMCore("s(0, n_splines=8, lam=1e50)", family="gaussian", link="log").fit(x50, y_hi)
    assert np.max(np.abs(m_ig.predict(x50, type="link") - true_eta)) < 0.25
    assert np.max(np.abs(m_gl.predict(x50, type="link") - true_eta)) < 0.25

    # Non-Gaussian gridsearch with fixed n_splines (n_k == 1) and n_jobs=2 matches n_jobs=1
    y_b = rng.binomial(1, expit(1.5 * np.sin(2.0 * np.pi * x50))).astype(float)
    lams = np.logspace(-2, 2, 12)
    m_s1 = eilers.LogisticGAM(n_splines=8).gridsearch(x50, y_b, lam=lams, n_jobs=1)
    m_s2 = eilers.LogisticGAM(n_splines=8).gridsearch(x50, y_b, lam=lams, n_jobs=2)
    assert np.isclose(m_s1.lam, m_s2.lam)
    assert np.allclose(m_s1.coef_, m_s2.coef_, atol=1e-10)

    # Subclass __repr__ uses actual class name
    assert repr(eilers.LogisticGAM()).startswith("LogisticGAM(")
    assert repr(eilers.GammaGAM()).startswith("GammaGAM(")


def test_bool_dataframe_and_cross_dtype_level_matching():
    """DataFrame bool columns stay bool across fit/partial_dependence/summary and separate from int."""
    from magli.wood._smooths import predict_fs_basis

    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 60)
    flag = x > 0.5
    y = np.sin(2.0 * np.pi * x) + flag.astype(float) + rng.normal(0.0, 0.1, 60)

    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"x": x, "flag": flag})
    m = wood.GAMCore("s(x) + f(flag)").fit(df, y)
    assert [r["name"] for r in m.summary_dict()["p_table"]] == ["(Intercept)", "f(flag)True"]
    pd_val = m.partial_dependence(1, df)
    assert pd_val.shape == (60,) and np.allclose(pd_val, m.predict(df, type="terms")[:, 0])
    assert np.isfinite(m.predict(df.iloc[0])).all()

    m_by = wood.GAMCore("s(x, by=flag)").fit(df, y)
    assert [r["term"] for r in m_by.summary_dict()["s_table"]] == ["s(x):flagFalse", "s(x):flagTrue"]
    assert np.isfinite(m_by.predict(df.iloc[0])).all()

    # Cross-dtype bool vs int remain unseen
    X_bool = np.empty((40, 2), dtype=object)
    X_bool[:, 0] = np.linspace(0.0, 1.0, 40)
    X_bool[:, 1] = np.array([False, True] * 20, dtype=bool)
    m_re = wood.GAMCore("s(1, bs='re')").fit(X_bool, y[:40])
    with warnings.catch_warnings(record=True) as caught_re:
        warnings.simplefilter("always")
        re_pred = m_re.predict(np.column_stack([X_bool[:2, 0], np.array([0, 1], dtype=int)]))
    assert any("Unseen level" in str(w.message) for w in caught_re)
    assert np.allclose(re_pred, m_re.intercept_)

    _, _, meta_fs = build_fs_basis(np.linspace(0.0, 1.0, 40), np.array([False, True] * 20), k=5, base_bs="cr")
    B_fs_int = predict_fs_basis(np.array([0.2, 0.8]), np.array([0, 1], dtype=int), meta_fs)
    assert np.all(B_fs_int == 0.0)


def test_inv_squared_intervals_concurvity_check_and_cp_tensors():
    """inv_squared CI crossing 0, rank-deficient concurvity, tied-grid check, and cp tensors."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 40)
    y_ig = rng.wald(2.0 + 3.0 * x, 2.0)
    m_ig = wood.GAMCore("s(0, k=6, bs='cr')", family="inverse_gaussian", link="inv_squared").fit(x, y_ig)
    ci_ig = m_ig.confidence_intervals(x, width=0.9999)
    si_ig = m_ig.simultaneous_intervals(x, width=0.9999, n_draws=500, seed=0)
    for bounds in (ci_ig, si_ig):
        assert not np.any(np.isnan(bounds[:, 1]))
        assert np.any(np.isinf(bounds[:, 1]))
        assert np.all(bounds[:, 0] > 0.0)

    # Concurvity bounded in [0, 1] for n < p and invariant to duplicated unrelated smooth
    X2 = rng.uniform(0.0, 1.0, (80, 2))
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + rng.normal(0.0, 0.1, 80)
    m_small = eilers.GAMCore("s(0, n_splines=12) + s(1, n_splines=12)").fit(X2[:12], y2[:12])
    c_small = m_small.concurvity(full=True)
    assert np.all((c_small >= 0.0) & (c_small <= 1.0))

    m_h = wood.GAMCore("s(0, k=8) + s(1, k=8)").fit(X2, y2)
    m_dup = wood.GAMCore("s(0, k=8) + s(1, k=8) + s(2, k=8)").fit(np.column_stack([X2, X2[:, 0]]), y2)
    c_h = m_h.concurvity(full=True)[:, 2]
    c_d = m_dup.concurvity(full=True)[:, 2]
    assert np.allclose(c_d[[0, 2]], c_h[[0, 2]], atol=1e-10)
    assert np.isclose(c_d[1], c_h[1], atol=1e-2)

    # Tied 2D grid check() excludes self-neighbors
    g = np.linspace(0.0, 1.0, 5)
    gx, gy = np.meshgrid(g, g)
    Xg = np.repeat(np.column_stack([gx.ravel(), gy.ravel()]), 4, axis=0)
    yg = rng.normal(0.0, 1.0, len(Xg))
    mg = wood.GAMCore("te(0, 1, k=4)").fit(Xg, yg)
    assert mg.check(Xg, yg, seed=0)["k_index"][0] > 0.85

    # te/ti(..., bs='cp') skips singular XP without warning
    with warnings.catch_warnings(record=True) as w_cp:
        warnings.simplefilter("always")
        wood.GAMCore("te(0, 1, bs='cp', k=5)").fit(X2, y2)
        wood.GAMCore("s(0, bs='cp', k=5) + s(1, bs='cp', k=5) + ti(0, 1, bs='cp', k=5)").fit(X2, y2)
    assert not any("reparameterization skipped" in str(w.message) for w in w_cp)


def test_wood_zero_scale_sklearn_params_basis_nan_guards_and_plots():
    """Cover constant quasi/gamma zero scale, get_params/set_params, basis NaN/inf, LinGAM guards, plots."""
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 40)

    mq = wood.GAMCore("s(0, k=6, bs='cr')", family="quasipoisson").fit(x, np.zeros(40))
    assert mq.scale_ == 0.0 and np.all(mq.statistics_["se"] == 0.0)
    mg = wood.GAMCore("s(0, k=6, bs='cr')", family="gamma").fit(x, np.full(40, 2.0))
    assert mg.scale_ == 0.0 and np.all(mg.statistics_["se"] == 0.0)

    # Wood gridsearch syncs _init_params; set_params clears feature_names_in_/n_features_in_
    ml = wood.LinGAM(k=8, gamma=1.0).gridsearch(x, y, n_splines=[6, 10], lam=[0.1, 1.0], gamma=1.4)
    p = ml.get_params()
    assert p["k"] == ml.k and p["lam"] == ml.lam and p["gamma"] == 1.4

    pd = pytest.importorskip("pandas")
    mc = wood.GAMCore("s(a, k=6)").fit(pd.DataFrame({"a": x}), y)
    assert hasattr(mc, "feature_names_in_") and hasattr(mc, "n_features_in_")
    mc.set_params(method="GCV.Cp")
    assert not hasattr(mc, "feature_names_in_") and not hasattr(mc, "n_features_in_")

    # Direct build_smooth_basis(bs='cc') rejects NaN/Inf; ps/bs return all-NaN on +/-inf
    x_nan = x.copy()
    x_nan[5] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        build_smooth_basis(x_nan, bs="cc", k=6)
    for bs_name in ("ps", "bs"):
        _, _, meta = build_smooth_basis(x, bs=bs_name, k=6)
        B_inf = predict_smooth_basis(np.array([0.5, np.inf, -np.inf]), meta)
        assert np.all(np.isfinite(B_inf[0])) and np.all(np.isnan(B_inf[1:]))

    # LinGAM check/plot_diagnostics reject 2-column inputs on both backends
    X2 = np.column_stack([x, x])
    for cls in (wood.LinGAM, eilers.LinGAM):
        m = cls(k=6).fit(x, y)
        with pytest.raises(ValueError, match="single-column"):
            m.check(X2, y)
        with pytest.raises(ValueError, match="single-column"):
            m.plot_diagnostics(X2, y)

    # plot_gamcore_decomposition handles categorical + offset and factor-by bs='re'
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = np.tile(["a", "b", "c"], 14)[:40]
    Xg = np.column_stack([g, x])
    mf = wood.GAMCore("f(0) + offset(1)").fit(Xg, y)
    fig1, _ = mf.plot_decomposition(Xg, y)
    assert fig1.axes[0].get_xlabel() != "x[1]"
    plt.close(fig1)

    mre = wood.GAMCore("s(0, bs='re', by=f(1))").fit(np.column_stack([g, np.tile(["u", "v"], 20)]), y)
    fig2, axes2 = mre.plot_decomposition(np.column_stack([g, np.tile(["u", "v"], 20)]), y)
    titles = [ax.get_title() for ax in axes2[1:]]
    assert len(set(titles)) == len(titles)
    plt.close(fig2)

    # Wood P-ML fast cho_solve gradient matches FD
    from magli.wood._criteria import _eval_wood_criterion, _setup_penalties, _weighted_qr

    Xb, Sb, _ = build_smooth_basis(x, bs="cr", k=8)
    Xb = np.column_stack([Xb, np.ones(len(x))])
    Sb = [np.pad(S, ((0, 1), (0, 1))) for S in Sb]
    R, qty, ss_orth = _weighted_qr(Xb, y, None)
    pen = _setup_penalties(Sb, None, Xb.shape[1])
    eye_p = np.eye(Xb.shape[1])
    r0 = np.array([0.5])
    _, g_an = _eval_wood_criterion(r0, R, R.T @ R, R.T @ qty, qty, ss_orth, len(x), 0.0, "P-ML", 1.0, pen, eye_p, compute_grad=True)
    eps = 1e-6
    sp = _eval_wood_criterion(r0 + eps, R, R.T @ R, R.T @ qty, qty, ss_orth, len(x), 0.0, "P-ML", 1.0, pen, eye_p)[0]
    sm = _eval_wood_criterion(r0 - eps, R, R.T @ R, R.T @ qty, qty, ss_orth, len(x), 0.0, "P-ML", 1.0, pen, eye_p)[0]
    assert np.isclose(g_an[0], (sp - sm) / (2.0 * eps), rtol=1e-5, atol=1e-7)


def test_review_fixes_tiebreak_lingam_params_repr_and_single_svd():
    """Cover non-Gaussian n_jobs tie-break, eilers get_params sync, wood repr, and single-SVD _solve_constrained."""
    import magli.eilers._solver as sol

    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 50)
    # Exact tie on zero column 1 picks smallest l_idx deterministically across n_jobs
    X_tie = np.column_stack([x, np.zeros(50)])
    y_bin = rng.binomial(1, 0.2 + 0.6 * x).astype(float)
    y_g = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 50)
    lam_grid = np.array([[1.0, 0.1], [1.0, 10.0], [1.0, 100.0], [1.0, 1000.0]])
    m1 = eilers.GAMCore("s(0, n_splines=6) + l(1)", family="binomial").gridsearch(
        X_tie, y_bin, lam=lam_grid, search_terms="all", n_jobs=1
    )
    m2 = eilers.GAMCore("s(0, n_splines=6) + l(1)", family="binomial").gridsearch(
        X_tie, y_bin, lam=lam_grid, search_terms="all", n_jobs=2
    )
    assert m1._terms[0].lam == 1.0 and m2._terms[0].lam == 1.0
    assert np.allclose(m1.coef_, m2.coef_, atol=1e-10)
    assert np.isclose(m1.statistics_["UBRE"], m2.statistics_["UBRE"], atol=1e-12)

    # eilers.LinGAM.gridsearch syncs _init_params
    me_gs = eilers.LinGAM(n_splines=8, lam=0.6).gridsearch(x, y_g, n_splines=[6, 12], lam=[0.1, 1.0])
    gp = me_gs.get_params()
    assert gp["n_splines"] == me_gs.n_splines and gp["lam"] == me_gs.lam

    # wood subclass __repr__ uses actual subclass name
    assert repr(wood.LogisticGAM()).startswith("LogisticGAM(")
    assert repr(wood.GammaGAM()).startswith("GammaGAM(")

    # _solve_constrained reuses final iteration factors without an extra _pirls_factors call
    orig = sol._pirls_factors
    calls = [0]

    def _counting(R: np.ndarray, P: np.ndarray):
        calls[0] += 1
        return orig(R, P)

    sol._pirls_factors = _counting
    try:
        m_c = eilers.LinGAM(n_splines=8, lam=1.0, constraint="mono_inc").fit(x, y_g)
    finally:
        sol._pirls_factors = orig
    assert m_c.is_fitted and calls[0] >= 1
    # Verify exact parity between default fast path and monkeypatched path
    m_d = eilers.LinGAM(n_splines=8, lam=1.0, constraint="mono_inc").fit(x, y_g)
    assert np.allclose(m_d.coef_, m_c.coef_, atol=1e-12)
    assert np.allclose(m_d.vcov(), m_c.vcov(), atol=1e-12)
    # Specifically assert no extra trailing call after loop break in _solve_constrained
    R_t, qty_t = np.eye(6), np.linspace(0.0, 1.0, 6)
    calls[0] = 0
    sol._pirls_factors = _counting
    try:
        # max_iter=1 should call _pirls_factors exactly once even with need_factors=True
        sol._solve_constrained(R_t, qty_t, np.eye(6), [], [], max_iter=1, need_factors=True)
    finally:
        sol._pirls_factors = orig
    assert calls[0] == 1


def test_ponytail_audit_fixes():
    """Cover Wood constant-y+offset, large-y zero_scale, matching-offset ANOVA, plot consistency, UBRE title, gamma validation, eager known-scale check, and df_residuals removal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli.wood._optimizer import fit_wood_engine
    from magli.wood._pirls import fit_wood_family_engine

    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 80)
    off = 1.2 * np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, 80)
    X_off = np.column_stack([x, off])
    y_const = np.full(80, 2.0)

    # 1. Constant y + varying offset is NOT constant_response in Wood non-Gaussian models
    m_pois_co = wood.GAMCore("s(0, k=10, bs='cr') + offset(1)", family="poisson", method="REML").fit(X_off, y_const)
    assert m_pois_co.statistics_["constant_response"] is False
    assert m_pois_co.statistics_["zero_scale"] is False
    assert m_pois_co.statistics_["Vc"] is not None
    assert m_pois_co.statistics_["p_values_per_term"][0] < 1e-6

    for fam, link in (("gamma", "log"), ("quasipoisson", "log")):
        m_co = wood.GAMCore("s(0, k=10, bs='cr') + offset(1)", family=fam, link=link, method="GCV.Cp").fit(X_off, y_const)
        assert m_co.statistics_["constant_response"] is False
        assert m_co.statistics_["zero_scale"] is False
        assert np.isfinite(m_co.scale_) and m_co.scale_ > 0.0
        assert np.all(np.isfinite(m_co.statistics_["se"])) and np.all(m_co.statistics_["se"] > 0.0)
        assert m_co.statistics_["p_values_per_term"][0] < 1e-6

    # Constant y + constant offset still sets constant_response=True
    X_coff = np.column_stack([x, np.full(80, 0.5)])
    m_cc = wood.GAMCore("s(0, k=6, bs='cr') + offset(1)", family="poisson", method="REML").fit(X_coff, y_const)
    assert m_cc.statistics_["constant_response"] is True

    # 2. Large-magnitude Gamma and Inverse Gaussian do not falsely trigger zero_scale
    x2 = np.linspace(0.0, 1.0, 100)
    mu2 = np.exp(1.0 + 0.5 * np.sin(2.0 * np.pi * x2))
    y_g1 = rng.gamma(shape=5.0, scale=mu2 / 5.0)
    mg1 = wood.GammaGAM(k=8, bs="cr").fit(x2, y_g1)
    for mult in (1e16, 1e25):
        mg_big = wood.GammaGAM(k=8, bs="cr").fit(x2, y_g1 * mult)
        assert mg_big.statistics_["zero_scale"] is False
        assert np.isclose(mg_big.scale_, mg1.scale_, rtol=1e-4)
        assert np.isclose(mg_big.deviance(), mg1.deviance(), rtol=1e-5)
        assert np.isclose(mg_big.edf_, mg1.edf_, atol=1e-3)
        assert np.all(mg_big.statistics_["se"] > 0.0)

    y_ig1 = rng.wald(mean=mu2, scale=20.0)
    mig1 = wood.InvGaussGAM(k=8, bs="cr", link="log").fit(x2, y_ig1)
    mig_big = wood.InvGaussGAM(k=8, bs="cr", link="log").fit(x2, y_ig1 * 1e11)
    assert mig_big.statistics_["zero_scale"] is False
    assert np.isclose(mig_big.scale_ * 1e11, mig1.scale_, rtol=1e-4)
    assert np.isclose(mig_big.deviance() * 1e11, mig1.deviance(), rtol=1e-4)
    assert np.isclose(mig_big.edf_, mig1.edf_, atol=1e-3)
    assert np.all(mig_big.statistics_["se"] > 0.0)

    # 3. anova() supports valid matching-offset comparisons on both backends
    rng7 = np.random.default_rng(7)
    y_g = np.sin(2.0 * np.pi * x) + rng7.normal(0.0, 0.2, 80)
    X_a = np.column_stack([x, rng7.normal(0.0, 1.0, 80), off])
    for pkg in (wood, eilers):
        m_with_off = pkg.GAMCore("s(0) + offset(2)").fit(X_a, y_g)
        m_with_off2 = pkg.GAMCore("s(0) + l(1) + offset(2)").fit(X_a, y_g)
        res_ok = m_with_off.anova(m_with_off2)
        assert len(res_ok["p_value"]) == 2 and np.isfinite(res_ok["p_value"][1])

    # 4. plot_diagnostics panel 4 Dev. expl.% matches model.deviance_explained() for no-intercept models
    y_pois_noint = rng7.poisson(np.exp(0.5 + np.sin(2.0 * np.pi * x))).astype(float)
    y_gam_noint = rng7.gamma(shape=5.0, scale=np.exp(0.5 + np.sin(2.0 * np.pi * x)) / 5.0)
    for model, y_d in (
        (wood.GAMCore("s(0, bs='cr', k=8)", family="poisson", fit_intercept=False).fit(x, y_pois_noint), y_pois_noint),
        (wood.GAMCore("s(0, bs='cr', k=8)", family="gamma", fit_intercept=False).fit(x, y_gam_noint), y_gam_noint),
        (eilers.GAMCore("s(0, n_splines=8)", family="poisson", fit_intercept=False).fit(x, y_pois_noint), y_pois_noint),
    ):
        fig, axes = model.plot_diagnostics(x, y_d)
        expected = f"Dev. expl.={model.deviance_explained() * 100:.1f}%"
        assert expected in axes[3].get_title()
        plt.close(fig)

    # 5. Eilers _overall_plot_title uses UBRE for known-scale families and GCV otherwise
    y_bin = (y_g > 0.0).astype(float)
    assert "UBRE=" in eilers.LogisticGAM(n_splines=8).fit(x, y_bin)._overall_plot_title()
    assert "UBRE=" in eilers.PoissonGAM(n_splines=8).fit(x, y_pois_noint)._overall_plot_title()
    assert "GCV=" in eilers.LinGAM(n_splines=8).fit(x, y_g)._overall_plot_title()
    assert "GCV=" in eilers.GammaGAM(n_splines=8).fit(x, y_gam_noint)._overall_plot_title()

    # 6. Unused df_residuals alias removed
    assert not hasattr(wood.GAMCore, "df_residuals")
    assert not hasattr(eilers.GAMCore, "df_residuals")

    # 7. gamma validation rejects bools, strings, and complex across constructors/gridsearch/engines
    X_simple = np.column_stack([x, np.ones_like(x)])
    S_zero = [np.zeros((2, 2))]
    for bad_gamma in (True, False, "1.0", 1.0 + 0.0j, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            wood.GAMCore("s(0)", gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            wood.LinGAM(k=6).gridsearch(x, y_g, gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            wood.GAMCore("s(0)").gridsearch(x, y_g, gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            eilers.LinGAM(n_splines=6).gridsearch(x, y_g, gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            fit_wood_engine(X_simple, y_g, S_zero, gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma must be finite and positive"):
            fit_wood_family_engine(
                X_simple, y_bin, S_zero, family=wood.GAMCore("s(0)", family="binomial")._fam, gamma=bad_gamma
            )

    # 8. Eager known-scale override rejection in wood.GAMCore.__init__ and set_params rollback
    with pytest.raises(ValueError, match="scale cannot be overridden"):
        wood.GAMCore("s(0)", family="binomial", scale=2.0)
    with pytest.raises(ValueError, match="scale cannot be overridden"):
        wood.LogisticGAM(scale=2.0)
    m_log = wood.LogisticGAM(k=6, bs="cr").fit(x, y_bin)
    with pytest.raises(ValueError, match="scale cannot be overridden"):
        m_log.set_params(scale=2.0)
    assert m_log.scale is None and m_log.is_fitted


def test_wood_pirls_warmstart_reduction_and_separation_guard():
    """Verify warm-start PIRLS cuts inner iterations on 4-smooth binomial and avoids separation regression."""
    import magli.wood._pirls as wp

    orig_pirls = wp._pirls_wood
    orig_eval = wp._eval_wood_family_criterion

    def _run_counted(fn, *, force_cold: bool):
        iters = [0]

        def _p_wrap(*args, **kwargs):
            res = orig_pirls(*args, **kwargs)
            iters[0] += res["n_iter"]
            return res

        def _e_wrap(*args, **kwargs):
            if force_cold:
                kwargs["warm_out"] = None
                kwargs["coef_init_fallback"] = None
            return orig_eval(*args, **kwargs)

        wp._pirls_wood = _p_wrap
        wp._eval_wood_family_criterion = _e_wrap
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fn()
        finally:
            wp._pirls_wood = orig_pirls
            wp._eval_wood_family_criterion = orig_eval
        return model, iters[0]

    # 1. Multi-term 4-smooth binomial REML: warm-start reduces inner PIRLS iterations
    rng7 = np.random.default_rng(7)
    Xm = rng7.uniform(0.0, 1.0, (300, 4))
    etam = (
        np.sin(2.0 * np.pi * Xm[:, 0])
        + 0.5 * np.cos(2.0 * np.pi * Xm[:, 1])
        + 0.3 * Xm[:, 2]
        - 0.4 * Xm[:, 3]
    )
    yb_m = rng7.binomial(1, expit(etam)).astype(float)
    formula4 = "s(0, k=10, bs='cr') + s(1, k=10, bs='cr') + s(2, k=10, bs='cr') + s(3, k=10, bs='cr')"
    m4_w, it4_w = _run_counted(
        lambda: wood.GAMCore(formula4, family="binomial", method="REML").fit(Xm, yb_m),
        force_cold=False,
    )
    m4_c, it4_c = _run_counted(
        lambda: wood.GAMCore(formula4, family="binomial", method="REML").fit(Xm, yb_m),
        force_cold=True,
    )
    assert it4_w < it4_c
    assert np.allclose(m4_w.coef_, m4_c.coef_, atol=1e-4)
    assert np.isclose(m4_w.statistics_["score"], m4_c.statistics_["score"], atol=1e-5)

    # 2. Nearly-separated 2-smooth binomial REML: warm-start resets instead of regressing
    rng123 = np.random.default_rng(123)
    X2 = rng123.uniform(0.0, 1.0, (120, 2))
    y_sep2 = ((X2[:, 0] + 0.5 * X2[:, 1] + rng123.normal(0.0, 0.05, 120)) > 0.75).astype(float)
    formula2 = "s(0, k=8, bs='cr') + s(1, k=8, bs='cr')"
    ms_w, its_w = _run_counted(
        lambda: wood.GAMCore(formula2, family="binomial", method="REML").fit(X2, y_sep2),
        force_cold=False,
    )
    ms_c, its_c = _run_counted(
        lambda: wood.GAMCore(formula2, family="binomial", method="REML").fit(X2, y_sep2),
        force_cold=True,
    )
    assert ms_w.statistics_["score"] <= ms_c.statistics_["score"] + 1e-6
    assert its_w <= its_c
    assert np.allclose(ms_w.fitted(), ms_c.fitted(), atol=1e-6)

