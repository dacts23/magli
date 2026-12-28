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
