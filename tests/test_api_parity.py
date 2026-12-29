"""API parity and usability tests across Eilers-Marx and Wood backends."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import magli
from magli.eilers import GAM as EilersGAM
from magli.eilers import GAMCore as EilersGAMCore
from magli.eilers import LinGAM as EilersLinGAM
from magli.wood import GAM as WoodGAM
from magli.wood import GAMCore as WoodGAMCore
from magli.wood import LinGAM as WoodLinGAM


def test_import_and_factory():
    """Verify v2.0 removes top-level dispatchers and exposes magli.wood / magli.eilers."""
    assert not hasattr(magli, "GAM")
    assert not hasattr(magli, "LinGAM")
    assert not hasattr(magli, "GAMCore")
    assert magli.__version__ == "2.12.2"

    assert isinstance(WoodGAM(k=10), WoodLinGAM)
    assert isinstance(EilersGAM(n_splines=10), EilersLinGAM)
    assert isinstance(WoodGAMCore("s(0)"), WoodGAMCore)
    assert isinstance(EilersGAMCore("s(0)"), EilersGAMCore)


def test_lingam_lifecycle_and_methods():
    """Verify that both backends provide identical lifecycle methods and attributes."""
    np.random.seed(42)
    x = np.linspace(0, 1, 60)
    y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.1, 60)
    x_test = np.linspace(0.1, 0.9, 20)

    for backend, LinCls in (("eilers", EilersLinGAM), ("wood", WoodLinGAM)):
        m = LinCls(n_splines=8)
        assert not m.is_fitted
        assert repr(m).startswith("LinGAM")

        with pytest.raises(RuntimeError):
            m.predict(x_test)

        # Fit
        m.fit(x, y)
        assert m.is_fitted
        assert m.coef_ is not None
        assert m.design_matrix_ is not None

        # Predict
        preds = m.predict(x_test)
        assert preds.shape == (20,)

        # Intervals
        ci = m.confidence_intervals(x_test, width=0.95)
        pi = m.prediction_intervals(x_test, width=0.95)
        assert ci.shape == (20, 2)
        assert pi.shape == (20, 2)
        assert np.all(ci[:, 0] <= ci[:, 1])
        assert np.all(pi[:, 0] <= pi[:, 1])
        # Prediction interval must be wider than confidence interval
        assert np.all((pi[:, 1] - pi[:, 0]) >= (ci[:, 1] - ci[:, 0]))

        # Common statistics
        stats = m.statistics_
        assert isinstance(stats, dict)
        for expected_key in (
            "edof",
            "edof_per_coef",
            "scale",
            "cov",
            "se",
            "rss",
            "n_samples",
            "GCV",
        ):
            assert expected_key in stats, f"Missing key '{expected_key}' in backend '{backend}'"

        # Information criteria and deviance
        ll = m.loglikelihood()
        aic = m.aic()
        bic = m.bic()
        dev_expl = m.deviance_explained()
        assert isinstance(ll, float)
        assert isinstance(aic, float)
        assert isinstance(bic, float)
        assert 0.0 <= dev_expl <= 1.0

        # Plotting
        fig, _axes = m.plot_decomposition(x, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

        fig, _axes = m.plot_diagnostics(x, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_gamcore_lifecycle_and_methods():
    """Verify that GAMCore formula models work identically across both backends."""
    np.random.seed(42)
    n = 80
    x0 = np.random.uniform(0, 1, n)
    x1 = np.random.uniform(0, 1, n)
    X = np.column_stack([x0, x1])
    y = np.sin(2 * np.pi * x0) + 1.8 * x1 + np.random.normal(0, 0.1, n)
    X_test = np.column_stack([np.linspace(0.1, 0.9, 15), np.linspace(0.2, 0.8, 15)])

    formula = "s(0, n_splines=8) + l(1)"

    for _backend, GamCls in (("eilers", EilersGAMCore), ("wood", WoodGAMCore)):
        gam = GamCls(formula)
        assert not gam.is_fitted
        assert gam.n_terms == 2

        with pytest.raises(RuntimeError):
            gam.predict(X_test)

        gam.fit(X, y)
        assert gam.is_fitted
        assert gam.coef_ is not None

        preds = gam.predict(X_test)
        assert preds.shape == (15,)

        pdep0 = gam.partial_dependence(0, X_test)
        pdep1 = gam.partial_dependence(1, X_test)
        assert pdep0.shape == (15,)
        assert pdep1.shape == (15,)

        ci = gam.confidence_intervals(X_test)
        pi = gam.prediction_intervals(X_test)
        assert ci.shape == (15, 2)
        assert pi.shape == (15, 2)
        assert np.all(ci[:, 0] <= ci[:, 1])
        assert np.all(pi[:, 0] <= pi[:, 1])

        # Plotting
        fig, _axes = gam.plot_decomposition(X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

        fig, _axes = gam.plot_diagnostics(X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_gridsearch_both_backends():
    """Verify that gridsearch works on both backends."""
    np.random.seed(42)
    x = np.linspace(0, 1, 50)
    y = np.cos(2 * np.pi * x) + np.random.normal(0, 0.1, 50)

    # Eilers-Marx grid search
    m_em = EilersLinGAM()
    m_em.gridsearch(x, y, n_splines=[6, 8, 10], lam=[0.01, 0.1, 1.0])
    assert m_em.is_fitted
    assert m_em.n_splines in [6, 8, 10]

    # Wood grid search
    m_wd = WoodLinGAM()
    m_wd.gridsearch(x, y, n_splines=[6, 8, 10])
    assert m_wd.is_fitted
    assert m_wd.n_splines in [6, 8, 10]

    X2 = np.column_stack([x, np.random.uniform(0, 1, 50)])
    g_wd = WoodGAMCore("s(0, bs='cr', k=10) + s(1, bs='cr', k=10)")
    g_wd.gridsearch(X2, y, n_splines=[6, 8], search_terms=[0])
    assert g_wd.is_fitted
    assert g_wd._terms[0].k in [6, 8]
    assert g_wd._terms[1].k == 10


def test_weights_both_backends():
    """Verify observation weights across fit() and gridsearch() on both backends."""
    np.random.seed(42)
    x = np.linspace(0, 10, 150)
    y_clean = np.sin(x)
    y = y_clean + np.random.normal(0, 0.15, len(x))
    outlier_idx = [20, 75, 120]
    y[20] += 8.0
    y[75] -= 8.0
    y[120] += 7.0

    w = np.ones_like(y)
    w[outlier_idx] = 1e-4

    for _backend, LinCls, GamCls in (("eilers", EilersLinGAM, EilersGAMCore), ("wood", WoodLinGAM, WoodGAMCore)):
        # Unit weights match unweighted fit
        m_unw = LinCls(n_splines=14).fit(x, y)
        m_ones = LinCls(n_splines=14).fit(
            x, y, weights=np.ones_like(y)
        )
        assert np.allclose(m_unw.coef_, m_ones.coef_)

        # Downweighting outliers recovers clean curve
        m_w = LinCls(n_splines=14).fit(x, y, weights=w)
        rmse_unw = np.sqrt(np.mean((m_unw.predict(x) - y_clean) ** 2))
        rmse_w = np.sqrt(np.mean((m_w.predict(x) - y_clean) ** 2))
        assert rmse_w < rmse_unw * 0.6

        g_unw = GamCls("s(0, k=14)").fit(x, y)
        g_w = GamCls("s(0, k=14)").fit(x, y, weights=w)
        assert np.sqrt(np.mean((g_w.predict(x) - y_clean) ** 2)) < np.sqrt(
            np.mean((g_unw.predict(x) - y_clean) ** 2)
        ) * 0.6

        # Gridsearch with weights
        gs_w = LinCls().gridsearch(
            x, y, n_splines=[10, 14], weights=w
        )
        assert np.sqrt(np.mean((gs_w.predict(x) - y_clean) ** 2)) < rmse_unw * 0.6

        # Invalid weights validation
        with pytest.raises(ValueError, match="weights length"):
            LinCls().fit(x, y, weights=np.ones(5))
        with pytest.raises(ValueError, match="weights must be finite"):
            LinCls().fit(x, y, weights=-np.ones_like(y))
        with pytest.raises(ValueError, match="weights must be finite"):
            LinCls().fit(x, y, weights=np.zeros_like(y))


def test_audit_fixes_comprehensive():
    """Verify bug fixes for fit_intercept=False, aliases, scalar eval, 1D pdep, formula args, strings."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.1, 1.0, 50)
    y = 2.0 * x

    # 1. fit_intercept=False on non-zero mean data
    for backend, _LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m = GamCls("s(0, k=8)", fit_intercept=False).fit(x, y)
        assert m.is_fitted
        if backend == "wood":
            # mgcv y ~ s(x) - 1 keeps the smooth sum-to-zero constrained; a
            # smooth-only model cannot fit the mean and fits y - mean(y) here.
            assert np.mean(m.predict(x)) == pytest.approx(0.0, abs=1e-8)
            assert np.allclose(m.predict(x), y - np.mean(y), atol=1e-4)
            # Null deviance is centered, so the no-intercept mean error yields
            # negative deviance explained (mgcv REML gives the same).
            assert m.deviance_explained() < 0.0
            assert np.isclose(
                m.deviance_explained(),
                1.0 - m.statistics_["rss"] / m.statistics_["null_deviance"],
                rtol=1e-10,
            )
        else:
            assert m.deviance_explained() > 0.99
            assert np.allclose(m.predict(x), y, atol=1e-2)

    # 2. Documented constraint aliases 'monotonic_inc' and 'monotonic_dec'
    y_noisy = np.exp(x) + rng.normal(0, 0.05, len(x))
    for c_name in ("monotonic_inc", "mono_inc"):
        m_inc = EilersLinGAM(n_splines=10, constraint=c_name).fit(x, y_noisy)
        preds = m_inc.predict(np.linspace(0.1, 1.0, 100))
        assert np.all(np.diff(preds) >= -1e-6)
    for c_name in ("monotonic_dec", "mono_dec"):
        m_dec = EilersLinGAM(n_splines=10, constraint=c_name).fit(x, -y_noisy)
        preds = m_dec.predict(np.linspace(0.1, 1.0, 100))
        assert np.all(np.diff(preds) <= 1e-6)

    # 3. Scalar inputs to predict and intervals
    m_single = WoodLinGAM(k=8).fit(x, y)
    assert m_single.predict(0.5).shape == (1,)
    assert m_single.confidence_intervals(0.5).shape == (1, 2)
    assert m_single.prediction_intervals(0.5).shape == (1, 2)

    # 4. Multi-feature 1-row predict and 1D partial_dependence
    X_2d = np.column_stack([x, rng.uniform(0, 1, len(x))])
    y_2d = 2.0 * x + 3.0 * X_2d[:, 1]
    for _backend, _LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m_2d = GamCls("s(0, k=8) + s(1, k=8)").fit(X_2d, y_2d)
        assert m_2d.predict([0.5, 0.2]).shape == (1,)
        grid_1d = np.linspace(0, 1, 25)
        pdep0 = m_2d.partial_dependence(0, grid_1d)
        pdep1 = m_2d.partial_dependence(1, grid_1d)
        assert pdep0.shape == (25,)
        assert pdep1.shape == (25,)

    # 5. Formula parser rejects extra positional arguments
    with pytest.raises(ValueError, match="accepts only 1 positional"):
        WoodGAMCore("s(0, 10, bs='cr')")
    with pytest.raises(ValueError, match="accepts only 1 positional"):
        WoodGAMCore("l(0, 1)")

    # 6. Categorical string factor variables & NaN validation with string columns
    X_str = np.array([["ctrl", 0.1], ["treat", 0.5], ["ctrl", 0.2], ["treat", 0.6], ["treat", 0.7]], dtype=object)
    y_str = np.array([1.0, 3.0, 1.2, 2.9, 3.2])
    for _backend, _LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m_cat = GamCls("f(0) + s(1, k=4)").fit(X_str, y_str)
        assert m_cat.is_fitted
        summary_str = m_cat.summary()
        assert "f(0)" in summary_str

        # NaN validation in presence of string column
        X_nan = X_str.copy()
        X_nan[0, 1] = np.nan
        with pytest.raises(ValueError, match="contains NaN or infinity"):
            GamCls("f(0) + s(1, k=4)").fit(X_nan, y_str)

    # 7. Thin-plate spline knot capping > 2000 points
    from magli.wood._smooths import build_tp_basis
    x_large = np.linspace(0, 1, 2500)
    X_tp, _S_tp, info_tp = build_tp_basis(x_large, k=10)
    assert X_tp.shape == (2500, 10)
    assert len(info_tp["Xu"]) == 2000


def test_audit_regressions_fixed():
    """Verify fixes for all bugs and validation gaps surfaced by the repo audit."""
    from magli._formula import parse_formula

    rng = np.random.default_rng(7)

    # 1. String categorical f(0) works end-to-end across both backends
    X_str = np.array(
        [["ctrl", 0.1], ["treat", 0.5], ["ctrl", 0.2], ["treat", 0.6], ["treat", 0.7], ["ctrl", 0.3], ["ctrl", 0.4], ["treat", 0.8]],
        dtype=object,
    )
    y_str = np.array([1.0, 3.0, 1.2, 2.9, 3.2, 1.1, 1.3, 3.1])
    for backend, _LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m = GamCls("f(0) + s(1, k=4)").fit(X_str, y_str)
        assert m.predict(X_str).shape == (len(y_str),)
        assert m.confidence_intervals(X_str).shape == (len(y_str), 2)
        assert m.prediction_intervals(X_str).shape == (len(y_str), 2)
        assert m.partial_dependence(0, X_str).shape == (len(y_str),)
        fig_d, _ = m.plot_decomposition(X_str, y_str)
        plt.close(fig_d)
        fig_g, _ = m.plot_diagnostics(X_str, y_str)
        plt.close(fig_g)
        m_gs = GamCls("f(0) + s(1, k=4)")
        if backend == "wood":
            m_gs.gridsearch(X_str, y_str, n_splines=[4, 5])
        else:
            m_gs.gridsearch(X_str, y_str, lam=[0.1, 1.0])
        assert m_gs.is_fitted and m_gs.predict(X_str).shape == (len(y_str),)

    # 2. String group labels in s(0, bs='re') and bar-chart plot_decomposition
    m_re = WoodGAMCore("s(0, bs='re') + s(1, k=4)").fit(X_str, y_str)
    assert m_re.predict(X_str).shape == (len(y_str),)
    fig_re, axes_re = m_re.plot_decomposition(X_str, y_str)
    assert len(axes_re[1].patches) == 2
    plt.close(fig_re)

    # 3. Re-fitting wood.GAMCore re-optimizes free smoothing parameters
    X_refit = rng.uniform(0, 1, (80, 1))
    y_noisy = np.sin(2 * np.pi * X_refit[:, 0]) + rng.normal(0, 0.5, 80)
    y_clean = np.sin(2 * np.pi * X_refit[:, 0]) + rng.normal(0, 0.01, 80)
    g_refit = WoodGAMCore("s(0, k=10)").fit(X_refit, y_noisy)
    sp_noisy = g_refit.statistics_["sp"][0]
    g_refit.fit(X_refit, y_clean)
    assert g_refit.statistics_["sp"][0] < sp_noisy * 0.05

    # 4. te() defaults (k=5, bs='cr') and tuple k=(4, 6) in wood backend
    g_te_def = WoodGAMCore("te(0, 1)")
    assert g_te_def._terms[0].k_per == [5, 5]
    assert g_te_def._terms[0].bs_per == ["cr", "cr"]
    g_te_tup = WoodGAMCore("te(0, 1, k=(4, 6))")
    assert g_te_tup._terms[0].k_per == [4, 6]

    # 5. Invalid factor coding and wood one-hot intercept collinearity guard
    for _backend, _LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        with pytest.raises(ValueError, match="Unknown coding"):
            GamCls("f(0, coding='invalid')")
    with pytest.raises(ValueError, match="collinear with the intercept"):
        WoodGAMCore("f(0, coding='one-hot')", fit_intercept=True)
    m_oh = WoodGAMCore("f(0, coding='one-hot')", fit_intercept=False).fit(X_str, y_str)
    assert m_oh.is_fitted and np.all(m_oh.statistics_["se"] < 1.0)

    # 6. k/sp constructor aliases and properties on eilers LinGAM
    m_e = EilersGAM(k=8, sp=0.5)
    assert isinstance(m_e, EilersLinGAM)
    assert m_e.k == 8 and m_e.sp == 0.5
    m_e.k = 9
    m_e.sp = 0.25
    assert m_e.n_splines == 9 and m_e.lam == 0.25

    # 7. Documented fitted properties edf_, scale_, intercept_
    x_1d = np.linspace(0, 1, 40)
    y_1d = np.sin(2 * np.pi * x_1d) + rng.normal(0, 0.1, 40)
    for _backend, LinCls, GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m_lin = LinCls(n_splines=8).fit(x_1d, y_1d)
        assert np.isclose(m_lin.edf_, m_lin.statistics_["edof"])
        assert np.isclose(m_lin.scale_, m_lin.statistics_["scale"])
        assert np.isclose(m_lin.intercept_, m_lin.coef_[-1])
        m_no_int = GamCls("s(0, k=8)", fit_intercept=False).fit(x_1d, y_1d)
        assert m_no_int.intercept_ == 0.0

    # 8. gridsearch validates NaN/inf and x/y length mismatch on both backends
    x_bad = x_1d.copy()
    x_bad[3] = np.nan
    y_bad = y_1d.copy()
    y_bad[3] = np.inf
    for _backend, LinCls, _GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        with pytest.raises(ValueError, match="NaN or infinity"):
            LinCls().gridsearch(x_bad, y_1d)
        with pytest.raises(ValueError, match="NaN or infinity"):
            LinCls().gridsearch(x_1d, y_bad)
        with pytest.raises(ValueError, match="must match y length"):
            LinCls().gridsearch(x_1d[:10], y_1d)

    # 9. Negative sp / lam rejected in GAMCore formulas on both backends
    with pytest.raises(ValueError, match="non-negative"):
        WoodGAMCore("s(0, sp=-1.0)")
    with pytest.raises(ValueError, match="non-negative"):
        EilersGAMCore("s(0, lam=-1.0)")

    # 10. Interval width validation
    m_iv = WoodLinGAM(k=6).fit(x_1d, y_1d)
    for bad_w in (0.0, 1.0, 95.0, -0.5):
        with pytest.raises(ValueError, match="width"):
            m_iv.confidence_intervals(x_1d, width=bad_w)
        with pytest.raises(ValueError, match="width"):
            m_iv.prediction_intervals(x_1d, width=bad_w)

    # 11. partial_dependence on 1D single-row input for te() and s(..., by=...)
    X_2d = np.column_stack([x_1d, rng.uniform(0.2, 1.0, len(x_1d))])
    y_2d = np.sin(2 * np.pi * X_2d[:, 0]) * X_2d[:, 1]
    m_te_by = WoodGAMCore("te(0, 1, k=4) + s(0, by=1, k=5)").fit(X_2d, y_2d)
    assert m_te_by.partial_dependence(0, [0.5, 0.4]).shape == (1,)
    assert m_te_by.partial_dependence(1, [0.5, 0.4]).shape == (1,)

    # 12. parse_formula rejects invalid feature references and mixed int/name formulas
    assert parse_formula("s(x0)")[0]["features"] == ["x0"]
    for bad_formula in ("s(-1)", "l(True)", "s('   ')"):
        with pytest.raises(ValueError, match="non-negative integers"):
            parse_formula(bad_formula)
    with pytest.raises(ValueError, match="Cannot mix"):
        parse_formula("te(0, 'a')")

    # 13. Mutating n_splines on fitted LinGAM resets fitted state and rejects < 3
    for _backend, LinCls, _GamCls in (("wood", WoodLinGAM, WoodGAMCore), ("eilers", EilersLinGAM, EilersGAMCore)):
        m_mut = LinCls(n_splines=8).fit(x_1d, y_1d)
        assert m_mut.is_fitted
        with pytest.raises(ValueError):
            m_mut.n_splines = 2
        m_mut.n_splines = 10
        assert not m_mut.is_fitted

    # 14. wood.GAMCore.gridsearch rejects unknown kwargs and invalid search_terms
    g_err = WoodGAMCore("s(0, k=6) + l(1)")
    with pytest.raises(ValueError, match="Unrecognised kwargs"):
        g_err.gridsearch(X_2d, y_2d, lam=[0.1, 1.0])
    with pytest.raises(IndexError, match="out of range"):
        g_err.gridsearch(X_2d, y_2d, search_terms=[5])
    with pytest.raises(ValueError, match="Unknown term type"):
        g_err.gridsearch(X_2d, y_2d, search_terms=["bad"])

    # 15. wood gridsearch surfaces errors when all candidates fail instead of silent fallback
    with pytest.raises(ValueError, match="All gridsearch candidates failed"):
        WoodLinGAM().gridsearch(x_1d, y_1d, n_splines=[2])
    with pytest.raises(ValueError, match="All gridsearch candidates failed"):
        WoodGAMCore("s(0)").gridsearch(x_1d[:, None], y_1d, n_splines=[2])

    # 16. plot_decomposition uses numeric feature on overall panel when leading term is categorical,
    #     and supports pure-categorical models without crashing
    m_cat_num = WoodGAMCore("f(0) + s(1, k=4)").fit(X_str, y_str)
    fig_cn, axes_cn = m_cat_num.plot_decomposition(X_str, y_str)
    x_line = axes_cn[0].lines[0].get_xdata()
    assert np.min(x_line) < 0.2 and np.max(x_line) > 0.7
    plt.close(fig_cn)

    m_cat_only = WoodGAMCore("f(0)").fit(X_str[:, :1], y_str)
    fig_co, axes_co = m_cat_only.plot_decomposition(X_str[:, :1], y_str)
    assert [t.get_text() for t in axes_co[0].get_xticklabels()] == ["ctrl", "treat"]
    plt.close(fig_co)


@pytest.mark.parametrize("GAMCls", [EilersGAMCore, WoodGAMCore])
def test_zero_residual_likelihood_and_diagnostics(GAMCls):
    """Exact zero residuals return finite likelihood/IC and plot diagnostics without warnings."""
    import warnings

    x = np.linspace(0, 1, 20)
    y = np.zeros(20)
    m = GAMCls("l(0)").fit(x, y)
    assert np.isfinite(m.loglikelihood())
    assert np.isfinite(m.aic())
    assert np.isfinite(m.bic())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        fig, _ = m.plot_diagnostics(x, y)
    plt.close(fig)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_wood_gridsearch_preserves_gamma_and_validates_nested_grids():
    """Wood gridsearch preserves self.gamma when omitted and rejects mismatched grids."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 1, (80, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.1, 80)

    m = WoodGAMCore("s(0) + s(1)", method="GCV", gamma=1.8).gridsearch(
        X, y, n_splines_grids=[[5, 7], [5, 7]]
    )
    assert m.gamma == pytest.approx(1.8)

    with pytest.raises(ValueError, match="Expected 2 grids"):
        WoodGAMCore("s(0) + s(1)").gridsearch(X, y, n_splines_grids=[[5, 6]])

    lg = WoodLinGAM(method="GCV", gamma=1.8).gridsearch(X[:, 0], y, n_splines=[6, 8])
    assert lg.gamma == pytest.approx(1.8)

    m_noint = WoodGAMCore("s(0) + s(1)", fit_intercept=False).gridsearch(
        X, y, n_splines_grids=[[5, 6], [5, 6]]
    )
    # mgcv y ~ s(x0) + s(x1) - 1 constrains every smooth (no mean absorption).
    assert [t.absorb_cons for t in m_noint._terms] == [True, True]
    dm_noint = m_noint._build_model_matrix(m_noint._reshape_x(X))
    assert np.linalg.matrix_rank(dm_noint) == dm_noint.shape[1]


@pytest.mark.parametrize("GAMCls", [EilersGAMCore, WoodGAMCore])
def test_predict_wrong_1d_length_raises_value_error(GAMCls):
    """Passing a mismatched 1D vector to a multi-feature model raises ValueError."""
    rng = np.random.default_rng(11)
    X = rng.uniform(0, 1, (30, 2))
    y = X[:, 0] + X[:, 1]
    m = GAMCls("s(0, k=5) + s(1, k=5)").fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.array([0.1, 0.2, 0.3]))


@pytest.mark.parametrize("GAMCls", [EilersGAMCore, WoodGAMCore])
def test_deviance_explained_matches_stats_on_tiny_y(GAMCls):
    """deviance_explained() matches statistics_['deviance_explained'] even on tiny y ~ 1e-8."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 80)
    y = (x + rng.normal(0.0, 0.3, 80)) * 1e-8
    m = GAMCls("l(0)").fit(x, y)
    assert np.isclose(m.deviance_explained(), m.statistics_["deviance_explained"])


def test_zero_weights_effective_sample_count():
    """Wood follows mgcv all-row n/REML scale; Eilers keeps active-row count; logLik stays finite."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 100)
    w = np.r_[np.ones(50), np.zeros(50)]

    for backend, LinCls, GamCls in (
        ("eilers", EilersLinGAM, EilersGAMCore),
        ("wood", WoodLinGAM, WoodGAMCore),
    ):
        m = LinCls(n_splines=8).fit(x, y, weights=w)
        assert m.statistics_["n_samples"] == (100 if backend == "wood" else 50)
        assert np.isfinite(m.scale_)
        assert np.isfinite(m.statistics_["GCV"])
        assert np.isfinite(m.loglikelihood())
        assert np.isfinite(m.aic())

        g_sub = GamCls("l(0)").fit(x[:50], y[:50])
        g_zw = GamCls("l(0)").fit(x, y, weights=w)
        if backend == "wood":
            # mgcv summary n is total rows and REML scale uses total-row df;
            # magli intentionally keeps logLik/AIC finite instead of mgcv's -Inf/Inf.
            assert g_zw.statistics_["n_samples"] == 100
            assert np.allclose(g_zw.predict(x[:50]), g_sub.predict(x[:50]), atol=1e-10)
            expected_scale = g_zw.statistics_["rss"] / max(100.0 - g_zw.edf_, 1.0)
            assert np.isclose(g_zw.scale_, expected_scale, rtol=1e-10)
            assert g_zw.scale_ < g_sub.scale_
            assert np.isfinite(g_zw.loglikelihood()) and np.isfinite(g_zw.aic())
        else:
            assert g_zw.statistics_["n_samples"] == 50
            assert np.isclose(g_zw.scale_, g_sub.scale_, rtol=1e-10)
            assert np.isclose(g_zw.loglikelihood(), g_sub.loglikelihood(), atol=1e-10)


def test_3d_predict_lam_reset_gamma_validation_and_docstrings():
    """Reject 3D predict inputs, reset is_fitted on lam mutation, validate gamma, and check _base docstrings."""
    import pathlib

    rng = np.random.default_rng(21)
    X = rng.uniform(0.0, 1.0, (40, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, 40)

    for LinCls, GamCls in ((EilersLinGAM, EilersGAMCore), (WoodLinGAM, WoodGAMCore)):
        gm = GamCls("s(0, k=5) + s(1, k=5)").fit(X, y)
        with pytest.raises(ValueError, match="1D or 2D"):
            gm.predict(np.ones((4, 2, 1)))

        lm = LinCls(n_splines=8).fit(X[:, 0], y)
        assert lm.is_fitted
        lm.lam = 5.0
        assert not lm.is_fitted

        for bad_gamma in (0.0, -1.5, np.nan):
            with pytest.raises(ValueError, match="gamma"):
                GamCls("s(0, k=5)").gridsearch(X[:, :1], y, gamma=bad_gamma)

    for bad_gamma in (0.0, -1.5, np.nan):
        with pytest.raises(ValueError, match="gamma"):
            WoodGAMCore("s(0, k=5)", gamma=bad_gamma)
        with pytest.raises(ValueError, match="gamma"):
            WoodLinGAM(k=6).gridsearch(X[:, 0], y, gamma=bad_gamma)

    base_bytes = pathlib.Path("src/magli/_base.py").read_bytes()
    assert b"\x07" not in base_bytes
    assert rb"\alpha" in base_bytes


def test_audit2_input_formula_and_zero_weight_validation():
    """Reject duplicate kwargs, non-finite lam/sp, 2D y/w, 3D partial_dependence, short predict, and ignore zero-weight outliers in knots."""
    from magli._formula import parse_formula

    with pytest.raises(ValueError, match="Duplicate keyword argument"):
        parse_formula("s(0, k=5, k=10)")

    for bad_lam in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            EilersLinGAM(lam=bad_lam)
        with pytest.raises(ValueError, match="finite and non-negative"):
            EilersGAMCore(f"s(0, lam={bad_lam})")
        with pytest.raises(ValueError, match="finite and non-negative"):
            WoodLinGAM(sp=bad_lam)
        wm = WoodLinGAM()
        with pytest.raises(ValueError, match="finite and non-negative"):
            wm.lam = bad_lam
        with pytest.raises(ValueError, match="finite and non-negative"):
            WoodGAMCore(f"s(0, sp={bad_lam})")
    with pytest.raises(ValueError, match="finite and non-negative"):
        EilersGAMCore("s(0, lam=1e400)")
    with pytest.raises(ValueError, match="finite and non-negative"):
        WoodGAMCore("s(0, sp=1e400)")

    x_1d = np.linspace(0.0, 1.0, 20)
    with pytest.raises(ValueError, match="1D"):
        EilersLinGAM().fit(x_1d, np.zeros((10, 2)))
    with pytest.raises(ValueError, match="1D"):
        WoodLinGAM().fit(x_1d, np.zeros(20), weights=np.ones((10, 2)))

    X2 = np.column_stack([x_1d, x_1d**2])
    y2 = x_1d + 0.5 * X2[:, 1]
    for GamCls in (EilersGAMCore, WoodGAMCore):
        gm = GamCls("s(0, k=5) + l(1)").fit(X2, y2)
        with pytest.raises(ValueError, match="1D or 2D"):
            gm.partial_dependence(0, np.ones((2, 2, 2)))
        with pytest.raises(ValueError, match="features"):
            gm.predict(np.ones((5, 1)))

    x_act = np.linspace(0.0, 1.0, 30)
    y_act = np.sin(2.0 * np.pi * x_act)
    x_zw = np.concatenate([x_act, [1000.0]])
    y_zw = np.concatenate([y_act, [9999.0]])
    w_zw = np.concatenate([np.ones(30), [0.0]])
    for backend, LinCls, kw in (("wood", WoodLinGAM, {"k": 8, "bs": "cr"}), ("eilers", EilersLinGAM, {"n_splines": 8})):
        m_act = LinCls(**kw).fit(x_act, y_act)
        m_zw = LinCls(**kw).fit(x_zw, y_zw, weights=w_zw)
        if backend == "wood":
            # mgcv compiles Wood bases/knots on all rows, including zero-weight rows.
            expected_knots = np.quantile(np.unique(x_zw), np.linspace(0.0, 1.0, 8))
            assert np.allclose(m_zw.knots_, expected_knots, atol=1e-12)
            assert m_zw.knots_[-1] == 1000.0
            assert not np.allclose(m_zw.predict(x_act), m_act.predict(x_act), atol=1e-6)
        else:
            assert np.allclose(m_zw.knots_, m_act.knots_, atol=1e-12)
            assert np.allclose(m_zw.predict(x_act), m_act.predict(x_act), atol=1e-10)


def test_audit3_univariate_guard_aliases_and_live_formula():
    """Verify LinGAM rejects multi-column X, conflicting aliases raise ValueError, and LinGAM.formula stays current."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 40)
    X2 = np.column_stack([x, rng.uniform(0.0, 1.0, 40)])
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 40)

    # 6. Multi-column X rejected by LinGAM.fit and LinGAM.gridsearch
    for LinCls in (EilersLinGAM, WoodLinGAM):
        with pytest.raises(ValueError, match="single-column"):
            LinCls().fit(X2, y)
        with pytest.raises(ValueError, match="single-column"):
            LinCls().gridsearch(X2, y, n_splines=[6, 8])

    # 8. Conflicting alias kwargs raise ValueError; single alias still works through gridsearch
    for GamCls in (EilersGAMCore, WoodGAMCore):
        for bad in (
            "s(0, k=6, n_splines=12)",
            "s(0, sp=0.1, lam=1.0)",
            "te(0, 1, k=4, n_splines=5)",
            "te(0, 1, sp=0.1, lam=1.0)",
        ):
            with pytest.raises(ValueError, match="Specify only one"):
                GamCls(bad)
        m_k = GamCls("s(0, k=8)").gridsearch(x[:, None], y, n_splines=[6, 8])
        assert m_k.is_fitted
        m_n = GamCls("s(0, n_splines=8)").gridsearch(x[:, None], y, n_splines=[6, 8])
        assert m_n.is_fitted

    # 9. LinGAM.formula and summary() reflect live hyperparameters after gridsearch and mutation
    el = EilersLinGAM(n_splines=10, lam=1.0).gridsearch(x, y, n_splines=[6, 8], lam=[0.01, 10.0])
    assert f"n_splines={el.n_splines}" in el.summary()
    assert f"lam={el.lam!r}" in el.summary()
    el.n_splines = 7
    assert "n_splines=7" in el.formula

    wl = WoodLinGAM(k=10).gridsearch(x, y, n_splines=[5, 7])
    assert f"k={wl.n_splines}" in wl.summary()
    wl.k = 9
    assert "k=9" in wl.formula


def test_lingam_conflicting_aliases_and_1d_feature_names():
    """Verify LinGAM rejects conflicting alias kwargs and 1D plot_decomposition honors feature_names on all axes."""
    for LinCls in (EilersLinGAM, WoodLinGAM):
        with pytest.raises(ValueError, match="Specify only one"):
            LinCls(n_splines=6, k=10)
        with pytest.raises(ValueError, match="Specify only one"):
            LinCls(lam=0.5, sp=1.0)

    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x)
    for GamCls in (EilersGAMCore, WoodGAMCore):
        m = GamCls("s(0, k=6)").fit(x, y)
        fig, axes = m.plot_decomposition(x, y, feature_names=["Temp"])
        assert axes[0].get_xlabel() == "Temp"
        assert axes[1].get_xlabel() == "Temp"
        plt.close(fig)

    assert "Scale est. (sd)" in EilersLinGAM().fit(x, y).summary()
    wood_summary = WoodLinGAM().fit(x, y).summary()
    assert "Scale est. =" in wood_summary and "Scale est. (var)" not in wood_summary
    assert "-REML =" in wood_summary


def test_audit6_validation_plot_guard_and_design_matrix_retention():
    """Verify strict int/bool validation, unfitted WoodLinGAM plot guard, and GAMCore memory retention."""
    bad_factories = [
        lambda: EilersGAMCore("s(0, k=10.5)"),
        lambda: EilersGAMCore("s(0, spline_order=2.5)"),
        lambda: EilersGAMCore("s(0, sp=True)"),
        lambda: EilersGAMCore("te(0, 1, k=5.5)"),
        lambda: EilersGAMCore("te(0, 1, k=[5, True])"),
        lambda: EilersGAMCore("l(0)", spline_order=0),
        lambda: EilersLinGAM(n_splines=10.5),
        lambda: EilersLinGAM(spline_order=True),
        lambda: EilersLinGAM(lam=False),
        lambda: WoodGAMCore("s(0, k=10.5)"),
        lambda: WoodGAMCore("s(0, sp=True)"),
        lambda: WoodGAMCore("te(0, 1, k=5.5)"),
        lambda: WoodGAMCore("te(0, 1, sp=[1.0, False])"),
        lambda: WoodGAMCore("s(0)", spline_order=1.5),
        lambda: WoodLinGAM(k=10.5),
        lambda: WoodLinGAM(sp=True),
        lambda: WoodLinGAM(spline_order=2.5),
    ]
    for factory in bad_factories:
        with pytest.raises(ValueError):
            factory()

    x = np.linspace(0.0, 1.0, 30)
    y = np.sin(2.0 * np.pi * x)
    with pytest.raises(RuntimeError, match="not fitted"):
        WoodLinGAM().plot_decomposition(x, y)

    for GamCls, LinCls in ((EilersGAMCore, EilersLinGAM), (WoodGAMCore, WoodLinGAM)):
        gm_fit = GamCls("s(0, k=6)").fit(x, y)
        gm_gs = GamCls("s(0)").gridsearch(x, y, n_splines=[6, 8])
        assert gm_fit._design_matrix_ is None
        assert gm_gs._design_matrix_ is None
        lg_fit = LinCls(k=6).fit(x, y)
        lg_gs = LinCls().gridsearch(x, y, n_splines=[6, 8])
        assert lg_fit.design_matrix_ is not None
        assert lg_gs.design_matrix_ is not None


def test_check_and_anova_both_backends():
    """Verify check() and anova() work cleanly on both Eilers and Wood backends."""
    rng = np.random.default_rng(19)
    n = 80
    X = rng.uniform(0.0, 1.0, (n, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0.0, 0.15, n)

    for GamCls in (EilersGAMCore, WoodGAMCore):
        m0 = GamCls("s(0, k=6)").fit(X, y)
        m1 = GamCls("s(0, k=6) + s(1, k=6)").fit(X, y)

        chk = m1.check(X, y, n_rep=100, seed=42, plot=True)
        assert len(chk["terms"]) == 2
        assert all(np.isfinite(chk["k_index"]))
        assert all(0.0 <= p <= 1.0 for p in chk["p_value"])
        assert "Basis dimension (k) checking results" in chk["summary"]
        plt.close("all")

        single = m0.anova()
        assert single["summary"] == m0.summary()
        assert "p_table" in single and "pTerms_table" in single and "s_table" in single
        an = m0.anova(m1)
        assert len(an["res_df"]) == 2
        assert an["deviance"][1] > 0.0
        assert an["f_stat"][1] > 1.0
        assert an["p_value"][1] < 0.05

        m_other = GamCls("s(0, k=6)").fit(X[:40], y[:40])
        with pytest.raises(ValueError, match="same number of observations"):
            m0.anova(m_other)

        X_int = rng.integers(0, 10, (80, 2))
        y_int = 8.0 * np.sin(X_int[:, 0] / 2.0) + rng.normal(0.0, 0.2, 80)
        m_int = GamCls("te(0, 1, k=4)").fit(X_int, y_int)
        c_int = m_int.check(X_int, y_int, n_rep=100, seed=0)
        c_flt = m_int.check(X_int.astype(float), y_int, n_rep=100, seed=0)
        assert np.isclose(c_int["k_index"][0], c_flt["k_index"][0], rtol=1e-12)
        assert c_int["p_value"][0] == c_flt["p_value"][0]


def test_audit7_validation_check_and_plots():
    """Verify strict gridsearch/check validation, <U32> & flat-te check(), and integer te(re, re) plot."""
    rng = np.random.default_rng(7)
    n = 80
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.1, n)
    X2 = np.column_stack([x0, x1])

    # 1. gridsearch rejects float k/n_splines and bool lam (including mixed lists) across both backends
    for LinCls, GamCls in ((EilersLinGAM, EilersGAMCore), (WoodLinGAM, WoodGAMCore)):
        for bad_k in ([6.7], [True, 6]):
            with pytest.raises(ValueError, match="integer"):
                LinCls().gridsearch(x0, y, n_splines=bad_k)
            with pytest.raises(ValueError, match="integer"):
                GamCls("s(0)").gridsearch(x0[:, None], y, n_splines=bad_k)
        for bad_lam in ([True], [False, 1.0]):
            with pytest.raises(ValueError, match="finite and non-negative"):
                LinCls().gridsearch(x0, y, n_splines=[6], lam=bad_lam)
            if GamCls is EilersGAMCore:
                with pytest.raises(ValueError, match="finite and non-negative"):
                    GamCls("s(0)").gridsearch(x0[:, None], y, lam=bad_lam)

    # 2. check() rejects float/bool subsample & n_rep, works on <U32> arrays, and flags flat-te waves
    cats = np.tile(["a", "b"], n // 2)
    X_u = np.column_stack([cats, x0, x1])
    y_u = (cats == "b").astype(float) + np.sin(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * x1) + rng.normal(0.0, 0.1, n)
    for GamCls in (EilersGAMCore, WoodGAMCore):
        m_u = GamCls("f(0) + te(1, 2, k=4)").fit(X_u, y_u)
        for bad_kw in ({"subsample": 10.5}, {"n_rep": 10.5}, {"subsample": True}, {"n_rep": False}):
            with pytest.raises(ValueError):
                m_u.check(X_u, y_u, **bad_kw)
        chk = m_u.check(X_u, y_u, n_rep=100, seed=0)
        assert np.isfinite(chk["k_index"][0]) and np.isfinite(chk["p_value"][0])

    y_wave = np.sin(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * x1)
    m_flat = EilersGAMCore("te(0, 1, n_splines=4, lam=1e12)").fit(X2, y_wave)
    chk_flat = m_flat.check(X2, y_wave, n_rep=200, seed=0)
    assert chk_flat["k_index"][0] < 0.85 and chk_flat["p_value"][0] < 0.01

    # 3. Integer-coded te(re, re) uses imshow discrete heatmap; te(cr, re) check() returns NaN; te(by=) title shows by; _expand_per_axis accepts 0-D ndarray
    from magli._validation import _expand_per_axis
    assert _expand_per_axis(np.array(5), 2, "k") == [5, 5]

    X_re2 = np.column_stack([np.tile([0, 1, 2], n // 3 + 1)[:n], np.repeat([10, 20, 30], n // 3 + 1)[:n]])
    y_re2 = X_re2[:, 0] + 0.1 * X_re2[:, 1] + rng.normal(0.0, 0.1, n)
    m_re2 = WoodGAMCore("te(0, 1, bs=['re', 're'], k=[3, 3])").fit(X_re2, y_re2)
    chk_re2 = m_re2.check(X_re2, y_re2, n_rep=50, seed=0)
    assert np.isnan(chk_re2["k_index"][0]) and np.isnan(chk_re2["p_value"][0])
    fig, axes = m_re2.plot_decomposition(X_re2, y_re2)
    assert len(axes[1].images) == 1
    assert axes[1].images[0].get_array().shape == (3, 3)
    plt.close(fig)

    X3 = np.column_stack([x0, x1, rng.uniform(0.5, 1.5, n)])
    m_teby = WoodGAMCore("te(0, 1, bs='cr', k=4, by=2)").fit(X3, y)
    fig_tb, axes_tb = m_teby.plot_decomposition(X3, y, n_grid=20)
    assert "by=2" in axes_tb[1].get_title()
    plt.close(fig_tb)


def test_audit11_edge_case_validation():
    """Verify audit-11 input-validation, constant-x, NaN, and formatting fixes without R."""
    from magli._base import _validate_weights, _validate_y
    from magli._validation import _require_nonneg_float

    rng = np.random.default_rng(11)
    n = 60
    x0, x1 = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)
    X2 = np.column_stack([x0, x1])
    y2 = np.sin(2.0 * np.pi * x0) + 0.5 * x1 + rng.normal(0.0, 0.1, n)
    xc = np.full(n, 3.0)
    yc = np.linspace(0.0, 1.0, n)

    for bad_sp in (1 + 5j, np.complex128(1 + 5j), np.complex128(1 + 0j)):
        with pytest.raises(ValueError, match="non-negative"):
            _require_nonneg_float(bad_sp, "sp")
        with pytest.raises(ValueError):
            WoodLinGAM(sp=bad_sp)
        with pytest.raises(ValueError):
            EilersLinGAM(lam=bad_sp)

    # Constant x in Eilers gives flat mean for finite inputs and propagates NaN.
    me_const = EilersLinGAM(n_splines=6, lam=1.0).fit(xc, yc)
    pred_const = me_const.predict(np.array([2.0, np.nan, 4.0]))
    assert np.allclose(pred_const[[0, 2]], np.mean(yc), atol=1e-10)
    assert np.isnan(pred_const[1])

    for bs in ("ps", "cp", "bs", "cr", "tp", "cc"):
        with pytest.raises(ValueError):
            WoodLinGAM(k=6, bs=bs).fit(xc, yc)

    for bs in ("ps", "bs"):
        m_list = WoodGAMCore(f"te(0, 1, bs='{bs}', k=5, knots=[0.0, 1.0])", method="REML").fit(X2, y2)
        m_arr = WoodGAMCore(f"te(0, 1, bs='{bs}', k=5, knots=([0.0, 1.0], [0.0, 1.0]))", method="REML").fit(X2, y2)
        assert np.allclose(m_list.predict(X2), m_arr.predict(X2), atol=1e-12)

    m_by = WoodGAMCore("s(0, by=1, bs='tp', k=8) + ti(0, 1, bs='cr', k=4)", method="REML").fit(X2, y2)
    with pytest.raises(ValueError, match="requires column"):
        m_by.partial_dependence(0, X2[:, :1])
    with pytest.raises(ValueError, match="requires column"):
        m_by.partial_dependence(1, X2[:, :1])

    y_obj_c = np.array([1 + 0j, *y2[1:]], dtype=object)
    with pytest.raises(ValueError, match="real-valued"):
        _validate_y(y_obj_c)
    with pytest.raises(ValueError, match="real-valued"):
        _validate_weights(np.array([1 + 0j, *np.ones(n - 1)], dtype=object), n)
    with pytest.raises(ValueError, match="real-valued"):
        m_by.check(X2, y_obj_c, n_rep=10, seed=0)

    _, lam_combos = EilersGAMCore("s(0) + s(1)")._build_combos(np.array([[0.1, 1.0], [0.1, 1.0]]), None)
    assert lam_combos == [(0.1, 1.0)]

    summary_lines = m_by.summary().splitlines()
    hdr_idx = summary_lines.index("Approximate significance of smooth terms:") + 1
    assert summary_lines[hdr_idx].startswith("          edf")
    assert "s(0,by=1)" in summary_lines[hdr_idx + 1]
    assert m_by.check(X2, y2, n_rep=20, seed=0)["terms"][0]["term"] == "s(0,by=1)"

    assert EilersGAMCore("s(0)", fit_intercept=1).fit_intercept is True
    assert EilersGAMCore("s(0)", fit_intercept=0).fit_intercept is False


def test_audit_object_complex_diag_r2_and_lingam_predict():
    """Verify object-array complex rejection, plot_diagnostics R2, and LinGAM.predict guard."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli._validation import _validate_xyw

    x = np.linspace(0.0, 1.0, 30)
    y = 2.0 * x + 1.0

    # Complex values inside object array raise ValueError
    X_obj_c = np.array([[1 + 2j]] * 5, dtype=object)
    with pytest.raises(ValueError, match="real-valued"):
        _validate_xyw(X_obj_c, np.arange(5, dtype=float))

    # plot_diagnostics title shows R2 computed on passed data, not training R2
    for LinCls in (WoodLinGAM, EilersLinGAM):
        m = LinCls(k=6).fit(x, y)
        y_bad = -y
        y_fit = m.predict(x)
        expected_r2 = 1.0 - float(np.sum((y_bad - y_fit) ** 2)) / float(np.sum((y_bad - y_bad.mean()) ** 2))
        fig, axes = m.plot_diagnostics(x, y_bad)
        title = axes[3].get_title()
        plt.close(fig)
        assert f"$R^2$={expected_r2:.3f}" in title

        # LinGAM.predict rejects multi-column 2D arrays just like fit()
        with pytest.raises(ValueError, match="1D or single-column"):
            m.predict(np.column_stack([x, x]))


def test_audit12_plotting_categories_and_validation():
    """Verify Findings 5, 6, and 7: integer category profiling and plotting input validation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    n = 60
    grp = rng.integers(0, 4, n)
    x1 = rng.uniform(0.0, 1.0, n)
    X = np.column_stack([grp, x1])
    y = grp * 0.5 + np.sin(2.0 * np.pi * x1) + rng.normal(0.0, 0.1, n)

    # Finding 5: integer f() / bs='re' columns are held at an observed level; continuous column is swept
    for formula, GamCls in (
        ("s(0, bs='re') + s(1, k=6)", WoodGAMCore),
        ("f(0, coding='dummy') + s(1, k=6)", WoodGAMCore),
        ("f(0, coding='dummy') + s(1, n_splines=6)", EilersGAMCore),
    ):
        m = GamCls(formula).fit(X, y)
        fig, axes = m.plot_decomposition(X, y, n_grid=50)
        assert axes[0].get_xlabel() == "x[1]"
        xdata = axes[0].lines[0].get_xdata()
        ydata = axes[0].lines[0].get_ydata()
        held = int(grp[int(np.argmin(np.abs(grp - float(np.median(grp)))))])
        assert held in np.unique(grp)
        expected = m.predict(np.column_stack([np.full(len(xdata), held), xdata]))
        assert np.allclose(ydata, expected, atol=1e-12)
        plt.close(fig)

    # All-categorical integer model plots discrete levels cleanly
    g2 = np.column_stack([rng.integers(0, 3, n), rng.integers(0, 3, n), rng.integers(0, 2, n)])
    y_g = g2[:, 0] * 0.4 + g2[:, 1] * 0.2 + rng.normal(0.0, 0.1, n)
    m_all_cat = WoodGAMCore("te(0, 1, 2, bs=['re', 're', 're'], k=[3, 3, 2])").fit(g2, y_g)
    fig_cat, axes_cat = m_all_cat.plot_decomposition(g2, y_g)
    assert len(axes_cat[0].lines) == 1
    assert len(axes_cat[0].lines[0].get_ydata()) == 3
    plt.close(fig_cat)

    # Finding 6: clear ValueError on bad shapes across all three plot functions
    m_w_l = WoodLinGAM(k=6).fit(x1, y)
    m_e_l = EilersLinGAM(n_splines=6).fit(x1, y)
    m_w_g = WoodGAMCore("s(0, k=4) + l(1)").fit(X, y)
    for m_l in (m_w_l, m_e_l):
        with pytest.raises(ValueError, match="1D or single-column"):
            m_l.plot_decomposition(X, y)
        with pytest.raises(ValueError, match="x length"):
            m_l.plot_decomposition(x1, y[:10])
        with pytest.raises(ValueError, match="1D or 2D"):
            m_l.plot_decomposition(x1.reshape(-1, 1, 1), y)
        with pytest.raises(ValueError, match="NaN or infinity"):
            m_l.plot_decomposition(np.r_[np.nan, x1[1:]], y)
        with pytest.raises(ValueError, match="real-valued"):
            m_l.plot_decomposition(x1 + 1j, y)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="1D or 2D"):
        m_w_g.plot_decomposition(np.zeros((5, 2, 2)), y[:5])
    with pytest.raises(ValueError, match="x length"):
        m_w_g.plot_decomposition(X, y[:10])
    with pytest.raises(ValueError, match="NaN or infinity"):
        m_w_g.plot_decomposition(X_nan, y)
    with pytest.raises(ValueError, match="real-valued"):
        m_w_g.plot_decomposition(X + 1j, y)
    with pytest.raises(ValueError, match="x length"):
        m_w_g.plot_diagnostics(X, y[:10])
    with pytest.raises(ValueError, match="non-empty"):
        m_w_g.plot_diagnostics(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError, match="NaN or infinity"):
        m_w_g.plot_diagnostics(X_nan, y)
    with pytest.raises(ValueError, match="real-valued"):
        m_w_g.plot_diagnostics(X + 1j, y)


def test_ponytail_audit_regression_fixes():
    """Regression checks for all 15 audit fixes."""
    import warnings

    from scipy import stats

    rng = np.random.default_rng(123)
    x = np.linspace(0.0, 1.0, 50)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 50)
    X2 = np.column_stack([x, x**2])

    # 1. Eilers summary() prints sd (not variance) next to "Scale est. (sd) =".
    em = EilersLinGAM(n_splines=8, lam=1.0).fit(x, y)
    assert f"Scale est. (sd) = {em.scale_:.4f}" in em.summary()

    # 2. Eilers summary_dict(dispersion=...) recomputes smooth Chi.sq and p-value.
    em_d1 = em.summary_dict(dispersion=0.5)["s_table"][0]
    em_d2 = em.summary_dict(dispersion=1.0)["s_table"][0]
    assert np.isnan(em_d1["f"]) and np.isnan(em_d2["f"])
    assert np.isclose(em_d1["chi_sq"], 2.0 * em_d2["chi_sq"], rtol=1e-6)
    assert 0.0 <= em_d1["p_value"] <= 1.0

    # 3. LinGAM.plot_decomposition() with fit_intercept=False omits intercept bar and shift.
    for m0 in (
        EilersLinGAM(n_splines=6, lam=1.0, fit_intercept=False).fit(x, y),
        WoodLinGAM(k=6, bs="cr", fit_intercept=False).fit(x, y),
    ):
        fig, axes = (
            m0.plot_decomposition(x, y)
            if isinstance(m0, EilersLinGAM)
            else m0.plot_decomposition(x, y, show_weighted=True)
        )
        labels = [t.get_text() for t in axes[1].get_xticklabels()]
        assert "intercept" not in labels
        assert len(labels) == m0.n_coefs
        b_lines = [ln.get_ydata() for ln in axes[2].lines[: m0.n_coefs]]
        assert np.allclose(np.sum(b_lines, axis=0), m0.predict(np.linspace(x.min(), x.max(), 300)), atol=1e-10)
        plt.close(fig)

    # 4. Eilers fit() rolls back state when a refit fails.
    em_rb = EilersGAMCore("s(0, n_splines=6)").fit(x, y)
    pred_before = em_rb.predict(np.array([0.5]))[0]
    with pytest.raises(ValueError, match="offset length"):
        em_rb.fit(x + 10.0, y + 10.0, offset=np.array([1.0, 2.0]))
    assert np.isclose(em_rb.predict(np.array([0.5]))[0], pred_before, atol=1e-12)

    # 5. Eilers f(0) handles zero-weight rows with unseen categories in fit and gridsearch.
    x_cat = np.array(["a", "a", "b", "b", "c"], dtype=object)
    y_cat = np.array([1.0, 1.2, 2.0, 2.1, 9.0])
    w_cat = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    mc_fit = EilersGAMCore("f(0)").fit(x_cat, y_cat, weights=w_cat)
    mc_gs = EilersGAMCore("f(0)").gridsearch(x_cat, y_cat, lam=[0.1, 1.0], weights=w_cat)
    assert np.all(np.isfinite(mc_fit.coef_)) and np.all(np.isfinite(mc_gs.coef_))
    assert mc_fit.model_matrix().shape == (len(x_cat), len(mc_fit.coef_))
    assert np.all(np.isfinite(mc_fit.influence()))
    assert np.all(np.isfinite(mc_fit.cooks_distance()))
    assert np.all(np.isfinite(mc_fit.vcov(sandwich=True)))
    X_sf = np.column_stack([np.linspace(0.0, 1.0, len(x_cat)), x_cat])
    mc_sf = EilersGAMCore("s(0, n_splines=5) + f(1)").fit(X_sf, y_cat, weights=w_cat)
    assert mc_sf.concurvity().shape == (3, 2)

    # 6. anova(test='Chisq') on exact-fit (zero_scale) models returns NaN instead of ZeroDivisionError.
    y_exact = 2.0 * x + 1.0
    m_lin = WoodGAMCore("l(0)").fit(x, y_exact)
    m_sm = WoodGAMCore("s(0, k=6)").fit(x, y_exact)
    an_chi = m_lin.anova(m_sm, test="Chisq")
    assert np.isnan(an_chi["chisq"][1]) and np.isnan(an_chi["p_value"][1])

    # 7. Near-saturated Eilers summary_dict uses consistent residual_df for freq=False and freq=True.
    xs = np.linspace(0.0, 1.0, 6)
    ys = np.sin(2.0 * np.pi * xs) + np.array([0.1, -0.2, 0.15, -0.1, 0.05, -0.05])
    m_sat = EilersGAMCore("s(0, n_splines=6, lam=1e-4)").fit(xs, ys)
    res_df = m_sat.df_residual()
    assert 0.0 < res_df < 1.0
    for freq in (False, True):
        sd = m_sat.summary_dict(freq=freq)
        expected_p = 2.0 * stats.t.sf(abs(sd["p_t"][0]), df=res_df)
        assert np.isclose(sd["p_pv"][0], expected_p, rtol=1e-12, atol=1e-12)

    # 8. vcov(sandwich=True) returns zeros on exact fit and rejects dispersion=.
    assert np.all(m_sm.vcov(sandwich=True) == 0.0)
    wm = WoodGAMCore("s(0, k=8)").fit(x, y)
    with pytest.raises(ValueError, match="dispersion"):
        wm.vcov(sandwich=True, dispersion=1.0)

    # 9. LinGAM.model_matrix(X2) rejects multi-column input while model_matrix() works.
    wl = WoodLinGAM(k=6).fit(x, y)
    assert wl.model_matrix().shape == (len(x), wl.n_coefs + 1)
    with pytest.raises(ValueError, match="1D or single-column"):
        wl.model_matrix(X2)

    # 10. sp_vcov() no longer accepts dead edge_correct parameter.
    with pytest.raises(TypeError, match="edge_correct"):
        wm.sp_vcov(edge_correct=False)

    # 11. predict() warns once for unknown terms and warns for out-of-range integer exclude.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        wm.predict(x, type="terms", terms=["bogus"])
    assert sum("non-existent terms" in str(w.message) for w in rec) == 1
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        wm.predict(x, exclude=[99])
    assert sum("non-existent exclude terms" in str(w.message) for w in rec2) == 1
    with warnings.catch_warnings(record=True) as rec3:
        warnings.simplefilter("always")
        wm.predict(x, type="terms", terms=[])
    assert sum("non-existent terms" in str(w.message) for w in rec3) == 1
    with warnings.catch_warnings(record=True) as rec4:
        warnings.simplefilter("always")
        wm.predict(x, exclude=[])
    assert not any("non-existent" in str(w.message) for w in rec4)

    # 12. Wood REML optimizer diagnostics keep hess and hessian_positive_definite without hess_profile.
    opt = wm.statistics_["optimizer"]
    assert "hess_profile" not in opt
    assert opt["hess"] is not None
    assert opt["hessian_positive_definite"] is True


