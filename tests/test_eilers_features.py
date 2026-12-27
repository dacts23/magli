"""Tests for Eilers-Marx features: extrapolation, constraints, validation, and pyGAM parity."""

import numpy as np
import pytest
from scipy import stats

from magli.eilers import GAMCore, LinGAM
from magli.eilers._bspline import b_spline_basis
from magli.wood import GAMCore as WoodGAMCore
from magli.wood import LinGAM as WoodLinGAM


def test_bspline_linear_extrapolation():
    """Verify that predictions extrapolate linearly beyond the edge knots."""
    np.random.seed(42)
    x = np.linspace(0.0, 1.0, 50)
    y = 2.0 * x + 1.0

    m = LinGAM(n_splines=6, lam=1.0)
    m.fit(x, y)

    x_extrap = np.array([-0.5, -0.2, 1.2, 1.5])
    preds = m.predict(x_extrap)

    assert np.all(np.isfinite(preds))
    slope_right = (preds[3] - preds[2]) / 0.3
    slope_left = (preds[1] - preds[0]) / 0.3
    assert np.isclose(slope_right, 2.0, atol=0.1)
    assert np.isclose(slope_left, 2.0, atol=0.1)


def test_nan_input_validation():
    """Verify that NaN and inf values raise ValueError across both backends."""
    x = np.array([0.1, 0.2, np.nan, 0.4])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    for LinCls, GamCls in ((LinGAM, GAMCore), (WoodLinGAM, WoodGAMCore)):
        m = LinCls()
        with pytest.raises(ValueError, match="Input data contains NaN or infinity"):
            m.fit(x, y)

        g = GamCls("s(0)")
        with pytest.raises(ValueError, match="Input data contains NaN or infinity"):
            g.fit(x.reshape(-1, 1), y)

    x_inf = np.array([0.1, 0.2, np.inf, 0.4])
    for LinCls in (LinGAM, WoodLinGAM):
        m = LinCls()
        with pytest.raises(ValueError, match="Input data contains NaN or infinity"):
            m.fit(x_inf, y)


def test_deviance_explained_accuracy():
    """Verify that deviance_explained strictly matches 1 - RSS / TSS."""
    np.random.seed(42)
    x = np.linspace(0, 1, 80)
    y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.1, 80)

    m = LinGAM(n_splines=10, lam=0.1)
    m.fit(x, y)

    tss = np.sum((y - np.mean(y)) ** 2)
    expected_r2 = 1.0 - m.statistics_["rss"] / tss
    assert np.isclose(m.deviance_explained(), expected_r2, atol=1e-7)

    g = GAMCore("s(0, n_splines=10)")
    g.fit(x.reshape(-1, 1), y)
    expected_r2_g = 1.0 - g.statistics_["rss"] / tss
    assert np.isclose(g.deviance_explained(), expected_r2_g, atol=1e-7)


def test_eilers_gridsearch_diagonal_and_design_space():
    """Verify that GAMCore gridsearch in Eilers-Marx backend searches diagonal and custom design spaces."""
    np.random.seed(42)
    n = 100
    X = np.random.uniform(-1, 1, (n, 3))
    y = np.sin(np.pi * X[:, 0]) + 0.5 * (X[:, 1] ** 2) + 1.2 * X[:, 2] + np.random.normal(0, 0.2, n)

    g = GAMCore("s(0, n_splines=10) + s(1, n_splines=8) + l(2)")
    g.gridsearch(X, y)
    assert g.is_fitted
    assert g._terms[0].n_splines == 10
    assert g._terms[1].n_splines == 8
    assert g._terms[2].lam == 0.0
    assert g._terms[0].lam == g._terms[1].lam

    custom_lams = np.array([
        [0.01, 10.0],
        [1.0, 0.1],
        [5.0, 5.0],
    ])
    g2 = GAMCore("s(0) + s(1)")
    g2.gridsearch(X, y, lam_grids=custom_lams)
    assert g2.is_fitted
    found_row = any(
        np.allclose([g2._terms[0].lam, g2._terms[1].lam], row)
        for row in custom_lams
    )
    assert found_row

    g3 = GAMCore("s(0) + s(1)")
    g3.gridsearch(X, y, lam=np.logspace(-2, 2, 5), n_jobs=2)
    assert g3.is_fitted

    m = LinGAM()
    m.gridsearch(X[:, 0], y, lam=[0.01, 1.0], n_splines=[6, 8], n_jobs=-1)
    assert m.is_fitted


def test_periodic_bspline_partition_of_unity_and_continuity():
    """Verify periodic B-spline wraps k columns, sums to 1, and satisfies B(0) == B(1)."""
    x = np.linspace(0.0, 1.0, 101)
    B = b_spline_basis(x, edge_knots=np.array([0.0, 1.0]), n_splines=10, spline_order=3, periodic=True)
    assert B.shape == (101, 7)
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-14)
    assert np.allclose(B[0], B[-1], atol=1e-14)


def test_directional_shape_constraints_enforced():
    """Verify mono_inc, mono_dec, convex, and concave enforce their target shapes on non-conforming data."""
    np.random.seed(42)
    x = np.linspace(0.0, 1.0, 80)
    y = np.sin(2.0 * np.pi * x) + np.random.normal(0.0, 0.1, 80)
    xg = np.linspace(0.0, 1.0, 200)

    p_inc = LinGAM(n_splines=12, lam=0.6, constraint="mono_inc").fit(x, y).predict(xg)
    p_dec = LinGAM(n_splines=12, lam=0.6, constraint="mono_dec").fit(x, y).predict(xg)
    p_cvx = LinGAM(n_splines=12, lam=0.6, constraint="convex").fit(x, y).predict(xg)
    p_ccv = LinGAM(n_splines=12, lam=0.6, constraint="concave").fit(x, y).predict(xg)

    assert np.min(np.diff(p_inc)) >= -1e-6
    assert np.max(np.diff(p_dec)) <= 1e-6
    assert np.min(np.diff(p_cvx, n=2)) >= -1e-5
    assert np.max(np.diff(p_ccv, n=2)) <= 1e-5
    assert not np.allclose(p_inc, p_dec)
    assert not np.allclose(p_cvx, p_ccv)


def test_eilers_vs_pygam_parity():
    """Verify exact numerical parity against pyGAM for unconstrained and constrained splines."""
    pygam = pytest.importorskip("pygam")
    np.random.seed(42)
    x = np.linspace(0.0, 1.0, 60)
    y = np.sin(2.0 * np.pi * x) + np.random.normal(0.0, 0.15, 60)

    pg = pygam.LinearGAM(pygam.s(0, n_splines=10, lam=0.6, spline_order=3), fit_intercept=True).fit(x, y)
    eg = LinGAM(n_splines=10, lam=0.6, spline_order=3).fit(x, y)

    assert np.allclose(eg.predict(x), pg.predict(x), atol=1e-12)
    assert np.isclose(eg.statistics_["edof"], pg.statistics_["edof"], atol=1e-12)
    assert np.isclose(eg.statistics_["scale"], pg.statistics_["scale"], atol=1e-12)
    assert np.isclose(eg.statistics_["GCV"], pg.statistics_["GCV"], atol=1e-12)
    assert np.allclose(eg.statistics_["cov"], pg.statistics_["cov"], atol=1e-12)

    for c_pg, c_mg in [
        ("monotonic_inc", "mono_inc"),
        ("monotonic_dec", "mono_dec"),
        ("convex", "convex"),
        ("concave", "concave"),
    ]:
        pg_c = pygam.LinearGAM(
            pygam.s(0, n_splines=10, lam=0.6, constraints=c_pg), fit_intercept=True
        ).fit(x, y)
        eg_c = LinGAM(n_splines=10, lam=0.6, constraint=c_mg).fit(x, y)
        assert np.allclose(eg_c.predict(x), pg_c.predict(x), atol=1e-6)
        assert np.isclose(eg_c.statistics_["edof"], pg_c.statistics_["edof"], atol=1e-5)


def test_eilers_n_less_than_m_and_custom_gamma():
    """Verify solve_pirls and GAMCore in the n < m regime and custom gamma preservation."""
    np.random.seed(42)
    x = np.linspace(0.0, 1.0, 12)
    y = np.sin(2.0 * np.pi * x)

    m = LinGAM(n_splines=20, lam=1.0).fit(x, y)
    X = m.design_matrix_
    P = m._build_penalty()
    eps = np.finfo(float).eps
    beta_exact = np.linalg.solve(X.T @ X + P + np.sqrt(eps) * np.eye(X.shape[1]), X.T @ y)

    assert np.allclose(m.predict(x), X @ beta_exact, atol=1e-12)
    assert np.allclose(m.coef_, beta_exact, atol=1e-7)
    assert len(m.statistics_["edof_per_coef"]) == X.shape[1]

    m_gs = LinGAM().gridsearch(x, y, lam=[0.1, 1.0], n_splines=[8], gamma=2.0)
    n = len(x)
    rss = m_gs.statistics_["rss"]
    edof = m_gs.statistics_["edof"]
    assert np.isclose(m_gs.statistics_["GCV"], (n * rss) / max(n - 2.0 * edof, 1.0) ** 2, atol=1e-12)


def test_weighted_loglikelihood_includes_log_weights():
    """Verify Gaussian loglikelihood includes 0.5 * sum(log(w)) when observation weights are used."""
    np.random.seed(42)
    x = np.linspace(0.0, 1.0, 50)
    y = np.sin(2.0 * np.pi * x) + np.random.normal(0.0, 0.1, 50)
    w = np.linspace(0.5, 2.0, 50)

    for backend, LinCls in (("eilers", LinGAM), ("wood", WoodLinGAM)):
        m = LinCls(n_splines=8).fit(x, y, weights=w)
        mu = m.predict(x)
        s = m.statistics_["scale"]
        # wood follows mgcv: logLik uses the ML scale rss/n, not the REML/GCV scale estimate
        sigma = np.sqrt(np.sum(w * (y - mu) ** 2) / len(y)) if backend == "wood" else s
        expected_ll = float(np.sum(stats.norm.logpdf(y, loc=mu, scale=sigma / np.sqrt(w))))
        assert np.isclose(m.loglikelihood(), expected_ll, atol=1e-10)


def test_eilers_edof_per_coef_and_wood_summary_pvalues():
    """Verify coefficient-space edof_per_coef, Wood (2013) p-values, and .summary() in Eilers."""
    rng = np.random.default_rng(42)
    n = 120
    X = rng.uniform(0.0, 1.0, (n, 3))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 1.5 * X[:, 2] + rng.normal(0.0, 0.2, n)

    g = GAMCore("s(0, n_splines=10, lam=2.0) + s(1, n_splines=10, lam=50.0) + l(2)").fit(X, y)
    X_mat = g._build_model_matrix(X)
    P = g._build_penalty()
    eps = np.finfo(float).eps
    F_exact = np.linalg.solve(X_mat.T @ X_mat + P + np.sqrt(eps) * np.eye(X_mat.shape[1]), X_mat.T @ X_mat)

    assert np.allclose(g.statistics_["edof_per_coef"], np.diag(F_exact), atol=1e-12)
    assert g.statistics_["p_values_per_term"][0] < 1e-6
    assert g.statistics_["p_values_per_term"][1] > 0.05
    assert g.statistics_["p_values_per_term"][2] < 1e-6

    s_out = g.summary()
    assert "Approximate significance of smooth terms:" in s_out
    assert "Parametric coefficients:" in s_out
    assert "GCV =" in s_out

    m_lin = LinGAM(n_splines=10, lam=1.0).fit(X[:, 0], y)
    assert "Approximate significance of smooth terms:" in m_lin.summary()


def test_eilers_constrained_small_scale():
    """Verify scale-aware convergence in _solve_constrained when y has tiny magnitude."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 60)
    y = 1e-6 * (np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 60))
    xg = np.linspace(0.0, 1.0, 150)

    p_inc = LinGAM(n_splines=10, lam=0.6, constraint="mono_inc").fit(x, y).predict(xg)
    assert np.min(np.diff(p_inc)) >= -1e-12


def test_eilers_huge_lam_and_gridsearch_flat_and_tensor_orders():
    """Verify huge lam does not raise LinAlgError, and gridsearch handles flat lists and per-marginal tensor orders."""
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 60)
    y = 2.0 * x + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 60)

    # 1. Huge lam in solve_pirls without LinAlgError
    for lam_val in (1e8, 1e12):
        m = LinGAM(n_splines=12, lam=lam_val).fit(x, y)
        pred = m.predict(x)
        assert np.all(np.isfinite(pred))

    X = rng.uniform(0.0, 1.0, (60, 2))
    y2 = np.sin(np.pi * X[:, 0]) + 1.5 * X[:, 1] + rng.normal(0.0, 0.1, 60)

    # 2. Flat list n_splines on mixed smooth + linear model
    g1 = GAMCore("s(0) + l(1)").gridsearch(X, y2, n_splines=[6, 8, 10])
    assert g1._terms[0].n_splines in (6, 8, 10)

    # 3. Flat list lam on 1-slot smooth model
    g2 = GAMCore("s(0, n_splines=10)").gridsearch(X[:, :1], y2, lam=[0.1, 1.0, 10.0])
    assert g2._terms[0].lam in (0.1, 1.0, 10.0)

    # 4. Flat list lam sweeps each value jointly across searched terms (linear unsearched keeps 0.0)
    X_fac = np.column_stack([rng.integers(0, 3, 60), X[:, 1]]).astype(float)
    g3 = GAMCore("f(0) + l(1)").gridsearch(X_fac, y2, lam=[0.01, 100.0])
    assert g3._terms[0].lam == 100.0
    assert g3._terms[1].lam == 0.0

    g3_ss = GAMCore("s(0) + s(1)").gridsearch(X, y2, lam=[0.01, 100.0])
    assert g3_ss._terms[0].lam == g3_ss._terms[1].lam
    assert g3_ss._terms[0].lam in (0.01, 100.0)

    # 5. te() marginal spline_order=(3, 1) allows k=2 on the second marginal
    g4 = GAMCore("te(0, 1, n_splines=(5, 4), spline_order=(3, 1))").gridsearch(
        X, y2, n_splines=[[4, 5], [2, 3]], lam=[0.1, 1.0]
    )
    assert g4._terms[0].n_splines_per[1] in (2, 3)


def test_eilers_constrained_and_high_lam_noise_pvalues():
    """Shape-constrained and large-lam Eilers models preserve SVD Vp so noise p-values stay non-significant."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 100)
    y_noise = rng.normal(0.0, 1.0, 100)

    m_con = LinGAM(n_splines=10, lam=1.0, constraint="mono_inc").fit(x, y_noise)
    assert m_con.statistics_["p_values_per_term"][0] > 0.05
    assert np.all(np.isfinite(m_con.statistics_["Vp"]))
    assert np.linalg.norm(m_con.statistics_["Vp"]) > 1.0

    m_hi = LinGAM(n_splines=10, lam=1e8).fit(x, y_noise)
    assert m_hi.statistics_["p_values_per_term"][0] > 0.05


def test_eilers_gridsearch_partial_validation_and_parallel():
    """Verify Eilers partial grid pinning, validation, tuple/tensor/linear handling, and parallel lam search."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, (60, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, 60)

    g_part = GAMCore("s(0, n_splines=6) + s(1, n_splines=6)").gridsearch(
        X, y, n_splines=[[8, 10], [12, 14]], search_terms=[0]
    )
    assert g_part._terms[0].n_splines in (8, 10)
    assert g_part._terms[1].n_splines == 6

    for bad_kwargs in (
        {"lam": [-5.0, -1.0]},
        {"lam": np.array([])},
        {"lam": [[]]},
        {"n_splines": np.array([])},
    ):
        with pytest.raises(ValueError):
            GAMCore("s(0)").gridsearch(X[:, :1], y, **bad_kwargs)

    g_tup = GAMCore("s(0) + s(1)").gridsearch(X, y, lam=([0.1, 1.0], [0.5, 5.0]))
    assert g_tup.is_fitted

    g_te = GAMCore("te(0, 1, n_splines=4, lam=1.0)").gridsearch(X, y, lam=[0.01, 10.0])
    assert g_te._terms[0].lam == g_te._terms[0].lam_per[0]

    g_l = GAMCore("l(0, lam=1000.0)").fit(X[:, :1], y)
    assert g_l.statistics_["edf_per_term"][0] < 0.1

    g_p1 = GAMCore("s(0) + s(1)").gridsearch(X, y, lam=np.logspace(-2, 2, 5), n_jobs=1)
    g_p2 = GAMCore("s(0) + s(1)").gridsearch(X, y, lam=np.logspace(-2, 2, 5), n_jobs=2)
    assert np.allclose(g_p1.coef_, g_p2.coef_)

    with pytest.raises(ValueError, match="Unrecognised kwargs"):
        GAMCore("l(0, k=10)")
    with pytest.raises(ValueError, match="Unrecognised kwargs"):
        GAMCore("f(0, spline_order=2)")


def test_eilers_audit2_2d_lam_pinning():
    """Verify 2D lam array respects search_terms pinning."""
    rng = np.random.default_rng(31)
    X = rng.uniform(0.0, 1.0, (60, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, 60)

    m = GAMCore("s(0, lam=0.5) + s(1, lam=5.0)").gridsearch(
        X, y, search_terms=[0], lam=np.array([[0.1, 99.0], [1.0, 99.0]])
    )
    assert m._terms[0].lam in (0.1, 1.0)
    assert m._terms[1].lam == 5.0


def test_eilers_audit_weighted_constraints_periodic_k_and_nested_grids():
    """Verify weighted shape constraints scale-invariance, periodic b_spline_basis guard, and nested grid length check."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 80)
    y_sin = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 80)
    xg = np.linspace(0.0, 1.0, 200)

    m_hi = LinGAM(n_splines=12, lam=0.6, constraint="mono_inc").fit(
        x, y_sin, weights=np.full(len(x), 1e8)
    )
    assert np.min(np.diff(m_hi.predict(xg))) >= -1e-6

    m_hi_gs = LinGAM(n_splines=12, constraint="mono_inc").gridsearch(
        x, y_sin, n_splines=[10, 12], lam=[0.6], weights=np.full(len(x), 1e8)
    )
    assert np.min(np.diff(m_hi_gs.predict(xg))) >= -1e-6

    y_nonmono = 2.0 * x + 0.5 * np.sin(4.0 * np.pi * x)
    m_unit = LinGAM(n_splines=12, lam=0.6, constraint="mono_inc").fit(x, y_nonmono)
    m_low = LinGAM(n_splines=12, lam=0.6 * 1e-3, constraint="mono_inc").fit(
        x, y_nonmono, weights=np.full(len(x), 1e-3)
    )
    assert np.allclose(m_low.predict(xg), m_unit.predict(xg), atol=2e-5)
    m_vlow = LinGAM(n_splines=12, lam=0.6 * 1e-6, constraint="mono_inc").fit(
        x, y_nonmono, weights=np.full(len(x), 1e-6)
    )
    assert m_vlow.deviance_explained() > 0.85

    with pytest.raises(ValueError, match="at least 6"):
        b_spline_basis(
            x, n_splines=5, spline_order=3, edge_knots=np.array([0.0, 1.0]), periodic=True
        )

    X2 = rng.uniform(0.0, 1.0, (50, 2))
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + X2[:, 1]
    with pytest.raises(ValueError, match="slots"):
        GAMCore("s(0) + s(1)").gridsearch(X2, y2, n_splines=[[6, 8]])


def test_eilers_audit4_offset_cancellation_gcv_saturation_and_nested_lam():
    """Verify gridsearch stability under large y offset, GCV inf on saturation, and length-1 nested lam checks."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 100)
    y0 = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 100)

    m0 = LinGAM().gridsearch(x, y0, lam=np.logspace(-3, 3, 11), n_splines=[6, 10, 14])
    mb = LinGAM().gridsearch(x, y0 + 1e8, lam=np.logspace(-3, 3, 11), n_splines=[6, 10, 14])
    assert mb.n_splines == m0.n_splines
    assert mb.lam == pytest.approx(m0.lam)
    m_direct = LinGAM(n_splines=m0.n_splines, lam=m0.lam).fit(x, y0 + 1e8)
    assert np.allclose(mb.predict(x), m_direct.predict(x), atol=1e-10)

    x15 = np.linspace(0.0, 1.0, 15)
    y15 = np.sin(2.0 * np.pi * x15) + rng.normal(0.0, 0.3, 15)
    m_sat = LinGAM(n_splines=15, lam=1e-8).fit(x15, y15)
    assert np.isinf(m_sat.statistics_["GCV"])
    m_gs = LinGAM().gridsearch(x15, y15, n_splines=[5, 8, 15], lam=[1e-8, 1e-3, 0.1, 1.0, 10.0])
    assert not (m_gs.n_splines == 15 and m_gs.lam == 1e-8)

    X2 = rng.uniform(0.0, 1.0, (50, 2))
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + X2[:, 1]
    with pytest.raises(ValueError, match="slots"):
        GAMCore("s(0) + s(1)").gridsearch(X2, y2, lam=[[0.1, 1.0]])
    m_pin = GAMCore("s(0) + s(1, lam=5.0)").gridsearch(X2, y2, lam=[[0.1, 1.0]], search_terms=[0])
    assert m_pin._terms[0].lam in (0.1, 1.0)
    assert m_pin._terms[1].lam == 5.0


def test_audit5_eilers_no_intercept_constraints_and_compact_qr_tests():
    """Verify shape constraints with fit_intercept=False and compact-QR term tests in Eilers GAMCore."""
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 40)

    # 1. Shape constraints work with fit_intercept=False
    y_dec = -2.0 * x + 1.0 + rng.normal(0.0, 0.05, 40)
    m_mono = GAMCore("s(0, n_splines=8, constraint='mono_inc')", fit_intercept=False).fit(x, y_dec)
    preds_mono = m_mono.predict(np.linspace(0.0, 1.0, 100))
    assert np.all(np.diff(preds_mono) >= -1e-6)
    assert np.all(np.isfinite(m_mono.statistics_["p_values_per_term"]))
    assert "s(0)" in m_mono.summary()

    y_conc = -4.0 * (x - 0.5) ** 2 + 1.0 + rng.normal(0.0, 0.05, 40)
    m_conv = GAMCore("s(0, n_splines=8, constraint='convex')", fit_intercept=False).fit(x, y_conc)
    preds_conv = m_conv.predict(np.linspace(0.0, 1.0, 100))
    assert np.all(np.diff(preds_conv, n=2) >= -1e-6)
    assert np.all(np.isfinite(m_conv.statistics_["f_stat_per_term"]))

    # 2. Multi-term weighted/unweighted compact-QR term tests (with and without intercept)
    X2 = rng.uniform(0.0, 1.0, (120, 2))
    y_sig = np.sin(2.0 * np.pi * X2[:, 0]) + rng.normal(0.0, 0.15, 120)
    w = rng.uniform(0.5, 2.0, 120)
    for fit_int in (True, False):
        for w_in in (None, w):
            m = GAMCore("s(0, n_splines=8) + s(1, n_splines=8)", fit_intercept=fit_int).fit(X2, y_sig, weights=w_in)
            pvals = m.statistics_["p_values_per_term"]
            assert pvals[0] < 1e-6
            assert pvals[1] > 0.05


def test_solve_pirls_direct():
    """Verify public solve_pirls() directly for n > m, n < m, and large lam."""
    from magli.eilers import solve_pirls
    from magli.eilers._bspline import b_spline_basis
    from magli.eilers._penalty import second_diff_penalty

    rng = np.random.default_rng(13)
    ridge = np.sqrt(np.finfo(float).eps)
    for n, k, lam in ((60, 8, 1.0), (8, 14, 2.0), (40, 10, 1e10)):
        x = np.linspace(0.0, 1.0, n)
        y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
        X = np.column_stack([b_spline_basis(x, k, 3, np.array([0.0, 1.0])), np.ones(n)])
        P = np.zeros((k + 1, k + 1))
        P[:k, :k] = second_diff_penalty(k, lam)
        beta, U1, B_solve = solve_pirls(X, y, P)
        assert beta.shape == (k + 1,)
        assert U1.shape == (min(n, k + 1), k + 1)
        assert np.allclose(B_solve @ y, beta, atol=1e-12)
        if lam < 1e6:
            assert np.allclose((X.T @ X + P + ridge * np.eye(k + 1)) @ beta, X.T @ y, atol=1e-8)


def test_audit8_constrained_gridsearch_and_tiny_scale():
    """Verify Cholesky constrained gridsearch parity/determinism and tiny-scale eilers F-test."""
    import warnings

    rng = np.random.default_rng(42)
    n = 150
    X = np.column_stack([rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)])
    y = 2.0 * np.log1p(5.0 * X[:, 0]) - 1.5 * X[:, 1] ** 2 + rng.normal(0.0, 0.2, n)

    f = "s(0, constraint='mono_inc') + s(1, constraint='concave')"
    m1 = GAMCore(f).gridsearch(X, y, lam=[0.1, 1.0, 10.0], n_splines=[7, 10], n_jobs=1)
    m2 = GAMCore(f).gridsearch(X, y, lam=[0.1, 1.0, 10.0], n_splines=[7, 10], n_jobs=2)
    assert np.allclose(m1.coef_, m2.coef_, atol=1e-12)
    assert np.isclose(m1.statistics_["GCV"], m2.statistics_["GCV"], rtol=1e-12)

    m_ref = GAMCore(
        f"s(0, n_splines={m1._terms[0].n_splines}, lam={m1._terms[0].lam}, constraint='mono_inc') + "
        f"s(1, n_splines={m1._terms[1].n_splines}, lam={m1._terms[1].lam}, constraint='concave')"
    ).fit(X, y)
    assert np.allclose(m1.coef_, m_ref.coef_, atol=1e-10)
    assert np.isclose(m1.statistics_["GCV"], m_ref.statistics_["GCV"], rtol=1e-10)

    # Tiny-scale signal no longer produces NaN F-statistic in wood_test_stat
    x = np.linspace(0.0, 1.0, 50)
    y_sig = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        m_unit = LinGAM(n_splines=8, lam=0.1).fit(x, y_sig)
        m_tiny = LinGAM(n_splines=8, lam=0.1).fit(x, y_sig * 1e-155)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.isfinite(m_tiny.statistics_["f_stat_per_term"][0])
    assert np.isclose(m_tiny.statistics_["f_stat_per_term"][0], m_unit.statistics_["f_stat_per_term"][0], rtol=1e-6)
    assert np.isclose(m_tiny.statistics_["p_values_per_term"][0], m_unit.statistics_["p_values_per_term"][0], atol=1e-6)

    # Ill-conditioned collinear constrained gridsearch & non-finite Cholesky fallback parity with SVD
    from magli.eilers._gam import (
        _assemble_penalty_from_bases,
        _precompute_penalty_bases,
        _solve_constrained,
        _solve_constrained_grid,
    )

    x_ill = rng.uniform(0.0, 1.0, 120)
    X_ill = np.column_stack([x_ill, x_ill + rng.normal(0.0, 1e-3, 120)])
    y_ill = np.sin(2.0 * np.pi * x_ill) + rng.normal(0.0, 0.1, 120)
    eg_ill = GAMCore("s(0, n_splines=15, constraint='mono_inc') + s(1, n_splines=15)").fit(X_ill, y_ill)
    X_d = eg_ill._build_model_matrix(X_ill)
    Q_ill, R_ill = np.linalg.qr(X_d)
    qty_ill = Q_ill.T @ y_ill
    RtR_ill, Rt_qty_ill = R_ill.T @ R_ill, R_ill.T @ qty_ill
    bases_ill, m_ill = _precompute_penalty_bases(eg_ill._terms, True)
    slices_ill = [b[1] for b in bases_ill]
    P_ill, B_ill = np.zeros((m_ill, m_ill)), np.empty((m_ill, m_ill))
    for lam_val in (1e-4, 1.0, 1e8, 1e14):
        _assemble_penalty_from_bases(bases_ill, (lam_val, lam_val), m_ill, out=P_ill)
        c_g, edf_g = _solve_constrained_grid(R_ill, RtR_ill, Rt_qty_ill, qty_ill, P_ill, eg_ill._terms, slices_ill, True, B_ill)
        c_s, U1_s, _, _ = _solve_constrained(R_ill, qty_ill, P_ill, eg_ill._terms, slices_ill, True)
        assert np.allclose(X_d @ c_g, X_d @ c_s, atol=5e-5)
        assert np.isclose(edf_g, float(np.sum(U1_s**2)), atol=5e-4)

    # Non-finite Cholesky output triggers single-path SVD fallback cleanly
    c_fb, edf_fb = _solve_constrained_grid(
        R_ill, RtR_ill, np.full_like(Rt_qty_ill, np.nan), qty_ill,
        P_ill, eg_ill._terms, slices_ill, True, B_ill,
    )
    c_s, U1_s, _, _ = _solve_constrained(R_ill, qty_ill, P_ill, eg_ill._terms, slices_ill, True)
    assert np.all(np.isfinite(c_fb)) and np.allclose(c_fb, c_s, atol=1e-12)
    assert np.isclose(edf_fb, float(np.sum(U1_s**2)), atol=1e-12)


def test_audit_fixes_edf_aliases_njobs_and_periodic_inf():
    """Verify lam=0 no-intercept EDF, alias conflict errors, n_jobs checks, and periodic inf."""
    import warnings

    from magli.eilers._bspline import b_spline_basis

    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x)

    # Constrained lam=0 with fit_intercept=False uses real EDF instead of raw q
    m_c = GAMCore("s(0, n_splines=10, lam=0.0, constraint='mono_inc')", fit_intercept=False).fit(x, -x)
    assert np.isclose(m_c.statistics_["edf_per_term"][0], m_c.statistics_["edof"], atol=1e-6)
    assert m_c.statistics_["edf_per_term"][0] < 2.0

    # Rank-deficient tensor lam=0 with fit_intercept=False uses real EDF
    X_col = np.column_stack([x, 1.0 - x])
    m_te = GAMCore("te(0, 1, n_splines=5, lam=0.0)", fit_intercept=False).fit(X_col, y)
    assert np.isclose(m_te.statistics_["edf_per_term"][0], m_te.statistics_["edof"], atol=1e-6)
    assert m_te.statistics_["edf_per_term"][0] < 15.0

    # Conflicting alias kwargs give clear error; explicit None alias is ignored
    with pytest.raises(ValueError, match="Specify only one"):
        GAMCore("s(0)").gridsearch(x, y, lam=[0.1], lam_grids=[1.0])
    with pytest.raises(ValueError, match="Specify only one"):
        GAMCore("s(0)").gridsearch(x, y, n_splines=[6], n_splines_grids=[8])
    GAMCore("s(0)").gridsearch(x, y, lam=[0.1], lam_grids=None, n_splines=[6], n_splines_grids=None)

    # Constant domain propagates both nan and inf as non-finite
    const_out = b_spline_basis(np.array([5.0, np.nan, np.inf, -np.inf]), 6, 3, np.array([5.0, 5.0]))
    assert np.all(np.isfinite(const_out[0]))
    assert np.all(np.isnan(const_out[1:]))

    # Invalid n_jobs raises instead of silently clamping
    for bad_nj in (0, -2, 1.5):
        with pytest.raises(ValueError):
            GAMCore("s(0)").gridsearch(x, y, lam=[0.1, 1.0], n_jobs=bad_nj)

    # Periodic B-spline on inf returns NaN with no RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = b_spline_basis(np.array([np.inf]), 8, 3, np.array([0.0, 1.0]), periodic=True)
    assert np.all(np.isnan(out))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_audit12_eilers_gridsearch_fallback_and_dedup():
    """Verify Findings 2 and 8: SVD fallback on ill-conditioned grids and 1D lam deduplication."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 80)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.2, 80)

    # Finding 2: huge lam triggers Cholesky fallback; SVD fallback picks lam=1e20 matching fit()
    m_small = LinGAM(n_splines=10, lam=0.01).fit(x, y)
    m_huge = LinGAM(n_splines=10, lam=1e20).fit(x, y)
    m_gs = LinGAM(n_splines=10).gridsearch(x, y, lam=[0.01, 1e20])
    assert m_huge.statistics_["GCV"] < m_small.statistics_["GCV"]
    assert m_gs.lam == 1e20
    assert np.isclose(m_gs.edf_, m_huge.edf_, atol=1e-6)
    assert np.allclose(m_gs.predict(x), m_huge.predict(x), atol=1e-6)

    # Finding 2: 1e12-scale collinear linear columns match direct fit()
    rng2 = np.random.default_rng(7)
    X_col = np.column_stack([rng2.uniform(0.0, 1.0, 80), rng2.uniform(1.0, 2.0, 80) * 1e12, np.zeros(80)])
    X_col[:, 2] = X_col[:, 1]
    y_col = np.sin(2.0 * np.pi * X_col[:, 0]) + 1e-12 * X_col[:, 1] + rng2.normal(0.0, 0.05, 80)
    m_col_fit = GAMCore("s(0, n_splines=10, lam=0.1) + l(1) + l(2)").fit(X_col, y_col)
    m_col_gs = GAMCore("s(0, n_splines=10) + l(1) + l(2)").gridsearch(X_col, y_col, lam=[1e-3, 0.1, 100.0])
    assert np.isclose(m_col_gs.statistics_["GCV"], m_col_fit.statistics_["GCV"], rtol=1e-3) or m_col_gs.statistics_["GCV"] < m_col_fit.statistics_["GCV"]

    # Finding 8: 1D lam_combos are deduplicated (duplicates and empty search_terms)
    _, combos_dup = GAMCore("s(0) + s(1)")._build_combos([0.1, 0.1, 1.0, 0.1], None)
    assert combos_dup == [(0.1, 0.1), (1.0, 1.0)]
    _, combos_empty = GAMCore("s(0) + l(1)")._build_combos(None, None, search_terms=[])
    assert len(combos_empty) == 1


def test_audit13_eilers_constrained_gridsearch_fallback():
    """Verify Fixes 4 and 5: guarded Cholesky + SVD fallback in shape-constrained gridsearch."""
    rng = np.random.default_rng(7)
    n = 80
    x0 = rng.uniform(0.0, 1.0, n)
    x1_base = rng.uniform(1.0, 2.0, n)
    y_col = 2.0 * x0 + 0.5 * x1_base + rng.normal(0.0, 0.05, n)

    for scale in (1e8, 1e12):
        X_col = np.column_stack([x0, x1_base * scale, x1_base * scale])
        m_gs = GAMCore("s(0, n_splines=10, constraint='mono_inc') + l(1) + l(2)").gridsearch(
            X_col, y_col, lam=[1e-3, 0.1, 100.0]
        )
        m_fit = GAMCore(
            f"s(0, n_splines=10, lam={m_gs._terms[0].lam}, constraint='mono_inc') + l(1) + l(2)"
        ).fit(X_col, y_col)
        assert np.allclose(m_gs.predict(X_col), m_fit.predict(X_col), atol=1e-8)
        assert np.isclose(m_gs.edf_, m_fit.edf_, atol=1e-8)
        assert np.isclose(m_gs.statistics_["GCV"], m_fit.statistics_["GCV"], atol=1e-8)
        grid = np.linspace(0.0, 1.0, 100)
        pdep = m_gs.partial_dependence(0, grid)
        assert np.all(np.diff(pdep) >= -1e-6)

    x_lin = np.linspace(0.0, 1.0, n)
    y_inc = 2.0 * x_lin + 1.0 + rng.normal(0.0, 0.2, n)
    m_small = LinGAM(n_splines=10, lam=0.01, constraint="mono_inc").fit(x_lin, y_inc)
    m_huge = LinGAM(n_splines=10, lam=1e14, constraint="mono_inc").fit(x_lin, y_inc)
    m_gs_lin = LinGAM(n_splines=10, constraint="mono_inc").gridsearch(x_lin, y_inc, lam=[0.01, 1e14])
    assert m_huge.statistics_["GCV"] < m_small.statistics_["GCV"]
    assert m_gs_lin.lam == 1e14
    assert np.allclose(m_gs_lin.predict(x_lin), m_huge.predict(x_lin), atol=1e-6)
    assert np.isclose(m_gs_lin.edf_, m_huge.edf_, atol=1e-6)









