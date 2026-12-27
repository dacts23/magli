"""Tests for all Wood basis families: tp, ts, cr, cs, cc, ps, cp, bs, re, and te."""

import numpy as np
import pytest

from magli.wood import GAMCore, LinGAM


@pytest.mark.parametrize("basis", ["tp", "ts", "cr", "cs", "cc", "ps", "cp", "bs", "re"])
def test_all_univariate_bases(basis):
    """Test that every basis can fit, predict, and compute intervals without error."""
    np.random.seed(123)
    n = 60
    if basis == "re":
        # Categorical covariate for random effect
        x = np.random.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n)
        y = 2.0 * x + np.random.normal(0, 0.2, n)
        x_test = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    else:
        x = np.linspace(0, 1, n)
        y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.1, n)
        x_test = np.linspace(0.05, 0.95, 25)

    model = LinGAM(k=8, bs=basis, method="REML")
    model.fit(x, y)
    assert model.is_fitted
    assert model.coef_ is not None

    preds = model.predict(x_test)
    assert preds.shape == (len(x_test),)
    assert np.all(np.isfinite(preds))

    ci = model.confidence_intervals(x_test)
    pi = model.prediction_intervals(x_test)
    assert ci.shape == (len(x_test), 2)
    assert pi.shape == (len(x_test), 2)
    assert np.all(ci[:, 0] <= ci[:, 1])
    assert np.all(pi[:, 0] <= pi[:, 1])

    # Summary
    s = model.summary()
    assert isinstance(s, str)
    assert "Parametric coefficients" in s
    assert "Approximate significance of smooth terms" in s


def test_tensor_product_basis():
    """Test 2D tensor product te(0, 1) interaction term."""
    np.random.seed(42)
    n = 100
    x0 = np.random.uniform(0, 1, n)
    x1 = np.random.uniform(0, 1, n)
    X = np.column_stack([x0, x1])
    y = np.sin(np.pi * x0) * np.cos(np.pi * x1) + np.random.normal(0, 0.05, n)

    gam = GAMCore("te(0, 1, bs='cr', k=4)")
    gam.fit(X, y)
    assert gam.is_fitted

    preds = gam.predict(X[:10])
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))

    ci = gam.confidence_intervals(X[:10])
    assert ci.shape == (10, 2)
    assert np.all(ci[:, 0] <= ci[:, 1])


def test_periodic_constraint():
    """Test periodic smooth term constraint='periodic' and cyclic P-spline 'cp'."""
    np.random.seed(42)
    n = 60
    x = np.linspace(0, 2 * np.pi, n)
    y = np.sin(x) + np.random.normal(0, 0.1, n)

    for m in (LinGAM(k=8, constraint="periodic"), LinGAM(k=8, bs="cp")):
        m.fit(x, y)
        assert m.is_fitted
        pred_0 = m.predict([0.0])[0]
        pred_2pi = m.predict([2 * np.pi])[0]
        assert np.isclose(pred_0, pred_2pi, atol=1e-6)


def test_ts_shrinks_null_space():
    from magli.wood._smooths import build_tp_basis

    x = np.linspace(0, 1, 50)
    _, [S_tp], _ = build_tp_basis(x, k=8, shrink=False)
    _, [S_ts], _ = build_tp_basis(x, k=8, shrink=True)
    ev_tp = np.linalg.eigvalsh(S_tp)
    ev_ts = np.linalg.eigvalsh(S_ts)
    assert np.allclose(ev_tp[:2], 0.0, atol=1e-12)
    assert np.allclose(ev_ts[:2], ev_tp[2] * 0.1, rtol=1e-6)
    assert np.allclose(ev_ts[2:], ev_tp[2:], rtol=1e-6)


def test_gcv_method():
    """Test GCV.Cp smoothing parameter estimation method."""
    np.random.seed(42)
    x = np.linspace(0, 1, 80)
    y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.1, 80)

    m = LinGAM(k=10, bs="cr", method="GCV.Cp")
    m.fit(x, y)
    assert m.is_fitted
    assert m.statistics_["method"] == "GCV.CP"
    assert m.statistics_["score"] > 0


def test_multi_penalty_reml_and_gcv():
    """Verify multi-penalty REML and GCV optimization across disjoint and overlapping penalties."""
    np.random.seed(42)
    n = 80
    X = np.random.uniform(0, 1, (n, 3))
    y = np.sin(2 * np.pi * X[:, 0]) + np.cos(2 * np.pi * X[:, 1]) + np.random.normal(0, 0.08, n)

    for method in ("REML", "GCV.Cp"):
        gam = GAMCore("s(0, bs='cr', k=8) + te(1, 2, bs='cr', k=5)", method=method).fit(X, y)
        assert gam.is_fitted
        assert len(gam.statistics_["sp"]) == 3
        assert gam.deviance_explained() > 0.9
        # x2 is pure noise so its smoothing parameter should be much larger than x1's
        assert gam.statistics_["sp"][2] > gam.statistics_["sp"][1] * 10
        assert np.allclose(gam.predict(X), gam.predict(X + 0.0))


def test_wood_constraint_validation():
    """Wood honors only 'periodic' (via a cyclic basis); other constraints raise, as LinGAM does."""
    with pytest.raises(ValueError, match="Unsupported constraint 'mono_inc'"):
        GAMCore("s(0, constraint='mono_inc', k=8)")
    with pytest.raises(ValueError, match="Unsupported constraint 'nonsense'"):
        GAMCore("s(0, constraint='nonsense', k=8)")
    assert GAMCore("s(0, constraint='periodic', bs='cr', k=8)")._terms[0].bs == "cc"
    assert GAMCore("s(0, constraint='periodic', bs='cp', k=8)")._terms[0].bs == "cp"


def test_m_option_validated_and_coerced():
    """m raises for bases that ignore it; int and list forms match R mgcv rules on ps/cp/bs."""
    from magli.wood._smooths import build_smooth_basis

    x = np.linspace(0, 1, 50)
    with pytest.raises(ValueError, match="m must be 2"):
        build_smooth_basis(x, bs="tp", k=8, m=3)
    with pytest.raises(ValueError, match="m is not supported"):
        build_smooth_basis(x, bs="cr", k=8, m=2)
    Xa, [Sa], _ = build_smooth_basis(x, bs="ps", k=8, m=(2, 1))
    Xb, [Sb], _ = build_smooth_basis(x, bs="ps", k=8, m=[2, 1])
    Xp1, [Sp1], _ = build_smooth_basis(x, bs="ps", k=8, m=(1, 1))
    Xc1, [Sc1], _ = build_smooth_basis(x, bs="ps", k=8, m=1)
    assert np.allclose(Xa, Xb)
    assert np.allclose(Sa, Sb)
    assert np.allclose(Xp1, Xc1)
    assert np.allclose(Sp1, Sc1)
    Xbs_tup, [Sbs_tup], _ = build_smooth_basis(x, bs="bs", k=8, m=(2, 1))
    Xbs_int, [Sbs_int], _ = build_smooth_basis(x, bs="bs", k=8, m=2)
    assert np.allclose(Xbs_tup, Xbs_int)
    assert np.allclose(Sbs_tup, Sbs_int)
    with pytest.raises(ValueError, match="m must be non-negative"):
        build_smooth_basis(x, bs="ps", k=8, m=-1)
    with pytest.raises(ValueError, match="m must be a non-negative"):
        build_smooth_basis(x, bs="ps", k=8, m=[1, 2, 3])


def test_engine_drops_stale_aic_keys():
    """fit_wood_engine no longer returns old-definition aic/bic/loglik; GAMCore.aic() is the one AIC."""
    from magli.wood._optimizer import fit_wood_engine

    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (60, 2))
    y = np.sin(3 * X[:, 0]) + rng.normal(0, 0.1, 60)
    gam = GAMCore("s(0, bs='cr', k=8)")
    gam._compile(X)
    gam._compute_coef_slices()
    Xm = gam._build_model_matrix(X)
    P = np.zeros((Xm.shape[1],) * 2)
    n_c = gam._terms[0].n_coefs
    P[:n_c, :n_c] = gam._terms[0].build_penalties()[0]
    res = fit_wood_engine(X=Xm, y=y, S_list=[P], coef_slices=gam._coef_slices)
    assert not {"aic", "bic", "loglik"} & res.keys()


def test_ti_pure_interaction():
    """ti() excludes main effects: (k-1)^2 coefs, full-rank alongside s(0)+s(1)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (400, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 2 * X[:, 0] * X[:, 1] + rng.normal(0, 0.1, 400)
    gam = GAMCore("s(0, bs='cr', k=8) + s(1, bs='cr', k=8) + ti(0, 1, bs='cr', k=5)").fit(X, y)
    ti = gam._terms[2]
    assert ti.n_coefs == 16
    D = gam._build_model_matrix(gam._reshape_x(X))
    assert np.linalg.matrix_rank(D) == D.shape[1]  # no collinearity with s(0)+s(1)
    assert np.all(np.isfinite(gam.predict(X)))
    assert "ti(0,1)" in gam.summary()


@pytest.mark.parametrize("basis", ["ps", "bs", "cp"])
def test_nan_prediction_propagates_for_bspline_bases(basis):
    """NaN inputs produce NaN predictions instead of zero for ps/bs/cp bases."""
    x = np.linspace(0, 1, 40)
    y = np.sin(2 * np.pi * x) + 1.5
    m = GAMCore(f"s(0, bs='{basis}', k=8)").fit(x, y)
    preds = m.predict(np.array([0.2, np.nan, 0.8]))
    assert np.isfinite(preds[0])
    assert np.isnan(preds[1])
    assert np.isfinite(preds[2])


def test_tensor_mismatched_sequence_lengths_raise():
    """Tensor product validates sequence length of m and knots against d."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (50, 3))
    y = rng.normal(size=50)
    with pytest.raises(ValueError, match="length"):
        GAMCore("te(0, 1, 2, bs='ps', m=(2, 1))").fit(X, y)


@pytest.mark.parametrize("basis", ["cc"])
def test_cyclic_bases_reject_small_k(basis):
    """cc raises when k is too small; cp k=3 is valid in mgcv and covered separately."""
    x = np.linspace(0, 1, 30)
    y = np.sin(2 * np.pi * x)
    with pytest.raises(ValueError):
        LinGAM(n_splines=3, bs=basis).fit(x, y)


def test_wood_scale_invariance_tiny_y_and_tiny_collinear_x():
    """Wood REML and linear solver remain invariant on tiny y/x and collinear large-scale inputs."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 100)

    m_ref = LinGAM(k=10, bs="cr", method="REML").fit(x, y)
    m_sm = LinGAM(k=10, bs="cr", method="REML").fit(x, y * 1e-6)
    assert np.isclose(m_sm.lam, m_ref.lam, rtol=1e-4)
    assert np.isclose(m_sm.edf_, m_ref.edf_, atol=1e-4)
    assert np.max(np.abs(m_sm.predict(x) / 1e-6 - m_ref.predict(x))) < 1e-5

    y_lin_sm = (2.0 * x + 1.0 + rng.normal(0.0, 0.05, 100)) * 1e-8
    m_lsm = GAMCore("l(0)").fit(x, y_lin_sm)
    p_line = next(ln for ln in m_lsm.summary().splitlines() if ln.strip().startswith("l(0)"))
    assert float(p_line.split()[-1]) < 1e-6

    x_tiny = x * 1e-7
    y_tiny = 2.0 * x_tiny + 1.0 + rng.normal(0.0, 1e-10, 100)
    assert np.isclose(GAMCore("l(0)").fit(x_tiny, y_tiny).coef_[0], 2.0, atol=1e-3)

    X_col = np.column_stack([x * 1e8, x * 1e8])
    m_col = GAMCore("l(0) + l(1)").fit(X_col, 2.0 * x)
    assert np.allclose(m_col.predict(X_col), 2.0 * x, atol=1e-6)


def test_wood_chunked_tp_matches_direct():
    """Chunked thin-plate spline evaluation (> 2048 rows) matches the full direct matrix product."""
    from magli.wood._smooths import _eta_1d, build_tp_basis, predict_smooth_basis

    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 1.0, 2500)
    X_tp, _, meta = build_tp_basis(x, k=8)
    direct = _eta_1d((x - meta["shift"])[:, None] - meta["Xu"][None, :]) @ meta["UkZ"]
    T_new = np.column_stack([np.ones(len(x)), x - meta["shift"]])
    expected = np.column_stack([direct, T_new]) / meta["col_rms"][None, :]
    assert np.allclose(X_tp, expected, atol=1e-12)
    assert np.allclose(predict_smooth_basis(x, meta), expected, atol=1e-12)


def test_wood_basis_k_m_and_knots_validation():
    """ps/cp/bs reject invalid k, m, wrong-length knots, and unsorted/duplicate knots."""
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x)

    for formula in (
        "s(0, bs='ps', k=3)",
        "s(0, bs='cp', k=4, m=(4, 2))",
        "s(0, bs='cp', k=4, m=(2, 5))",
        "s(0, bs='bs', k=3)",
        "s(0, bs='ps', k=5, knots=[0.0, 0.2, 0.5, 0.8, 1.0])",
        "s(0, bs='bs', k=5, knots=[0.0, 0.2, 0.5, 0.8, 1.0])",
        "s(0, bs='cr', k=5, knots=[1.0, 0.5, 0.2, 0.8, 0.0])",
        "s(0, bs='cr', k=5, knots=[0.0, 0.0, 0.5, 0.8, 1.0])",
        "s(0, bs='cc', k=5, knots=[1.0, 0.5, 0.2, 0.8, 0.0])",
    ):
        with pytest.raises(ValueError):
            GAMCore(formula).fit(x, y)


def test_wood_formula_kwargs_onehot_order_and_re_cases():
    """Validate l()/f() kwargs, term-order-independent one-hot, uppercase RE, and re/gridsearch edge cases."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with pytest.raises(ValueError, match="Unrecognised kwargs"):
        GAMCore("l(0, sp=10.0)")
    with pytest.raises(ValueError, match="Unrecognised kwargs"):
        GAMCore("f(0, by=1)")

    X_str = np.array(
        [["a", 0.1], ["b", 0.2], ["a", 0.4], ["b", 0.6], ["a", 0.8], ["b", 0.9]],
        dtype=object,
    )
    y_str = np.array([1.0, 2.0, 1.5, 2.5, 1.8, 2.9])

    m_fs = GAMCore("f(0, coding='one-hot') + s(1, bs='cr', k=4)", fit_intercept=False).fit(X_str, y_str)
    m_sf = GAMCore("s(1, bs='cr', k=4) + f(0, coding='one-hot')", fit_intercept=False).fit(X_str, y_str)
    assert np.allclose(m_fs.predict(X_str), m_sf.predict(X_str), atol=1e-10)

    m_re_lc = GAMCore("s(0, bs='re') + s(1, bs='cr', k=4)", fit_intercept=False)
    m_re_uc = GAMCore("s(0, bs='RE') + s(1, bs='cr', k=4)", fit_intercept=False)
    assert [t.absorb_cons for t in m_re_lc._terms] == [t.absorb_cons for t in m_re_uc._terms]

    fig, _ = LinGAM(bs="re").fit(X_str[:, 0], y_str).plot_decomposition(X_str[:, 0], y_str)
    plt.close(fig)

    g_re = GAMCore("s(0, bs='re') + s(1, bs='cr')").gridsearch(X_str, y_str, n_splines_grids=[[4, 5]])
    assert g_re.is_fitted and g_re._terms[1].k in (4, 5)

    rng = np.random.default_rng(13)
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 40)
    lg = LinGAM(bs="cr").gridsearch(x, y, n_splines=[6, 8], lam=[0.01, 1.0])
    assert lg.is_fitted and lg.lam in (0.01, 1.0)

    X2 = rng.uniform(0.0, 1.0, (50, 2))
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + 0.5 * X2[:, 1] + rng.normal(0.0, 0.1, 50)
    g_2d = GAMCore("s(0) + s(1)").gridsearch(X2, y2, n_splines_grids=np.array([[5, 6], [6, 7]]))
    g_mix = GAMCore("s(0) + s(1)").gridsearch(X2, y2, n_splines_grids=[5, [6, 7]])
    assert g_2d.is_fitted and g_mix.is_fitted and g_mix._terms[0].k == 5


def test_wood_audit2_optimizer_re_and_knots_guards():
    """Verify _init_rho terminates on extreme scale ratios, wood_re_test zero scale, tp/ts/re knots rejection, RE gridsearch, and trimmed dict."""
    import warnings

    from magli.wood._optimizer import _init_rho, fit_wood_engine
    from magli.wood._smooths import build_smooth_basis

    rho = _init_rho(np.eye(5) * 1e200, [(0, 5)], [np.eye(5) * 1e-120], 1, [0], 5)
    assert np.all(np.isfinite(rho))

    x = np.linspace(0.0, 1.0, 20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        m0 = LinGAM(k=6, bs="ts", method="GCV").fit(x, np.zeros(20))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.isfinite(m0.statistics_["f_stat_per_term"][0])
    assert np.isfinite(m0.statistics_["p_values_per_term"][0])

    for bs in ("tp", "ts", "re"):
        vals = np.array(["a", "b", "c"]) if bs == "re" else x
        with pytest.raises(ValueError, match="knots is not supported"):
            build_smooth_basis(vals, bs=bs, k=5, knots=[0.1, 0.3, 0.5, 0.7, 0.9])

    g = np.repeat(["a", "b", "c", "d"], 10)
    y_re = np.repeat([0.0, 1.0, 2.0, 3.0], 10)
    calls = [0]
    orig_compile = LinGAM._compile

    def count_compile(self, x_in):
        calls[0] += 1
        return orig_compile(self, x_in)

    LinGAM._compile = count_compile
    try:
        m_re = LinGAM(bs="re").gridsearch(g, y_re, lam=[0.1, 1.0])
    finally:
        LinGAM._compile = orig_compile
    assert calls[0] == 1 and m_re.is_fitted

    X_eng = np.column_stack([np.ones(20), x])
    res = fit_wood_engine(X_eng, x, [])
    for removed in ("H_inv", "RtR", "edf1_per_coef"):
        assert removed not in res


def test_audit3_noiseless_pvalues_knots_sp0_and_gridsearch():
    """Verify fixes for noiseless p-values, fixed sp=0 REML, tp/ts knots_, fixed sp gridsearch, spline_order=1 bs, GCV score parity, and REML no-restart."""
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli.wood import _optimizer
    from magli.wood._tests import wood_re_test
    from test_wood_vs_r import RSCRIPT_PATH, run_r_gam

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 50)
    y_lin = 2.0 * x + 1.0

    # 1. Noiseless linear data gives p ~ 0 with no warnings; wood_re_test overflow gives p = 0
    for bs in ("cr", "bs"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            m = LinGAM(k=8, bs=bs, method="REML").fit(x, y_lin)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert m.statistics_["p_values_per_term"][0] < 1e-6

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        stat, pv, rk = wood_re_test(
            np.ones(4) * 1e10, np.eye(4), np.eye(4),
            np.eye(4) * 1e-308,
            scale=1e-305, start=0, end=4, res_df=40.0,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.isposinf(stat) and pv == 0.0 and rk == 4.0

    # 2. Fixed sp=0.0 excluded from REML log_det_S / M_p: zero-by term does not break other smooths, and te(sp=(0, None)) matches R mgcv
    X3 = np.column_stack([np.linspace(0.0, 1.0, 80), np.zeros(80), np.linspace(0.0, 1.0, 80)])
    y3 = np.sin(6.0 * np.pi * X3[:, 2]) + rng.normal(0.0, 0.05, 80)
    m_ref = GAMCore("s(2, bs='cr', k=15)").fit(X3, y3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        m_zby = GAMCore("s(0, by=1, bs='cr', k=6, sp=0.0) + s(2, bs='cr', k=15)").fit(X3, y3)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.isfinite(m_zby.statistics_["score"])
    assert np.isclose(m_zby.statistics_["rss"], m_ref.statistics_["rss"], rtol=1e-3)

    X2 = np.column_stack([np.linspace(0.0, 1.0, 60), rng.uniform(0.0, 1.0, 60)])
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + 0.5 * X2[:, 1] ** 2 + rng.normal(0.0, 0.1, 60)
    m_te0 = GAMCore("te(0, 1, bs='cr', k=4, sp=(0.0, None))", method="REML").fit(X2, y2)
    assert m_te0.statistics_["full_sp"][0] == 0.0
    assert len(m_te0.statistics_["sp"]) == 1
    if RSCRIPT_PATH:
        def fmt(a):
            return ",".join(f"{v:.15g}" for v in a)
        r = run_r_gam(
            f"suppressPackageStartupMessages({{library(mgcv); library(jsonlite)}})\n"
            f"d <- data.frame(x0=c({fmt(X2[:,0])}), x1=c({fmt(X2[:,1])}), y=c({fmt(y2)}))\n"
            f'm <- gam(y ~ te(x0, x1, bs="cr", k=4, fx=c(TRUE, FALSE)), data=d, method="REML")\n'
            f"cat(toJSON(list(sp=as.numeric(m$sp), edf=sum(m$edf), score=as.numeric(m$gcv.ubre), fit=as.numeric(fitted(m))), digits=14, auto_unbox=TRUE))\n"
        )
        assert np.isclose(m_te0.statistics_["sp"][0], r["sp"], rtol=1e-4)
        assert np.isclose(m_te0.edf_, r["edf"], atol=1e-5)
        assert np.isclose(m_te0.statistics_["score"], r["score"], atol=1e-6)
        assert np.max(np.abs(m_te0.predict(X2) - np.array(r["fit"]))) < 1e-6

    # 3. WoodLinGAM.knots_ unshifted for tp/ts and plot_decomposition x-axis stays near data
    x_hi = np.linspace(100.0, 200.0, 50)
    y_hi = np.sin(x_hi / 10.0)
    for bs in ("tp", "ts"):
        m_hi = LinGAM(k=8, bs=bs).fit(x_hi, y_hi)
        assert m_hi.knots_.min() >= 100.0 - 1e-12 and m_hi.knots_.max() <= 200.0 + 1e-12
    fig, axes = LinGAM(k=8, bs="tp").fit(x_hi, y_hi).plot_decomposition(x_hi, y_hi, show_weighted=True)
    assert axes[0].get_xlim()[0] > 50.0 and axes[2].get_xlim()[0] > 50.0
    plt.close(fig)

    # 4. WoodLinGAM.gridsearch preserves fixed sp when lam is omitted
    m_fsp = LinGAM(k=8, bs="cr", sp=0.5).gridsearch(x, np.sin(2.0 * np.pi * x), n_splines=[6, 8, 10])
    assert m_fsp.lam == pytest.approx(0.5)

    # 5. spline_order=1 works with bs='bs'
    m_bs1 = LinGAM(k=8, bs="bs", spline_order=1).fit(x, np.sin(2.0 * np.pi * x))
    g_bs1 = GAMCore("s(0, bs='bs', k=8)", spline_order=1).fit(x, np.sin(2.0 * np.pi * x))
    assert np.allclose(m_bs1.predict(x), g_bs1.predict(x), atol=1e-10)

    # 7. GCV score and statistics_['GCV'] agree even when n - gamma * edf < 1
    x10 = np.linspace(0.0, 1.0, 10)
    y10 = np.sin(4.0 * np.pi * x10) + rng.normal(0.0, 0.01, 10)
    m_gcv = LinGAM(k=9, bs="cr", sp=0.0, method="GCV", gamma=1.4).fit(x10, y10)
    assert np.isclose(m_gcv.statistics_["score"], m_gcv.statistics_["GCV"])

    # 10. REML with noise terms converging cleanly to upper bound does not run a second L-BFGS-B
    X_noise = rng.uniform(0.0, 1.0, (100, 3))
    y_noise = np.sin(2.0 * np.pi * X_noise[:, 0]) + rng.normal(0.0, 0.1, 100)
    calls = [0]
    first_opt = []
    orig_min = _optimizer.optimize.minimize

    def count_min(*args, **kwargs):
        calls[0] += 1
        res = orig_min(*args, **kwargs)
        if not first_opt:
            first_opt.append(res)
        return res

    _optimizer.optimize.minimize = count_min
    try:
        m_noise = GAMCore("s(0, k=8) + s(1, k=8) + s(2, k=8)", method="REML").fit(X_noise, y_noise)
    finally:
        _optimizer.optimize.minimize = orig_min
    assert m_noise.statistics_["edf_per_term"][1] < 2.0
    assert m_noise.statistics_["edf_per_term"][2] < 2.0
    opt0 = first_opt[0]
    if opt0.success and np.all(opt0.x > -14.9) and np.all(
        (opt0.x >= 24.9) | (np.abs(opt0.jac) <= 1e-6)
    ):
        assert calls[0] == 1

    # Deterministic upper-bound no-restart check (independent of SciPy L-BFGS-B build)
    from scipy.optimize import OptimizeResult

    calls[0] = 0

    def clean_upper_bound(*args, **kwargs):
        calls[0] += 1
        return OptimizeResult(
            x=np.array([25.0]),
            fun=0.0,
            jac=np.array([-1e-9]),
            success=True,
            nit=3,
            nfev=4,
            message="CONVERGENCE",
        )

    _optimizer.optimize.minimize = clean_upper_bound
    try:
        m_pure = GAMCore("s(0, k=8, bs='cr')", method="REML").fit(X_noise[:, :1], y_noise)
    finally:
        _optimizer.optimize.minimize = orig_min
    assert m_pure.statistics_["edf_per_term"][0] < 2.0
    assert calls[0] == 1


def test_wood_audit_reml_lam0_periodic_cp_and_gridsearch_aliases():
    """Verify REML gridsearch avoids lam=0.0 overfit, LinGAM preserves bs='cp', and conflicting gridsearch aliases raise."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 60)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, 60)

    m_gs = LinGAM(k=12, bs="cr", method="REML").gridsearch(
        x, y, n_splines=[12], lam=[0.0, 0.01, 0.1, 1.0, 10.0]
    )
    assert m_gs.lam > 0.0

    m_cp = LinGAM(k=8, bs="cp", constraint="periodic").fit(x, y)
    assert m_cp.bs == "cp"
    g_cp = GAMCore("s(0, k=8, bs='cp', constraint='periodic')").fit(x, y)
    assert np.allclose(m_cp.predict(x), g_cp.predict(x), atol=1e-12)
    m_cp_gs = LinGAM(k=8, bs="cp", constraint="periodic").gridsearch(x, y, n_splines=[7, 8])
    assert m_cp_gs.bs == "cp"

    with pytest.raises(ValueError, match="Specify only one"):
        GAMCore("s(0, bs='cr', k=8)").gridsearch(x, y, n_splines=[6, 8], k=[10, 12])


def test_wood_audit4_weights_gcv_tensor_re_tp_plot_liu2_and_method():
    """Verify scaled weights/by invariance, GCV saturation, te(cr, re) strings, tp weighted plot, _liu2, and method validation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    from magli.wood._optimizer import _eval_wood_criterion, _setup_penalties
    from magli.wood._tests import _liu2, _psum_chisq

    rng = np.random.default_rng(42)

    # 1. Constructor method validation (ML implemented in roadmap item 44)
    for bad in ("GACV.Cp", "foo"):
        with pytest.raises(ValueError, match="Unknown method"):
            GAMCore("s(0)", method=bad)
        with pytest.raises(ValueError, match="Unknown method"):
            LinGAM(method=bad)

    # 2. Weight-scale invariance (uniform 1e-8 / 1e12 and non-uniform w * 1e-8) & large by variable
    x50 = np.linspace(0.0, 1.0, 50)
    y50 = (np.sin(2.0 * np.pi * x50) + rng.normal(0.0, 0.2, 50)) * 1e4
    m_ref = LinGAM(k=10, bs="cr", method="REML").fit(x50, y50)
    for factor in (1e-8, 1e12):
        m_w = LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=np.full(50, factor))
        assert np.allclose(m_w.predict(x50), m_ref.predict(x50), atol=1e-4)
        assert np.isclose(m_w.edf_, m_ref.edf_, atol=1e-4)
        assert np.isclose(m_w.lam / factor, m_ref.lam, rtol=1e-3)

    w_var = rng.uniform(0.5, 2.0, 50)
    m_vw1 = LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=w_var)
    m_vw2 = LinGAM(k=10, bs="cr", method="REML").fit(x50, y50, weights=w_var * 1e-8)
    assert np.allclose(m_vw2.predict(x50), m_vw1.predict(x50), atol=1e-4)
    assert np.isclose(m_vw2.edf_, m_vw1.edf_, atol=1e-4)
    assert np.isclose(m_vw2.lam / 1e-8, m_vw1.lam, rtol=1e-3)
    assert np.isclose(m_vw2.loglikelihood(), m_vw1.loglikelihood(), atol=1e-4)

    m_fsp1 = LinGAM(k=10, bs="cr", sp=1.0).fit(x50, y50)
    m_fsp2 = LinGAM(k=10, bs="cr", sp=1e-8).fit(x50, y50, weights=np.full(50, 1e-8))
    assert np.allclose(m_fsp2.predict(x50), m_fsp1.predict(x50), atol=1e-8)
    assert np.isclose(m_fsp2.edf_, m_fsp1.edf_, atol=1e-8)

    z_unit = rng.uniform(1.0, 5.0, 50)
    y_by = np.sin(2.0 * np.pi * x50) * z_unit + rng.normal(0.0, 0.2, 50)
    m_by1 = GAMCore("s(0, by=1, bs='cr', k=8)").fit(np.column_stack([x50, z_unit]), y_by)
    m_by2 = GAMCore("s(0, by=1, bs='cr', k=8)").fit(np.column_stack([x50, z_unit * 1e6]), y_by)
    assert np.allclose(
        m_by2.predict(np.column_stack([x50, z_unit * 1e6])),
        m_by1.predict(np.column_stack([x50, z_unit])),
        atol=1e-4,
    )
    assert np.isclose(m_by2.edf_, m_by1.edf_, atol=1e-4)

    # 3. GCV saturation returns inf (not near-zero) and barrier gradient matches finite differences
    x15 = np.linspace(0.0, 1.0, 15)
    y15 = np.sin(2.0 * np.pi * x15) + rng.normal(0.0, 0.3, 15)
    m_gs = LinGAM(k=15, bs="cr", method="GCV", gamma=1.4).gridsearch(
        x15, y15, n_splines=[5, 8, 15], lam=[0.0, 1e-3, 1.0, 10.0]
    )
    assert m_gs.n_splines < 15 and m_gs.lam > 0.0

    X10 = rng.uniform(0.0, 1.0, (10, 2))
    y10 = np.sin(2.0 * np.pi * X10[:, 0]) + rng.normal(0.0, 0.2, 10)
    m_g10 = GAMCore("s(0, bs='cr', k=8) + s(1, bs='cr', k=8)", method="GCV", gamma=1.4).fit(X10, y10)
    assert m_g10.edf_ < 10.0 / 1.4
    assert np.isfinite(m_g10.statistics_["GCV"])

    Xd = m_g10._build_model_matrix(m_g10._reshape_x(X10))
    p_dim = Xd.shape[1]
    Q, R = np.linalg.qr(Xd)
    qty = Q.T @ y10
    S_list = []
    for i, tm in enumerate(m_g10._terms):
        s0, s1 = m_g10._coef_slices[i]
        for Psub in tm.build_penalties():
            Pf = np.zeros((p_dim, p_dim))
            Pf[s0:s1, s0:s1] = Psub
            S_list.append(Pf)
    pen = _setup_penalties(S_list, None, p_dim)
    rho_sat = np.array([-10.0, -10.0])
    _, grad_sat = _eval_wood_criterion(
        rho_sat, R, R.T @ R, R.T @ qty, qty, 0.0, 10, 0.0, "GCV", 1.4, pen, np.eye(p_dim), compute_grad=True
    )
    assert np.all(grad_sat < 0.0)  # pushes rho upward out of saturation

    # 4. te(cr, re) with string group labels
    X_tre = np.empty((40, 2), dtype=object)
    X_tre[:, 0] = np.linspace(0.0, 1.0, 40)
    X_tre[:, 1] = np.tile(["a", "b", "c", "d"], 10)
    y_tre = np.sin(2.0 * np.pi * X_tre[:, 0].astype(float)) + rng.normal(0.0, 0.1, 40)
    m_tre = GAMCore("te(0, 1, bs=['cr', 're'], k=[5, 4])").fit(X_tre, y_tre)
    assert np.all(np.isfinite(m_tre.predict(X_tre)))
    assert "te(0,1)" in m_tre.summary()
    fig_tre, axes_tre = m_tre.plot_decomposition(X_tre, y_tre)
    # 4 group curves + horizontal zero line, with non-zero curve variation
    assert len(axes_tre[1].lines) == 5
    assert max(np.max(np.abs(ln.get_ydata())) for ln in axes_tre[1].lines[:4]) > 0.1
    plt.close(fig_tre)

    # 5. Thin-plate weighted decomposition plot does not draw per-observation knot lines
    x200 = np.linspace(0.0, 1.0, 200)
    y200 = np.sin(2.0 * np.pi * x200) + rng.normal(0.0, 0.1, 200)
    fig, axes = LinGAM(k=8, bs="tp").fit(x200, y200).plot_decomposition(x200, y200, show_weighted=True)
    assert len(axes[0].lines) == 7
    plt.close(fig)

    # 6. Direct _liu2 tests for c3 > 0, c3 < 0, and c3 == 0
    l_pos, d_pos = np.array([1.0, 0.8, 0.5]), np.array([1.0, 1.0, 1.0])
    assert np.isclose(_liu2(2.0, l_pos, d_pos), _psum_chisq(2.0, l_pos, d_pos), atol=0.05)
    l_neg, d_neg = np.array([1.0, 0.8, 0.5, -0.5]), np.array([1.0, 1.0, 1.0, 50.0])
    p_neg = _liu2(0.0, l_neg, d_neg)
    assert 0.0 <= p_neg <= 1.0 and np.isclose(p_neg, _psum_chisq(0.0, l_neg, d_neg), atol=0.05)
    assert np.isclose(_liu2(1.0, np.array([1.0, -1.0]), np.array([1.0, 1.0])), scipy_stats.norm.sf(0.5))


def test_audit5_reml_penalty_re_underdetermined_gridsearch_cache_and_order():
    """Verify audit5 Wood fixes: non-negative penalty Dp, wood_re_test m<p QR, inf-GCV gridsearch, cache cleanup, winner inference, spline_order."""
    import warnings

    from magli.wood._tests import _mroot_t, wood_re_test

    rng = np.random.default_rng(7)

    # 1. High-scale / low-noise near-linear REML keeps positive scale_, finite REML, positive CI width, zero warnings
    x100 = np.linspace(0.0, 1.0, 100)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m_hi = LinGAM(k=10, bs="cr").fit(x100, 1e5 * (3.0 * x100 + 2.0) + rng.normal(0.0, 10.0, 100))
        m_lo = LinGAM(k=10, bs="cr").fit(x100, 3.0 * x100 + 2.0 + rng.normal(0.0, 1e-4, 100))
        m_bs = LinGAM(k=10, bs="bs").fit(np.linspace(0.0, 1.0, 50), 3.0 * np.linspace(0.0, 1.0, 50) + 2.0)
    assert not [w for w in wrec if issubclass(w.category, RuntimeWarning)]
    assert 50.0 < m_hi.scale_ < 200.0 and np.isfinite(m_hi.statistics_["score"])
    ci_hi = m_hi.confidence_intervals(np.array([0.5]))
    assert ci_hi[0, 1] - ci_hi[0, 0] > 1.0
    assert 1e-9 < m_lo.scale_ < 1e-7 and np.isfinite(m_lo.statistics_["score"])
    ci_lo = m_lo.confidence_intervals(np.array([0.5]))
    assert ci_lo[0, 1] - ci_lo[0, 0] > 1e-6
    assert np.isfinite(m_bs.statistics_["score"]) and m_bs.scale_ >= 0.0

    # 2. wood_re_test matches zero-padded full QR when n + rank(S) < p (both single and multi-RE)
    n_w = 6
    X_wide = np.empty((n_w, 7), dtype=object)
    X_wide[:, 0] = ["a", "b", "a", "b", "a", "b"]
    X_wide[:, 1:] = rng.normal(size=(n_w, 6))
    y_wide = rng.normal(size=n_w)
    m_wide = GAMCore("s(0, bs='re') + " + " + ".join(f"l({j})" for j in range(1, 7))).fit(X_wide, y_wide)
    # DG4: n <= edof is saturated, so term tests are explicitly undefined.
    assert np.all(np.isfinite(m_wide.predict(X_wide)))
    assert m_wide.statistics_["saturated"] is True
    assert np.all(np.isnan(m_wide.statistics_["f_stat_per_term"]))

    R_u = rng.normal(size=(4, 7))
    S_u = np.diag([2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    Vp_u = np.eye(7) * 0.2
    coef_u = np.array([0.3, -0.3, 0.1, -0.2, 0.4, 0.0, 0.5])
    df2 = 3.0
    stat_a, pval_a, rank_a = wood_re_test(coef_u, R_u, S_u, Vp_u, 0.5, 0, 2, df2)
    cols = [2, 3, 4, 5, 6, 0, 1]
    LRB = np.vstack([R_u, _mroot_t(S_u)])[:, cols]
    R_pad = np.linalg.qr(np.vstack([LRB, np.zeros((max(0, 7 - LRB.shape[0]), 7))]), mode="r")[-2:, -2:]
    d_ref = R_pad @ coef_u[:2]
    assert np.isclose(stat_a, float(np.sum(d_ref**2)) / 0.5, rtol=1e-12)
    assert 0.0 <= pval_a <= 1.0 and rank_a >= 1.0

    # Multi-RE other_re_mask branch with m < sum(~other_re_mask) (4x5 LRB)
    R_u2 = R_u[:2, :]
    S_u2 = np.diag([2.0, 2.0, 3.0, 3.0, 0.0, 0.0, 0.0])
    mask_other = np.array([False, False, True, True, False, False, False])
    stat_b, pval_b, rank_b = wood_re_test(coef_u, R_u2, S_u2, Vp_u, 0.5, 0, 2, df2, other_re_mask=mask_other)
    keep = ~mask_other
    R1, R2 = R_u2[:, keep], R_u2[:, mask_other]
    S1, S2 = S_u2[np.ix_(keep, keep)], S_u2[np.ix_(mask_other, mask_other)]
    ev2, U2 = np.linalg.eigh(S2)
    A = ((1.0 / np.sqrt(ev2))[:, None] * U2.T) @ R2.T
    L = np.linalg.cholesky(np.eye(R_u2.shape[0]) + A.T @ A).T
    LRB2 = np.vstack([L @ R1, _mroot_t(S1)])[:, [2, 3, 4, 0, 1]]
    assert LRB2.shape == (4, 5)
    R_pad2 = np.linalg.qr(np.vstack([LRB2, np.zeros((1, 5))]), mode="r")[-2:, -2:]
    d_ref2 = R_pad2 @ coef_u[:2]
    assert np.isclose(stat_b, float(np.sum(d_ref2**2)) / 0.5, rtol=1e-12)
    assert 0.0 <= pval_b <= 1.0 and rank_b >= 1.0

    # 3. gridsearch succeeds even when every candidate has GCV == inf, while invalid k still fails
    # gamma=3 is needed now that REML honours gamma: with gamma=2 the fitted edf drops to 2
    # and GCV becomes finite on this n=6 sample.
    xs = np.linspace(0.0, 1.0, 6)
    ys = np.sin(xs)
    m_inf_g = GAMCore("s(0, bs='cr')").gridsearch(xs, ys, k=[5, 6], gamma=3.0)
    m_inf_l = LinGAM(bs="cr").gridsearch(xs, ys, n_splines=[5, 6], gamma=3.0)
    assert m_inf_g.is_fitted and np.isinf(m_inf_g.statistics_["GCV"])
    assert m_inf_l.is_fitted and np.isinf(m_inf_l.statistics_["GCV"])
    with pytest.raises(ValueError, match="All gridsearch candidates failed"):
        GAMCore("s(0, bs='cr')").gridsearch(xs, ys, k=[2])

    # 4 & 5. Term training caches are cleared after fit/gridsearch, and gridsearch winner computes full inference
    X2 = rng.uniform(0.0, 1.0, (80, 2))
    y2 = np.sin(2.0 * np.pi * X2[:, 0]) + 0.5 * X2[:, 1] ** 2 + rng.normal(0.0, 0.1, 80)
    m_fit = GAMCore("s(0, bs='cr', k=8) + te(0, 1, bs='cr', k=4)").fit(X2, y2)
    m_gs = GAMCore("s(0, bs='cr') + s(1, bs='cr')").gridsearch(X2, y2, k=[6, 8])
    m_lgs = LinGAM(bs="cr").gridsearch(x100, np.sin(2.0 * np.pi * x100) + rng.normal(0.0, 0.1, 100), n_splines=[6, 8])
    for mdl, Xin in [(m_fit, X2), (m_gs, X2), (m_lgs, x100)]:
        for tm in mdl._terms:
            assert tm._cached_X is None and tm._cached_cols is None
        dm = mdl._design_matrix_ if isinstance(mdl, LinGAM) else mdl._build_model_matrix(mdl._reshape_x(Xin))
        assert np.allclose(mdl.predict(Xin), dm @ mdl.coef_, atol=1e-12)
    assert len(m_gs.statistics_["p_values_per_term"]) == 2
    assert len(m_lgs.statistics_["p_values_per_term"]) == 1
    assert "p-value" in m_gs.summary() and "p-value" in m_lgs.summary()

    # 6. spline_order < 1 raises ValueError consistently across GAMCore and LinGAM
    for factory in [
        lambda: GAMCore("s(0)", spline_order=0),
        lambda: LinGAM(bs="bs", spline_order=0),
        lambda: LinGAM(bs="tp", spline_order=-1),
    ]:
        with pytest.raises(ValueError, match="spline_order"):
            factory()


def test_audit6_overlap_scale_and_optimizer_helpers():
    """Verify overlapping penalty normalization, zero RuntimeWarnings on extreme knots, and split optimizer helpers."""
    import warnings

    from magli.wood._optimizer import (
        _gcv_score_and_grad,
        _reml_score_and_grad,
        _setup_penalties,
        _solve_penalized_system,
        fit_wood_engine,
    )

    rng = np.random.default_rng(7)
    x5 = np.linspace(0.0, 1e6, 80)
    y5 = np.sin(2.0 * np.pi * x5 / 1e6) + rng.normal(0.0, 0.1, 80)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m5 = GAMCore("s(0, bs='bs', k=8, knots=[0.0, 1e6])", select=True).fit(x5, y5)
    assert not [w for w in wrec if issubclass(w.category, RuntimeWarning)]
    assert np.isfinite(m5.statistics_["score"])
    p_list = m5._terms[0].build_penalties()
    pen_info = _setup_penalties([np.pad(P, ((0, 1), (0, 1))) for P in p_list], None, p_list[0].shape[0] + 1)
    assert pen_info["M_p"] == 1

    # Direct fit_wood_engine with 1e12 vs 1.0 overlapping penalty scale matches unit-scaled penalties
    x_u = np.linspace(0.0, 1.0, 60)
    y_u = np.sin(2.0 * np.pi * x_u) + rng.normal(0.0, 0.15, 60)
    m_base = GAMCore("s(0, bs='cr', k=8)", select=True).fit(x_u, y_u)
    X_u = m_base._build_model_matrix(m_base._reshape_x(x_u))
    p_u = X_u.shape[1]
    S0, S1 = [np.pad(P, ((0, 1), (0, 1))) for P in m_base._terms[0].build_penalties()]
    res_unit = fit_wood_engine(X_u, y_u, [S0, S1], coef_slices=m_base._coef_slices)
    res_skew = fit_wood_engine(X_u, y_u, [S0 * 1e12, S1], coef_slices=m_base._coef_slices)
    assert np.allclose(res_unit["coef"], res_skew["coef"], atol=1e-6)
    assert np.isclose(res_unit["edof"], res_skew["edof"], atol=1e-5)
    assert np.isclose(res_unit["scale"], res_skew["scale"], rtol=1e-6)
    assert np.isclose(res_unit["score"], res_skew["score"], atol=1e-5)
    assert np.allclose(res_unit["f_stat_per_term"], res_skew["f_stat_per_term"], rtol=1e-4)
    assert np.allclose(res_unit["p_values_per_term"], res_skew["p_values_per_term"], atol=1e-5)

    # Direct checks for split helpers (_solve_penalized_system, _reml_score_and_grad, _gcv_score_and_grad)
    Q, R = np.linalg.qr(X_u)
    qty = Q.T @ y_u
    RtR = R.T @ R
    Xty = R.T @ qty
    ss_orth = float(np.sum((y_u - Q @ qty) ** 2))
    eye_p = np.eye(p_u)
    pen = _setup_penalties([S0, S1], None, p_u)
    coef, log_det_H, c, lower, H_inv = _solve_penalized_system(RtR + S0 + S1, Xty, eye_p, need_inv=True)
    assert np.allclose((RtR + S0 + S1) @ coef, Xty, atol=1e-10)
    assert H_inv is not None and np.allclose(H_inv @ (RtR + S0 + S1), eye_p, atol=1e-10)
    rss = ss_orth + float(np.sum((qty - R @ coef) ** 2))
    Dp = rss + float(coef @ (S0 + S1) @ coef)
    score_reml, scale_reml, grad_reml = _reml_score_and_grad(
        Dp, log_det_H, len(y_u), 0.0, [1.0, 1.0], coef, H_inv, pen, compute_grad=True
    )
    assert np.isfinite(score_reml) and scale_reml > 0.0 and grad_reml.shape == (2,)
    score_gcv, scale_gcv, edf_gcv, _, grad_gcv = _gcv_score_and_grad(
        R, RtR, Xty, coef, rss, len(y_u), 1.0, [1.0, 1.0], c, lower, H_inv, pen, eye_p, compute_grad=True
    )
    assert np.isfinite(score_gcv) and scale_gcv > 0.0 and 0.0 < edf_gcv < p_u and grad_gcv.shape == (2,)


def test_audit7_pair_m_and_re_min_k():
    """_pair_m rejects floats/bools in tuples, and bs='re' accepts k=2 (including setter)."""
    from magli.wood._smooths import _pair_m

    for bad_m in ((2.7, 1), (True, 2), (2, False)):
        with pytest.raises(ValueError, match="integer"):
            _pair_m(bad_m, (2, 2))

    g2 = np.tile(["a", "b"], 15)
    y2 = np.tile([1.0, 3.0], 15)
    m = LinGAM(bs="re", k=2).fit(g2, y2)
    assert m.is_fitted
    m.n_splines = 2
    assert m.n_splines == 2


def test_audit_cc_boundary_knots_and_nan_solver():
    """Verify 2-element cc knots stay on [a, b] and _solve_penalized_system rejects NaN."""
    from scipy import linalg

    from magli.wood._optimizer import _solve_penalized_system
    from magli.wood._smooths import build_cc_basis

    _, _, meta_cc = build_cc_basis(
        np.array([-5.0, 0.0, 1.0, 2.0, 10.0]), k=5, knots=np.array([0.0, 1.0])
    )
    # mgcv place.knots(c(knots, x), k): data outside boundary range participates.
    assert np.allclose(meta_cc["xp"], np.array([-5.0, 0.0, 1.0, 2.0, 10.0]), atol=1e-12)

    H_nan = np.array([[np.nan, 0.0], [0.0, 1.0]])
    with pytest.raises(linalg.LinAlgError, match="Non-finite"):
        _solve_penalized_system(H_nan, np.array([1.0, 2.0]), np.eye(2), need_inv=True)


def test_audit12_wood_fixes():
    """Verify Findings 1, 3, and 4: zero-scale mixed sp, select+sp=0, and LinGAM gridsearch(lam=...)."""
    from magli.wood._optimizer import _edf2_per_coef

    rng = np.random.default_rng(123)
    n = 80
    X2 = rng.uniform(0.0, 1.0, (n, 2))

    # Finding 1: exact constant responses with mixed fixed + free sp must not raise ZeroDivisionError
    for c_val in (0.0, 5.0):
        yc = np.full(n, c_val)
        m = GAMCore("s(0, k=6, bs='cr', sp=0) + s(1, k=6, bs='cr')", method="REML").fit(X2, yc)
        assert np.allclose(m.predict(X2), c_val, atol=1e-10)
        assert np.isfinite(m.aic())
        assert "Formula:" in m.summary()
    with pytest.raises(ValueError, match="Non-positive scale"):
        _edf2_per_coef(np.eye(1), np.zeros(1), [1.0], {}, np.eye(1), np.zeros((1, 1)), 0.0, 1.0, np.zeros((1, 1)))

    # Finding 3: select=True skips null-space penalty on unpenalized (sp=0) terms
    y_cos = np.cos(2.0 * np.pi * X2[:, 0]) + rng.normal(0.0, 0.2, n)
    m_sel_s = GAMCore("s(0, k=8, bs='cr', sp=0) + s(1, k=8, bs='cr')", select=True, method="REML").fit(X2, y_cos)
    assert len(m_sel_s._terms[0].sp) == 1
    assert np.isclose(m_sel_s.statistics_["edf_per_term"][0], 7.0, atol=1e-6)
    m_sel_te = GAMCore("te(0, 1, k=4, bs='cr', sp=0)", select=True, method="REML").fit(X2, y_cos)
    assert len(m_sel_te._terms[0].sp) == 2
    assert np.isclose(m_sel_te.statistics_["edf_per_term"][0], 15.0, atol=1e-6)

    # Finding 4: LinGAM.gridsearch(lam=...) preserves self.n_splines and keeps REML criterion
    x1 = np.linspace(0.0, 1.0, 50)
    y1 = np.sin(2.0 * np.pi * x1) + rng.normal(0.0, 0.1, 50)
    m_gs = LinGAM(k=6, bs="cr", method="REML").gridsearch(x1, y1, lam=[0.1, 1.0, 10.0])
    assert m_gs.k == 6
    scores = [
        LinGAM(k=6, bs="cr", sp=s, method="REML").fit(x1, y1).statistics_["score"]
        for s in (0.1, 1.0, 10.0)
    ]
    assert m_gs.lam == [0.1, 1.0, 10.0][int(np.argmin(scores))]


def test_cs_canonical_null_space_shrinkage():
    """bs='cs' applies fixed weights to the canonical (constant, linear) null-space directions."""
    from magli.wood._smooths import build_smooth_basis

    x = np.linspace(0.0, 1.0, 50)
    _, [S_cr], meta_cr = build_smooth_basis(x, bs="cr", k=8)
    _, [S_cs], _ = build_smooth_basis(x, bs="cs", k=8)
    xk = meta_cr["xp"]
    ev_cr = np.linalg.eigvalsh(S_cr)
    ev_cs = np.linalg.eigvalsh(S_cs)

    u0 = np.ones(8) / np.sqrt(8)
    u1 = xk - np.mean(xk)
    u1 = u1 / np.linalg.norm(u1)

    assert np.allclose(S_cs @ u0, (0.01 * ev_cr[2]) * u0, atol=1e-10)
    assert np.allclose(S_cs @ u1, (0.1 * ev_cr[2]) * u1, atol=1e-10)
    assert np.allclose(ev_cs[2:], ev_cr[2:], rtol=1e-12)


def test_audit13_wood_fixes(monkeypatch):
    """Verify Fixes 1, 2, 3, and 6: wide rho bounds, QR re-test, no-intercept RE constraint, and gridsearch reuse."""
    from scipy import optimize

    rng = np.random.default_rng(42)
    n = 120
    x0 = rng.uniform(0.0, 1.0, n)
    g1 = rng.integers(0, 6, n).astype(float)
    g2 = rng.integers(0, 5, n).astype(float)
    b1_big = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 1.5]) * 1e4
    b1_mod = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 1.5])
    b2_mod = np.array([-0.5, -0.2, 0.0, 0.3, 0.6])
    X = np.column_stack([x0, g1, g2])

    # Fix 1: strong RE does not hit -15 lower bound wall
    y_big = np.sin(2.0 * np.pi * x0) + b1_big[g1.astype(int)] + b2_mod[g2.astype(int)] + rng.normal(0.0, 0.2, n)
    m1 = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re') + s(2, bs='re')", method="REML").fit(X, y_big)
    assert m1.statistics_["sp"][1] < 1e-8
    assert m1.statistics_["f_stat_per_term"][2] > 50.0
    assert m1.statistics_["p_values_per_term"][2] < 1e-10

    # Fix 2: two RE terms with tiny sp=1e-16 do not silently return F=0, p=1
    y_mod = np.sin(2.0 * np.pi * x0) + b1_mod[g1.astype(int)] + b2_mod[g2.astype(int)] + rng.normal(0.0, 0.2, n)
    m2 = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re', sp=1e-16) + s(2, bs='re')", method="REML").fit(X, y_mod)
    assert m2.statistics_["f_stat_per_term"][2] > 50.0
    assert m2.statistics_["p_values_per_term"][2] < 1e-10

    # Fix 3: fit_intercept=False with constant-spanning bs='re' constrains smooths
    y_c = 3.0 + b1_mod[g1.astype(int)] + np.sin(2.0 * np.pi * x0) + rng.normal(0.0, 0.2, n)
    X_re_s = np.column_stack([g1, x0])
    X_s_re = np.column_stack([x0, g1])
    m3_a = GAMCore("s(0, bs='re') + s(1, k=8, bs='cr')", fit_intercept=False).fit(X_re_s, y_c)
    m3_b = GAMCore("s(0, k=8, bs='cr') + s(1, bs='re')", fit_intercept=False).fit(X_s_re, y_c)
    assert m3_a._terms[1].absorb_cons is True
    assert m3_b._terms[0].absorb_cons is True
    assert len(m3_a.coef_) == 13
    assert len(m3_b.coef_) == 13
    assert np.allclose(m3_a.predict(X_re_s), m3_b.predict(X_s_re), atol=1e-8)
    assert np.isclose(m3_a.edf_, m3_b.edf_, atol=1e-6)
    assert np.isclose(m3_a.statistics_["score"], m3_b.statistics_["score"], atol=1e-6)
    m3_te = GAMCore("s(0, k=8, bs='cr') + te(0, 1, bs=['cr', 're'], k=5)", fit_intercept=False).fit(X_s_re, y_c)
    assert m3_te._terms[0].absorb_cons is True

    # Fix 6: gridsearch reuses optimal sp on final inference pass (no extra minimize call)
    from magli.wood import _gam as _wood_gam

    x1_g = rng.uniform(0.0, 1.0, (100, 2))
    y_g = np.sin(2.0 * np.pi * x1_g[:, 0]) + np.cos(2.0 * np.pi * x1_g[:, 1]) + rng.normal(0.0, 0.2, 100)
    orig_minimize = optimize.minimize
    orig_engine = _wood_gam.fit_wood_engine
    calls = []
    engine_calls = []

    def spy_minimize(*args, **kwargs):
        calls.append(1)
        return orig_minimize(*args, **kwargs)

    def spy_engine(*args, **kwargs):
        before = len(calls)
        res = orig_engine(*args, **kwargs)
        engine_calls.append(
            (
                kwargs.get("compute_inference", True),
                kwargs.get("sp_opt") is not None,
                len(calls) - before,
            )
        )
        return res

    monkeypatch.setattr(optimize, "minimize", spy_minimize)
    monkeypatch.setattr(_wood_gam, "fit_wood_engine", spy_engine)
    m6_gam = GAMCore("s(0, bs='cr') + s(1, bs='cr')", method="REML").gridsearch(
        x1_g, y_g, n_splines=[[6, 8], [6, 8]]
    )
    assert len(engine_calls) == 5
    assert all(ci is False and not has_sp and nm >= 1 for ci, has_sp, nm in engine_calls[:4])
    assert engine_calls[4] == (True, True, 0)
    assert all(getattr(t, "_cached_X", None) is None for t in m6_gam._terms)
    k0, k1 = m6_gam._terms[0].k, m6_gam._terms[1].k
    m6_dir = GAMCore(f"s(0, k={k0}, bs='cr') + s(1, k={k1}, bs='cr')", method="REML").fit(x1_g, y_g)
    assert np.allclose(m6_gam.predict(x1_g), m6_dir.predict(x1_g), atol=1e-10)
    assert np.isclose(m6_gam.aic(), m6_dir.aic(), atol=1e-8)
    assert np.allclose(m6_gam.statistics_["p_values_per_term"], m6_dir.statistics_["p_values_per_term"], atol=1e-8)

    calls.clear()
    engine_calls.clear()
    m6_lin = LinGAM(bs="cr", method="REML").gridsearch(x1_g[:, 0], y_g, n_splines=[6, 8])
    assert len(engine_calls) == 3
    assert all(ci is False and not has_sp and nm >= 1 for ci, has_sp, nm in engine_calls[:2])
    assert engine_calls[2] == (True, True, 0)
    assert getattr(m6_lin._terms[0], "_cached_X", None) is None
    m6_lin_dir = LinGAM(k=m6_lin.k, bs="cr", method="REML").fit(x1_g[:, 0], y_g)
    assert np.allclose(m6_lin.predict(x1_g[:, 0]), m6_lin_dir.predict(x1_g[:, 0]), atol=1e-10)
    assert np.isclose(m6_lin.aic(), m6_lin_dir.aic(), atol=1e-8)
    assert np.allclose(m6_lin.statistics_["p_values_per_term"], m6_lin_dir.statistics_["p_values_per_term"], atol=1e-8)

    # Non-finite sp_opt falls through to normal optimization
    from magli.wood import fit_wood_engine

    x_sp = np.linspace(0.0, 1.0, 40)
    y_sp = np.sin(2.0 * np.pi * x_sp) + rng.normal(0.0, 0.1, 40)
    X_sp = np.column_stack([x_sp, x_sp**2, np.ones(40)])
    S_sp = np.diag([1.0, 1.0, 0.0])
    res_inf = fit_wood_engine(X_sp, y_sp, [S_sp], sp_opt=[np.inf])
    res_ref = fit_wood_engine(X_sp, y_sp, [S_sp])
    assert np.all(np.isfinite(res_inf["coef"])) and np.all(np.isfinite(res_inf["sp"]))
    assert np.allclose(res_inf["coef"], res_ref["coef"], atol=1e-12)






