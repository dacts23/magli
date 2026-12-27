"""Posterior simulation, simultaneous confidence bands, and response simulation tests."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit

from magli.eilers import GAMCore as EilersGAMCore
from magli.eilers import LinGAM as EilersLinGAM
from magli.wood import GAMCore as WoodGAMCore
from magli.wood import LinGAM as WoodLinGAM

BACKENDS = [
    ("wood", WoodGAMCore, WoodLinGAM),
    ("eilers", EilersGAMCore, EilersLinGAM),
]


class _TableStub:
    """Minimal pandas-free DataFrame stub exposing columns, dtypes, and __getitem__."""

    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self._data = {k: np.asarray(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.dtypes = {k: v.dtype for k, v in self._data.items()}

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]


def _make_family_dataset(
    family: str, link: str | None = None, seed: int = 42, n: int = 160
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.05, 0.95, n)
    x_grid = np.linspace(0.1, 0.9, 12)
    if family == "gaussian":
        y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    elif family == "binomial":
        y = rng.binomial(1, expit(1.5 * np.sin(2.0 * np.pi * x))).astype(float)
    elif family == "poisson":
        mu = np.exp(0.6 + 0.7 * np.sin(2.0 * np.pi * x))
        y = rng.poisson(mu).astype(float)
    elif family == "gamma":
        if link == "inverse":
            mu = 1.0 / (1.0 + 0.5 * x)
        else:
            mu = np.exp(0.5 + 0.5 * np.sin(2.0 * np.pi * x))
        phi = 0.15
        y = rng.gamma(shape=1.0 / phi, scale=mu * phi)
    elif family == "inverse_gaussian":
        mu = (1.0 + 0.5 * x) ** -0.5
        phi = 0.08
        y = rng.wald(mu, 1.0 / phi)
    else:
        raise ValueError(f"Unsupported family: {family}")
    return x, y, x_grid


def _fit_model(
    backend: str,
    gam_cls,
    family: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    link: str | None = None,
    formula: str | None = None,
    offset: np.ndarray | None = None,
):
    if formula is None:
        formula = "s(0, k=8)" if backend == "wood" else "s(0, n_splines=8, lam=1.0)"
    kwargs = {"family": family}
    if link is not None:
        kwargs["link"] = link
    return gam_cls(formula, **kwargs).fit(x, y, offset=offset)


@pytest.mark.parametrize("backend,GamCls,_LinCls", BACKENDS)
@pytest.mark.parametrize(
    "family,link",
    [
        ("gaussian", None),
        ("binomial", "logit"),
        ("poisson", "log"),
        ("gamma", "log"),
        ("gamma", "inverse"),
        ("inverse_gaussian", "inv_squared"),
    ],
)
def test_posterior_samples_moments_and_reproducibility(backend, GamCls, _LinCls, family, link):
    x, y, x_grid = _fit_args = _make_family_dataset(family, link=link, seed=10)
    del _fit_args
    model = _fit_model(backend, GamCls, family, x, y, link=link)

    s1 = model.posterior_samples(x_grid, n_draws=3000, type="link", seed=7)
    s2 = model.posterior_samples(x_grid, n_draws=3000, type="link", seed=7)
    s3 = model.posterior_samples(x_grid, n_draws=3000, type="link", seed=np.random.default_rng(7))
    assert s1.shape == (3000, len(x_grid))
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(s1, s3)

    eta_hat, se_eta = model.predict(x_grid, type="link", se_fit=True)
    assert np.all(np.abs(s1.mean(axis=0) - eta_hat) <= 0.12 * np.maximum(se_eta, 0.05))
    np.testing.assert_allclose(s1.std(axis=0, ddof=1), se_eta, rtol=0.12, atol=1e-3)

    sr = model.posterior_samples(x_grid, n_draws=3000, type="response", seed=7)
    assert sr.shape == (3000, len(x_grid))
    expected_sr = model._fam.link.link_inv(s1) if not model._fam.is_gaussian_identity else s1
    np.testing.assert_allclose(sr, expected_sr, rtol=1e-12, atol=1e-12)

    mu_hat, se_mu = model.predict(x_grid, type="response", se_fit=True)
    np.testing.assert_allclose(sr.mean(axis=0), mu_hat, rtol=0.05, atol=0.05)
    np.testing.assert_allclose(sr.std(axis=0, ddof=1), se_mu, rtol=0.15, atol=0.03)


def test_posterior_samples_freq_and_unconditional():
    x, y, x_grid = _make_family_dataset("gaussian", seed=21)
    m_wood = WoodGAMCore("s(0, k=10)").fit(x, y)

    X = np.asarray(m_wood.predict(x_grid, type="lpmatrix"), dtype=float)
    Ve = m_wood.vcov(freq=True)
    se_ve = np.sqrt(np.maximum(np.sum((X @ Ve) * X, axis=1), 0.0))
    draws_freq = m_wood.posterior_samples(x_grid, n_draws=5000, type="link", freq=True, seed=3)
    np.testing.assert_allclose(draws_freq.std(axis=0, ddof=1), se_ve, rtol=0.08, atol=1e-3)

    Vc = m_wood.vcov(unconditional=True)
    assert m_wood.statistics_.get("Vc") is not None
    se_vc = np.sqrt(np.maximum(np.sum((X @ Vc) * X, axis=1), 0.0))
    draws_unc = m_wood.posterior_samples(
        x_grid, n_draws=5000, type="link", unconditional=True, seed=3
    )
    np.testing.assert_allclose(draws_unc.std(axis=0, ddof=1), se_vc, rtol=0.08, atol=1e-3)

    # Fallback warning when Vc is unavailable (Eilers and fixed-sp Wood).
    m_eilers = EilersGAMCore("s(0, n_splines=8, lam=1.0)").fit(x, y)
    m_wood_fixed = WoodGAMCore("s(0, k=8, sp=1.0)").fit(x, y)
    for model in (m_eilers, m_wood_fixed):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            draws_fb = model.posterior_samples(x_grid, n_draws=200, unconditional=True, seed=5)
        assert any("unconditional" in str(w.message).lower() or "smoothness uncertainty" in str(w.message).lower() for w in caught)
        np.testing.assert_array_equal(
            draws_fb, model.posterior_samples(x_grid, n_draws=200, unconditional=False, seed=5)
        )


@pytest.mark.parametrize("backend,GamCls,_LinCls", BACKENDS)
@pytest.mark.parametrize(
    "family,link",
    [
        ("gaussian", None),
        ("binomial", "logit"),
        ("poisson", "log"),
        ("gamma", "inverse"),
        ("inverse_gaussian", "inv_squared"),
    ],
)
def test_simultaneous_intervals_wider_and_ordered(backend, GamCls, _LinCls, family, link):
    x, y, x_grid = _make_family_dataset(family, link=link, seed=33)
    model = _fit_model(backend, GamCls, family, x, y, link=link)

    ci = model.confidence_intervals(x_grid, width=0.95)
    si = model.simultaneous_intervals(x_grid, width=0.95, n_draws=2000, seed=11)
    assert si.shape == (len(x_grid), 2)
    assert np.all(si[:, 0] <= si[:, 1])

    # Simultaneous bands must be at least as wide as pointwise intervals everywhere.
    assert np.all(si[:, 0] <= ci[:, 0] + 1e-6)
    assert np.all(si[:, 1] >= ci[:, 1] - 1e-6)
    assert np.any((si[:, 1] - si[:, 0]) > (ci[:, 1] - ci[:, 0]))

    si_link = model.simultaneous_intervals(x_grid, width=0.95, n_draws=2000, type="link", seed=11)
    assert np.all(si_link[:, 0] <= si_link[:, 1])
    if not model._fam.is_gaussian_identity:
        expected = np.sort(model._fam.link.link_inv(si_link), axis=1)
        np.testing.assert_allclose(si, expected, rtol=1e-12, atol=1e-12)


def test_simultaneous_intervals_empirical_coverage():
    rng = np.random.default_rng(123)
    x = np.linspace(0.0, 1.0, 120)
    x_grid = np.linspace(0.05, 0.95, 30)
    f_true = np.sin(2.0 * np.pi * x_grid)
    sigma = 0.25
    n_rep = 80
    sim_covered = 0
    pw_covered = 0

    for rep in range(n_rep):
        y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, sigma, len(x))
        model = WoodGAMCore("s(0, k=10)").fit(x, y)
        si = model.simultaneous_intervals(x_grid, width=0.95, n_draws=1000, seed=rep)
        ci = model.confidence_intervals(x_grid, width=0.95)
        if np.all((si[:, 0] <= f_true) & (f_true <= si[:, 1])):
            sim_covered += 1
        if np.all((ci[:, 0] <= f_true) & (f_true <= ci[:, 1])):
            pw_covered += 1

    sim_rate = sim_covered / n_rep
    pw_rate = pw_covered / n_rep
    assert 0.85 <= sim_rate <= 1.0
    assert sim_rate >= pw_rate


@pytest.mark.parametrize("backend,GamCls,_LinCls", BACKENDS)
@pytest.mark.parametrize(
    "family,link",
    [
        ("gaussian", None),
        ("binomial", "logit"),
        ("poisson", "log"),
        ("gamma", "log"),
        ("inverse_gaussian", "inv_squared"),
    ],
)
def test_simulate_mean_and_variance(backend, GamCls, _LinCls, family, link):
    x, y, x_grid = _make_family_dataset(family, link=link, seed=55, n=180)
    model = _fit_model(backend, GamCls, family, x, y, link=link)

    n_draws = 8000
    mu_draws = model.posterior_samples(x_grid, n_draws=n_draws, type="response", seed=9)
    y_sim = model.simulate(x_grid, n_draws=n_draws, seed=9)
    assert y_sim.shape == (n_draws, len(x_grid))

    expected_mean = mu_draws.mean(axis=0)
    phi = float(model._scale_variance())
    expected_var = phi * model._fam.variance(mu_draws).mean(axis=0) + mu_draws.var(axis=0)

    # Tolerance scales with Monte Carlo SE of sample mean/variance.
    np.testing.assert_allclose(y_sim.mean(axis=0), expected_mean, rtol=0.12, atol=0.05)
    np.testing.assert_allclose(y_sim.var(axis=0), expected_var, rtol=0.25, atol=0.05)


def test_simulate_binomial_trials_and_poisson_offset():
    rng = np.random.default_rng(77)
    x = np.linspace(0.0, 1.0, 120)
    x_grid = np.linspace(0.1, 0.9, 6)

    # Binomial scalar and array trials.
    p = expit(1.0 * np.sin(2.0 * np.pi * x))
    y_bin = rng.binomial(1, p).astype(float)
    m_bin = WoodGAMCore("s(0, k=6)", family="binomial").fit(x, y_bin)

    mu_draws = m_bin.posterior_samples(x_grid, n_draws=6000, seed=4)
    y_t10 = m_bin.simulate(x_grid, n_draws=6000, trials=10, seed=4)
    np.testing.assert_allclose(y_t10.mean(axis=0), 10.0 * mu_draws.mean(axis=0), rtol=0.08, atol=0.1)
    assert np.all((y_t10 >= 0) & (y_t10 <= 10))

    n_arr = np.array([2, 5, 10, 4, 8, 12])
    y_tarr = m_bin.simulate(x_grid, n_draws=6000, trials=n_arr, seed=4)
    np.testing.assert_allclose(
        y_tarr.mean(axis=0), n_arr * mu_draws.mean(axis=0), rtol=0.08, atol=0.1
    )
    assert np.all((y_tarr >= 0) & (y_tarr <= n_arr[None, :]))

    # Poisson with explicit offset and formula offset(1).
    off_train = rng.uniform(-0.5, 0.8, len(x))
    off_test = np.linspace(-0.4, 0.9, len(x_grid))
    y_pois = rng.poisson(np.exp(0.5 + 0.4 * x + off_train)).astype(float)

    m_pois_exp = WoodGAMCore("s(0, k=6)", family="poisson").fit(x, y_pois, offset=off_train)
    mu_exp = m_pois_exp.posterior_samples(x_grid, n_draws=6000, offset=off_test, seed=8)
    sim_exp = m_pois_exp.simulate(x_grid, n_draws=6000, offset=off_test, seed=8)
    np.testing.assert_allclose(sim_exp.mean(axis=0), mu_exp.mean(axis=0), rtol=0.08, atol=0.1)

    X_off_train = np.column_stack([x, off_train])
    X_off_test = np.column_stack([x_grid, off_test])
    m_pois_f = WoodGAMCore("s(0, k=6) + offset(1)", family="poisson").fit(X_off_train, y_pois)
    mu_f = m_pois_f.posterior_samples(X_off_test, n_draws=6000, seed=8)
    sim_f = m_pois_f.simulate(X_off_test, n_draws=6000, seed=8)
    np.testing.assert_allclose(sim_f.mean(axis=0), mu_f.mean(axis=0), rtol=0.08, atol=0.1)


@pytest.mark.parametrize("family", ["quasibinomial", "quasipoisson"])
@pytest.mark.parametrize("backend,GamCls,_LinCls", BACKENDS)
def test_simulate_quasi_families_raise(backend, GamCls, _LinCls, family):
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 60)
    y = (
        rng.binomial(1, 0.5, len(x)).astype(float)
        if family == "quasibinomial"
        else rng.poisson(2.0, len(x)).astype(float)
    )
    model = _fit_model(backend, GamCls, family, x, y)
    with pytest.raises(NotImplementedError, match=family):
        model.simulate(x[:5], n_draws=10, seed=0)


def test_edge_cases_and_guards():
    rng = np.random.default_rng(99)
    x = np.linspace(0.05, 0.95, 80)
    y_g = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, len(x))

    # Unfitted checks.
    unfitted = WoodLinGAM(k=6)
    with pytest.raises(RuntimeError):
        unfitted.posterior_samples(x[:5])
    with pytest.raises(RuntimeError):
        unfitted.simultaneous_intervals(x[:5])
    with pytest.raises(RuntimeError):
        unfitted.simulate(x[:5])

    model = WoodGAMCore("s(0, k=8)").fit(x, y_g)

    # Validation errors.
    for bad_draws in (0, -5, 2.5, True):
        with pytest.raises(ValueError, match="n_draws"):
            model.posterior_samples(x[:5], n_draws=bad_draws)
        with pytest.raises(ValueError, match="n_draws"):
            model.simultaneous_intervals(x[:5], n_draws=bad_draws)
    with pytest.raises(ValueError, match="type"):
        model.posterior_samples(x[:5], type="terms")
    with pytest.raises(ValueError, match="type"):
        model.simultaneous_intervals(x[:5], type="terms")
    for bad_w in (0.0, 1.0, -0.2, True, "0.95"):
        with pytest.raises(ValueError, match="width"):
            model.simultaneous_intervals(x[:5], width=bad_w)
    with pytest.raises(ValueError, match="trials"):
        model.simulate(x[:5], trials=5)

    # Binomial trials validation errors.
    y_b = rng.binomial(1, 0.5, len(x)).astype(float)
    m_bin = WoodGAMCore("s(0, k=6)", family="binomial").fit(x, y_b)
    for bad_t in (0, -1, 1.5, True, np.array([1, 2]), np.array([1.0] * 5), np.array([1, 0, 2, 1, 1])):
        with pytest.raises(ValueError, match="trials"):
            m_bin.simulate(x[:5], n_draws=5, trials=bad_t)

    # Empty input.
    empty = np.array([])
    assert model.posterior_samples(empty, n_draws=12).shape == (12, 0)
    assert model.simultaneous_intervals(empty, n_draws=12).shape == (0, 2)
    assert model.simulate(empty, n_draws=12).shape == (12, 0)

    # NaN propagation with na_action="pass" and dropping with na_action="omit".
    x_nan = np.array([0.2, np.nan, 0.6, 0.8])
    for fam, y_fam in (
        ("gaussian", y_g),
        ("binomial", y_b),
        ("poisson", rng.poisson(2.0, len(x)).astype(float)),
        ("gamma", rng.gamma(2.0, 0.5, len(x))),
        ("inverse_gaussian", rng.wald(1.0, 5.0, len(x))),
    ):
        m_fam = WoodGAMCore("s(0, k=6)", family=fam).fit(x, y_fam)
        ps = m_fam.posterior_samples(x_nan, n_draws=20, seed=1)
        si = m_fam.simultaneous_intervals(x_nan, n_draws=20, seed=1)
        sm = m_fam.simulate(x_nan, n_draws=20, seed=1)
        assert np.all(np.isnan(ps[:, 1])) and np.all(np.isfinite(ps[:, [0, 2, 3]]))
        assert np.all(np.isnan(si[1, :])) and np.all(np.isfinite(si[[0, 2, 3], :]))
        assert np.all(np.isnan(sm[:, 1])) and np.all(np.isfinite(sm[:, [0, 2, 3]]))

    ps_omit = m_bin.posterior_samples(x_nan, n_draws=15, na_action="omit", seed=1)
    assert ps_omit.shape == (15, 3) and np.all(np.isfinite(ps_omit))
    sm_omit = m_bin.simulate(
        x_nan, n_draws=15, na_action="omit", trials=np.array([2, 3, 4, 5]), seed=1
    )
    assert sm_omit.shape == (15, 3) and np.all(np.isfinite(sm_omit))

    # Rank-deficient and slightly negative-eigenvalue Vp.
    V_orig = model.statistics_["Vp"]
    eigvals, eigvecs = np.linalg.eigh(0.5 * (V_orig + V_orig.T))
    eigvals[0] = -1e-6
    eigvals[1] = 0.0
    model.statistics_["Vp"] = (eigvecs * eigvals) @ eigvecs.T
    model.statistics_["cov"] = model.statistics_["Vp"]
    assert np.all(np.isfinite(model.posterior_samples(x[:5], n_draws=50, seed=2)))
    assert np.all(np.isfinite(model.simultaneous_intervals(x[:5], n_draws=50, seed=2)))
    assert np.all(np.isfinite(model.simulate(x[:5], n_draws=50, seed=2)))

    # Zero-SE rows yield [eta_hat, eta_hat].
    model.statistics_["Vp"] = np.zeros_like(V_orig)
    model.statistics_["cov"] = np.zeros_like(V_orig)
    eta_zero = model.predict(x[:5], type="link")
    si_zero = model.simultaneous_intervals(x[:5], n_draws=50, type="link", seed=2)
    np.testing.assert_allclose(si_zero, np.column_stack([eta_zero, eta_zero]), atol=1e-12)

    # Named DataFrame-like table with formula offset("off").
    tbl_train = _TableStub({"x": x, "off": rng.uniform(-0.3, 0.3, len(x))})
    tbl_test = _TableStub({"x": x[:5], "off": np.linspace(-0.2, 0.2, 5)})
    m_named = WoodGAMCore("s(x, k=6) + offset(off)", family="poisson").fit(
        tbl_train, rng.poisson(2.0, len(x)).astype(float)
    )
    assert m_named.posterior_samples(tbl_test, n_draws=10, seed=1).shape == (10, 5)
    assert m_named.simultaneous_intervals(tbl_test, n_draws=10, seed=1).shape == (5, 2)
    assert m_named.simulate(tbl_test, n_draws=10, seed=1).shape == (10, 5)

    # Univariate LinGAM guard.
    X2 = np.column_stack([x[:10], x[:10]])
    for LinCls in (WoodLinGAM, EilersLinGAM):
        lm = LinCls(n_splines=6).fit(x, y_g)
        with pytest.raises(ValueError, match="single-column"):
            lm.posterior_samples(X2)
        with pytest.raises(ValueError, match="single-column"):
            lm.simultaneous_intervals(X2)
        with pytest.raises(ValueError, match="single-column"):
            lm.simulate(X2)


def test_single_model_matrix_build_per_call() -> None:
    """Fix 3: posterior_samples, simultaneous_intervals, and simulate build X exactly once."""
    rng = np.random.default_rng(15)
    x = np.linspace(0.0, 1.0, 60)
    y = rng.binomial(1, expit(np.sin(2.0 * np.pi * x))).astype(float)
    model = WoodGAMCore("s(0, k=6)", family="binomial").fit(x, y)
    x_eval = np.array([0.1, np.nan, 0.5, 0.9])
    trials = np.array([2, 3, 4, 5])

    calls = 0
    orig = model._build_model_matrix

    def _counting_build(arr):
        nonlocal calls
        calls += 1
        return orig(arr)

    model._build_model_matrix = _counting_build  # type: ignore[method-assign]
    for fn in (
        lambda: model.posterior_samples(x_eval, n_draws=20, na_action="omit", seed=0),
        lambda: model.simultaneous_intervals(x_eval, n_draws=20, na_action="omit", seed=0),
        lambda: model.simulate(x_eval, n_draws=20, trials=trials, na_action="omit", seed=0),
    ):
        calls = 0
        fn()
        assert calls == 1


def test_poisson_simulate_large_offset_no_overflow() -> None:
    """Fix 2: simulate() handles Poisson means > 1e15 without ValueError."""
    from _mgcv_harness import RSCRIPT_PATH, run_r

    rng = np.random.default_rng(29)
    x = np.linspace(0.0, 1.0, 80)
    y = rng.poisson(np.exp(0.5 + 1.0 * x)).astype(float)
    model = WoodGAMCore("s(0, k=6)", family="poisson").fit(x, y)
    x_eval = np.array([0.2, 0.5, 0.8])
    big_off = np.array([50.0, 50.0, 50.0])

    sim = model.simulate(x_eval, n_draws=4000, offset=big_off, seed=3)
    assert sim.shape == (4000, 3) and np.all(np.isfinite(sim)) and np.all(sim >= 0.0)
    eta_draws = model.posterior_samples(x_eval, n_draws=4000, type="link", offset=big_off, seed=3)
    mu_draws = np.exp(eta_draws)
    np.testing.assert_allclose(sim.mean(axis=0), mu_draws.mean(axis=0), rtol=0.05)

    if RSCRIPT_PATH is not None:
        res = run_r(
            """
            library(mgcv)
            df <- data.frame(x=payload$x, y=payload$y)
            fit <- gam(y ~ s(x, k=6), data=df, family=poisson(), method="REML")
            pe <- predict(fit, data.frame(x=payload$xe), type="link", se.fit=TRUE)
            cat(toJSON(list(eta=as.numeric(pe$fit), se=as.numeric(pe$se.fit)), auto_unbox=TRUE, digits=16))
            """,
            {"x": x, "y": y, "xe": x_eval},
        )
        r_eta = np.asarray(res["eta"], dtype=float) + big_off
        r_se = np.asarray(res["se"], dtype=float)
        # Log-normal mean E[exp(eta)] = exp(eta_hat + 0.5 * se^2).
        r_expected_mean = np.exp(r_eta + 0.5 * r_se**2)
        np.testing.assert_allclose(sim.mean(axis=0), r_expected_mean, rtol=0.08)


def test_posterior_simultaneous_and_simulate_vs_r_mgcv() -> None:
    """Comprehensive numerical parity against R mgcv 1.9.4 across families and 2D s(0, 1)."""
    from _mgcv_harness import RSCRIPT_PATH, run_r

    if RSCRIPT_PATH is None:
        pytest.skip("R/mgcv not available")

    rng = np.random.default_rng(101)
    n = 140
    x0 = rng.uniform(0.05, 0.95, n)
    x1 = rng.uniform(0.05, 0.95, n)
    X2 = np.column_stack([x0, x1])
    x_grid = np.linspace(0.1, 0.9, 8)
    X2_grid = np.column_stack([x_grid, np.linspace(0.85, 0.15, 8)])
    off = rng.uniform(-0.3, 0.4, n)
    off_grid = np.linspace(-0.2, 0.5, 8)

    f1 = np.sin(2.0 * np.pi * x0)
    f2 = np.sin(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * x1)

    cases = [
        ("gauss_1d", "s(0, k=8)", x0, x_grid, "gaussian", None, None, None, "gaussian()", False, False, f1 + rng.normal(0.0, 0.25, n)),
        ("gauss_1d_freq", "s(0, k=8)", x0, x_grid, "gaussian", None, None, None, "gaussian()", True, False, f1 + rng.normal(0.0, 0.25, n)),
        ("gauss_1d_unc", "s(0, k=8)", x0, x_grid, "gaussian", None, None, None, "gaussian()", False, True, f1 + rng.normal(0.0, 0.25, n)),
        ("gauss_2d", "s(0, 1, k=12)", X2, X2_grid, "gaussian", None, None, None, "gaussian()", False, False, f2 + rng.normal(0.0, 0.25, n)),
        ("binom", "s(0, k=8)", x0, x_grid, "binomial", "logit", None, None, "binomial()", False, False, rng.binomial(1, expit(1.5 * f1)).astype(float)),
        ("pois_off", "s(0, k=8)", x0, x_grid, "poisson", "log", off, off_grid, "poisson()", False, False, rng.poisson(np.exp(0.5 + 0.6 * f1 + off)).astype(float)),
        ("gamma_inv", "s(0, k=8)", x0, x_grid, "gamma", "inverse", None, None, "Gamma(link='inverse')", False, False, rng.gamma(10.0, (1.0 / (1.5 + 0.5 * x0)) / 10.0)),
        ("invg", "s(0, k=8)", x0, x_grid, "inverse_gaussian", "inv_squared", None, None, "inverse.gaussian(link='1/mu^2')", False, False, rng.wald((1.0 + 0.5 * x0) ** -0.5, 1.0 / 0.08)),
    ]

    for name, formula, X_fit, X_ev, fam, link, off_tr, off_ev, r_fam, freq, unc, y in cases:
        kw = {"family": fam}
        if link is not None:
            kw["link"] = link
        model = WoodGAMCore(formula, method="REML", **kw).fit(X_fit, y, offset=off_tr)
        is_2d = X_fit.ndim == 2
        r_formula = "y ~ s(x0, x1, k=12)" if is_2d else "y ~ s(x0, k=8)"
        if off_tr is not None:
            r_formula += " + offset(off)"
        res = run_r(
            f"""
            library(mgcv)
            set.seed(42)
            df <- data.frame(x0=payload$x0, x1=payload$x1, y=payload$y, off=payload$off)
            de <- data.frame(x0=payload$ex0, x1=payload$ex1, off=payload$eoff)
            fit <- gam({r_formula}, data=df, family={r_fam}, method="REML")
            pl <- predict(fit, de, type="link", se.fit=TRUE, unconditional={'TRUE' if unc else 'FALSE'})
            pr <- predict(fit, de, type="response", se.fit=TRUE, unconditional={'TRUE' if unc else 'FALSE'})
            Lp <- predict(fit, de, type="lpmatrix")
            V <- vcov(fit, freq={'TRUE' if freq else 'FALSE'}, unconditional={'TRUE' if unc else 'FALSE'})
            se_v <- sqrt(pmax(rowSums((Lp %*% V) * Lp), 0))
            ev <- eigen((V + t(V)) / 2, symmetric=TRUE)
            fac <- ev$vectors %*% diag(sqrt(pmax(ev$values, 0)))
            Z <- matrix(rnorm(10000 * nrow(V)), nrow=10000)
            deta <- (Z %*% t(fac)) %*% t(Lp)
            max_t <- apply(abs(sweep(deta, 2, se_v, "/")), 1, max)
            c_crit <- as.numeric(quantile(max_t, 0.95))
            b_link <- cbind(pl$fit - c_crit * se_v, pl$fit + c_crit * se_v)
            b_resp <- t(apply(fit$family$linkinv(b_link), 1, sort))
            cat(toJSON(list(
              eta=as.numeric(pl$fit),
              se_link=as.numeric(se_v),
              mu=as.numeric(pr$fit),
              se_mu=as.numeric(pr$se.fit),
              sig2=as.numeric(fit$sig2),
              c_crit=c_crit,
              si_resp=b_resp,
              var_mu=as.numeric(fit$family$variance(pr$fit))
            ), auto_unbox=TRUE, digits=16))
            """,
            {
                "x0": X_fit[:, 0] if is_2d else X_fit,
                "x1": X_fit[:, 1] if is_2d else np.zeros(n),
                "y": y,
                "off": off_tr if off_tr is not None else np.zeros(n),
                "ex0": X_ev[:, 0] if is_2d else X_ev,
                "ex1": X_ev[:, 1] if is_2d else np.zeros(len(X_ev)),
                "eoff": off_ev if off_ev is not None else np.zeros(len(X_ev)),
            },
        )
        n_draws = 12000
        ps = model.posterior_samples(
            X_ev, n_draws=n_draws, type="link", freq=freq, unconditional=unc, offset=off_ev, seed=7
        )
        np.testing.assert_allclose(ps.mean(axis=0), np.asarray(res["eta"]), atol=0.06, err_msg=name)
        np.testing.assert_allclose(ps.std(axis=0, ddof=1), np.asarray(res["se_link"]), rtol=0.08, atol=0.01, err_msg=name)

        si = model.simultaneous_intervals(
            X_ev, 0.95, n_draws=n_draws, type="response", freq=freq, unconditional=unc, offset=off_ev, seed=7
        )
        assert np.all(si[:, 0] <= si[:, 1]), name
        np.testing.assert_allclose(si, np.asarray(res["si_resp"]), rtol=0.08, atol=0.04, err_msg=name)

        sim = model.simulate(
            X_ev, n_draws=n_draws, freq=freq, unconditional=unc, offset=off_ev, seed=7
        )
        r_mu = np.asarray(res["mu"], dtype=float)
        r_var_total = float(res["sig2"]) * np.asarray(res["var_mu"], dtype=float) + np.asarray(res["se_mu"], dtype=float) ** 2
        np.testing.assert_allclose(sim.mean(axis=0), r_mu, rtol=0.10, atol=0.06, err_msg=name)
        np.testing.assert_allclose(sim.var(axis=0), r_var_total, rtol=0.22, atol=0.06, err_msg=name)

