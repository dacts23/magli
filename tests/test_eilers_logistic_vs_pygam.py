"""Fixed-smoothing Eilers logistic PIRLS parity and numerical-stability tests."""

import warnings

import numpy as np
import pytest
from scipy.special import expit

import magli.eilers._solver as solver
from magli._families import resolve_family
from magli.eilers import LinGAM
from magli.eilers._solver import solve_pirls_family


def _solver_inputs(x, lam=0.6):
    model = LinGAM(n_splines=10, lam=lam)
    x_2d = np.asarray(x, dtype=float).reshape(-1, 1)
    model._compile(x_2d)
    X, _ = model._hstack_weighted_terms(model._terms, x_2d, None, True)
    P = model._build_penalty()
    model._compute_coef_slices()
    return X, P, model._terms, model._coef_slices


def _solve(X, y, weights, P, terms, coef_slices, **kwargs):
    return solve_pirls_family(
        X,
        y,
        weights,
        None,
        P,
        resolve_family("binomial"),
        terms,
        coef_slices,
        True,
        **kwargs,
    )


def test_fixed_lam_solver_matches_pygam():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    eta_true = 2.0 * np.sin(2.0 * np.pi * x)
    y = rng.binomial(1, expit(eta_true)).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)

    result = _solve(X, y, np.ones_like(y), P, terms, coef_slices)
    pg = pygam.LogisticGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(result["coef"], pg.coef_, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(result["edf"], pg.statistics_["edof"], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(result["deviance"], pg.statistics_["deviance"], rtol=1e-4, atol=1e-8)


def test_first_update_does_not_increase_penalized_deviance(monkeypatch):
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)
    weights = np.ones_like(y)
    family = resolve_family("binomial")
    start_eta = family.link.link(family.init_mu(y, weights))
    start_coef = np.linalg.lstsq(X, start_eta, rcond=None)[0]
    start_mu = family.clip_mu(family.link.link_inv(np.clip(X @ start_coef, -50.0, 50.0)))
    initial_objective = 0.5 * family.deviance(y, start_mu, weights)
    initial_objective += 0.5 * start_coef @ P @ start_coef

    real_factors = solver._pirls_factors

    def overshooting_factors(R, P):
        U1, B_q, V_inv = real_factors(R, P)
        return U1, B_q * 1e12, V_inv

    monkeypatch.setattr(solver, "_pirls_factors", overshooting_factors)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = _solve(X, y, weights, P, terms, coef_slices, max_iter=1)

    result_objective = 0.5 * result["deviance"] + 0.5 * result["coef"] @ P @ result["coef"]
    assert result_objective <= initial_objective


def test_step_halving_handles_separation():
    x = np.linspace(0.0, 1.0, 200)
    y = (x > 0.5).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _solve(X, y, np.ones_like(y), P, terms, coef_slices)

    assert np.all(np.isfinite(result["coef"]))
    assert np.all(np.isfinite(result["eta"]))
    assert np.all((result["mu"] > 0.0) & (result["mu"] < 1.0))
    assert result["n_iter"] <= 100
    assert all(issubclass(item.category, RuntimeWarning) for item in caught)


def test_zero_weight_rows_excluded():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 120)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    X, P, terms, coef_slices = _solver_inputs(x)
    weights = np.ones_like(y)
    zero_rows = np.array([3, 17, 51, 89, 110])
    weights[zero_rows] = 0.0

    full = _solve(X, y, weights, P, terms, coef_slices)
    keep = weights > 0.0
    reduced = _solve(X[keep], y[keep], weights[keep], P, terms, coef_slices)

    np.testing.assert_allclose(full["coef"], reduced["coef"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(full["deviance"], reduced["deviance"], rtol=1e-8, atol=1e-10)
