"""Family-aware prediction, interval, and residual behavior."""

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli.eilers import GAMCore, LogisticGAM


def _fit_logistic():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    return LogisticGAM(n_splines=10, lam=0.6).fit(x, y), x, y


def test_predict_response_and_se_match_mgcv_delta_method():
    model, x, _ = _fit_logistic()
    eta, se_eta = model.predict(x, type="link", se_fit=True)

    mu, se_mu = model.predict(x, type="response", se_fit=True)
    expected_mu = expit(eta)
    np.testing.assert_allclose(mu, expected_mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        se_mu, expected_mu * (1.0 - expected_mu) * se_eta, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(model.predict(x), expected_mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.fitted(x), expected_mu, rtol=1e-12, atol=1e-12)

    offset = np.linspace(-0.3, 0.2, len(x))
    eta_offset = model.predict(x, type="link", offset=offset)
    np.testing.assert_allclose(eta_offset, eta + offset, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        model.predict(x, offset=offset), expit(eta + offset), rtol=1e-12, atol=1e-12
    )


def test_confidence_intervals_on_link_scale():
    model, _, _ = _fit_logistic()
    x = np.linspace(0.1, 0.9, 9)
    eta, se_eta = model.predict(x, type="link", se_fit=True)
    z = stats.norm.ppf(0.975)

    intervals = model.confidence_intervals(x, width=0.95)
    expected = np.column_stack([expit(eta - z * se_eta), expit(eta + z * se_eta)])
    np.testing.assert_allclose(intervals, expected, rtol=1e-12, atol=1e-12)
    assert np.all(intervals[:, 0] < intervals[:, 1])
    assert np.all((intervals > 0.0) & (intervals < 1.0))


def test_prediction_intervals_raise_for_binomial():
    model, x, _ = _fit_logistic()
    with pytest.raises(
        NotImplementedError,
        match="prediction intervals are not defined for non-Gaussian families",
    ):
        model.prediction_intervals(x[:5])


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_residual_types_match_r_glm():
    rng = np.random.default_rng(123)
    x = np.linspace(-2.0, 2.0, 80)
    y = rng.binomial(1, expit(0.4 + 1.1 * x)).astype(float)
    weights = rng.uniform(0.5, 1.5, len(x))
    result = run_r(
        """
        d <- data.frame(x=payload$x, y=payload$y, w=payload$w)
        fit <- glm(y ~ x, family=binomial(), data=d, weights=w)
        pearson <- residuals(fit, type="pearson")
        cat(toJSON(list(
          deviance=as.numeric(residuals(fit, type="deviance")),
          pearson=as.numeric(pearson),
          scaled=as.numeric(pearson / sqrt(summary(fit)$dispersion)),
          working=as.numeric(residuals(fit, type="working")),
          response=as.numeric(residuals(fit, type="response"))
        ), digits=16))
        """,
        {"x": x, "y": y, "w": weights},
    )
    model = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)

    for residual_type, key in (
        ("deviance", "deviance"),
        ("pearson", "pearson"),
        ("scaled.pearson", "scaled"),
        ("working", "working"),
        ("response", "response"),
    ):
        np.testing.assert_allclose(
            model.residuals(residual_type),
            np.asarray(result[key]),
            rtol=1e-6,
            atol=1e-8,
            err_msg=residual_type,
        )


def test_working_residuals_are_nan_on_zero_weight_rows():
    rng = np.random.default_rng(123)
    x = np.linspace(-2.0, 2.0, 80)
    y = rng.binomial(1, expit(0.4 + 1.1 * x)).astype(float)
    weights = rng.uniform(0.5, 1.5, len(x))
    zero_rows = np.array([3, 17, 51])
    weights[zero_rows] = 0.0
    model = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)

    mu = model.fitted()
    expected = (y - mu) / (mu * (1.0 - mu))
    expected[zero_rows] = np.nan
    np.testing.assert_allclose(
        model.residuals("working"), expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_predict_response_matches_pygam_fixed_lam():
    pygam = pytest.importorskip("pygam")
    model, x, y = _fit_logistic()
    reference = pygam.LogisticGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(model.predict(x), reference.predict_mu(x), rtol=1e-4)


def test_saturated_mu_residuals_use_eta_and_clipped_variance():
    rng = np.random.default_rng(7)
    x0 = np.linspace(-1.0, 1.0, 12)
    formula_offset = np.array([0.0, 0.2, -0.3, 0.1, 20.0, 20.0, -20.0, 0.4, 21.0, 0.0, -0.5, 0.3])
    explicit_offset = np.array([0.1, -0.2, 0.0, 0.2, 20.0, 20.0, -20.0, -0.1, 21.0, 0.3, 0.2, -0.2])
    X = np.column_stack([x0, formula_offset])
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1], dtype=float)
    weights = rng.uniform(0.5, 1.5, len(y))

    model = GAMCore("l(0) + offset(1)", family="binomial").fit(
        X, y, weights=weights, offset=explicit_offset
    )
    eta = model.predict(X, type="link", offset=explicit_offset)
    mu = expit(eta)
    # Force literal float64 saturation (expit(>=37) == 1.0) on extreme rows.
    assert np.any(mu == 1.0)
    model._training_fitted = mu.copy()

    expected_working = (y - mu) / model._fam.link.dmu_deta(eta)
    working = model.residuals("working")
    assert np.all(np.isfinite(working))
    np.testing.assert_allclose(working, expected_working, rtol=1e-12, atol=1e-12)

    expected_pearson = (
        np.sqrt(weights) * (y - mu) / np.sqrt(model._fam.variance(model._fam.clip_mu(mu)))
    )
    pearson = model.residuals("pearson")
    scaled = model.residuals("scaled.pearson")
    assert np.all(np.isfinite(pearson))
    assert np.all(np.isfinite(scaled))
    np.testing.assert_allclose(pearson, expected_pearson, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled, expected_pearson, rtol=1e-12, atol=1e-12)

    # Fallback path when _training_x is unavailable must also stay finite on mu in {0, 1}.
    model._training_x = None
    model._training_fitted = np.where(np.arange(len(y)) % 2 == 0, 0.0, 1.0)
    fallback_working = model.residuals("working")
    assert np.all(np.isfinite(fallback_working))


def test_zero_weight_rows_with_saturated_mu_residuals():
    rng = np.random.default_rng(19)
    x = np.linspace(-2.0, 2.0, 20)
    y = rng.binomial(1, expit(0.5 * x)).astype(float)
    weights = rng.uniform(0.5, 1.5, len(x))
    zero_rows = np.array([0, 1, 2, 3])
    weights[zero_rows] = 0.0
    y[zero_rows] = np.array([0.0, 1.0, 0.0, 1.0])

    model = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)
    mu = model.fitted()
    mu[zero_rows] = np.array([0.0, 0.0, 1.0, 1.0])
    model._training_fitted = mu

    pearson = model.residuals("pearson")
    scaled = model.residuals("scaled.pearson")
    working = model.residuals("working")

    np.testing.assert_array_equal(pearson[zero_rows], np.zeros(len(zero_rows)))
    np.testing.assert_array_equal(scaled[zero_rows], np.zeros(len(zero_rows)))
    assert np.all(np.isnan(working[zero_rows]))
    assert np.all(np.isfinite(np.delete(pearson, zero_rows)))
    assert np.all(np.isfinite(np.delete(scaled, zero_rows)))
    assert np.all(np.isfinite(np.delete(working, zero_rows)))
