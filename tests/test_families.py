"""Unit and R-oracle tests for shared exponential-family definitions."""

from __future__ import annotations

import numpy as np
import pytest

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._families import resolve_family


def test_logit_link_derivatives_match_finite_differences():
    link = resolve_family("binomial").link
    h = 1e-3

    for eta in [-30.0, -1.0, 0.0, 1.0, 30.0]:
        first = (link.link_inv(eta + h) - link.link_inv(eta - h)) / (2 * h)
        second = (
            link.link_inv(eta + h) - 2 * link.link_inv(eta) + link.link_inv(eta - h)
        ) / h**2
        third = (
            link.link_inv(eta + 2 * h)
            - 2 * link.link_inv(eta + h)
            + 2 * link.link_inv(eta - h)
            - link.link_inv(eta - 2 * h)
        ) / (2 * h**3)

        np.testing.assert_allclose(first, link.dmu_deta(eta), rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(second, link.d2mu_deta2(eta), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(third, link.d3mu_deta3(eta), rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_binomial_deviance_and_aic_match_r():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    mu = np.array([0.05, 0.3, 0.7, 0.95])
    w = np.array([1.0, 2.0, 0.5, 1.0])
    result = run_r(
        """
        y <- payload$y
        mu <- payload$mu
        w <- payload$w
        fam <- binomial()
        dev <- fam$dev.resids(y, mu, w)
        aic <- fam$aic(y, 1, mu, w)
        cat(toJSON(list(dev_resids=dev, aic=aic), auto_unbox=TRUE, digits=16))
        """,
        {"y": y, "mu": mu, "w": w},
    )
    family = resolve_family("binomial")

    np.testing.assert_allclose(
        family.deviance_resids(y, mu, w), result["dev_resids"], rtol=1e-12, atol=1e-12
    )
    const = result["aic"] - np.sum(result["dev_resids"])
    np.testing.assert_allclose(
        family.deviance(y, mu, w) + const, result["aic"], rtol=1e-12, atol=1e-12
    )


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_binomial_loglik_matches_r_glm():
    y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    result = run_r(
        """
        y <- payload$y
        fit <- glm(y ~ 1, family=binomial())
        cat(toJSON(
            list(mu=as.numeric(fitted(fit)), loglik=as.numeric(logLik(fit))),
            auto_unbox=TRUE,
            digits=16
        ))
        """,
        {"y": y},
    )
    mu = np.asarray(result["mu"])
    w = np.ones_like(y)

    np.testing.assert_allclose(
        resolve_family("binomial").loglik(y, mu, w),
        result["loglik"],
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_null_deviance_with_offset_matches_r():
    y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    off = np.array([-0.4, 0.2, 0.7, -0.1, 0.3, -0.8, 0.5, 0.1])
    result = run_r(
        """
        y <- payload$y
        off <- payload$off
        fit <- glm(y ~ 1 + offset(off), family=binomial())
        cat(toJSON(list(null_deviance=fit$null.deviance), auto_unbox=TRUE, digits=16))
        """,
        {"y": y, "off": off},
    )

    actual = resolve_family("binomial").null_deviance(y, np.ones_like(y), off, True)
    np.testing.assert_allclose(actual, result["null_deviance"], rtol=1e-8, atol=1e-10)


def test_validate_y_rejects_out_of_domain_and_two_column():
    family = resolve_family("binomial")
    with pytest.raises(ValueError, match=r"between 0 and 1"):
        family.validate_y(np.array([-0.1, 0.5]), np.ones(2))
    with pytest.raises(ValueError, match=r"two-column.*not supported"):
        family.validate_y(np.zeros((4, 2)), np.ones(4))

    for value in [0.0, 1.0]:
        y = np.full(4, value)
        np.testing.assert_array_equal(family.validate_y(y, np.ones(4)), y)


def test_deviance_loglik_finite_at_boundary_mu():
    family = resolve_family("binomial")
    y = np.array([0.0, 1.0, 1.0, 0.0])
    mu = np.array([0.0, 1.0, 0.0, 1.0])
    w = np.ones_like(y)

    assert np.isfinite(family.deviance(y, mu, w))
    assert np.isfinite(family.loglik(y, mu, w))


def test_resolve_family_rejects_unimplemented():
    with pytest.raises(ValueError, match=r"poisson.*gaussian.*binomial"):
        resolve_family("poisson")
    with pytest.raises(ValueError, match=r"probit.*not implemented"):
        resolve_family("binomial", "probit")

    family = resolve_family()
    assert family.name == "gaussian"
    assert family.link.name == "identity"
    assert family.is_gaussian_identity


def test_deviance_resids_nonnegative_and_matches_r():
    family = resolve_family("binomial")
    p = np.linspace(1e-6, 1.0 - 1e-6, 1000)
    w = np.ones_like(p)
    exact = family.deviance_resids(p, p, w)
    assert np.all(exact >= 0.0)
    assert np.max(exact) == 0.0

    if RSCRIPT_PATH is not None:
        y = np.array([0.0, 1.0, 0.25, 0.75, 0.0, 1.0])
        mu = np.array([1e-8, 1.0 - 1e-8, 0.25, 0.75, 1e-10, 1.0 - 1e-10])
        w_mix = np.array([1.0, 2.5, 0.5, 3.0, 0.0, 1.5])
        r = run_r(
            """
            dev <- binomial()$dev.resids(payload$y, payload$mu, payload$w)
            cat(toJSON(list(dev=dev), auto_unbox=TRUE, digits=16))
            """,
            {"y": y, "mu": mu, "w": w_mix},
        )
        actual = family.deviance_resids(y, mu, w_mix)
        assert np.all(actual >= 0.0)
        np.testing.assert_allclose(actual, r["dev"], rtol=1e-12, atol=1e-12)
