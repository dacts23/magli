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
    with pytest.raises(ValueError, match=r"normalize_y_weights"):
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
    with pytest.raises(ValueError, match=r"gamma.*gaussian.*binomial.*poisson"):
        resolve_family("gamma")
    with pytest.raises(ValueError, match=r"logit.*not implemented"):
        resolve_family("poisson", "logit")
    with pytest.raises(ValueError, match=r"log.*not implemented"):
        resolve_family("binomial", "log")
    with pytest.raises(ValueError, match=r"probit.*not implemented"):
        resolve_family("gaussian", "probit")

    for fam_name, links in [
        ("gaussian", ("identity", "log", "inverse")),
        ("binomial", ("logit", "probit", "cloglog")),
        ("poisson", ("log", "sqrt", "identity")),
    ]:
        for link_name in links:
            f = resolve_family(fam_name, link_name)
            assert f.name == fam_name
            assert f.link.name == link_name
            assert f.canonical_link == links[0]
            assert f.known_scale == (fam_name in ("binomial", "poisson"))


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


def test_log_link_derivatives_match_finite_differences():
    link = resolve_family("poisson").link
    h = 1e-3

    for eta in [-5.0, -1.0, 0.0, 1.0, 4.0]:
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
        np.testing.assert_allclose(second, link.d2mu_deta2(eta), rtol=1e-5, atol=1e-10)
        np.testing.assert_allclose(third, link.d3mu_deta3(eta), rtol=1e-4, atol=1e-8)

    np.testing.assert_allclose(link.link(link.link_inv(np.array([-10.0, 0.0, 10.0]))), [-10.0, 0.0, 10.0])
    assert np.isfinite(link.link_inv(750.0))
    assert np.isfinite(link.link_inv(-750.0))


def test_poisson_validate_y_and_clip_mu():
    family = resolve_family("poisson")
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        family.validate_y(np.array([-1.0, 2.0]), np.ones(2))
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        family.validate_y(np.array([np.nan, 1.0]), np.ones(2))
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        family.validate_y(np.array([np.inf, 1.0]), np.ones(2))

    y = np.array([0.0, 0.5, 3.0, 100.0])
    np.testing.assert_array_equal(family.validate_y(y, np.ones(4)), y)
    tiny = np.finfo(float).tiny
    np.testing.assert_allclose(
        family.clip_mu(np.array([0.0, 1e-15, 5.0, 1000.0])),
        [tiny, 1e-15, 5.0, 1000.0],
        rtol=0.0,
        atol=0.0,
    )


def test_poisson_deviance_from_eta_overflow_and_inactive():
    family = resolve_family("poisson")
    y = np.array([0.0, 2.0, 5.0])
    eta = np.array([-40.0, 0.5, 1.2])
    w = np.array([1.0, 2.0, 0.0])

    dev = family.deviance_from_eta(y, eta, w)
    assert np.isfinite(dev) and dev >= 0.0
    np.testing.assert_allclose(dev, family.deviance(y, np.exp(eta), w), rtol=1e-12, atol=1e-12)

    # Active-row overflow yields inf cleanly; inactive-row overflow is ignored.
    assert np.isinf(family.deviance_from_eta(y, np.array([0.0, 750.0, 0.0]), w))
    assert np.isfinite(family.deviance_from_eta(y, np.array([0.0, 0.5, 999.0]), w))
    np.testing.assert_allclose(
        family.deviance_from_eta(y, np.array([0.0, 0.5, 999.0]), w),
        family.deviance_from_eta(y, np.array([0.0, 0.5, 0.0]), w),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_poisson_deviance_loglik_ls_sat_and_null_match_r():
    y = np.array([0.0, 1.0, 3.0, 7.0, 0.0, 12.0])
    mu = np.array([0.2, 1.5, 2.8, 6.0, 0.8, 10.5])
    w = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 3.0])
    off = np.array([-0.5, 0.2, 0.7, -0.1, 0.3, -0.8])
    r = run_r(
        """
        y <- payload$y; mu <- payload$mu; w <- payload$w; off <- payload$off
        fam <- poisson()
        dev <- fam$dev.resids(y, mu, w)
        aic <- fam$aic(y, 1, mu, w)
        fam_ls <- mgcv::fix.family.ls(fam)
        ls_unw <- as.numeric(fam_ls$ls(y, rep(1, length(y)), 1, 1)[1])
        ls_w <- as.numeric(fam_ls$ls(y, w, 1, 1)[1])
        fit_null <- glm(y ~ 1, family=poisson(), weights=w)
        fit_off <- glm(y ~ 1 + offset(off), family=poisson(), weights=w)
        fit_zero <- glm(rep(0, length(y)) ~ 1, family=poisson())
        cat(toJSON(list(
          dev_resids = dev,
          aic = aic,
          ll_unw = sum(dpois(y, mu, log=TRUE)),
          ll_w = sum(w * dpois(y, mu, log=TRUE)),
          ls_unw = ls_unw,
          ls_w = ls_w,
          null_dev = fit_null$null.deviance,
          null_dev_off = fit_off$null.deviance,
          null_dev_zero = fit_zero$null.deviance
        ), auto_unbox=TRUE, digits=16))
        """,
        {"y": y, "mu": mu, "w": w, "off": off},
    )
    family = resolve_family("poisson")
    np.testing.assert_allclose(
        family.deviance_resids(y, mu, w), r["dev_resids"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        family.loglik(y, mu, np.ones_like(y)), r["ll_unw"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(family.loglik(y, mu, w), r["ll_w"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        -2.0 * family.loglik(y, mu, w), r["aic"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        family.ls_sat(y, np.ones_like(y)), r["ls_unw"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(family.ls_sat(y, w), r["ls_w"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        family.null_deviance(y, w, None, True), r["null_dev"], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        family.null_deviance(y, w, off, True), r["null_dev_off"], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        family.null_deviance(np.zeros_like(y), np.ones_like(y), None, True),
        r["null_dev_zero"],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("family_name", "link_name", "etas"),
    [
        ("binomial", "probit", [-3.0, -1.0, 0.0, 1.0, 3.0]),
        ("binomial", "cloglog", [-3.0, -1.0, 0.0, 0.8, 1.5]),
        ("poisson", "sqrt", [0.8, 1.5, 3.0, 5.0]),
        ("gaussian", "inverse", [0.5, 1.0, 2.0, -1.5]),
    ],
)
def test_noncanonical_link_derivatives_match_finite_differences(family_name, link_name, etas):
    link = resolve_family(family_name, link_name).link
    h = 1e-3
    for eta in etas:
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
        np.testing.assert_allclose(first, link.dmu_deta(eta), rtol=1e-5, atol=1e-10)
        np.testing.assert_allclose(second, link.d2mu_deta2(eta), rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(third, link.d3mu_deta3(eta), rtol=1e-3, atol=1e-5)
        mu = link.link_inv(eta)
        if np.isfinite(mu) and (link_name != "sqrt" or eta > 0):
            np.testing.assert_allclose(link.link(mu), eta, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    ("family_name", "link_name", "y_vals", "eta_vals"),
    [
        ("binomial", "logit", [0.0, 1.0, 0.3], [-1.5, 0.2, 1.1]),
        ("binomial", "probit", [0.0, 1.0, 0.3], [-2.0, 0.3, 1.5]),
        ("binomial", "cloglog", [0.0, 1.0, 0.3], [-2.0, 0.1, 0.9]),
        ("poisson", "log", [0.0, 2.0, 7.0], [-1.0, 0.4, 1.2]),
        ("poisson", "sqrt", [0.0, 3.0, 9.0], [1.2, 2.0, 3.2]),
        ("poisson", "identity", [0.0, 3.0, 9.0], [1.5, 3.5, 8.0]),
        ("gaussian", "log", [1.0, 4.0, 9.0], [0.2, 1.1, 1.8]),
        ("gaussian", "inverse", [0.5, 1.5, 3.0], [0.4, 0.8, 1.7]),
    ],
)
def test_weights_and_derivs_match_finite_differences(family_name, link_name, y_vals, eta_vals):
    fam = resolve_family(family_name, link_name)
    y = np.asarray(y_vals, dtype=float)
    eta = np.asarray(eta_vals, dtype=float)
    w = np.array([1.0, 2.0, 1.5])
    active = w > 0.0
    mu = fam.link.link_inv(eta)
    _, _, dW_F, dW_N = fam.weights_and_derivs(y, mu, eta, w, active)
    h = 1e-6
    wf_p, wn_p, _, _ = fam.weights_and_derivs(y, fam.link.link_inv(eta + h), eta + h, w, active)
    wf_m, wn_m, _, _ = fam.weights_and_derivs(y, fam.link.link_inv(eta - h), eta - h, w, active)
    np.testing.assert_allclose(dW_F, (wf_p - wf_m) / (2.0 * h), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(dW_N, (wn_p - wn_m) / (2.0 * h), rtol=1e-6, atol=1e-7)


def test_normalize_y_weights_two_column_binomial():
    fam = resolve_family("binomial")
    y2 = np.array([[0.0, 5.0], [3.0, 7.0], [0.0, 0.0], [4.0, 0.0]])
    y_prop, w_eff = fam.normalize_y_weights(y2, None)
    np.testing.assert_allclose(y_prop, [0.0, 0.3, 0.0, 1.0])
    np.testing.assert_allclose(w_eff, [5.0, 10.0, 0.0, 4.0])

    extra = np.array([2.0, 0.5, 3.0, 1.5])
    _, w_extra = fam.normalize_y_weights(y2, extra)
    np.testing.assert_allclose(w_extra, [10.0, 5.0, 0.0, 6.0])

    with pytest.raises(ValueError, match="non-negative"):
        fam.normalize_y_weights(np.array([[-1.0, 2.0], [1.0, 1.0]]), None)
    with pytest.raises(ValueError, match="positive trial count"):
        fam.normalize_y_weights(np.zeros((3, 2)), None)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript not installed.")
def test_noncanonical_and_twocol_null_deviance_loglik_ls_sat_match_r():
    off = np.array([-0.05, 0.02, 0.06, -0.02, 0.01, 0.03])
    w = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 2.5])
    succ = np.array([1.0, 4.0, 0.0, 5.0, 3.0, 7.0])
    fail = np.array([4.0, 2.0, 5.0, 1.0, 3.0, 1.0])
    y_p = np.array([1.0, 4.0, 2.0, 7.0, 3.0, 9.0])
    y_g = np.array([1.2, 2.5, 3.1, 0.9, 2.0, 4.2])
    r = run_r(
        """
        off <- payload$off; w <- payload$w
        succ <- payload$succ; fail <- payload$fail
        y_p <- payload$y_p; y_g <- payload$y_g
        nd <- function(fit) as.numeric(fit$null.deviance)
        ls1 <- function(fam, y, wt, sc=1) as.numeric(mgcv::fix.family.ls(fam)$ls(y, wt, 1, sc)[1])
        f_2c <- glm(cbind(succ, fail) ~ 1 + offset(off), family=binomial("logit"))
        f_pr <- glm(cbind(succ, fail) ~ 1 + offset(off), family=binomial("probit"))
        f_cl <- glm(cbind(succ, fail) ~ 1 + offset(off), family=binomial("cloglog"))
        f_ps <- glm(y_p ~ 1 + offset(off), family=poisson("sqrt"), weights=w)
        f_pi <- glm(y_p ~ 1 + offset(off), family=poisson("identity"), weights=w)
        f_gl <- glm(y_g ~ 1 + offset(off), family=gaussian("log"), weights=w)
        f_gi <- glm(y_g ~ 1 + offset(off), family=gaussian("inverse"), weights=w)
        cat(toJSON(list(
          nd_2c = nd(f_2c), ll_2c = as.numeric(logLik(f_2c)), ls_2c = ls1(binomial(), succ/(succ+fail), succ+fail),
          nd_pr = nd(f_pr), nd_cl = nd(f_cl),
          nd_ps = nd(f_ps), nd_pi = nd(f_pi),
          nd_gl = nd(f_gl), ll_gl = as.numeric(logLik(f_gl)), ls_gl = ls1(gaussian("log"), y_g, w, 0.5),
          nd_gi = nd(f_gi), ll_gi = as.numeric(logLik(f_gi))
        ), auto_unbox=TRUE, digits=16))
        """,
        {"off": off, "w": w, "succ": succ, "fail": fail, "y_p": y_p, "y_g": y_g},
    )
    y2 = np.column_stack([succ, fail])
    y_prop, w_t = resolve_family("binomial").normalize_y_weights(y2, None)
    assert w_t is not None
    np.testing.assert_allclose(
        resolve_family("binomial", "logit").null_deviance(y_prop, w_t, off, True),
        r["nd_2c"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("binomial", "logit").ls_sat(y_prop, w_t),
        r["ls_2c"],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        resolve_family("binomial", "probit").null_deviance(y_prop, w_t, off, True),
        r["nd_pr"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("binomial", "cloglog").null_deviance(y_prop, w_t, off, True),
        r["nd_cl"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("poisson", "sqrt").null_deviance(y_p, w, off, True),
        r["nd_ps"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("poisson", "identity").null_deviance(y_p, w, off, True),
        r["nd_pi"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("gaussian", "log").null_deviance(y_g, w, off, True),
        r["nd_gl"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        resolve_family("gaussian", "log").ls_sat(y_g, w, scale=0.5),
        r["ls_gl"],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        resolve_family("gaussian", "inverse").null_deviance(y_g, w, off, True),
        r["nd_gi"],
        rtol=1e-9,
    )


def test_cloglog_extreme_eta_score_and_derivs():
    fam = resolve_family("binomial", "cloglog")
    eta = np.array([-30.0, -5.0, 0.0, 4.0, 5.0, 10.0])
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    w = np.array([1.0, 2.0, 1.5, 1.0, 3.0, 1.0])
    active = w > 0.0
    mu = fam.link.link_inv(eta)

    W_F, sc = fam.fisher_score_weights(y, mu, eta, w, active)
    u = np.exp(eta)
    q_exact = np.where(u > 37.0, u, u / (-np.expm1(-u)))
    sc_exact = w * (y * q_exact - u)
    np.testing.assert_allclose(sc, sc_exact, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(W_F)) and np.all(W_F > 0.0)

    W_F2, W_N, dW_F, dW_N = fam.weights_and_derivs(y, mu, eta, w, active)
    np.testing.assert_allclose(W_F2, W_F, rtol=1e-12)
    h = 1e-6
    for i in range(len(eta)):
        if eta[i] >= 10.0:
            continue
        wf_p, wn_p, _, _ = fam.weights_and_derivs(
            y[i : i + 1], fam.link.link_inv(eta[i : i + 1] + h), eta[i : i + 1] + h, w[i : i + 1], active[i : i + 1]
        )
        wf_m, wn_m, _, _ = fam.weights_and_derivs(
            y[i : i + 1], fam.link.link_inv(eta[i : i + 1] - h), eta[i : i + 1] - h, w[i : i + 1], active[i : i + 1]
        )
        np.testing.assert_allclose(dW_F[i], (wf_p[0] - wf_m[0]) / (2.0 * h), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(dW_N[i], (wn_p[0] - wn_m[0]) / (2.0 * h), rtol=1e-5, atol=1e-7)
    assert np.all(np.isfinite(W_N))


def test_gaussian_log_null_deviance_nonpositive_mean():
    fam = resolve_family("gaussian", "log")
    y = np.array([-5.0, -2.0, -1.0, 0.5])
    w = np.array([1.0, 2.0, 0.5, 1.5])
    expected = float(np.sum(w * y**2))
    np.testing.assert_allclose(fam.null_deviance(y, w, None, True), expected, rtol=1e-12)
