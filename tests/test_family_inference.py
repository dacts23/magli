"""Family-aware likelihood, summary, influence, and diagnostic tests."""

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._diagnostics import check_basis_dim
from magli._plotting import plot_diagnostics
from magli.eilers import GAMCore, LogisticGAM


def _make_glm_data():
    rng = np.random.default_rng(123)
    x = np.linspace(-2.0, 2.0, 80)
    y = rng.binomial(1, expit(0.4 + 1.1 * x)).astype(float)
    weights = rng.uniform(0.5, 1.5, len(x))
    return x, y, weights


def _make_smooth_data():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)
    return x, y


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_loglik_aic_match_r_glm():
    x, y, weights = _make_glm_data()
    result = run_r(
        """
        d <- data.frame(x=payload$x, y=payload$y, w=payload$w)
        fit_unw <- glm(y ~ x, family=binomial(), data=d)
        fit_w <- glm(y ~ x, family=binomial(), data=d, weights=w)
        mu_w <- fitted(fit_w)
        ll_w <- sum(d$w * (d$y * log(mu_w) + (1 - d$y) * log(1 - mu_w)))
        cat(toJSON(list(
          loglik_unw=as.numeric(logLik(fit_unw)),
          aic_unw=as.numeric(AIC(fit_unw)),
          loglik_w=ll_w,
          aic_w=-2 * ll_w + 2 * fit_w$rank
        ), digits=16, auto_unbox=TRUE))
        """,
        {"x": x, "y": y, "w": weights},
    )
    model_unw = GAMCore("l(0)", family="binomial").fit(x, y)
    np.testing.assert_allclose(model_unw.loglikelihood(), result["loglik_unw"], rtol=1e-6)
    np.testing.assert_allclose(model_unw.aic(), result["aic_unw"], rtol=1e-6)

    # R's binomial()$aic rounds fractional weights inside dbinom; compare against
    # the exact weighted Bernoulli log-likelihood at R's fitted probabilities.
    model_w = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)
    np.testing.assert_allclose(model_w.loglikelihood(), result["loglik_w"], rtol=1e-6)
    np.testing.assert_allclose(model_w.aic(), result["aic_w"], rtol=1e-6)


def test_loglik_aic_match_pygam_fixed_lam():
    pygam = pytest.importorskip("pygam")
    x, y = _make_smooth_data()
    model = LogisticGAM(n_splines=10, lam=0.6).fit(x, y)
    reference = pygam.LogisticGAM(pygam.s(0, n_splines=10, lam=0.6)).fit(x, y)

    np.testing.assert_allclose(
        model.loglikelihood(), reference.statistics_["loglikelihood"], rtol=1e-4
    )
    np.testing.assert_allclose(model.aic(), reference.statistics_["AIC"], rtol=1e-4)


def test_summary_reports_binomial_z_and_chisq():
    x, y = _make_smooth_data()
    model = GAMCore("l(0) + s(0, n_splines=10, lam=0.6)", family="binomial").fit(x, y)
    sd = model.summary_dict()
    text = sd["summary"]

    assert "Family: binomial" in text
    assert "Link function: logit" in text
    assert "UBRE =" in text
    assert "GCV =" not in text
    assert "z value" in text
    assert "Pr(>|z|)" in text
    assert "Chi.sq" in text
    assert sd["method"] == "UBRE"
    assert sd["est_disp"] is False

    for row in sd["p_table"]:
        expected_p = float(2.0 * stats.norm.sf(abs(row["stat"])))
        np.testing.assert_allclose(row["p_value"], expected_p, rtol=1e-12, atol=1e-12)

    assert len(sd["s_table"]) == 1
    s_row = sd["s_table"][0]
    assert np.isnan(s_row["f"])
    assert np.isfinite(s_row["chi_sq"])
    assert s_row["chi_sq"] == s_row["stat"]


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_influence_and_cooks_match_r_glm():
    x, y, weights = _make_glm_data()
    result = run_r(
        """
        d <- data.frame(x=payload$x, y=payload$y, w=payload$w)
        fit <- glm(
          y ~ x, family=binomial(), data=d, weights=w,
          control=glm.control(epsilon=1e-12)
        )
        cat(toJSON(list(
          hat=as.numeric(influence(fit)$hat),
          cooks=as.numeric(cooks.distance(fit))
        ), digits=16))
        """,
        {"x": x, "y": y, "w": weights},
    )
    model = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)

    np.testing.assert_allclose(model.influence(), result["hat"], rtol=1e-6)
    np.testing.assert_allclose(model.cooks_distance(), result["cooks"], rtol=1e-6)


def test_anova_defaults_to_chisq_for_binomial():
    x, y = _make_smooth_data()
    m0 = GAMCore("l(0)", family="binomial").fit(x, y)
    m1 = GAMCore("s(0, n_splines=10, lam=0.6)", family="binomial").fit(x, y)

    an = m0.anova(m1)
    assert an["test"] == "Chisq"
    dev0 = m0.deviance()
    dev1 = m1.deviance()
    df_diff = an["df"][1]
    expected_p = float(stats.chi2.sf(dev0 - dev1, df_diff))
    np.testing.assert_allclose(an["res_dev"], [dev0, dev1], rtol=1e-12)
    np.testing.assert_allclose(an["deviance"][1], dev0 - dev1, rtol=1e-12)
    np.testing.assert_allclose(an["p_value"][1], expected_p, rtol=1e-6)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_deviance_explained_and_null_deviance_match_r_glm():
    x, y, weights = _make_glm_data()
    result = run_r(
        """
        d <- data.frame(x=payload$x, y=payload$y, w=payload$w)
        fit <- glm(
          y ~ x, family=binomial(), data=d, weights=w,
          control=glm.control(epsilon=1e-12)
        )
        cat(toJSON(list(
          null_deviance=as.numeric(fit$null.deviance),
          deviance=as.numeric(fit$deviance)
        ), digits=16, auto_unbox=TRUE))
        """,
        {"x": x, "y": y, "w": weights},
    )
    model = GAMCore("l(0)", family="binomial").fit(x, y, weights=weights)

    expected_dev_expl = 1.0 - result["deviance"] / result["null_deviance"]
    np.testing.assert_allclose(
        model.statistics_["null_deviance"], result["null_deviance"], rtol=1e-6
    )
    np.testing.assert_allclose(model.deviance(), result["deviance"], rtol=1e-6)
    np.testing.assert_allclose(
        model.deviance_explained(), expected_dev_expl, rtol=1e-6
    )


def test_check_basis_dim_uses_deviance_residuals_for_binomial():
    x, y = _make_smooth_data()
    model = LogisticGAM(n_splines=10, lam=0.6).fit(x, y)

    rsd_dev = model.residuals("deviance")
    rsd_resp = model.residuals("response")
    x_ord = np.argsort(x, kind="mergesort")
    v_dev = float(np.mean(np.diff(rsd_dev[x_ord]) ** 2) / 2.0)
    k_dev = v_dev / float(np.mean(rsd_dev**2))
    v_resp = float(np.mean(np.diff(rsd_resp[x_ord]) ** 2) / 2.0)
    k_resp = v_resp / float(np.mean(rsd_resp**2))
    assert abs(k_dev - k_resp) > 1e-4

    chk = check_basis_dim(model, x, y, n_rep=20, seed=0)
    np.testing.assert_allclose(chk["k_index"][0], k_dev, rtol=1e-12)


def test_zero_weight_rows_influence_cooks_and_check():
    x, y = _make_smooth_data()
    weights = np.ones_like(y)
    zero_rows = np.array([15, 67, 134])
    weights[zero_rows] = 0.0
    active = weights > 0.0

    full = GAMCore("s(0, n_splines=10, lam=0.6)", family="binomial").fit(
        x, y, weights=weights
    )
    reduced = GAMCore("s(0, n_splines=10, lam=0.6)", family="binomial").fit(
        x[active], y[active], weights=weights[active]
    )

    hat = full.influence()
    np.testing.assert_array_equal(hat[zero_rows], np.zeros(len(zero_rows)))
    np.testing.assert_allclose(hat[active], reduced.influence(), rtol=1e-10, atol=1e-10)

    cooks = full.cooks_distance()
    assert np.all(np.isfinite(cooks))
    np.testing.assert_array_equal(cooks[zero_rows], np.zeros(len(zero_rows)))

    chk = check_basis_dim(full, x, y, weights=weights, n_rep=20, seed=0)
    assert np.isfinite(chk["k_index"][0])


def test_plot_diagnostics_binomial_uses_link_and_deviance_residuals():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    x, y = _make_smooth_data()
    model = LogisticGAM(n_splines=10, lam=0.6).fit(x, y)
    fig, axes = plot_diagnostics(model, x, y)
    try:
        offsets = axes[1].collections[0].get_offsets()
        np.testing.assert_allclose(
            offsets[:, 0], model.predict(x, type="link"), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            offsets[:, 1], model.residuals("deviance"), rtol=1e-12, atol=1e-12
        )
        title4 = axes[3].get_title()
        assert "Dev. expl." in title4
        assert "R^2" not in title4
    finally:
        plt.close(fig)


def test_readme_logistic_gam_smoke():
    import magli.eilers
    import magli.wood

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 200)
    y = rng.binomial(1, expit(2.0 * np.sin(2.0 * np.pi * x))).astype(float)

    eilers_model = magli.eilers.LogisticGAM(n_splines=10).gridsearch(x, y)
    p_eilers = eilers_model.predict(x)
    assert p_eilers.shape == y.shape
    assert np.all((p_eilers > 0.0) & (p_eilers < 1.0))
    eilers_summary = eilers_model.summary()
    assert isinstance(eilers_summary, str) and "binomial" in eilers_summary

    wood_model = magli.wood.GAMCore("s(0)", family="binomial").fit(x, y)
    p_wood = wood_model.predict(x)
    assert p_wood.shape == y.shape
    assert np.all((p_wood > 0.0) & (p_wood < 1.0))
    wood_summary = wood_model.summary()
    assert isinstance(wood_summary, str) and "binomial" in wood_summary
