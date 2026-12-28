"""Regression tests for roadmap items in wood-mgcv-parity-roadmap.md."""

import numpy as np
import pytest

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli.wood import GAMCore, LinGAM

pytestmark = pytest.mark.skipif(
    RSCRIPT_PATH is None, reason="Rscript not installed."
)


def test_edf2_mixed_fixed_free_sp_vs_mgcv():
    rng = np.random.default_rng(123)
    n = 120
    x = rng.uniform(0.0, 1.0, n)
    _ = rng.normal(0.0, 0.25, n)
    _ = rng.uniform(0.4, 2.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    _ = rng.normal(0.0, 0.25, n)
    _ = rng.normal(0.0, 0.25, n)
    y = (
        np.sin(2.0 * np.pi * x)
        + 1.5 * np.sin(2.0 * np.pi * x2)
        + 0.5 * x * x2
        + rng.normal(0.0, 0.25, n)
    )
    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        m <- gam(y ~ s(x0, k = 6, sp = 0.5) + s(x1, k = 6),
                 data = d, method = "REML")
        cat(toJSON(list(
          edf2 = sum(m$edf2), aic = AIC(m), bic = BIC(m), sig2 = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x, "x1": x2, "y": y},
    )
    model = GAMCore("s(0,k=6,sp=0.5)+s(1,k=6)", method="REML").fit(
        np.column_stack([x, x2]), y
    )
    assert np.isclose(model.statistics_["edof_aic"], r["edf2"], atol=1e-6)
    assert np.isclose(model.aic(), r["aic"], atol=1e-4)
    assert np.isclose(model.bic(), r["bic"], atol=1e-4)


@pytest.mark.parametrize("scale", [1e-2, 1e-4])
def test_gcv_y_scale_invariance_vs_mgcv(scale):
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 200)
    y = 2.0 + 3.0 * x + rng.normal(0.0, 1e-3, 200)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y * payload$scale)
        m <- gam(y ~ s(x, k = 10), data = d, method = "GCV.Cp")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)) / payload$scale,
          sp = as.numeric(m$sp),
          edf = sum(m$edf),
          score = as.numeric(m$gcv.ubre) / payload$scale^2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "scale": scale},
    )
    model = GAMCore("s(0,k=10)", method="GCV.Cp").fit(
        x.reshape(-1, 1), y * scale
    )
    base = GAMCore("s(0,k=10)", method="GCV.Cp").fit(
        x.reshape(-1, 1), y
    )
    pred = model.predict(x.reshape(-1, 1)) / scale
    # GCV is invariant to y scaling; on this flat linear-limit surface the
    # exact huge sp is not identifiable, so compare magli across scales and
    # compare fit/edf/score against mgcv.
    assert np.max(np.abs(pred - base.predict(x.reshape(-1, 1)))) < 1e-6
    assert np.isclose(model.statistics_["sp"][0], base.statistics_["sp"][0], rtol=1e-5)
    assert np.isclose(model.edf_, base.edf_, atol=1e-6)
    assert np.max(np.abs(pred - np.asarray(r["fit"]))) < 1e-4
    assert model.statistics_["sp"][0] > 1e4
    assert np.isclose(model.edf_, r["edf"], atol=5e-3)
    assert np.isclose(model.statistics_["GCV"] / scale**2, r["score"], rtol=5e-4)


def test_gcv_extreme_weight_vs_mgcv():
    rng = np.random.default_rng(1)
    n = 60
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    w = np.ones(n)
    w[0] = 1e8
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y, w = payload$w)
        m <- gam(y ~ s(x, bs = "cr", k = 8), data = d,
                 method = "GCV.Cp", weights = w)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          sp = as.numeric(m$sp),
          edf = sum(m$edf),
          score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "w": w},
    )
    model = GAMCore("s(0,bs='cr',k=8)", method="GCV.Cp").fit(
        x.reshape(-1, 1), y, weights=w
    )
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-4
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-2)
    assert np.isclose(model.edf_, r["edf"], atol=1e-3)
    assert np.isclose(model.statistics_["GCV"], r["score"], rtol=1e-4)


@pytest.mark.parametrize("gamma", [1.4, 2.0])
def test_reml_gamma_free_sp_vs_mgcv(gamma):
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 100)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, k = 10), data = d, method = "REML",
                 gamma = payload$gamma)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          sp = as.numeric(m$sp),
          edf = sum(m$edf),
          edf2 = sum(m$edf2),
          scale = m$sig2,
          score = as.numeric(m$gcv.ubre),
          aic = AIC(m)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "gamma": gamma},
    )
    model = GAMCore("s(0,k=10)", method="REML", gamma=gamma).fit(
        x.reshape(-1, 1), y
    )
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-5
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-4)
    assert np.isclose(model.edf_, r["edf"], atol=1e-4)
    assert np.isclose(model.statistics_["edof_aic"], r["edf2"], atol=1e-4)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-5)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-4)
    assert np.isclose(model.aic(), r["aic"], atol=1e-3)


def test_reml_gamma_fixed_sp_score_vs_mgcv():
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 100)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, k = 10, sp = 2), data = d, method = "REML", gamma = 2)
        cat(toJSON(list(
          score = as.numeric(m$gcv.ubre),
          edf = sum(m$edf),
          edf2 = sum(m$edf2),
          scale = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    model = GAMCore("s(0,k=10,sp=2)", method="REML", gamma=2).fit(
        x.reshape(-1, 1), y
    )
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-7)
    assert np.isclose(model.edf_, r["edf"], atol=1e-8)
    assert np.isclose(model.statistics_["edof_aic"], r["edf2"], atol=1e-7)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-8)


def test_reml_extreme_weight_bound_restart_vs_mgcv():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    w = np.ones(n)
    w[0] = 1e10
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "cr", k = 8), data = d,
                 method = "REML", weights = payload$w)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          sp = as.numeric(m$sp),
          edf = sum(m$edf),
          scale = m$sig2,
          score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "w": w},
    )
    model = GAMCore("s(0,bs='cr',k=8)", method="REML").fit(
        x.reshape(-1, 1), y, weights=w
    )
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-5
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-4)
    assert np.isclose(model.edf_, r["edf"], atol=1e-5)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-5)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-4)


def test_shallow_copy_fit_isolation():
    import copy

    rng = np.random.default_rng(71)
    x = rng.uniform(size=50)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 50)
    model = LinGAM(k=8, bs="cr", method="REML").fit(x, y)
    pred = model.predict(x[:5])
    clone = copy.copy(model)
    assert np.allclose(clone.predict(x[:5]), pred, atol=1e-12)
    clone.fit(2.0 * x + 5.0, 3.0 * y)
    assert np.allclose(model.predict(x[:5]), pred, atol=1e-12)
    assert not np.allclose(clone.predict(x[:5]), pred, atol=1e-6)


def test_predict_factor_unseen_raises_and_missing_is_nan():
    rng = np.random.default_rng(61)
    n = 60
    x = rng.uniform(size=n)
    g = np.tile(np.array(["a", "b", "c"]), 20)
    y = np.sin(2.0 * np.pi * x) + np.array([0.0, 1.0, -1.0])[np.tile([0, 1, 2], 20)] + rng.normal(0.0, 0.1, n)
    X = np.empty((n, 2), dtype=object)
    X[:, 0] = x
    X[:, 1] = g
    model = GAMCore("s(0,bs='cr',k=6)+f(1,coding='dummy')", method="REML").fit(X, y)
    with pytest.raises(ValueError, match="Unseen"):
        model.predict(np.array([[0.2, "z"]], dtype=object))
    with pytest.raises(ValueError, match="Unseen"):
        model.partial_dependence(1, np.array(["z"], dtype=object))
    for missing in (np.nan, None):
        nd = np.empty((2, 2), dtype=object)
        nd[:, 0] = [0.2, 0.3]
        nd[:, 1] = [missing, "a"]
        pred, se = model.predict(nd, se_fit=True)
        assert np.isnan(pred[0]) and np.isnan(se[0])
        assert np.isfinite(pred[1])
        assert np.isnan(model.confidence_intervals(nd)[0]).all()

    X_num = np.column_stack([x, np.tile([0.0, 1.0, 2.0], 20)])
    model_num = GAMCore("s(0,bs='cr',k=6)+f(1,coding='dummy')", method="REML").fit(X_num, y)
    with pytest.raises(ValueError, match="Unseen"):
        model_num.predict(np.array([[0.2, 3.0]]))
    assert np.isnan(model_num.predict(np.array([[0.2, np.nan]]))[0])


def test_predict_re_unseen_warns_and_missing_is_nan():
    rng = np.random.default_rng(62)
    n = 60
    g = np.tile(np.array(["a", "b", "c"]), 20)
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + np.tile([0.0, 1.0, -1.0], 20) + rng.normal(0.0, 0.1, n)
    model = LinGAM(bs="re", method="REML").fit(g, y)
    with pytest.warns(UserWarning, match="Unseen"):
        unseen_pred = model.predict(np.array(["z"]))
    assert np.isfinite(unseen_pred[0])
    for missing in (np.nan, None):
        assert np.isnan(model.predict(np.array([missing], dtype=object))[0])

    X = np.empty((n, 2), dtype=object)
    X[:, 0] = g
    X[:, 1] = x
    te_model = GAMCore("te(0,1,bs=['re','cr'],k=4)", method="REML").fit(X, y)
    with pytest.warns(UserWarning, match="Unseen"):
        te_unseen = te_model.predict(np.array([["z", 0.5]], dtype=object))
    assert np.isfinite(te_unseen[0])
    assert np.isnan(te_model.predict(np.array([[np.nan, 0.5]], dtype=object))[0])
    assert np.isnan(te_model.predict(np.array([[None, 0.5]], dtype=object))[0])
    assert np.isnan(te_model.partial_dependence(0, np.array([[np.nan, 0.5]], dtype=object))[0])


@pytest.mark.parametrize("by_value", [1.0, 2.0])
def test_constant_positive_by_constraint_matches_mgcv(by_value):
    rng = np.random.default_rng(97)
    n = 80
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    by = np.full(n, by_value)
    y = np.sin(2.0 * np.pi * x) + 0.3 * z + rng.normal(0.0, 0.15, n)
    r_s = run_r(
        """
        d <- data.frame(x = payload$x, by = payload$by, y = payload$y)
        m <- gam(y ~ s(x, by = by, bs = "cr", k = 6), data = d, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), ncoef = length(coef(m)),
          sp = as.numeric(m$sp), edf = sum(m$edf),
          score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "by": by, "y": y},
    )
    m_s = GAMCore("s(0,by=1,bs='cr',k=6)", method="REML").fit(
        np.column_stack([x, by]), y
    )
    assert len(m_s.coef_) == r_s["ncoef"]
    assert np.max(np.abs(m_s.predict(np.column_stack([x, by])) - np.asarray(r_s["fit"]))) < 1e-6
    assert np.isclose(m_s.statistics_["sp"][0], r_s["sp"], rtol=1e-3)
    assert np.isclose(m_s.edf_, r_s["edf"], atol=1e-4)
    assert np.isclose(m_s.statistics_["score"], r_s["score"], atol=1e-3)

    X = np.column_stack([x, z, by])
    r_t = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, by = payload$by, y = payload$y)
        m <- gam(y ~ te(x0, x1, by = by, bs = "cr", k = 4), data = d, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), ncoef = length(coef(m)),
          edf = sum(m$edf), score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x, "x1": z, "by": by, "y": y},
    )
    m_t = GAMCore("te(0,1,by=2,bs='cr',k=4)", method="REML").fit(X, y)
    assert len(m_t.coef_) == r_t["ncoef"]
    assert np.max(np.abs(m_t.predict(X) - np.asarray(r_t["fit"]))) < 1e-5
    assert np.isclose(m_t.edf_, r_t["edf"], atol=1e-4)
    assert np.isclose(m_t.statistics_["score"], r_t["score"], atol=1e-3)


def test_by_negative_random_and_zero_extension():
    rng = np.random.default_rng(98)
    n = 70
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    for by in (np.full(n, -1.0), rng.uniform(0.5, 2.0, n)):
        X = np.column_stack([x, by])
        r = run_r(
            """
            d <- data.frame(x = payload$x, by = payload$by, y = payload$y)
            m <- gam(y ~ s(x, by = by, bs = "cr", k = 6), data = d, method = "REML")
            cat(toJSON(list(
              fit = as.numeric(fitted(m)), ncoef = length(coef(m)),
              edf = sum(m$edf)
            ), digits = 15, auto_unbox = TRUE))
            """,
            payload={"x": x, "by": by, "y": y},
        )
        m = GAMCore("s(0,by=1,bs='cr',k=6)", method="REML").fit(X, y)
        assert len(m.coef_) == r["ncoef"]
        assert np.max(np.abs(m.predict(X) - np.asarray(r["fit"]))) < 1e-5
        assert np.isclose(m.edf_, r["edf"], atol=1e-4)
    # Zero by is a documented magli extension (mgcv gam errors); it contributes zero.
    X0 = np.column_stack([x, np.zeros(n)])
    m0 = GAMCore("s(0,by=1,bs='cr',k=6)", method="REML").fit(X0, y)
    assert m0.is_fitted
    assert np.isclose(m0.edf_, 1.0, atol=1e-6)
    assert np.allclose(m0.predict(X0), np.mean(y), atol=1e-6)


def test_fx_true_alias_and_sp0_semantics_vs_mgcv():
    rng = np.random.default_rng(101)
    n = 70
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + 0.3 * z + rng.normal(0.0, 0.15, n)
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z, y = payload$y)
        m_fx <- gam(y ~ s(x, bs = "cr", k = 8, fx = TRUE), data = d, method = "REML")
        m_sp0 <- gam(y ~ s(x, bs = "cr", k = 8, sp = 0), data = d, method = "REML")
        m_te <- gam(y ~ te(x, z, bs = "cr", k = 4, fx = TRUE), data = d, method = "REML")
        cat(toJSON(list(
          fx = list(fit = as.numeric(fitted(m_fx)), edf = sum(m_fx$edf),
                    scale = m_fx$sig2, score = as.numeric(m_fx$gcv.ubre)),
          sp0 = list(fit = as.numeric(fitted(m_sp0)), edf = sum(m_sp0$edf),
                     scale = m_sp0$sig2, score = as.numeric(m_sp0$gcv.ubre)),
          te = list(fit = as.numeric(fitted(m_te)), edf = sum(m_te$edf),
                    scale = m_te$sig2, score = as.numeric(m_te$gcv.ubre))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "y": y},
    )
    m_fx = GAMCore("s(0,bs='cr',k=8,fx=True)", method="REML").fit(
        x.reshape(-1, 1), y
    )
    assert np.max(np.abs(m_fx.predict(x.reshape(-1, 1)) - np.asarray(r["fx"]["fit"]))) < 1e-8
    assert np.isclose(m_fx.edf_, r["fx"]["edf"], atol=1e-6)
    assert np.isclose(m_fx.scale_, r["fx"]["scale"], rtol=1e-8)
    assert np.isclose(m_fx.statistics_["score"], r["fx"]["score"], atol=1e-6)

    m_sp0 = GAMCore("s(0,bs='cr',k=8,sp=0)", method="REML").fit(
        x.reshape(-1, 1), y
    )
    assert np.max(np.abs(m_sp0.predict(x.reshape(-1, 1)) - np.asarray(r["fx"]["fit"]))) < 1e-8
    assert np.isclose(m_sp0.edf_, r["fx"]["edf"], atol=1e-6)
    assert np.isclose(m_sp0.scale_, r["fx"]["scale"], rtol=1e-8)
    # Magli sp=0 intentionally maps to mgcv fx=TRUE semantics, not mgcv's tiny-penalty sp=0 score.
    assert np.isclose(m_sp0.statistics_["score"], r["fx"]["score"], atol=1e-6)
    assert not np.isclose(m_sp0.statistics_["score"], r["sp0"]["score"], atol=1e-3)

    X = np.column_stack([x, z])
    m_te = GAMCore("te(0,1,bs='cr',k=4,fx=True)", method="REML").fit(X, y)
    assert np.max(np.abs(m_te.predict(X) - np.asarray(r["te"]["fit"]))) < 1e-7
    assert np.isclose(m_te.edf_, r["te"]["edf"], atol=1e-6)
    assert np.isclose(m_te.scale_, r["te"]["scale"], rtol=1e-8)
    assert np.isclose(m_te.statistics_["score"], r["te"]["score"], atol=1e-5)

    with pytest.raises(ValueError, match="fx=True"):
        GAMCore("s(0,bs='cr',k=8,fx=True,sp=0.5)", method="REML")
    with pytest.raises(ValueError, match="fx must be a boolean"):
        GAMCore("s(0,bs='cr',k=8,fx=1)", method="REML")


def test_re_numeric_is_categorical_like_mgcv_factor():
    rng = np.random.default_rng(100)
    n = 90
    g = np.tile([0.0, 1.0, 2.0], 30)
    y = np.array([0.5, -0.8, 1.2])[g.astype(int)] + rng.normal(0.0, 0.2, n)
    r = run_r(
        """
        d <- data.frame(g = factor(payload$g), y = payload$y)
        m <- gam(y ~ s(g, bs = "re"), data = d, method = "REML")
        sm_num <- smoothCon(s(g, bs = "re"), data = data.frame(g = payload$g),
                            absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2,
          score = as.numeric(m$gcv.ubre), numeric_ncol = ncol(sm_num$X)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"g": g, "y": y},
    )
    model = LinGAM(bs="re", method="REML").fit(g, y)
    assert np.max(np.abs(model.predict(g) - np.asarray(r["fit"]))) < 1e-8
    assert np.isclose(model.edf_, r["edf"], atol=1e-6)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-8)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-6)
    # mgcv numeric re is a 1-column continuous ridge; magli's numpy contract is
    # categorical (factor semantics), documented as a porting trap.
    assert r["numeric_ncol"] == 1
    assert model.n_coefs == 3


def test_cp_k3_and_penalty_validation_matches_mgcv():
    rng = np.random.default_rng(99)
    n = 80
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "cp", k = 3), data = d, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), sp = as.numeric(m$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    m = LinGAM(k=3, bs="cp", method="REML").fit(x, y)
    assert np.max(np.abs(m.predict(x) - np.asarray(r["fit"]))) < 1e-6
    assert np.isclose(m.edf_, r["edf"], atol=1e-6)
    assert np.isclose(m.statistics_["sp"][0], r["sp"], rtol=1e-4)
    with pytest.raises(ValueError, match=r"Penalty order|penalty order"):
        GAMCore("s(0,bs='cp',k=4,m=(2,4))", method="REML").fit(x.reshape(-1, 1), y)
    # m_pen=0 has full-rank identity penalty; keep mathematically correct metadata.
    from magli.wood._smooths import build_smooth_basis

    _X, [S], meta = build_smooth_basis(x, bs="cp", k=8, m=(0, 0))
    assert meta["rank"] == 8 and meta["null_space_dim"] == 0
    assert np.allclose(S, np.eye(8))


def test_select_scalar_positive_sp_rejected_and_vectors_match_mgcv():
    rng = np.random.default_rng(96)
    n = 80
    X = rng.uniform(size=(n, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, n)
    with pytest.raises(ValueError, match="select=True"):
        GAMCore("s(0,bs='cr',k=6,sp=0.5)", select=True, method="REML")
    with pytest.raises(ValueError, match="select=True"):
        GAMCore("te(0,1,bs='cr',k=4,sp=0.5)", select=True, method="REML")

    r_s = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "cr", k = 6, sp = c(0.5, 0.5)),
                 data = d, method = "REML", select = TRUE)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": X[:, 0], "y": y},
    )
    m_s = GAMCore("s(0,bs='cr',k=6,sp=(0.5,0.5))", select=True, method="REML").fit(
        X[:, :1], y
    )
    assert np.max(np.abs(m_s.predict(X[:, :1]) - np.asarray(r_s["fit"]))) < 1e-8
    assert np.isclose(m_s.edf_, r_s["edf"], atol=1e-6)
    assert np.isclose(m_s.scale_, r_s["scale"], rtol=1e-8)
    assert m_s.statistics_["sp"] == []
    assert len(m_s.statistics_["full_sp"]) == 2

    r_t = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        m <- gam(y ~ te(x0, x1, bs = "cr", k = 4, sp = c(0.5, 0.5, 0.5)),
                 data = d, method = "REML", select = TRUE)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": X[:, 0], "x1": X[:, 1], "y": y},
    )
    m_t = GAMCore(
        "te(0,1,bs='cr',k=4,sp=(0.5,0.5,0.5))", select=True, method="REML"
    ).fit(X, y)
    assert np.max(np.abs(m_t.predict(X) - np.asarray(r_t["fit"]))) < 1e-7
    assert np.isclose(m_t.edf_, r_t["edf"], atol=1e-5)
    assert np.isclose(m_t.scale_, r_t["scale"], rtol=1e-7)
    assert m_t.statistics_["sp"] == []
    assert len(m_t.statistics_["full_sp"]) == 3


@pytest.mark.parametrize(
    "kind,formula,rformula",
    [
        ("te", "te(0,1,bs='cr',k=4,sp=(0,None))", "te(x0,x1,bs='cr',k=4,fx=c(TRUE,FALSE))"),
        ("ti", "ti(0,1,bs='cr',k=4,sp=(0,None))", "ti(x0,x1,bs='cr',k=4,fx=c(TRUE,FALSE))"),
    ],
)
def test_select_partial_zero_sp_matches_mgcv(kind, formula, rformula):
    rng = np.random.default_rng(12)
    n = 100
    X = rng.uniform(size=(n, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) * np.sin(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.2, n)
    r = run_r(
        f"""
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        m <- gam(y ~ {rformula}, data = d, method = "REML", select = TRUE)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), sp = as.numeric(m$sp),
          edf = sum(m$edf), score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": X[:, 0], "x1": X[:, 1], "y": y},
    )
    model = GAMCore(formula, select=True, method="REML").fit(X, y)
    assert len(model.statistics_["sp"]) == len(r["sp"])
    assert np.allclose(model.statistics_["sp"], r["sp"], rtol=5e-2)
    assert np.isclose(model.edf_, r["edf"], atol=2e-3)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-2)
    assert np.max(np.abs(model.predict(X) - np.asarray(r["fit"]))) < 2e-4


def test_tensor_np_threshold_matches_mgcv():
    n = 80
    x = np.linspace(0.0, 1.0, n)
    z = np.sin(np.pi * x / 2.0)
    formula = (
        "te(0,1,bs='ps',k=10,m=((3,2),(3,2)),"
        "knots=([-0.24,1.24],[-0.24,1.24]))"
    )
    model = GAMCore(formula, method="REML")
    term = model._terms[0]
    term.compile(np.column_stack([x, z]))
    assert all(v is not None for v in term._marginal_Xp_inv)
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z)
        sm <- smoothCon(te(x, z, bs = "ps", k = 10,
                           m = list(c(3, 2), c(3, 2))),
                        data = d, knots = list(x = c(-0.24, 1.24),
                                               z = c(-0.24, 1.24)),
                        absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        cat(toJSON(list(
          XP1 = as.matrix(sm$XP[[1]]), XP2 = as.matrix(sm$XP[[2]])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z},
    )
    for py_xp, r_xp in zip(term._marginal_Xp_inv, (r["XP1"], r["XP2"])):
        r_arr = np.asarray(r_xp)
        scale = np.max(np.abs(r_arr))
        assert np.allclose(py_xp / scale, r_arr / scale, atol=1e-10)


@pytest.mark.parametrize("bs", ["ps", "bs", "cp"])
def test_ps_bs_cp_knot_range_and_unordered_boundary_match_mgcv(bs):
    rng = np.random.default_rng(93)
    n = 60
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    with pytest.raises(ValueError, match="knot range does not include data"):
        GAMCore(
            f"s(0,bs='{bs}',k=6,knots=[0.2,0.8])", method="REML"
        ).fit(x.reshape(-1, 1), y)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = payload$bs, k = 6), data = d, method = "REML",
                 knots = list(x = c(1.1, -0.1)))
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), sp = as.numeric(m$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "bs": bs},
    )
    model = GAMCore(
        f"s(0,bs='{bs}',k=6,knots=[1.1,-0.1])", method="REML"
    ).fit(x.reshape(-1, 1), y)
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-5
    assert np.isclose(model.edf_, r["edf"], atol=1e-4)
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-3)
    full = np.linspace(0.2, 0.8, 10 if bs != "cp" else 7).tolist()
    with pytest.raises(ValueError, match=r"data must be in the range|out of range"):
        GAMCore(
            f"s(0,bs='{bs}',k=6,knots={full!r})", method="REML"
        ).fit(x.reshape(-1, 1), y)


def test_cc_unordered_boundary_knots_sorted_like_mgcv():
    from magli.wood._smooths import build_smooth_basis

    rng = np.random.default_rng(94)
    x = rng.uniform(size=60)
    _, _, meta_sorted = build_smooth_basis(x, bs="cc", k=7, knots=[-0.1, 1.1])
    _, _, meta_unsorted = build_smooth_basis(x, bs="cc", k=7, knots=[1.1, -0.1])
    assert np.allclose(meta_sorted["xp"], meta_unsorted["xp"], atol=1e-12)


def test_cr_cs_explicit_knots_require_k_unique_values():
    knots = np.linspace(0.0, 1.0, 10).tolist()
    y = np.linspace(-1.0, 1.0, 50)
    x_const = np.full(50, 0.5)
    x_three = np.repeat(np.array([0.0, 0.5, 1.0]), 20)[:50]
    for bs in ("cr", "cs"):
        for x_bad in (x_const, x_three):
            with pytest.raises(ValueError, match="Insufficient unique"):
                GAMCore(
                    f"s(0,bs='{bs}',k=10,knots={knots!r})", method="REML"
                ).fit(x_bad.reshape(-1, 1), y[: len(x_bad)])
    # ps/bs intentionally allow fewer unique values (mgcv does too).
    for bs in ("ps", "bs"):
        model = GAMCore(
            f"s(0,bs='{bs}',k=6,knots=[0.0,1.0])", method="REML"
        ).fit(x_three.reshape(-1, 1), y[:50])
        assert model.is_fitted
        assert np.all(np.isfinite(model.predict(x_three.reshape(-1, 1))))
    # Valid repeated-x cr with k unique values remains accepted and finite OOS.
    x_rep = np.repeat(np.linspace(0.0, 1.0, 10), 5)
    model = GAMCore(
        f"s(0,bs='cr',k=10,knots={knots!r})", method="REML"
    ).fit(x_rep.reshape(-1, 1), y[:50])
    assert model.is_fitted
    assert np.all(np.isfinite(model.predict(np.array([0.25, 0.5, 0.75]))))


def test_cc_two_boundary_knots_match_mgcv():
    from magli.wood._smooths import build_smooth_basis

    rng = np.random.default_rng(92)
    n = 80
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    knots = [-0.1, 1.1]
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        sm <- smoothCon(s(x, bs = "cc", k = 7), data = d,
                        knots = list(x = payload$knots),
                        absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        m <- gam(y ~ s(x, bs = "cc", k = 7), data = d, method = "REML",
                 knots = list(x = payload$knots))
        cat(toJSON(list(
          xp = as.numeric(sm$xp), X = as.matrix(sm$X), S = as.matrix(sm$S[[1]]),
          fit = as.numeric(fitted(m)), edf = sum(m$edf), sp = as.numeric(m$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "knots": knots},
    )
    X_py, [S_py], meta = build_smooth_basis(x, bs="cc", k=7, knots=knots)
    assert np.allclose(meta["xp"], r["xp"], atol=1e-10)
    assert np.allclose(X_py, np.asarray(r["X"]), atol=1e-10)
    assert np.allclose(S_py, np.asarray(r["S"]), atol=1e-8)
    model = GAMCore(
        f"s(0,bs='cc',k=7,knots={knots!r})", method="REML"
    ).fit(x.reshape(-1, 1), y)
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-6
    assert np.isclose(model.edf_, r["edf"], atol=1e-4)
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-3)

    # Data outside the supplied boundary range must also be included in knot placement.
    x2 = np.array([-5.0, 0.0, 1.0, 2.0, 10.0])
    r2 = run_r(
        """
        sm <- smoothCon(s(x, bs = "cc", k = 5), data = data.frame(x = payload$x),
                        knots = list(x = c(0, 1)),
                        absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        cat(toJSON(list(xp = as.numeric(sm$xp)), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x2},
    )
    _, _, meta2 = build_smooth_basis(x2, bs="cc", k=5, knots=[0.0, 1.0])
    assert np.allclose(meta2["xp"], r2["xp"], atol=1e-12)


@pytest.mark.parametrize(
    "eps,expected_warning",
    [(1e-4, "Near-collinear"), (1e-10, "Rank-deficient")],
)
def test_near_collinear_policy_is_finite_and_diagnosed(eps, expected_warning):
    rng = np.random.default_rng(90)
    n = 80
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    x2 = x + eps * np.sin(97.0 * x)
    X = np.column_stack([x, x2])
    with pytest.warns(UserWarning, match=expected_warning):
        model = GAMCore("s(0,bs='cr',k=6)+s(1,bs='cr',k=6)", method="REML").fit(
            X, y
        )
    opt = model.statistics_["optimizer"]
    assert opt["ill_conditioned"] is True
    assert np.isfinite(opt["condition_number"]) or opt["rank_deficient"]
    assert np.isfinite(model.edf_) and model.edf_ >= 0.0
    assert np.isfinite(model.scale_) and model.scale_ > 0.0
    assert np.isfinite(model.statistics_["score"])
    assert np.all(np.isfinite(model.statistics_["se"]))
    assert np.all(model.statistics_["se"] >= 0.0)
    if eps == 1e-4:
        assert opt["rank_deficient"] is False
    else:
        assert opt["rank_deficient"] is True


def test_duplicate_identical_smooth_deduped_vs_mgcv():
    rng = np.random.default_rng(80)
    n = 60
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "cr", k = 6) + s(x, bs = "cr", k = 6),
                 data = d, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), sp = as.numeric(m$sp),
          edf = sum(m$edf), scale = m$sig2,
          score = as.numeric(m$gcv.ubre), aic = AIC(m),
          nsmooth = length(m$smooth)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    model = GAMCore("s(0,bs='cr',k=6)+s(0,bs='cr',k=6)", method="REML").fit(
        x.reshape(-1, 1), y
    )
    assert len(model._terms) == r["nsmooth"] == 1
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-8
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-4)
    assert np.isclose(model.edf_, r["edf"], atol=1e-5)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-6)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-4)
    assert np.isclose(model.aic(), r["aic"], atol=1e-3)


def test_rank_deficient_fit_warns_and_records_rank():
    rng = np.random.default_rng(16)
    n = 100
    x = rng.uniform(size=n)
    y = 2.0 * x + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    with pytest.warns(UserWarning, match="Rank-deficient"):
        model = GAMCore("l(0)+s(0,bs='cr',k=8)", method="REML").fit(
            x.reshape(-1, 1), y
        )
    opt = model.statistics_["optimizer"]
    assert opt["rank_deficient"] is True
    assert opt["rank"] < len(model.coef_)


def test_failed_refit_preserves_fitted_gamcore():
    rng = np.random.default_rng(40)
    n = 60
    X = rng.uniform(size=(n, 2))
    y = np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.1, n)
    model = GAMCore("s(0,bs='cr',k=6)+s(1,bs='cr',k=6)", method="REML").fit(X, y)
    pred = model.predict(X[:5])
    coef = model.coef_.copy()
    score = model.statistics_["score"]
    X_bad = X.copy()
    X_bad[:, 0] = X_bad[:, 0] * 2.0 + 5.0
    X_bad[:, 1] = 0.5
    with pytest.raises(ValueError):
        model.fit(X_bad, y)
    assert model.is_fitted
    assert np.allclose(model.predict(X[:5]), pred, atol=1e-12)
    assert np.allclose(model.coef_, coef, atol=1e-12)
    assert model.statistics_["score"] == score


def test_failed_refit_preserves_fitted_lingam():
    rng = np.random.default_rng(41)
    x = rng.uniform(size=50)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 50)
    model = LinGAM(k=8, bs="cr", method="REML").fit(x, y)
    pred = model.predict(x[:5])
    coef = model.coef_.copy()
    with pytest.raises(ValueError):
        model.fit(np.full(50, 0.5), y)
    assert model.is_fitted
    assert np.allclose(model.predict(x[:5]), pred, atol=1e-12)
    assert np.allclose(model.coef_, coef, atol=1e-12)


def test_reml_extreme_weight_local_plateau_multistart_vs_mgcv():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    w = np.ones(n)
    w[0] = 1e11
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "cr", k = 8), data = d,
                 method = "REML", weights = payload$w)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          sp = as.numeric(m$sp),
          edf = sum(m$edf),
          scale = m$sig2,
          score = as.numeric(m$gcv.ubre)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "w": w},
    )
    model = GAMCore("s(0,bs='cr',k=8)", method="REML").fit(
        x.reshape(-1, 1), y, weights=w
    )
    assert np.max(np.abs(model.predict(x.reshape(-1, 1)) - np.asarray(r["fit"]))) < 1e-5
    assert np.isclose(model.statistics_["sp"][0], r["sp"], rtol=1e-4)
    assert np.isclose(model.edf_, r["edf"], atol=1e-5)
    assert np.isclose(model.scale_, r["scale"], rtol=1e-5)
    assert np.isclose(model.statistics_["score"], r["score"], atol=1e-4)


@pytest.mark.parametrize("method", ["REML", "GCV.Cp"])
def test_optimizer_diagnostics_persisted(method):
    rng = np.random.default_rng(505)
    x = rng.uniform(0.0, 1.0, 80)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 80)
    model = GAMCore("s(0,bs='cr',k=8)", method=method).fit(
        x.reshape(-1, 1), y
    )
    opt = model.statistics_["optimizer"]
    assert opt["success"] is True
    assert opt["nit"] >= 1
    assert opt["nfev"] >= 1
    assert np.isfinite(opt["grad_norm"]) and opt["grad_norm"] < 1e-6
    assert opt["hessian_positive_definite"] is True
    assert opt["at_lower_bound"] is False
    assert opt["at_upper_bound"] is False
    assert opt["n_starts"] >= 1


def test_reml_reported_scale_and_se_collinear_linear_smooth_vs_mgcv():
    rng = np.random.default_rng(16)
    n = 100
    x = rng.uniform(0.0, 1.0, n)
    y = 2.0 * x + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ x + s(x, bs = "cr", k = 8), data = d, method = "REML")
        pr <- predict(m, se.fit = TRUE)
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          se = as.numeric(pr$se.fit),
          edf = sum(m$edf),
          sp = as.numeric(m$sp),
          sig2 = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    model = GAMCore("l(0)+s(0,bs='cr',k=8)", method="REML").fit(
        x.reshape(-1, 1), y
    )
    pred, se = model.predict(x.reshape(-1, 1), se_fit=True)
    assert np.max(np.abs(pred - np.asarray(r["fit"]))) < 1e-8
    assert np.isclose(model.edf_, r["edf"], atol=1e-6)
    assert np.isclose(model.statistics_["scale"], r["sig2"], rtol=1e-8)
    assert np.allclose(se, r["se"], rtol=1e-8, atol=1e-10)


def test_reml_reported_scale_duplicate_columns_vs_mgcv():
    rng = np.random.default_rng(16)
    n = 80
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        m <- gam(y ~ s(x0, bs = "cr", k = 6) + s(x1, bs = "cr", k = 6),
                 data = d, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          edf = sum(m$edf),
          sig2 = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x, "x1": x, "y": y},
    )
    X = np.column_stack([x, x])
    model = GAMCore("s(0,bs='cr',k=6)+s(1,bs='cr',k=6)", method="REML").fit(X, y)
    assert np.max(np.abs(model.predict(X) - np.asarray(r["fit"]))) < 1e-8
    assert np.isclose(model.edf_, r["edf"], atol=1e-6)
    assert np.isclose(model.statistics_["scale"], r["sig2"], rtol=1e-8)

def test_small_k_and_m_validation_matrix_vs_mgcv():
    from magli.wood._smooths import build_smooth_basis

    rng = np.random.default_rng(106)
    x = rng.uniform(size=80)
    xu = np.repeat(np.linspace(0.0, 1.0, 6), 10)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, 80)
    yu = np.sin(2.0 * np.pi * xu) + rng.normal(0.0, 0.15, 60)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        du <- data.frame(x = payload$xu, y = payload$yu)
        sc <- function(dat, formula_text) {
          warns <- character(0)
          expr <- parse(text = sprintf(
            "smoothCon(%s, data=dat, absorb.cons=FALSE, scale.penalty=FALSE)[[1]]",
            formula_text))
          res <- withCallingHandlers(
            try(eval(expr), silent = TRUE),
            warning = function(w) {
              warns <<- c(warns, conditionMessage(w))
              invokeRestart("muffleWarning")
            })
          if (inherits(res, "try-error")) {
            return(list(error = as.character(res), warn = warns))
          }
          list(ncol = ncol(res$X), rank = res$rank, null = res$null.space.dim,
               warn = warns, S0 = as.numeric(res$S[[1]]))
        }
        out <- list(
          cr_k2 = sc(d, 's(x, bs="cr", k=2)'),
          cs_k2 = sc(d, 's(x, bs="cs", k=2)'),
          cc_k3 = sc(d, 's(x, bs="cc", k=3)'),
          tp_k2 = sc(d, 's(x, bs="tp", k=2)'),
          ts_k2 = sc(d, 's(x, bs="ts", k=2)'),
          cr_m1 = sc(d, 's(x, bs="cr", k=6, m=1)'),
          cr_nom = sc(d, 's(x, bs="cr", k=6)'),
          cs_m1 = sc(d, 's(x, bs="cs", k=6, m=1)'),
          cs_nom = sc(d, 's(x, bs="cs", k=6)'),
          cc_m1 = sc(d, 's(x, bs="cc", k=6, m=1)'),
          cc_nom = sc(d, 's(x, bs="cc", k=6)'),
          ps_m4 = sc(d, 's(x, bs="ps", k=4, m=c(2,4))'),
          ps_m5 = sc(d, 's(x, bs="ps", k=4, m=c(2,5))'),
          tp_m1 = sc(d, 's(x, bs="tp", k=6, m=1)'),
          ts_m1 = sc(d, 's(x, bs="ts", k=6, m=1)'),
          bs_k4m32 = sc(d, 's(x, bs="bs", k=4, m=c(3,2))'),
          ps_few = sc(du, 's(x, bs="ps", k=10)'),
          cp_few = sc(du, 's(x, bs="cp", k=10)'),
          bs_few = sc(du, 's(x, bs="bs", k=10)'),
          cr_few = sc(du, 's(x, bs="cr", k=10)'),
          cc_few = sc(du, 's(x, bs="cc", k=10)'),
          tp_few = sc(du, 's(x, bs="tp", k=10)')
        )
        gam_ps_m4 <- try(
          gam(y ~ s(x, bs = "ps", k = 4, m = c(2, 4)), data = d, method = "REML"),
          silent = TRUE)
        out$gam_ps_m4_error <- inherits(gam_ps_m4, "try-error")
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "xu": xu, "y": y, "yu": yu},
    )

    def warn_text(key):
        w = r[key].get("warn", "")
        return " ".join(w) if isinstance(w, list) else str(w)

    # mgcv warns and silently increases k; magli keeps stricter ValueError.
    for key, basis in (
        ("cr_k2", "cr"),
        ("cs_k2", "cs"),
        ("cc_k3", "cc"),
        ("tp_k2", "tp"),
        ("ts_k2", "ts"),
    ):
        assert "increased to minimum possible" in warn_text(key)
        with pytest.raises(ValueError):
            build_smooth_basis(x, bs=basis, k=2 if basis != "cc" else 3)

    # mgcv ignores m for cr/cs/cc; magli rejects unsupported m explicitly.
    for mkey, nkey, basis in (
        ("cr_m1", "cr_nom", "cr"),
        ("cs_m1", "cs_nom", "cs"),
        ("cc_m1", "cc_nom", "cc"),
    ):
        assert r[mkey]["ncol"] == r[nkey]["ncol"]
        assert r[mkey]["rank"] == r[nkey]["rank"]
        assert r[mkey]["null"] == r[nkey]["null"]
        with pytest.raises(ValueError, match="m is not supported"):
            build_smooth_basis(x, bs=basis, k=6, m=1)

    # mgcv ps with m_pen >= k returns a zero penalty and rank<=0 (gam errors);
    # magli rejects it as a clear validation error.
    for key, rank_val, null_val in (("ps_m4", 0, 4), ("ps_m5", -1, 5)):
        assert r[key]["rank"] == rank_val
        assert r[key]["null"] == null_val
        assert np.allclose(r[key]["S0"], 0.0)
        with pytest.raises(ValueError, match="Penalty order"):
            build_smooth_basis(x, bs="ps", k=4, m=(2, 4 if key == "ps_m4" else 5))
    assert r["gam_ps_m4_error"] is True

    # mgcv supports higher/lower order tp/ts penalties; magli fixes order 2.
    assert r["tp_m1"]["ncol"] == 6 and r["tp_m1"]["rank"] == 5
    assert r["ts_m1"]["ncol"] == 6 and r["ts_m1"]["rank"] == 6
    for basis in ("tp", "ts"):
        with pytest.raises(ValueError, match="m must be 2"):
            build_smooth_basis(x, bs=basis, k=6, m=1)

    # mgcv bandchol fails for bs pord>0 with one interval; magli Gauss integration
    # remains mathematically valid (PSD penalty of expected rank).
    assert "error" in r["bs_k4m32"]
    X_bs, [S_bs], meta_bs = build_smooth_basis(x, bs="bs", k=4, m=(3, 2))
    assert X_bs.shape == (80, 4)
    assert np.linalg.matrix_rank(S_bs) == 2
    assert np.min(np.linalg.eigvalsh(S_bs)) >= -1e-10
    assert meta_bs["rank"] == 2 and meta_bs["null_space_dim"] == 2

    # Fewer unique covariates than k: mgcv warns for ps/bs, is silent for cp,
    # and errors for cr/cc/tp; magli matches this matrix.
    for key in ("ps_few", "bs_few"):
        assert "larger than number of unique covariates" in warn_text(key)
        assert r[key]["ncol"] == 10
    assert warn_text("cp_few") == ""
    assert r["cp_few"]["ncol"] == 10
    for key in ("cr_few", "cc_few", "tp_few"):
        assert "error" in r[key]
    for basis in ("ps", "bs"):
        with pytest.warns(UserWarning, match="larger than number of unique covariates"):
            build_smooth_basis(xu, bs=basis, k=10)
        m_few = GAMCore(f"s(0, bs='{basis}', k=10)", method="REML").fit(xu, yu)
        assert np.isfinite(m_few.statistics_["score"])
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        build_smooth_basis(xu, bs="cp", k=10)
    assert not [w for w in caught if "unique" in str(w.message)]
    for basis in ("cr", "cs", "cc", "tp", "ts"):
        with pytest.raises(ValueError):
            build_smooth_basis(xu, bs=basis, k=10)


def test_valid_boundary_k_and_m_metadata_matches_mgcv():
    from magli.wood._smooths import build_smooth_basis

    rng = np.random.default_rng(107)
    x = rng.uniform(size=60)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, 60)
    cases = [
        ("cr", 3, None, 's(x, bs="cr", k=3)'),
        ("cs", 3, None, 's(x, bs="cs", k=3)'),
        ("cc", 4, None, 's(x, bs="cc", k=4)'),
        ("tp", 3, None, 's(x, bs="tp", k=3)'),
        ("ts", 3, None, 's(x, bs="ts", k=3)'),
        ("ps", 3, (1, 1), 's(x, bs="ps", k=3, m=c(1,1))'),
        ("ps", 4, None, 's(x, bs="ps", k=4)'),
        ("cp", 3, (1, 2), 's(x, bs="cp", k=3, m=c(1,2))'),
        ("cp", 3, None, 's(x, bs="cp", k=3)'),
        ("bs", 3, (2, 2), 's(x, bs="bs", k=3, m=c(2,2))'),
        ("bs", 4, (2, 1), 's(x, bs="bs", k=4, m=c(2,1))'),
        ("bs", 5, None, 's(x, bs="bs", k=5)'),
    ]
    for basis, k, m, rformula in cases:
        r = run_r(
            f"""
            d <- data.frame(x = payload$x)
            sm <- smoothCon({rformula}, data = d, absorb.cons = FALSE,
                            scale.penalty = FALSE)[[1]]
            cat(toJSON(list(ncol = ncol(sm$X), rank = sm$rank,
                            null = sm$null.space.dim),
                       digits = 15, auto_unbox = TRUE))
            """,
            payload={"x": x},
        )
        X, [S], meta = build_smooth_basis(x, bs=basis, k=k, m=m)
        assert X.shape[1] == r["ncol"]
        assert meta["rank"] == r["rank"]
        assert meta["null_space_dim"] == r["null"]
        assert np.linalg.matrix_rank(S) == meta["rank"]
        assert np.min(np.linalg.eigvalsh(S)) >= -1e-9

    # cs k=3 accepted; numeric canonicalization difference tracked under item 23.
    m_cs = LinGAM(k=3, bs="cs", method="REML").fit(x, y)
    assert m_cs.is_fitted and np.isfinite(m_cs.statistics_["score"])

def test_cs_canonical_shrinkage_eigenvalues_and_directions_vs_mgcv():
    from magli.wood._smooths import build_smooth_basis

    rng = np.random.default_rng(115)
    x = rng.uniform(size=80)
    for k in (3, 4, 8, 12):
        X, [S], meta = build_smooth_basis(x, bs="cs", k=k)
        ev_py = np.sort(np.linalg.eigvalsh(S))
        r = run_r(
            f"""
            d <- data.frame(x = payload$x)
            sm <- smoothCon(s(x, bs = "cs", k = {k}), data = d,
                            absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
            cat(toJSON(list(ev = as.numeric(eigen(sm$S[[1]], symmetric = TRUE,
                                                   only.values = TRUE)$values)),
                       digits = 15, auto_unbox = TRUE))
            """,
            payload={"x": x},
        )
        ev_r = np.sort(np.asarray(r["ev"]))
        assert X.shape == (80, k)
        assert meta["rank"] == k and meta["null_space_dim"] == 0
        assert np.allclose(ev_py, ev_r, rtol=1e-6, atol=1e-8)

        xk = meta["xp"]
        u0 = np.ones(k) / np.sqrt(k)
        u1 = xk - np.mean(xk)
        u1 = u1 / np.linalg.norm(u1)
        s_min = ev_py[2]
        assert np.allclose(S @ u0, (0.01 * s_min) * u0, atol=1e-10)
        assert np.allclose(S @ u1, (0.1 * s_min) * u1, atol=1e-10)


def test_cs_single_and_tensor_fit_tolerance_vs_mgcv():
    rng = np.random.default_rng(116)
    n = 90
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    for k in (4, 8, 12):
        m = LinGAM(k=k, bs="cs", method="REML").fit(x, y)
        r = run_r(
            f"""
            d <- data.frame(x = payload$x, y = payload$y)
            m <- gam(y ~ s(x, bs = "cs", k = {k}), data = d, method = "REML")
            cat(toJSON(list(fit = as.numeric(fitted(m)), edf = sum(m$edf),
                            score = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp)),
                       digits = 15, auto_unbox = TRUE))
            """,
            payload={"x": x, "y": y},
        )
        # cs null-space rotation ambiguity band (canonical vs mgcv LAPACK basis).
        assert np.max(np.abs(m.predict(x) - np.asarray(r["fit"]))) < 1e-3
        assert abs(m.edf_ - r["edf"]) < 0.02
        assert np.isclose(m.statistics_["sp"][0], r["sp"], rtol=0.02)
        assert abs(m.statistics_["score"] - r["score"]) < 1.0

    x0 = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    yt = np.sin(2.0 * np.pi * x0) * np.cos(np.pi * x1) + rng.normal(0.0, 0.1, n)
    X = np.column_stack([x0, x1])
    cases = [
        ("cs_cs", "te(0,1,bs='cs',k=4)", 'c("cs","cs")', (0.06, 1.5, 4.0)),
        ("cs_cr", "te(0,1,bs=['cs','cr'],k=4)", 'c("cs","cr")', (1e-3, 1e-2, 1.0)),
        ("cr_cr", "te(0,1,bs='cr',k=4)", 'c("cr","cr")', (1e-5, 1e-4, 1e-3)),
    ]
    for tag, pyf, rbs, (tol_fit, tol_edf, tol_score) in cases:
        r = run_r(
            f"""
            d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
            sm <- smoothCon(te(x0, x1, bs = {rbs}, k = c(4, 4)), data = d,
                            absorb.cons = TRUE, scale.penalty = FALSE)[[1]]
            ev <- lapply(sm$S, function(S) as.numeric(eigen(S, symmetric = TRUE,
                                                            only.values = TRUE)$values))
            m <- gam(y ~ te(x0, x1, bs = {rbs}, k = c(4, 4)), data = d,
                     method = "REML")
            cat(toJSON(list(ev = ev, fit = as.numeric(fitted(m)),
                            edf = sum(m$edf), score = as.numeric(m$gcv.ubre),
                            sp = as.numeric(m$sp)),
                       digits = 15, auto_unbox = TRUE))
            """,
            payload={"x0": x0, "x1": x1, "y": yt},
        )
        m = GAMCore(pyf, method="REML").fit(X, yt)
        assert np.max(np.abs(m.predict(X) - np.asarray(r["fit"]))) < tol_fit
        assert abs(m.edf_ - r["edf"]) < tol_edf
        assert abs(m.statistics_["score"] - r["score"]) < tol_score
        assert np.all(np.isfinite(m.statistics_["sp"]))
        assert np.all(np.asarray(m.statistics_["sp"]) > 0.0)
        if tag == "cs_cr":
            assert np.allclose(m.statistics_["sp"], r["sp"], rtol=0.01)

        # Orientation-invariant penalty spectra: cr marginals match tightly;
        # cs marginals differ only by the canonical vs LAPACK null-space rotation.
        pens = m._terms[0].build_penalties()
        assert len(pens) == 2
        for i, P in enumerate(pens):
            ev_py = np.sort(np.linalg.eigvalsh(P))
            ev_r = np.sort(np.asarray(r["ev"][i]))
            spec_diff = np.max(np.abs(ev_py / ev_py[-1] - ev_r / ev_r[-1]))
            if tag == "cr_cr" or (tag == "cs_cr" and i == 1):
                assert spec_diff < 1e-10
            else:
                assert spec_diff < 0.01

def test_tp_large_n_deterministic_quantile_knots_contract_vs_mgcv():
    from magli.wood._smooths import build_tp_basis, predict_smooth_basis

    rng = np.random.default_rng(120)
    n = 2500
    x = np.concatenate([rng.uniform(0.0, 0.2, 1500), rng.uniform(0.2, 1.0, 1000)])
    y = np.sin(8.0 * np.pi * x) + rng.normal(0.0, 0.2, n)

    X, [_S], meta = build_tp_basis(x, k=10)
    assert X.shape == (n, 10)
    assert len(meta["Xu"]) == 2000
    xc = x - np.mean(x)
    expected = np.quantile(np.sort(np.unique(xc)), np.linspace(0.0, 1.0, 2000))
    assert np.allclose(meta["Xu"], expected, rtol=0.0, atol=1e-14)

    # Deterministic and permutation-invariant knot placement and basis.
    perm = rng.permutation(n)
    Xp, [_Sp], metap = build_tp_basis(x[perm], k=10)
    assert np.allclose(metap["Xu"], meta["Xu"], rtol=0.0, atol=1e-12)
    assert np.allclose(predict_smooth_basis(x, meta), predict_smooth_basis(x, metap), atol=1e-10)
    assert np.allclose(Xp, X[perm], atol=1e-8)

    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        sm1 <- smoothCon(s(x, bs = "tp", k = 10), data = d,
                         absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        sm2 <- smoothCon(s(x, bs = "tp", k = 10, xt = list(seed = 2)), data = d,
                         absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
        m <- gam(y ~ s(x, bs = "tp", k = 10), data = d, method = "REML")
        cat(toJSON(list(
          nXu = length(sm1$Xu), Xu = as.numeric(sm1$Xu),
          seed_diff = max(abs(sort(as.numeric(sm1$Xu)) - sort(as.numeric(sm2$Xu)))),
          fit = as.numeric(fitted(m)), edf = sum(m$edf),
          score = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    assert r["nXu"] == 2000
    assert r["seed_diff"] > 1e-6  # mgcv knot subset depends on xt$seed
    assert not np.allclose(meta["Xu"], r["Xu"], atol=1e-8)

    m = GAMCore("s(0,bs='tp',k=10)", method="REML").fit(x.reshape(-1, 1), y)
    pred = m.predict(x.reshape(-1, 1))
    # Deterministic quantile knots vs mgcv seeded random subset: documented band.
    assert np.max(np.abs(pred - np.asarray(r["fit"]))) < 0.02
    assert abs(m.edf_ - r["edf"]) < 0.05
    assert np.isclose(m.statistics_["sp"][0], r["sp"], rtol=0.06)
    assert np.isclose(m.statistics_["score"], r["score"], rtol=0.02, atol=1.0)
    m_repeat = GAMCore("s(0,bs='tp',k=10)", method="REML").fit(x.reshape(-1, 1), y)
    assert np.array_equal(m_repeat.predict(x.reshape(-1, 1)), pred)

    # High-frequency clustered-range data also stays within the documented band.
    xh = rng.uniform(size=n)
    yh = np.sin(40.0 * np.pi * xh) + rng.normal(0.0, 0.2, n)
    rh = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m <- gam(y ~ s(x, bs = "tp", k = 10), data = d, method = "REML")
        cat(toJSON(list(fit = as.numeric(fitted(m)), edf = sum(m$edf),
                        score = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp)),
                   digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": xh, "y": yh},
    )
    mh = GAMCore("s(0,bs='tp',k=10)", method="REML").fit(xh.reshape(-1, 1), yh)
    assert np.max(np.abs(mh.predict(xh.reshape(-1, 1)) - np.asarray(rh["fit"]))) < 0.02
    assert abs(mh.edf_ - rh["edf"]) < 0.05
    assert np.isclose(mh.statistics_["sp"][0], rh["sp"], rtol=0.06)
    assert np.isclose(mh.statistics_["score"], rh["score"], rtol=0.02, atol=1.0)

@pytest.mark.parametrize("method,r_method", [("REML", "REML"), ("GCV", "GCV.Cp")])
def test_no_intercept_smooths_constrained_like_mgcv(method, r_method):
    rng = np.random.default_rng(122)
    n = 80
    x0 = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    z = rng.uniform(size=n)
    y = 2.5 + np.sin(2.0 * np.pi * x0) + 0.5 * x1 + rng.normal(0.0, 0.15, n)
    X = np.column_stack([x0, x1, z])
    cases = [
        ("s", "s(0,bs='cr',k=6)", 's(x0, bs="cr", k=6) - 1', True),
        ("s_s", "s(0,bs='cr',k=6) + s(1,bs='cr',k=6)",
         's(x0, bs="cr", k=6) + s(x1, bs="cr", k=6) - 1', True),
        ("s_l", "s(0,bs='cr',k=6) + l(2)", 's(x0, bs="cr", k=6) + z - 1', False),
        ("te", "te(0,1,bs='cr',k=4)", 'te(x0, x1, bs="cr", k=4) - 1', True),
    ]
    r = run_r(
        f"""
        d <- data.frame(x0 = payload$x0, x1 = payload$x1,
                        z = payload$z, y = payload$y)
        out <- list()
        forms <- list(
          s = y ~ s(x0, bs = "cr", k = 6) - 1,
          s_s = y ~ s(x0, bs = "cr", k = 6) + s(x1, bs = "cr", k = 6) - 1,
          s_l = y ~ s(x0, bs = "cr", k = 6) + z - 1,
          te = y ~ te(x0, x1, bs = "cr", k = 4) - 1
        )
        for (nm in names(forms)) {{
          m <- gam(forms[[nm]], data = d, method = "{r_method}")
          out[[nm]] <- list(fit = as.numeric(fitted(m)), edf = sum(m$edf),
                            scale = m$sig2, score = as.numeric(m$gcv.ubre),
                            ncoef = length(coef(m)))
        }}
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "z": z, "y": y},
    )
    for name, pyf, _rformula, mean_zero in cases:
        m = GAMCore(pyf, fit_intercept=False, method=method).fit(X, y)
        rr = r[name]
        assert m.intercept_ == 0.0
        assert len(m.coef_) == rr["ncoef"]
        for t in m._terms:
            if hasattr(t, "absorb_cons"):
                assert t.absorb_cons is True
        pred = m.predict(X)
        assert np.max(np.abs(pred - np.asarray(rr["fit"]))) < 1e-3
        assert abs(m.edf_ - rr["edf"]) < 1e-2
        assert np.isclose(m.scale_, rr["scale"], rtol=1e-3)
        assert abs(m.statistics_["score"] - rr["score"]) < 1e-2
        if mean_zero:
            assert abs(np.mean(pred)) < 1e-6

@pytest.mark.parametrize("method,r_method", [("REML", "REML"), ("GCV", "GCV.Cp")])
def test_no_intercept_factor_dummy_promotion_matches_mgcv(method, r_method):
    rng = np.random.default_rng(127)
    n = 90
    g = np.repeat(["a", "b", "c"], 30)
    h = np.tile(np.repeat(["u", "v", "w"], 10), 3)
    x = np.linspace(0.0, 1.0, n)
    y = np.array([2.0, 4.0, 6.0])[np.unique(g, return_inverse=True)[1]] + 0.5 * x
    y = y + rng.normal(0.0, 0.1, n)
    X = np.column_stack([g, h, x])

    r = run_r(
        f"""
        d <- data.frame(g = factor(payload$g), h = factor(payload$h),
                        x = payload$x, y = payload$y)
        forms <- list(
          pure = y ~ g - 1,
          gs = y ~ g + s(x, bs = "cr", k = 6) - 1,
          sg = y ~ s(x, bs = "cr", k = 6) + g - 1,
          gh = y ~ g + h - 1,
          hg = y ~ h + g - 1,
          ghs = y ~ g + h + s(x, bs = "cr", k = 6) - 1,
          gi = y ~ g,
          gsi = y ~ g + s(x, bs = "cr", k = 6),
          ghi = y ~ g + h
        )
        out <- list()
        for (nm in names(forms)) {{
          m <- gam(forms[[nm]], data = d, method = "{r_method}")
          out[[nm]] <- list(fit = as.numeric(fitted(m)), edf = sum(m$edf),
                            scale = m$sig2, score = as.numeric(m$gcv.ubre),
                            ncoef = length(coef(m)))
        }}
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """,
        payload={"g": g, "h": h, "x": x, "y": y},
    )

    cases = [
        ("pure", "f(0)", False),
        ("gs", "f(0)+s(2,bs='cr',k=6)", False),
        ("sg", "s(2,bs='cr',k=6)+f(0)", False),
        ("gh", "f(0)+f(1)", False),
        ("hg", "f(1)+f(0)", False),
        ("ghs", "f(0)+f(1)+s(2,bs='cr',k=6)", False),
        ("gi", "f(0)", True),
        ("gsi", "f(0)+s(2,bs='cr',k=6)", True),
        ("ghi", "f(0)+f(1)", True),
    ]
    for name, formula, fit_intercept in cases:
        m = GAMCore(formula, fit_intercept=fit_intercept, method=method).fit(X, y)
        rr = r[name]
        assert len(m.coef_) == rr["ncoef"]
        pred = m.predict(X)
        assert np.max(np.abs(pred - np.asarray(rr["fit"]))) < 2e-4
        assert abs(m.edf_ - rr["edf"]) < 1e-2
        assert np.isclose(m.scale_, rr["scale"], rtol=1e-3)
        assert abs(m.statistics_["score"] - rr["score"]) < 1e-2
        if not fit_intercept and "s(" not in formula:
            # First dummy factor carries all levels; later dummy factors drop reference.
            assert m._terms[0].coding == "dummy"
            assert m._terms[0].full_levels is True
            if len(m._terms) > 1:
                assert m._terms[1].full_levels is False

    # One-hot compatibility: explicit one-hot stays all-levels and matches the
    # same mgcv no-intercept factor space, including mixed dummy+one-hot order.
    oh_cases = [
        ("pure", "f(0,coding='one-hot')"),
        ("gs", "f(0,coding='one-hot')+s(2,bs='cr',k=6)"),
        ("gh", "f(0,coding='one-hot')+f(1)"),
        ("gh", "f(0)+f(1,coding='one-hot')"),
    ]
    for name, formula in oh_cases:
        m = GAMCore(formula, fit_intercept=False, method=method).fit(X, y)
        rr = r[name]
        assert len(m.coef_) == rr["ncoef"]
        assert np.max(np.abs(m.predict(X) - np.asarray(rr["fit"]))) < 2e-4
        assert abs(m.edf_ - rr["edf"]) < 1e-2
        assert np.isclose(m.scale_, rr["scale"], rtol=1e-3)
        assert abs(m.statistics_["score"] - rr["score"]) < 1e-2

    with pytest.raises(ValueError, match="collinear with the intercept"):
        GAMCore("f(0,coding='one-hot') + f(1,coding='one-hot')", fit_intercept=False)

def test_zero_weight_all_rows_basis_scale_summary_check_vs_mgcv():
    rng = np.random.default_rng(132)
    n = 80
    x = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    z = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + 0.3 * z + rng.normal(0.0, 0.15, n)
    w = np.ones(n)
    w[:20] = 0.0
    X = np.column_stack([x, x1, z])
    cases = [
        ("s_reml", "s(0,bs='cr',k=8)", 's(x, bs="cr", k=8)', "REML", "REML", True),
        ("s_gcv", "s(0,bs='cr',k=8)", 's(x, bs="cr", k=8)', "GCV", "GCV.Cp", True),
        ("te_reml", "te(0,1,bs='cr',k=4)", 'te(x, x1, bs="cr", k=4)', "REML", "REML", False),
        ("te_gcv", "te(0,1,bs='cr',k=4)", 'te(x, x1, bs="cr", k=4)', "GCV", "GCV.Cp", False),
        ("ss_reml", "s(0,bs='cr',k=6)+s(2,bs='cr',k=6)",
         's(x, bs="cr", k=6) + s(z, bs="cr", k=6)', "REML", "REML", False),
        ("fix_reml", "s(0,bs='cr',k=8,sp=0.5)", 's(x, bs="cr", k=8, sp=0.5)',
         "REML", "REML", True),
        ("fix_gcv", "s(0,bs='cr',k=8,sp=0.5)", 's(x, bs="cr", k=8, sp=0.5)',
         "GCV", "GCV.Cp", True),
    ]
    for _name, pyf, rf, method, rmethod, check_sp in cases:
        r = run_r(
            f"""
            w <- payload$w; y <- payload$y
            d <- data.frame(x = payload$x, x1 = payload$x1,
                            z = payload$z, y = y, w = w)
            m <- gam(y ~ {rf}, data = d, weights = w, method = "{rmethod}")
            sm <- summary(m)
            ll <- suppressWarnings(logLik(m))
            cat(toJSON(list(
              fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2,
              score = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp),
              rss = sum(w * (y - fitted(m))^2),
              r2adj = sm$r.sq, devexp = sm$dev.expl, n = sm$n,
              loglik_inf = is.infinite(as.numeric(ll)),
              aic_inf = is.infinite(as.numeric(AIC(m)))
            ), digits = 15, auto_unbox = TRUE))
            """,
            payload={"x": x, "x1": x1, "z": z, "y": y, "w": w},
        )
        m = GAMCore(pyf, method=method).fit(X, y, w)
        assert np.max(np.abs(m.predict(X) - np.asarray(r["fit"]))) < 1e-4
        assert abs(m.edf_ - r["edf"]) < 1e-3
        assert np.isclose(m.scale_, r["scale"], rtol=1e-4)
        assert abs(m.statistics_["score"] - r["score"]) < 1e-3
        if check_sp:
            assert np.allclose(m.statistics_["sp"], r["sp"], rtol=1e-4)
        assert m.statistics_["n_samples"] == 80
        assert abs(m.statistics_["r_sq_adj"] - r["r2adj"]) < 1e-5
        assert abs(m.statistics_["deviance_explained"] - r["devexp"]) < 1e-5
        assert r["n"] == 80
        # mgcv logLik/AIC become -Inf/Inf due to log(0) in prior weights; magli
        # keeps them finite by dropping zero-weight rows from the log-weight term.
        assert r["loglik_inf"] is True and r["aic_inf"] is True
        assert np.isfinite(m.loglikelihood()) and np.isfinite(m.aic())
        summary_text = m.summary()
        assert "n = 80" in summary_text
        chk = m.check(X, y)
        assert "Basis dimension" in chk["summary"]


def test_zero_weight_lingam_knots_gridsearch_vs_mgcv():
    rng = np.random.default_rng(133)
    n = 60
    x = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    w = np.ones(n)
    w[:15] = 0.0
    r = run_r(
        """
        w <- payload$w; y <- payload$y
        d <- data.frame(x = payload$x, y = y)
        m <- gam(y ~ s(x, bs = "cr", k = 8), data = d, weights = w,
                 method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2,
          score = as.numeric(m$gcv.ubre), xp = as.numeric(m$smooth[[1]]$xp),
          n = summary(m)$n
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y, "w": w},
    )
    m = LinGAM(k=8, bs="cr", method="REML").fit(x, y, weights=w)
    assert np.max(np.abs(m.predict(x) - np.asarray(r["fit"]))) < 1e-5
    assert abs(m.edf_ - r["edf"]) < 1e-4
    assert np.isclose(m.scale_, r["scale"], rtol=1e-5)
    assert abs(m.statistics_["score"] - r["score"]) < 1e-4
    assert np.allclose(m.knots_, r["xp"], atol=1e-10)
    assert m.statistics_["n_samples"] == r["n"] == 60
    assert "n = 60" in m.summary()

    # Gridsearch also compiles on all rows and selects the best candidate.
    gs = LinGAM(bs="cr", method="REML").gridsearch(
        x, y, n_splines=[6, 8], weights=w
    )
    direct = [
        LinGAM(k=k, bs="cr", method="REML").fit(x, y, weights=w)
        for k in (6, 8)
    ]
    best = min(direct, key=lambda mm: mm.statistics_["score"])
    assert gs.k == best.n_splines
    assert np.allclose(gs.predict(x), best.predict(x), atol=1e-8)
    assert gs.statistics_["n_samples"] == 60

    # Zero-weight outlier is still included in all-row knot placement, like mgcv.
    x_act = np.linspace(0.0, 1.0, 30)
    y_act = np.sin(2.0 * np.pi * x_act)
    x_zw = np.concatenate([x_act, [1000.0]])
    y_zw = np.concatenate([y_act, [9999.0]])
    w_zw = np.concatenate([np.ones(30), [0.0]])
    r_out = run_r(
        """
        d <- data.frame(x = payload$x)
        sm <- smoothCon(s(x, bs = "cr", k = 8), data = d, absorb.cons = FALSE,
                        scale.penalty = FALSE)[[1]]
        cat(toJSON(list(xp = as.numeric(sm$xp)), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x_zw},
    )
    m_out = LinGAM(k=8, bs="cr", method="REML").fit(x_zw, y_zw, weights=w_zw)
    assert np.allclose(m_out.knots_, r_out["xp"], atol=1e-10)
    assert m_out.knots_[-1] == 1000.0

def test_gam_side_equivalent_identifiability_constraints_vs_mgcv():
    rng = np.random.default_rng(137)
    n = 80
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    w = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x) * np.cos(np.pi * z) + rng.normal(0.0, 0.15, n)
    X = np.column_stack([x, z, w])
    cases = [
        ("s_s_exact", "s(0,bs='cr',k=6)+s(0,bs='cr',k=6)",
         's(x, bs="cr", k=6) + s(x, bs="cr", k=6)', "exact"),
        ("s_s_kdiff", "s(0,bs='cr',k=8)+s(0,bs='cr',k=6)",
         's(x, bs="cr", k=8) + s(x, bs="cr", k=6)', "plateau"),
        ("s_te", "s(0,bs='cr',k=6)+te(0,1,bs='cr',k=4)",
         's(x, bs="cr", k=6) + te(x, z, bs="cr", k=4)', "identifiable"),
        ("te_s", "te(0,1,bs='cr',k=4)+s(0,bs='cr',k=6)",
         'te(x, z, bs="cr", k=4) + s(x, bs="cr", k=6)', "identifiable"),
        ("te_te", "te(0,1,bs='cr',k=4)+te(0,2,bs='cr',k=4)",
         'te(x, z, bs="cr", k=4) + te(x, w, bs="cr", k=4)', "partial"),
        ("s_s_ti", "s(0,bs='cr',k=6)+s(0,bs='cr',k=6)+ti(0,1,bs='cr',k=4)",
         's(x, bs="cr", k=6) + s(x, bs="cr", k=6) + ti(x, z, bs="cr", k=4)',
         "identifiable"),
        ("s_s_indep_ti", "s(0,bs='cr',k=6)+s(1,bs='cr',k=6)+ti(0,1,bs='cr',k=4)",
         's(x, bs="cr", k=6) + s(z, bs="cr", k=6) + ti(x, z, bs="cr", k=4)',
         "identifiable"),
    ]
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z, w = payload$w,
                        y = payload$y)
        forms <- list(
          s_s_exact = y ~ s(x, bs = "cr", k = 6) + s(x, bs = "cr", k = 6),
          s_s_kdiff = y ~ s(x, bs = "cr", k = 8) + s(x, bs = "cr", k = 6),
          s_te = y ~ s(x, bs = "cr", k = 6) + te(x, z, bs = "cr", k = 4),
          te_s = y ~ te(x, z, bs = "cr", k = 4) + s(x, bs = "cr", k = 6),
          te_te = y ~ te(x, z, bs = "cr", k = 4) + te(x, w, bs = "cr", k = 4),
          s_s_ti = y ~ s(x, bs = "cr", k = 6) + s(x, bs = "cr", k = 6) +
                     ti(x, z, bs = "cr", k = 4),
          s_s_indep_ti = y ~ s(x, bs = "cr", k = 6) + s(z, bs = "cr", k = 6) +
                            ti(x, z, bs = "cr", k = 4)
        )
        out <- list()
        for (nm in names(forms)) {
          m <- suppressWarnings(gam(forms[[nm]], data = d, method = "REML"))
          st <- summary(m)$s.table
          out[[nm]] <- list(
            ncoef = length(coef(m)),
            rank = qr(model.matrix(m))$rank,
            nsmooth = length(m$smooth),
            fit = as.numeric(fitted(m)), edf = sum(m$edf), scale = m$sig2,
            score = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp),
            edf_terms = as.numeric(st[, "edf"]),
            ref_terms = as.numeric(st[, "Ref.df"]),
            f_terms = as.numeric(st[, "F"]),
            p_terms = as.numeric(st[, 4])
          )
        }
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "w": w, "y": y},
    )
    import warnings as _warnings

    for name, pyf, _rformula, sp_mode in cases:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            m = GAMCore(pyf, method="REML").fit(X, y)
        rr = r[name]
        assert len(m.coef_) == rr["ncoef"]
        assert len(m._terms) == rr["nsmooth"]
        Xm = m._build_model_matrix(m._reshape_x(X))
        assert np.linalg.matrix_rank(Xm) == rr["rank"]
        assert np.max(np.abs(m.predict(X) - np.asarray(rr["fit"]))) < 5e-4
        assert abs(m.edf_ - rr["edf"]) < 1e-2
        assert np.isclose(m.scale_, rr["scale"], rtol=1e-4)
        assert abs(m.statistics_["score"] - rr["score"]) < 1e-2
        sp_py = np.atleast_1d(np.asarray(m.statistics_["sp"]))
        sp_r = np.atleast_1d(np.asarray(rr["sp"]))
        assert len(sp_py) == len(sp_r)
        if sp_mode == "all":
            assert np.allclose(sp_py, sp_r, rtol=1e-3)
        elif sp_mode == "identifiable":
            # Shrunk smooths have plateau-nonidentifiable huge sp; compare the
            # remaining identifiable smoothing parameters.
            mask = sp_r < 1e4
            assert np.any(mask)
            assert np.allclose(sp_py[mask], sp_r[mask], rtol=2e-2)
        elif sp_mode == "partial":
            # te(x,z) marginal smoothing parameters are identifiable; the
            # overlapping te(x,w) is shrunk to the upper plateau.
            assert np.allclose(sp_py[:2], sp_r[:2], rtol=2e-2)
        else:
            # Repeated 1D smooths are nested; the redundant smooth's sp is
            # plateau-nonidentifiable (fit/edf/score still match).
            assert np.all(sp_py > 0.0)
        assert np.allclose(
            np.atleast_1d(m.statistics_["edf_per_term"]),
            np.atleast_1d(rr["edf_terms"]),
            atol=5e-3,
        )
        assert np.allclose(
            np.atleast_1d(m.statistics_["ref_df_per_term"]),
            np.atleast_1d(rr["ref_terms"]),
            atol=1e-2,
        )
        assert np.allclose(
            np.atleast_1d(m.statistics_["f_stat_per_term"]),
            np.atleast_1d(rr["f_terms"]),
            atol=5e-2,
        )
        assert np.allclose(
            np.atleast_1d(m.statistics_["p_values_per_term"]),
            np.atleast_1d(rr["p_terms"]),
            atol=1e-3,
        )

def test_weighted_check_residuals_and_zero_weights_vs_mgcv():
    rng = np.random.default_rng(140)
    n = 120
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    y = np.sin(4.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    w = rng.uniform(0.2, 3.0, n)
    w_zero = w.copy()
    w_zero[:20] = 0.0
    y_sm = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, n)
    r = run_r(
        """
        w <- payload$w; wz <- payload$w_zero; y <- payload$y
        d <- data.frame(x = payload$x, z = payload$z, y = y, w = w, wz = wz)
        m1 <- gam(y ~ s(x, bs = "cr", k = 4), data = d, weights = w,
                  method = "REML")
        mz <- gam(y ~ s(x, bs = "cr", k = 4), data = d, weights = wz,
                  method = "REML")
        m2 <- gam(y ~ te(x, z, bs = "cr", k = 4), data = d, weights = w,
                  method = "REML")
        d2 <- data.frame(x = payload$x, y = payload$y_sm, w = w)
        ms <- gam(y ~ s(x, bs = "cr", k = 8), data = d2, weights = w,
                  method = "REML")
        set.seed(123)
        cat(toJSON(list(
          k1 = unname(as.matrix(k.check(m1, n.rep = 400))),
          kz = unname(as.matrix(k.check(mz, n.rep = 400))),
          k2 = unname(as.matrix(k.check(m2, n.rep = 400))),
          ks = unname(as.matrix(k.check(ms, n.rep = 400)))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "x": x,
            "z": z,
            "y": y,
            "w": w,
            "w_zero": w_zero,
            "y_sm": y_sm,
        },
    )
    X1 = x.reshape(-1, 1)
    X2 = np.column_stack([x, z])

    # 1D positive weights: weighted residuals match mgcv k-index/edf exactly.
    m1 = GAMCore("s(0,bs='cr',k=4)", method="REML").fit(X1, y, w)
    c1 = m1.check(X1, y, n_rep=400, seed=0)
    assert np.isclose(c1["k_index"][0], r["k1"][0][2], rtol=1e-5)
    assert np.isclose(c1["edf"][0], r["k1"][0][1], atol=1e-5)
    assert c1["p_value"][0] == 0.0
    # Stored training weights are used by default; explicit override matches.
    c1_explicit = m1.check(X1, y, n_rep=400, seed=0, weights=w)
    assert np.array_equal(c1["k_index"], c1_explicit["k_index"])
    assert np.array_equal(c1["p_value"], c1_explicit["p_value"])
    c1_unw = m1.check(X1, y, n_rep=400, seed=0, weights=np.ones(n))
    assert not np.isclose(c1["k_index"][0], c1_unw["k_index"][0], rtol=1e-3)

    # 2D tensor weighted check matches mgcv.
    m2 = GAMCore("te(0,1,bs='cr',k=4)", method="REML").fit(X2, y, w)
    c2 = m2.check(X2, y, n_rep=400, seed=0)
    assert np.isclose(c2["k_index"][0], r["k2"][0][2], rtol=1e-5)
    assert np.isclose(c2["edf"][0], r["k2"][0][1], atol=1e-5)

    # Zero weights: zero residuals on inactive rows, all rows retained like mgcv.
    mz = GAMCore("s(0,bs='cr',k=4)", method="REML").fit(X1, y, w_zero)
    cz = mz.check(X1, y, n_rep=400, seed=0)
    assert np.isclose(cz["k_index"][0], r["kz"][0][2], rtol=1e-5)
    assert np.isclose(cz["edf"][0], r["kz"][0][1], atol=1e-5)
    cz_unw = mz.check(X1, y, n_rep=400, seed=0, weights=np.ones(n))
    assert not np.isclose(cz["k_index"][0], cz_unw["k_index"][0], rtol=1e-3)

    # Intermediate p-value: deterministic with seed and close to mgcv permutation p.
    m_s = GAMCore("s(0,bs='cr',k=8)", method="REML").fit(X1, y_sm, w)
    cs_a = m_s.check(X1, y_sm, n_rep=400, seed=7)
    cs_b = m_s.check(X1, y_sm, n_rep=400, seed=7)
    assert np.array_equal(cs_a["k_index"], cs_b["k_index"])
    assert np.array_equal(cs_a["p_value"], cs_b["p_value"])
    assert 0.0 <= cs_a["p_value"][0] <= 1.0
    assert np.isclose(cs_a["k_index"][0], r["ks"][0][2], rtol=1e-5)
    assert abs(cs_a["p_value"][0] - r["ks"][0][3]) < 0.2

    # Gridsearch adoption preserves stored training weights for check().
    gs = LinGAM(bs="cr", method="REML").gridsearch(
        x, y, n_splines=[6], weights=w
    )
    assert np.allclose(gs._training_weights, w)
    assert np.allclose(gs.check(X1, y, n_rep=20, seed=0)["k_index"],
                       LinGAM(k=6, bs="cr", method="REML").fit(x, y, w).check(
                           X1, y, n_rep=20, seed=0
                       )["k_index"])

def test_check_multidim_by_gradient_overlap_vs_mgcv():
    rng = np.random.default_rng(142)
    n = 120
    x0 = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    y = np.sin(4.0 * np.pi * x0) * x1 + 0.3 * x1 + rng.normal(0.0, 0.2, n)
    X = np.column_stack([x0, x1])
    cases = [
        ("te_by0", "te(0,1,bs='cr',k=4,by=0)",
         'te(x0, x1, bs="cr", k=4, by=x0)'),
        ("te_by1", "te(0,1,bs='cr',k=4,by=1)",
         'te(x0, x1, bs="cr", k=4, by=x1)'),
        ("ti_by1", "ti(0,1,bs='cr',k=4,by=1)",
         'ti(x0, x1, bs="cr", k=4, by=x1)'),
    ]
    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y)
        forms <- list(
          te_by0 = y ~ te(x0, x1, bs = "cr", k = 4, by = x0),
          te_by1 = y ~ te(x0, x1, bs = "cr", k = 4, by = x1),
          ti_by1 = y ~ ti(x0, x1, bs = "cr", k = 4, by = x1)
        )
        out <- list()
        for (nm in names(forms)) {
          m <- gam(forms[[nm]], data = d, method = "REML")
          set.seed(1)
          out[[nm]] <- unname(as.matrix(k.check(m, n.rep = 200)))
        }
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "y": y},
    )
    import warnings as _warnings

    for name, pyf, _rformula in cases:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            m = GAMCore(pyf, method="REML").fit(X, y)
        c = m.check(X, y, n_rep=200, seed=0)
        assert np.isclose(c["k_index"][0], r[name][0][2], rtol=1e-4)
        assert np.isclose(c["edf"][0], r[name][0][1], atol=1e-4)
        assert c["p_value"][0] == r[name][0][3] == 0.0

def test_check_zero_residual_guard_and_weight_scale_invariance():
    rng = np.random.default_rng(147)
    n = 80
    x = rng.uniform(size=n)
    X = x.reshape(-1, 1)
    # Safety guard: constant responses and exact linear fits return NaN check
    # statistics instead of mgcv's roundoff-driven p=0 / arbitrary k-index.
    for y in (np.full(n, 5.0), np.zeros(n), 2.0 * x + 1.0):
        for method in ("REML", "GCV"):
            m = GAMCore("s(0,bs='cr',k=6)", method=method).fit(X, y)
            c = m.check(X, y, n_rep=100, seed=0)
            assert np.isnan(c["k_index"][0]) and np.isnan(c["p_value"][0])
    # Exact non-constant data with real residual from finite k remains checkable.
    y_sin = np.sin(2.0 * np.pi * x)
    m_sin = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y_sin)
    c_sin = m_sin.check(X, y_sin, n_rep=100, seed=0)
    assert np.isfinite(c_sin["k_index"][0]) and np.isfinite(c_sin["p_value"][0])

    # Weight scaling must not trigger the zero-residual guard or change check.
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    w = rng.uniform(0.5, 2.0, n)
    m1 = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y, w)
    m2 = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y, w * 1e-12)
    c1 = m1.check(X, y, n_rep=100, seed=3)
    c2 = m2.check(X, y, n_rep=100, seed=3)
    assert np.isfinite(c1["k_index"][0]) and np.isfinite(c2["k_index"][0])
    assert np.isclose(c1["k_index"][0], c2["k_index"][0], rtol=1e-10)
    assert c1["p_value"][0] == c2["p_value"][0]

def test_constant_response_exact_fit_and_saturated_regimes_vs_mgcv():
    rng = np.random.default_rng(151)
    n = 80
    x = rng.uniform(size=n)
    X = x.reshape(-1, 1)

    # mgcv reference: constant y errors under REML and gives NaN F/p under GCV;
    # exact linear is significant; saturated GCV has NaN F/p.
    r = run_r(
        """
        d <- data.frame(x = payload$x)
        d$y <- rep(5, nrow(d))
        const_reml_err <- inherits(
          try(suppressWarnings(gam(y ~ s(x, bs = "cr", k = 6), data = d,
                                   method = "REML")), silent = TRUE),
          "try-error")
        m_g <- suppressWarnings(gam(y ~ s(x, bs = "cr", k = 6), data = d,
                                    method = "GCV.Cp"))
        st_g <- summary(m_g)$s.table
        d$y <- 2 * payload$x + 1
        m_lin <- suppressWarnings(gam(y ~ s(x, bs = "cr", k = 6), data = d,
                                      method = "REML"))
        st_lin <- summary(m_lin)$s.table
        ds <- data.frame(x = seq(0, 1, length.out = 6))
        ds$y <- sin(2 * pi * ds$x)
        m_sat <- suppressWarnings(gam(y ~ s(x, bs = "cr", k = 6), data = ds,
                                      method = "GCV.Cp"))
        st_sat <- summary(m_sat)$s.table
        cat(toJSON(list(
          const_reml_err = const_reml_err,
          const_gcv_F = as.numeric(st_g[,"F"]),
          const_gcv_p = as.numeric(st_g[,"p-value"]),
          linear_p = as.numeric(st_lin[,"p-value"]),
          sat_gcv_F = as.numeric(st_sat[,"F"]),
          sat_gcv_p = as.numeric(st_sat[,"p-value"])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x},
    )
    def _is_nan_json(v):
        return v == "NaN" or (isinstance(v, (int, float)) and np.isnan(v))

    assert r["const_reml_err"] is True
    assert _is_nan_json(r["const_gcv_F"]) and _is_nan_json(r["const_gcv_p"])
    assert r["linear_p"] == 0.0
    assert _is_nan_json(r["sat_gcv_F"]) and _is_nan_json(r["sat_gcv_p"])

    import warnings as _warnings

    # Constant response: explicit zero-scale contract, no spurious significance.
    results = {}
    for val in (5.0, 0.0):
        for method in ("REML", "GCV"):
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter("always")
                m = GAMCore("s(0,bs='cr',k=6)", method=method).fit(
                    X, np.full(n, val)
                )
                text_summary = m.summary()
            assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
            st = m.statistics_
            assert st["constant_response"] is True and st["zero_scale"] is True
            assert st["scale"] == 0.0 and st["rss"] == 0.0
            assert st["score"] == 0.0 and st["GCV"] == 0.0
            assert st["f_stat_per_term"] == [0.0]
            assert st["p_values_per_term"] == [1.0]
            assert st["ref_df_per_term"] == [0.0]
            assert np.isfinite(m.loglikelihood())
            assert np.isfinite(m.aic()) and np.isfinite(m.bic())
            assert "constant response" in text_summary
            assert "Scale est. = 0.0000" in text_summary
            results[(val, method)] = (m.loglikelihood(), m.aic())
    # Constant y=5 and y=0 share the deterministic likelihood floor (AIC differs
    # only by edf, not by roundoff scale).
    assert np.isclose(results[(5.0, "REML")][0], results[(0.0, "REML")][0], rtol=0, atol=1e-10)
    assert abs(results[(5.0, "REML")][1] - results[(0.0, "REML")][1]) < 100.0

    # Exact non-constant linear fit: zero scale but significance preserved.
    y_lin = 2.0 * x + 1.0
    for method in ("REML", "GCV"):
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            m_lin = GAMCore("s(0,bs='cr',k=6)", method=method).fit(X, y_lin)
            text_summary = m_lin.summary()
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        st = m_lin.statistics_
        assert st["zero_scale"] is True and st["constant_response"] is False
        assert st["scale"] == 0.0 and st["rss"] == 0.0
        assert st["p_values_per_term"][0] < 1e-6
        assert np.isfinite(st["f_stat_per_term"][0]) and st["f_stat_per_term"][0] > 0.0
        assert np.isfinite(m_lin.loglikelihood())
        assert np.isfinite(m_lin.aic()) and np.isfinite(m_lin.bic())
        assert "exact fit" in text_summary

    # Saturated n <= edof: undefined term tests/scale, finite IC, GCV inf kept.
    xs = np.linspace(0.0, 1.0, 5)
    ys = np.sin(2.0 * np.pi * xs)
    m_sat = LinGAM(k=5, bs="cr", sp=0.0, method="GCV", gamma=1.4).fit(xs, ys)
    st = m_sat.statistics_
    assert st["saturated"] is True
    assert np.isclose(m_sat.edf_, 5.0, atol=1e-4)
    assert np.isinf(st["GCV"])
    assert np.isnan(st["scale"])
    assert np.all(np.isnan(m_sat.confidence_intervals(xs)))
    assert np.all(np.isnan(m_sat.prediction_intervals(xs)))
    assert np.all(np.isnan(st["f_stat_per_term"]))
    assert np.all(np.isnan(st["p_values_per_term"]))
    assert st["ref_df_per_term"] == [0.0]
    assert np.isfinite(m_sat.loglikelihood())
    assert np.isfinite(m_sat.aic()) and np.isfinite(m_sat.bic())
    assert "saturated model" in m_sat.summary()

def test_deviance_explained_negative_and_zero_variance_nan_vs_mgcv():
    rng = np.random.default_rng(152)
    n = 80
    x = rng.uniform(size=n)
    X = x.reshape(-1, 1)
    y = 2.5 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, n)
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m_r <- gam(y ~ s(x, bs = "cr", k = 6) - 1, data = d, method = "REML")
        m_g <- gam(y ~ s(x, bs = "cr", k = 6) - 1, data = d, method = "GCV.Cp")
        cat(toJSON(list(
          reml = summary(m_r)$dev.expl,
          gcv = summary(m_g)$dev.expl
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    m_r = GAMCore("s(0,bs='cr',k=6)", fit_intercept=False, method="REML").fit(X, y)
    m_g = GAMCore("s(0,bs='cr',k=6)", fit_intercept=False, method="GCV").fit(X, y)
    assert m_r.deviance_explained() < 0.0
    assert np.isclose(m_r.deviance_explained(), r["reml"], atol=1e-4)
    # Null deviance stays centered for both methods (statistically standard and
    # matching mgcv REML); mgcv's GCV path uses an uncentered null deviance for
    # no-intercept models, which we intentionally do not reproduce.
    assert m_g.deviance_explained() < 0.0
    assert np.isclose(
        m_g.deviance_explained(),
        1.0 - m_g.statistics_["rss"] / m_g.statistics_["null_deviance"],
        rtol=1e-10,
    )
    assert not np.isclose(m_g.deviance_explained(), r["gcv"], atol=1e-2)

    # Constant response has zero null deviance -> NaN, not a clamped 0.
    for method in ("REML", "GCV"):
        mc = GAMCore("s(0,bs='cr',k=6)", method=method).fit(X, np.full(n, 5.0))
        assert np.isnan(mc.deviance_explained())
        assert np.isnan(mc.statistics_["deviance_explained"])
        assert "Deviance explained = nan%" in mc.summary()

    # Normal fit remains in [0, 1].
    y_ok = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    m_ok = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y_ok)
    assert 0.0 <= m_ok.deviance_explained() <= 1.0

def test_anova_response_identity_negative_f_and_options_vs_mgcv():
    rng = np.random.default_rng(153)
    n = 80
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    g = np.tile(["a", "b", "c"], 27)[:n]
    y = np.sin(2.0 * np.pi * x) + 0.5 * z + np.array([0.0, 1.0, -1.0])[
        np.unique(g, return_inverse=True)[1]
    ] + rng.normal(0.0, 0.2, n)
    X = np.column_stack([x, z, g])
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z,
                        g = factor(payload$g), y = payload$y)
        m0 <- gam(y ~ s(x, bs = "cr", k = 6), data = d, method = "REML")
        m1 <- gam(y ~ s(x, bs = "cr", k = 6) + z, data = d, method = "REML")
        m2 <- gam(y ~ s(x, bs = "cr", k = 6) + z + g, data = d, method = "REML")
        a_f <- anova(m0, m1, m2, test = "F")
        a_c <- anova(m0, m1, test = "Chisq")
        a_l <- anova(m0, m1, test = "LRT")
        a_df <- anova(m0, m1, dispersion = 2, test = "F")
        a_dc <- anova(m0, m1, dispersion = 2)
        a_fr <- anova(m0, m1, freq = TRUE)
        st <- summary(m2)
        cat(toJSON(list(
          f_F = as.numeric(a_f$F), f_p = as.numeric(a_f$`Pr(>F)`),
          c_p = as.numeric(a_c$`Pr(>Chi)`),
          l_p = as.numeric(a_l$`Pr(>Chi)`),
          df_F = as.numeric(a_df$F), df_p = as.numeric(a_df$`Pr(>F)`),
          dc_p = as.numeric(a_dc$`Pr(>Chi)`),
          fr_F = as.numeric(a_fr$F), fr_p = as.numeric(a_fr$`Pr(>F)`),
          pterms_df = as.numeric(st$pTerms.table[, 1]),
          pterms_F = as.numeric(st$pTerms.table[, 2]),
          pterms_p = as.numeric(st$pTerms.table[, 3])
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "g": g, "y": y},
    )
    import warnings as _warnings

    def _num_vec(v):
        vals = v if isinstance(v, list) else [v]
        return np.array(
            [np.nan if x in ("NA", None, "NaN") else float(x) for x in vals]
        )

    r_f_F = _num_vec(r["f_F"])
    r_f_p = _num_vec(r["f_p"])
    r_c_p = _num_vec(r["c_p"])
    r_l_p = _num_vec(r["l_p"])
    r_df_F = _num_vec(r["df_F"])
    r_df_p = _num_vec(r["df_p"])
    r_dc_p = _num_vec(r["dc_p"])
    r_fr_p = _num_vec(r["fr_p"])
    r_pterms_df = _num_vec(r["pterms_df"])
    r_pterms_F = _num_vec(r["pterms_F"])
    r_pterms_p = _num_vec(r["pterms_p"])

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m0 = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y)
        m1 = GAMCore("s(0,bs='cr',k=6)+l(1)", method="REML").fit(X, y)
        m2 = GAMCore("s(0,bs='cr',k=6)+l(1)+f(2,coding='dummy')", method="REML").fit(X, y)

    a_f = m0.anova(m1, m2, test="F")
    assert np.allclose(a_f["f_stat"][1:], r_f_F[1:], rtol=1e-3)
    assert np.allclose(a_f["p_value"][1:], r_f_p[1:], atol=1e-5)
    a_c = m0.anova(m1, test="Chisq")
    assert np.isclose(a_c["p_value"][1], r_c_p[-1], atol=1e-6)
    a_l = m0.anova(m1, test="LRT")
    assert np.isclose(a_l["p_value"][1], r_l_p[-1], atol=1e-6)
    a_df = m0.anova(m1, dispersion=2, test="F")
    assert np.isclose(a_df["f_stat"][1], r_df_F[-1], rtol=1e-4)
    assert np.isclose(a_df["p_value"][1], r_df_p[-1], atol=1e-5)
    a_dc = m0.anova(m1, dispersion=2)
    assert np.isclose(a_dc["p_value"][1], r_dc_p[-1], atol=1e-5)
    assert "Pr(>Chi)" in a_dc["summary"]
    a_fr = m0.anova(m1, freq=True)
    assert np.isclose(a_fr["p_value"][1], r_fr_p[-1], atol=1e-5)
    with pytest.raises(ValueError, match="test"):
        m0.anova(m1, test="bogus")

    # Different response values must be rejected explicitly.
    y2 = y + 100.0
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m1_y2 = GAMCore("s(0,bs='cr',k=6)+l(1)", method="REML").fit(X, y2)
    with pytest.raises(ValueError, match="same response"):
        m0.anova(m1_y2)

    # Reversed nesting matches R mgcv::anova(m2, m1) (positive F and p matching forward order).
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        fwd = m1.anova(m2)
        rev = m2.anova(m1)
    assert np.isclose(rev["f_stat"][1], fwd["f_stat"][1], rtol=1e-10)
    assert np.isclose(rev["p_value"][1], fwd["p_value"][1], rtol=1e-10)

    # Single-model anova returns structured tables including pTerms table.
    single = m2.anova()
    assert "pTerms_table" in single and "p_table" in single and "s_table" in single
    assert single["summary"] == m2.summary()
    pt = single["p_terms_table"]
    assert len(pt) == 2
    assert np.allclose([row["df"] for row in pt], r_pterms_df, atol=1e-6)
    assert np.allclose([row["f"] for row in pt], r_pterms_F, rtol=2e-3)
    assert np.allclose([row["p_value"] for row in pt], r_pterms_p, atol=1e-4)
    with pytest.warns(UserWarning, match="test argument ignored"):
        m2.anova(test="F")

def test_structured_summary_labels_freq_dispersion_vs_mgcv():
    rng = np.random.default_rng(155)
    n = 100
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    g = np.tile(["a", "b", "c"], 34)[:n]
    y = (
        np.sin(2.0 * np.pi * x)
        + 0.5 * z
        + np.array([0.0, 1.0, -1.0])[np.unique(g, return_inverse=True)[1]]
        + rng.normal(0.0, 0.2, n)
    )
    X = np.column_stack([x, z, g])
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z,
                        g = factor(payload$g), y = payload$y)
        m <- gam(y ~ s(x, bs = "cr", k = 6) + z + g, data = d, method = "REML")
        pack <- function(s) list(
          ptab = unname(s$p.table), stab = unname(s$s.table),
          pterms = unname(s$pTerms.table),
          rank = s$rank, np = s$np, cov_scaled = as.numeric(s$cov.scaled),
          cov_unscaled = as.numeric(s$cov.unscaled),
          residual_df = s$residual.df, m = s$m, scale = s$scale,
          r_sq = s$r.sq, dev_expl = s$dev.expl,
          p_coeff = as.numeric(s$p.coeff), se = as.numeric(s$se),
          p_t = as.numeric(s$p.t), p_pv = as.numeric(s$p.pv),
          chi_sq = as.numeric(s$chi.sq), s_pv = as.numeric(s$s.pv),
          edf = as.numeric(s$edf), pTerms_df = as.numeric(s$pTerms.df),
          pTerms_chi = as.numeric(s$pTerms.chi.sq),
          pTerms_pv = as.numeric(s$pTerms.pv),
          method = s$method, sp_criterion = as.numeric(s$sp.criterion)
        )
        cat(toJSON(list(
          default = pack(summary(m)),
          freq = pack(summary(m, freq = TRUE)),
          disp = pack(summary(m, dispersion = 2)),
          freq_disp = pack(summary(m, freq = TRUE, dispersion = 2)),
          text_default = capture.output(print(summary(m))),
          text_disp = capture.output(print(summary(m, dispersion = 2)))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "g": g, "y": y},
    )
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m = GAMCore("s(0,bs='cr',k=6)+l(1)+f(2,coding='dummy')", method="REML").fit(X, y)
    for key, kwargs in (
        ("default", {}),
        ("freq", {"freq": True}),
        ("disp", {"dispersion": 2}),
        ("freq_disp", {"freq": True, "dispersion": 2}),
    ):
        d = m.summary_dict(**kwargs)
        rr = r[key]
        ptab = np.array(
            [[row["estimate"], row["se"], row["stat"], row["p_value"]] for row in d["p_table"]]
        )
        stab = np.array(
            [[row["edf"], row["ref_df"], row["stat"], row["p_value"]] for row in d["s_table"]]
        )
        pterms = np.array(
            [[row["df"], row["stat"], row["p_value"]] for row in d["p_terms_table"]]
        )
        assert np.allclose(ptab, np.asarray(rr["ptab"]).reshape(ptab.shape), rtol=1e-6, atol=1e-7)
        assert np.allclose(stab, np.asarray(rr["stab"]).reshape(stab.shape), rtol=1e-4, atol=1e-4)
        assert np.allclose(pterms, np.asarray(rr["pterms"]).reshape(pterms.shape), rtol=1e-5, atol=1e-7)
        assert d["rank"] == rr["rank"] and d["np"] == rr["np"] and d["m"] == rr["m"]
        assert np.isclose(d["residual_df"], rr["residual_df"], rtol=1e-8)
        assert np.isclose(d["scale"], rr["scale"], rtol=1e-8)
        assert np.isclose(d["r_sq"], rr["r_sq"], atol=1e-8)
        assert np.isclose(d["dev_expl"], rr["dev_expl"], atol=1e-8)
        assert np.isclose(d["sp_criterion"], rr["sp_criterion"], atol=1e-6)
        assert d["method"] == rr["method"]
        assert np.allclose(d["cov_scaled"], np.asarray(rr["cov_scaled"]).reshape(d["cov_scaled"].shape), rtol=1e-7, atol=1e-9)
        assert np.allclose(d["cov_unscaled"], np.asarray(rr["cov_unscaled"]).reshape(d["cov_unscaled"].shape), rtol=1e-7, atol=1e-9)
        assert np.allclose(d["se"], np.asarray(rr["se"]).reshape(d["se"].shape), rtol=1e-7, atol=1e-9)
        assert np.allclose(d["p_coeff"], np.asarray(rr["p_coeff"]).reshape(d["p_coeff"].shape), rtol=1e-7, atol=1e-9)
        assert np.allclose(d["p_t"], np.asarray(rr["p_t"]).reshape(d["p_t"].shape), rtol=1e-6, atol=1e-7)
        assert np.allclose(d["p_pv"], np.asarray(rr["p_pv"]).reshape(d["p_pv"].shape), rtol=1e-5, atol=1e-8)
        assert np.allclose(d["chi_sq"], np.asarray(rr["chi_sq"]).reshape(d["chi_sq"].shape), rtol=1e-5, atol=1e-6)
        assert np.allclose(d["s_pv"], np.asarray(rr["s_pv"]).reshape(d["s_pv"].shape), rtol=1e-4, atol=1e-6)
        assert np.allclose(d["edf"], np.asarray(rr["edf"]).reshape(d["edf"].shape), rtol=1e-7, atol=1e-8)
        assert np.allclose(d["pTerms_df"], np.asarray(rr["pTerms_df"]).reshape(d["pTerms_df"].shape), rtol=1e-7)
        assert np.allclose(d["pTerms_chi_sq"], np.asarray(rr["pTerms_chi"]).reshape(d["pTerms_chi_sq"].shape), rtol=1e-6, atol=1e-8)
        assert np.allclose(d["pTerms_pv"], np.asarray(rr["pTerms_pv"]).reshape(d["pTerms_pv"].shape), rtol=1e-5, atol=1e-8)
        assert "p_table" in d and "p_terms_table" in d and "pTerms_table" in d and "s_table" in d
        assert d["summary"] == m.summary(**kwargs)

    # Labels/sign fixes and structured accessors.
    text = m.summary()
    assert "-REML =" in text and "\nREML =" not in text
    assert "Scale est. =" in text and "Scale est. (var)" not in text
    assert "Parametric coefficients:" in text
    assert "Approximate significance of smooth terms:" in text
    text_disp = m.summary(dispersion=2)
    assert "z value" in text_disp and "Pr(>|z|)" in text_disp
    assert "Chi.sq" in text_disp
    assert m.summary(structured=True)["rank"] == m.summary_dict()["rank"]
    assert m.summary_tables()["np"] == len(m.coef_)
    # Single-model anova with dispersion/freq reuses the structured summary.
    an_disp = m.anova(dispersion=2)
    assert np.isclose(an_disp["scale"], 2.0)
    assert "z value" in an_disp["summary"]
    # GCV label and Eilers scale label remain intact.
    m_gcv = GAMCore("s(0,bs='cr',k=6)", method="GCV").fit(X, y)
    assert "GCV =" in m_gcv.summary()
    from magli.eilers import LinGAM as EilersLinGAM

    assert "Scale est. (sd)" in EilersLinGAM(k=6).fit(x, y).summary()

def test_predict_terms_order_names_constant_vs_mgcv():
    rng = np.random.default_rng(156)
    n = 80
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    g = np.tile(["a", "b", "c"], 27)[:n]
    y = (
        np.sin(2.0 * np.pi * x)
        + 0.5 * z
        + np.array([0.0, 1.0, -1.0])[np.unique(g, return_inverse=True)[1]]
        + rng.normal(0.0, 0.2, n)
    )
    X = np.column_stack([x, z, g])
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z,
                        g = factor(payload$g), y = payload$y)
        pack <- function(m) {
          pr <- predict(m, type = "terms", se.fit = TRUE)
          pr0 <- predict(m, type = "terms")
          list(fit = unname(as.matrix(pr$fit)),
               se = unname(as.matrix(pr$se.fit)),
               names = colnames(pr$fit),
               constant = attr(pr0, "constant"))
        }
        m1 <- gam(y ~ s(x, bs = "cr", k = 6) + z + g, data = d, method = "REML")
        m2 <- gam(y ~ g + z + s(x, bs = "cr", k = 6), data = d, method = "REML")
        m3 <- gam(y ~ s(x, bs = "cr", k = 6) + z + g - 1, data = d, method = "REML")
        cat(toJSON(list(m1 = pack(m1), m2 = pack(m2), m3 = pack(m3)), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "g": g, "y": y},
    )
    import warnings as _warnings

    cases = [
        ("m1", "s(0,bs='cr',k=6)+l(1)+f(2,coding='dummy')", True,
         ["l(1)", "f(2)", "s(0)"]),
        ("m2", "f(2,coding='dummy')+l(1)+s(0,bs='cr',k=6)", True,
         ["f(2)", "l(1)", "s(0)"]),
        ("m3", "s(0,bs='cr',k=6)+l(1)+f(2,coding='dummy')", False,
         ["l(1)", "f(2)", "s(0)"]),
    ]
    def _const(v):
        if v is None:
            return None
        if isinstance(v, dict):
            return _const(next(iter(v.values()))) if v else None
        if isinstance(v, list):
            return _const(v[0]) if v else None
        return float(v)

    for key, formula, fit_intercept, expected_names in cases:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            m = GAMCore(formula, fit_intercept=fit_intercept, method="REML").fit(X, y)
        fit, se = m.predict(X, type="terms", se_fit=True)
        rr = r[key]
        assert list(fit.names) == expected_names
        assert list(fit.columns) == expected_names
        assert list(se.names) == expected_names
        assert np.allclose(fit, np.asarray(rr["fit"]), atol=1e-5)
        assert np.allclose(se, np.asarray(rr["se"]), atol=1e-4)
        r_const = _const(rr["constant"])
        if fit_intercept:
            assert np.isclose(fit.constant, r_const, atol=1e-6)
            assert np.isclose(fit.constant, m.intercept_, atol=1e-12)
            assert np.isclose(fit.constant, m.coef_[-1], atol=1e-12)
        else:
            assert fit.constant is None and r_const is None
        assert se.constant is None
        assert np.allclose(
            fit.sum(axis=1) + (0.0 if fit.constant is None else fit.constant),
            m.predict(X),
            atol=1e-8,
        )

def test_predict_api_expansion_vc_and_options_vs_mgcv():
    rng = np.random.default_rng(159)
    n = 80
    x = rng.uniform(size=n)
    z = rng.uniform(size=n)
    g = np.tile(["a", "b", "c"], 27)[:n]
    y = (
        np.sin(2.0 * np.pi * x)
        + 0.5 * z
        + np.array([0.0, 1.0, -1.0])[np.unique(g, return_inverse=True)[1]]
        + rng.normal(0.0, 0.2, n)
    )
    X = np.empty((n, 3), dtype=object)
    X[:, 0] = x
    X[:, 1] = z
    X[:, 2] = g
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z,
                        g = factor(payload$g), y = payload$y)
        nd <- d[1:5, ]
        m <- gam(y ~ s(x, bs = "cr", k = 6) + z + g, data = d, method = "REML")
        pr <- predict(m, newdata = nd, se.fit = TRUE)
        pr_u <- predict(m, newdata = nd, se.fit = TRUE, unconditional = TRUE)
        pt <- predict(m, newdata = nd, type = "terms", se.fit = TRUE)
        pt_ex <- predict(m, newdata = nd, type = "terms", se.fit = TRUE,
                         exclude = "s(x)")
        pt_sel <- predict(m, newdata = nd, type = "terms", se.fit = TRUE,
                          terms = "s(x)")
        lp <- predict(m, newdata = nd, type = "lpmatrix")
        pex <- predict(m, newdata = nd, exclude = "s(x)")
        it <- predict(m, newdata = nd, type = "iterms")
        dna <- nd
        dna$x[2] <- NA
        na_pass <- predict(m, newdata = dna)
        na_omit <- predict(m, newdata = dna, na.action = na.omit)
        na_excl <- predict(m, newdata = dna, na.action = na.exclude)
        cat(toJSON(list(
          pred = as.numeric(pr$fit), se = as.numeric(pr$se.fit),
          seu = as.numeric(pr_u$se.fit),
          terms = unname(as.matrix(pt$fit)),
          terms_se = unname(as.matrix(pt$se.fit)),
          terms_ex = unname(as.matrix(pt_ex$fit)),
          terms_ex_se = unname(as.matrix(pt_ex$se.fit)),
          terms_sel = unname(as.matrix(pt_sel$fit)),
          terms_sel_se = unname(as.matrix(pt_sel$se.fit)),
          lp = unname(lp), pex = as.numeric(pex),
          it = unname(as.matrix(it)),
          na_pass = as.numeric(na_pass), na_omit = as.numeric(na_omit),
          na_excl = as.numeric(na_excl), Vc = as.numeric(m$Vc)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": z, "g": g, "y": y},
    )
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m = GAMCore(
            "s(0,bs='cr',k=6)+l(1)+f(2,coding='dummy')", method="REML"
        ).fit(X, y)
    Xn = X[:5].copy()
    pred, se = m.predict(Xn, se_fit=True)
    assert np.allclose(pred, np.asarray(r["pred"]), atol=1e-5)
    assert np.allclose(se, np.asarray(r["se"]), atol=1e-5)
    assert np.allclose(m.predict(Xn, type="link"), pred, atol=1e-12)
    pred_u, se_u = m.predict(Xn, se_fit=True, unconditional=True)
    assert np.allclose(se_u, np.asarray(r["seu"]), atol=1e-5)
    assert np.allclose(pred_u, pred, atol=1e-12)

    # Vc stored and matches mgcv after coefficient permutation.
    assert m.statistics_["Vc"] is not None
    Vc_py = np.asarray(m.statistics_["Vc"])
    Vc_r = np.asarray(r["Vc"]).reshape(Vc_py.shape, order="F")
    perm = [8, 5, 6, 7, 0, 1, 2, 3, 4]
    assert np.allclose(Vc_py[np.ix_(perm, perm)], Vc_r, atol=1e-8)

    # Terms / iterms / exclude / terms selection.
    fit_t, se_t = m.predict(Xn, type="terms", se_fit=True)
    assert np.allclose(fit_t, np.asarray(r["terms"]), atol=1e-5)
    assert np.allclose(se_t, np.asarray(r["terms_se"]), atol=1e-5)
    assert list(fit_t.names) == ["l(1)", "f(2)", "s(0)"]
    fit_ex, se_ex = m.predict(Xn, type="terms", se_fit=True, exclude="s(0)")
    assert np.allclose(fit_ex, np.asarray(r["terms_ex"]), atol=1e-5)
    assert np.allclose(se_ex, np.asarray(r["terms_ex_se"]), atol=1e-5)
    assert list(fit_ex.names) == ["l(1)", "f(2)"]
    fit_sel, se_sel = m.predict(Xn, type="terms", se_fit=True, terms="s(0)")
    assert np.allclose(fit_sel, np.asarray(r["terms_sel"]), atol=1e-5)
    assert np.allclose(se_sel, np.asarray(r["terms_sel_se"]), atol=1e-5)
    assert list(fit_sel.names) == ["s(0)"]
    it = m.predict(Xn, type="iterms")
    assert np.allclose(it, np.asarray(r["it"]), atol=1e-5)
    assert list(it.names) == ["l(1)", "f(2)", "s(0)"]
    pex = m.predict(Xn, exclude="s(0)")
    assert np.allclose(pex, np.asarray(r["pex"]), atol=1e-5)

    # lpmatrix: shape/values match mgcv after coefficient permutation and
    # multiply magli coef_ exactly.
    lp = m.predict(Xn, type="lpmatrix")
    assert lp.shape == (5, len(m.coef_))
    assert np.allclose(lp[:, perm], np.asarray(r["lp"]).reshape(5, 9, order="F"), atol=1e-8)
    assert np.allclose(lp @ m.coef_, pred, atol=1e-10)
    assert len(lp.names) == lp.shape[1]

    # se_with_mean includes intercept covariance in term SEs.
    fit_m, se_m = m.predict(Xn, type="terms", se_fit=True, se_with_mean=True)
    assert np.allclose(fit_m, fit_t)
    assert np.all(np.isfinite(se_m))
    assert np.max(np.abs(se_m - se_t)) > 1e-4
    # alias accepted
    _, se_alias = m.predict(Xn, type="terms", se_fit=True, seWithMean=True)
    assert np.allclose(se_alias, se_m)

    # NA handling.
    dna = Xn.copy()
    dna[1, 0] = np.nan
    na_pass = m.predict(dna)
    r_na_pass = r["na_pass"] if isinstance(r["na_pass"], list) else [r["na_pass"]]
    r_na_pass = np.array(
        [np.nan if v in ("NA", None) else float(v) for v in r_na_pass]
    )
    assert np.isnan(na_pass[1])
    assert np.allclose(na_pass[[0, 2, 3, 4]], r_na_pass[[0, 2, 3, 4]], atol=1e-5)
    na_omit = m.predict(dna, na_action="omit")
    assert np.allclose(na_omit, np.asarray(r["na_omit"]), atol=1e-5)
    na_excl = m.predict(dna, na_action="exclude")
    assert np.allclose(na_excl, np.asarray(r["na_excl"]), atol=1e-5)
    assert m.predict(dna, type="terms", na_action="omit").shape == (4, 3)
    assert m.predict(dna, type="lpmatrix", na_action="omit").shape == (4, len(m.coef_))

    # Additive offset support.
    off = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.allclose(m.predict(Xn, offset=off), pred + off, atol=1e-12)

    # Fixed-sp model has no Vc; unconditional warns and falls back to Vp.
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        mf = GAMCore("s(0,bs='cr',k=6,sp=0.5)", method="REML").fit(X[:, :1], y)
    assert mf.statistics_["Vc"] is None
    with pytest.warns(UserWarning, match="uncorrected|corrected covariance|not available"):
        _, se_f = mf.predict(X[:5, :1], se_fit=True, unconditional=True)
    _, se_f0 = mf.predict(X[:5, :1], se_fit=True)
    assert np.allclose(se_f, se_f0)


def test_accessors_diagnostics_and_sp_vcov_vs_mgcv():
    rng = np.random.default_rng(38)
    n = 100
    x0 = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    z = rng.normal(size=n)
    g = np.tile(["a", "b", "c"], 34)[:n]
    gi = np.unique(g, return_inverse=True)[1]
    y = (
        2.0 * np.sin(2.0 * np.pi * x0)
        + 1.5 * np.sin(2.0 * np.pi * x1)
        + 0.5 * z
        + np.array([0.0, 0.7, -0.4])[gi]
        + rng.normal(0.0, 0.2, n)
    )
    w = rng.uniform(0.5, 2.0, n)
    X = np.empty((n, 4), dtype=object)
    X[:, 0] = x0
    X[:, 1] = x1
    X[:, 2] = g
    X[:, 3] = z
    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1,
                        g = factor(payload$g), z = payload$z,
                        y = payload$y, w = payload$w)
        m <- gam(y ~ s(x0, bs = "cr", k = 6) + s(x1, bs = "cr", k = 6) +
                   z + g, data = d, weights = w, method = "REML")
        cc <- concurvity(m)
        cc2 <- concurvity(m, full = FALSE)
        mf <- gam(y ~ s(x0, bs = "cr", k = 6, sp = 1), data = d,
                  weights = w, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)),
          resid = as.numeric(residuals(m)),
          resp = as.numeric(residuals(m, type = "response")),
          work = as.numeric(residuals(m, type = "working")),
          pear = as.numeric(residuals(m, type = "pearson")),
          scaled = as.numeric(residuals(m, type = "scaled.pearson")),
          dev = deviance(m), nobs = nobs(m), dfres = df.residual(m),
          hat = as.numeric(m$hat), cooks = as.numeric(cooks.distance(m)),
          Vp = unname(vcov(m)), Ve = unname(vcov(m, freq = TRUE)),
          Vc = unname(vcov(m, unconditional = TRUE)),
          Vd = unname(vcov(m, dispersion = 2.5)),
          Vs = unname(vcov(m, sandwich = TRUE)),
          Vsf = unname(vcov(m, sandwich = TRUE, freq = TRUE)),
          X = unname(model.matrix(m)),
          cc = unname(cc), cc_cols = colnames(cc),
          ccw = unname(cc2$worst), cco = unname(cc2$observed),
          cce = unname(cc2$estimate),
          spvcov = unname(sp.vcov(m)), spvcov0 = unname(sp.vcov(m, reg = 0)),
          spvcov_fixed = unname(sp.vcov(mf)),
          hess = unname(m$outer.info$hess)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "g": g, "z": z, "y": y, "w": w},
    )
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m = GAMCore(
            "s(0,bs='cr',k=6)+s(1,bs='cr',k=6)+l(3)+f(2,coding='dummy')",
            method="REML",
        ).fit(X, y, weights=w)
        mf = GAMCore("s(0,bs='cr',k=6,sp=1.0)", method="REML").fit(
            x0.reshape(-1, 1), y, weights=w
        )

    assert np.allclose(m.fitted(), np.asarray(r["fit"]), atol=1e-5)
    assert np.allclose(m.residuals(), np.asarray(r["resid"]), atol=1e-5)
    assert np.allclose(m.residuals("response"), np.asarray(r["resp"]), atol=1e-5)
    assert np.allclose(m.residuals("working"), np.asarray(r["work"]), atol=1e-5)
    assert np.allclose(m.residuals("pearson"), np.asarray(r["pear"]), atol=1e-5)
    assert np.allclose(m.residuals("scaled.pearson"), np.asarray(r["scaled"]), atol=1e-4)
    assert np.isclose(m.deviance(), r["dev"], rtol=1e-6)
    assert m.nobs() == r["nobs"]
    assert np.isclose(m.df_residual(), r["dfres"], atol=1e-4)
    assert np.allclose(m.influence(), np.asarray(r["hat"]), atol=1e-5)
    assert np.allclose(m.cooks_distance(), np.asarray(r["cooks"]), atol=1e-5)

    # Coefficient order permutation: mgcv [intercept, l, f, smooths] vs
    # magli [smooths, l, f, intercept].
    perm = [13, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    for key, vc in (
        ("Vp", m.vcov()),
        ("Ve", m.vcov(freq=True)),
        ("Vc", m.vcov(unconditional=True)),
        ("Vd", m.vcov(dispersion=2.5)),
        ("Vs", m.vcov(sandwich=True)),
        ("Vsf", m.vcov(sandwich=True, freq=True)),
    ):
        rr = np.asarray(r[key]).reshape(vc.shape, order="F")
        assert np.allclose(vc[np.ix_(perm, perm)], rr, atol=1e-4)
    Xmm = m.model_matrix()
    assert Xmm.shape == (n, 14)
    assert np.allclose(
        Xmm[:, perm], np.asarray(r["X"]).reshape(n, 14, order="F"), atol=1e-10
    )
    assert np.allclose(Xmm @ m.coef_, m.predict(X), atol=1e-10)

    # Concurvity full and pairwise matrices match mgcv 1.9.4.
    cc = m.concurvity()
    assert cc.shape == (3, 3)
    assert tuple(cc.rows) == ("worst", "observed", "estimate")
    assert list(cc.columns) == ["para", "s(0)", "s(1)"]
    assert np.allclose(cc, np.asarray(r["cc"]), atol=1e-4)
    ccf = m.concurvity(full=False)
    for key, rkey in (
        ("worst", "ccw"),
        ("observed", "cco"),
        ("estimate", "cce"),
    ):
        rr = np.asarray(r[rkey]).reshape(3, 3, order="F")
        assert np.allclose(ccf[key], rr, atol=1e-4)

    # sp.vcov matches mgcv 1.9.4 (including the final log-scale block).
    assert m.statistics_["optimizer"]["hess"] is not None
    assert np.allclose(
        m.statistics_["optimizer"]["hess"],
        np.asarray(r["hess"]).reshape(3, 3, order="F"),
        atol=1e-4,
    )
    sv = m.sp_vcov()
    assert sv.shape == (3, 3)
    assert np.allclose(sv, np.asarray(r["spvcov"]).reshape(3, 3, order="F"), atol=1e-4)
    assert np.allclose(
        m.sp_vcov(reg=0.0),
        np.asarray(r["spvcov0"]).reshape(3, 3, order="F"),
        atol=1e-4,
    )
    sv_fixed = mf.sp_vcov()
    assert sv_fixed.shape == (1, 1)
    assert np.allclose(sv_fixed.ravel(), np.asarray(r["spvcov_fixed"]), rtol=1e-5)

    # check() summary now carries gam.check-style convergence diagnostics.
    chk = m.check(X, y, n_rep=20, seed=0)
    summary = chk["summary"]
    assert "Method: REML" in summary and "Optimizer:" in summary
    assert "full convergence" in summary
    assert "Gradient range" in summary and "Hessian positive definite" in summary
    assert "Model rank = 14 / 14" in summary
    assert "Basis dimension (k) checking results" in summary
    assert chk["method"] == "REML"
    assert chk["rank"] == 14

    # plot_diagnostics uses weighted residuals and mgcv gam.check panel order.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = m.plot_diagnostics(X, y)
    assert axes[0].get_title() == "Normal Q-Q"
    assert axes[1].get_title() == "Resids vs. linear pred."
    assert axes[1].get_xlabel() == "linear predictor"
    assert axes[1].get_ylabel() == "residuals"
    assert axes[2].get_title() == "Histogram of residuals"
    assert "Response vs. Fitted Values" in axes[3].get_title()
    assert np.allclose(
        axes[1].collections[0].get_offsets()[:, 1],
        np.sqrt(w) * (y - m.fitted()),
        atol=1e-10,
    )
    plt.close(fig)
    fig2, _ = m.plot_diagnostics(X, y, weights=np.ones(n))
    plt.close(fig2)


def test_accessors_zero_weights_and_eilers_vs_mgcv():
    rng = np.random.default_rng(39)
    n = 70
    x0 = rng.uniform(size=n)
    x1 = rng.uniform(size=n)
    y = np.sin(2.0 * np.pi * x0) + 0.8 * np.cos(2.0 * np.pi * x1) + rng.normal(0.0, 0.15, n)
    w = np.ones(n)
    w[:6] = 0.0
    X = np.column_stack([x0, x1])
    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y, w = payload$w)
        m <- gam(y ~ s(x0, bs = "cr", k = 6) + s(x1, bs = "cr", k = 6),
                 data = d, weights = w, method = "REML")
        cat(toJSON(list(
          fit = as.numeric(fitted(m)), work = as.numeric(residuals(m, type = "working")),
          resp = as.numeric(residuals(m, type = "response")),
          devres = as.numeric(residuals(m)),
          nobs = nobs(m), dfres = df.residual(m), dev = deviance(m),
          hat = as.numeric(m$hat), cooks = as.numeric(cooks.distance(m)),
          Vp = unname(vcov(m))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "y": y, "w": w},
    )
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m = GAMCore("s(0,bs='cr',k=6)+s(1,bs='cr',k=6)", method="REML").fit(
            X, y, weights=w
        )
    def _num(v):
        if isinstance(v, list):
            return np.array([np.nan if x in ("NA", None) else float(x) for x in v])
        return np.nan if v in ("NA", None) else float(v)

    assert np.allclose(m.fitted(), _num(r["fit"]), atol=1e-5)
    assert np.all(np.isnan(m.residuals("working")[:6]))
    assert np.allclose(m.residuals("working")[6:], _num(r["work"])[6:], atol=1e-5)
    assert np.allclose(m.residuals("response"), _num(r["resp"]), atol=1e-5)
    assert np.allclose(m.residuals(), _num(r["devres"]), atol=1e-5)
    assert m.nobs() == r["nobs"]
    assert np.isclose(m.df_residual(), r["dfres"], atol=1e-4)
    assert np.isclose(m.deviance(), r["dev"], rtol=1e-6)
    assert np.allclose(m.influence(), np.asarray(r["hat"]), atol=1e-5)
    assert np.allclose(m.cooks_distance(), np.asarray(r["cooks"]), atol=1e-5)

    # Eilers backend exposes the same accessor surface.
    from magli.eilers import GAMCore as EilersCore

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        me = EilersCore("s(0,k=6)+s(1,k=6)").fit(X, y, weights=w)
    assert me.fitted().shape == (n,)
    assert me.residuals().shape == (n,)
    assert np.allclose(me.residuals("working")[:6], np.nan, equal_nan=True)
    assert me.influence().shape == (n,)
    assert me.cooks_distance().shape == (n,)
    assert me.nobs() == int(np.sum(w > 0))
    assert me.vcov().shape == (len(me.coef_), len(me.coef_))
    assert me.sp_vcov() is None
    assert me.concurvity().shape[0] == 3


def test_small_p_tail_imhof_tight_r_fallback_and_extreme_stability():
    """Item 39/DG10: accurate Imhof small tails vs tight-tolerance mgcv Davies."""
    from scipy import stats as scipy_stats

    from magli.wood._tests import _liu2, _psum_chisq

    r = run_r(
        """
        suppressWarnings({
          out <- list(
            eq30_def = psum.chisq(30, rep(1, 5)),
            eq30_tight = psum.chisq(30, rep(1, 5), tol = 1e-12),
            eq50_def = psum.chisq(50, rep(1, 5)),
            eq50_tight = psum.chisq(50, rep(1, 5), tol = 1e-12),
            gen25_def = psum.chisq(25, c(1, 0.8, 0.5)),
            gen25_tight = psum.chisq(25, c(1, 0.8, 0.5), tol = 1e-10),
            liu_pos = mgcv:::liu2(2.0, c(1.0, 0.8, 0.5), c(1, 1, 1))
          )
        })
        cat(toJSON(out, digits = 15, auto_unbox = TRUE))
        """
    )

    # Equal-lambda sums reduce to exact chi-square distributions.
    lam_eq = np.ones(5)
    df_eq = np.ones(5)
    for x in (10.0, 20.0, 30.0, 50.0, 100.0, 200.0):
        p = _psum_chisq(x, lam_eq, df_eq)
        exact = float(scipy_stats.chi2.sf(x, 5))
        assert np.isclose(p, exact, rtol=1e-8, atol=1e-14)

    # mgcv's default Davies tolerance (2e-5) truncates/loses accuracy in the
    # tail, whereas tight-tolerance Davies matches the accurate Imhof value.
    assert r["eq50_def"] == 0.0 and r["eq50_tight"] > 0.0
    assert abs(r["eq30_def"] - r["eq30_tight"]) / r["eq30_tight"] > 1e-2
    assert np.isclose(_psum_chisq(30.0, lam_eq, df_eq), r["eq30_tight"], rtol=1e-7)
    assert np.isclose(_psum_chisq(50.0, lam_eq, df_eq), r["eq50_tight"], rtol=1e-6)
    lam_gen = np.array([1.0, 0.8, 0.5])
    df_gen = np.ones(3)
    p_gen = _psum_chisq(25.0, lam_gen, df_gen)
    assert np.isclose(p_gen, r["gen25_tight"], rtol=1e-6)
    assert abs(r["gen25_def"] - r["gen25_tight"]) / r["gen25_tight"] > 1e-2

    # Liu fallback matches mgcv for positive lambdas and stays finite in the
    # extreme tail; Imhof p-values are finite, bounded, and monotone.
    assert np.isclose(_liu2(2.0, lam_gen, df_gen), r["liu_pos"], atol=1e-12)
    xs = np.concatenate([np.linspace(0.0, 60.0, 121), [80.0, 100.0, 200.0, 500.0, 1000.0]])
    ps = np.array([_psum_chisq(float(x), lam_gen, df_gen) for x in xs])
    assert np.all(np.isfinite(ps))
    assert np.all((ps >= 0.0) & (ps <= 1.0))
    assert np.all(np.diff(ps) <= 1e-15)
    assert ps[0] == 1.0 and ps[-1] < 1e-100
    assert np.isclose(_psum_chisq(100.0, lam_gen, df_gen), _liu2(100.0, lam_gen, df_gen), rtol=1e-10)

    # Mixed negative-lambda F-approximation calls (x=0) stay stable and
    # decrease with the statistic.
    f_ps = []
    for stat in (1.0, 5.0, 20.0, 50.0, 100.0):
        lam_f = np.append(np.array([0.5, 0.3, 0.1]), -stat / 20.0)
        df_f = np.append(np.ones(3), 20.0)
        p_f = _psum_chisq(0.0, lam_f, df_f)
        assert np.isfinite(p_f) and 0.0 <= p_f <= 1.0
        f_ps.append(p_f)
    assert all(f_ps[i] >= f_ps[i + 1] - 1e-15 for i in range(len(f_ps) - 1))
    assert f_ps[0] > f_ps[-1]
    assert np.isfinite(_liu2(1e6, lam_gen, df_gen))
    assert _liu2(1e6, lam_gen, df_gen) == 0.0


def test_item40_validation_api_cleanup_vs_mgcv():
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM

    rng = np.random.default_rng(140)
    n = 60
    x = np.linspace(0.0, 1.0, n)
    X2 = np.column_stack([x, rng.uniform(size=n)])
    y = np.sin(2.0 * np.pi * x) + 0.2 * X2[:, 1] + rng.normal(0.0, 0.1, n)

    # Mixed-type factor/random-effect columns raise a clear ValueError.
    X_mix = np.array([[1], ["a"], [2], ["b"], [1], ["a"]], dtype=object)
    y_mix = np.arange(6.0)
    for fn in (
        lambda: GAMCore("f(0,coding='dummy')").fit(X_mix, y_mix),
        lambda: EilersCore("f(0)").fit(X_mix, y_mix),
        lambda: GAMCore("s(0,bs='re')").fit(X_mix, y_mix),
    ):
        with pytest.raises(ValueError, match=r"mixed|uniformly typed|unorderable"):
            fn()

    # String booleans are rejected rather than silently truthy; 0/1 fit_intercept
    # remains accepted for backwards compatibility.
    for bad in ("False", "True", "0", 1):
        with pytest.raises(ValueError, match="boolean"):
            GAMCore("s(0)", select=bad)
    for bad in ("False", "True", "0", 2, 0.5):
        with pytest.raises(ValueError, match="boolean"):
            GAMCore("s(0)", fit_intercept=bad)
        with pytest.raises(ValueError, match="boolean"):
            EilersCore("s(0)", fit_intercept=bad)
    assert GAMCore("s(0)", fit_intercept=1).fit_intercept is True
    assert EilersCore("s(0)", fit_intercept=0).fit_intercept is False
    with pytest.raises(ValueError, match="fx must be a boolean"):
        GAMCore("s(0,fx='False')")
    from magli.wood._terms import _WoodSplineTerm

    with pytest.raises(ValueError, match="boolean"):
        _WoodSplineTerm(0, select="False")
    with pytest.raises(ValueError, match="boolean"):
        _WoodSplineTerm(0, absorb_cons="False")

    # Out-of-range feature indices are validated at fit/gridsearch/predict.
    for formula in (
        "s(2,bs='cr',k=4)", "l(2)", "f(2,coding='dummy')",
        "te(0,2,bs='cr',k=3)", "s(0,by=2,bs='cr',k=4)",
    ):
        with pytest.raises(ValueError, match="out of range"):
            GAMCore(formula, method="REML").fit(X2, y)
    for formula in ("s(2,n_splines=4)", "l(2)", "f(2,coding='dummy')", "te(0,2,n_splines=4)"):
        with pytest.raises(ValueError, match="out of range"):
            EilersCore(formula).fit(X2, y)
    with pytest.raises(ValueError, match="out of range"):
        GAMCore("s(2,bs='cr',k=4)").gridsearch(X2, y, n_splines=[4, 5])
    with pytest.raises(ValueError, match="out of range"):
        EilersCore("s(2,n_splines=4)").gridsearch(X2, y, n_splines=[4, 5])
    m_use = GAMCore("s(0,bs='cr',k=5)", method="REML").fit(X2, y)
    m_use1 = GAMCore("s(1,bs='cr',k=5)", method="REML").fit(X2, y)
    with pytest.raises(ValueError, match="Expected at least 2 features"):
        m_use1.predict(X2[:, 1:2])
    # Unused training columns do not block prediction/partial dependence.
    assert np.allclose(m_use.predict(X2[:, :1]), m_use.predict(X2), atol=1e-12)
    assert np.allclose(
        m_use.model_matrix(X2[:, :1]) @ m_use.coef_, m_use.predict(X2[:, :1]), atol=1e-12
    )
    assert np.allclose(
        m_use.partial_dependence(0, x[:5]), m_use.partial_dependence(0, X2[:5]), atol=1e-12
    )

    # Single-level categorical bs='re' is degenerate (mgcv factor errors) and
    # now raises a clear ValueError instead of fitting a collinear model.
    for single in (np.zeros(n), np.array(["a"] * n)):
        with pytest.raises(ValueError, match="at least 2 levels"):
            GAMCore("s(0,bs='re')", method="REML").fit(single.reshape(-1, 1), y)
        with pytest.raises(ValueError, match="at least 2 levels"):
            LinGAM(bs="re", method="REML").fit(single, y)

    # Fixed/free sp reporting: statistics_['sp'] matches mgcv m$sp (free only,
    # numeric(0) when fixed), while full_sp keeps all penalty values.
    y_mix = y + 1.5 * np.sin(2.0 * np.pi * X2[:, 1])
    r = run_r(
        """
        d <- data.frame(x = payload$x, z = payload$z, y = payload$y, ym = payload$ym)
        m_fix <- gam(y ~ s(x, bs = "cr", k = 6, sp = 0.5), data = d, method = "REML")
        m_mix <- gam(ym ~ s(x, bs = "cr", k = 6, sp = 0.5) + s(z, bs = "cr", k = 6),
                     data = d, method = "REML")
        m_fx <- gam(y ~ s(x, bs = "cr", k = 6, fx = TRUE), data = d, method = "REML")
        cat(toJSON(list(
          fix_sp = as.numeric(m_fix$sp), fix_full = as.numeric(m_fix$full.sp),
          mix_sp = as.numeric(m_mix$sp), mix_full = as.numeric(m_mix$full.sp),
          fx_sp = as.numeric(m_fx$sp)
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "z": X2[:, 1], "y": y, "ym": y_mix},
    )
    m_fix = GAMCore("s(0,bs='cr',k=6,sp=0.5)", method="REML").fit(X2[:, :1], y)
    assert m_fix.statistics_["sp"] == []
    assert np.allclose(m_fix.statistics_["full_sp"], r["fix_full"])
    assert len(r["fix_sp"]) == 0
    m_fx = GAMCore("s(0,bs='cr',k=6,fx=True)", method="REML").fit(X2[:, :1], y)
    assert m_fx.statistics_["sp"] == []
    assert len(r["fx_sp"]) == 0
    m_mix = GAMCore("s(0,bs='cr',k=6,sp=0.5)+s(1,bs='cr',k=6)", method="REML").fit(X2, y_mix)
    assert np.allclose(m_mix.statistics_["sp"], np.atleast_1d(r["mix_sp"]), rtol=1e-3)
    assert np.allclose(m_mix.statistics_["full_sp"], np.atleast_1d(r["mix_full"]), rtol=1e-3)
    lf = LinGAM(k=8, bs="cr", sp=0.5, method="REML").fit(x, y)
    assert lf.statistics_["sp"] == [] and np.allclose(lf.statistics_["full_sp"], [0.5])

    # LinGAM.lam: None before fit, estimated after fit, assignment resets fit.
    lm = LinGAM(k=8, bs="cr", method="REML")
    assert lm.lam is None
    lm.fit(x, y)
    assert np.isfinite(lm.lam)
    assert np.isclose(lm.lam, lm.statistics_["sp"][0])
    lm.predict(x[:5])
    lm.lam = 0.5
    assert not lm.is_fitted and lm.lam == 0.5
    lm.fit(x, y)
    assert lm.lam == 0.5
    assert lm.statistics_["sp"] == []
    assert np.all(np.isfinite(lm.predict(x[:5])))
    lm.lam = None
    assert not lm.is_fitted and lm.lam is None
    el = EilersLinGAM(n_splines=8, lam=1.0).fit(x, y)
    el.lam = 2.0
    assert not el.is_fitted and el.lam == 2.0

    # partial_dependence returns raw contributions (not re-centered for
    # unabsorbed by= terms), and LinGAM docs list bs='re'.
    m_by = GAMCore("s(0,by=1,bs='cr',k=6)", method="REML").fit(X2, y)
    pdep = m_by.partial_dependence(0, X2)
    terms_pred = m_by.predict(X2, type="terms")
    assert np.allclose(pdep, terms_pred[:, 0], atol=1e-12)
    assert abs(float(np.mean(pdep))) > 1e-3
    doc = GAMCore.partial_dependence.__doc__ or ""
    assert "raw term contribution" in doc and "not re-centered" in doc
    assert "'re'" in (LinGAM.__doc__ or "")


def test_item41_method_semantics_aliases_gridsearch_and_lingam_intercept():
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM
    from magli.wood import fit_wood_engine

    rng = np.random.default_rng(141)
    n = 70
    x = np.linspace(0.0, 1.0, n)
    z = rng.uniform(size=n)
    X = np.column_stack([x, z])
    y = np.sin(2.0 * np.pi * x) + 0.3 * z + rng.normal(0.0, 0.15, n)
    _ = rng.normal(0.0, 0.15, n)

    # Default method is documented REML (diverging from mgcv's GCV.Cp default).
    r = run_r(
        """
        d <- data.frame(x = payload$x, y = payload$y)
        m_def <- gam(y ~ s(x, bs = "cr", k = 6), data = d)
        m_reml <- gam(y ~ s(x, bs = "cr", k = 6), data = d, method = "REML")
        cat(toJSON(list(
          def_method = m_def$method, reml_method = m_reml$method,
          def_fit = as.numeric(fitted(m_def)), reml_fit = as.numeric(fitted(m_reml))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x": x, "y": y},
    )
    assert r["def_method"] == "GCV"
    m_default = GAMCore("s(0,bs='cr',k=6)").fit(X, y)
    m_reml = GAMCore("s(0,bs='cr',k=6)", method="REML").fit(X, y)
    m_gcv = GAMCore("s(0,bs='cr',k=6)", method="GCV.Cp").fit(X, y)
    assert m_default.method == "REML"
    assert m_default.statistics_["method"] == "REML"
    assert np.allclose(m_default.predict(X), m_reml.predict(X), atol=1e-10)
    assert not np.allclose(m_default.predict(X), np.asarray(r["def_fit"]), atol=1e-4)
    assert "default='REML'" in (GAMCore.__doc__ or "")
    assert "GCV.Cp" in (GAMCore.__doc__ or "")

    # Case-insensitive aliases and canonical reporting; unsupported methods
    # raise clear ValueErrors (including fit_wood_engine).
    for meth in ("GCV.Cp", "GCV", "gcv.cp", "gcv"):
        mg = GAMCore("s(0,bs='cr',k=6)", method=meth).fit(X, y)
        assert mg.method == "GCV.CP"
        assert mg.statistics_["method"] == "GCV.CP"
        assert np.allclose(mg.predict(X), m_gcv.predict(X), atol=1e-10)
    for meth in ("reml", "REML"):
        mr = GAMCore("s(0,bs='cr',k=6)", method=meth).fit(X, y)
        assert mr.method == "REML" and mr.statistics_["method"] == "REML"
    for meth in ("ml", "ML"):
        mm = GAMCore("s(0,bs='cr',k=6)", method=meth).fit(X, y)
        assert mm.method == "ML" and mm.statistics_["method"] == "ML"
    for bad in ("GACV.Cp", "NCV", "UBRE", "foo", "", None, 1):
        with pytest.raises(ValueError):
            GAMCore("s(0)", method=bad)
        with pytest.raises(ValueError):
            LinGAM(method=bad)
    with pytest.raises(ValueError, match="Unknown method"):
        fit_wood_engine(np.column_stack([np.ones(n), x]), y, [np.zeros((2, 2))], method="GACV.Cp")
    m_lin_alias = LinGAM(k=6, bs="cr", method="gcv").fit(x, y)
    assert m_lin_alias.method == "GCV.CP"

    # Wood GAMCore.gridsearch always ranks candidate k configurations by GCV,
    # even when continuous smoothing estimation uses REML.
    X2 = np.column_stack([x, rng.uniform(size=n)])
    y2 = np.sin(2.0 * np.pi * x) + 0.4 * np.sin(2.0 * np.pi * X2[:, 1]) + rng.normal(0.0, 0.12, n)
    gs = GAMCore("s(0,bs='cr') + s(1,bs='cr')", method="REML").gridsearch(
        X2, y2, n_splines=[[4, 6, 8], [4, 6]]
    )
    direct = [
        GAMCore(f"s(0,bs='cr',k={k0}) + s(1,bs='cr',k={k1})", method="REML").fit(X2, y2)
        for k0 in (4, 6, 8)
        for k1 in (4, 6)
    ]
    best_gcv = min(direct, key=lambda mm: mm.statistics_["GCV"])
    assert (gs._terms[0].k, gs._terms[1].k) == (
        best_gcv._terms[0].k, best_gcv._terms[1].k
    )
    assert gs.statistics_["method"] == "REML"
    assert "ranked by their GCV score" in (GAMCore.gridsearch.__doc__ or "")

    # Wood LinGAM.gridsearch criterion: fixed-k positive lam uses REML score;
    # varying k or including lam=0 uses GCV (documented and explicit).
    xl = np.linspace(0.0, 1.0, 60)
    yl = np.sin(2.0 * np.pi * xl) + rng.normal(0.0, 0.2, 60)
    lams_pos = [0.1, 1.0, 10.0]
    gs_pos = LinGAM(k=8, bs="cr", method="REML").gridsearch(xl, yl, lam=lams_pos)
    direct_pos = [LinGAM(k=8, bs="cr", sp=s, method="REML").fit(xl, yl) for s in lams_pos]
    assert gs_pos.lam == lams_pos[int(np.argmin([m.statistics_["score"] for m in direct_pos]))]
    lams_zero = [0.0, 0.1, 1.0, 10.0]
    gs_zero = LinGAM(k=8, bs="cr", method="REML").gridsearch(xl, yl, lam=lams_zero)
    direct_zero = [LinGAM(k=8, bs="cr", sp=s, method="REML").fit(xl, yl) for s in lams_zero]
    assert gs_zero.lam == lams_zero[int(np.argmin([m.statistics_["GCV"] for m in direct_zero]))]
    assert gs_zero.lam > 0.0
    gs_k = LinGAM(bs="cr", method="REML").gridsearch(xl, yl, n_splines=[5, 7, 9])
    direct_k = [LinGAM(k=k, bs="cr", method="REML").fit(xl, yl) for k in (5, 7, 9)]
    assert gs_k.k == (5, 7, 9)[int(np.argmin([m.statistics_["GCV"] for m in direct_k]))]
    assert "criterion" in (LinGAM.gridsearch.__doc__ or "").lower()
    assert "lam=0" in (LinGAM.gridsearch.__doc__ or "")

    # LinGAM fit_intercept matches GAMCore(fit_intercept=False) on both backends.
    for Cls, GCls, kwargs, gformula in (
        (LinGAM, GAMCore, dict(k=6, bs="cr"), "s(0,k=6,bs='cr')"),
        (EilersLinGAM, EilersCore, dict(n_splines=6), "s(0,n_splines=6)"),
    ):
        with pytest.raises(ValueError, match="boolean"):
            Cls(fit_intercept="False")
        m_ni = Cls(fit_intercept=False, **kwargs).fit(x, y)
        g_ni = GCls(gformula, fit_intercept=False).fit(X, y)
        assert m_ni.fit_intercept is False and m_ni.intercept_ == 0.0
        assert len(m_ni.coef_) == len(g_ni.coef_)
        assert np.allclose(m_ni.predict(x), g_ni.predict(X), atol=1e-10)
        m_wi = Cls(fit_intercept=True, **kwargs).fit(x, y)
        assert m_wi.fit_intercept is True and len(m_wi.coef_) == len(g_ni.coef_) + 1
        # gridsearch preserves fit_intercept=False
        gs_ni = Cls(fit_intercept=False, **kwargs).gridsearch(
            x, y, n_splines=[6, 8]
        )
        assert gs_ni.fit_intercept is False
        assert np.all(np.isfinite(gs_ni.predict(x)))
        assert "univariate" in (Cls.__doc__ or "").lower()


def test_item42_documentation_contract_corrections():
    from pathlib import Path as _Path

    root = _Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    quick = (root / "docs" / "quickstart.rst").read_text(encoding="utf-8")
    math_wood = (root / "docs" / "math" / "wood.rst").read_text(encoding="utf-8")

    assert "Gaussian identity-link" in readme
    assert "Non-Gaussian families/links" in readme
    assert "offset" in readme.lower() and "UBRE" in readme and "ML" in readme
    assert "offset" in quick.lower() and "UBRE" in quick and "method='ML'" in quick
    assert "offsets" in math_wood.lower() and "UBRE" in math_wood and "U_r" in math_wood
    assert "Intentional Differences from R" in readme
    for note in ("Zero weights", "No-intercept models", "`cs` shrinkage", "2000 deterministic", "`sp=0` / `fx=True`", "Optimizer", "Near-collinearity"):
        assert note in readme
    assert "automatically substitutes shrinkage bases" not in quick
    assert "H = U0 U0^T" in quick and "does not substitute shrinkage bases" in quick
    assert ".names" in quick and ".columns" in quick and ".constant" in quick
    assert "Combining them is collinear" not in quick
    assert "absorb_constraints" not in math_wood
    assert "absorb_sum_to_zero_constraint" in math_wood
    assert "_precompute_penalty_structure" not in math_wood
    assert "_setup_penalties" in math_wood
    assert "Initial bounds are" in math_wood and "[-15, 25]" in math_wood and "[-150, 150]" in math_wood
    assert "canonical (constant, centered-linear)" in math_wood
    assert "2000 deterministic" in math_wood
    assert "fit_intercept=False" in math_wood
    assert "'re'" in (LinGAM.__doc__ or "")


def test_item43_offset_support_vs_mgcv():
    from magli.eilers import GAMCore as EilersCore
    from magli.eilers import LinGAM as EilersLinGAM

    rng = np.random.default_rng(143)
    n = 120
    x = rng.uniform(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    off = 1.5 * x - 0.7 * z + 2.0
    y = np.sin(2.0 * np.pi * x) + 0.8 * z + off + rng.normal(0.0, 0.3, n)
    w = rng.uniform(0.5, 2.5, n)
    w0 = w.copy()
    w0[:10] = 0.0
    X = np.column_stack([x, z, off])
    X_new = np.column_stack(
        [np.linspace(0.1, 0.9, 5), np.linspace(-1.0, 1.0, 5), np.array([1.0, 2.0, 3.0, 4.0, 5.0])]
    )

    r = run_r(
        """
        df <- data.frame(x = payload$x, z = payload$z, off = payload$off, y = payload$y)
        nd <- data.frame(x = payload$x_new, z = payload$z_new, off = payload$off_new)
        w <- payload$w; w0 <- payload$w0
        dump_m <- function(m, nd) {
          s <- summary(m)
          pr <- predict(m, newdata = nd, type = "response", se.fit = TRUE)
          pt <- predict(m, newdata = nd, type = "terms", se.fit = TRUE)
          pt0 <- predict(m, newdata = nd, type = "terms")
          lp <- predict(m, newdata = nd, type = "lpmatrix")
          kc <- mgcv::k.check(m)
          list(
            fitted = as.numeric(fitted(m)),
            coef = as.numeric(coef(m)),
            sp = as.numeric(m$sp),
            edf = sum(m$edf),
            edf1 = sum(m$edf1),
            edf2 = if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            scale = m$sig2,
            score = as.numeric(m$gcv.ubre),
            deviance = m$deviance,
            null_deviance = m$null.deviance,
            dev_expl = s$dev.expl,
            r_sq = s$r.sq,
            logLik = as.numeric(logLik(m)),
            aic = AIC(m),
            bic = BIC(m),
            p_t = as.numeric(s$p.t),
            s_stat = as.numeric(s$chi.sq),
            res_dev = as.numeric(residuals(m, type = "deviance")),
            res_resp = as.numeric(residuals(m, type = "response")),
            p_resp = as.numeric(pr$fit),
            p_se = as.numeric(pr$se.fit),
            p_terms = unname(as.matrix(pt$fit)),
            p_const = attr(pt0, "constant"),
            lp_cols = ncol(lp),
            k_index = as.numeric(kc[, "k-index"])
          )
        }
        m_f_reml <- gam(y ~ s(x, k = 8, bs = "cr") + z + offset(off), data = df, method = "REML")
        m_a_reml <- gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, offset = off, method = "REML")
        m_f_ml <- gam(y ~ s(x, k = 8, bs = "cr") + z + offset(off), data = df, method = "ML")
        m_f_gcv <- gam(y ~ s(x, k = 8, bs = "cr") + z + offset(off), data = df, method = "GCV.Cp")
        m_w_reml <- gam(y ~ s(x, k = 8, bs = "cr") + z + offset(off), data = df, weights = w, method = "REML")
        m_w0_reml <- gam(y ~ s(x, k = 8, bs = "cr") + z + offset(off), data = df, weights = w0, method = "REML")
        m_ni_reml <- gam(y ~ 0 + s(x, k = 8, bs = "cr") + z + offset(off), data = df, method = "REML")
        m_null <- gam(y ~ z + offset(off), data = df, method = "REML")
        an <- anova(m_null, m_f_reml, test = "F")
        cat(toJSON(list(
          f_reml = dump_m(m_f_reml, nd),
          a_reml = dump_m(m_a_reml, nd),
          f_ml = dump_m(m_f_ml, nd),
          f_gcv = dump_m(m_f_gcv, nd),
          w_reml = dump_m(m_w_reml, nd),
          w0_reml = dump_m(m_w0_reml, nd),
          ni_reml = dump_m(m_ni_reml, nd),
          an_f = as.numeric(an$F[2]),
          an_p = as.numeric(an$`Pr(>F)`[2])
        ), digits = 12, auto_unbox = TRUE, null = "null"))
        """,
        payload={
            "x": x, "z": z, "off": off, "y": y, "w": w, "w0": w0,
            "x_new": X_new[:, 0], "z_new": X_new[:, 1], "off_new": X_new[:, 2],
        },
    )

    def _assert_matches(m, rr, X_oos, *, check_ll=True, check_rsq=True, check_null=True, pred_off=None, r_pred_add=0.0, rtol=1e-4, atol=1e-5):
        assert np.allclose(m.fitted(), rr["fitted"], rtol=rtol, atol=atol)
        assert np.allclose(m.statistics_["sp"], np.atleast_1d(rr["sp"]), rtol=5e-3, atol=1e-5)
        assert np.isclose(m.edf_, rr["edf"], rtol=rtol, atol=atol)
        assert np.isclose(m.statistics_["edof1"], rr["edf1"], rtol=rtol, atol=atol)
        if rr["edf2"] is not None:
            assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], rtol=rtol, atol=atol)
        assert np.isclose(m.scale_, rr["scale"], rtol=rtol, atol=atol)
        assert np.isclose(m.statistics_["score"], rr["score"], rtol=rtol, atol=atol)
        assert np.isclose(m.deviance(), rr["deviance"], rtol=rtol, atol=atol)
        if check_null:
            assert np.isclose(m.statistics_["null_deviance"], rr["null_deviance"], rtol=rtol, atol=atol)
            assert np.isclose(m.deviance_explained(), rr["dev_expl"], rtol=rtol, atol=atol)
        if check_rsq:
            assert np.isclose(m.statistics_["r_sq_adj"], rr["r_sq"], rtol=rtol, atol=atol)
        if check_ll:
            assert np.isclose(m.loglikelihood(), rr["logLik"], rtol=rtol, atol=atol)
            assert np.isclose(m.aic(), rr["aic"], rtol=rtol, atol=atol)
            assert np.isclose(m.bic(), rr["bic"], rtol=rtol, atol=atol)
        sd = m.summary_dict()
        assert np.allclose(sd["p_t"], np.atleast_1d(rr["p_t"]), rtol=5e-4, atol=1e-4)
        assert np.allclose(sd["chi_sq"], np.atleast_1d(rr["s_stat"]), rtol=5e-4, atol=1e-4)
        assert np.allclose(m.residuals("deviance"), rr["res_dev"], rtol=rtol, atol=atol)
        assert np.allclose(m.residuals("response"), rr["res_resp"], rtol=rtol, atol=atol)
        pr, se = m.predict(X_oos, type="response", se_fit=True, offset=pred_off)
        pr_link = m.predict(X_oos, type="link", offset=pred_off)
        expected_pr = np.asarray(rr["p_resp"]) + r_pred_add
        assert np.allclose(pr, expected_pr, rtol=rtol, atol=atol)
        assert np.allclose(pr_link, pr, atol=1e-12)
        assert np.allclose(se, rr["p_se"], rtol=rtol, atol=atol)
        assert np.allclose(m.fitted(X_oos, offset=pred_off), pr, atol=1e-12)
        pt = m.predict(X_oos, type="terms", offset=pred_off)
        assert np.allclose(pt, np.asarray(rr["p_terms"]), rtol=rtol, atol=atol)
        if rr["p_const"] is None:
            assert pt.constant is None
        else:
            assert np.isclose(pt.constant, rr["p_const"], rtol=rtol, atol=atol)
        lp = m.predict(X_oos, type="lpmatrix", offset=pred_off)
        assert lp.shape[1] == rr["lp_cols"]
        assert np.allclose(lp @ m.coef_, expected_pr - X_new[:, 2], rtol=rtol, atol=atol)

    m_f_reml = GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="REML").fit(X, y)
    _assert_matches(m_f_reml, r["f_reml"], X_new)
    assert np.allclose(m_f_reml.check(X, y, seed=0)["k_index"], r["f_reml"]["k_index"], rtol=1e-4, atol=1e-4)

    # Check coefficient order parity (parametric first in summary order vs formula order).
    p_idx = [len(m_f_reml.coef_) - 1, *list(range(*m_f_reml._coef_slices[1])), *list(range(*m_f_reml._coef_slices[0]))]
    assert np.allclose(m_f_reml.coef_[p_idx], r["f_reml"]["coef"], rtol=1e-4, atol=1e-5)

    # Explicit offset= argument: predict excludes training offset unless supplied;
    # check()/plot_diagnostics() default to stored explicit offset without double counting.
    m_a_reml = GAMCore("s(0,k=8,bs='cr') + l(1)", method="REML").fit(X[:, :2], y, offset=off)
    _assert_matches(m_a_reml, r["a_reml"], X_new[:, :2], pred_off=X_new[:, 2], r_pred_add=X_new[:, 2])
    assert np.allclose(
        m_a_reml.predict(X_new[:, :2]),
        np.asarray(r["a_reml"]["p_resp"]),
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.allclose(
        m_a_reml.check(X[:, :2], y, seed=0)["k_index"],
        r["a_reml"]["k_index"],
        rtol=1e-4,
        atol=1e-4,
    )

    # Formula offset(j) + explicit offset= are additive.
    half = 0.5 * off
    m_both = GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="REML").fit(
        np.column_stack([x, z, half]), y, offset=half
    )
    assert np.allclose(m_both.fitted(), m_f_reml.fitted(), atol=1e-10)
    assert np.allclose(
        m_both.predict(np.column_stack([X_new[:, :2], 0.5 * X_new[:, 2]]), offset=0.5 * X_new[:, 2]),
        m_f_reml.predict(X_new),
        atol=1e-10,
    )

    _assert_matches(
        GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="ML").fit(X, y),
        r["f_ml"], X_new,
    )
    _assert_matches(
        GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="GCV.Cp").fit(X, y),
        r["f_gcv"], X_new,
    )
    _assert_matches(
        GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="REML").fit(X, y, weights=w),
        r["w_reml"], X_new,
    )
    # Zero-weight logLik stays finite (DG1) and r_sq_adj follows mgcv's active/all-row quirk closely.
    m_w0 = GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="REML").fit(X, y, weights=w0)
    _assert_matches(m_w0, r["w0_reml"], X_new, check_ll=False, check_rsq=False)
    assert np.isfinite(m_w0.loglikelihood()) and np.isfinite(m_w0.aic())
    assert np.isclose(m_w0.statistics_["r_sq_adj"], r["w0_reml"]["r_sq"], atol=1e-4)

    # For no-intercept + offset + REML, mgcv drops the offset from null.deviance
    # (sum((y - mean(y))^2) = 30.1253 vs centered working response 155.7564).
    m_ni = GAMCore("s(0,k=8,bs='cr') + l(1) + offset(2)", method="REML", fit_intercept=False).fit(X, y)
    _assert_matches(m_ni, r["ni_reml"], X_new, check_null=False)
    assert np.isclose(m_ni.statistics_["null_deviance"], float(np.sum((y - off - (y - off).mean()) ** 2)), atol=1e-10)

    # Intervals, iterms, na_action with NaN in explicit offset, and anova.
    ci = m_f_reml.confidence_intervals(X_new)
    ci_a = m_a_reml.confidence_intervals(X_new[:, :2], offset=X_new[:, 2])
    pi = m_f_reml.prediction_intervals(X_new)
    pi_a = m_a_reml.prediction_intervals(X_new[:, :2], offset=X_new[:, 2])
    assert np.allclose(ci, ci_a, atol=1e-10)
    assert np.allclose(pi, pi_a, atol=1e-10)
    it = m_f_reml.predict(X_new, type="iterms")
    assert np.allclose(it, np.asarray(r["f_reml"]["p_terms"]), rtol=1e-4, atol=1e-5)
    off_nan = X_new[:, 2].copy()
    off_nan[2] = np.nan
    pred_omit = m_a_reml.predict(X_new[:, :2], offset=off_nan, na_action="omit")
    assert pred_omit.shape == (4,) and np.all(np.isfinite(pred_omit))

    m_null = GAMCore("l(1) + offset(2)", method="REML").fit(X, y)
    an = m_null.anova(m_f_reml, test="F")
    assert np.isclose(an["f_stat"][1], r["an_f"], rtol=1e-4)
    assert np.isclose(an["p_value"][1], r["an_p"], rtol=1e-4, atol=1e-8)

    # Gridsearch preserves formula offset(j) and explicit offset=.
    gs_f = GAMCore("s(0,bs='cr') + l(1) + offset(2)", method="REML").gridsearch(
        X, y, n_splines=[[6, 8]]
    )
    assert gs_f._offset_features == [2]
    gs_a = GAMCore("s(0,bs='cr') + l(1)", method="REML").gridsearch(
        X[:, :2], y, n_splines=[[6, 8]], offset=off
    )
    assert np.allclose(gs_f.fitted(), gs_a.fitted(), atol=1e-10)
    k_win = gs_f._terms[0].k
    m_kwin = GAMCore(f"s(0,k={k_win},bs='cr') + l(1) + offset(2)", method="REML").fit(X, y)
    assert np.allclose(gs_f.fitted(), m_kwin.fitted(), atol=1e-6)

    # Wood LinGAM fit/gridsearch and Eilers GAMCore/LinGAM offset support.
    wl = LinGAM(k=8, bs="cr", method="REML").fit(x, y, offset=off)
    wl_ref = GAMCore("s(0,k=8,bs='cr')", method="REML").fit(x[:, None], y, offset=off)
    assert np.allclose(wl.fitted(), wl_ref.fitted(), atol=1e-10)
    wl_gs = LinGAM(bs="cr", method="REML").gridsearch(x, y, n_splines=[6, 8], offset=off)
    wl_kwin = LinGAM(k=wl_gs.k, bs="cr", method="REML").fit(x, y, offset=off)
    assert np.allclose(wl_gs.fitted(), wl_kwin.fitted(), atol=1e-6)
    ec = EilersCore("s(0,n_splines=8) + l(1) + offset(2)").fit(X, y)
    ec_a = EilersCore("s(0,n_splines=8) + l(1)").fit(X[:, :2], y, offset=off)
    assert np.allclose(ec.fitted(), ec_a.fitted(), atol=1e-10)
    el = EilersLinGAM(n_splines=8).fit(x, y, offset=off)
    el_gs = EilersLinGAM().gridsearch(x, y, n_splines=[6, 8], lam=[0.1, 1.0], offset=off)
    assert np.all(np.isfinite(el.fitted())) and np.all(np.isfinite(el_gs.fitted()))

    # Validation errors.
    for bad_formula in ("s(0) + offset(1, scale=2)", "s(0) + offset(1, 2)"):
        with pytest.raises(ValueError):
            GAMCore(bad_formula)
    with pytest.raises(ValueError, match="out of range"):
        GAMCore("s(0) + offset(5)").fit(X, y)
    X_str = X.astype(object)
    X_str[:, 2] = "bad"
    with pytest.raises(ValueError, match="numeric"):
        GAMCore("s(0) + offset(2)").fit(X_str, y)
    X_nan = X.copy()
    X_nan[0, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        GAMCore("s(0) + offset(2)").fit(X_nan, y)
    for bad_off in (
        off[:-1],
        off + 1j,
        np.where(np.arange(n) == 0, np.nan, off),
        np.zeros((2, n // 2)),
    ):
        with pytest.raises(ValueError):
            GAMCore("s(0)").fit(X[:, :1], y, offset=bad_off)
    # 2D (2, k) offsets rejected on predict/check/plot_diagnostics; (n, 1) column works.
    bad_2d_fit = np.zeros((2, n // 2))
    with pytest.raises(ValueError, match="1D"):
        m_a_reml.predict(X_new[:4, :2], offset=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="1D"):
        m_a_reml.check(X[:, :2], y, offset=bad_2d_fit)
    with pytest.raises(ValueError, match="1D"):
        m_a_reml.plot_diagnostics(X[:, :2], y, offset=bad_2d_fit)
    m_col = GAMCore("s(0,k=8,bs='cr') + l(1)", method="REML").fit(
        X[:, :2], y, offset=off[:, None]
    )
    assert np.allclose(m_col.fitted(), m_a_reml.fitted(), atol=1e-12)
    assert np.allclose(
        m_col.predict(X_new[:, :2], offset=X_new[:, 2:3]),
        m_a_reml.predict(X_new[:, :2], offset=X_new[:, 2]),
        atol=1e-12,
    )


def test_item44_ml_and_known_scale_ubre_vs_mgcv():
    from magli.wood import fit_wood_engine

    rng = np.random.default_rng(144)
    n = 150
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x1) + 0.5 * np.cos(2.0 * np.pi * x2) + 1.2 * z + rng.normal(0.0, 0.5, n)
    w = rng.uniform(0.5, 3.0, n)
    w0 = w.copy()
    w0[:10] = 0.0
    X = np.column_stack([x1, x2, z])

    r = run_r(
        """
        df <- data.frame(x1 = payload$x1, x2 = payload$x2, z = payload$z, y = payload$y)
        w <- payload$w; w0 <- payload$w0
        dump_m <- function(m) {
          s <- summary(m)
          sv <- tryCatch(sp.vcov(m), error = function(e) NULL)
          list(
            method = m$method,
            fitted = as.numeric(fitted(m)),
            sp = as.numeric(m$sp),
            edf = sum(m$edf),
            edf1 = sum(m$edf1),
            edf2 = if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            scale = m$sig2,
            scale_est = m$scale.estimated,
            score = as.numeric(m$gcv.ubre),
            logLik = as.numeric(logLik(m)),
            ll_df = as.numeric(attr(logLik(m), "df")),
            aic = AIC(m),
            bic = BIC(m),
            Vp_diag = as.numeric(diag(m$Vp)),
            Ve_diag = as.numeric(diag(m$Ve)),
            Vc_diag = if (!is.null(m$Vc)) as.numeric(diag(m$Vc)) else NULL,
            sp_vcov = if (!is.null(sv)) unname(as.matrix(sv)) else NULL,
            p_t = as.numeric(s$p.t),
            p_pv = as.numeric(s$p.pv),
            s_stat = as.numeric(s$chi.sq),
            s_pv = as.numeric(s$s.pv)
          )
        }
        cat(toJSON(list(
          ml_fix = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", sp = c(1.5, 2.5))),
          ml_fix_g = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", sp = c(1.5, 2.5), gamma = 1.4)),
          ml_fix_w = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", sp = c(1.5, 2.5), weights = w)),
          ml_fix_w0 = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", sp = c(1.5, 2.5), weights = w0)),
          ml_fix_sc = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", sp = c(1.5, 2.5), scale = 0.25)),
          ml_free = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML")),
          ml_g14 = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", gamma = 1.4)),
          ml_w = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", weights = w)),
          ml_w0 = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", weights = w0)),
          ml_sc = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "ML", scale = 0.25)),
          ml_te = dump_m(gam(y ~ te(x1, x2, k = c(5, 5), bs = "cr"), data = df, method = "ML")),
          ml_sel = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr"), data = df, method = "ML", select = TRUE)),
          ml_ni = dump_m(gam(y ~ 0 + s(x1, k = 8, bs = "cr") + z, data = df, method = "ML")),
          ml_param = dump_m(gam(y ~ z, data = df, method = "ML")),
          ml_fx = dump_m(gam(y ~ s(x1, k = 8, bs = "cr", fx = TRUE) + z, data = df, method = "ML")),
          reml_sc = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "REML", scale = 0.25)),
          reml_sc_w = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "REML", scale = 0.25, weights = w)),
          ubre = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "GCV.Cp", scale = 0.25)),
          ubre_w = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "GCV.Cp", scale = 0.25, weights = w)),
          ubre_w0 = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "GCV.Cp", scale = 0.25, weights = w0)),
          ubre_g14 = dump_m(gam(y ~ s(x1, k = 8, bs = "cr") + s(x2, k = 8, bs = "cr") + z, data = df, method = "GCV.Cp", scale = 0.25, gamma = 1.4))
        ), digits = 12, auto_unbox = TRUE, null = "null"))
        """,
        payload={"x1": x1, "x2": x2, "z": z, "y": y, "w": w, "w0": w0},
    )

    def _perm_mgcv(m):
        p_idx = [len(m.coef_) - 1] if m.fit_intercept else []
        s_idx = []
        for i, t in enumerate(m._terms):
            a, b = m._coef_slices[i]
            tname = type(t).__name__
            if "SplineTerm" in tname or "TensorTerm" in tname:
                s_idx.extend(range(a, b))
            else:
                p_idx.extend(range(a, b))
        return np.asarray(p_idx + s_idx, dtype=int)

    def _cmp(m, rr, *, check_ll=True, check_sp=True, check_vc=True, check_sv=True, rtol=1e-4, atol=1e-5, sp_rtol=5e-3, sv_atol=1e-4, sv_rtol=5e-3):
        assert m.statistics_["method"] == rr["method"]
        assert m.statistics_["scale_estimated"] is bool(rr["scale_est"])
        assert np.allclose(m.fitted(), rr["fitted"], rtol=rtol, atol=atol)
        if len(np.atleast_1d(rr["sp"])) == 0:
            assert m.statistics_["sp"] == []
        elif check_sp:
            assert np.allclose(m.statistics_["sp"], np.atleast_1d(rr["sp"]), rtol=sp_rtol, atol=1e-5)
        assert np.isclose(m.edf_, rr["edf"], rtol=rtol, atol=atol)
        assert np.isclose(m.statistics_["edof1"], rr["edf1"], rtol=rtol, atol=atol)
        if rr["edf2"] is not None:
            assert np.isclose(m.statistics_["edof_aic"], rr["edf2"], rtol=rtol, atol=atol)
        assert np.isclose(m.scale_, rr["scale"], rtol=rtol, atol=atol)
        assert np.isclose(m.statistics_["score"], rr["score"], rtol=rtol, atol=atol)
        if check_ll:
            assert np.isclose(m.loglikelihood(), rr["logLik"], rtol=rtol, atol=atol)
            assert np.isclose(m._ll_df(), rr["ll_df"], rtol=rtol, atol=atol)
            assert np.isclose(m.aic(), rr["aic"], rtol=rtol, atol=atol)
            assert np.isclose(m.bic(), rr["bic"], rtol=rtol, atol=atol)
        perm = _perm_mgcv(m)
        assert np.allclose(np.diag(m.statistics_["Vp"])[perm], np.atleast_1d(rr["Vp_diag"]), rtol=rtol, atol=atol)
        assert np.allclose(np.diag(m.statistics_["Ve"])[perm], np.atleast_1d(rr["Ve_diag"]), rtol=rtol, atol=atol)
        if check_vc and rr["Vc_diag"] is not None and len(m.statistics_["sp"]) > 0:
            assert m.statistics_["Vc"] is not None
            assert np.allclose(np.diag(m.statistics_["Vc"])[perm], np.atleast_1d(rr["Vc_diag"]), rtol=rtol, atol=atol)
        if check_sv:
            sv = m.sp_vcov()
            if rr["sp_vcov"] is None:
                assert sv is None
            else:
                assert sv is not None
                assert np.allclose(sv, np.atleast_2d(np.asarray(rr["sp_vcov"], dtype=float)), rtol=sv_rtol, atol=sv_atol)
        sd = m.summary_dict()
        assert np.allclose(sd["p_t"], np.atleast_1d(rr["p_t"]), rtol=5e-4, atol=1e-4)
        assert np.allclose(sd["p_pv"], np.atleast_1d(rr["p_pv"]), rtol=5e-4, atol=1e-6)
        if len(np.atleast_1d(rr["s_stat"])) > 0:
            assert np.allclose(sd["chi_sq"], np.atleast_1d(rr["s_stat"]), rtol=5e-4, atol=1e-4)
            assert np.allclose(sd["s_pv"], np.atleast_1d(rr["s_pv"]), rtol=5e-4, atol=1e-6)

    # Fixed-sp ML objective parity (tight tolerances).
    _cmp(GAMCore("s(0,k=8,bs='cr',sp=1.5)+s(1,k=8,bs='cr',sp=2.5)+l(2)", method="ML").fit(X, y), r["ml_fix"], rtol=1e-9, atol=1e-9, sv_atol=1e-8, sv_rtol=1e-8)
    _cmp(GAMCore("s(0,k=8,bs='cr',sp=1.5)+s(1,k=8,bs='cr',sp=2.5)+l(2)", method="ML", gamma=1.4).fit(X, y), r["ml_fix_g"], rtol=1e-9, atol=1e-9, sv_atol=1e-8, sv_rtol=1e-8)
    _cmp(GAMCore("s(0,k=8,bs='cr',sp=1.5)+s(1,k=8,bs='cr',sp=2.5)+l(2)", method="ML").fit(X, y, weights=w), r["ml_fix_w"], rtol=1e-9, atol=1e-9, sv_atol=1e-8, sv_rtol=1e-8)
    _cmp(GAMCore("s(0,k=8,bs='cr',sp=1.5)+s(1,k=8,bs='cr',sp=2.5)+l(2)", method="ML").fit(X, y, weights=w0), r["ml_fix_w0"], check_ll=False, rtol=1e-9, atol=1e-9, sv_atol=1e-8, sv_rtol=1e-8)
    _cmp(GAMCore("s(0,k=8,bs='cr',sp=1.5)+s(1,k=8,bs='cr',sp=2.5)+l(2)", method="ML", scale=0.25).fit(X, y), r["ml_fix_sc"], rtol=1e-9, atol=1e-9)

    # Free-sp ML fits across variants.
    m_ml_free = GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="ML").fit(X, y)
    _cmp(m_ml_free, r["ml_free"])
    assert "-ML =" in m_ml_free.summary()
    _, se_unc = m_ml_free.predict(X[:5], se_fit=True, unconditional=True)
    assert np.all(np.isfinite(se_unc))
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="ML", gamma=1.4).fit(X, y), r["ml_g14"])
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="ML").fit(X, y, weights=w), r["ml_w"])
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="ML").fit(X, y, weights=w0), r["ml_w0"], check_ll=False)
    m_ml_sc = GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="ML", scale=0.25).fit(X, y)
    _cmp(m_ml_sc, r["ml_sc"])
    assert m_ml_sc.sp_vcov().shape == (2, 2)  # no log-scale block when scale is known
    assert "z value" in m_ml_sc.summary() and "Chi.sq" in m_ml_sc.summary()
    # te() margin 0 sits on a flat linear upper-bound plateau (DG11: 4.8e5 vs 7.2e10),
    # so compare identifiable margin sp and non-plateau sp_vcov subblock tightly.
    m_ml_te = GAMCore("te(0,1,k=[5,5],bs='cr')", method="ML").fit(X[:, :2], y)
    _cmp(m_ml_te, r["ml_te"], check_sp=False, rtol=5e-3, atol=1e-3, sv_rtol=0.1, sv_atol=0.1)
    assert m_ml_te.statistics_["sp"][0] > 1e4 and r["ml_te"]["sp"][0] > 1e4
    assert np.isclose(m_ml_te.statistics_["sp"][1], r["ml_te"]["sp"][1], rtol=1e-4)
    assert np.allclose(
        m_ml_te.sp_vcov()[1:, 1:],
        np.asarray(r["ml_te"]["sp_vcov"], dtype=float)[1:, 1:],
        rtol=1e-3,
        atol=1e-4,
    )
    # select=True null-space penalty sp[3] for s(1) sits on a flat upper-bound
    # plateau (DG11: 2.36e9 vs 4.55e4); check sp[0:3], Vc (plateau-safe tol), and non-plateau sp_vcov.
    m_ml_sel = GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')", method="ML", select=True).fit(X[:, :2], y)
    _cmp(m_ml_sel, r["ml_sel"], check_sp=False, check_vc=False, check_sv=False, rtol=1e-3, atol=1e-4)
    assert np.allclose(
        np.diag(m_ml_sel.statistics_["Vc"])[_perm_mgcv(m_ml_sel)],
        np.atleast_1d(r["ml_sel"]["Vc_diag"]),
        rtol=0.07,
        atol=1e-4,
    )
    assert np.allclose(m_ml_sel.statistics_["sp"][:3], np.asarray(r["ml_sel"]["sp"])[:3], rtol=1e-3)
    assert m_ml_sel.statistics_["sp"][3] > 1e4 and r["ml_sel"]["sp"][3] > 1e4
    sel_idx = [0, 1, 2, 4]
    assert np.allclose(
        m_ml_sel.sp_vcov()[np.ix_(sel_idx, sel_idx)],
        np.asarray(r["ml_sel"]["sp_vcov"], dtype=float)[np.ix_(sel_idx, sel_idx)],
        rtol=1e-3,
        atol=5e-4,
    )
    _cmp(GAMCore("s(0,k=8,bs='cr')+l(2)", method="ML", fit_intercept=False).fit(X, y), r["ml_ni"])
    _cmp(GAMCore("l(2)", method="ML").fit(X, y), r["ml_param"], rtol=1e-9, atol=1e-9)
    _cmp(GAMCore("s(0,k=8,bs='cr',fx=True)+l(2)", method="ML").fit(X, y), r["ml_fx"], rtol=1e-9, atol=1e-9)

    # Known-scale REML and GCV.Cp -> UBRE (including weighted and zero-weight UBRE).
    m_reml_sc = GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="REML", scale=0.25).fit(X, y)
    _cmp(m_reml_sc, r["reml_sc"])
    assert m_reml_sc.sp_vcov().shape == (2, 2)
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="REML", scale=0.25).fit(X, y, weights=w), r["reml_sc_w"])
    m_ubre = GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="GCV.Cp", scale=0.25).fit(X, y)
    _cmp(m_ubre, r["ubre"])
    assert "UBRE =" in m_ubre.summary() and "z value" in m_ubre.summary() and "Chi.sq" in m_ubre.summary()
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="GCV.Cp", scale=0.25).fit(X, y, weights=w), r["ubre_w"])
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="GCV.Cp", scale=0.25).fit(X, y, weights=w0), r["ubre_w0"], check_ll=False)
    _cmp(GAMCore("s(0,k=8,bs='cr')+s(1,k=8,bs='cr')+l(2)", method="GCV.Cp", scale=0.25, gamma=1.4).fit(X, y), r["ubre_g14"])

    # Known-scale prediction intervals use normal quantiles.
    lp_u, se_u = m_ubre.predict(X[:3], se_fit=True)
    pi_u = m_ubre.prediction_intervals(X[:3], width=0.95)
    from scipy.stats import norm
    z95 = norm.ppf(0.975)
    assert np.allclose(pi_u[:, 1] - lp_u, z95 * np.sqrt(se_u**2 + 0.25), atol=1e-12)

    # Constant response with known scale preserves criterion value.
    y_const = np.full(n, 3.0)
    mc = GAMCore("s(0,k=6,bs='cr')", method="GCV.Cp", scale=0.25).fit(X[:, :1], y_const)
    assert mc.statistics_["method"] == "UBRE"
    assert mc.scale_ == 0.25
    assert mc.statistics_["score"] != 0.0

    # LinGAM and gridsearch with ML and known scale.
    lm_ml = LinGAM(k=8, bs="cr", method="ML").fit(x1, y)
    assert lm_ml.statistics_["method"] == "ML"
    lm_ubre = LinGAM(k=8, bs="cr", method="GCV.Cp", scale=0.25).fit(x1, y)
    assert lm_ubre.statistics_["method"] == "UBRE" and lm_ubre.scale_ == 0.25
    gs_ml = GAMCore("s(0,bs='cr')+l(2)", method="ML").gridsearch(X, y, n_splines=[[6, 8]])
    assert gs_ml.statistics_["method"] == "ML"
    gs_ubre = LinGAM(bs="cr", method="GCV.Cp", scale=0.25).gridsearch(x1, y, n_splines=[6, 8])
    assert gs_ubre.statistics_["method"] == "UBRE" and gs_ubre.scale_ == 0.25

    # Validation errors for scale and unsupported criteria.
    for bad_scale in (0.0, -1.0, float("nan"), float("inf"), True, "bad"):
        with pytest.raises(ValueError, match="scale"):
            GAMCore("s(0)", scale=bad_scale)
        with pytest.raises(ValueError, match="scale"):
            fit_wood_engine(np.column_stack([np.ones(n), x1]), y, [np.zeros((2, 2))], scale=bad_scale)
    for bad_method in ("GACV.Cp", "NCV", "UBRE"):
        with pytest.raises(ValueError, match="Unknown method"):
            GAMCore("s(0)", method=bad_method)


def test_item44_edge_cases_review_fixes_vs_mgcv():
    rng = np.random.default_rng(77)
    n = 100
    x = rng.uniform(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    g = rng.choice(["a", "b", "c", "d", "e"], size=n)
    eff = {"a": -1.2, "b": -0.5, "c": 0.0, "d": 0.6, "e": 1.4}
    y = np.sin(2.0 * np.pi * x) + 0.5 * z + np.array([eff[gi] for gi in g]) + rng.normal(0.0, 0.5, n)
    w = rng.uniform(0.5, 2.5, n)
    X_xz = np.column_stack([x, z])
    X_xg = np.column_stack([x, g]).astype(object)
    y_no_z = np.sin(2.0 * np.pi * x) + np.array([eff[gi] for gi in g]) + rng.normal(0.0, 0.5, n)

    r = run_r(
        """
        df <- data.frame(x = payload$x, z = payload$z, g = factor(payload$g),
                         y = payload$y, y_nz = payload$y_nz)
        w <- payload$w
        dump_s <- function(m, disp = NULL) {
          s <- if (is.null(disp)) summary(m) else summary(m, dispersion = disp)
          list(
            fitted = as.numeric(fitted(m)),
            sp = as.numeric(m$sp),
            edf = sum(m$edf),
            edf2 = if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            scale = m$sig2,
            score = as.numeric(m$gcv.ubre),
            logLik = as.numeric(logLik(m)),
            aic = AIC(m),
            bic = BIC(m),
            Vp_diag = as.numeric(diag(m$Vp)),
            p_t = as.numeric(s$p.t),
            p_pv = as.numeric(s$p.pv),
            s_stat = as.numeric(s$chi.sq),
            s_pv = as.numeric(s$s.pv),
            s_ref = as.numeric(s$s.table[, "Ref.df"]),
            s_edf = as.numeric(s$s.table[, "edf"])
          )
        }
        df_sat <- data.frame(x = payload$x[1:8], y = payload$y_nz[1:8])
        m_sat_sc <- gam(y ~ s(x, k = 10, bs = "ps", fx = TRUE), data = df_sat,
                        method = "REML", scale = 0.25)
        m_re_est <- gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"),
                        data = df, method = "REML")
        m_re_est_w <- gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"),
                          data = df, method = "REML", weights = w)
        # mgcv::summary.gam scales Vp by dispersion/sig2 but forgets to update
        # object$sig2 <- dispersion before calling reTest(), leaving bs='re'
        # unscaled; compare against gam(..., sp=m$sp, scale=0.5) (exact fix).
        m_re_disp_ref <- gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"),
                             data = df, method = "REML", sp = m_re_est$sp, scale = 0.5)
        m_re_disp_w_ref <- gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"),
                               data = df, method = "REML", sp = m_re_est_w$sp, weights = w, scale = 0.5)
        cat(toJSON(list(
          reml_s2 = dump_s(gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, method = "REML", scale = 2.0)),
          reml_s001 = dump_s(gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, method = "REML", scale = 0.01)),
          reml_s2_w = dump_s(gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, method = "REML", scale = 2.0, weights = w)),
          ml_s2 = dump_s(gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, method = "ML", scale = 2.0)),
          ubre_s2 = dump_s(gam(y ~ s(x, k = 8, bs = "cr") + z, data = df, method = "GCV.Cp", scale = 2.0)),
          re_sc = dump_s(gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"), data = df, method = "REML", scale = 0.25)),
          re_sc_w = dump_s(gam(y_nz ~ s(x, k = 8, bs = "cr") + s(g, bs = "re"), data = df, method = "REML", scale = 0.25, weights = w)),
          re_disp = dump_s(m_re_disp_ref),
          re_disp_w = dump_s(m_re_disp_w_ref),
          re_disp_sx = as.numeric(summary(m_re_est, dispersion = 0.5)$chi.sq[1]),
          re_disp_w_sx = as.numeric(summary(m_re_est_w, dispersion = 0.5)$chi.sq[1]),
          ts_sc = dump_s(gam(y_nz ~ s(x, k = 8, bs = "ts"), data = df, method = "REML", scale = 0.25)),
          sat_sc = dump_s(m_sat_sc)
        ), digits = 12, auto_unbox = TRUE, null = "null"))
        """,
        payload={"x": x, "z": z, "g": g.tolist(), "y": y, "y_nz": y_no_z, "w": w},
    )

    # 1. Non-matching known scales (2.0 and 0.01) across REML/ML/UBRE/weighted REML,
    #    including statistics_ <-> summary_dict consistency.
    for key, meth, sc, wt in (
        ("reml_s2", "REML", 2.0, None),
        ("reml_s001", "REML", 0.01, None),
        ("reml_s2_w", "REML", 2.0, w),
        ("ml_s2", "ML", 2.0, None),
        ("ubre_s2", "GCV.Cp", 2.0, None),
    ):
        m = GAMCore("s(0,k=8,bs='cr') + l(1)", method=meth, scale=sc).fit(X_xz, y, weights=wt)
        rr = r[key]
        sd = m.summary_dict()
        assert np.allclose(m.fitted(), rr["fitted"], rtol=1e-4, atol=1e-5)
        assert np.isclose(m.statistics_["score"], rr["score"], rtol=1e-4, atol=1e-5)
        assert np.isclose(m.loglikelihood(), rr["logLik"], rtol=1e-9, atol=1e-9)
        assert np.isclose(m.aic(), rr["aic"], rtol=1e-4, atol=1e-3)
        assert np.isclose(m.bic(), rr["bic"], rtol=1e-4, atol=1e-3)
        assert np.allclose(sd["chi_sq"], np.atleast_1d(rr["s_stat"]), rtol=1e-3, atol=1e-4)
        assert np.allclose(sd["s_pv"], np.atleast_1d(rr["s_pv"]), rtol=5e-3, atol=1e-5)
        assert np.isclose(m.statistics_["f_stat_per_term"][0], sd["chi_sq"][0], atol=1e-12)
        assert np.isclose(m.statistics_["p_values_per_term"][0], sd["s_pv"][0], atol=1e-12)
        assert "_training_offset" not in m.__dict__
        assert "reml_scale" not in m.statistics_

    # 2. Zero-null-space smooths (bs='re', bs='ts') with known scale and dispersion=.
    for key, formula, X_in, wt, disp in (
        ("re_sc", "s(0,k=8,bs='cr') + s(1,bs='re')", X_xg, None, None),
        ("re_sc_w", "s(0,k=8,bs='cr') + s(1,bs='re')", X_xg, w, None),
        ("re_disp", "s(0,k=8,bs='cr') + s(1,bs='re')", X_xg, None, 0.5),
        ("re_disp_w", "s(0,k=8,bs='cr') + s(1,bs='re')", X_xg, w, 0.5),
        ("ts_sc", "s(0,k=8,bs='ts')", X_xz[:, :1], None, None),
    ):
        sc = None if disp is not None else 0.25
        m = GAMCore(formula, method="REML", scale=sc).fit(X_in, y_no_z, weights=wt)
        rr = r[key]
        sd = m.summary_dict(dispersion=disp)
        assert np.allclose(sd["chi_sq"], np.atleast_1d(rr["s_stat"]), rtol=1e-3, atol=1e-3)
        assert np.allclose(sd["s_pv"], np.atleast_1d(rr["s_pv"]), rtol=5e-3, atol=1e-5)
        assert np.allclose([row["ref_df"] for row in sd["s_table"]], np.atleast_1d(rr["s_ref"]), rtol=1e-3, atol=1e-4)
        assert np.allclose(sd["edf"], np.atleast_1d(rr["s_edf"]), rtol=1e-4, atol=1e-4)
        if disp is None:
            assert np.allclose(m.statistics_["f_stat_per_term"], sd["chi_sq"], atol=1e-12)
            assert np.allclose(m.statistics_["p_values_per_term"], sd["s_pv"], atol=1e-12)
        elif key == "re_disp":
            assert np.isclose(sd["chi_sq"][0], r["re_disp_sx"], rtol=1e-5, atol=1e-5)
        elif key == "re_disp_w":
            assert np.isclose(sd["chi_sq"][0], r["re_disp_w_sx"], rtol=1e-5, atol=1e-5)

    # 3. Saturated model (n=8, k=10, ps, fx=True) with known scale=0.25 vs mgcv,
    #    and estimated-scale saturated summary(dispersion=0.5) must not crash.
    m_sat = GAMCore("s(0,k=10,bs='ps',fx=True)", method="REML", scale=0.25).fit(
        x[:8, None], y_no_z[:8]
    )
    rr = r["sat_sc"]
    sd_sat = m_sat.summary_dict()
    assert m_sat.scale_ == 0.25
    assert not m_sat.statistics_["saturated"]
    assert np.all(np.isfinite(m_sat.statistics_["Vp"]))
    assert np.isclose(m_sat.edf_, rr["edf"], atol=1e-8)
    # REML score differs by ~1.48 on rank-deficient n=8 < p=10 due to Item 10's
    # documented min-norm eigen determinant vs mgcv's pivoted-column minor;
    # all statistical outputs (fit, edf, logLik, AIC, t/p, chi_sq/p) match to ~1e-13.
    assert np.allclose(m_sat.fitted(), rr["fitted"], rtol=1e-11, atol=1e-11)
    assert np.isfinite(m_sat.statistics_["score"])
    assert np.isclose(m_sat.loglikelihood(), rr["logLik"], rtol=1e-9, atol=1e-9)
    assert np.isclose(m_sat.aic(), rr["aic"], rtol=1e-6, atol=1e-6)
    assert np.allclose(sd_sat["p_t"], np.atleast_1d(rr["p_t"]), rtol=1e-4, atol=1e-4)
    assert np.allclose(sd_sat["p_pv"], np.atleast_1d(rr["p_pv"]), rtol=1e-4, atol=1e-5)
    assert np.allclose(sd_sat["chi_sq"], np.atleast_1d(rr["s_stat"]), rtol=1e-3, atol=1e-4)
    assert np.allclose(sd_sat["s_pv"], np.atleast_1d(rr["s_pv"]), rtol=1e-3, atol=1e-5)
    assert np.allclose([row["ref_df"] for row in sd_sat["s_table"]], np.atleast_1d(rr["s_ref"]), atol=1e-6)
    assert isinstance(m_sat.summary(), str)

    m_sat_est = GAMCore("s(0,k=10,bs='ps',fx=True)", method="REML").fit(
        x[:8, None], y_no_z[:8]
    )
    assert m_sat_est.statistics_["saturated"]
    assert isinstance(m_sat_est.summary(dispersion=0.5), str)


def test_ponytail_audit2_fixes_and_mgcv_parity():
    """Verify all 16 ponytail-audit fixes with R mgcv numerical parity checks."""
    import warnings as _warnings

    from magli import eilers
    from magli.wood import LinGAM as WoodLinGAM
    from magli.wood._terms import _dependent_smooth_columns

    rng = np.random.default_rng(123)
    n = 50
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    w_ns = np.linspace(0.5, 4.0, n)  # mean != 1 to verify w_scale unscaling
    y = np.sin(2.0 * np.pi * x0) + 0.5 * x1 + rng.normal(0.0, 0.15, n)
    y_exact = 2.0 * x0 + 1.0
    y_const = np.full(n, 3.0)
    X = np.column_stack([x0, x1, x2])
    X2 = X[:, :2]
    X_cat = np.column_stack([x0, rng.choice(["a", "b", "c"], n)]).astype(object)

    r = run_r(
        """
        d <- data.frame(x0 = payload$x0, x1 = payload$x1, x2 = payload$x2,
                        y = payload$y, y_ex = payload$y_exact, w = payload$w)

        # 1. te() / ti() all-NA predict with na.omit
        m_te <- gam(y ~ te(x0, x1, k = 4, bs = "cr"), data = d, method = "REML")
        m_ti <- gam(y ~ s(x0, k = 4, bs = "cr") + s(x1, k = 4, bs = "cr") + ti(x0, x1, k = 4, bs = "cr"), data = d, method = "REML")
        d_na <- data.frame(x0 = c(NA_real_, NA_real_), x1 = c(NA_real_, NA_real_))
        te_na_len <- length(predict(m_te, newdata = d_na, na.action = na.omit))
        ti_na_len <- length(predict(m_ti, newdata = d_na, na.action = na.omit))

        # 2. Wood summary_dict(freq, dispersion=0.5)
        m_sum <- gam(y ~ s(x0, k = 8, bs = "cr") + x1, data = d, method = "REML")
        s_vp <- summary(m_sum, dispersion = 0.5)
        s_ve <- summary(m_sum, freq = TRUE, dispersion = 0.5)

        # 3. Exact noiseless fits (s and l, unweighted and weighted with mean(w) != 1)
        m_ex_s <- gam(y_ex ~ s(x0, k = 6), data = d, method = "REML")
        s_ex_s <- summary(m_ex_s, dispersion = 0.5)
        s_ex_sf <- summary(m_ex_s, freq = TRUE, dispersion = 0.5)
        m_ex_cr <- gam(y_ex ~ s(x0, k = 6, bs = "cr", sp = 1.5), data = d, method = "REML")
        s_ex_cr <- summary(m_ex_cr, dispersion = 0.5)
        m_ex_l <- gam(y_ex ~ x0, data = d, method = "REML")
        s_ex_l <- summary(m_ex_l, dispersion = 0.5)
        m_ex_lw <- gam(y_ex ~ x0, data = d, weights = w, method = "REML")
        s_ex_lw <- summary(m_ex_lw, dispersion = 0.5)
        m_ex_sw <- gam(y_ex ~ s(x0, k = 6, bs = "cr", sp = 1.5), data = d, weights = w, method = "REML")
        s_ex_sw <- summary(m_ex_sw, dispersion = 0.5)

        # 5 & 11. influence / cooks.distance on noisy fit + exact linear cooks
        hat_sum <- as.numeric(influence(m_sum))
        cd_sum <- as.numeric(cooks.distance(m_sum))
        cd_ex_l <- as.numeric(cooks.distance(m_ex_l))

        # 6. Overlapping smooths + te (side constraints)
        m_ov <- gam(y ~ s(x0, bs = "cr", k = 6) + s(x0, bs = "tp", k = 6) +
                        s(x0, bs = "ps", k = 6) + te(x0, x1, bs = "cr", k = 4),
                    data = d, method = "REML")

        # 7. Gridsearch reference (k = 6, 8; winner is k = 8)
        m_gs_reml <- gam(y ~ s(x0, bs = "cr", k = 8), data = d, method = "REML")
        m_gs_gcv <- gam(y ~ s(x0, bs = "cr", k = 8), data = d, method = "GCV.Cp")

        # 8. Nested offset anova
        m_off_null <- gam(y ~ x0 + offset(x1), data = d, method = "REML")
        m_off_full <- gam(y ~ x0 + x1, data = d, method = "REML")
        an_off <- anova(m_off_null, m_off_full, test = "F")

        # 9. predict with NA in unused col
        m_s0 <- gam(y ~ s(x0, k = 6, bs = "cr"), data = d, method = "REML")
        d_unused <- d[1:5, ]
        d_unused$x2[3] <- NA_real_
        p_unused_omit <- as.numeric(predict(m_s0, newdata = d_unused, na.action = na.omit))

        # 12. offset-only with intercept
        m_off_int <- gam(y ~ 1 + offset(x0), data = d, method = "REML")

        cat(toJSON(list(
          te_na_len = te_na_len,
          ti_na_len = ti_na_len,
          s_vp_se = as.numeric(s_vp$se),
          s_ve_se = as.numeric(s_ve$se),
          s_vp_chi = as.numeric(s_vp$chi.sq),
          s_vp_pv = as.numeric(s_vp$s.pv),
          ex_s_p_se = as.numeric(s_ex_s$se[1]),
          ex_s_p_pv = as.numeric(s_ex_s$p.pv[1]),
          ex_s_chi = as.numeric(s_ex_s$chi.sq),
          ex_s_pv = as.numeric(s_ex_s$s.pv),
          ex_sf_p_se = as.numeric(s_ex_sf$se[1]),
          ex_cr_vp = unname(vcov(m_ex_cr, dispersion = 0.5)),
          ex_cr_ve = unname(vcov(m_ex_cr, freq = TRUE, dispersion = 0.5)),
          ex_cr_p_se = as.numeric(s_ex_cr$se[1]),
          ex_cr_chi = as.numeric(s_ex_cr$chi.sq),
          ex_cr_pv = as.numeric(s_ex_cr$s.pv),
          ex_l_vp = unname(vcov(m_ex_l, dispersion = 0.5)),
          ex_l_se = as.numeric(s_ex_l$se),
          ex_lw_vp = unname(vcov(m_ex_lw, dispersion = 0.5)),
          ex_lw_se = as.numeric(s_ex_lw$se),
          ex_sw_vp = unname(vcov(m_ex_sw, dispersion = 0.5)),
          ex_sw_p_se = as.numeric(s_ex_sw$se[1]),
          ex_sw_chi = as.numeric(s_ex_sw$chi.sq),
          hat_sum = hat_sum,
          cd_sum = cd_sum,
          cd_ex_l_na = sum(is.na(cd_ex_l)),
          ov_dims = as.numeric(sapply(m_ov$smooth, function(s) s$df)),
          ov_edf = sum(m_ov$edf),
          ov_fit = as.numeric(fitted(m_ov)),
          gs_reml_fit = as.numeric(fitted(m_gs_reml)),
          gs_reml_edf = sum(m_gs_reml$edf),
          gs_reml_spvcov = unname(sp.vcov(m_gs_reml)),
          gs_gcv_fit = as.numeric(fitted(m_gs_gcv)),
          gs_gcv_edf = sum(m_gs_gcv$edf),
          an_off_df = as.numeric(an_off$Df[2]),
          an_off_f = as.numeric(an_off$F[2]),
          an_off_p = as.numeric(an_off[["Pr(>F)"]][2]),
          p_unused_omit = p_unused_omit,
          off_int_fit = as.numeric(fitted(m_off_int)),
          off_int_scale = as.numeric(m_off_int$sig2),
          off_int_aic = as.numeric(AIC(m_off_int))
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={"x0": x0, "x1": x1, "x2": x2, "y": y, "y_exact": y_exact, "w": w_ns},
    )

    # 1. 0-row tensor prediction with na_action="omit" (Wood te/ti + mixed cr/re + Eilers te)
    X_all_nan = np.full((2, 2), np.nan)
    X_cat_nan = np.array([[np.nan, None]], dtype=object)
    m_te_w = GAMCore("te(0, 1, k=4, bs='cr')", method="REML").fit(X2, y)
    m_ti_w = GAMCore(
        "s(0, k=4, bs='cr') + s(1, k=4, bs='cr') + ti(0, 1, k=4, bs='cr')",
        method="REML",
    ).fit(X2, y)
    m_te_re = GAMCore("te(0, 1, bs=['cr', 're'], k=[4, 3])", method="REML").fit(X_cat, y)
    m_te_e = eilers.GAMCore("te(0, 1, n_splines=4)").fit(X2, y)
    assert m_te_w.predict(X_all_nan, na_action="omit").shape == (r["te_na_len"],) == (0,)
    assert m_ti_w.predict(X_all_nan, na_action="omit").shape == (r["ti_na_len"],) == (0,)
    assert m_te_re.predict(X_cat_nan, na_action="omit").shape == (0,)
    assert m_te_e.predict(X_all_nan, na_action="omit").shape == (0,)

    # 2. Eilers summary_dict() SE/cov_scaled consistency + Wood summary_dict(freq, dispersion) vs R
    me = eilers.GAMCore("s(0, k=8) + l(1)").fit(X2, y)
    de = me.summary_dict()
    assert np.allclose(np.sqrt(np.diag(de["cov_scaled"])), de["se"], rtol=1e-12, atol=1e-12)
    de_same = me.summary_dict(dispersion=me.scale_**2)
    assert np.allclose(de_same["se"], de["se"], rtol=1e-12, atol=1e-12)
    assert np.allclose(
        de_same["p_table"][0]["se"], de["p_table"][0]["se"], rtol=1e-12, atol=1e-12
    )
    de_half = me.summary_dict(dispersion=0.5)
    assert np.allclose(
        de_half["s_table"][0]["chi_sq"],
        2.0 * de_same["s_table"][0]["chi_sq"] * (me.scale_**2),
        rtol=1e-6,
    )

    m_sum = GAMCore("s(0, k=8, bs='cr') + l(1)", method="REML").fit(X2, y)
    sd_vp = m_sum.summary_dict(dispersion=0.5)
    sd_ve = m_sum.summary_dict(freq=True, dispersion=0.5)
    assert np.allclose(sd_vp["se"], r["s_vp_se"], rtol=1e-4, atol=1e-5)
    assert np.allclose(sd_ve["se"], r["s_ve_se"], rtol=1e-4, atol=1e-5)
    assert np.allclose(sd_vp["chi_sq"], np.atleast_1d(r["s_vp_chi"]), rtol=1e-4, atol=1e-4)
    assert np.allclose(sd_vp["s_pv"], np.atleast_1d(r["s_vp_pv"]), rtol=5e-3, atol=1e-5)

    # 3. Exact noiseless fits with dispersion=0.5 (unweighted & weighted mean(w) != 1)
    m_ex_s = GAMCore("s(0, k=6)", method="REML").fit(x0[:, None], y_exact)
    sd_ex_s = m_ex_s.summary_dict(dispersion=0.5)
    sd_ex_sf = m_ex_s.summary_dict(freq=True, dispersion=0.5)
    assert np.isclose(sd_ex_s["p_table"][0]["se"], r["ex_s_p_se"], rtol=1e-10)
    assert np.isclose(sd_ex_s["p_table"][0]["p_value"], r["ex_s_p_pv"], rtol=1e-5, atol=1e-12)
    assert np.isclose(sd_ex_s["s_table"][0]["chi_sq"], r["ex_s_chi"], rtol=1e-10, atol=1e-10)
    assert np.isclose(sd_ex_s["s_table"][0]["p_value"], r["ex_s_pv"], atol=1e-6)
    assert np.isclose(sd_ex_sf["p_table"][0]["se"], r["ex_sf_p_se"], rtol=1e-10)

    perm_s = [5, 0, 1, 2, 3, 4]
    m_ex_cr = GAMCore("s(0, k=6, bs='cr', sp=1.5)", method="REML").fit(x0[:, None], y_exact)
    assert np.allclose(
        m_ex_cr.vcov(dispersion=0.5)[np.ix_(perm_s, perm_s)],
        np.asarray(r["ex_cr_vp"]),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.allclose(
        m_ex_cr.vcov(freq=True, dispersion=0.5)[np.ix_(perm_s, perm_s)],
        np.asarray(r["ex_cr_ve"]),
        rtol=1e-10,
        atol=1e-10,
    )
    sd_ex_cr = m_ex_cr.summary_dict(dispersion=0.5)
    assert np.isclose(sd_ex_cr["p_table"][0]["se"], r["ex_cr_p_se"], rtol=1e-10)
    assert np.isclose(sd_ex_cr["s_table"][0]["chi_sq"], r["ex_cr_chi"], rtol=1e-10)
    assert np.isclose(sd_ex_cr["s_table"][0]["p_value"], r["ex_cr_pv"], atol=1e-6)

    perm_l = [1, 0]
    m_ex_l = GAMCore("l(0)", method="REML").fit(x0[:, None], y_exact)
    assert np.allclose(
        m_ex_l.vcov(dispersion=0.5)[np.ix_(perm_l, perm_l)],
        np.asarray(r["ex_l_vp"]),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.allclose(m_ex_l.summary_dict(dispersion=0.5)["se"], r["ex_l_se"], rtol=1e-10)

    m_ex_lw = GAMCore("l(0)", method="REML").fit(x0[:, None], y_exact, weights=w_ns)
    assert np.allclose(
        m_ex_lw.vcov(dispersion=0.5)[np.ix_(perm_l, perm_l)],
        np.asarray(r["ex_lw_vp"]),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.allclose(m_ex_lw.summary_dict(dispersion=0.5)["se"], r["ex_lw_se"], rtol=1e-10)

    m_ex_sw = GAMCore("s(0, k=6, bs='cr', sp=1.5)", method="REML").fit(
        x0[:, None], y_exact, weights=w_ns
    )
    assert np.allclose(
        m_ex_sw.vcov(dispersion=0.5)[np.ix_(perm_s, perm_s)],
        np.asarray(r["ex_sw_vp"]),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.isclose(
        m_ex_sw.summary_dict(dispersion=0.5)["p_table"][0]["se"],
        r["ex_sw_p_se"],
        rtol=1e-10,
    )
    assert np.isclose(
        m_ex_sw.summary_dict(dispersion=0.5)["s_table"][0]["chi_sq"],
        r["ex_sw_chi"],
        rtol=1e-10,
    )

    me_ex = eilers.GAMCore("l(0)").fit(x0[:, None], y_exact)
    assert np.all(np.isfinite(me_ex.vcov(dispersion=0.5)))
    assert np.allclose(
        me_ex.vcov(dispersion=0.5)[np.ix_(perm_l, perm_l)],
        np.asarray(r["ex_l_vp"]),
        rtol=1e-6,
        atol=1e-6,
    )

    # 4. vcov(dispersion=...) rejects invalid values
    for bad_disp in (-1.0, 0.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match=r"dispersion|scale"):
            m_sum.vcov(dispersion=bad_disp)

    # 5 & 11. influence() and cooks_distance() vs R mgcv, plus exact/constant Wood fits
    assert np.allclose(m_sum.influence(), r["hat_sum"], rtol=1e-4, atol=1e-6)
    assert np.allclose(m_sum.cooks_distance(), r["cd_sum"], rtol=1e-4, atol=1e-6)
    assert r["cd_ex_l_na"] == 0
    for m_zero in (
        m_ex_l,
        m_ex_s,
        GAMCore("s(0, k=6)", method="REML").fit(x0[:, None], y_const),
    ):
        cd_z = m_zero.cooks_distance()
        assert np.all(np.isfinite(cd_z)) and np.all(cd_z == 0.0)

    # 6. Rank-deficient X1 in _dependent_smooth_columns + 3 overlapping smooths + te vs mgcv
    A_rd = rng.normal(size=(10, 3))
    X1_rd = np.hstack([A_rd, A_rd, A_rd, A_rd[:, :1]])
    X2_ind = rng.normal(size=(10, 2))
    assert _dependent_smooth_columns(X1_rd, X2_ind, np.sqrt(np.finfo(float).eps)).size == 0
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m_ov = GAMCore(
            "s(0, bs='cr', k=6) + s(0, bs='tp', k=6) + s(0, bs='ps', k=6) + te(0, 1, bs='cr', k=4)",
            method="REML",
        ).fit(X2, y)
    assert [t.n_coefs for t in m_ov._terms] == [int(d) for d in r["ov_dims"]]
    assert np.isclose(m_ov.edf_, r["ov_edf"], atol=1e-3)
    assert np.allclose(m_ov.fitted(), r["ov_fit"], atol=1e-4)

    # 7. Wood GAMCore/LinGAM gridsearch preserves optimizer info + GCV Hessian + matches R
    m_gs_reml = GAMCore("s(0, bs='cr')", method="REML").gridsearch(
        x0[:, None], y, n_splines=[6, 8]
    )
    opt_reml = m_gs_reml.statistics_["optimizer"]
    assert opt_reml["nit"] > 0 and opt_reml["n_starts"] >= 1
    assert opt_reml["grad"] is not None and np.all(np.isfinite(opt_reml["grad"]))
    assert opt_reml["hess"] is not None and opt_reml["hessian_positive_definite"] is True
    assert "Optimizer: L-BFGS-B" in m_gs_reml.check(x0[:, None], y, n_rep=5, seed=0)["summary"]
    assert np.allclose(m_gs_reml.fitted(), r["gs_reml_fit"], atol=1e-4)
    assert np.isclose(m_gs_reml.edf_, r["gs_reml_edf"], atol=1e-3)
    assert np.allclose(
        m_gs_reml.sp_vcov(), np.asarray(r["gs_reml_spvcov"]), rtol=1e-2, atol=1e-3
    )

    m_gs_gcv = WoodLinGAM(bs="cr", method="GCV.Cp").gridsearch(x0, y, n_splines=[6, 8])
    opt_gcv = m_gs_gcv.statistics_["optimizer"]
    assert opt_gcv["nit"] > 0 and opt_gcv["n_starts"] >= 1
    assert opt_gcv["grad"] is not None and np.all(np.isfinite(opt_gcv["grad"]))
    assert opt_gcv["hess"] is not None
    assert "Optimizer: L-BFGS-B" in m_gs_gcv.check(x0, y, n_rep=5, seed=0)["summary"]
    assert np.allclose(m_gs_gcv.fitted(), r["gs_gcv_fit"], atol=1e-4)
    assert np.isclose(m_gs_gcv.edf_, r["gs_gcv_edf"], atol=1e-3)

    # 8. anova() rejects mismatched weights; allows valid nested offset comparison vs R
    m_w1 = GAMCore("l(0)", method="REML").fit(X2, y, weights=np.ones(n))
    m_w2 = GAMCore("l(0) + l(1)", method="REML").fit(X2, y, weights=w_ns)
    with pytest.raises(ValueError, match="same weights"):
        m_w1.anova(m_w2)
    m_off_null = GAMCore("l(0) + offset(1)", method="REML").fit(X2, y)
    m_off_full = GAMCore("l(0) + l(1)", method="REML").fit(X2, y)
    an_off = m_off_null.anova(m_off_full, test="F")
    assert np.isclose(an_off["df"][1], r["an_off_df"], atol=1e-10)
    assert np.isclose(an_off["f_stat"][1], r["an_off_f"], rtol=1e-10)
    assert np.isclose(an_off["p_value"][1], r["an_off_p"], rtol=1e-10)

    # 9. predict(..., na_action="omit") ignores NaN in unused columns
    m_s0 = GAMCore("s(0, k=6, bs='cr')", method="REML").fit(X, y)
    X_unused_nan = X[:5].copy()
    X_unused_nan[2, 2] = np.nan
    p_unused = m_s0.predict(X_unused_nan, na_action="omit")
    assert p_unused.shape == (5,)
    assert np.allclose(p_unused, r["p_unused_omit"], atol=1e-4)

    # 10. Failed gridsearch preserves gamma (Wood) and previous fitted state (Eilers)
    m_lin_g = GAMCore("l(0)", gamma=1.0).fit(X2, y)
    with pytest.raises(ValueError, match="offset length"):
        m_lin_g.gridsearch(X2, y, gamma=2.5, offset=np.array([1.0, 2.0]))
    assert m_lin_g.gamma == 1.0

    m_re_g = WoodLinGAM(bs="re", gamma=1.0).fit(X_cat[:, 1], y)
    with pytest.raises(ValueError, match="offset length"):
        m_re_g.gridsearch(X_cat[:, 1], y, gamma=2.5, offset=np.array([1.0, 2.0]))
    assert m_re_g.gamma == 1.0

    me_gs = eilers.GAMCore("s(0, k=6)").fit(X2, y)
    old_k = me_gs._terms[0].n_splines
    old_pred = me_gs.predict(X2[:4]).copy()
    with pytest.raises(ValueError, match="offset length"):
        me_gs.gridsearch(X2, y, n_splines=[10], lam=[0.5], offset=np.array([1.0, 2.0]))
    assert me_gs._terms[0].n_splines == old_k
    assert np.allclose(me_gs.predict(X2[:4]), old_pred, atol=1e-12)

    # 12. offset-only no-intercept emits no false collinearity warning; with-intercept matches R
    with _warnings.catch_warnings(record=True) as rec_off:
        _warnings.simplefilter("always")
        m_off0 = GAMCore("offset(0)", fit_intercept=False).fit(X2, y)
    assert not any("Near-collinear" in str(w.message) for w in rec_off)
    assert m_off0.statistics_["optimizer"]["ill_conditioned"] is False
    assert m_off0.statistics_["optimizer"]["condition_number"] is None

    m_off_int = GAMCore("offset(0)", fit_intercept=True, method="REML").fit(X2, y)
    assert np.allclose(m_off_int.fitted(), r["off_int_fit"], atol=1e-10)
    assert np.isclose(m_off_int.scale_, r["off_int_scale"], rtol=1e-10)
    assert np.isclose(m_off_int.aic(), r["off_int_aic"], rtol=1e-10)

    # 13. LinGAM.partial_dependence rejects multi-column 2D input
    wl = WoodLinGAM(k=6).fit(x0, y)
    el = eilers.LinGAM(n_splines=6).fit(x0, y)
    with pytest.raises(ValueError, match="1D or single-column"):
        wl.partial_dependence(0, X2)
    with pytest.raises(ValueError, match="1D or single-column"):
        el.partial_dependence(0, X2)

    # 14. summary() matches summary_dict()["summary"]
    assert m_sum.summary() == m_sum.summary_dict()["summary"]
    assert me.summary() == me.summary_dict()["summary"]


def test_ponytail_audit3_fixes_and_mgcv_parity():
    """Verify all ponytail-audit fixes against R mgcv 1.9.4 numerical parity."""
    import warnings as _warnings

    from magli import eilers
    from magli.wood import LinGAM as WoodLinGAM

    rng = np.random.default_rng(2026)
    n = 50
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    g = np.tile(["a", "b", "c"], 17)[:n]
    gi = np.unique(g, return_inverse=True)[1]
    y_noisy = (
        np.sin(2.0 * np.pi * x0)
        + 0.6 * np.cos(2.0 * np.pi * x1)
        + 0.5 * z
        + np.array([0.0, 0.7, -0.4])[gi]
        + rng.normal(0.0, 0.2, n)
    )
    y_exact = 2.0 * x0 + 1.0
    y_const = np.full(n, 3.0)
    w_ns = np.linspace(0.5, 4.0, n)
    w_zero = w_ns.copy()
    w_zero[:5] = 0.0
    x_sat = np.linspace(0.0, 1.0, 6)
    y_sat = np.sin(5.0 * x_sat) + np.array([0.1, -0.2, 0.3, -0.1, 0.2, -0.3])
    x_sat8 = x0[:8]
    y_sat8 = y_noisy[:8]

    X_it = np.empty((n, 4), dtype=object)
    X_it[:, 0] = x0
    X_it[:, 1] = x1
    X_it[:, 2] = z
    X_it[:, 3] = g
    X_nd = X_it[:5].copy()
    X_dup = np.column_stack([x0, z])
    X_ti = np.column_stack([x0, x1])
    X_by = np.column_stack([x0, x1, z])

    r = run_r(
        """
        d <- data.frame(x0=payload$x0, x1=payload$x1, z=payload$z, g=factor(payload$g),
                        y=payload$y_noisy, y_ex=payload$y_exact, y_c=payload$y_const,
                        w=payload$w_ns, wz=payload$w_zero)
        nd <- d[1:5, ]
        ds <- data.frame(x=payload$x_sat, y=payload$y_sat)
        ds8 <- data.frame(x=payload$x_sat8, y=payload$y_sat8)

        # 1. influence (hat) on exact linear and saturated GCV fits
        m_ex_sp <- gam(y_ex ~ s(x0, k=6, bs="cr", sp=1), data=d, method="REML")
        m_ex_w <- gam(y_ex ~ s(x0, k=6, bs="cr", sp=1), data=d, weights=w, method="REML")
        m_ex_wz <- gam(y_ex ~ s(x0, k=6, bs="cr", sp=1), data=d, weights=wz, method="REML")
        m_ex_free <- gam(y_ex ~ s(x0, k=6, bs="cr"), data=d, method="REML")
        m_ex_free_ref <- gam(y_ex ~ s(x0, k=6, bs="cr", sp=m_ex_free$sp), data=d, method="REML")
        m_sat_gcv <- gam(y ~ s(x, k=6, bs="cr", fx=TRUE), data=ds, method="GCV.Cp")

        # 2 & 3. saturated summary(dispersion=...) vs scale=
        m_sat_sc <- gam(y ~ s(x, k=6, bs="cr", fx=TRUE), data=ds, method="REML", scale=1.0)
        s_sat_sc <- summary(m_sat_sc)
        m_sat8_sc <- gam(y ~ s(x, k=10, bs="ps", fx=TRUE), data=ds8, method="REML", scale=0.5)
        s_sat8_sc <- summary(m_sat8_sc)

        # 4. Eilers l(0) vcov vs mgcv
        m_lin <- gam(y ~ x0, data=d, method="REML")

        # 5. Duplicate term labels in predict(exclude=...)
        m_dup <- gam(y ~ s(x0, k=5, bs="cr") + s(x0, k=7, bs="tp") + z, data=d, method="REML")
        pex_dup <- predict(m_dup, newdata=d[1:8, ], exclude="s(x0)")

        # 7. predict(type="iterms", se.fit=TRUE) with iterms.type=1/2, by=, ti(), no-intercept, unconditional=TRUE
        m_it <- gam(y ~ s(x0, k=6, bs="cr") + s(x1, k=6, bs="cr") + z + g, data=d, method="REML")
        p_it1 <- predict(m_it, newdata=nd, type="iterms", se.fit=TRUE)
        p_it2 <- predict(m_it, newdata=nd, type="iterms", se.fit=TRUE, iterms.type=2)
        p_it1_u <- predict(m_it, newdata=nd, type="iterms", se.fit=TRUE, unconditional=TRUE)

        m_by <- gam(y ~ s(x0, k=6, bs="cr", by=z) + s(x1, k=6, bs="cr"), data=d, method="REML")
        p_by_it1 <- predict(m_by, newdata=nd, type="iterms", se.fit=TRUE)

        m_ti <- gam(y ~ s(x0, k=5, bs="cr") + s(x1, k=5, bs="cr") + ti(x0, x1, k=4, bs="cr"), data=d, method="REML")
        p_ti_it1 <- predict(m_ti, newdata=nd, type="iterms", se.fit=TRUE)
        p_ti_it2 <- predict(m_ti, newdata=nd, type="iterms", se.fit=TRUE, iterms.type=2)

        m_noint <- gam(y ~ -1 + s(x0, k=6, bs="cr") + z, data=d, method="REML")
        p_noint_it1 <- predict(m_noint, newdata=nd, type="iterms", se.fit=TRUE)

        m_it_w <- gam(y ~ s(x0, k=6, bs="cr", sp=1) + z, data=d, weights=w, method="REML")
        p_it_w <- predict(m_it_w, newdata=nd, type="iterms", se.fit=TRUE)
        m_it_wz <- gam(y ~ s(x0, k=6, bs="cr", sp=1) + z, data=d, weights=wz, method="REML")
        p_it_wz <- predict(m_it_wz, newdata=nd, type="iterms", se.fit=TRUE)

        # 8. GCV.Cp on noiseless linear and constant data
        m_gcv_ex <- gam(y_ex ~ s(x0, k=10, bs="cr"), data=d, method="GCV.Cp")
        m_gcv_c <- gam(y_c ~ s(x0, k=10, bs="cr"), data=d, method="GCV.Cp")

        cat(toJSON(list(
          hat_ex_sp = as.numeric(m_ex_sp$hat),
          hat_ex_w = as.numeric(m_ex_w$hat),
          hat_ex_wz = as.numeric(m_ex_wz$hat),
          hat_ex_free_sp = as.numeric(m_ex_free$sp),
          hat_ex_free = as.numeric(m_ex_free_ref$hat),
          hat_sat_gcv = as.numeric(m_sat_gcv$hat),
          sat_sc_p_t = as.numeric(s_sat_sc$p.t),
          sat_sc_p_pv = as.numeric(s_sat_sc$p.pv),
          sat_sc_s_ref = as.numeric(s_sat_sc$s.table[, 2]),
          sat_sc_s_chi = as.numeric(s_sat_sc$s.table[, 3]),
          sat_sc_s_pv = as.numeric(s_sat_sc$s.table[, 4]),
          sat8_sc_p_t = as.numeric(s_sat8_sc$p.t),
          sat8_sc_p_pv = as.numeric(s_sat8_sc$p.pv),
          sat8_sc_s_ref = as.numeric(s_sat8_sc$s.table[, 2]),
          sat8_sc_s_chi = as.numeric(s_sat8_sc$s.table[, 3]),
          sat8_sc_s_pv = as.numeric(s_sat8_sc$s.table[, 4]),
          lin_vcov = unname(vcov(m_lin)),
          dup_pex = as.numeric(pex_dup),
          it_sp = as.numeric(m_it$sp),
          it_fit = unname(as.matrix(p_it1$fit)),
          it1_se = unname(as.matrix(p_it1$se.fit)),
          it2_se = unname(as.matrix(p_it2$se.fit)),
          it1_u_se = unname(as.matrix(p_it1_u$se.fit)),
          by_sp = as.numeric(m_by$sp),
          by_it1_se = unname(as.matrix(p_by_it1$se.fit)),
          ti_sp = as.numeric(m_ti$sp),
          ti_it1_se = unname(as.matrix(p_ti_it1$se.fit)),
          ti_it2_se = unname(as.matrix(p_ti_it2$se.fit)),
          noint_sp = as.numeric(m_noint$sp),
          noint_it1_se = unname(as.matrix(p_noint_it1$se.fit)),
          it_w_se = unname(as.matrix(p_it_w$se.fit)),
          it_wz_se = unname(as.matrix(p_it_wz$se.fit)),
          gcv_ex_fit = as.numeric(fitted(m_gcv_ex)),
          gcv_c_fit = as.numeric(fitted(m_gcv_c))
        ), digits=15, auto_unbox=TRUE))
        """,
        payload={
            "x0": x0, "x1": x1, "z": z, "g": g, "y_noisy": y_noisy,
            "y_exact": y_exact, "y_const": y_const, "w_ns": w_ns, "w_zero": w_zero,
            "x_sat": x_sat, "y_sat": y_sat, "x_sat8": x_sat8, "y_sat8": y_sat8,
        },
    )

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")

        # 1. influence() on exact linear, weighted, zero-weight, constant, saturated, and Eilers y=0
        m_ex_sp = WoodLinGAM(k=6, bs="cr", sp=1.0, method="REML").fit(x0, y_exact)
        assert np.allclose(m_ex_sp.influence(), r["hat_ex_sp"], rtol=1e-6, atol=1e-8)
        assert np.isclose(np.sum(m_ex_sp.influence()), m_ex_sp.edf_, rtol=1e-10)

        m_ex_w = WoodLinGAM(k=6, bs="cr", sp=1.0, method="REML").fit(x0, y_exact, weights=w_ns)
        assert np.allclose(m_ex_w.influence(), r["hat_ex_w"], rtol=1e-6, atol=1e-8)
        assert np.isclose(np.sum(m_ex_w.influence()), m_ex_w.edf_, rtol=1e-10)

        m_ex_wz = WoodLinGAM(k=6, bs="cr", sp=1.0, method="REML").fit(x0, y_exact, weights=w_zero)
        assert np.all(m_ex_wz.influence()[:5] == 0.0)
        assert np.allclose(m_ex_wz.influence(), r["hat_ex_wz"], rtol=1e-6, atol=1e-8)
        assert np.isclose(np.sum(m_ex_wz.influence()), m_ex_wz.edf_, rtol=1e-10)

        m_ex_free = WoodLinGAM(k=6, bs="cr", sp=float(r["hat_ex_free_sp"]), method="REML").fit(x0, y_exact)
        assert np.allclose(m_ex_free.influence(), r["hat_ex_free"], rtol=1e-6, atol=1e-8)
        m_ex_auto = WoodLinGAM(k=6, bs="cr", method="REML").fit(x0, y_exact)
        assert np.isclose(np.sum(m_ex_auto.influence()), m_ex_auto.edf_, rtol=1e-10)

        m_sat_gcv = WoodLinGAM(k=6, bs="cr", sp=0.0, method="GCV.Cp").fit(x_sat, y_sat)
        assert np.allclose(m_sat_gcv.influence(), r["hat_sat_gcv"], rtol=1e-6, atol=1e-8)

        m_c = WoodLinGAM(k=6, bs="cr", method="REML").fit(x0, y_const)
        assert np.isclose(np.sum(m_c.influence()), m_c.edf_, rtol=1e-10)

        me_zero = eilers.LinGAM(n_splines=6, lam=1.0).fit(x0, np.zeros(n))
        assert np.isclose(np.sum(me_zero.influence()), me_zero.edf_, rtol=1e-6)

        # 2. Eilers saturated detection + known-dispersion summary parity with R
        me_sat8 = eilers.LinGAM(n_splines=8, lam=0.0).fit(x_sat, y_sat)
        assert me_sat8.statistics_["saturated"] is True
        assert np.isnan(me_sat8.scale_)
        assert np.all(np.isnan(me_sat8.statistics_["f_stat_per_term"]))
        assert np.all(np.isnan(me_sat8.statistics_["p_values_per_term"]))
        assert np.isclose(np.sum(me_sat8.influence()), me_sat8.edf_, rtol=1e-6)
        assert "saturated model" in me_sat8.summary()
        assert np.isfinite(me_sat8.loglikelihood())
        assert np.isfinite(me_sat8.aic())
        assert np.isfinite(me_sat8.bic())

        me_sat6 = eilers.LinGAM(n_splines=6, lam=0.0).fit(x_sat, y_sat)
        assert me_sat6.statistics_["saturated"] is True
        sd_e6 = me_sat6.summary_dict(dispersion=1.0)
        assert np.isclose(sd_e6["s_table"][0]["chi_sq"], r["sat_sc_s_chi"], rtol=1e-4, atol=1e-5)
        assert np.isclose(sd_e6["s_table"][0]["p_value"], r["sat_sc_s_pv"], rtol=1e-4, atol=1e-5)
        assert "saturated model" not in sd_e6["summary"]

        # 3. Wood saturated summary(dispersion=...) matches scale= and R mgcv
        m_sat_est = WoodLinGAM(k=6, bs="cr", sp=0.0, method="REML").fit(x_sat, y_sat)
        assert m_sat_est.statistics_["saturated"] is True
        sd_sat = m_sat_est.summary_dict(dispersion=1.0)
        m_sat_sc = WoodLinGAM(k=6, bs="cr", sp=0.0, method="REML", scale=1.0).fit(x_sat, y_sat)
        sd_sat_sc = m_sat_sc.summary_dict()
        assert np.isclose(sd_sat["s_table"][0]["chi_sq"], r["sat_sc_s_chi"], rtol=1e-5, atol=1e-6)
        assert np.isclose(sd_sat["s_table"][0]["p_value"], r["sat_sc_s_pv"], rtol=1e-5, atol=1e-6)
        assert np.isclose(sd_sat["s_table"][0]["ref_df"], r["sat_sc_s_ref"], atol=1e-6)
        assert np.allclose(sd_sat["p_t"], np.atleast_1d(r["sat_sc_p_t"]), rtol=1e-5, atol=1e-6)
        assert np.allclose(sd_sat["p_pv"], np.atleast_1d(r["sat_sc_p_pv"]), rtol=1e-5, atol=1e-6)
        assert np.isclose(sd_sat["s_table"][0]["chi_sq"], sd_sat_sc["s_table"][0]["chi_sq"], rtol=1e-6)
        assert "saturated model" not in sd_sat["summary"]

        m_sat8_est = GAMCore("s(0, k=10, bs='ps', fx=True)", method="REML").fit(x_sat8[:, None], y_sat8)
        assert m_sat8_est.statistics_["saturated"] is True
        sd_sat8 = m_sat8_est.summary_dict(dispersion=0.5)
        assert np.isclose(sd_sat8["s_table"][0]["chi_sq"], r["sat8_sc_s_chi"], rtol=1e-3, atol=1e-4)
        assert np.isclose(sd_sat8["s_table"][0]["p_value"], r["sat8_sc_s_pv"], rtol=1e-3, atol=1e-5)
        assert np.isclose(sd_sat8["s_table"][0]["ref_df"], r["sat8_sc_s_ref"], atol=1e-6)
        assert np.allclose(sd_sat8["p_t"], np.atleast_1d(r["sat8_sc_p_t"]), rtol=1e-4, atol=1e-5)
        assert np.allclose(sd_sat8["p_pv"], np.atleast_1d(r["sat8_sc_p_pv"]), rtol=1e-4, atol=1e-5)
        assert "saturated model" not in sd_sat8["summary"]

        # 4. Eilers vcov() matches summary()/predict() SEs and Ve_unscaled
        me_sp = eilers.LinGAM(n_splines=8, lam=0.5).fit(x0, y_noisy)
        assert np.allclose(np.sqrt(np.diag(me_sp.vcov())), me_sp.statistics_["se"], rtol=1e-12, atol=1e-12)
        assert np.allclose(me_sp.vcov(), me_sp.statistics_["Ve"], rtol=1e-12, atol=1e-12)
        assert np.allclose(
            me_sp.vcov(dispersion=2.0), 2.0 * me_sp.statistics_["Ve_unscaled"], rtol=1e-12, atol=1e-12
        )
        assert np.allclose(
            me_sp.vcov(sandwich=True), me_sp.vcov(sandwich=True, freq=True), rtol=1e-12, atol=1e-12
        )
        assert "scale reported as 0" not in m_ex_sp.summary(dispersion=1.0)
        assert "constant response" not in m_c.summary(dispersion=1.0)
        me_lin = eilers.GAMCore("l(0)").fit(x0[:, None], y_noisy)
        perm_lin = [1, 0]
        assert np.allclose(
            me_lin.vcov()[np.ix_(perm_lin, perm_lin)],
            np.asarray(r["lin_vcov"]),
            rtol=1e-5,
            atol=1e-6,
        )

        # 5. Duplicate term labels in predict(exclude=...) and predict(terms=...)
        m_dup = GAMCore("s(0, k=5, bs='cr') + s(0, k=7, bs='tp') + l(1)", method="REML").fit(X_dup, y_noisy)
        assert np.allclose(m_dup.predict(X_dup[:8], exclude="s(0)"), r["dup_pex"], rtol=1e-3, atol=1e-4)
        p_dup_terms = m_dup.predict(X_dup[:8], type="terms", terms="s(0)")
        assert p_dup_terms.shape == (8, 2)
        assert list(p_dup_terms.names) == ["s(0)", "s(0)"]

        # 7. predict(type="iterms", se_fit=True) & iterms.type=1/2 parity with R mgcv
        it_sp = [float(v) for v in np.atleast_1d(r["it_sp"])]
        m_it = GAMCore(
            f"s(0, k=6, bs='cr', sp={it_sp[0]!r}) + s(1, k=6, bs='cr', sp={it_sp[1]!r}) "
            "+ l(2) + f(3, coding='dummy')",
            method="REML",
        ).fit(X_it, y_noisy)
        fit_it1, se_it1 = m_it.predict(X_nd, type="iterms", se_fit=True)
        _, se_it2 = m_it.predict(X_nd, type="iterms", se_fit=True, iterms_type=2)
        _, se_it2_alias = m_it.predict(X_nd, type="iterms", se_fit=True, **{"iterms.type": 2})
        assert np.allclose(fit_it1, np.asarray(r["it_fit"]), atol=1e-6)
        assert np.allclose(se_it1, np.asarray(r["it1_se"]), rtol=1e-5, atol=1e-6)
        assert np.allclose(se_it2, np.asarray(r["it2_se"]), rtol=1e-5, atol=1e-6)
        assert np.allclose(se_it2_alias, se_it2, atol=1e-12)

        # Free REML fit verifies unconditional=True with type="iterms"
        m_it_free = GAMCore(
            "s(0, k=6, bs='cr') + s(1, k=6, bs='cr') + l(2) + f(3, coding='dummy')",
            method="REML",
        ).fit(X_it, y_noisy)
        _, se_it1_u = m_it_free.predict(X_nd, type="iterms", se_fit=True, unconditional=True)
        assert np.allclose(se_it1_u, np.asarray(r["it1_u_se"]), rtol=1e-3, atol=1e-4)

        # Unabsorbed by= term vs absorbed smooth in iterms
        by_sp = [float(v) for v in np.atleast_1d(r["by_sp"])]
        m_by = GAMCore(
            f"s(0, k=6, bs='cr', by=2, sp={by_sp[0]!r}) + s(1, k=6, bs='cr', sp={by_sp[1]!r})",
            method="REML",
        ).fit(X_by, y_noisy)
        _, se_by_it1 = m_by.predict(X_by[:5], type="iterms", se_fit=True)
        assert np.allclose(se_by_it1, np.asarray(r["by_it1_se"]), rtol=1e-5, atol=1e-6)

        # ti() model distinguishes iterms.type=1 from iterms.type=2
        ti_sp = [float(v) for v in np.atleast_1d(r["ti_sp"])]
        m_ti = GAMCore(
            f"s(0, k=5, bs='cr', sp={ti_sp[0]!r}) + s(1, k=5, bs='cr', sp={ti_sp[1]!r}) "
            f"+ ti(0, 1, k=4, bs='cr', sp=[{ti_sp[2]!r}, {ti_sp[3]!r}])",
            method="REML",
        ).fit(X_ti, y_noisy)
        _, se_ti_it1 = m_ti.predict(X_ti[:5], type="iterms", se_fit=True)
        _, se_ti_it2 = m_ti.predict(X_ti[:5], type="iterms", se_fit=True, iterms_type=2)
        assert np.allclose(se_ti_it1, np.asarray(r["ti_it1_se"]), rtol=1e-5, atol=1e-6)
        assert np.allclose(se_ti_it2, np.asarray(r["ti_it2_se"]), rtol=1e-5, atol=1e-6)
        assert np.max(np.abs(se_ti_it1 - se_ti_it2)) > 1e-4

        # No-intercept model with iterms
        noint_sp = float(np.atleast_1d(r["noint_sp"])[0])
        m_noint = GAMCore(
            f"s(0, k=6, bs='cr', sp={noint_sp!r}) + l(1)",
            fit_intercept=False,
            method="REML",
        ).fit(X_dup, y_noisy)
        _, se_noint_it1 = m_noint.predict(X_dup[:5], type="iterms", se_fit=True)
        assert np.allclose(se_noint_it1, np.asarray(r["noint_it1_se"]), rtol=1e-5, atol=1e-6)

        # Weighted and zero-weight iterms SE parity with R mgcv
        m_it_w = GAMCore("s(0, k=6, bs='cr', sp=1.0) + l(1)", method="REML").fit(
            X_dup, y_noisy, weights=w_ns
        )
        _, se_it_w = m_it_w.predict(X_dup[:5], type="iterms", se_fit=True)
        assert np.allclose(se_it_w, np.asarray(r["it_w_se"]), rtol=1e-5, atol=1e-6)
        m_it_wz = GAMCore("s(0, k=6, bs='cr', sp=1.0) + l(1)", method="REML").fit(
            X_dup, y_noisy, weights=w_zero
        )
        _, se_it_wz = m_it_wz.predict(X_dup[:5], type="iterms", se_fit=True)
        assert np.allclose(se_it_wz, np.asarray(r["it_wz_se"]), rtol=1e-5, atol=1e-6)

        with pytest.raises(ValueError, match="iterms_type"):
            m_it.predict(X_nd, type="iterms", se_fit=True, iterms_type=3)
        with pytest.raises(ValueError, match="iterms_type"):
            m_it.predict(X_nd, type="iterms", se_fit=True, iterms_type=True)

        # 8. GCV.Cp noiseless linear & constant convergence + extreme scale invariance
        m_gcv_ex = WoodLinGAM(k=10, bs="cr", method="GCV.Cp").fit(x0, y_exact)
        assert m_gcv_ex.statistics_["optimizer"]["success"] is True
        assert np.allclose(m_gcv_ex.fitted(), r["gcv_ex_fit"], atol=1e-10)
        m_gcv_c = WoodLinGAM(k=10, bs="cr", method="GCV.Cp").fit(x0, y_const)
        assert m_gcv_c.statistics_["optimizer"]["success"] is True
        assert np.allclose(m_gcv_c.fitted(), r["gcv_c_fit"], atol=1e-10)
        for sc in (1e-100, 1e100):
            m_sc = WoodLinGAM(k=8, bs="cr", method="GCV.Cp").fit(x0, y_noisy * sc)
            assert np.all(np.isfinite(m_sc.fitted()))
            assert np.allclose(m_sc.fitted() / sc, WoodLinGAM(k=8, bs="cr", method="GCV.Cp").fit(x0, y_noisy).fitted(), rtol=1e-5, atol=1e-5)

        # 12. Wood LinGAM.n_splines setter clears stale auto sp but keeps user-fixed sp
        m_auto = WoodLinGAM(k=6, bs="cr").fit(x0, y_noisy)
        assert m_auto.lam is not None
        m_auto.n_splines = 8
        assert not m_auto.is_fitted
        assert m_auto.lam is None

        m_fixed = WoodLinGAM(k=6, bs="cr", sp=2.0).fit(x0, y_noisy)
        m_fixed.n_splines = 8
        assert not m_fixed.is_fitted
        assert m_fixed.lam == 2.0


def test_ponytail_audit2_fixes_vs_mgcv():
    """Verify all 11 audit fixes against R mgcv on exact edge-case configs."""
    import warnings as _warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from magli import eilers
    from magli.wood import LinGAM as WoodLinGAM

    rng = np.random.default_rng(42)

    # Fix #1: zero-weight factor level (noisy and exact) + all-zero linear column
    g_zw = np.array(["a", "a", "a", "b", "b", "b", "c"], dtype=object)
    x_zw = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    y_zw = np.array([1.0, 1.3, 1.1, 2.2, 2.0, 2.4, 99.0])
    y_zw_ex = np.array([1.0, 1.1, 1.2, 2.0, 2.1, 2.2, 99.0])
    w_zw = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    X_zw = np.column_stack([g_zw, x_zw]).astype(object)

    # Fix #2: overlapping smooths with fx=True (all 3 combos)
    X_ov = rng.uniform(0.0, 1.0, (100, 2))
    y_ov = np.sin(2.0 * np.pi * X_ov[:, 0]) + X_ov[:, 0] * X_ov[:, 1] + rng.normal(0.0, 0.1, 100)

    # Fix #3 & #4: exact linear, constant response, and saturated parametric tables
    x30 = np.linspace(0.0, 1.0, 30)
    y_lin = 2.0 * x30 + 1.0
    y_const = np.full(30, 5.0)
    xs5 = np.linspace(0.0, 1.0, 5)
    ys5 = np.array([1.0, 2.0, 1.5, 3.0, 2.5])

    # Fix #5: factor + smooth on same discrete numeric column
    x_fs = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), 5)
    y_fs = x_fs**2 + 0.1 * rng.normal(size=20)

    # Fix #6 & #11: Wood LinGAM setter refit and weighted/offset multi-lam gridsearch
    x_gs = np.linspace(0.0, 1.0, 60)
    w_gs = np.linspace(0.5, 2.0, 60)
    off_gs = 0.3 * np.cos(2.0 * np.pi * x_gs)
    y_gs = np.sin(2.0 * np.pi * x_gs) + off_gs + rng.normal(0.0, 0.15, 60)
    lam_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    # Fix #1: all-zero linear column
    x_zcol = np.column_stack([np.zeros(30), x30])
    y_zcol = np.sin(2.0 * np.pi * x30) + 1.0 + rng.normal(0.0, 0.1, 30)

    r = run_r(
        """
        # 1. Zero-weight factor (noisy & exact)
        d_zw <- data.frame(g = factor(payload$g_zw), x = payload$x_zw, y = payload$y_zw)
        m_zw <- gam(y ~ g + x, data = d_zw, weights = payload$w_zw, method = "REML")
        s_zw <- summary(m_zw)$p.table
        nd_c <- data.frame(g = factor("c", levels = levels(d_zw$g)), x = 0.5)
        nd_a <- data.frame(g = factor("a", levels = levels(d_zw$g)), x = 0.1)
        p_zw_c <- predict(m_zw, newdata = nd_c, se.fit = TRUE)
        p_zw_a <- predict(m_zw, newdata = nd_a, se.fit = TRUE)

        d_zwe <- data.frame(g = factor(payload$g_zw), x = payload$x_zw, y = payload$y_zw_ex)
        m_zwe <- suppressWarnings(gam(y ~ g + x, data = d_zwe, weights = payload$w_zw, method = "REML"))
        s_zwe <- summary(m_zwe)$p.table

        # 1b. All-zero linear column
        d_zc <- data.frame(z = payload$z_col, x = payload$x30, y = payload$y_zcol)
        m_zc <- gam(y ~ z + s(x, bs = "cr", k = 6), data = d_zc, method = "REML")

        # 2. Overlapping fx=TRUE smooths
        d_ov <- data.frame(x0 = payload$x0, x1 = payload$x1, y = payload$y_ov)
        pack_ov <- function(m) list(
          dims = as.numeric(sapply(m$smooth, function(s) s$df)),
          rank = m$rank,
          np = length(coef(m)),
          edf = as.numeric(summary(m)$s.table[, 1]),
          fitted = as.numeric(fitted(m)),
          rss = sum(residuals(m)^2)
        )
        m_ff <- gam(y ~ s(x0, bs = "cr", k = 5, fx = TRUE) + te(x0, x1, bs = "cr", k = 5, fx = TRUE), data = d_ov, method = "REML")
        m_fp <- gam(y ~ s(x0, bs = "cr", k = 5, fx = TRUE) + te(x0, x1, bs = "cr", k = 5), data = d_ov, method = "REML")
        m_pf <- gam(y ~ s(x0, bs = "cr", k = 5) + te(x0, x1, bs = "cr", k = 5, fx = TRUE), data = d_ov, method = "REML")

        # 3 & 4. Exact linear, constant response, saturated
        d30 <- data.frame(x = payload$x30, y_lin = payload$y_lin, y_const = payload$y_const)
        m_lin <- suppressWarnings(gam(y_lin ~ x, data = d30, method = "REML"))
        s_lin <- summary(m_lin)$p.table
        m_const <- suppressWarnings(gam(y_const ~ s(x, bs = "ps", k = 10), sp = 1.0, data = d30, method = "GCV.Cp"))
        ds5 <- data.frame(x = payload$xs5, y = payload$ys5)
        m_sat <- suppressWarnings(gam(y ~ s(x, bs = "cr", k = 5, fx = TRUE), data = ds5, method = "GCV.Cp"))

        # 5. Factor + smooth on same discrete column
        d_fs <- data.frame(x = payload$x_fs, f = factor(payload$x_fs), y = payload$y_fs)
        m_fs <- gam(y ~ f + s(x, bs = "cr", k = 4), data = d_fs, method = "REML")
        nd_fs <- data.frame(x = c(0, 1, 2, 3), f = factor(c(0, 1, 2, 3)))

        # 11. Weighted + offset multi-lam gridsearch
        d_gs <- data.frame(x = payload$x_gs, y = payload$y_gs, off = payload$off_gs)
        gs_fits <- lapply(payload$lam_grid, function(l) {
          m <- gam(y ~ s(x, bs = "cr", k = 8), data = d_gs, weights = payload$w_gs, offset = off, sp = l, method = "REML")
          list(lam = l, score = as.numeric(m$gcv.ubre), edf = sum(m$edf), fitted = as.numeric(fitted(m)), coef = as.numeric(coef(m)))
        })
        scores <- sapply(gs_fits, function(z) z$score)
        best_i <- which.min(scores)

        cat(toJSON(list(
          zw_coef = as.numeric(coef(m_zw)),
          zw_se = as.numeric(s_zw[, 2]),
          zw_p = as.numeric(s_zw[, 4]),
          zw_vp_diag = as.numeric(diag(m_zw$Vp)),
          zw_pred_c = as.numeric(p_zw_c$fit),
          zw_se_c = as.numeric(p_zw_c$se.fit),
          zw_pred_a = as.numeric(p_zw_a$fit),
          zw_se_a = as.numeric(p_zw_a$se.fit),
          zw_rank = m_zw$rank,
          zwe_coef = as.numeric(coef(m_zwe)),
          zwe_p = as.numeric(s_zwe[, 4]),
          zc_coef0 = as.numeric(coef(m_zc)["z"]),
          zc_pred1 = as.numeric(predict(m_zc, newdata = data.frame(z = 1.0, x = 0.5))),
          ov_ff = pack_ov(m_ff),
          ov_fp = pack_ov(m_fp),
          ov_pf = pack_ov(m_pf),
          lin_p = as.numeric(s_lin[, 4]),
          const_s_p = as.numeric(summary(m_const)$s.table[, 4]),
          const_p_p = as.numeric(summary(m_const)$p.table[, 4]),
          sat_p_t = as.numeric(summary(m_sat)$p.table[, 3]),
          sat_p_p = as.numeric(summary(m_sat)$p.table[, 4]),
          fs_pred = as.numeric(predict(m_fs, newdata = nd_fs)),
          gs_best = gs_fits[[best_i]]
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "g_zw": g_zw.tolist(),
            "x_zw": x_zw,
            "y_zw": y_zw,
            "y_zw_ex": y_zw_ex,
            "w_zw": w_zw,
            "z_col": x_zcol[:, 0],
            "x30": x30,
            "y_zcol": y_zcol,
            "x0": X_ov[:, 0],
            "x1": X_ov[:, 1],
            "y_ov": y_ov,
            "y_lin": y_lin,
            "y_const": y_const,
            "xs5": xs5,
            "ys5": ys5,
            "x_fs": x_fs,
            "y_fs": y_fs,
            "x_gs": x_gs,
            "w_gs": w_gs,
            "off_gs": off_gs,
            "y_gs": y_gs,
            "lam_grid": lam_grid,
        },
    )

    def _is_nan(v):
        return v == "NaN" or (isinstance(v, float) and np.isnan(v))

    # --- Fix #1: zero-weight factor level (noisy & exact) + all-zero linear col ---
    perm_zw = [3, 0, 1, 2]  # mgcv: [intercept, gb, gc, x] vs magli: [gb, gc, x, intercept]
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m_zw = GAMCore("f(0) + l(1)", method="REML").fit(X_zw, y_zw, weights=w_zw)
        m_zwe = GAMCore("f(0) + l(1)", method="REML").fit(X_zw, y_zw_ex, weights=w_zw)
        m_zc = GAMCore("l(0) + s(1, bs='cr', k=6)", method="REML").fit(x_zcol, y_zcol)
    assert np.all(np.isfinite(m_zw.coef_))
    assert np.allclose(m_zw.coef_[perm_zw], r["zw_coef"], rtol=1e-10, atol=1e-10)
    assert np.allclose(m_zw.statistics_["se"][perm_zw], r["zw_se"], rtol=1e-10, atol=1e-10)
    assert np.allclose(np.diag(m_zw.statistics_["Vp"])[perm_zw], r["zw_vp_diag"], rtol=1e-10, atol=1e-10)
    assert m_zw.statistics_["optimizer"]["rank"] == r["zw_rank"]
    sd_zw = m_zw.summary_dict()
    assert _is_nan(r["zw_p"][2]) and np.isnan(sd_zw["p_table"][2]["p_value"])
    assert np.allclose(sd_zw["p_pv"][[0, 1, 3]], [r["zw_p"][0], r["zw_p"][1], r["zw_p"][3]], rtol=1e-8, atol=1e-10)
    pred_c, se_c = m_zw.predict(np.array([["c", 0.5]], dtype=object), se_fit=True)
    pred_a, se_a = m_zw.predict(np.array([["a", 0.1]], dtype=object), se_fit=True)
    assert np.isclose(pred_c[0], r["zw_pred_c"], rtol=1e-10, atol=1e-10)
    assert np.isclose(se_c[0], r["zw_se_c"], rtol=1e-10, atol=1e-10)
    assert np.isclose(pred_a[0], r["zw_pred_a"], rtol=1e-10, atol=1e-10)
    assert np.isclose(se_a[0], r["zw_se_a"], rtol=1e-10, atol=1e-10)
    assert np.allclose(m_zwe.coef_[perm_zw], r["zwe_coef"], rtol=1e-10, atol=1e-10)
    sd_zwe = m_zwe.summary_dict()
    assert np.isnan(sd_zwe["p_table"][2]["p_value"])
    assert m_zc.coef_[0] == 0.0 and r["zc_coef0"] == 0.0
    assert np.isclose(m_zc.predict(np.array([[1.0, 0.5]]))[0], r["zc_pred1"], rtol=1e-4, atol=1e-4)

    # --- Fix #2: overlapping smooths with fx=True ---
    for key, formula in (
        ("ov_ff", "s(0, bs='cr', k=5, fx=True) + te(0, 1, bs='cr', k=5, fx=True)"),
        ("ov_fp", "s(0, bs='cr', k=5, fx=True) + te(0, 1, bs='cr', k=5)"),
        ("ov_pf", "s(0, bs='cr', k=5) + te(0, 1, bs='cr', k=5, fx=True)"),
    ):
        rr = r[key]
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            m_ov = GAMCore(formula, method="REML").fit(X_ov, y_ov)
        assert [t.n_coefs for t in m_ov._terms] == rr["dims"]
        assert m_ov.statistics_["optimizer"]["rank"] == rr["rank"]
        assert len(m_ov.coef_) == rr["np"]
        assert np.allclose(m_ov.statistics_["edf_per_term"], rr["edf"], rtol=1e-3, atol=1e-3)
        assert np.allclose(m_ov.fitted(), rr["fitted"], rtol=1e-3, atol=1e-3)
        assert np.isclose(m_ov.statistics_["rss"], rr["rss"], rtol=1e-3, atol=1e-4)

    # --- Fix #3 & #4: exact linear, constant response, and saturated parametric tables ---
    m_lin = GAMCore("l(0)", method="REML").fit(x30[:, None], y_lin)
    sd_lin = m_lin.summary_dict()
    assert np.allclose([row["p_value"] for row in sd_lin["p_table"]], r["lin_p"], atol=1e-12)
    assert all(np.isinf(row["t"]) and row["t"] > 0 for row in sd_lin["p_table"])

    m_const_e = eilers.GAMCore("s(0, n_splines=10, lam=1.0)").fit(x30[:, None], y_const)
    sd_const_e = m_const_e.summary_dict()
    assert m_const_e.statistics_["constant_response"] is True
    assert sd_const_e["s_table"][0]["f"] == 0.0
    assert sd_const_e["s_table"][0]["p_value"] == 1.0
    assert r["const_s_p"] == 1.0
    assert r["const_p_p"] == 0.0 or r["const_p_p"] < 1e-100
    assert sd_const_e["p_table"][0]["p_value"] < 1e-100

    m_sat_w = GAMCore("s(0, bs='cr', k=5, fx=True)", method="GCV.Cp").fit(xs5[:, None], ys5)
    sd_sat_w = m_sat_w.summary_dict()
    assert _is_nan(r["sat_p_p"])
    assert np.isnan(sd_sat_w["p_table"][0]["p_value"])
    assert np.isnan(sd_sat_w["p_table"][0]["t"])

    m_sat_e = eilers.GAMCore("s(0, n_splines=5, lam=0.0)").fit(xs5[:, None], ys5)
    sd_sat_e = m_sat_e.summary_dict()
    assert m_sat_e.statistics_["saturated"] is True
    assert np.isnan(sd_sat_e["p_table"][0]["p_value"])
    assert np.isnan(sd_sat_e["p_table"][0]["t"])

    # --- Fix #5: factor + smooth on same discrete numeric column ---
    for GamCls, formula in (
        (GAMCore, "f(0, coding='dummy') + s(0, bs='cr', k=4)"),
        (eilers.GAMCore, "f(0, coding='dummy') + s(0, n_splines=4)"),
    ):
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            m_fs = GamCls(formula).fit(x_fs[:, None], y_fs)
        fig, _ = m_fs.plot_decomposition(x_fs[:, None], y_fs)
        plt.close(fig)
        if GamCls is GAMCore:
            preds_fs = m_fs.predict(np.array([0.0, 1.0, 2.0, 3.0])[:, None])
            assert np.allclose(preds_fs, r["fs_pred"], rtol=1e-4, atol=1e-4)

    # --- Fix #6: LinGAM setters clear all stale fit state ---
    for Cls, kw in (
        (WoodLinGAM, {"k": 8, "bs": "cr"}),
        (eilers.LinGAM, {"n_splines": 8}),
    ):
        m_st = Cls(**kw).fit(x30, y_zcol)
        assert m_st.statistics_ is not None and m_st.design_matrix_ is not None
        m_st.lam = 2.0
        assert not m_st.is_fitted
        assert m_st.statistics_ is None
        assert m_st.design_matrix_ is None
        assert m_st._training_x is None
        assert m_st._training_y is None
        assert m_st.knots_ is None and m_st.edge_knots_ is None
        m_st.fit(x30, y_zcol)
        m_st.n_splines = 10
        assert not m_st.is_fitted
        assert m_st.statistics_ is None and m_st.design_matrix_ is None
        assert m_st.knots_ is None and m_st.edge_knots_ is None

    # --- Fix #7: _parse_wood_sp validation on both s() and te() ---
    with pytest.raises(ValueError, match="Specify only one of 'fx=True' or 'sp'"):
        GAMCore("s(0, fx=True, sp=1.0)")
    with pytest.raises(ValueError, match="Specify only one of 'fx=True' or 'sp'"):
        GAMCore("te(0, 1, fx=True, sp=1.0)")
    with pytest.raises(ValueError, match="select=True"):
        GAMCore("s(0, sp=1.0)", select=True)
    with pytest.raises(ValueError, match="select=True"):
        GAMCore("te(0, 1, sp=1.0)", select=True)

    # --- Fix #10: invalid offset fails fast with actual offset ValueError ---
    with pytest.raises(ValueError, match="offset length"):
        GAMCore("s(0, k=6)").gridsearch(x30[:, None], y_zcol, n_splines=[6, 8], offset=np.ones(5))
    with pytest.raises(ValueError, match="offset must be finite"):
        WoodLinGAM(k=6).gridsearch(x30, y_zcol, lam=[0.1, 1.0], offset=np.r_[np.nan, np.zeros(29)])

    # --- Fix #11: Wood LinGAM.gridsearch qr_cache matches R mgcv with weights & offset ---
    m_gs = WoodLinGAM(k=8, bs="cr", method="REML").gridsearch(
        x_gs, y_gs, lam=lam_grid, weights=w_gs, offset=off_gs
    )
    rr_gs = r["gs_best"]
    assert np.isclose(m_gs.lam, rr_gs["lam"], rtol=1e-12)
    assert np.isclose(m_gs.statistics_["score"], rr_gs["score"], rtol=1e-6, atol=1e-6)
    assert np.isclose(m_gs.edf_, rr_gs["edf"], rtol=1e-6, atol=1e-6)
    assert np.allclose(m_gs.fitted(), rr_gs["fitted"], rtol=1e-6, atol=1e-6)
    # Also confirm exact agreement with uncached single-sp fit
    m_gs_ref = WoodLinGAM(k=8, bs="cr", sp=rr_gs["lam"], method="REML").fit(
        x_gs, y_gs, weights=w_gs, offset=off_gs
    )
    assert np.allclose(m_gs.coef_, m_gs_ref.coef_, rtol=1e-12, atol=1e-12)
    assert np.isclose(m_gs.statistics_["score"], m_gs_ref.statistics_["score"], rtol=1e-12, atol=1e-12)
    assert "scale_estimated" in m_lin.statistics_

    # --- Review fixes #1-#3 vs R mgcv ---
    x_t0 = rng.uniform(0.0, 1.0, 40)
    x_t1 = rng.uniform(0.0, 1.0, 40)
    y_t = 2.0 * x_t0 + 3.0 * x_t1 + 1.0 + rng.normal(0.0, 0.05, 40)
    w_gz = w_gs.copy()
    w_gz[:3] = 0.0
    r_rev = run_r(
        """
        # Review #1: unscaled reference for tiny-scale x0 * 1e-17 + collinear l(1) + l(2)
        dt <- data.frame(x0 = payload$x_t0, x1 = payload$x_t1, x2 = payload$x_t1, y = payload$y_t)
        mt <- gam(y ~ x0 + x1 + x2, data = dt, method = "REML")

        # Review #2: exact linear freq=TRUE pTerms.table and saturated linear pTerms.table
        d30 <- data.frame(x = payload$x30, y = 2 * payload$x30 + 1)
        m_lin <- suppressWarnings(gam(y ~ x, data = d30, method = "REML"))
        s_lin_f <- summary(m_lin, freq = TRUE)$pTerms.table
        ds2 <- data.frame(x = c(0, 1), y = c(1, 3))
        m_sat_l <- suppressWarnings(gam(y ~ x, data = ds2, method = "GCV.Cp"))
        s_sat_l <- summary(m_sat_l, freq = TRUE)$pTerms.table

        # Review #3: weighted + zero-weight + offset multi-lam gridsearch
        d_gz <- data.frame(x = payload$x_gs, y = payload$y_gs, off = payload$off_gs)
        gz_fits <- lapply(payload$lam_grid, function(l) {
          m <- gam(y ~ s(x, bs = "cr", k = 8), data = d_gz, weights = payload$w_gz, offset = off, sp = l, method = "REML")
          list(lam = l, score = as.numeric(m$gcv.ubre), edf = sum(m$edf), fitted = as.numeric(fitted(m)))
        })
        gz_best <- gz_fits[[which.min(sapply(gz_fits, function(z) z$score))]]

        cat(toJSON(list(
          t_coef0 = as.numeric(coef(mt)["x0"]),
          t_fitted = as.numeric(fitted(mt)),
          t_rss = sum(residuals(mt)^2),
          lin_f_p = as.numeric(s_lin_f[, 3]),
          sat_l_p = as.numeric(s_sat_l[, 3]),
          gz_best = gz_best
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload={
            "x_t0": x_t0,
            "x_t1": x_t1,
            "y_t": y_t,
            "x30": x30,
            "x_gs": x_gs,
            "y_gs": y_gs,
            "off_gs": off_gs,
            "w_gz": w_gz,
            "lam_grid": lam_grid,
        },
    )

    X_tiny = np.column_stack([x_t0 * 1e-17, x_t1, x_t1])
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        m_tiny = GAMCore("l(0) + l(1) + l(2)", method="REML").fit(X_tiny, y_t)
    assert np.isclose(m_tiny.coef_[0] * 1e-17, r_rev["t_coef0"], rtol=1e-10, atol=1e-10)
    assert np.allclose(m_tiny.fitted(), r_rev["t_fitted"], rtol=1e-10, atol=1e-10)
    assert np.isclose(m_tiny.statistics_["rss"], r_rev["t_rss"], rtol=1e-10, atol=1e-10)

    pt_lin_f = m_lin.summary_dict(freq=True)["p_terms_table"][0]
    pt_lin_af = m_lin.anova(freq=True)["p_terms_table"][0]
    assert np.isinf(pt_lin_f["stat"]) and pt_lin_f["stat"] > 0.0
    assert pt_lin_f["p_value"] == 0.0 and r_rev["lin_f_p"] == 0.0
    assert pt_lin_af["p_value"] == 0.0 and np.isinf(pt_lin_af["f"])
    m_sat_l = GAMCore("l(0)", method="GCV.Cp").fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    pt_sat_l = m_sat_l.summary_dict(freq=True)["p_terms_table"][0]
    assert _is_nan(r_rev["sat_l_p"])
    assert np.isnan(pt_sat_l["p_value"]) and np.isnan(pt_sat_l["f"])

    m_gz = WoodLinGAM(k=8, bs="cr", method="REML").gridsearch(
        x_gs, y_gs, lam=lam_grid, weights=w_gz, offset=off_gs
    )
    rr_gz = r_rev["gz_best"]
    assert np.isclose(m_gz.lam, rr_gz["lam"], rtol=1e-12)
    assert np.isclose(m_gz.statistics_["score"], rr_gz["score"], rtol=1e-6, atol=1e-6)
    assert np.isclose(m_gz.edf_, rr_gz["edf"], rtol=1e-6, atol=1e-6)
    assert np.allclose(m_gz.fitted(), rr_gz["fitted"], rtol=1e-6, atol=1e-6)
    m_gz_ref = WoodLinGAM(k=8, bs="cr", sp=rr_gz["lam"], method="REML").fit(
        x_gs, y_gs, weights=w_gz, offset=off_gs
    )
    assert np.allclose(m_gz.coef_, m_gz_ref.coef_, rtol=1e-12, atol=1e-12)
    assert np.isclose(m_gz.statistics_["score"], m_gz_ref.statistics_["score"], rtol=1e-12, atol=1e-12)


def test_ponytail_audit14_fixes_vs_mgcv():
    """Verify audit-14 fixes (lpmatrix exclude, exact-fit factor, constant y, saturated, select+sp) vs R mgcv."""
    from magli import eilers
    from magli.wood._tests import wood_test_stat

    rng = np.random.default_rng(42)
    n = 60
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x0) + 0.5 * x1 + 0.1 * rng.normal(size=n)
    g = np.array(["a", "b", "c", "d"] * 15)
    X = np.column_stack([x0, x1])
    Xg = np.column_stack([x0, x1, g]).astype(object)

    xf = np.array(["a", "a", "b", "b", "c", "c"])
    yf = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])

    x20 = np.linspace(0.0, 1.0, 20)
    xc1 = np.column_stack([x20, x20**2])
    fc = np.array(["a", "b"] * 10)
    yc = np.full(20, 5.0)

    x_sat2 = np.array([0.0, 1.0])
    y_sat2 = np.array([1.0, 3.0])
    x_sat5 = np.linspace(0.0, 1.0, 5)
    y_sat5 = np.array([0.0, 1.2, 0.4, 2.1, 1.5])
    y_sat2c = np.array([5.0, 5.0])
    X_const_by = np.column_stack([x0, np.full(n, 2.0)])

    r = run_r(
        """
        library(mgcv)
        library(jsonlite)
        d <- data.frame(x0 = as.numeric(payload$x0), x1 = as.numeric(payload$x1),
                        xc = rep(2.0, length(payload$x0)),
                        y = as.numeric(payload$y), g = factor(unlist(payload$g)))

        # 1. lpmatrix exclude
        m1 <- gam(y ~ s(x0, bs="cr", k=8) + x1, data=d, method="REML")
        lp_full <- predict(m1, newdata=d[1:5,], type="lpmatrix")
        lp_excl_s <- predict(m1, newdata=d[1:5,], type="lpmatrix", exclude="s(x0)")
        lp_excl_l <- predict(m1, newdata=d[1:5,], type="lpmatrix", exclude="x1")
        resp_excl_s <- as.numeric(predict(m1, newdata=d[1:5,], type="response", exclude="s(x0)"))
        resp_excl_l <- as.numeric(predict(m1, newdata=d[1:5,], type="response", exclude="x1"))

        # 2. Exact-fit factor
        df_f <- data.frame(f = factor(unlist(payload$xf)), y = as.numeric(payload$yf))
        mf <- gam(y ~ f, data=df_f, method="REML")
        smf <- summary(mf)
        smf_freq <- summary(mf, freq=TRUE)
        smf_disp <- summary(mf, dispersion=1.0)

        # 3. Constant response
        dc <- data.frame(x0 = as.numeric(payload$x20), x1 = as.numeric(payload$x20)^2,
                         f = factor(unlist(payload$fc)), y = as.numeric(payload$yc))
        mc_l <- summary(gam(y ~ x0, data=dc, method="GCV.Cp"))
        mc_f <- summary(gam(y ~ f, data=dc, method="GCV.Cp"))
        mc_sl <- summary(gam(y ~ s(x0, bs="cr", k=6) + x1, data=dc, method="GCV.Cp"))

        # 4. Saturated models
        ds2 <- data.frame(x = as.numeric(payload$x_sat2), y = as.numeric(payload$y_sat2))
        m_sat2 <- suppressWarnings(gam(y ~ x, data=ds2, method="GCV.Cp"))
        ds2c <- data.frame(x = as.numeric(payload$x_sat2), y = as.numeric(payload$y_sat2c))
        s_sat2c <- summary(suppressWarnings(gam(y ~ x, data=ds2c, method="GCV.Cp")))
        ds5 <- data.frame(x = as.numeric(payload$x_sat5), y = as.numeric(payload$y_sat5))
        m_sat5 <- suppressWarnings(gam(y ~ s(x, bs="cr", k=5, fx=TRUE), data=ds5, method="GCV.Cp"))
        m_sat5_reml <- suppressWarnings(gam(y ~ s(x, bs="cr", k=5, fx=TRUE), data=ds5, method="REML"))
        s_sat5_disp <- tryCatch(
          summary(m_sat5_reml, dispersion=1.0),
          error = function(e) summary(gam(y ~ s(x, bs="cr", k=5, fx=TRUE), data=ds5, method="REML", scale=1.0))
        )

        # 5. select=TRUE with fixed sp on full-rank and mixed bases
        pack_sel <- function(m) {
          list(nS = length(m$smooth[[1]]$S), edf = sum(m$edf),
               dev = deviance(m), fitted = as.numeric(fitted(m)),
               sp = as.numeric(m$sp))
        }
        sel <- list(
          cc = pack_sel(gam(y ~ s(x0, bs="cc", k=8, sp=1.0), data=d, select=TRUE, method="REML")),
          cp = pack_sel(gam(y ~ s(x0, bs="cp", k=8, sp=1.0), data=d, select=TRUE, method="REML")),
          cs = pack_sel(gam(y ~ s(x0, bs="cs", k=8, sp=1.0), data=d, select=TRUE, method="REML")),
          ts = pack_sel(gam(y ~ s(x0, bs="ts", k=8, sp=1.0), data=d, select=TRUE, method="REML")),
          re = pack_sel(gam(y ~ s(g, bs="re", sp=1.0), data=d, select=TRUE, method="REML")),
          te_cc = pack_sel(gam(y ~ te(x0, x1, bs="cc", k=5, sp=c(1.0, 2.0)), data=d, select=TRUE, method="REML")),
          te_mix = pack_sel(gam(y ~ te(x0, x1, bs=c("cc", "cr"), k=5, sp=c(1.0, 2.0, 3.0)), data=d, select=TRUE, method="REML")),
          ti_cc = pack_sel(gam(y ~ ti(x0, x1, bs="cc", k=5, sp=c(1.0, 2.0)), data=d, select=TRUE, method="REML")),
          ti_mix = pack_sel(gam(y ~ ti(x0, x1, bs=c("cc", "cr"), k=5, sp=c(1.0, 2.0)), data=d, select=TRUE, method="REML")),
          ti_cr = pack_sel(gam(y ~ ti(x0, x1, bs="cr", k=5, sp=c(1.0, 2.0, 3.0)), data=d, select=TRUE, method="REML")),
          te_cc0 = pack_sel(gam(y ~ te(x0, x1, bs="cc", k=5, fx=c(TRUE, FALSE), sp=c(2.0, 3.0)), data=d, select=TRUE, method="REML")),
          by_var = pack_sel(gam(y ~ s(x0, bs="cc", k=6, by=x1, sp=c(1.0, 2.0)), data=d, select=TRUE, method="REML")),
          by_const = pack_sel(gam(y ~ s(x0, bs="cc", k=6, by=xc, sp=1.0), data=d, select=TRUE, method="REML")),
          ps_m21 = pack_sel(gam(y ~ s(x0, bs="ps", k=6, m=c(2, 1), sp=1.0), data=d, select=TRUE, method="REML"))
        )

        cat(toJSON(list(
          lp_excl_s = lp_excl_s,
          lp_excl_l = lp_excl_l,
          lp_full = lp_full,
          lp_cols = colnames(lp_full),
          resp_excl_s = resp_excl_s,
          resp_excl_l = resp_excl_l,
          f_pt = as.matrix(smf$pTerms.table),
          f_pt_freq = as.matrix(smf_freq$pTerms.table),
          f_pt_disp = as.matrix(smf_disp$pTerms.table),
          c_l_p = as.numeric(mc_l$p.table[, 4]),
          c_f_p = as.numeric(mc_f$p.table[, 4]),
          c_sl_p = as.numeric(mc_sl$p.table[, 4]),
          sat2_hat = as.numeric(m_sat2$hat),
          sat2c_p_p = as.numeric(s_sat2c$p.table[, 4]),
          sat2c_pt_p = as.numeric(s_sat2c$pTerms.table[, 3]),
          sat5_hat = as.numeric(m_sat5$hat),
          sat5_disp_s_chi = as.numeric(s_sat5_disp$s.table[, "Chi.sq"]),
          sat5_disp_s_p = as.numeric(s_sat5_disp$s.table[, "p-value"]),
          sel = sel
        ), digits = 15, auto_unbox = TRUE, na = "string"))
        """,
        payload={
            "x0": x0, "x1": x1, "y": y, "g": g.tolist(),
            "xf": xf.tolist(), "yf": yf,
            "x20": x20, "fc": fc.tolist(), "yc": yc,
            "x_sat2": x_sat2, "y_sat2": y_sat2, "y_sat2c": y_sat2c,
            "x_sat5": x_sat5, "y_sat5": y_sat5,
        },
    )

    # 1. lpmatrix exclude parity vs R mgcv
    m1 = GAMCore("s(0, bs='cr', k=8) + l(1)", method="REML").fit(X, y)
    # magli coef order: [s(0).1..7, l(1), (Intercept)]; mgcv: [(Intercept), x1, s(x0).1..7]
    lp_perm = [8, 7, 0, 1, 2, 3, 4, 5, 6]
    lp_es = m1.predict(X[:5], type="lpmatrix", exclude=["s(0)"])
    lp_el = m1.predict(X[:5], type="lpmatrix", exclude=["l(1)"])
    mm_es = m1.model_matrix(exclude=["s(0)"])
    assert np.all(lp_es[:, :7] == 0.0)
    assert np.all(lp_el[:, 7] == 0.0)
    assert np.all(mm_es[:, :7] == 0.0)
    assert np.allclose(lp_es @ m1.coef_, m1.predict(X[:5], exclude=["s(0)"]), atol=1e-12)
    assert np.allclose(lp_el @ m1.coef_, m1.predict(X[:5], exclude=["l(1)"]), atol=1e-12)
    assert np.allclose(lp_es[:, lp_perm], np.asarray(r["lp_excl_s"]), rtol=1e-6, atol=1e-6)
    assert np.allclose(lp_el[:, lp_perm], np.asarray(r["lp_excl_l"]), rtol=1e-6, atol=1e-6)
    assert np.allclose(lp_es @ m1.coef_, r["resp_excl_s"], rtol=1e-5, atol=1e-5)
    assert np.allclose(lp_el @ m1.coef_, r["resp_excl_l"], rtol=1e-5, atol=1e-5)

    # 2. Exact-fit factor + direct wood_test_stat V=0 check
    mf = GAMCore("f(0)", method="REML").fit(xf[:, None], yf)
    pt = mf.summary_dict()["p_terms_table"][0]
    pt_freq = mf.summary_dict(freq=True)["p_terms_table"][0]
    pt_disp = mf.summary_dict(dispersion=1.0)["p_terms_table"][0]
    assert pt["df"] == r["f_pt"][0][0] == 2.0
    assert np.isinf(pt["f"]) and pt["f"] > 0.0 and pt["p_value"] == 0.0
    assert r["f_pt"][0][2] < 1e-40
    assert pt_freq["df"] == r["f_pt_freq"][0][0] == 2.0
    assert np.isinf(pt_freq["f"]) and pt_freq["f"] > 0.0 and pt_freq["p_value"] == 0.0
    assert np.isclose(pt_disp["chi_sq"], r["f_pt_disp"][0][1], rtol=1e-10, atol=1e-10)
    assert np.isclose(pt_disp["p_value"], r["f_pt_disp"][0][2], rtol=1e-10, atol=1e-10)
    st_z, pv_z, rk_z = wood_test_stat(np.array([1.0, 2.0]), np.eye(2), np.zeros((2, 2)), 2.0, 3.0)
    assert np.isinf(st_z) and pv_z == 0.0 and rk_z == 2.0
    st_0, pv_0, rk_0 = wood_test_stat(np.zeros(2), np.eye(2), np.zeros((2, 2)), 2.0, 3.0)
    assert st_0 == 0.0 and pv_0 == 1.0 and rk_0 == 0.0

    # 3. Constant response: Wood and Eilers suppress false significance on l()/f()
    for backend in (GAMCore, eilers.GAMCore):
        kw_m = {"method": "GCV.Cp"} if backend is GAMCore else {}
        mc_l = backend("l(0)", **kw_m).fit(x20[:, None], yc)
        mc_f = backend("f(0)", **kw_m).fit(fc[:, None], yc)
        mc_sl = backend("s(0, k=6) + l(1)", **kw_m).fit(xc1, yc)
        for mod, r_p in ((mc_l, r["c_l_p"]), (mc_f, r["c_f_p"]), (mc_sl, r["c_sl_p"])):
            for freq in (False, True):
                sd = mod.summary_dict(freq=freq)
                assert sd["p_table"][0]["p_value"] < 1e-100
                assert r_p[0] < 1e-100
                for row in sd["p_table"][1:]:
                    assert row["p_value"] == 1.0
                for row in sd["p_terms_table"]:
                    assert row["f"] == 0.0 and row["p_value"] == 1.0
                for row in sd["s_table"]:
                    assert row["f"] == 0.0 and row["p_value"] == 1.0
    assert np.isclose(r["c_l_p"][1], 1.0, atol=1e-6)
    assert np.isclose(r["c_f_p"][1], 1.0, atol=1e-6)
    assert np.isclose(r["c_sl_p"][1], 1.0, atol=1e-6)

    # 4. Saturated Wood models return NaN scale/Vp/Ve/se/CI/PI while influence/dispersion match R
    m_sat2 = GAMCore("l(0)", method="GCV.Cp").fit(x_sat2[:, None], y_sat2)
    m_sat5 = GAMCore("s(0, bs='cr', k=5, fx=True)", method="GCV.Cp").fit(x_sat5[:, None], y_sat5)
    for ms, xs_m, r_hat in ((m_sat2, x_sat2[:, None], r["sat2_hat"]), (m_sat5, x_sat5[:, None], r["sat5_hat"])):
        assert ms.statistics_["saturated"] is True
        assert np.isnan(ms.scale_)
        assert np.all(np.isnan(ms.statistics_["Vp"]))
        assert np.all(np.isnan(ms.statistics_["Ve"]))
        assert np.all(np.isnan(ms.statistics_["se"]))
        assert np.all(np.isnan(ms.confidence_intervals(xs_m)))
        assert np.all(np.isnan(ms.prediction_intervals(xs_m)))
        assert np.allclose(ms.influence(), r_hat, rtol=1e-6, atol=1e-6)
    sd5_d = m_sat5.summary_dict(dispersion=1.0)
    assert np.isclose(sd5_d["s_table"][0]["chi_sq"], r["sat5_disp_s_chi"], rtol=1e-6, atol=1e-6)
    assert np.isclose(sd5_d["s_table"][0]["p_value"], r["sat5_disp_s_p"], rtol=1e-6, atol=1e-6)

    # Saturated + constant response returns NaN consistently in Wood & Eilers (matching mgcv)
    def _is_nan(v):
        return v == "NaN" or (isinstance(v, (int, float)) and np.isnan(v))
    assert all(_is_nan(v) for v in r["sat2c_p_p"]) and _is_nan(r["sat2c_pt_p"])
    for backend in (GAMCore, eilers.GAMCore):
        kw_m = {"method": "GCV.Cp"} if backend is GAMCore else {}
        ms_c = backend("l(0)", **kw_m).fit(x_sat2[:, None], y_sat2c)
        assert ms_c.statistics_["saturated"] is True
        assert ms_c.statistics_["constant_response"] is True
        assert np.isnan(ms_c.scale_)
        for freq in (False, True):
            sdc = ms_c.summary_dict(freq=freq)
            for row in sdc["p_table"]:
                assert np.isnan(row["se"]) and np.isnan(row["t"]) and np.isnan(row["p_value"])
            for row in sdc["p_terms_table"]:
                assert np.isnan(row["f"]) and np.isnan(row["p_value"])

    # 5. select=TRUE with fixed sp on full-rank, mixed, partial-zero, by=, and custom-m bases vs R mgcv
    sel_cases = [
        ("cc", "s(0, bs='cc', k=8, sp=1.0)", X[:, :1]),
        ("cp", "s(0, bs='cp', k=8, sp=1.0)", X[:, :1]),
        ("cs", "s(0, bs='cs', k=8, sp=1.0)", X[:, :1]),
        ("ts", "s(0, bs='ts', k=8, sp=1.0)", X[:, :1]),
        ("re", "s(2, bs='re', sp=1.0)", Xg),
        ("te_cc", "te(0, 1, bs='cc', k=5, sp=(1.0, 2.0))", X),
        ("te_mix", "te(0, 1, bs=['cc', 'cr'], k=5, sp=(1.0, 2.0, 3.0))", X),
        ("ti_cc", "ti(0, 1, bs='cc', k=5, sp=(1.0, 2.0))", X),
        ("ti_mix", "ti(0, 1, bs=['cc', 'cr'], k=5, sp=(1.0, 2.0))", X),
        ("ti_cr", "ti(0, 1, bs='cr', k=5, sp=(1.0, 2.0, 3.0))", X),
        ("te_cc0", "te(0, 1, bs='cc', k=5, sp=(0.0, 2.0, 3.0))", X),
        ("by_var", "s(0, bs='cc', k=6, by=1, sp=(1.0, 2.0))", X),
        ("by_const", "s(0, bs='cc', k=6, by=1, sp=1.0)", X_const_by),
        ("ps_m21", "s(0, bs='ps', k=6, m=(2, 1), sp=1.0)", X[:, :1]),
    ]
    for key, fml, xin in sel_cases:
        ms = GAMCore(fml, select=True, method="REML").fit(xin, y)
        rr = r["sel"][key]
        assert len(ms._terms[0]._penalties) == rr["nS"], key
        tol = 5e-2 if key == "cs" else 1e-4
        assert np.isclose(ms.edf_, rr["edf"], rtol=tol, atol=tol), key
        assert np.isclose(ms.deviance(), rr["dev"], rtol=tol, atol=tol), key
        assert np.allclose(ms.fitted(), rr["fitted"], rtol=tol, atol=tol), key

    # Extra or missing sp on select=TRUE terms raises instead of silently dropping
    for bad_fml, bad_x in (
        ("s(0, bs='cc', k=8, sp=(1.0, 2.0))", X),
        ("s(0, bs='re', sp=(1.0, 2.0))", Xg),
        ("te(0, 1, bs='cc', k=5, sp=(1.0, 2.0, 3.0))", X),
        ("te(0, 1, bs='cc', k=5, sp=(0.0, 2.0))", X),
        ("ti(0, 1, bs=['cc', 'cr'], k=5, sp=(1.0, 2.0, 3.0))", X),
        ("s(0, bs='cc', k=6, by=1, sp=1.0)", X),
        ("s(0, bs='cc', k=6, by=1, sp=(1.0, 2.0))", X_const_by),
    ):
        with pytest.raises(ValueError):
            GAMCore(bad_fml, select=True).fit(bad_x, y)


def test_pandas_na_and_missing_predict_vs_mgcv():
    """Verify NAType/pd.NA handling in fit() and predict(na_action='pass'|'omit') vs R mgcv."""
    from magli import eilers
    from magli.wood._smooths import predict_smooth_basis

    class NAType:
        def __eq__(self, other):
            return self

        def __ne__(self, other):
            return self

        def __bool__(self):
            raise TypeError("boolean value of NA is ambiguous")

    na_stub = NAType()
    rng = np.random.default_rng(7)
    n = 90
    x0 = rng.uniform(0.0, 1.0, n)
    fac = rng.choice(["low", "mid", "high"], size=n)
    grp = rng.choice(["g1", "g2", "g3", "g4"], size=n)
    y = (
        np.sin(2.0 * np.pi * x0)
        + np.where(fac == "high", 1.2, np.where(fac == "mid", 0.4, 0.0))
        + np.where(grp == "g2", 0.3, np.where(grp == "g4", -0.3, 0.0))
        + rng.normal(0.0, 0.15, n)
    )
    X_train = np.column_stack([x0, fac, grp]).astype(object)
    X_test_clean = np.array(
        [
            [0.2, "low", "g1"],
            [0.5, "mid", "g2"],
            [np.nan, "high", "g3"],
            [0.8, None, "g4"],
            [0.3, "low", None],
            [0.9, "high", "g2"],
        ],
        dtype=object,
    )
    X_test_stub = np.array(
        [
            [0.2, "low", "g1"],
            [0.5, "mid", "g2"],
            [na_stub, "high", "g3"],
            [0.8, na_stub, "g4"],
            [0.3, "low", na_stub],
            [0.9, "high", "g2"],
        ],
        dtype=object,
    )

    r = run_r(
        """
        library(mgcv); library(jsonlite)
        d <- data.frame(x0=as.numeric(payload$x0),
                        f=factor(unlist(payload$fac)),
                        g=factor(unlist(payload$grp)),
                        y=as.numeric(payload$y))
        m <- gam(y ~ s(x0, bs="cr", k=6) + f + s(g, bs="re"), data=d, method="REML")
        nd <- data.frame(
          x0 = c(0.2, 0.5, NA, 0.8, 0.3, 0.9),
          f = factor(c("low", "mid", "high", NA, "low", "high"), levels=levels(d$f)),
          g = factor(c("g1", "g2", "g3", "g4", NA, "g2"), levels=levels(d$g))
        )
        p_pass <- predict(m, newdata=nd, se.fit=TRUE, na.action=na.pass)
        p_omit <- predict(m, newdata=nd, se.fit=TRUE, na.action=na.omit)
        cat(toJSON(list(
          pass_fit = as.numeric(p_pass$fit),
          pass_se = as.numeric(p_pass$se.fit),
          omit_fit = as.numeric(p_omit$fit),
          omit_se = as.numeric(p_omit$se.fit)
        ), digits=15, auto_unbox=TRUE, na="string"))
        """,
        payload={"x0": x0, "fac": fac.tolist(), "grp": grp.tolist(), "y": y},
    )

    def _to_arr(vals):
        return np.array([np.nan if v == "NA" else float(v) for v in vals], dtype=float)

    mw = GAMCore("s(0, bs='cr', k=6) + f(1) + s(2, bs='re')", method="REML").fit(X_train, y)
    # Direct basis guard checks (without going through _reshape_x)
    B_re = predict_smooth_basis(np.array(["g1", na_stub], dtype=object), mw._terms[2]._meta)
    assert np.all(np.isfinite(B_re[0])) and np.all(np.isnan(B_re[1]))

    me = eilers.GAMCore("s(0, n_splines=6) + f(1)").fit(X_train[:, :2], y)
    B_fac = me._terms[1].build_columns(np.array([[0.2, "low"], [0.5, na_stub]], dtype=object))
    assert np.all(np.isfinite(B_fac[0])) and np.all(np.isnan(B_fac[1]))

    # fit() rejects NAType cleanly as missing data
    X_bad_fit = X_train[:10].copy()
    X_bad_fit[2, 1] = na_stub
    with pytest.raises(ValueError, match="None, NaN, or infinity"):
        GAMCore("s(0, k=4) + f(1)").fit(X_bad_fit[:, :2], y[:10])

    # predict() matches R mgcv for na_action='pass' and 'omit'
    r_pf, r_ps = _to_arr(r["pass_fit"]), _to_arr(r["pass_se"])
    r_of, r_os = _to_arr(r["omit_fit"]), _to_arr(r["omit_se"])
    inputs = [X_test_stub]
    try:
        import pandas as pd

        df_test_pd = pd.DataFrame(
            {
                "x0": pd.Series([0.2, 0.5, pd.NA, 0.8, 0.3, 0.9], dtype="Float64"),
                "fac": pd.Series(["low", "mid", "high", pd.NA, "low", "high"], dtype="string"),
                "grp": pd.Series(["g1", "g2", "g3", "g4", pd.NA, "g2"], dtype="string"),
            }
        )
        inputs.append(df_test_pd)
        df_bad = df_test_pd.copy()
        with pytest.raises(ValueError, match="None, NaN, or infinity"):
            GAMCore("s(0, k=4) + f(1)").fit(df_bad[["x0", "fac"]], y[:6])
    except ImportError:
        pass

    e_pf_ref = me.predict(X_test_clean[:, :2], na_action="pass")
    e_of_ref = me.predict(X_test_clean[:, :2], na_action="omit")
    for x_in in inputs:
        pf, ps = mw.predict(x_in, se_fit=True, na_action="pass")
        of, os_ = mw.predict(x_in, se_fit=True, na_action="omit")
        assert np.array_equal(np.isnan(pf), np.isnan(r_pf))
        assert np.array_equal(np.isnan(ps), np.isnan(r_ps))
        assert np.allclose(pf[~np.isnan(r_pf)], r_pf[~np.isnan(r_pf)], rtol=1e-4, atol=1e-4)
        assert np.allclose(ps[~np.isnan(r_ps)], r_ps[~np.isnan(r_ps)], rtol=1e-4, atol=1e-4)
        assert np.allclose(of, r_of, rtol=1e-4, atol=1e-4)
        assert np.allclose(os_, r_os, rtol=1e-4, atol=1e-4)

        x_e = x_in.iloc[:, :2] if hasattr(x_in, "iloc") else x_in[:, :2]
        assert np.allclose(
            me.predict(x_e, na_action="pass"), e_pf_ref, equal_nan=True, atol=1e-12
        )
        assert np.allclose(me.predict(x_e, na_action="omit"), e_of_ref, atol=1e-12)





