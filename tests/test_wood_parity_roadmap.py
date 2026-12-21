"""Regression tests for roadmap items in wood-mgcv-parity-roadmap.md."""

import numpy as np
import pytest

from magli.wood import GAMCore, LinGAM

from _mgcv_harness import RSCRIPT_PATH, run_r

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
    with pytest.raises(ValueError, match="Penalty order|penalty order"):
        GAMCore("s(0,bs='cp',k=4,m=(2,4))", method="REML").fit(x.reshape(-1, 1), y)
    # m_pen=0 has full-rank identity penalty; keep mathematically correct metadata.
    from magli.wood._smooths import build_smooth_basis

    X, [S], meta = build_smooth_basis(x, bs="cp", k=8, m=(0, 0))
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
    assert len(m_s.statistics_["sp"]) == 2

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
    assert len(m_t.statistics_["sp"]) == 3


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
    rng = np.random.default_rng(95)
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
    with pytest.raises(ValueError, match="data must be in the range|out of range"):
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
