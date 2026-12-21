"""Regression tests for roadmap items in wood-mgcv-parity-roadmap.md."""

import numpy as np
import pytest

from magli.wood import GAMCore

from _mgcv_harness import RSCRIPT_PATH, run_r

pytestmark = pytest.mark.skipif(
    RSCRIPT_PATH is None, reason="Rscript not installed."
)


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
