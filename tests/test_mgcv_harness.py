"""Tests for the reusable read-only mgcv differential validation harness."""

import numpy as np
import pytest

from magli.wood import LinGAM

from _mgcv_harness import RSCRIPT_PATH, mgcv_info, run_r, run_r_raw

pytestmark = pytest.mark.skipif(
    RSCRIPT_PATH is None, reason="Rscript not installed."
)


def test_mgcv_info_records_versions():
    info = mgcv_info()
    assert info["mgcv"].startswith("1.")
    assert "R version" in info["r"]
    assert info["jsonlite"]


def test_run_r_roundtrips_payload_and_matches_fixed_sp_fit():
    rng = np.random.default_rng(17)
    n = 60
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.15, n)
    payload = {"x": x.tolist(), "y": y.tolist(), "labels": ["a", "b"]}
    result = run_r(
        """
        m <- gam(payload$y ~ s(payload$x, bs = "cr", k = 8, sp = 0.5), method = "REML")
        cat(toJSON(list(
          sum_x = sum(payload$x),
          labels = payload$labels,
          fit = as.numeric(fitted(m)),
          edf = sum(m$edf),
          sp_length = length(m$sp),
          scale = m$sig2
        ), digits = 15, auto_unbox = TRUE))
        """,
        payload=payload,
    )
    py = LinGAM(k=8, bs="cr", sp=0.5, method="REML").fit(x, y)
    assert result["labels"] == ["a", "b"]
    assert np.isclose(result["sum_x"], float(np.sum(x)))
    assert np.max(np.abs(np.asarray(result["fit"]) - py.predict(x))) < 1e-10
    assert np.isclose(result["edf"], py.edf_, atol=1e-10)
    assert np.isclose(result["scale"], py.scale_, rtol=1e-10)
    assert result["sp_length"] == 0


def test_run_r_raw_exposes_warnings_and_errors():
    warned = run_r_raw(
        'warning("careful"); cat(toJSON(list(ok = TRUE), auto_unbox = TRUE))'
    )
    assert warned["returncode"] == 0
    assert warned["json"] == {"ok": True}
    assert "careful" in warned["stderr"]

    failed = run_r_raw('stop("boom")')
    assert failed["returncode"] != 0
    assert failed["json"] is None
    assert "boom" in failed["stderr"]

    with pytest.raises(RuntimeError, match="boom"):
        run_r('stop("boom")')
