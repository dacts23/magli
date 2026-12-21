import importlib.util
import json
import math
from pathlib import Path

import numpy as np


GENERATOR = Path(__file__).parents[1] / "docs" / "generate_dashboard_data.py"
spec = importlib.util.spec_from_file_location("dashboard_data", GENERATOR)
dashboard_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard_data)


def _assert_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_finite(item)
    elif isinstance(value, (int, float)):
        assert math.isfinite(value)


def test_generation_is_deterministic():
    first = json.dumps(dashboard_data.generate_all(), sort_keys=True)
    second = json.dumps(dashboard_data.generate_all(), sort_keys=True)
    assert first == second


def test_guides_have_finite_datasets_and_required_states():
    guides = dashboard_data.generate_all()
    assert set(guides) == {"foundations", "eilers", "wood"}
    required = {
        "foundations": {"basis", "projection", "overfitting", "penalty_intro", "transpose"},
        "eilers": {"basis", "fits", "optimum", "solver", "tensor", "diagnostics"},
        "wood": {"basis", "reml", "optimum", "solver", "inference", "diagnostics"},
    }
    for name, guide in guides.items():
        assert len(guide["dataset"]["x"]) == len(guide["dataset"]["y"]) >= 20
        assert required[name] <= set(guide["states"])
        _assert_finite(guide)

    eilers = guides["eilers"]["states"]
    assert {"r", "e_matrix"} <= set(eilers["solver"])
    assert eilers["tensor"]["tensor_gcv"] < eilers["tensor"]["additive_gcv"]

    wood = guides["wood"]["states"]
    assert "before_columns" in wood["centering"]
    assert "columns" in wood["basis"]["families"]["cc"]
    assert {"ve_lower", "ve_upper", "edf", "edf1"} <= set(wood["inference"])


def test_eilers_optimum_minimizes_generated_gcv_curve():
    states = dashboard_data.generate_all()["eilers"]["states"]
    fits = states["fits"]
    assert all(fit["lam"] > 0 for fit in fits)
    best = min(fits, key=lambda fit: fit["gcv"])
    assert states["optimum"]["id"] == best["id"]
    assert states["optimum"]["gcv"] == best["gcv"]


def test_wood_reml_curve_contains_real_fitted_states():
    states = dashboard_data.generate_all()["wood"]["states"]
    assert len(states["reml"]) >= 7
    assert all(state["lam"] > 0 for state in states["reml"])
    assert states["optimum"]["lam"] > 0
    assert states["optimum"]["score"] <= min(state["score"] for state in states["reml"])
    assert len(states["inference"]["lower"]) == len(states["inference"]["prediction"])
    np.testing.assert_array_less(
        states["inference"]["lower"], states["inference"]["prediction"]
    )
    np.testing.assert_array_less(
        states["inference"]["prediction"], states["inference"]["upper"]
    )
    solver = states["solver"]
    R = np.asarray(solver["r"])
    S = np.asarray(solver["penalty"])
    L = np.asarray(solver["cholesky"])
    assert np.min(np.diag(L)) > 1e-2
    np.testing.assert_allclose(L @ L.T, R.T @ R + 0.5 * S, rtol=1e-10, atol=1e-10)


def test_eilers_basis_reconstructs_the_magli_partial_effect():
    basis = dashboard_data.generate_all()["eilers"]["states"]["basis"]
    reconstructed = np.asarray(basis["columns"]) @ np.asarray(basis["coefficients"])
    np.testing.assert_allclose(reconstructed, basis["partial_dependence"], rtol=1e-10, atol=1e-10)
    assert np.asarray(basis["columns"]).shape[1] == len(basis["coefficients"])


def _assert_close_tree(a, b, atol=1e-4, rtol=1e-4, key=None):
    assert type(a) is type(b)
    if key in ("e_matrix", "r"):
        A, B = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert A.shape == B.shape
        np.testing.assert_allclose(A.T @ A, B.T @ B, rtol=rtol, atol=atol)
        return
    if key == "columns" and isinstance(a, list) and a and isinstance(a[0], list):
        A, B = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert A.shape == B.shape
        QA, _ = np.linalg.qr(A)
        QB, _ = np.linalg.qr(B)
        np.testing.assert_allclose(QA @ QA.T, QB @ QB.T, rtol=rtol, atol=atol)
        return
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _assert_close_tree(a[k], b[k], atol=atol, rtol=rtol, key=k)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_close_tree(x, y, atol=atol, rtol=rtol)
    elif isinstance(a, (int, float)):
        assert math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    else:
        assert a == b


def test_committed_dashboard_json_matches_generator():
    data_dir = Path(__file__).parents[1] / "docs" / "_extra" / "dashboard" / "data"
    for name, generated in dashboard_data.generate_all().items():
        on_disk = json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))
        _assert_close_tree(generated, on_disk, atol=1e-4, rtol=1e-4)

