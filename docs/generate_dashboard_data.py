"""Generate compact, deterministic numerical states for the teaching dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from magli.eilers import GAMCore as EilersGAMCore, LinGAM as EilersLinGAM  # noqa: E402
from magli.wood import LinGAM as WoodLinGAM  # noqa: E402

GRID = np.linspace(0.0, 1.0, 61)


def _values(values):
    return np.asarray(values, dtype=float).tolist()


def _dataset():
    rng = np.random.default_rng(23)
    x = np.linspace(0.0, 1.0, 36)
    truth = np.sin(2 * np.pi * x) + 0.25 * np.cos(4 * np.pi * x)
    y = truth + rng.normal(0.0, 0.16, x.size)
    return {"x": _values(x), "y": _values(y), "truth": _values(truth)}


def _bsplines(grid, count=6, degree=3):
    interior = np.linspace(0.0, 1.0, count - degree + 1)
    knots = np.r_[np.repeat(0.0, degree), interior, np.repeat(1.0, degree)]
    return BSpline.design_matrix(grid, knots, degree).toarray()


def _prediction_state(model, grid=GRID):
    return _values(model.predict(grid))


def _diagnostics(model, x, y, grid=GRID):
    fitted = model.predict(x)
    ci = model.confidence_intervals(grid)
    pi = model.prediction_intervals(grid)
    return {
        "fitted": _values(fitted),
        "residual": _values(y - fitted),
        "grid": _values(grid),
        "prediction": _values(model.predict(grid)),
        "lower": _values(ci[:, 0]),
        "upper": _values(ci[:, 1]),
        "prediction_lower": _values(pi[:, 0]),
        "prediction_upper": _values(pi[:, 1]),
    }


def _foundations(dataset):
    x = np.asarray(dataset["x"])
    y = np.asarray(dataset["y"])
    small_x = x[:10]
    small_y = y[:10]
    X = np.column_stack([np.ones(small_x.size), small_x])
    beta, *_ = np.linalg.lstsq(X, small_y, rcond=None)
    fitted = X @ beta
    residual = small_y - fitted
    np.testing.assert_allclose(X.T @ residual, 0.0, atol=1e-10)

    basis = _bsplines(GRID)
    coef = np.array([0.0, 0.65, 1.0, -0.8, -0.25, 0.55])

    x_train, y_train = x[::2], y[::2]
    x_test, y_test = x[1::2], y[1::2]
    overfitting_specs = [
        ("Too stiff (underfit)", 4, 100.0),
        ("Gentle curve", 6, 1.0),
        ("Balanced fit", 10, 0.05),
        ("Wiggly fit", 14, 1e-4),
        ("Chasing noise (overfit)", 18, 1e-8),
    ]
    overfitting_candidates = []
    for label, k_cand, lam_cand in overfitting_specs:
        cand_model = EilersLinGAM(n_splines=k_cand, lam=lam_cand).fit(x_train, y_train)
        train_pred = cand_model.predict(x_train)
        test_pred = cand_model.predict(x_test)
        overfitting_candidates.append(
            {
                "label": label,
                "k": k_cand,
                "lam": float(lam_cand),
                "prediction": _prediction_state(cand_model),
                "train_rss": float(np.sum((y_train - train_pred) ** 2)),
                "test_rss": float(np.sum((y_test - test_pred) ** 2)),
                "edf": float(cand_model.statistics_["edof"]),
            }
        )

    penalty_candidates = []
    for lam_pen in (1e-4, 1e-2, 0.1, 1.0, 10.0, 1000.0):
        pen_model = EilersLinGAM(n_splines=10, lam=lam_pen).fit(x, y)
        rss_val = float(pen_model.statistics_["rss"])
        wiggliness = float(np.sum(np.diff(pen_model.coef_[:-1], n=2) ** 2))
        penalty_candidates.append(
            {
                "lam": float(lam_pen),
                "prediction": _prediction_state(pen_model),
                "rss": rss_val,
                "wiggliness": wiggliness,
                "total_cost": float(rss_val + lam_pen * wiggliness),
                "edf": float(pen_model.statistics_["edof"]),
            }
        )

    tx = np.array([0.0, 1.0, 2.0, 3.0])
    ty = np.array([1.0, 2.0, 5.0, 6.0])
    tX = np.column_stack([np.ones(tx.size), tx])
    tXt = tX.T
    tXtX = tXt @ tX
    tXty = tXt @ ty
    tbeta = np.linalg.solve(tXtX, tXty)
    np.testing.assert_allclose(tX.T @ (ty - tX @ tbeta), 0.0, atol=1e-12)

    return {
        "dataset": dataset,
        "states": {
            "projection": {
                "x": _values(small_x),
                "y": _values(small_y),
                "matrix": _values(X),
                "coefficients": _values(beta),
                "fitted": _values(fitted),
                "residual": _values(residual),
            },
            "basis": {
                "grid": _values(GRID),
                "columns": _values(basis),
                "coefficients": _values(coef),
                "prediction": _values(basis @ coef),
            },
            "overfitting": {
                "x_train": _values(x_train),
                "y_train": _values(y_train),
                "x_test": _values(x_test),
                "y_test": _values(y_test),
                "grid": _values(GRID),
                "candidates": overfitting_candidates,
            },
            "penalty_intro": {
                "grid": _values(GRID),
                "candidates": penalty_candidates,
            },
            "transpose": {
                "x": _values(tx),
                "y": _values(ty),
                "matrix": _values(tX),
                "transpose": _values(tXt),
                "xtx": _values(tXtX),
                "xty": _values(tXty),
                "beta": _values(tbeta),
            },
        },
    }


def _eilers(dataset):
    x = np.asarray(dataset["x"])
    y = np.asarray(dataset["y"])
    fits = []
    for k in (6, 10, 14):
        for lam in np.logspace(-3.0, 2.0, 6):
            model = EilersLinGAM(n_splines=k, lam=float(lam)).fit(x, y)
            stats = model.statistics_
            fits.append(
                {
                    "id": f"k{k}-lam{lam:.6g}",
                    "k": k,
                    "lam": float(lam),
                    "prediction": _prediction_state(model),
                    "coefficients": _values(model.coef_[:-1]),
                    "second_diff": _values(np.diff(model.coef_[:-1], n=2)),
                    "rss": float(stats["rss"]),
                    "edf": float(stats["edof"]),
                    "gcv": float(stats["GCV"]),
                }
            )
    optimum = min(fits, key=lambda state: state["gcv"])

    best = EilersLinGAM(n_splines=optimum["k"], lam=optimum["lam"]).fit(x, y)
    basis = best._terms[0].build_columns(GRID.reshape(-1, 1))
    spline_coefficients = best.coef_[:-1]
    partial_dependence = best.partial_dependence(0, GRID)
    np.testing.assert_allclose(basis @ spline_coefficients, partial_dependence)

    small_x = x[:12]
    small_y = y[:12]
    spline = _bsplines(small_x, count=6)
    X = np.column_stack([np.ones(small_x.size), spline])
    D = np.diff(np.eye(6), n=2, axis=0)
    P = np.zeros((7, 7))
    P[1:, 1:] = optimum["lam"] * (D.T @ D)
    Q, R = np.linalg.qr(X, mode="reduced")
    eigenvalues, eigenvectors = np.linalg.eigh(P)
    ridge = np.sqrt(np.finfo(float).eps)
    E = np.sqrt(np.maximum(eigenvalues, 0.0) + ridge)[:, None] * eigenvectors.T
    U, singular, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
    U1 = U[: R.shape[0]]
    beta = Vt.T @ ((U1.T @ (Q.T @ small_y)) / singular)
    np.testing.assert_allclose(
        (X.T @ X + P) @ beta,
        X.T @ small_y,
        rtol=1e-7,
        atol=1e-7,
    )

    constraint_x = np.linspace(0.0, 1.0, 36)
    constraint_y = 1.0 - np.exp(-3.5 * constraint_x)
    constraint_y += np.random.default_rng(7).normal(0.0, 0.12, constraint_x.size)
    unconstrained = EilersLinGAM(n_splines=10, lam=0.1).fit(constraint_x, constraint_y)
    constrained = EilersLinGAM(n_splines=10, lam=0.1, constraint="mono_inc").fit(
        constraint_x, constraint_y
    )

    outlier_y = y.copy()
    outliers = np.array([7, 15, 25, 31])
    outlier_y[outliers] += np.array([1.8, -1.7, 1.9, -1.8])
    unweighted = EilersLinGAM(n_splines=optimum["k"], lam=optimum["lam"]).fit(x, outlier_y)
    residual = outlier_y - unweighted.predict(x)
    mad = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-12
    u = np.abs(residual) / mad
    weights = np.where(u <= 1.345, 1.0, 1.345 / u)
    weighted = EilersLinGAM(n_splines=optimum["k"], lam=optimum["lam"]).fit(
        x, outlier_y, weights=weights
    )

    rng2 = np.random.default_rng(42)
    X2 = rng2.uniform(0.0, 1.0, (120, 2))
    surface_fn = (
        lambda x1, x2: np.cos(2.0 * np.pi * (x1 - 0.5) * (x2 - 0.5))
        + 2.5 * (x1 - 0.5) * (x2 - 0.5)
    )
    y2 = surface_fn(X2[:, 0], X2[:, 1]) + rng2.normal(0.0, 0.08, 120)
    additive_2d = EilersGAMCore("s(0, n_splines=6) + s(1, n_splines=6)").gridsearch(X2, y2)
    tensor_2d = EilersGAMCore("te(0, 1, n_splines=6)").gridsearch(X2, y2)
    g2 = np.linspace(0.0, 1.0, 12)
    g2_x1, g2_x2 = np.meshgrid(g2, g2, indexing="ij")
    grid_pairs = np.column_stack([g2_x1.ravel(), g2_x2.ravel()])

    return {
        "dataset": dataset,
        "states": {
            "basis": {
                "grid": _values(GRID),
                "columns": _values(basis),
                "coefficients": _values(spline_coefficients),
                "intercept": float(best.intercept_),
                "partial_dependence": _values(partial_dependence),
            },
            "fits": fits,
            "optimum": optimum,
            "penalty": {"difference": _values(D), "matrix": _values(D.T @ D)},
            "solver": {
                "design": _values(X),
                "r": _values(R),
                "e_matrix": _values(E),
                "penalty": _values(P),
                "singular_values": _values(singular),
                "coefficients": _values(beta),
            },
            "constraints": {
                "x": _values(constraint_x),
                "y": _values(constraint_y),
                "grid": _values(GRID),
                "unconstrained": _prediction_state(unconstrained),
                "constrained": _prediction_state(constrained),
            },
            "weights": {
                "x": _values(x),
                "y": _values(outlier_y),
                "outliers": outliers.tolist(),
                "weights": _values(weights),
                "grid": _values(GRID),
                "unweighted": _prediction_state(unweighted),
                "weighted": _prediction_state(weighted),
            },
            "tensor": {
                "grid": _values(g2),
                "truth": _values(surface_fn(grid_pairs[:, 0], grid_pairs[:, 1]).reshape(12, 12)),
                "additive": _values(additive_2d.predict(grid_pairs).reshape(12, 12)),
                "tensor": _values(tensor_2d.predict(grid_pairs).reshape(12, 12)),
                "additive_rss": float(additive_2d.statistics_["rss"]),
                "tensor_rss": float(tensor_2d.statistics_["rss"]),
                "additive_gcv": float(additive_2d.statistics_["GCV"]),
                "tensor_gcv": float(tensor_2d.statistics_["GCV"]),
                "additive_edf": float(additive_2d.statistics_["edof"]),
                "tensor_edf": float(tensor_2d.statistics_["edof"]),
            },
            "diagnostics": _diagnostics(best, x, y),
        },
    }


def _wood(dataset):
    x = np.asarray(dataset["x"])
    y = np.asarray(dataset["y"])
    families = {}
    null_dims = {"tp": 2, "cr": 2, "ps": 2, "cc": 1, "cp": 1, "ts": 0, "cs": 0}
    for basis_name in ("tp", "ts", "cr", "cs", "cc", "cp", "ps"):
        model = WoodLinGAM(k=8, bs=basis_name, sp=1.0).fit(x, y)
        families[basis_name] = {
            "k": 8,
            "null_space_dim": null_dims[basis_name],
            "columns": _values(model._terms[0].build_columns(GRID.reshape(-1, 1))),
            "prediction": _prediction_state(model),
            "edf": float(model.statistics_["edof"]),
        }

    basis = _bsplines(GRID, count=6)
    C = np.ones((1, GRID.size)) @ basis
    Q, _ = np.linalg.qr(C.T, mode="complete")
    Z = Q[:, 1:]
    centered = basis @ Z
    np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=1e-12)

    small_x = x[:12]
    small_y = y[:12]
    spline = _bsplines(small_x, count=6)
    C_small = np.ones((1, small_x.size)) @ spline
    Q_small, _ = np.linalg.qr(C_small.T, mode="complete")
    Z_small = Q_small[:, 1:]
    spline_c = spline @ Z_small
    X = np.column_stack([np.ones(small_x.size), spline_c])
    D = np.diff(np.eye(6), n=2, axis=0)
    S_c = Z_small.T @ (D.T @ D) @ Z_small
    S = np.zeros((6, 6))
    S[1:, 1:] = 0.5 * (S_c + S_c.T)
    _, R = np.linalg.qr(X, mode="reduced")
    lam = 0.5
    H = R.T @ R + lam * S
    H = 0.5 * (H + H.T)
    L = np.linalg.cholesky(H)
    beta = np.linalg.solve(H, X.T @ small_y)
    np.testing.assert_allclose(H @ beta, X.T @ small_y, rtol=1e-8, atol=1e-8)

    reml = []
    for lam in np.logspace(-3.0, 3.0, 13):
        model = WoodLinGAM(k=10, bs="cr", sp=float(lam)).fit(x, y)
        stats = model.statistics_
        reml.append(
            {
                "id": f"lam{lam:.6g}",
                "lam": float(lam),
                "prediction": _prediction_state(model),
                "rss": float(stats["rss"]),
                "edf": float(stats["edof"]),
                "score": float(stats["score"]),
            }
        )
    best = WoodLinGAM(k=10, bs="cr").fit(x, y)
    optimum = {
        "id": "reml-optimum",
        "lam": float(best.lam),
        "prediction": _prediction_state(best),
        "rss": float(best.statistics_["rss"]),
        "edf": float(best.statistics_["edof"]),
        "score": float(best.statistics_["score"]),
    }

    diagnostics = _diagnostics(best, x, y)
    X_grid = np.column_stack(
        [best._terms[0].build_columns(GRID.reshape(-1, 1)), np.ones(GRID.size)]
    )
    crit = float(norm.ppf(0.975))
    Vp = best.statistics_["Vp"]
    Ve = best.statistics_["Ve"]
    pred_grid = np.asarray(diagnostics["prediction"])
    se_vp = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X_grid, Vp, X_grid), 0.0))
    se_ve = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X_grid, Ve, X_grid), 0.0))
    np.testing.assert_allclose(pred_grid - crit * se_vp, diagnostics["lower"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pred_grid + crit * se_vp, diagnostics["upper"], rtol=1e-10, atol=1e-10)

    inference = {
        "grid": diagnostics["grid"],
        "prediction": diagnostics["prediction"],
        "lower": diagnostics["lower"],
        "upper": diagnostics["upper"],
        "ve_lower": _values(pred_grid - crit * se_ve),
        "ve_upper": _values(pred_grid + crit * se_ve),
        "prediction_lower": diagnostics["prediction_lower"],
        "prediction_upper": diagnostics["prediction_upper"],
        "coefficient_se": _values(best.statistics_["se"]),
        "f_statistics": _values(best.statistics_["f_stat_per_term"]),
        "p_values": _values(best.statistics_["p_values_per_term"]),
        "edf": _values(best.statistics_["edf_per_term"]),
        "edf1": _values(best.statistics_["ref_df_per_term"]),
    }
    return {
        "dataset": dataset,
        "states": {
            "basis": {"grid": _values(GRID), "families": families},
            "penalty": {
                "difference": _values(D),
                "matrix": _values(D.T @ D),
                "basis_grid": _values(GRID),
                "basis_columns": _values(basis),
            },
            "centering": {
                "grid": _values(GRID),
                "before_means": _values(basis.mean(axis=0)),
                "after_means": _values(centered.mean(axis=0)),
                "before_columns": _values(basis),
                "columns": _values(centered),
            },
            "solver": {
                "design": _values(X),
                "penalty": _values(S),
                "s_lambda": _values(lam * S),
                "h_matrix": _values(H),
                "r": _values(R),
                "cholesky": _values(L),
                "log_det_h": float(2.0 * np.sum(np.log(np.diag(L)))),
                "coefficients": _values(beta),
            },
            "reml": reml,
            "optimum": optimum,
            "inference": inference,
            "diagnostics": diagnostics,
        },
    }


def generate_all() -> dict[str, dict]:
    """Return all dashboard data without writing files."""
    dataset = _dataset()
    return {
        "foundations": _foundations(dataset),
        "eilers": _eilers(dataset),
        "wood": _wood(dataset),
    }


def main() -> None:
    destination = Path(__file__).resolve().parent / "_extra" / "dashboard" / "data"
    destination.mkdir(parents=True, exist_ok=True)
    for name, guide in generate_all().items():
        path = destination / f"{name}.json"
        path.write_text(
            json.dumps(guide, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
