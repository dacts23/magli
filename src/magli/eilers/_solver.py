"""Penalized least-squares, Cholesky, and active-set constrained solvers for Eilers P-splines."""

import warnings
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve, solve_triangular

from .._families import Family
from .._linalg import _qr_compress
from ._terms import _SplineTerm, _Term


def _pirls_factors(
    R: np.ndarray,
    P: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (U1, Vt_d @ U1.T, Vt_d @ Vt_d.T) for precomputed QR factor R and penalty P."""
    eps = np.finfo(float).eps
    # Eigendecompose symmetric P instead of Cholesky so huge lam cannot fail on tiny negative roundoff.
    P_sym = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P_sym)
    # shortcut: fixed sqrt(eps) ridge matches pygam parity, biases unscaled predictors with ||x||^2 <= 1e-8; scale per column if dropping strict pygam parity.
    E = np.sqrt(np.maximum(eigvals, 0.0) + np.sqrt(eps))[:, None] * eigvecs.T
    min_nm = R.shape[0]
    U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
    U1 = U[:min_nm, :]
    Vt_d = Vt.T / d
    return U1, Vt_d @ U1.T, Vt_d @ Vt_d.T


def solve_pirls(
    X: np.ndarray,
    y: np.ndarray,
    P: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve penalized least squares: (X^T X + P) beta = X^T y."""
    Q, R = np.linalg.qr(X)
    U1, B_q, _ = _pirls_factors(R, P)
    B_solve = B_q @ Q.T
    return B_q @ (Q.T @ y), U1, B_solve


def _chol_solve_guarded(
    B_buf: np.ndarray, Rt_qty: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Factor B_buf with jitter + pivot guard and solve B_buf @ coef = Rt_qty."""
    m = B_buf.shape[0]
    # shortcut: fixed 1e-8 jitter matches _pirls_factors/pygam on standard scales; scale with diag(RtR) if dropping strict pygam parity.
    B_buf.flat[:: m + 1] += 1e-8
    diag_B = np.diag(B_buf).copy()
    c_chol, lower = cho_factor(B_buf, overwrite_a=True, check_finite=False)
    if np.any(
        np.diag(c_chol) ** 2 <= 1e-12 * np.maximum(diag_B, np.finfo(float).tiny)
    ):
        raise np.linalg.LinAlgError("Numerically rank-deficient normal matrix.")
    coef = cho_solve((c_chol, lower), Rt_qty, check_finite=False)
    if not np.all(np.isfinite(coef)):
        raise np.linalg.LinAlgError("Non-finite Cholesky solution.")
    return coef, c_chol, lower


def _chol_edf(c_chol: np.ndarray, lower: bool, R: np.ndarray) -> float:
    """Compute EDF = tr((R^T R + P)^{-1} R^T R) from Cholesky factor."""
    Z_Rt = solve_triangular(
        c_chol, R.T, lower=lower, trans="N" if lower else "T", check_finite=False
    )
    return float(np.sum(Z_Rt**2))


def _constrained_converged(
    coef: np.ndarray, coef_new: np.ndarray, tol: float
) -> bool:
    return bool(
        np.linalg.norm(coef - coef_new)
        < tol * min(1.0, max(float(np.linalg.norm(coef_new)), 1e-12))
    )


def _init_constrained_coef(m: int) -> np.ndarray:
    return np.ones(m) * np.sqrt(np.finfo(float).eps)


def _solve_constrained(
    R: np.ndarray,
    qty: np.ndarray,
    P: np.ndarray,
    terms: list[_Term],
    coef_slices: list[tuple[int, int]],
    fit_intercept: bool,
    max_iter: int = 100,
    tol: float = 1e-4,
    weight_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = R.shape[1]
    coef = _init_constrained_coef(m)
    for _ in range(max_iter):
        blocks = [
            t.build_constraint_penalty(coef[s:e], weight_scale=weight_scale)
            if isinstance(t, _SplineTerm)
            else np.zeros((t.n_coefs, t.n_coefs))
            for t, (s, e) in zip(terms, coef_slices)
        ]
        if fit_intercept:
            blocks.append(np.zeros((1, 1)))
        C = blocks[0] if len(blocks) == 1 else block_diag(*blocks)
        P_eff = P + C
        U1, B_q, V_inv = _pirls_factors(R, P_eff)
        coef_new = B_q @ qty
        if _constrained_converged(coef, coef_new, tol):
            return coef_new, U1, B_q, V_inv
        coef = coef_new
    return coef, U1, B_q, V_inv


def _solve_constrained_grid(
    R: np.ndarray,
    RtR: np.ndarray,
    Rt_qty: np.ndarray,
    qty: np.ndarray,
    P: np.ndarray,
    terms: list[_Term],
    coef_slices: list[tuple[int, int]],
    fit_intercept: bool,
    B_buf: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-4,
    weight_scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Cholesky fast path for shape-constrained gridsearch with SVD fallback."""
    m = R.shape[1]
    coef = _init_constrained_coef(m)
    c_chol: np.ndarray | None = None
    lower = False
    try:
        for _ in range(max_iter):
            np.add(RtR, P, out=B_buf)
            for t, (s, e) in zip(terms, coef_slices):
                if isinstance(t, _SplineTerm) and t.has_shape_constraint:
                    B_buf[s:e, s:e] += t.build_constraint_penalty(
                        coef[s:e], weight_scale=weight_scale
                    )
            coef_new, c_chol, lower = _chol_solve_guarded(B_buf, Rt_qty)
            if _constrained_converged(coef, coef_new, tol):
                coef = coef_new
                break
            coef = coef_new
        assert c_chol is not None
        return coef, _chol_edf(c_chol, lower, R)
    except np.linalg.LinAlgError:
        coef_fb, U1_fb, _, _ = _solve_constrained(
            R, qty, P, terms, coef_slices, fit_intercept,
            max_iter=max_iter, tol=tol, weight_scale=weight_scale,
        )
        return coef_fb, float(np.sum(U1_fb**2))


def solve_pirls_family(
    X: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray],
    offset: Optional[np.ndarray],
    P: np.ndarray,
    family: Family,
    terms: list[_Term],
    coef_slices: list[tuple[int, int]],
    fit_intercept: bool,
    beta_init: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> dict:
    """Fit an exponential-family GAM by PIRLS with penalized-deviance step-halving."""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    y = family.validate_y(y, w)
    off = (
        np.zeros_like(y)
        if offset is None
        else np.broadcast_to(np.asarray(offset, dtype=float), y.shape)
    )
    eps = np.finfo(float).eps

    def evaluate(beta):
        eta_raw = X @ beta + off
        eta_eval = np.clip(eta_raw, -50.0, 50.0)
        mu_new = family.link.link_inv(eta_raw)
        dev_new = family.deviance_from_eta(y, eta_raw, w)
        objective = 0.5 * dev_new + 0.5 * float(beta @ P @ beta)
        return eta_eval, mu_new, dev_new, objective

    if beta_init is None:
        mu_init = family.init_mu(y, w)
        eta_init = np.clip(family.link.link(mu_init), -50.0, 50.0)
        active = w > 0.0
        coef = np.linalg.lstsq(X[active], (eta_init - off)[active], rcond=None)[0]
    else:
        coef = np.asarray(beta_init, dtype=float).copy()
    eta, mu, deviance, objective = evaluate(coef)

    active = w > 0.0
    constrained = any(
        isinstance(term, _SplineTerm) and term.has_shape_constraint for term in terms
    )
    canonical = family.link.name == family.canonical_link

    def _factor_at(cur_eta: np.ndarray, cur_mu: np.ndarray, cur_coef: np.ndarray):
        dmu = family.link.dmu_deta(cur_eta)
        if canonical:
            ww = np.where(active, np.maximum(w * dmu, eps), 0.0)
            score = np.where(active, w * (y - cur_mu), 0.0)
        else:
            mu_clipped = family.clip_mu(cur_mu)
            variance = family.variance(mu_clipped)
            ww = np.zeros_like(cur_mu)
            np.divide(w * dmu**2, variance, out=ww, where=variance > 0.0)
            ww = np.where(active, np.maximum(ww, eps), 0.0)
            score = np.zeros_like(cur_mu)
            np.divide(w * dmu * (y - mu_clipped), variance, out=score, where=variance > 0.0)
            score = np.where(active, score, 0.0)
        sqrt_w = np.sqrt(ww)
        X_act = X[active]
        eta_no_off = X_act @ cur_coef
        y_w = sqrt_w[active] * eta_no_off + np.divide(
            score[active],
            sqrt_w[active],
            out=np.zeros_like(score[active]),
            where=sqrt_w[active] > 0.0,
        )
        R_cur, qty_cur, _ = _qr_compress(X_act * sqrt_w[active, None], y_w)
        if constrained:
            weight_scale = float(np.mean(ww[ww > 0.0]))
            coef_cur, U1_cur, B_q_cur, V_inv_cur = _solve_constrained(
                R_cur,
                qty_cur,
                P,
                terms,
                coef_slices,
                fit_intercept,
                weight_scale=weight_scale,
            )
        else:
            U1_cur, B_q_cur, V_inv_cur = _pirls_factors(R_cur, P)
            # Avoid dividing score by sqrt(eps) when active rows hit the working-weight floor.
            if np.any(ww[active] <= eps * 10.0):
                rhs = X_act.T @ (ww[active] * eta_no_off + score[active])
                coef_cur = V_inv_cur @ rhs
            else:
                coef_cur = B_q_cur @ qty_cur
        return ww, R_cur, U1_cur, B_q_cur, V_inv_cur, coef_cur

    converged = False
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        _, _, _, _, _, coef_new = _factor_at(eta, mu, coef)

        previous_objective = objective
        stalled = False
        if np.all(np.isfinite(coef_new)):
            for halving in range(26):
                step = 0.5**halving
                trial_coef = coef + step * (coef_new - coef)
                trial_eta, trial_mu, trial_deviance, trial_objective = evaluate(trial_coef)
                if np.isfinite(trial_objective) and trial_objective <= previous_objective:
                    break
            else:
                stalled = True
        else:
            stalled = True

        if stalled:
            break

        coef = trial_coef
        eta, mu = trial_eta, trial_mu
        deviance, objective = trial_deviance, trial_objective
        if np.isfinite(previous_objective) and abs(previous_objective - objective) < tol * max(
            abs(previous_objective), eps
        ):
            converged = True
            break

    # Recompute factors at the final (eta, mu) so returned weights, covariance, and edf match coef.
    working_weights, R, U1, B_q, V_inv, _ = _factor_at(eta, mu, coef)
    deviance = family.deviance(y, mu, w)

    if not converged:
        warnings.warn(
            f"Eilers family PIRLS did not converge in {n_iter} iterations; "
            "returning the best iterate",
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        "coef": coef,
        "mu": family.clip_mu(mu),
        "eta": eta,
        "deviance": deviance,
        "working_weights": working_weights,
        "R": R,
        "B_q": B_q,
        "V_inv": V_inv,
        "edf": float(np.sum(U1**2)),
        "n_iter": n_iter,
        "converged": converged,
    }
