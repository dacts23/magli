"""Penalized least-squares, Cholesky, and active-set constrained solvers for Eilers P-splines."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .._families import Family
from .._linalg import _qr_compress
from ._terms import _SplineTerm, _Term


def _penalty_sqrt(P: np.ndarray) -> np.ndarray:
    """Compute symmetric eigendecomposition square root E of (P + sqrt(eps) I)."""
    eps = np.finfo(float).eps
    # Eigendecompose symmetric P instead of Cholesky so huge lam cannot fail on tiny negative roundoff.
    P_sym = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P_sym)
    # shortcut: fixed sqrt(eps) ridge matches pygam parity, biases unscaled predictors with ||x||^2 <= 1e-8; scale per column if dropping strict pygam parity.
    return np.sqrt(np.maximum(eigvals, 0.0) + np.sqrt(eps))[:, None] * eigvecs.T


def _pirls_solve_from_sqrt(
    R: np.ndarray,
    E: np.ndarray,
    qty: np.ndarray,
    rhs: np.ndarray | None = None,
) -> np.ndarray:
    """Solve (R^T R + E^T E) beta = R^T qty (or rhs) in O(m^2) without forming B_q or V_inv."""
    U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
    Vt_d = Vt.T / d
    if rhs is not None:
        return Vt_d @ (Vt_d.T @ rhs)
    U1 = U[: R.shape[0], :]
    return Vt_d @ (U1.T @ qty)


def _pirls_factors_from_sqrt(
    R: np.ndarray,
    E: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (U1, Vt_d @ U1.T, Vt_d @ Vt_d.T) from QR factor R and penalty sqrt E."""
    min_nm = R.shape[0]
    U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
    U1 = U[:min_nm, :]
    Vt_d = Vt.T / d
    return U1, Vt_d @ U1.T, Vt_d @ Vt_d.T


def _pirls_factors(
    R: np.ndarray,
    P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (U1, Vt_d @ U1.T, Vt_d @ Vt_d.T) for precomputed QR factor R and penalty P."""
    return _pirls_factors_from_sqrt(R, _penalty_sqrt(P))


_DEFAULT_PIRLS_FACTORS = _pirls_factors


def solve_pirls(
    X: np.ndarray,
    y: np.ndarray,
    P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    max_iter: int = 100,
    tol: float = 1e-4,
    weight_scale: float = 1.0,
    coef_init: np.ndarray | None = None,
    rhs: np.ndarray | None = None,
    need_factors: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = R.shape[1]
    min_nm = R.shape[0]
    coef = (
        _init_constrained_coef(m)
        if coef_init is None
        else np.asarray(coef_init, dtype=float).copy()
    )
    P_eff = P
    last_svd: tuple[np.ndarray, np.ndarray] | None = None
    last_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for _ in range(max_iter):
        P_eff = P.copy()
        for t, (s, e) in zip(terms, coef_slices):
            if isinstance(t, _SplineTerm) and t.has_shape_constraint:
                P_eff[s:e, s:e] += t.build_constraint_penalty(
                    coef[s:e], weight_scale=weight_scale
                )
        if _pirls_factors is _DEFAULT_PIRLS_FACTORS:
            U, d, Vt = np.linalg.svd(np.vstack([R, _penalty_sqrt(P_eff)]), full_matrices=False)
            U1_i = U[:min_nm, :]
            Vt_d = Vt.T / d
            coef_new = (Vt_d @ (Vt_d.T @ rhs)) if rhs is not None else (Vt_d @ (U1_i.T @ qty))
            last_svd = (U1_i, Vt_d)
        else:
            last_factors = _pirls_factors(R, P_eff)
            _, B_q, V_inv = last_factors
            coef_new = (V_inv @ rhs) if rhs is not None else (B_q @ qty)
        if _constrained_converged(coef, coef_new, tol):
            coef = coef_new
            break
        coef = coef_new
    if not need_factors:
        empty = np.empty((0, 0), dtype=float)
        return coef, empty, empty, empty
    if last_factors is not None:
        return coef, last_factors[0], last_factors[1], last_factors[2]
    if last_svd is not None:
        U1, Vt_d = last_svd
        return coef, U1, Vt_d @ U1.T, Vt_d @ Vt_d.T
    U1, B_q, V_inv = _pirls_factors(R, P_eff)
    return coef, U1, B_q, V_inv


def _solve_constrained_grid(
    R: np.ndarray,
    RtR: np.ndarray,
    Rt_qty: np.ndarray,
    qty: np.ndarray,
    P: np.ndarray,
    terms: list[_Term],
    coef_slices: list[tuple[int, int]],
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
            R, qty, P, terms, coef_slices,
            max_iter=max_iter, tol=tol, weight_scale=weight_scale,
        )
        return coef_fb, float(np.sum(U1_fb**2))


def solve_pirls_family(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    offset: np.ndarray | None,
    P: np.ndarray,
    family: Family,
    terms: list[_Term],
    coef_slices: list[tuple[int, int]],
    beta_init: np.ndarray | None = None,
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
    constrained_terms = [
        (t, s, e)
        for t, (s, e) in zip(terms, coef_slices)
        if isinstance(t, _SplineTerm) and t.has_shape_constraint
    ]
    constrained = bool(constrained_terms)
    E_const = _penalty_sqrt(P) if not constrained else None

    is_log_link = family.link.name == "log"

    def _hinge_energy(beta: np.ndarray, weight_scale: float) -> float:
        total = 0.0
        lam_con = 1e9 * weight_scale
        for t, s, e in constrained_terms:
            b = beta[s:e]
            assert t.constraint is not None
            d = (
                np.diff(b, n=1)
                if t.constraint in ("mono_inc", "mono_dec")
                else np.diff(b, n=2)
            )
            viol = (
                d[d < 0.0]
                if t.constraint in ("mono_inc", "convex")
                else d[d > 0.0]
            )
            total += lam_con * float(np.dot(viol, viol))
        return 0.5 * total

    def evaluate(beta: np.ndarray, weight_scale: float | None = None):
        eta_raw = X @ beta + off
        eta_eval = family.clip_pirls_eta(eta_raw)
        # Keep eta and mu consistent past |eta|=50 for log links.
        mu_new = family.link.link_inv(eta_eval if is_log_link else eta_raw)
        dev_new = family.deviance_from_eta(y, eta_raw, w)
        objective = 0.5 * dev_new + 0.5 * float(beta @ P @ beta)
        if constrained and weight_scale is not None:
            objective += _hinge_energy(beta, weight_scale)
        return eta_eval, mu_new, dev_new, objective

    active = w > 0.0
    if beta_init is None:
        mu_init = family.init_mu(y, w)
        eta_init = family.clip_pirls_eta(family.link.link(mu_init))
        coef = np.linalg.lstsq(X[active], (eta_init - off)[active], rcond=None)[0]
    else:
        coef = np.asarray(beta_init, dtype=float).copy()
    eta, mu, deviance, objective = evaluate(coef)
    if not np.isfinite(objective) and np.any(active) and X.shape[1] > 0:
        mu_init = family.init_mu(y, w)
        eta_init = family.clip_pirls_eta(family.link.link(mu_init))
        coef = family.fallback_init_coef(X, y, w, off, active, eta_init)
        eta, mu, deviance, objective = evaluate(coef)

    def _factor_at(
        cur_eta: np.ndarray,
        cur_mu: np.ndarray,
        cur_coef: np.ndarray,
        *,
        need_factors: bool = False,
    ):
        ww, score = family.fisher_score_weights(y, cur_mu, cur_eta, w, active)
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
        # Avoid dividing score by sqrt(eps) when active rows hit the working-weight floor.
        rhs_cur = (
            X_act.T @ (ww[active] * eta_no_off + score[active])
            if np.any(ww[active] <= eps * 10.0)
            else None
        )
        w_scale: float | None = None
        if constrained:
            ww_pos = ww[ww > 0.0]
            w_scale = float(np.mean(ww_pos)) if ww_pos.size else 1.0
            coef_cur, U1_cur, B_q_cur, V_inv_cur = _solve_constrained(
                R_cur,
                qty_cur,
                P,
                terms,
                coef_slices,
                weight_scale=w_scale,
                coef_init=cur_coef,
                rhs=rhs_cur,
                need_factors=need_factors,
            )
        elif not need_factors and _pirls_factors is _DEFAULT_PIRLS_FACTORS and E_const is not None:
            empty = np.empty((0, 0), dtype=float)
            coef_cur = _pirls_solve_from_sqrt(R_cur, E_const, qty_cur, rhs_cur)
            U1_cur, B_q_cur, V_inv_cur = empty, empty, empty
        else:
            if _pirls_factors is _DEFAULT_PIRLS_FACTORS and E_const is not None:
                U1_cur, B_q_cur, V_inv_cur = _pirls_factors_from_sqrt(R_cur, E_const)
            else:
                U1_cur, B_q_cur, V_inv_cur = _pirls_factors(R_cur, P)
            coef_cur = (V_inv_cur @ rhs_cur) if rhs_cur is not None else (B_q_cur @ qty_cur)
        return ww, R_cur, U1_cur, B_q_cur, V_inv_cur, coef_cur, w_scale

    converged = False
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        prev_coef = coef
        _, _, _, _, _, coef_new, w_scale = _factor_at(eta, mu, coef, need_factors=False)

        if constrained and w_scale is not None:
            previous_objective = objective + _hinge_energy(coef, w_scale)
        else:
            previous_objective = objective
        stalled = False
        trial_coef = coef
        trial_eta, trial_mu = eta, mu
        trial_deviance, trial_objective = deviance, objective
        if np.all(np.isfinite(coef_new)):
            for halving in range(26):
                step = 0.5**halving
                trial_coef = coef + step * (coef_new - coef)
                trial_eta, trial_mu, trial_deviance, trial_objective = evaluate(
                    trial_coef, weight_scale=w_scale
                )
                if np.isfinite(trial_objective) and trial_objective <= previous_objective:
                    break
            else:
                stalled = True
        else:
            stalled = True

        if stalled:
            if np.all(np.isfinite(coef_new)):
                step_norm = float(np.linalg.norm(coef_new - coef))
                coef_norm = max(float(np.linalg.norm(coef)), 1.0)
                if step_norm <= np.sqrt(tol) * coef_norm and (
                    step_norm <= tol * coef_norm
                    or (
                        np.isfinite(trial_objective)
                        and abs(trial_objective - previous_objective)
                        <= tol * max(abs(previous_objective), eps)
                    )
                ):
                    converged = True
            break

        coef = trial_coef
        eta, mu = trial_eta, trial_mu
        deviance = trial_deviance
        # Keep stored objective unconstrained so the next iteration adds the new hinge energy cleanly.
        objective = (
            trial_objective - _hinge_energy(coef, w_scale)
            if (constrained and w_scale is not None)
            else trial_objective
        )
        coef_diff = float(np.linalg.norm(coef - prev_coef))
        coef_norm = max(float(np.linalg.norm(coef)), 1.0)
        if (
            np.isfinite(previous_objective)
            and abs(previous_objective - trial_objective)
            < tol * max(abs(previous_objective), eps)
            and coef_diff <= np.sqrt(tol) * coef_norm
        ):
            converged = True
            break

    # Recompute factors at the final (eta, mu) so returned weights, covariance, and edf match coef.
    working_weights, R, U1, B_q, V_inv, _, _ = _factor_at(eta, mu, coef, need_factors=True)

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
