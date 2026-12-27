"""Non-Gaussian PIRLS engine for the Wood (2011) GAM backend."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy import linalg, optimize

from .._families import Family
from .._linalg import _qr_compress
from .._validation import _normalize_wood_method, _validate_scale
from ._criteria import (
    _ml_range_logdet_and_inv,
    _penalty_log_det_and_grad,
    _setup_penalties,
    _solve_penalized_system,
)
from ._inference import _assemble_vc_and_edf2, _assess_fit_degeneracy, _compute_term_tests
from ._optimizer import (
    _build_unit_penalty,
    _default_optimizer_info,
    _degenerate_term_tests,
    _optimize_wood_rho,
    _valid_sp_opt,
    _validate_offset_vec,
)


def _penalty_energy(
    coef: np.ndarray,
    pen: dict[str, Any],
    sp_vals: list[float],
) -> float:
    """Evaluate ``coef' S_lambda coef`` via ``pen_sqrt`` factors to avoid cancellation at high sp."""
    total = 0.0
    for (s0, s1), sqrt_s, l_val in zip(pen["pen_bounds"], pen["pen_sqrt"], sp_vals):
        if s1 > s0 and l_val > 0.0 and sqrt_s.shape[0] > 0:
            total += l_val * float(np.sum((sqrt_s @ coef[s0:s1]) ** 2))
    return total


def _pirls_wood(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray | None,
    S_total: np.ndarray,
    family: Family,
    max_iter: int = 100,
    tol: float = 1e-10,
    pen: dict[str, Any] | None = None,
    sp_vals: list[float] | None = None,
) -> dict[str, Any]:
    """Fit a penalized non-Gaussian Wood GAM via Fisher-scoring PIRLS.

    Uses raw prior weights (no ``w_norm`` normalization), caps ``|eta|`` at 50,
    floors active working weights at float epsilon, and recomputes all factors
    at the final ``(eta, mu)``.
    """
    n, p = X.shape
    w_arr = np.asarray(w, dtype=float)
    y_arr = family.validate_y(y, w_arr)
    off = (
        np.zeros(n, dtype=float)
        if offset is None
        else np.broadcast_to(np.asarray(offset, dtype=float), y_arr.shape)
    )
    active = w_arr > 0.0
    eps = np.finfo(float).eps
    eye_p = np.eye(p, dtype=float)

    def _evaluate(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        eta_raw = X @ beta + off
        eta_eval = family.link.clip_eta(eta_raw)
        mu_new = family.link.link_inv(eta_raw)
        dev_new = family.deviance_from_eta(y_arr, eta_raw, w_arr)
        pen_e = (
            _penalty_energy(beta, pen, sp_vals)
            if (pen is not None and sp_vals is not None)
            else float(beta @ S_total @ beta)
        )
        obj_new = 0.5 * dev_new + 0.5 * pen_e
        return eta_eval, mu_new, dev_new, obj_new

    def _factor_at(
        cur_eta: np.ndarray, cur_mu: np.ndarray, cur_coef: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        W_cur, score = family.fisher_score_weights(
            y_arr, cur_mu, cur_eta, w_arr, active
        )
        XtWX_cur = X.T @ (W_cur[:, None] * X)
        # Use unclipped X @ cur_coef so Newton step matches the penalized gradient past |eta|=50.
        Xty_cur = XtWX_cur @ cur_coef + X.T @ score
        coef_cur, log_det_H_cur, _, _, H_inv_cur = _solve_penalized_system(
            XtWX_cur + S_total, Xty_cur, eye_p, need_inv=True
        )
        if H_inv_cur is None:
            raise RuntimeError("Penalized system solver did not return H_inv.")
        return W_cur, XtWX_cur, H_inv_cur, log_det_H_cur, coef_cur

    mu_init = family.init_mu(y_arr, w_arr)
    eta_init = family.link.clip_eta(family.link.link(mu_init))
    if np.any(active) and p > 0:
        coef = np.linalg.lstsq(X[active], (eta_init - off)[active], rcond=None)[0]
    else:
        coef = np.zeros(p, dtype=float)
    eta, mu, deviance, objective = _evaluate(coef)
    if not np.isfinite(objective) and np.any(active) and p > 0:
        # Domain-restricted links (sqrt/identity/inverse) can overshoot on lstsq init.
        coef = family.fallback_init_coef(X, y_arr, w_arr, off, active, eta_init)
        eta, mu, deviance, objective = _evaluate(coef)

    best_state = (coef, eta, mu, deviance, objective)
    converged = False
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        _, _, _, _, coef_new = _factor_at(eta, mu, coef)
        prev_coef = coef
        prev_obj = objective
        stalled = False

        if np.all(np.isfinite(coef_new)):
            for halving in range(26):
                step = 0.5**halving
                trial_coef = coef + step * (coef_new - coef)
                trial_eta, trial_mu, trial_dev, trial_obj = _evaluate(trial_coef)
                if np.isfinite(trial_obj) and trial_obj <= prev_obj:
                    break
            else:
                stalled = True
        else:
            stalled = True

        if stalled:
            break

        coef = trial_coef
        eta, mu = trial_eta, trial_mu
        deviance, objective = trial_dev, trial_obj
        if np.isfinite(objective) and np.all(np.isfinite(coef)) and objective <= best_state[4]:
            best_state = (coef, eta, mu, deviance, objective)

        coef_diff = float(np.max(np.abs(coef - prev_coef))) if p > 0 else 0.0
        coef_scale = max(1.0, float(np.max(np.abs(coef)))) if p > 0 else 1.0
        if (
            np.isfinite(prev_obj)
            and abs(prev_obj - objective) < tol * max(abs(prev_obj), eps)
            and coef_diff <= tol * coef_scale
        ):
            converged = True
            break

    coef, eta, mu, deviance, _ = best_state
    W, XtWX, H_inv, log_det_H, _ = _factor_at(eta, mu, coef)
    edf = float(np.sum(H_inv * XtWX))

    if not converged:
        warnings.warn(
            f"Wood family PIRLS did not converge in {n_iter} iterations; "
            "returning the best finite iterate.",
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        "coef": coef,
        "H_inv": H_inv,
        "log_det_H": log_det_H,
        "W": W,
        "XtWX": XtWX,
        "mu": mu,
        "eta": eta,
        "deviance": deviance,
        "edf": edf,
        "n_iter": n_iter,
        "converged": converged,
    }


def _assemble_penalty(
    pen_bounds: list[tuple[int, int]],
    pen_sub: list[np.ndarray],
    sp_vals: list[float],
    p: int,
) -> np.ndarray:
    """Assemble full penalty matrix ``S_total`` from active blocks and smoothing parameters."""
    S_total = np.zeros((p, p), dtype=float)
    for (s0, s1), sub, l_val in zip(pen_bounds, pen_sub, sp_vals):
        if s1 > s0 and l_val > 0.0:
            S_total[s0:s1, s0:s1] += l_val * sub
    return S_total


def _newton_hessian_factors(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    pirls: dict[str, Any],
    active: np.ndarray,
    S_total: np.ndarray,
    family: Family,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Return ``(H_N, H_N_inv, log_det_H_N, dW_F_deta, dW_N_deta)`` with PD fallback."""
    _, W_N, dW_F_deta, dW_N_deta = family.weights_and_derivs(
        y, pirls["mu"], pirls["eta"], w, active
    )
    if family.link.name == family.canonical_link:
        return (
            pirls["XtWX"] + S_total,
            pirls["H_inv"],
            float(pirls["log_det_H"]),
            dW_F_deta,
            dW_N_deta,
        )

    p = X.shape[1]
    eye_p = np.eye(p, dtype=float)
    eps = np.finfo(float).eps
    for use_pos_clip in (False, True):
        if use_pos_clip:
            W_try = np.where(active, np.maximum(W_N, eps), 0.0)
            dW_try = np.where(active & (W_N > eps), dW_N_deta, 0.0)
        else:
            W_try = W_N
            dW_try = dW_N_deta
        H_try = X.T @ (W_try[:, None] * X) + S_total
        if not np.all(np.isfinite(H_try)):
            continue
        try:
            c, lower = linalg.cho_factor(H_try, check_finite=False)
            if np.any(
                np.diag(c) ** 2 <= 1e-12 * np.maximum(np.diag(H_try), np.finfo(float).tiny)
            ):
                raise linalg.LinAlgError("Indefinite or near-singular Hessian.")
            log_det_try = 2.0 * float(np.sum(np.log(np.diag(c))))
            H_inv_try = linalg.cho_solve((c, lower), eye_p, check_finite=False)
            return H_try, H_inv_try, log_det_try, dW_F_deta, dW_try
        except linalg.LinAlgError:
            continue

    return (
        pirls["XtWX"] + S_total,
        pirls["H_inv"],
        float(pirls["log_det_H"]),
        dW_F_deta,
        dW_F_deta,
    )


def _gcv_ubre_family_score_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    pirls: dict[str, Any],
    active: np.ndarray,
    n_obs: int,
    gamma: float,
    current_sp: list[float],
    S_total: np.ndarray,
    pen: dict[str, Any],
    family: Family,
    compute_grad: bool,
    *,
    phi_fixed: float | None = 1.0,
) -> tuple[float, np.ndarray | None]:
    """Compute UBRE (fixed ``phi``) or GCV (estimated ``phi``) and optional analytic gradient."""
    free_indices = pen["free_indices"]
    deviance = float(pirls["deviance"])
    edf = float(pirls["edf"])
    if n_obs <= 0:
        return float("nan"), (np.zeros(len(free_indices), dtype=float) if compute_grad else None)

    if phi_fixed is None:
        denom = float(n_obs) - gamma * edf
        if denom <= 0.0:
            return float("inf"), (np.zeros(len(free_indices), dtype=float) if compute_grad else None)
        score = float(n_obs * deviance / denom**2)
        g_dev = float(n_obs) / denom**2
        g_edf = 2.0 * gamma * score / denom
    else:
        score = float(deviance / n_obs - phi_fixed + 2.0 * gamma * edf * phi_fixed / n_obs)
        g_dev = 1.0 / n_obs
        g_edf = 2.0 * gamma * phi_fixed / n_obs

    if not compute_grad:
        return score, None

    grad = np.zeros(len(free_indices), dtype=float)
    if not free_indices:
        return score, grad

    coef = pirls["coef"]
    H_inv = pirls["H_inv"]
    XtWX = pirls["XtWX"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    _, H_N_inv, _, dW_F_deta, _ = _newton_hessian_factors(
        X, y, w, pirls, active, S_total, family
    )
    H_XtWX_H = (H_inv @ XtWX) @ H_inv
    X_H_inv = X @ H_inv
    m_diag = np.sum((X_H_inv @ S_total) * X_H_inv, axis=1)
    # Envelope identity holds for all exponential links: d(deviance)/dbeta = -2 * S_total @ beta.
    grad_beta_part = -2.0 * g_dev * (S_total @ coef) + g_edf * (X.T @ (dW_F_deta * m_diag))

    for k_i, idx in enumerate(free_indices):
        s0, s1 = pen_bounds[idx]
        lam_j = current_sp[idx]
        if s1 <= s0 or lam_j <= 0.0:
            continue
        sub = pen_sub[idx]
        dbeta = -(H_N_inv[:, s0:s1] @ (lam_j * (sub @ coef[s0:s1])))
        direct_dedf = -lam_j * float(np.sum(H_XtWX_H[s0:s1, s0:s1] * sub))
        grad[k_i] = float(grad_beta_part @ dbeta) + g_edf * direct_dedf
    return score, grad


def _solve_reml_phi(
    Dp: float,
    y: np.ndarray | None,
    w: np.ndarray | None,
    n_obs: int,
    method: str,
    M_p: int,
    family: Family,
    gamma: float = 1.0,
) -> float:
    """Solve for the profiled REML/ML dispersion parameter ``phi``."""
    w_max = (
        float(np.max(w[w > 0.0]))
        if (w is not None and np.any(w > 0.0))
        else 1.0
    )
    phi_floor = max(1e-150, w_max / 1e150)
    log_phi_floor = float(np.log(phi_floor))
    df_phi = (
        max(float(n_obs) - gamma * float(M_p), 1.0)
        if method != "ML"
        else max(float(n_obs), 1.0)
    )
    if Dp <= 0.0:
        return phi_floor
    phi0 = max(Dp / df_phi, phi_floor)
    if family.name != "gamma" or y is None or w is None:
        return phi0

    reml_shift = 0.5 * float(M_p) if method != "ML" else 0.0

    def _g_and_gp(log_phi: float) -> tuple[float, float]:
        phi = float(np.exp(np.clip(log_phi, log_phi_floor, 700.0)))
        _, ls1, ls2 = family.ls_sat_and_derivs(y, w, scale=phi)
        g = (-Dp / (2.0 * phi) - phi * ls1) / gamma - reml_shift
        gp = (Dp / (2.0 * phi) - (phi**2) * ls2 - phi * ls1) / gamma
        return g, gp

    lp = float(np.log(phi0))
    tol = 1e-13 * max(1.0, float(n_obs))
    for _ in range(25):
        g, gp = _g_and_gp(lp)
        if abs(g) <= tol:
            return float(np.exp(np.clip(lp, log_phi_floor, 700.0)))
        if gp > 0.0 and np.isfinite(gp):
            step = -g / gp
            if abs(step) > 5.0:
                step = float(np.copysign(5.0, step))
            lp_next = float(np.clip(lp + step, log_phi_floor, 700.0))
            if abs(lp_next - lp) <= 1e-13:
                return float(np.exp(lp_next))
            lp = lp_next
        else:
            break

    # Bracketed fallback when Newton stalls on extreme skew/dispersion.
    lo = max(lp - 2.0, log_phi_floor)
    hi = lp + 2.0
    for _ in range(60):
        if _g_and_gp(lo)[0] <= 0.0 or lo <= log_phi_floor:
            break
        lo = max(lo - 4.0, log_phi_floor)
    for _ in range(60):
        if _g_and_gp(hi)[0] >= 0.0:
            break
        hi += 4.0
    g_lo = _g_and_gp(lo)[0]
    g_hi = _g_and_gp(hi)[0]
    if g_lo <= 0.0 <= g_hi:
        lp = float(optimize.brentq(lambda t: _g_and_gp(t)[0], lo, hi, xtol=1e-13))
    return float(np.exp(np.clip(lp, log_phi_floor, 700.0)))


def _laplace_reml_score_and_grad(
    X: np.ndarray,
    pirls: dict[str, Any],
    active: np.ndarray,
    method: str,
    current_sp: list[float],
    S_total: np.ndarray,
    pen: dict[str, Any],
    family: Family,
    compute_grad: bool,
    ls_sat: float = 0.0,
    *,
    y: np.ndarray | None = None,
    w: np.ndarray | None = None,
    n_obs: int = 0,
    phi_fixed: float | None = 1.0,
    gamma: float = 1.0,
) -> tuple[float, np.ndarray | None]:
    """Compute Wood (2011) Laplace REML/ML/P-REML/P-ML score and optional analytic gradient."""
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    rank_S_list = pen["rank_S_list"]
    overlapping = pen["overlapping"]

    coef = pirls["coef"]
    Dp = float(pirls["deviance"]) + _penalty_energy(coef, pen, current_sp)
    is_pearson = method in ("P-REML", "P-ML")

    log_det_S, dlogS_overlap = _penalty_log_det_and_grad(pen, current_sp, compute_grad)

    if y is not None and w is not None and family.link.name != family.canonical_link:
        H_N, H_N_inv, log_det_H_N, _, dW_N_deta = _newton_hessian_factors(
            X, y, w, pirls, active, S_total, family
        )
    else:
        H_N = pirls["XtWX"] + S_total
        H_N_inv = pirls["H_inv"]
        log_det_H_N = float(pirls["log_det_H"])
        _, _, _, dW_N_deta = family.weights_and_derivs(
            np.zeros_like(pirls["mu"]) if y is None else y,
            pirls["mu"],
            pirls["eta"],
            np.ones_like(pirls["mu"]) if w is None else w,
            active,
        )

    if method in ("ML", "P-ML"):
        log_det_H_ld, H_tr = _ml_range_logdet_and_inv(
            H_N, pen["U_range"], need_inv=compute_grad
        )
    else:
        log_det_H_ld = log_det_H_N
        H_tr = H_N_inv if compute_grad else None

    ls1 = 0.0
    is_floored = False
    y_p: np.ndarray | None = None
    w_p: np.ndarray | None = None
    if is_pearson:
        if y is None or w is None:
            raise ValueError("P-REML/P-ML requires y and w.")
        y_p, w_p = y, w
        reml_ind = 1.0 if method == "P-REML" else 0.0
        mu_c = family.clip_mu(pirls["mu"])
        V_c = np.maximum(family.variance(mu_c), np.finfo(float).tiny)
        pearson_ss = float(np.sum(w_p[active] * (y_p[active] - mu_c[active]) ** 2 / V_c[active]))
        denom_p = max(float(n_obs - pen["M_p"]), 1.0)
        w_max = float(np.max(w_p[active])) if np.any(active) else 1.0
        phi_floor = max(1e-150, w_max / 1e150)
        raw_phi = pearson_ss / denom_p
        is_floored = raw_phi <= phi_floor
        phi = max(Dp / denom_p, phi_floor) if is_floored else raw_phi
        ls0, ls1, _ = family.ls_sat_and_derivs(y_p, w_p, scale=phi)
        score = (
            0.5 * Dp / phi
            - ls0
            + 0.5 * log_det_H_ld
            - 0.5 * log_det_S
            - 0.5 * reml_ind * pen["M_p"] * np.log(2.0 * np.pi * phi)
        )
    else:
        if phi_fixed is None:
            phi = _solve_reml_phi(Dp, y, w, n_obs, method, pen["M_p"], family, gamma=gamma)
            ls_val = family.ls_sat(y, w, scale=phi) if (y is not None and w is not None) else ls_sat
        else:
            phi = float(phi_fixed)
            ls_val = ls_sat
        score = (0.5 * Dp / phi - ls_val) / gamma + 0.5 * log_det_H_ld - 0.5 * log_det_S
        if method != "ML":
            score -= 0.5 * pen["M_p"] * (np.log(2.0 * np.pi * phi) - np.log(gamma))

    if not compute_grad:
        return float(score), None

    grad = np.zeros(len(free_indices), dtype=float)
    if not free_indices or H_tr is None:
        return float(score), grad

    # Weight-derivative term uses H_tr (H_N^{-1} for REML, range-projected inverse for ML).
    X_H_tr = X @ H_tr
    h_diag = np.sum(X_H_tr * X, axis=1)
    grad_beta_part = X.T @ (h_diag * dW_N_deta)

    grad_phi_beta: np.ndarray | None = None
    dscore_dphi_neg = 0.0
    if is_pearson and not is_floored and y_p is not None and w_p is not None:
        dscore_dphi_neg = Dp / (2.0 * phi**2) + reml_ind * pen["M_p"] / (2.0 * phi) + ls1
        resid = y_p[active] - mu_c[active]
        dmu = family.link.dmu_deta(pirls["eta"][active])
        dV = family.dvar_dmu(mu_c[active])
        dphi_deta = (
            w_p[active]
            * dmu
            * (-2.0 * resid / V_c[active] - (resid**2) * dV / (V_c[active] ** 2))
            / denom_p
        )
        grad_phi_beta = X[active].T @ dphi_deta

    pen_sqrt = pen["pen_sqrt"]
    for k_i, idx in enumerate(free_indices):
        s0, s1 = pen_bounds[idx]
        lam_j = current_sp[idx]
        if s1 <= s0 or lam_j <= 0.0:
            continue
        sub = pen_sub[idx]
        sqrt_s = pen_sqrt[idx]
        b_sub = coef[s0:s1]
        s_b = sqrt_s @ b_sub
        dDp = lam_j * float(np.sum(s_b**2))
        dlogH_direct = lam_j * float(np.sum(H_tr[s0:s1, s0:s1] * sub))
        dbeta = -(H_N_inv[:, s0:s1] @ (lam_j * (sqrt_s.T @ s_b)))
        dlogH_weight = float(grad_beta_part @ dbeta)
        dlogS = dlogS_overlap[idx] if overlapping[idx] else float(rank_S_list[idx])
        if is_pearson:
            g_val = 0.5 * dDp / phi + 0.5 * (dlogH_direct + dlogH_weight - dlogS)
            if grad_phi_beta is not None:
                g_val -= float(grad_phi_beta @ dbeta) * dscore_dphi_neg
            grad[k_i] = g_val
        else:
            grad[k_i] = 0.5 * (dDp / (phi * gamma) + dlogH_direct + dlogH_weight - dlogS)
    return float(score), grad


def _laplace_outer_inference(
    opt_x: np.ndarray | None,
    coef: np.ndarray,
    H_inv: np.ndarray,
    H_N_inv: np.ndarray,
    XtWX: np.ndarray,
    S_final: np.ndarray,
    best_sp: list[float],
    pen: dict[str, Any],
    edf1_per_coef: np.ndarray,
    _eval: Any,
    optimizer_info: dict[str, Any],
    scale_val: float = 1.0,
    *,
    phi_hat: float | None = None,
    Dp_final: float | None = None,
    y: np.ndarray | None = None,
    w: np.ndarray | None = None,
    family: Family | None = None,
    gamma: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute edf2, Vc, and outer Hessian via central FD of the Laplace gradient.

    When ``phi_hat`` is supplied (estimated scale), ``H_rho`` is differentiated at
    fixed ``phi = phi_hat`` and augmented with the analytic ``(rho, log phi)``
    cross-derivative and log-scale curvature matching ``mgcv:::gam.fit3``.
    """
    free = pen["free_indices"]
    bounds = pen["pen_bounds"]
    pen_sqrt = pen["pen_sqrt"]
    m = len(free)
    p = len(coef)

    scale_block: tuple[np.ndarray, float] | None = None
    if phi_hat is not None and Dp_final is not None and y is not None and w is not None and family is not None:
        phi_safe = max(float(phi_hat), np.finfo(float).tiny)
        _, ls1, ls2 = family.ls_sat_and_derivs(y, w, scale=phi_safe)
        b_vec = np.zeros(m, dtype=float)
        for k, idx in enumerate(free):
            s0, s1 = bounds[idx]
            sqrt_s = pen_sqrt[idx]
            if s1 > s0 and best_sp[idx] > 0.0 and sqrt_s.shape[0] > 0:
                s_b = sqrt_s @ coef[s0:s1]
                b_vec[k] = -best_sp[idx] * float(np.sum(s_b**2)) / (2.0 * phi_safe * gamma)
        c_val = float((Dp_final / (2.0 * phi_safe) - (phi_safe**2) * ls2 - phi_safe * ls1) / gamma)
        scale_block = (b_vec, c_val)

    if m == 0:
        if scale_block is not None:
            h_sc = np.array([[scale_block[1]]], dtype=float)
            if np.all(np.isfinite(h_sc)):
                optimizer_info["hess"] = h_sc
                optimizer_info["hessian_positive_definite"] = bool(scale_block[1] > 0.0)
        return None, None

    if opt_x is None:
        raise ValueError("opt_x is required when free smoothing parameters exist.")
    hess_rho = np.zeros((m, m), dtype=float)
    step = 1e-4 * np.maximum(1.0, np.abs(opt_x))
    eval_kwargs: dict[str, Any] = {"compute_grad": True}
    if phi_hat is not None:
        eval_kwargs["phi_fixed"] = float(phi_hat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(m):
            xp = opt_x.copy()
            xm = opt_x.copy()
            xp[i] += step[i]
            xm[i] -= step[i]
            gp = _eval(xp, **eval_kwargs)[1]
            gm = _eval(xm, **eval_kwargs)[1]
            hess_rho[:, i] = (gp - gm) / (2.0 * step[i])
    hess_rho = 0.5 * (hess_rho + hess_rho.T)
    if scale_block is not None:
        b_vec, c_val = scale_block
        hess = np.block([[hess_rho, b_vec[:, None]], [b_vec[None, :], np.array([[c_val]])]])
    else:
        hess = hess_rho
    if not np.all(np.isfinite(hess)):
        return None, None

    optimizer_info["hess"] = hess.copy()
    d, U = np.linalg.eigh(hess)
    optimizer_info["hessian_positive_definite"] = bool(np.all(d > 0.0))
    pos = d > 0.0
    V_rho = (U[:m, pos] / d[pos]) @ U[:m, pos].T
    W_mat = U[:m] / np.sqrt(np.where(pos, d, 0.0) + 0.1)

    J = np.zeros((p, m), dtype=float)
    for k, idx in enumerate(free):
        s0, s1 = bounds[idx]
        sqrt_s = pen_sqrt[idx]
        if s1 > s0 and sqrt_s.shape[0] > 0:
            J[:, k] = -H_N_inv[:, s0:s1] @ (
                best_sp[idx] * (sqrt_s.T @ (sqrt_s @ coef[s0:s1]))
            )

    edf2, Vc = _assemble_vc_and_edf2(
        XtWX, S_final, J, V_rho, W_mat, best_sp, pen, scale_val * H_inv, scale_val
    )
    if not np.all(np.isfinite(Vc)):
        return None, None
    if not np.all(np.isfinite(edf2)):
        return None, Vc
    if edf2.sum() > edf1_per_coef.sum():
        edf2 = edf1_per_coef
    return edf2, Vc


def _eval_wood_family_criterion(
    rho_vec: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    off: np.ndarray,
    n_obs: int,
    method: str,
    gamma: float,
    pen: dict[str, Any],
    family: Family,
    *,
    compute_details: bool = False,
    compute_grad: bool = False,
    ls_sat: float | None = None,
    phi_fixed: float | None = None,
    n_gcv: int | None = None,
) -> Any:
    """Evaluate non-Gaussian Wood smoothing criterion at log smoothing parameters ``rho_vec``.

    Follows the ``_eval`` callback protocol expected by ``_optimize_wood_rho``.
    """
    del compute_details
    p = X.shape[1]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    current_sp = list(pen["sp_vals"])
    for i, idx in enumerate(free_indices):
        current_sp[idx] = float(np.exp(rho_vec[i]))

    S_total = _assemble_penalty(pen_bounds, pen_sub, current_sp, p)
    pirls = _pirls_wood(X, y, w, off, S_total, family, pen=pen, sp_vals=current_sp)
    active = w > 0.0
    if phi_fixed is None and family.known_scale:
        phi_eff: float | None = float(family.default_scale)
    else:
        phi_eff = phi_fixed

    if method in ("GCV", "GCV.CP", "UBRE"):
        n_crit = (n_obs if n_gcv is None else n_gcv) if phi_eff is None else n_obs
        score, grad = _gcv_ubre_family_score_and_grad(
            X,
            y,
            w,
            pirls,
            active,
            n_crit,
            gamma,
            current_sp,
            S_total,
            pen,
            family,
            compute_grad,
            phi_fixed=phi_eff,
        )
    elif method in ("REML", "ML", "P-REML", "P-ML"):
        ls_val = (
            family.ls_sat(y, w, scale=phi_eff)
            if (ls_sat is None and phi_eff is not None)
            else (0.0 if ls_sat is None else ls_sat)
        )
        score, grad = _laplace_reml_score_and_grad(
            X,
            pirls,
            active,
            method,
            current_sp,
            S_total,
            pen,
            family,
            compute_grad,
            ls_sat=ls_val,
            y=y,
            w=w,
            n_obs=n_obs,
            phi_fixed=phi_eff,
            gamma=gamma,
        )
    else:
        raise NotImplementedError(
            f"Free smoothing parameter estimation for non-Gaussian Wood GAMs "
            f"with method='{method}' is not implemented."
        )

    if compute_grad:
        return score, grad
    if phi_eff is None:
        denom_phi = max(float(n_obs) - float(pirls["edf"]), 1.0)
        scale_ret = float(pirls["deviance"]) / denom_phi
    else:
        scale_ret = float(phi_eff)
    return (
        score,
        pirls["coef"],
        pirls["H_inv"],
        float(pirls["deviance"]),
        scale_ret,
        float(pirls["edf"]),
    )


def _resolve_family_sp(
    X: np.ndarray,
    y_arr: np.ndarray,
    w: np.ndarray,
    active: np.ndarray,
    p: int,
    n_obs: int,
    method: str,
    scale_estimated: bool,
    pen: dict[str, Any],
    sp_opt: list[float] | None,
    family: Family,
    _eval: Any,
) -> tuple[list[float], np.ndarray | None, dict[str, Any] | None, str, bool]:
    """Resolve non-Gaussian smoothing parameters via fixed values, supplied sp_opt, or optimization."""
    free_indices = pen["free_indices"]
    if len(free_indices) == 0:
        return list(pen["sp_vals"]), None, None, "fixed smoothing parameters", False
    valid_sp = _valid_sp_opt(sp_opt, pen["n_pens"], free_indices)
    if valid_sp is not None:
        best_sp = list(pen["sp_vals"])
        for idx in free_indices:
            best_sp[idx] = float(valid_sp[idx])
        opt_x = np.log(np.array([best_sp[idx] for idx in free_indices], dtype=float))
        return best_sp, opt_x, None, "smoothing parameters supplied", False
    if method not in ("GCV", "GCV.CP", "UBRE", "REML", "ML", "P-REML", "P-ML"):
        raise NotImplementedError(
            "Free smoothing parameter estimation for non-Gaussian Wood GAMs "
            f"with method='{method}' is not implemented."
        )
    mu_init = family.init_mu(y_arr, w)
    eta_init = family.link.clip_eta(family.link.link(mu_init))
    W_init, _ = family.fisher_score_weights(y_arr, mu_init, eta_init, w, active)
    XtWX_init = X.T @ (W_init[:, None] * X)
    y_energy = (
        float(np.sum(w[active] * y_arr[active] ** 2))
        if scale_estimated and n_obs > 0
        else 1.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        (
            opt_x, _, _, _, _, _, _, best_sp, opt_updates, warn_outward,
        ) = _optimize_wood_rho(
            XtWX_init, pen, free_indices, p, method, _eval, y_energy=y_energy
        )
    return best_sp, opt_x, opt_updates, str(opt_updates["message"]), warn_outward


def _estimate_family_scale(
    y_arr: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    active: np.ndarray,
    n: int,
    total_edf: float,
    family: Family,
) -> tuple[float, float]:
    """Estimate dispersion parameter matching mgcv 1.9.4 default scale.est='fletcher'."""
    mu_all = family.clip_mu(mu)
    V_all = np.maximum(family.variance(mu_all), np.finfo(float).tiny)
    pearson_ss = float(np.sum(w[active] * (y_arr[active] - mu[active]) ** 2 / V_all[active]))
    denom_phi = float(n) - total_edf
    if denom_phi <= 1e-5 * max(1.0, float(n)):
        return float("nan"), pearson_ss
    scale_val = pearson_ss / denom_phi
    # Match mgcv 1.9.4 default scale.est="fletcher" (uses mean over all rows).
    s_bar = max(
        -0.9,
        float(np.mean(family.dvar_dmu(mu_all) * (y_arr - mu) / V_all)),
    )
    if np.isfinite(s_bar):
        scale_val = scale_val / (1.0 + s_bar)
    return scale_val, pearson_ss


def fit_wood_family_engine(
    X: np.ndarray,
    y: np.ndarray,
    S_list: list[np.ndarray],
    sp_fixed: list[float | None] | None = None,
    method: str = "REML",
    gamma: float = 1.0,
    coef_slices: list[tuple[int, int]] | None = None,
    weights: np.ndarray | None = None,
    compute_inference: bool = True,
    sp_opt: list[float] | None = None,
    offset: np.ndarray | None = None,
    scale: float | None = None,
    _qr_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
    *,
    family: Family,
    fit_intercept: bool | None = None,
    trials: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit a non-Gaussian GAM using Wood (2011) PIRLS (fixed smoothing parameters).

    Returns the same statistics dictionary schema as ``fit_wood_engine`` with
    raw prior weights (``w_scale = 1.0``), known scale ``1.0``, and unscaled
    ``Vp = H^{-1}`` and ``Ve = H^{-1} (X' W X) H^{-1}``.
    """
    del _qr_cache  # Non-Gaussian PIRLS updates working weights every iteration.
    n, p = X.shape
    method = _normalize_wood_method(method)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive.")
    _validate_scale(scale)
    if scale is not None and family.known_scale and scale != family.default_scale:
        raise ValueError("scale cannot be overridden for known-scale families")

    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    y_arr = family.validate_y(y, w)
    off_valid = _validate_offset_vec(offset, n)
    off = np.zeros(n, dtype=float) if off_valid is None else off_valid

    active = w > 0.0
    n_obs = int(np.sum(active))
    log_w_sum = float(np.sum(np.log(w[active]))) if weights is not None else 0.0
    scale_estimated = (not family.known_scale) and (scale is None)
    if not scale_estimated and method in ("P-REML", "P-ML"):
        # Match mgcv:::estimate.gam: known scale converts P-REML/P-ML to REML/ML.
        method = "REML" if method == "P-REML" else "ML"
    phi_fixed: float | None = (
        None
        if scale_estimated
        else float(scale if scale is not None else family.default_scale)
    )
    ls_sat: float | None = (
        family.ls_sat(y_arr, w, scale=phi_fixed, trials=trials)
        if phi_fixed is not None
        else None
    )

    pen = _setup_penalties(S_list, sp_fixed, p)
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    def _eval(
        rho_vec: np.ndarray,
        *,
        compute_details: bool = False,
        compute_grad: bool = False,
        phi_fixed_override: float | None = None,
    ) -> Any:
        return _eval_wood_family_criterion(
            rho_vec,
            X,
            y_arr,
            w,
            off,
            n_obs,
            method,
            gamma,
            pen,
            family,
            compute_details=compute_details,
            compute_grad=compute_grad,
            ls_sat=ls_sat if phi_fixed_override is None else None,
            phi_fixed=phi_fixed if phi_fixed_override is None else phi_fixed_override,
            n_gcv=n,
        )

    best_sp, opt_x, opt_updates, opt_message, warn_outward = _resolve_family_sp(
        X, y_arr, w, active, p, n_obs, method, scale_estimated, pen, sp_opt, family, _eval
    )
    if warn_outward:
        warnings.warn(
            "Smoothing parameter optimization stopped at a bound with an "
            "outward gradient.",
            RuntimeWarning,
            stacklevel=2,
        )

    S_final = _assemble_penalty(pen_bounds, pen_sub, best_sp, p)
    S_unit = _build_unit_penalty(pen_bounds, pen_sub, best_sp, p)

    pirls = _pirls_wood(X, y_arr, w, off, S_final, family, pen=pen, sp_vals=best_sp)
    coef = pirls["coef"]
    H_inv = pirls["H_inv"]
    W = pirls["W"]
    XtWX = pirls["XtWX"]
    mu = pirls["mu"]
    deviance = float(pirls["deviance"])

    H_inv_XtWX = H_inv @ XtWX
    Ve_unscaled = H_inv_XtWX @ H_inv
    edf_per_coef = np.diag(H_inv_XtWX)
    total_edf = float(np.sum(edf_per_coef))
    edf1_per_coef = 2.0 * edf_per_coef - np.einsum("ij,ji->i", H_inv_XtWX, H_inv_XtWX)

    if phi_fixed is None:
        scale_val, pearson_ss = _estimate_family_scale(
            y_arr, mu, w, active, n, total_edf, family
        )
    else:
        scale_val = float(phi_fixed)
        pearson_ss = 0.0

    Vp = scale_val * H_inv
    Ve = scale_val * Ve_unscaled
    se = np.sqrt(np.maximum(np.diag(Vp), 0.0))

    if n_obs > 0 and p > 0:
        w_sqrt = np.sqrt(W[active])
        R, _, _ = _qr_compress(X[active] * w_sqrt[:, None], np.zeros(n_obs, dtype=float))
    else:
        R = np.zeros((0, p), dtype=float)

    optimizer_info = _default_optimizer_info(
        opt_message, success=bool(pirls["converged"]), nit=int(pirls["n_iter"])
    )
    if opt_updates is not None:
        optimizer_info.update(opt_updates)
        optimizer_info["success"] = bool(opt_updates["success"]) and bool(pirls["converged"])
    constant_response, zero_scale, is_saturated, zero_scale_floor = _assess_fit_degeneracy(
        y_arr, weights, n, n_obs, deviance, total_edf,
        None if scale_estimated else float(scale_val),
        R, XtWX + S_final, p, compute_inference, optimizer_info,
    )
    if is_saturated and scale_estimated:
        scale_val = float("nan")
        Vp = np.full_like(Vp, np.nan)
        Ve = np.full_like(Ve, np.nan)
        se = np.full_like(se, np.nan)

    Dp_final = deviance + _penalty_energy(coef, pen, best_sp)
    reml_scale: float | None = None
    if scale_estimated and not is_saturated:
        if method in ("REML", "ML"):
            reml_scale = _solve_reml_phi(
                Dp_final, y_arr, w, n_obs, method, pen["M_p"], family, gamma=gamma
            )
        elif method in ("P-REML", "P-ML"):
            w_max = float(np.max(w[active])) if np.any(active) else 1.0
            phi_floor = max(1e-150, w_max / 1e150)
            denom_p = max(float(n_obs - pen["M_p"]), 1.0)
            raw_p = pearson_ss / denom_p
            reml_scale = max(Dp_final / denom_p, phi_floor) if raw_p <= phi_floor else raw_p

    edf2_per_coef: np.ndarray | None = None
    vc_cov: np.ndarray | None = None
    run_outer_inf = (
        compute_inference
        and not constant_response
        and (opt_x is not None or (method in ("REML", "ML") and not free_indices))
        and np.isfinite(scale_val)
        and scale_val > 0.0
        and not zero_scale
        and (
            (method in ("REML", "ML") and (free_indices or reml_scale is not None))
            or (method in ("P-REML", "P-ML") and bool(free_indices))
        )
    )
    if run_outer_inf:
        try:
            _, H_N_inv_final, _, _, _ = _newton_hessian_factors(
                X, y_arr, w, pirls, active, S_final, family
            )

            def _eval_fixed_phi(
                rho_v: np.ndarray, *, compute_grad: bool = False, phi_fixed: float | None = None
            ) -> Any:
                return _eval(rho_v, compute_grad=compute_grad, phi_fixed_override=phi_fixed)

            is_p_meth = method in ("P-REML", "P-ML")
            edf2_per_coef, vc_cov = _laplace_outer_inference(
                opt_x,
                coef,
                H_inv,
                H_N_inv_final,
                XtWX,
                S_final,
                best_sp,
                pen,
                edf1_per_coef,
                _eval_fixed_phi,
                optimizer_info,
                scale_val=float(scale_val),
                phi_hat=None if is_p_meth else reml_scale,
                Dp_final=(Dp_final if (not is_p_meth and reml_scale is not None) else None),
                y=y_arr,
                w=w,
                family=family,
                gamma=gamma,
            )
        except (linalg.LinAlgError, ValueError):
            edf2_per_coef = None
            vc_cov = None

    if compute_inference and coef_slices is not None:
        if constant_response:
            edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = (
                _degenerate_term_tests(edf_per_coef, coef_slices, nan_stats=False)
            )
        elif is_saturated and scale_estimated:
            edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = (
                _degenerate_term_tests(edf_per_coef, coef_slices, nan_stats=True)
            )
        else:
            df2_test = max(float(n_obs) - total_edf, 1.0) if scale_estimated else -1.0
            edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = (
                _compute_term_tests(
                    coef, R, S_final, Vp, float(scale_val), coef_slices, pen_bounds,
                    edf_per_coef, edf1_per_coef, df2_test, S_unit=S_unit,
                )
            )
    else:
        edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = [], [], [], []

    has_intercept = (
        bool(fit_intercept)
        if fit_intercept is not None
        else bool(p > 0 and np.all(X[:, -1] == 1.0))
    )
    # Match mgcv 1.9.4 null.deviance: with an intercept it fits glm(y ~ 1 + offset);
    # without an intercept mgcv fits the unweighted/weighted mean ignoring offset.
    null_deviance = family.null_deviance(y_arr, w, off if has_intercept else None, True)
    dev_explained = (
        float(1.0 - deviance / null_deviance) if null_deviance > 0.0 else float("nan")
    )
    if scale_estimated:
        reported_method = "GCV" if method == "GCV.CP" else method
        denom_gcv = float(n) - gamma * total_edf
        crit_val = (
            float(n * deviance / denom_gcv**2)
            if n > 0 and denom_gcv > 0.0
            else float("nan")
        )
    else:
        reported_method = "UBRE" if method == "GCV.CP" else method
        crit_val = (
            float(deviance / n_obs - scale_val + 2.0 * gamma * total_edf * scale_val / n_obs)
            if n_obs > 0
            else float("nan")
        )
    if method in ("REML", "ML", "P-REML", "P-ML"):
        score_out, _ = _laplace_reml_score_and_grad(
            X,
            pirls,
            active,
            method,
            best_sp,
            S_final,
            pen,
            family,
            compute_grad=False,
            ls_sat=0.0 if ls_sat is None else ls_sat,
            y=y_arr,
            w=w,
            n_obs=n_obs,
            phi_fixed=phi_fixed,
            gamma=gamma,
        )
    else:
        score_out = crit_val

    out: dict[str, Any] = {
        "coef": coef,
        "sp": list(best_sp),
        "full_sp": list(best_sp),
        "free_sp": [best_sp[idx] for idx in free_indices],
        "scale": float(scale_val),
        "reml_scale": reml_scale,
        "Vp": Vp,
        "Ve": Ve,
        "Vc": vc_cov,
        "Vp_unscaled": H_inv,
        "Ve_unscaled": Ve_unscaled,
        "se": se,
        "edof": total_edf,
        "edof1": float(np.sum(edf1_per_coef)),
        "edof_per_coef": edf_per_coef,
        "edf_per_term": edf_per_term,
        "f_stat_per_term": f_stat_per_term,
        "ref_df_per_term": ref_df_per_term,
        "edof_aic": float(
            np.sum(edf2_per_coef if edf2_per_coef is not None else edf_per_coef)
        ),
        "p_values_per_term": p_values_per_term,
        "rss": deviance,
        "deviance": deviance,
        "null_deviance": null_deviance,
        "deviance_explained": dev_explained,
        "r_sq_adj": float("nan"),
        "GCV": crit_val,
        "score": score_out,
        "method": reported_method,
        "scale_estimated": scale_estimated,
        "log_weights_sum": log_w_sum,
        "n_samples": n,
        "zero_scale": zero_scale,
        "zero_scale_floor": zero_scale_floor,
        "constant_response": constant_response,
        "saturated": is_saturated,
        "working_weights": W,
        "R": R,
        "_S_final": S_final,
        "_S_unit": S_unit,
        "_pen_bounds": pen_bounds,
        "_edof1_per_coef": edf1_per_coef,
        "optimizer": optimizer_info,
    }
    if not scale_estimated:
        out["UBRE"] = crit_val
    return out
