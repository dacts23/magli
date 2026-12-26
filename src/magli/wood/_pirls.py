"""Non-Gaussian PIRLS engine for the Wood (2011) GAM backend."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy import linalg

from .._families import Family
from .._linalg import _qr_compress
from .._validation import _normalize_wood_method, _validate_scale
from ._criteria import (
    _ml_range_logdet_and_inv,
    _overlap_log_det_and_grad,
    _setup_penalties,
    _solve_penalized_system,
)
from ._inference import _assess_fit_degeneracy, _compute_term_tests
from ._optimizer import _optimize_wood_rho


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
        eta_new = np.clip(X @ beta + off, -50.0, 50.0)
        mu_new = family.clip_mu(family.link.link_inv(eta_new))
        dev_new = family.deviance(y_arr, mu_new, w_arr)
        pen_e = (
            _penalty_energy(beta, pen, sp_vals)
            if (pen is not None and sp_vals is not None)
            else float(beta @ S_total @ beta)
        )
        obj_new = 0.5 * dev_new + 0.5 * pen_e
        return eta_new, mu_new, dev_new, obj_new

    def _factor_at(
        cur_eta: np.ndarray, cur_mu: np.ndarray, cur_coef: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        dmu = family.link.dmu_deta(cur_eta)
        var = family.variance(cur_mu)
        W_cur = np.zeros_like(cur_mu)
        np.divide(w_arr * dmu**2, var, out=W_cur, where=var > 0.0)
        W_cur = np.where(active, np.maximum(W_cur, eps), 0.0)
        # Avoid dividing (y - mu) by tiny dmu when |eta| approaches the cap.
        score = np.zeros_like(cur_mu)
        np.divide(w_arr * dmu * (y_arr - cur_mu), var, out=score, where=var > 0.0)
        score = np.where(active, score, 0.0)
        XtWX_cur = X.T @ (W_cur[:, None] * X)
        # Use unclipped X @ cur_coef so Newton step matches the penalized gradient past |eta|=50.
        Xty_cur = XtWX_cur @ cur_coef + X.T @ score
        coef_cur, log_det_H_cur, _, _, H_inv_cur = _solve_penalized_system(
            XtWX_cur + S_total, Xty_cur, eye_p, need_inv=True
        )
        assert H_inv_cur is not None
        return W_cur, XtWX_cur, H_inv_cur, log_det_H_cur, coef_cur

    mu_init = family.init_mu(y_arr, w_arr)
    eta_init = np.clip(family.link.link(mu_init), -50.0, 50.0)
    if np.any(active) and p > 0:
        coef = np.linalg.lstsq(X[active], (eta_init - off)[active], rcond=None)[0]
    else:
        coef = np.zeros(p, dtype=float)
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


def _dW_deta_canonical(
    W: np.ndarray,
    mu: np.ndarray,
    eta: np.ndarray,
    active: np.ndarray,
    family: Family,
) -> np.ndarray:
    """Derivative ``dW/deta`` of working weights for canonical-link families."""
    if family.name == "binomial":
        eps = np.finfo(float).eps
        # For logit: W = w * mu * (1 - mu), so dW/deta = W * (1 - 2 * mu) off the cap/floor.
        return np.where(
            active & (W > eps) & (np.abs(eta) < 50.0), W * (1.0 - 2.0 * mu), 0.0
        )
    raise NotImplementedError(
        f"Working-weight derivative dW/deta is not implemented for family '{family.name}'."
    )


def _ubre_score_and_grad(
    X: np.ndarray,
    pirls: dict[str, Any],
    active: np.ndarray,
    n_obs: int,
    gamma: float,
    current_sp: list[float],
    S_total: np.ndarray,
    pen: dict[str, Any],
    family: Family,
    compute_grad: bool,
) -> tuple[float, np.ndarray | None]:
    """Compute UBRE score and optional analytic gradient w.r.t. log smoothing parameters."""
    free_indices = pen["free_indices"]
    deviance = float(pirls["deviance"])
    edf = float(pirls["edf"])
    if n_obs <= 0:
        return float("nan"), (np.zeros(len(free_indices), dtype=float) if compute_grad else None)

    score = float(deviance / n_obs - 1.0 + 2.0 * gamma * edf / n_obs)
    if not compute_grad:
        return score, None

    grad = np.zeros(len(free_indices), dtype=float)
    if not free_indices:
        return score, grad

    coef = pirls["coef"]
    H_inv = pirls["H_inv"]
    XtWX = pirls["XtWX"]
    W = pirls["W"]
    mu = pirls["mu"]
    eta = pirls["eta"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    H_XtWX_H = (H_inv @ XtWX) @ H_inv
    # Use H_inv @ S_total @ H_inv to avoid cancellation when S_total is small.
    X_H_inv = X @ H_inv
    m_diag = np.sum((X_H_inv @ S_total) * X_H_inv, axis=1)
    dW_deta = _dW_deta_canonical(W, mu, eta, active, family)
    # Envelope identity for canonical link: d(deviance)/dbeta = -2 * S_total @ beta.
    grad_beta_part = -2.0 * (S_total @ coef) + 2.0 * gamma * (X.T @ (dW_deta * m_diag))

    for k_i, idx in enumerate(free_indices):
        s0, s1 = pen_bounds[idx]
        lam_j = current_sp[idx]
        if s1 <= s0 or lam_j <= 0.0:
            continue
        sub = pen_sub[idx]
        dbeta = -(H_inv[:, s0:s1] @ (lam_j * (sub @ coef[s0:s1])))
        direct_dedf = -lam_j * float(np.sum(H_XtWX_H[s0:s1, s0:s1] * sub))
        grad[k_i] = (float(grad_beta_part @ dbeta) + 2.0 * gamma * direct_dedf) / n_obs
    return score, grad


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
) -> tuple[float, np.ndarray | None]:
    """Compute Wood (2011) Laplace REML/ML score and optional analytic gradient w.r.t. rho."""
    n_pens = pen["n_pens"]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    rank_S_list = pen["rank_S_list"]
    log_det_const = pen["log_det_const"]
    pen_active = pen["active"]
    overlapping = pen["overlapping"]
    overlap_groups = pen["overlap_groups"]

    coef = pirls["coef"]
    H_inv = pirls["H_inv"]
    XtWX = pirls["XtWX"]
    Dp = float(pirls["deviance"]) + _penalty_energy(coef, pen, current_sp)

    log_det_S = sum(
        rank_S_list[i] * np.log(current_sp[i]) + log_det_const[i]
        for i in range(n_pens)
        if pen_active[i] and not overlapping[i]
    )
    dlogS_overlap: dict[int, float] = {}
    for grp, r_dim, proj_subs in overlap_groups:
        ld_grp, dlogS_grp, _ = _overlap_log_det_and_grad(
            grp, r_dim, proj_subs, current_sp, compute_grad
        )
        log_det_S += ld_grp
        dlogS_overlap.update(dlogS_grp)

    if method == "ML":
        log_det_H_ld, H_tr = _ml_range_logdet_and_inv(
            XtWX + S_total, pen["U_range"], need_inv=compute_grad
        )
    else:
        log_det_H_ld = float(pirls["log_det_H"])
        H_tr = H_inv if compute_grad else None

    score = 0.5 * Dp + 0.5 * log_det_H_ld - 0.5 * log_det_S
    if method != "ML":
        score -= 0.5 * pen["M_p"] * np.log(2.0 * np.pi)

    if not compute_grad:
        return float(score), None

    grad = np.zeros(len(free_indices), dtype=float)
    if not free_indices or H_tr is None:
        return float(score), grad

    # Weight-derivative term uses H_tr (H^{-1} for REML, range-projected inverse for ML).
    X_H_tr = X @ H_tr
    h_diag = np.sum(X_H_tr * X, axis=1)
    dW_deta = _dW_deta_canonical(pirls["W"], pirls["mu"], pirls["eta"], active, family)
    grad_beta_part = X.T @ (h_diag * dW_deta)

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
        dbeta = -(H_inv[:, s0:s1] @ (lam_j * (sqrt_s.T @ s_b)))
        dlogH_weight = float(grad_beta_part @ dbeta)
        dlogS = dlogS_overlap[idx] if overlapping[idx] else float(rank_S_list[idx])
        grad[k_i] = 0.5 * (dDp + dlogH_direct + dlogH_weight - dlogS)
    return float(score), grad


def _laplace_outer_inference(
    opt_x: np.ndarray,
    coef: np.ndarray,
    H_inv: np.ndarray,
    XtWX: np.ndarray,
    S_final: np.ndarray,
    best_sp: list[float],
    pen: dict[str, Any],
    edf1_per_coef: np.ndarray,
    _eval: Any,
    optimizer_info: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute edf2, Vc, and outer Hessian via central FD of the Laplace gradient.

    Duplicates the Vc = Vp + J V_rho J' + Vb.corr assembly from
    ``wood._inference._edf2_per_coef`` with known scale = 1.0 to keep the
    Gaussian inference module untouched.
    """
    free = pen["free_indices"]
    bounds = pen["pen_bounds"]
    subs = pen["pen_sub"]
    m = len(free)
    p = len(coef)
    if m == 0:
        return None, None

    hess = np.zeros((m, m), dtype=float)
    step = 1e-4 * np.maximum(1.0, np.abs(opt_x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(m):
            xp = opt_x.copy()
            xm = opt_x.copy()
            xp[i] += step[i]
            xm[i] -= step[i]
            gp = _eval(xp, compute_grad=True)[1]
            gm = _eval(xm, compute_grad=True)[1]
            hess[:, i] = (gp - gm) / (2.0 * step[i])
    hess = 0.5 * (hess + hess.T)
    if not np.all(np.isfinite(hess)):
        return None, None

    optimizer_info["hess"] = hess.copy()
    d, U = np.linalg.eigh(hess)
    optimizer_info["hessian_positive_definite"] = bool(np.all(d > 0.0))
    pos = d > 0.0
    V_rho = (U[:, pos] / d[pos]) @ U[:, pos].T
    W_mat = U / np.sqrt(np.where(pos, d, 0.0) + 0.1)

    J = np.zeros((p, m), dtype=float)
    for k, idx in enumerate(free):
        s0, s1 = bounds[idx]
        if s1 > s0:
            J[:, k] = -H_inv[:, s0:s1] @ (best_sp[idx] * (subs[idx] @ coef[s0:s1]))

    is_pen = np.zeros(p, dtype=bool)
    for act, (s0, s1) in zip(pen["active"], bounds):
        if act and s1 > s0:
            is_pen[s0:s1] = True
    # Match mgcv:::Vb.corr's [parametric, smooths] column order for Cholesky differentiation.
    perm = np.concatenate([np.flatnonzero(~is_pen), np.flatnonzero(is_pen)])
    inv_perm = np.argsort(perm)

    H_c = (XtWX + S_final)[np.ix_(perm, perm)]
    try:
        Rc = np.linalg.cholesky(H_c).T
    except np.linalg.LinAlgError:
        max_d = float(np.max(np.diag(H_c))) if p > 0 else 0.0
        jitter = (max_d * 1e-12) if max_d > 0.0 else 1e-12
        Rc = np.linalg.cholesky(H_c + jitter * np.eye(p)).T
    Ri = linalg.solve_triangular(Rc, np.eye(p), check_finite=False)
    dRi = []
    for idx in free:
        s0, s1 = bounds[idx]
        if s1 > s0:
            Ri_sub = Ri[inv_perm[s0:s1], :]
            A = Ri_sub.T @ (best_sp[idx] * subs[idx]) @ Ri_sub
            dRc = (np.triu(A) - 0.5 * np.diag(np.diag(A))) @ Rc
            dRi.append(-Ri @ dRc @ Ri)
        else:
            dRi.append(np.zeros((p, p), dtype=float))
    Vb_corr = np.zeros((p, p), dtype=float)
    for col in range(W_mat.shape[1]):
        a = W_mat[0, col] * dRi[0]
        for w_k, d_mat in zip(W_mat[1:, col], dRi[1:]):
            a += w_k * d_mat
        Vb_corr += a @ a.T
    Vb_corr = Vb_corr[np.ix_(inv_perm, inv_perm)]
    Vc = H_inv + J @ V_rho @ J.T + Vb_corr
    if not np.all(np.isfinite(Vc)):
        return None, None
    edf2 = np.einsum("ij,ji->i", Vc, XtWX)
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

    if method in ("GCV", "GCV.CP", "UBRE"):
        score, grad = _ubre_score_and_grad(
            X, pirls, active, n_obs, gamma, current_sp, S_total, pen, family, compute_grad
        )
    elif method in ("REML", "ML"):
        score, grad = _laplace_reml_score_and_grad(
            X, pirls, active, method, current_sp, S_total, pen, family, compute_grad
        )
    else:
        raise NotImplementedError(
            f"Free smoothing parameter estimation for non-Gaussian Wood GAMs "
            f"with method='{method}' is not implemented."
        )

    if compute_grad:
        return score, grad
    return (
        score,
        pirls["coef"],
        pirls["H_inv"],
        float(pirls["deviance"]),
        float(family.default_scale),
        float(pirls["edf"]),
    )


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
    if offset is not None:
        off = np.asarray(offset, dtype=float).ravel()
        if len(off) != n:
            raise ValueError(f"offset length ({len(off)}) must match n_samples ({n}).")
        if not np.all(np.isfinite(off)):
            raise ValueError("offset must be finite.")
    else:
        off = np.zeros(n, dtype=float)

    active = w > 0.0
    n_obs = int(np.sum(active))
    log_w_sum = float(np.sum(np.log(w[active]))) if weights is not None else 0.0

    pen = _setup_penalties(S_list, sp_fixed, p)
    n_pens = pen["n_pens"]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    def _eval(
        rho_vec: np.ndarray,
        *,
        compute_details: bool = False,
        compute_grad: bool = False,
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
        )

    opt_x: np.ndarray | None = None
    opt_updates: dict[str, Any] | None = None
    if len(free_indices) > 0:
        if (
            sp_opt is not None
            and len(sp_opt) == n_pens
            and all(
                sp_opt[idx] is not None and np.isfinite(sp_opt[idx]) and sp_opt[idx] > 0.0
                for idx in free_indices
            )
        ):
            best_sp = list(pen["sp_vals"])
            for idx in free_indices:
                best_sp[idx] = float(sp_opt[idx])
            opt_x = np.log(np.array([best_sp[idx] for idx in free_indices], dtype=float))
            opt_message = "smoothing parameters supplied"
        elif method in ("GCV", "GCV.CP", "UBRE", "REML", "ML"):
            mu_init = family.init_mu(y_arr, w)
            eta_init = np.clip(family.link.link(mu_init), -50.0, 50.0)
            dmu_init = family.link.dmu_deta(eta_init)
            var_init = family.variance(mu_init)
            W_init = np.zeros_like(mu_init)
            np.divide(w * dmu_init**2, var_init, out=W_init, where=var_init > 0.0)
            W_init = np.where(active, np.maximum(W_init, np.finfo(float).eps), 0.0)
            XtWX_init = X.T @ (W_init[:, None] * X)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                (
                    opt_x, _, _, _, _, _, _, best_sp, opt_updates, warn_outward,
                ) = _optimize_wood_rho(
                    XtWX_init, pen, free_indices, p, method, _eval, y_energy=1.0
                )
            opt_message = str(opt_updates["message"])
            if warn_outward:
                warnings.warn(
                    "Smoothing parameter optimization stopped at a bound with an "
                    "outward gradient.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            raise NotImplementedError(
                "Free smoothing parameter estimation for non-Gaussian Wood GAMs "
                f"with method='{method}' is not implemented."
            )
    else:
        best_sp = list(pen["sp_vals"])
        opt_message = "fixed smoothing parameters"

    S_final = _assemble_penalty(pen_bounds, pen_sub, best_sp, p)
    S_unit = np.zeros((p, p), dtype=float)
    for (s0, s1), sub, l_val in zip(pen_bounds, pen_sub, best_sp):
        if s1 > s0 and l_val > 0.0:
            s_norm = float(np.max(np.abs(sub)))
            if s_norm > 0.0:
                S_unit[s0:s1, s0:s1] += sub / s_norm

    pirls = _pirls_wood(X, y_arr, w, off, S_final, family, pen=pen, sp_vals=best_sp)
    coef = pirls["coef"]
    H_inv = pirls["H_inv"]
    W = pirls["W"]
    XtWX = pirls["XtWX"]
    deviance = float(pirls["deviance"])

    Vp = H_inv
    H_inv_XtWX = H_inv @ XtWX
    Ve = H_inv_XtWX @ H_inv
    se = np.sqrt(np.maximum(np.diag(Vp), 0.0))
    edf_per_coef = np.diag(H_inv_XtWX)
    total_edf = float(np.sum(edf_per_coef))
    edf1_per_coef = 2.0 * edf_per_coef - np.einsum("ij,ji->i", H_inv_XtWX, H_inv_XtWX)

    if n_obs > 0 and p > 0:
        w_sqrt = np.sqrt(W[active])
        R, _, _ = _qr_compress(X[active] * w_sqrt[:, None], np.zeros(n_obs, dtype=float))
    else:
        R = np.zeros((0, p), dtype=float)

    optimizer_info: dict[str, Any] = {
        "success": bool(pirls["converged"]),
        "nit": int(pirls["n_iter"]),
        "nfev": 0,
        "grad_norm": 0.0,
        "hessian_positive_definite": None,
        "at_lower_bound": False,
        "at_upper_bound": False,
        "n_starts": 0,
        "message": opt_message,
        "grad": None,
        "hess": None,
    }
    if opt_updates is not None:
        optimizer_info.update(opt_updates)
        optimizer_info["success"] = bool(opt_updates["success"]) and bool(pirls["converged"])
    constant_response, zero_scale, is_saturated, zero_scale_floor = _assess_fit_degeneracy(
        y_arr, weights, n, n_obs, deviance, total_edf,
        family.default_scale, R, XtWX + S_final, p, compute_inference, optimizer_info,
    )

    edf2_per_coef: np.ndarray | None = None
    vc_cov: np.ndarray | None = None
    if (
        compute_inference
        and method in ("REML", "ML")
        and free_indices
        and not constant_response
        and opt_x is not None
    ):
        try:
            edf2_per_coef, vc_cov = _laplace_outer_inference(
                opt_x, coef, H_inv, XtWX, S_final, best_sp, pen, edf1_per_coef,
                _eval, optimizer_info,
            )
        except (linalg.LinAlgError, ValueError):
            edf2_per_coef = None
            vc_cov = None

    if compute_inference and coef_slices is not None:
        if constant_response:
            edf_per_term = [float(np.sum(edf_per_coef[s0:s1])) for s0, s1 in coef_slices]
            f_stat_per_term = [0.0] * len(coef_slices)
            p_values_per_term = [1.0] * len(coef_slices)
            ref_df_per_term = [0.0] * len(coef_slices)
        else:
            edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = (
                _compute_term_tests(
                    coef, R, S_final, Vp, family.default_scale, coef_slices, pen_bounds,
                    edf_per_coef, edf1_per_coef, -1.0, S_unit=S_unit,
                )
            )
    else:
        edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = [], [], [], []

    has_intercept = bool(p > 0 and np.all(X[:, -1] == 1.0))
    null_deviance = family.null_deviance(y_arr, w, off, has_intercept)
    dev_explained = (
        float(1.0 - deviance / null_deviance) if null_deviance > 0.0 else float("nan")
    )
    reported_method = "UBRE" if method == "GCV.CP" else method
    ubre = (
        float(deviance / n_obs - 1.0 + 2.0 * gamma * total_edf / n_obs)
        if n_obs > 0
        else float("nan")
    )
    if method in ("REML", "ML"):
        score_out, _ = _laplace_reml_score_and_grad(
            X, pirls, active, method, best_sp, S_final, pen, family, compute_grad=False
        )
    else:
        score_out = ubre

    return {
        "coef": coef,
        "sp": list(best_sp),
        "full_sp": list(best_sp),
        "free_sp": [best_sp[idx] for idx in free_indices],
        "scale": float(family.default_scale),
        "Vp": Vp,
        "Ve": Ve,
        "Vc": vc_cov,
        "Vp_unscaled": Vp,
        "Ve_unscaled": Ve,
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
        "GCV": ubre,
        "UBRE": ubre,
        "score": score_out,
        "method": reported_method,
        "scale_estimated": False,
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
