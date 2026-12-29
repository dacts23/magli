"""Smoothing-parameter optimization and fit engine for the Wood (2011) GAM backend."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import optimize

from .._linalg import _fit_summary_stats, _gcv_score, _qr_compress
from .._validation import _normalize_wood_method, _validate_scale
from ._criteria import (
    _assemble_penalty,
)
from ._criteria import (
    _eval_wood_criterion as _eval_wood_criterion,
)
from ._criteria import (
    _gcv_score_and_grad as _gcv_score_and_grad,
)
from ._criteria import (
    _reml_score_and_grad as _reml_score_and_grad,
)
from ._criteria import (
    _setup_penalties as _setup_penalties,
)
from ._criteria import (
    _solve_penalized_system as _solve_penalized_system,
)
from ._inference import (
    _assess_fit_degeneracy,
    _compute_outer_inference,
)
from ._inference import (
    _compute_term_tests as _compute_term_tests,
)
from ._inference import (
    _edf2_per_coef as _edf2_per_coef,
)

if TYPE_CHECKING:
    from .._families import Family


def _init_rho(
    RtR: np.ndarray,
    pen_bounds: list[tuple[int, int]],
    pen_sub: list[np.ndarray],
    n_pens: int,
    free_indices: list[int],
    p: int,
) -> np.ndarray:
    """Compute initial log smoothing parameters matching mgcv's diagonal heuristic."""
    ldxx = np.diag(RtR)
    ldss = np.zeros(p)
    pen_mask = np.zeros(p, dtype=bool)
    def_sp = np.ones(n_pens)
    eps8 = np.finfo(float).eps ** 0.8
    for i, (s0, s1) in enumerate(pen_bounds):
        if s1 <= s0:
            continue
        sub = pen_sub[i]
        abs_S = np.abs(sub)
        ma_s = float(np.max(abs_S))
        if ma_s <= 0.0:
            continue
        thresh = eps8 * ma_s
        ind = (
            (np.mean(abs_S, axis=1) > thresh)
            & (np.mean(abs_S, axis=0) > thresh)
            & (np.diag(abs_S) > thresh)
        )
        if np.any(ind):
            size_xx = float(np.mean(ldxx[s0:s1][ind]))
            size_s = float(np.mean(np.diag(sub)[ind]))
            if size_s > 0.0 and size_xx > 0.0:
                ratio = size_xx / size_s
                def_sp[i] = ratio if np.isfinite(ratio) else float(np.exp(25.0))
                s_diag = def_sp[i] * np.diag(sub)
                if np.all(np.isfinite(s_diag)):
                    ldss[s0:s1] += s_diag
                    pen_mask[s0:s1] |= ind
    ind_all = (ldss > 0.0) & pen_mask & (ldxx > 0.0) & np.isfinite(ldss) & np.isfinite(ldxx)
    if np.any(ind_all):
        xx_a, ss_a = ldxx[ind_all], ldss[ind_all]
        for _ in range(300):
            if (
                not np.all(np.isfinite(ss_a))
                or float(np.max(def_sp)) > 1e290
                or float(np.max(ss_a)) > 1e290
                or float(np.mean(xx_a / (xx_a + ss_a))) <= 0.4
            ):
                break
            def_sp *= 10.0
            ss_a *= 10.0
        for _ in range(300):
            if (
                not np.all(np.isfinite(ss_a))
                or float(np.min(def_sp)) < 1e-290
                or float(np.min(ss_a)) < 1e-290
                or float(np.mean(xx_a / (xx_a + ss_a))) >= 0.4
            ):
                break
            def_sp /= 10.0
            ss_a /= 10.0
    return np.clip(np.log(def_sp[free_indices]), -150.0, 150.0)


def _optimize_wood_rho(
    RtR: np.ndarray,
    pen: dict[str, Any],
    free_indices: list[int],
    p: int,
    method: str,
    _eval: Any,
    y_energy: float = 0.0,
    compute_final_details: bool = True,
) -> tuple[
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray | None,
    float,
    float,
    float,
    list[float],
    dict[str, Any],
    bool,
]:
    """Run L-BFGS-B multistart smoothing-parameter optimization with dynamic bound expansion."""
    sp_vals = pen["sp_vals"]
    n_pens = pen["n_pens"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    rho_init = _init_rho(RtR, pen_bounds, pen_sub, n_pens, free_indices, p)
    rho_bounds = [
        (
            -15.0 if float(r0) >= -10.0 else max(-150.0, float(r0) - 20.0),
            25.0 if float(r0) <= 20.0 else min(150.0, float(r0) + 25.0),
        )
        for r0 in rho_init
    ]
    lo = np.array([b[0] for b in rho_bounds])
    hi = np.array([b[1] for b in rho_bounds])
    if method in ("REML", "ML", "P-REML", "P-ML"):
        opt_scale = 1.0

        def _eval_opt(r: np.ndarray) -> Any:
            return _eval(r, compute_grad=True)
    else:
        _, _, _, _, init_scale_est, _ = _eval(rho_init, compute_details=True)
        init_scale_safe = (
            float(init_scale_est)
            if (np.isfinite(init_scale_est) and float(init_scale_est) > 0.0)
            else 0.0
        )
        opt_scale = max(init_scale_safe, 1e-12 * y_energy, np.finfo(float).tiny)
        if not np.isfinite(opt_scale) or opt_scale <= 0.0:
            opt_scale = 1.0

        def _eval_opt(r: np.ndarray) -> Any:
            score, grad = _eval(r, compute_grad=True)
            return score / opt_scale, grad / opt_scale

    opt = optimize.minimize(
        _eval_opt,
        rho_init,
        jac=True,
        method="L-BFGS-B",
        bounds=rho_bounds,
        options={"ftol": 1e-14, "gtol": 1e-10},
    )
    opt_jac = (
        np.asarray(opt.jac, dtype=float)
        if opt.jac is not None
        else np.full_like(opt.x, np.nan)
    )
    n_starts = 1
    hit_lo_descending = (opt.x <= lo + 0.1) & (opt_jac > 1e-8)
    at_lo = opt.x <= lo + 0.1
    at_hi = opt.x >= hi - 0.1
    stuck_interior = (~at_lo) & (~at_hi) & (np.abs(opt_jac) > 1e-6)
    # Skip restart when REML/ML cleanly converges to the upper bound (noise/linear smooths).
    needs_restart = (
        not opt.success
        or np.any(at_lo)
        or (method not in ("REML", "ML", "P-REML", "P-ML") and np.any(opt.x >= hi - 5.0))
        or np.any((opt.x >= hi - 5.0) & (opt_jac > 1e-8))
        or np.any(stuck_interior)
    )
    if needs_restart:
        center = np.where((lo == -15.0) & (hi == 25.0), 0.0, rho_init)
        if np.any(hit_lo_descending):
            lo = np.where(hit_lo_descending, np.maximum(-150.0, lo - 30.0), lo)
            rho_bounds = list(zip(lo.tolist(), hi.tolist()))
        candidates = [
            np.clip(center + v, lo, hi) for v in (-8.0, -4.0, 0.0, 4.0, 8.0)
        ]
        candidates.extend([lo.copy(), hi.copy()])
        if np.any(hit_lo_descending):
            candidates.append(np.clip(opt.x, lo, hi))
        def _cand_score(r: np.ndarray) -> float:
            val = float(_eval(r, compute_grad=False)[0])
            return val if np.isfinite(val) else float("inf")

        r_grid = min(candidates, key=_cand_score)
        opt2 = optimize.minimize(
            _eval_opt,
            r_grid,
            jac=True,
            method="L-BFGS-B",
            bounds=rho_bounds,
            options={"ftol": 1e-14, "gtol": 1e-10},
        )
        n_starts += 1
        if np.isfinite(opt2.fun) and (not np.isfinite(opt.fun) or opt2.fun < opt.fun):
            opt = opt2
            opt_jac = (
                np.asarray(opt.jac, dtype=float)
                if opt.jac is not None
                else np.full_like(opt.x, np.nan)
            )
    for _ in range(4):
        outward_lo = (opt.x <= lo + 0.1) & (opt_jac > 1e-8)
        if not np.any(outward_lo):
            break
        new_lo = np.where(outward_lo, np.maximum(-150.0, lo - 30.0), lo)
        if np.all(new_lo == lo):
            break
        lo = new_lo
        rho_bounds = list(zip(lo.tolist(), hi.tolist()))
        opt_new = optimize.minimize(
            _eval_opt,
            np.clip(opt.x, lo, hi),
            jac=True,
            method="L-BFGS-B",
            bounds=rho_bounds,
            options={"ftol": 1e-14, "gtol": 1e-10},
        )
        n_starts += 1
        if np.isfinite(opt_new.fun) and (not np.isfinite(opt.fun) or opt_new.fun < opt.fun):
            opt = opt_new
            opt_jac = (
                np.asarray(opt.jac, dtype=float)
                if opt.jac is not None
                else np.full_like(opt.x, np.nan)
            )
        else:
            break
    opt_x = opt.x.copy()
    if opt.jac is not None and np.all(np.isfinite(opt.jac)):
        raw_grad = np.asarray(opt.jac, dtype=float) * opt_scale
    else:
        raw_grad = _eval(opt.x, compute_grad=True)[1]
    grad_norm = float(np.linalg.norm(raw_grad))
    at_lower_bound = bool(np.any(opt.x <= lo + 0.1))
    at_upper_bound = bool(np.any(opt.x >= hi - 0.1))
    opt_updates = {
        "success": bool(opt.success),
        "nit": int(opt.nit),
        "nfev": int(opt.nfev),
        "grad_norm": grad_norm,
        "hessian_positive_definite": None,
        "at_lower_bound": at_lower_bound,
        "at_upper_bound": at_upper_bound,
        "n_starts": n_starts,
        "message": str(opt.message),
        "grad": np.asarray(raw_grad, dtype=float).copy(),
        "hess": None,
    }
    outward_lo = (opt.x <= lo + 0.1) & (raw_grad / opt_scale > 1e-6)
    warn_outward = bool(np.any(outward_lo) or (not opt.success and at_lower_bound))
    if compute_final_details:
        best_score, best_coef, best_H_inv, best_rss, best_scale, best_edf = _eval(
            opt.x, compute_details=True
        )
    else:
        best_score = float(opt.fun) * opt_scale
        best_coef = np.empty(0, dtype=float)
        best_H_inv = None
        best_rss = float("nan")
        best_scale = float("nan")
        best_edf = float("nan")
    best_sp = list(sp_vals)
    for i, idx in enumerate(free_indices):
        best_sp[idx] = float(np.exp(opt.x[i]))
    return (
        opt_x, best_score, best_coef, best_H_inv, best_rss,
        best_scale, best_edf, best_sp, opt_updates, warn_outward,
    )


def _validate_offset_vec(offset: np.ndarray | None, n: int) -> np.ndarray | None:
    """Validate optional additive offset vector as finite 1D floats of length n."""
    if offset is None:
        return None
    off = np.asarray(offset, dtype=float).ravel()
    if len(off) != n:
        raise ValueError(f"offset length ({len(off)}) must match n_samples ({n}).")
    if not np.all(np.isfinite(off)):
        raise ValueError("offset must be finite.")
    return off


def _valid_sp_opt(
    sp_opt: list[float] | None, n_pens: int, free_indices: list[int]
) -> list[float] | None:
    """Return sp_opt when it provides finite positive values for all free penalties, else None."""
    if (
        sp_opt is not None
        and len(sp_opt) == n_pens
        and all(
            sp_opt[idx] is not None and np.isfinite(sp_opt[idx]) and sp_opt[idx] > 0.0
            for idx in free_indices
        )
    ):
        return sp_opt
    return None


def _default_optimizer_info(
    message: str = "fixed smoothing parameters",
    *,
    success: bool = True,
    nit: int = 0,
) -> dict[str, Any]:
    """Build standard optimizer diagnostics dictionary with default fields."""
    return {
        "success": success,
        "nit": nit,
        "nfev": 0,
        "grad_norm": 0.0,
        "hessian_positive_definite": None,
        "at_lower_bound": False,
        "at_upper_bound": False,
        "n_starts": 0,
        "message": message,
        "grad": None,
        "hess": None,
    }


def _build_unit_penalty(
    pen_bounds: list[tuple[int, int]],
    pen_sub: list[np.ndarray],
    sp_vals: list[float],
    p: int,
) -> np.ndarray:
    """Assemble unit-scaled active penalty matrix for Wood term tests."""
    S_unit = np.zeros((p, p), dtype=float)
    for (s0, s1), sub, l_val in zip(pen_bounds, pen_sub, sp_vals):
        if s1 > s0 and l_val > 0.0:
            s_norm = float(np.max(np.abs(sub)))
            if s_norm > 0.0:
                S_unit[s0:s1, s0:s1] += sub / s_norm
    return S_unit


def _degenerate_term_tests(
    edf_per_coef: np.ndarray,
    coef_slices: list[tuple[int, int]],
    *,
    nan_stats: bool,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Build degenerate per-term test outputs for saturated or constant responses."""
    edf_per_term = [float(np.sum(edf_per_coef[s0:s1])) for s0, s1 in coef_slices]
    n_terms = len(coef_slices)
    if nan_stats:
        return (
            edf_per_term,
            [float("nan")] * n_terms,
            [float("nan")] * n_terms,
            [0.0] * n_terms,
        )
    return edf_per_term, [0.0] * n_terms, [1.0] * n_terms, [0.0] * n_terms


def fit_wood_engine(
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
    family: Family | None = None,
    fit_intercept: bool | None = None,
    trials: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit GAM using Wood (2011) REML or GCV criteria and compute full statistics.

    ``offset`` is a fixed additive linear-predictor offset; for Gaussian
    identity it is equivalent to fitting ``y - offset`` while keeping raw
    ``y`` for mgcv's adjusted R^2 denominator.
    """
    if family is not None and not family.is_gaussian_identity:
        from ._pirls import fit_wood_family_engine

        return fit_wood_family_engine(
            X=X,
            y=y,
            S_list=S_list,
            sp_fixed=sp_fixed,
            method=method,
            gamma=gamma,
            coef_slices=coef_slices,
            weights=weights,
            compute_inference=compute_inference,
            sp_opt=sp_opt,
            offset=offset,
            scale=scale,
            _qr_cache=_qr_cache,
            family=family,
            fit_intercept=fit_intercept,
            trials=trials,
        )
    n, p = X.shape
    method = _normalize_wood_method(method)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive.")

    y_raw = np.asarray(y, dtype=float)
    off = _validate_offset_vec(offset, n)
    y_work = y_raw - off if off is not None else y_raw
    if weights is not None:
        pos_w = weights > 0
        n_obs = int(np.sum(pos_w))
        w_scale = float(np.mean(weights[pos_w]))
        w_norm = weights / w_scale
        log_w_sum = float(np.sum(np.log(w_norm[pos_w])))
        w_sqrt = np.sqrt(w_norm)
        X_w = X * w_sqrt[:, None]
        y_w = y_work * w_sqrt
        sp_fixed_norm = (
            [None if v is None else float(v) / w_scale for v in sp_fixed]
            if sp_fixed is not None
            else None
        )
    else:
        n_obs = n
        w_scale = 1.0
        log_w_sum = 0.0
        X_w = X
        y_w = y_work
        sp_fixed_norm = sp_fixed

    known_scale_out = _validate_scale(scale)
    known_scale = None if known_scale_out is None else known_scale_out / w_scale
    if known_scale is not None and method in ("P-REML", "P-ML"):
        # Match mgcv:::estimate.gam: known scale converts P-REML/P-ML to REML/ML.
        method = "REML" if method == "P-REML" else "ML"
    reported_method = (
        "UBRE" if (method == "GCV.CP" and known_scale is not None) else method
    )
    criterion_method = "UBRE" if reported_method == "UBRE" else method

    if _qr_cache is not None:
        R, qty, ss_orth = _qr_cache
    else:
        R, qty, ss_orth = _qr_compress(X_w, y_w)
    RtR = R.T @ R
    Xty = R.T @ qty

    pen = _setup_penalties(S_list, sp_fixed_norm, p)
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    M_p = pen["M_p"]
    eye_p = np.eye(p, dtype=float)

    def _eval(rho_vec: np.ndarray, *, compute_details: bool = False, compute_grad: bool = False) -> Any:
        return _eval_wood_criterion(
            rho_vec, R, RtR, Xty, qty, ss_orth, n_obs, log_w_sum,
            criterion_method, gamma, pen, eye_p,
            compute_details=compute_details, compute_grad=compute_grad,
            known_scale=known_scale,
        )

    n_pens = pen["n_pens"]
    sp_vals = pen["sp_vals"]
    optimizer_info = _default_optimizer_info()
    opt_x: np.ndarray | None = None
    valid_sp = _valid_sp_opt(sp_opt, n_pens, free_indices)
    if len(free_indices) == 0:
        best_score, best_coef, best_H_inv, best_rss, best_scale, best_edf = _eval(
            np.zeros(0), compute_details=True
        )
        best_sp = sp_vals
    elif valid_sp is not None:
        rho_opt = np.log(
            np.array([valid_sp[idx] / w_scale for idx in free_indices], dtype=float)
        )
        opt_x = rho_opt.copy()
        best_score, best_coef, best_H_inv, best_rss, best_scale, best_edf = _eval(
            rho_opt, compute_details=True
        )
        best_sp = list(sp_vals)
        for idx in free_indices:
            best_sp[idx] = float(valid_sp[idx] / w_scale)
        optimizer_info["message"] = "smoothing parameters supplied"
    else:
        y_energy = float(np.dot(qty, qty) + ss_orth) / max(n_obs, 1)
        (
            opt_x, best_score, best_coef, best_H_inv, best_rss,
            best_scale, best_edf, best_sp, opt_updates, warn_outward,
        ) = _optimize_wood_rho(
            RtR, pen, free_indices, p, method, _eval, y_energy=y_energy
        )
        optimizer_info.update(opt_updates)
        if warn_outward:
            warnings.warn(
                "Smoothing parameter optimization stopped at a bound with an "
                "outward gradient.",
                RuntimeWarning,
                stacklevel=2,
            )
    if best_H_inv is None:
        raise RuntimeError("Optimizer failed to return an inverse Hessian factor.")

    # mgcv reports scale.est = RSS/(n - edf): REML/ML use total rows, GCV/UBRE
    # use positive-weight rows; known scale fixes the residual variance.
    if known_scale is not None:
        scale_val = known_scale
    else:
        n_scale = n if method in ("REML", "ML", "P-REML", "P-ML") else n_obs
        scale_val = best_rss / max(n_scale - best_edf, 1.0)
    Vp_unscaled = best_H_inv / w_scale
    Vp = best_H_inv * scale_val
    H_inv_RtR = best_H_inv @ RtR
    Ve_unscaled = (H_inv_RtR @ best_H_inv) / w_scale
    Ve = (H_inv_RtR @ best_H_inv) * scale_val
    se = np.sqrt(np.maximum(np.diag(Vp), 0.0))

    edf_per_coef = np.diag(H_inv_RtR)
    total_edf = float(np.sum(edf_per_coef))

    best_rss_out = best_rss * w_scale
    F_mat = H_inv_RtR
    edf1_per_coef = 2.0 * edf_per_coef - np.einsum("ij,ji->i", F_mat, F_mat)
    S_final = _assemble_penalty(pen_bounds, pen_sub, best_sp, p)
    S_unit = _build_unit_penalty(pen_bounds, pen_sub, best_sp, p)

    constant_response, zero_scale, is_saturated, zero_scale_floor = _assess_fit_degeneracy(
        y_work, weights, n, n_obs, best_rss_out, total_edf,
        known_scale, R, RtR + S_final, p, compute_inference, optimizer_info,
    )

    if compute_inference:
        edf2_per_coef, vc_cov = _compute_outer_inference(
            method=method,
            n_obs=n_obs,
            gamma=gamma,
            M_p=M_p,
            known_scale=known_scale,
            free_indices=free_indices,
            opt_x=opt_x,
            scale_val=scale_val,
            best_scale=best_scale,
            zero_scale=zero_scale,
            best_coef=best_coef,
            best_H_inv=best_H_inv,
            best_sp=best_sp,
            pen=pen,
            RtR=RtR,
            Vp=Vp,
            S_final=S_final,
            edf1_per_coef=edf1_per_coef,
            _eval=_eval,
            optimizer_info=optimizer_info,
        )
        if coef_slices is not None:
            if constant_response or is_saturated:
                edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = (
                    _degenerate_term_tests(edf_per_coef, coef_slices, nan_stats=is_saturated)
                )
            else:
                df2_test = -1.0 if known_scale is not None else max(n_obs - total_edf, 1.0)
                edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = _compute_term_tests(
                    best_coef, R, S_final, Vp, scale_val, coef_slices, pen_bounds,
                    edf_per_coef, edf1_per_coef, df2_test, S_unit=S_unit,
                )
        else:
            edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = [], [], [], []
    else:
        edf2_per_coef, vc_cov = None, None
        edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term = [], [], [], []
    rss_report = 0.0 if zero_scale else best_rss_out
    null_deviance, dev_explained, r_sq_adj, orig_log_w_sum, n_samples = _fit_summary_stats(
        y_work, X @ best_coef, weights, rss_report, total_edf, n_total=n, y_rsq=y_raw
    )
    best_sp_out = [s * w_scale for s in best_sp]

    if is_saturated:
        scale_out = float("nan")
        Vp = np.full_like(Vp, np.nan)
        Ve = np.full_like(Ve, np.nan)
        se = np.full_like(se, np.nan)
        if vc_cov is not None:
            vc_cov = np.full_like(vc_cov, np.nan)
    elif zero_scale:
        scale_out = 0.0
        Vp = np.zeros_like(Vp)
        Ve = np.zeros_like(Ve)
        se = np.zeros_like(se)
        if vc_cov is not None:
            vc_cov = np.zeros_like(vc_cov)
    else:
        scale_out = scale_val * w_scale

    if reported_method in ("REML", "ML", "P-REML", "P-ML"):
        score_out = best_score
        gcv_score = _gcv_score(n_obs, best_rss_out, total_edf, gamma)
    elif reported_method == "UBRE":
        score_out = best_score * w_scale
        gcv_score = score_out
    else:
        score_out = _gcv_score(n_obs, best_rss_out, total_edf, gamma)
        gcv_score = score_out
    if constant_response and known_scale is None:
        score_out = 0.0
        gcv_score = 0.0

    result: dict[str, Any] = {
        "coef": best_coef,
        "sp": best_sp_out,
        "full_sp": list(best_sp_out),
        "free_sp": [best_sp_out[idx] for idx in free_indices],
        "scale": scale_out,
        "Vp": Vp,
        "Ve": Ve,
        "Vc": vc_cov,
        "Vp_unscaled": Vp_unscaled,
        "Ve_unscaled": Ve_unscaled,
        "se": se,
        "edof": total_edf,
        "edof1": float(np.sum(edf1_per_coef)),
        "edof_per_coef": edf_per_coef,
        "edf_per_term": edf_per_term,
        "f_stat_per_term": f_stat_per_term,
        "ref_df_per_term": ref_df_per_term,
        "edof_aic": float(np.sum(edf2_per_coef if edf2_per_coef is not None else edf_per_coef)),
        "p_values_per_term": p_values_per_term,
        "rss": rss_report,
        "deviance": rss_report,
        "null_deviance": null_deviance,
        "deviance_explained": dev_explained,
        "r_sq_adj": r_sq_adj,
        "GCV": gcv_score,
        "score": score_out,
        "method": reported_method,
        "scale_estimated": known_scale is None,
        "log_weights_sum": orig_log_w_sum,
        "n_samples": n_samples,
        "zero_scale": zero_scale,
        "zero_scale_floor": zero_scale_floor,
        "constant_response": constant_response,
        "saturated": is_saturated,
        "R": R,
        "_S_final": S_final,
        "_S_unit": S_unit,
        "_pen_bounds": pen_bounds,
        "_edof1_per_coef": edf1_per_coef,
        "optimizer": optimizer_info,
    }
    if reported_method in ("P-REML", "P-ML") and not is_saturated and not zero_scale:
        result["reml_scale"] = float(best_scale * w_scale)
    return result
