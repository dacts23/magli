"""Outer inference, edf2, degeneracy diagnostics, and term tests for Wood (2011) GAMs."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy import linalg

from .._linalg import _is_constant_response
from ._criteria import _ml_range_logdet_and_inv, _overlap_log_det_and_grad
from ._tests import wood_re_test, wood_test_stat


def _assemble_vc_and_edf2(
    XtWX: np.ndarray,
    S_total: np.ndarray,
    J: np.ndarray,
    V_rho: np.ndarray,
    W_mat: np.ndarray,
    sp: list[float],
    pen: dict[str, Any],
    Vp: np.ndarray,
    vc_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``Vc = Vp + J V_rho J' + vc_scale * Vb.corr`` and ``edf2``."""
    p = XtWX.shape[0]
    free = pen["free_indices"]
    bounds = pen["pen_bounds"]
    subs = pen["pen_sub"]

    is_pen = np.zeros(p, dtype=bool)
    for act, (s0, s1) in zip(pen["active"], bounds):
        if act and s1 > s0:
            is_pen[s0:s1] = True
    # Match mgcv:::Vb.corr's [parametric, smooths] column order for Cholesky factor differentiation.
    perm = np.concatenate([np.flatnonzero(~is_pen), np.flatnonzero(is_pen)])
    inv_perm = np.argsort(perm)

    H_c = (XtWX + S_total)[np.ix_(perm, perm)]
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
            A = Ri_sub.T @ (sp[idx] * subs[idx]) @ Ri_sub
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
    Vc = Vp + J @ V_rho @ J.T + vc_scale * Vb_corr
    edf2 = np.einsum("ij,ji->i", Vc, XtWX) / vc_scale
    return edf2, Vc


def _edf2_per_coef(
    H_inv: np.ndarray,
    coef: np.ndarray,
    sp: list[float],
    pen: dict[str, Any],
    RtR: np.ndarray,
    Vp: np.ndarray,
    vc_scale: float,
    df_reml: float,
    S_total: np.ndarray,
    hess_scale: float | None = None,
    gamma: float = 1.0,
    return_vc: bool = False,
    return_hess: bool = False,
    scale_known: bool = False,
    H_logdet_inv: np.ndarray | None = None,
):
    """mgcv's edf2: Vc = Vp + J V_rho J' + vc_scale * Vb.corr, using the analytical (rho, log phi) REML Hessian."""
    if hess_scale is None:
        hess_scale = vc_scale
    if vc_scale <= 0.0 or hess_scale <= 0.0:
        raise ValueError("Non-positive scale.")
    p = len(coef)
    free = pen["free_indices"]
    bounds = pen["pen_bounds"]
    subs = pen["pen_sub"]
    m = len(free)

    d2logS: dict[tuple[int, int], float] = {}
    for grp, r_dim, proj_subs in pen["overlap_groups"]:
        _, _, d2_grp = _overlap_log_det_and_grad(
            grp, r_dim, proj_subs, sp, compute_grad=False, compute_hess=True
        )
        d2logS.update(d2_grp)

    u_vecs: list[np.ndarray] = []
    B_mats: list[np.ndarray] = []
    J = np.zeros((p, m))
    b = np.zeros(m)
    H_rho = np.zeros((m, m))
    H_tr = H_inv if H_logdet_inv is None else H_logdet_inv
    for k, idx in enumerate(free):
        s0, s1 = bounds[idx]
        S_scaled = sp[idx] * subs[idx]
        u_k = S_scaled @ coef[s0:s1]
        u_vecs.append(u_k)
        J[:, k] = -H_inv[:, s0:s1] @ u_k
        b[k] = -float(np.dot(coef[s0:s1], u_k)) / (2.0 * hess_scale * gamma)
        B_mats.append(S_scaled @ H_tr[s0:s1, :])

    for j, idx_j in enumerate(free):
        s0_j, s1_j = bounds[idx_j]
        u_j, B_j = u_vecs[j], B_mats[j]
        for k in range(j, m):
            idx_k = free[k]
            s0_k, s1_k = bounds[idx_k]
            B_k = B_mats[k]
            d2_Dp = float(np.dot(u_j, J[s0_j:s1_j, k])) / (hess_scale * gamma)
            d2_logH = -0.5 * float(np.sum(B_j[:, s0_k:s1_k] * B_k[:, s0_j:s1_j].T))
            if j == k:
                d2_Dp -= b[j]
                d2_logH += 0.5 * float(np.trace(B_j[:, s0_j:s1_j]))
            val = d2_Dp + d2_logH - 0.5 * d2logS.get((idx_j, idx_k), 0.0)
            H_rho[j, k] = H_rho[k, j] = val

    c = df_reml / 2.0
    with np.errstate(over="ignore", invalid="ignore"):
        if scale_known:
            H5 = H_rho
        else:
            H5 = np.block([[H_rho, b[:, None]], [b[None, :], np.array([[c]])]])
    if not np.all(np.isfinite(H5)):
        raise np.linalg.LinAlgError("Non-finite REML/ML Hessian.")
    d, U = np.linalg.eigh(H5)
    pos = d > 0
    V_rho = (U[:m, pos] / d[pos]) @ U[:m, pos].T
    W = U[:m] / np.sqrt(np.where(pos, d, 0.0) + 0.1)

    edf2, Vc = _assemble_vc_and_edf2(
        RtR, S_total, J, V_rho, W, sp, pen, Vp, vc_scale
    )
    if return_hess:
        return edf2, Vc, H5
    if return_vc:
        return edf2, Vc
    return edf2


def _compute_term_tests(
    coef: np.ndarray,
    R: np.ndarray,
    S_final: np.ndarray,
    Vp: np.ndarray,
    scale_val: float,
    coef_slices: list[tuple[int, int]],
    pen_bounds: list[tuple[int, int]],
    edf_per_coef: np.ndarray,
    edf1_per_coef: np.ndarray,
    df2: float,
    S_unit: np.ndarray | None = None,
    ref_df_override: list[float] | None = None,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute Wood (2013) per-term EDF, F-statistics, p-values, and reference df."""
    p = len(coef)
    S_rank = S_final if S_unit is None else S_unit
    edf_per_term: list[float] = []
    f_stat_per_term: list[float] = []
    p_values_per_term: list[float] = []
    ref_df_per_term: list[float] = []
    is_re = [
        s1 > s0
        and sum(1 for b0, b1 in pen_bounds if b0 >= s0 and b1 <= s1 and b1 > b0) == 1
        and S_rank[s0, s0] > 0
        and np.allclose(S_rank[s0:s1, s0:s1], S_rank[s0, s0] * np.eye(s1 - s0), atol=1e-12)
        for s0, s1 in coef_slices
    ]
    for ti, (start, end) in enumerate(coef_slices):
        q = end - start
        edf_per_term.append(float(np.sum(edf_per_coef[start:end])))
        S_blk = S_rank[start:end, start:end]
        ev_blk = linalg.eigvalsh(S_blk, check_finite=False) if q > 0 else np.zeros(0)
        pen_rank = int(np.sum(ev_blk > max(float(ev_blk[-1]) * 1e-10, 1e-14))) if q > 0 else 0
        try:
            if pen_rank == q and q > 0:
                other_re = np.zeros(p, dtype=bool)
                for rj, (rs0, rs1) in enumerate(coef_slices):
                    if rj != ti and is_re[rj]:
                        other_re[rs0:rs1] = True
                stat, pval, rank = wood_re_test(
                    coef, R, S_final, Vp, scale_val, start, end, df2, other_re
                )
            else:
                if ref_df_override is not None:
                    rank = float(ref_df_override[ti])
                else:
                    rank = float(q) if pen_rank == 0 else min(q, float(np.sum(edf1_per_coef[start:end])))
                if rank <= 0.0:
                    stat, pval, rank = 0.0, 1.0, float(q)
                else:
                    stat, pval, rank = wood_test_stat(
                        coef[start:end], R[:, start:end],
                        Vp[start:end, start:end], rank, df2,
                    )
            if df2 > 0.0:
                stat = stat / rank if rank > 0.0 else 0.0
        except np.linalg.LinAlgError:
            stat, pval, rank = 0.0, 1.0, float(q)
        f_stat_per_term.append(stat)
        p_values_per_term.append(pval)
        ref_df_per_term.append(rank)
    return edf_per_term, f_stat_per_term, p_values_per_term, ref_df_per_term


def _assess_fit_degeneracy(
    y_work: np.ndarray,
    weights: np.ndarray | None,
    n: int,
    n_obs: int,
    best_rss_out: float,
    total_edf: float,
    known_scale: float | None,
    R: np.ndarray,
    H_final: np.ndarray,
    p: int,
    compute_inference: bool,
    optimizer_info: dict[str, Any],
) -> tuple[bool, bool, bool, float]:
    """Detect constant response, zero scale, saturation, and rank/collinearity issues."""
    eps = np.finfo(float).eps
    constant_response = _is_constant_response(y_work, weights)
    w_ref = weights if weights is not None else np.ones_like(y_work)
    y_scale_sum = float(np.sum(w_ref * y_work**2))
    zero_scale_floor = 100.0 * eps**2
    zero_scale = bool(
        known_scale is None
        and (
            constant_response
            or best_rss_out <= 0.0
            or best_rss_out <= zero_scale_floor * max(y_scale_sum, 0.0)
        )
    )
    is_saturated = bool(
        known_scale is None
        and n_obs <= total_edf + 1e-5 * max(1.0, float(n_obs))
    )

    if p > 0:
        ev_H = linalg.eigvalsh(H_final, check_finite=False)
        max_ev = float(ev_H[-1]) if ev_H.size else 0.0
        rank_H = (
            int(np.sum(ev_H > max(max_ev * 1e-12, np.finfo(float).tiny)))
            if max_ev > 0.0
            else 0
        )
    else:
        rank_H = 0
    if p == 0:
        condition_number = None
    elif compute_inference:
        col_norms = np.linalg.norm(R, axis=0)
        if col_norms.size and np.all(col_norms > np.finfo(float).tiny):
            svals = linalg.svdvals(R / col_norms[None, :])
            condition_number = (
                float(svals[0] / svals[-1])
                if svals[-1] > np.finfo(float).tiny
                else float("inf")
            )
        else:
            condition_number = float("inf")
    else:
        condition_number = None
    ill_conditioned = bool(
        rank_H < p or (condition_number is not None and condition_number > 1e4)
    )
    optimizer_info["rank"] = rank_H
    optimizer_info["rank_deficient"] = bool(rank_H < p)
    optimizer_info["condition_number"] = condition_number
    optimizer_info["ill_conditioned"] = ill_conditioned
    if compute_inference:
        if optimizer_info["rank_deficient"]:
            warnings.warn(
                "Rank-deficient model matrix/penalty: coefficients, REML score, "
                "and edf2 may be parameterization-dependent.",
                UserWarning,
                stacklevel=3,
            )
        elif ill_conditioned:
            warnings.warn(
                "Near-collinear model matrix/penalty: coefficients and standard "
                "errors may be numerically unstable.",
                UserWarning,
                stacklevel=3,
            )
    return constant_response, zero_scale, is_saturated, zero_scale_floor


def _compute_outer_inference(
    *,
    method: str,
    n_obs: int,
    gamma: float,
    M_p: int,
    known_scale: float | None,
    free_indices: list[int],
    opt_x: np.ndarray | None,
    scale_val: float,
    best_scale: float,
    zero_scale: bool,
    best_coef: np.ndarray,
    best_H_inv: np.ndarray,
    best_sp: list[float],
    pen: dict[str, Any],
    RtR: np.ndarray,
    Vp: np.ndarray,
    S_final: np.ndarray,
    edf1_per_coef: np.ndarray,
    _eval: Any,
    optimizer_info: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute edf2/Vc and the outer criterion Hessian (stored in optimizer_info)."""
    edf2_per_coef = None
    vc_cov = None
    hess_aug = None
    def _fd_hessian(step_scale: float) -> np.ndarray:
        assert opt_x is not None
        m = len(free_indices)
        H_fd = np.zeros((m, m), dtype=float)
        step = step_scale * np.maximum(1.0, np.abs(opt_x))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(m):
                xp = opt_x.copy()
                xm = opt_x.copy()
                xp[i] += step[i]
                xm[i] -= step[i]
                gp = _eval(xp, compute_grad=True)[1]
                gm = _eval(xm, compute_grad=True)[1]
                H_fd[:, i] = (gp - gm) / (2.0 * step[i])
        return 0.5 * (H_fd + H_fd.T)

    if (
        method in ("REML", "ML")
        and free_indices
        and scale_val > 0.0
        and not zero_scale
    ):
        # Wood et al. (2016) smoothing-parameter-uncertainty correction, as in mgcv's edf2.
        try:
            df_outer = (
                max(n_obs / gamma - M_p, 1.0)
                if method == "REML"
                else max(n_obs / gamma, 1.0)
            )
            H_logdet_inv = (
                _ml_range_logdet_and_inv(RtR + S_final, pen["U_range"], need_inv=True)[1]
                if method == "ML"
                else None
            )
            edf2_per_coef, vc_cov, hess_aug = _edf2_per_coef(
                best_H_inv, best_coef, best_sp, pen, RtR, Vp,
                scale_val, df_outer, S_final,
                hess_scale=best_scale, gamma=gamma, return_vc=True,
                return_hess=True, scale_known=(known_scale is not None),
                H_logdet_inv=H_logdet_inv,
            )
            if edf2_per_coef.sum() > edf1_per_coef.sum():
                edf2_per_coef = edf1_per_coef
        except (linalg.LinAlgError, ValueError):
            edf2_per_coef = None
            vc_cov = None
            hess_aug = None
    elif (
        method in ("P-REML", "P-ML")
        and free_indices
        and opt_x is not None
        and scale_val > 0.0
        and not zero_scale
    ):
        # Match mgcv for P-REML/P-ML: outer Hessian is (m, m) over log(sp) only.
        try:
            m = len(free_indices)
            H_rho = _fd_hessian(1e-4)
            if not np.all(np.isfinite(H_rho)):
                raise np.linalg.LinAlgError("Non-finite P-REML/P-ML Hessian.")
            d, U = np.linalg.eigh(H_rho)
            pos = d > 0.0
            V_rho = (U[:, pos] / d[pos]) @ U[:, pos].T
            W = U / np.sqrt(np.where(pos, d, 0.0) + 0.1)
            J = np.zeros((len(best_coef), m), dtype=float)
            for k, idx in enumerate(free_indices):
                s0, s1 = pen["pen_bounds"][idx]
                u_k = best_sp[idx] * (pen["pen_sub"][idx] @ best_coef[s0:s1])
                J[:, k] = -best_H_inv[:, s0:s1] @ u_k
            edf2_per_coef, vc_cov = _assemble_vc_and_edf2(
                RtR, S_final, J, V_rho, W, best_sp, pen, Vp, scale_val
            )
            if edf2_per_coef.sum() > edf1_per_coef.sum():
                edf2_per_coef = edf1_per_coef
            hess_aug = H_rho
        except (linalg.LinAlgError, ValueError):
            edf2_per_coef = None
            vc_cov = None
            hess_aug = None
    if (
        method in ("REML", "ML")
        and known_scale is None
        and not free_indices
        and not zero_scale
        and np.isfinite(scale_val)
        and scale_val > 0.0
    ):
        # mgcv 1.9.4's outer Hessian also carries the log-scale parameter, so
        # with fixed smoothing parameters it is the 1x1 scale block.
        c_fixed = (
            max(n_obs / gamma - M_p, 1.0) / 2.0
            if method == "REML"
            else max(n_obs / gamma, 1.0) / 2.0
        )
        hess_aug = np.array([[c_fixed]], dtype=float)
    if hess_aug is not None:
        hess_arr = np.asarray(hess_aug, dtype=float).copy()
        optimizer_info["hess"] = hess_arr
        if free_indices and np.all(np.isfinite(hess_arr)):
            optimizer_info["hessian_positive_definite"] = bool(
                np.all(np.linalg.eigvalsh(hess_arr) > 0.0)
            )
    elif (
        opt_x is not None
        and free_indices
        and not zero_scale
        and method not in ("REML", "ML", "P-REML", "P-ML")
    ):
        hess = _fd_hessian(1e-5)
        if np.all(np.isfinite(hess)):
            optimizer_info["hessian_positive_definite"] = bool(
                np.all(np.linalg.eigvalsh(hess) > 0.0)
            )
            optimizer_info["hess"] = hess.copy()
    return edf2_per_coef, vc_cov
