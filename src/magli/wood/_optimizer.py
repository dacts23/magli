"""Penalized least squares solvers and smoothing parameter optimization for Wood (2011) GAM backend."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, optimize

from .._base import _fit_summary_stats, _normalize_wood_method, _qr_compress, _validate_scale
from ._tests import wood_re_test, wood_test_stat

def _edf2_per_coef(
    H_inv: np.ndarray,
    coef: np.ndarray,
    sp: List[float],
    pen: Dict[str, Any],
    RtR: np.ndarray,
    Vp: np.ndarray,
    vc_scale: float,
    df_reml: float,
    S_total: np.ndarray,
    hess_scale: Optional[float] = None,
    gamma: float = 1.0,
    return_vc: bool = False,
    return_hess: bool = False,
    scale_known: bool = False,
    H_logdet_inv: Optional[np.ndarray] = None,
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

    d2logS: Dict[Tuple[int, int], float] = {}
    for grp, r_dim, proj_subs in pen["overlap_groups"]:
        _, _, d2_grp = _overlap_log_det_and_grad(
            grp, r_dim, proj_subs, sp, compute_grad=False, compute_hess=True
        )
        d2logS.update(d2_grp)

    u_vecs: List[np.ndarray] = []
    B_mats: List[np.ndarray] = []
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

    is_pen = np.zeros(p, dtype=bool)
    for act, (s0, s1) in zip(pen["active"], bounds):
        if act and s1 > s0:
            is_pen[s0:s1] = True
    # Match mgcv:::Vb.corr's [parametric, smooths] column order for Cholesky factor differentiation.
    perm = np.concatenate([np.flatnonzero(~is_pen), np.flatnonzero(is_pen)])
    inv_perm = np.argsort(perm)

    H_c = (RtR + S_total)[np.ix_(perm, perm)]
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
        Ri_sub = Ri[inv_perm[s0:s1], :]
        A = Ri_sub.T @ (sp[idx] * subs[idx]) @ Ri_sub
        dRc = (np.triu(A) - 0.5 * np.diag(np.diag(A))) @ Rc
        dRi.append(-Ri @ dRc @ Ri)
    Vb_corr = np.zeros((p, p), dtype=float)
    for col in range(W.shape[1]):
        a = W[0, col] * dRi[0]
        for w, d_mat in zip(W[1:, col], dRi[1:]):
            a += w * d_mat
        Vb_corr += a @ a.T
    Vb_corr = Vb_corr[np.ix_(inv_perm, inv_perm)]
    Vc = Vp + J @ V_rho @ J.T + vc_scale * Vb_corr
    edf2 = np.einsum("ij,ji->i", Vc, RtR) / vc_scale
    if return_hess:
        return edf2, Vc, H5
    if return_vc:
        return edf2, Vc
    return edf2


def _setup_penalties(
    S_list: List[np.ndarray],
    sp_fixed: Optional[List[Optional[float]]],
    p: int,
) -> Dict[str, Any]:
    """Extract active penalty blocks, ranks, overlap groups, and null-space dimension M_p."""
    n_pens = len(S_list)
    sp_vals = [1.0] * n_pens
    free_indices: List[int] = []
    if sp_fixed is not None:
        if len(sp_fixed) != n_pens:
            raise ValueError(
                f"sp_fixed length ({len(sp_fixed)}) must match number of penalties ({n_pens})."
            )
        for idx, val in enumerate(sp_fixed):
            if val is not None:
                sp_vals[idx] = float(val)
            else:
                free_indices.append(idx)
    else:
        free_indices = list(range(n_pens))

    free_set = set(free_indices)
    pen_bounds: List[Tuple[int, int]] = []
    pen_sub: List[np.ndarray] = []
    pen_sqrt: List[np.ndarray] = []
    pen_U: List[np.ndarray] = []
    rank_S_list: List[int] = []
    log_det_const: List[float] = []
    supports: List[np.ndarray] = []
    active: List[bool] = []
    for idx, S in enumerate(S_list):
        nz = np.where(np.diag(S) > 0)[0]
        s0, s1 = (int(nz[0]), int(nz[-1]) + 1) if len(nz) > 0 else (0, 0)
        pen_bounds.append((s0, s1))
        sub = S[s0:s1, s0:s1]
        pen_sub.append(sub)
        supports.append(nz)
        is_act = (s1 > s0) and ((idx in free_set) or sp_vals[idx] > 0.0)
        active.append(is_act)
        if is_act:
            ev, U = linalg.eigh(sub, check_finite=False)
            mask = ev > max(float(ev[-1]) * 1e-10, 1e-14)
            pos = ev[mask]
            rank_S_list.append(len(pos))
            log_det_const.append(float(np.sum(np.log(pos))) if len(pos) > 0 else 0.0)
            pen_sqrt.append(np.sqrt(pos)[:, None] * U[:, mask].T)
            pen_U.append(U[:, mask])
        else:
            rank_S_list.append(0)
            log_det_const.append(0.0)
            pen_sqrt.append(np.zeros((0, s1 - s0), dtype=float))
            pen_U.append(np.zeros((s1 - s0, 0), dtype=float))

    overlapping = [False] * n_pens
    for i in range(n_pens):
        if not active[i]:
            continue
        for j in range(i + 1, n_pens):
            if (
                active[j]
                and pen_bounds[i][0] < pen_bounds[j][1]
                and pen_bounds[j][0] < pen_bounds[i][1]
                and np.intersect1d(supports[i], supports[j]).size > 0
            ):
                overlapping[i] = overlapping[j] = True

    overlap_groups: List[Tuple[List[int], int, Dict[int, np.ndarray]]] = []
    overlap_U: List[Tuple[int, int, np.ndarray]] = []
    visited = [False] * n_pens
    for i in range(n_pens):
        if overlapping[i] and not visited[i]:
            grp = [i]
            visited[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(n_pens):
                    if overlapping[j] and not visited[j] and any(
                        np.intersect1d(supports[g], supports[j]).size > 0 for g in grp
                    ):
                        grp.append(j)
                        visited[j] = True
                        changed = True
            g_s0 = min(pen_bounds[g][0] for g in grp)
            g_s1 = max(pen_bounds[g][1] for g in grp)
            S_sum = np.zeros((g_s1 - g_s0, g_s1 - g_s0), dtype=float)
            for g_i in grp:
                s0, s1 = pen_bounds[g_i]
                sub_g = pen_sub[g_i]
                s_norm = float(np.max(np.abs(sub_g)))
                if s_norm > 0.0:
                    S_sum[s0 - g_s0 : s1 - g_s0, s0 - g_s0 : s1 - g_s0] += sub_g / s_norm
            ev0, U0 = linalg.eigh(S_sum, check_finite=False)
            U_pos = U0[:, ev0 > max(float(ev0[-1]) * 1e-10, 1e-14)]
            proj_subs = {
                g_i: U_pos[pen_bounds[g_i][0] - g_s0 : pen_bounds[g_i][1] - g_s0, :].T
                @ pen_sub[g_i]
                @ U_pos[pen_bounds[g_i][0] - g_s0 : pen_bounds[g_i][1] - g_s0, :]
                for g_i in grp
            }
            overlap_groups.append((grp, U_pos.shape[1], proj_subs))
            overlap_U.append((g_s0, g_s1, U_pos))

    total_pen_rank = sum(
        rank_S_list[i] for i in range(n_pens) if active[i] and not overlapping[i]
    ) + sum(r_dim for _, r_dim, _ in overlap_groups)
    if total_pen_rank > 0:
        U_range = np.zeros((p, total_pen_rank), dtype=float)
        col = 0
        for i in range(n_pens):
            if active[i] and not overlapping[i] and rank_S_list[i] > 0:
                s0, s1 = pen_bounds[i]
                r_i = rank_S_list[i]
                U_range[s0:s1, col : col + r_i] = pen_U[i]
                col += r_i
        for g_s0, g_s1, U_pos in overlap_U:
            r_g = U_pos.shape[1]
            if r_g > 0:
                U_range[g_s0:g_s1, col : col + r_g] = U_pos
                col += r_g
    else:
        U_range = np.zeros((p, 0), dtype=float)
    return {
        "n_pens": n_pens,
        "sp_vals": sp_vals,
        "free_indices": free_indices,
        "pen_bounds": pen_bounds,
        "pen_sub": pen_sub,
        "pen_sqrt": pen_sqrt,
        "rank_S_list": rank_S_list,
        "log_det_const": log_det_const,
        "active": active,
        "overlapping": overlapping,
        "overlap_groups": overlap_groups,
        "U_range": U_range,
        "M_p": max(p - total_pen_rank, 0),
    }


def _init_rho(
    RtR: np.ndarray,
    pen_bounds: List[Tuple[int, int]],
    pen_sub: List[np.ndarray],
    n_pens: int,
    free_indices: List[int],
    p: int,
) -> np.ndarray:
    """Compute initial log smoothing parameters matching mgcv's diagonal heuristic."""
    ldxx = np.diag(RtR)
    ldss = np.zeros(p)
    pen_mask = np.zeros(p, dtype=bool)
    def_sp = np.ones(n_pens)
    eps8 = np.finfo(float).eps ** 0.8
    for i, (s0, s1) in enumerate(pen_bounds):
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


def _compute_term_tests(
    coef: np.ndarray,
    R: np.ndarray,
    S_final: np.ndarray,
    Vp: np.ndarray,
    scale_val: float,
    coef_slices: List[Tuple[int, int]],
    pen_bounds: List[Tuple[int, int]],
    edf_per_coef: np.ndarray,
    edf1_per_coef: np.ndarray,
    df2: float,
    S_unit: Optional[np.ndarray] = None,
    ref_df_override: Optional[List[float]] = None,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Compute Wood (2013) per-term EDF, F-statistics, p-values, and reference df."""
    p = len(coef)
    S_rank = S_final if S_unit is None else S_unit
    edf_per_term: List[float] = []
    f_stat_per_term: List[float] = []
    p_values_per_term: List[float] = []
    ref_df_per_term: List[float] = []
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


def _weighted_qr(
    X: np.ndarray,
    y_work: np.ndarray,
    weights: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compress (optionally weighted) design matrix and working response via QR."""
    if weights is not None:
        w_scale = float(np.mean(weights[weights > 0]))
        w_sqrt = np.sqrt(weights / w_scale)
        return _qr_compress(X * w_sqrt[:, None], y_work * w_sqrt)
    return _qr_compress(X, y_work)


def _eigh_pinv_solve(
    H: np.ndarray, Xty: np.ndarray
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Pseudoinverse solve, log-determinant, and inverse via diagonally balanced eigendecomposition."""
    H_sym = 0.5 * (H + H.T)
    p = H_sym.shape[0]
    if p == 0:
        return np.zeros(0, dtype=float), 0.0, np.zeros((0, 0), dtype=float)
    diag_H = np.diag(H_sym)
    nz = diag_H > np.finfo(float).tiny
    if not np.any(nz):
        return np.zeros(p, dtype=float), 0.0, np.zeros_like(H_sym)
    H_sub = H_sym[np.ix_(nz, nz)]
    d = np.sqrt(np.diag(H_sub))
    H_bal = H_sub / (d[:, None] * d[None, :])
    ev_b, U_b = linalg.eigh(H_bal, check_finite=False)
    if ev_b.size > 0 and ev_b[-1] > 0.0:
        pos = ev_b > max(float(ev_b[-1]) * 1e-12, np.finfo(float).tiny)
        U_pos = U_b[:, pos]
        ev_pos = ev_b[pos]
        coef_sub = (U_pos @ ((U_pos.T @ (Xty[nz] / d)) / ev_pos)) / d
        R_d = linalg.qr(d[:, None] * U_pos, mode="r", check_finite=False)[0]
        log_det_H = float(
            np.sum(np.log(ev_pos)) + 2.0 * np.sum(np.log(np.maximum(np.abs(np.diag(R_d)), np.finfo(float).tiny)))
        )
        H_inv_sub = ((U_pos / ev_pos) @ U_pos.T) / (d[:, None] * d[None, :])
        coef = np.zeros(p, dtype=float)
        coef[nz] = coef_sub
        H_inv = np.zeros_like(H_sym)
        H_inv[np.ix_(nz, nz)] = H_inv_sub
        return coef, log_det_H, H_inv
    return np.zeros(p, dtype=float), 0.0, np.zeros_like(H_sym)


def _solve_penalized_system(
    H: np.ndarray,
    Xty: np.ndarray,
    eye_p: np.ndarray,
    need_inv: bool,
) -> Tuple[np.ndarray, float, Optional[np.ndarray], bool, Optional[np.ndarray]]:
    """Solve H coef = Xty and compute log|H| (plus H^{-1} when needed)."""
    if not np.all(np.isfinite(H)):
        raise linalg.LinAlgError("Non-finite normal matrix.")
    try:
        c, lower = linalg.cho_factor(H, check_finite=False)
        if np.any(np.diag(c) ** 2 <= 1e-12 * np.maximum(np.diag(H), np.finfo(float).tiny)):
            raise linalg.LinAlgError("Numerically rank-deficient normal matrix.")
        coef = linalg.cho_solve((c, lower), Xty, check_finite=False)
        log_det_H = 2.0 * float(np.sum(np.log(np.diag(c))))
        H_inv = None
        if need_inv:
            try:
                H_inv = linalg.cho_solve((c, lower), eye_p, check_finite=False)
            except linalg.LinAlgError:
                coef, log_det_H, H_inv = _eigh_pinv_solve(H, Xty)
                return coef, log_det_H, None, False, H_inv
        return coef, log_det_H, c, lower, H_inv
    except linalg.LinAlgError:
        coef, log_det_H, H_inv = _eigh_pinv_solve(H, Xty)
        return coef, log_det_H, None, False, H_inv


def _overlap_log_det_and_grad(
    grp: List[int],
    r_dim: int,
    proj_subs: Dict[int, np.ndarray],
    current_sp: List[float],
    compute_grad: bool,
    compute_hess: bool = False,
) -> Tuple[float, Dict[int, float], Dict[Tuple[int, int], float]]:
    """Wood (2011) Appendix B similarity transform for log|sum lam_i S_i| and derivatives."""
    items = sorted(
        grp,
        key=lambda g_i: current_sp[g_i] * float(np.max(np.abs(proj_subs[g_i]))),
        reverse=True,
    )
    Q = np.eye(r_dim, dtype=float)
    start = 0
    clean_blocks: Dict[int, int] = {}
    for g_i in items:
        if start >= r_dim:
            clean_blocks[g_i] = r_dim
            continue
        Q_rem = Q[:, start:]
        sub = Q_rem.T @ proj_subs[g_i] @ Q_rem
        sub = 0.5 * (sub + sub.T)
        ev, U = linalg.eigh(sub, check_finite=False)
        order = np.argsort(ev)[::-1]
        ev, U = ev[order], U[:, order]
        Q[:, start:] = Q_rem @ U
        rank_i = (
            int(np.sum(ev > max(float(ev[0]) * 1e-10, 1e-14)))
            if ev.size and ev[0] > 0.0
            else 0
        )
        start += rank_i
        clean_blocks[g_i] = start

    S_rot = np.zeros((r_dim, r_dim), dtype=float)
    P_rots: Dict[int, np.ndarray] = {}
    for g_i in items:
        P_rot = Q.T @ proj_subs[g_i] @ Q
        cut = clean_blocks[g_i]
        if cut < r_dim:
            P_rot[cut:, :] = 0.0
            P_rot[:, cut:] = 0.0
        P_rots[g_i] = P_rot
        S_rot += current_sp[g_i] * P_rot
    S_rot = 0.5 * (S_rot + S_rot.T)

    ldS: Optional[float] = None
    S_inv_rot: Optional[np.ndarray] = None
    diag_s = np.diag(S_rot)
    if diag_s.size and float(np.min(diag_s)) > 1e-200:
        d = np.sqrt(diag_s)
        S_bal = S_rot / (d[:, None] * d[None, :])
        try:
            c_s, low_s = linalg.cho_factor(S_bal, check_finite=False)
            ldS = 2.0 * float(np.sum(np.log(np.diag(c_s))) + np.sum(np.log(d)))
            if compute_grad or compute_hess:
                S_bal_inv = linalg.cho_solve(
                    (c_s, low_s), np.eye(r_dim), check_finite=False
                )
                S_inv_rot = S_bal_inv / (d[:, None] * d[None, :])
        except linalg.LinAlgError:
            ldS = None
            S_inv_rot = None

    if ldS is None:
        ev_s, u_s = linalg.eigh(S_rot, check_finite=False)
        pos_s = np.maximum(ev_s, 1e-300)
        ldS = float(np.sum(np.log(pos_s)))
        if compute_grad or compute_hess:
            S_inv_rot = (u_s / pos_s[None, :]) @ u_s.T

    dlogS_map: Dict[int, float] = {}
    d2logS_map: Dict[Tuple[int, int], float] = {}
    if (compute_grad or compute_hess) and S_inv_rot is not None:
        dlogS_map = {
            g_i: current_sp[g_i] * float(np.sum(S_inv_rot * P_rots[g_i]))
            for g_i in grp
        }
        if compute_hess:
            M_mats = {
                g_i: S_inv_rot @ (current_sp[g_i] * P_rots[g_i]) for g_i in grp
            }
            for g_i in grp:
                Mi = M_mats[g_i]
                for g_j in grp:
                    if g_j < g_i:
                        continue
                    v = (dlogS_map[g_i] if g_i == g_j else 0.0) - float(
                        np.sum(Mi * M_mats[g_j].T)
                    )
                    d2logS_map[(g_i, g_j)] = d2logS_map[(g_j, g_i)] = v
    return ldS, dlogS_map, d2logS_map


def _ml_range_logdet_and_inv(
    H: np.ndarray,
    U_range: np.ndarray,
    need_inv: bool,
) -> Tuple[float, Optional[np.ndarray]]:
    """Compute log|U_r^T H U_r| (and U_r (U_r^T H U_r)^{-1} U_r^T) for mgcv ML."""
    r = U_range.shape[1]
    if r == 0:
        return 0.0, (np.zeros_like(H) if need_inv else None)
    H_rr = U_range.T @ H @ U_range
    H_rr = 0.5 * (H_rr + H_rr.T)
    if not np.all(np.isfinite(H_rr)):
        raise linalg.LinAlgError("Non-finite ML range-space normal matrix.")
    try:
        c, lower = linalg.cho_factor(H_rr, check_finite=False)
        if np.any(
            np.diag(c) ** 2 <= 1e-12 * np.maximum(np.diag(H_rr), np.finfo(float).tiny)
        ):
            raise linalg.LinAlgError("Numerically rank-deficient ML range matrix.")
        log_det_H_ml = 2.0 * float(np.sum(np.log(np.diag(c))))
        if not need_inv:
            return log_det_H_ml, None
        H_rr_inv = linalg.cho_solve(
            (c, lower), np.eye(r, dtype=float), check_finite=False
        )
    except linalg.LinAlgError:
        _, log_det_H_ml, H_rr_inv = _eigh_pinv_solve(H_rr, np.zeros(r, dtype=float))
        if not need_inv:
            return log_det_H_ml, None
    return log_det_H_ml, U_range @ H_rr_inv @ U_range.T


def _reml_score_and_grad(
    Dp: float,
    log_det_H: float,
    n_obs: int,
    log_w_sum: float,
    current_sp: List[float],
    coef: np.ndarray,
    H_inv: Optional[np.ndarray],
    pen: Dict[str, Any],
    compute_grad: bool,
    gamma: float = 1.0,
    method: str = "REML",
    known_scale: Optional[float] = None,
    H_logdet_inv: Optional[np.ndarray] = None,
) -> Tuple[float, float, Optional[np.ndarray]]:
    """Evaluate REML or ML objective and optional gradient wrt log smoothing parameters."""
    n_pens = pen["n_pens"]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    pen_sqrt = pen["pen_sqrt"]
    rank_S_list = pen["rank_S_list"]
    log_det_const = pen["log_det_const"]
    active = pen["active"]
    overlapping = pen["overlapping"]
    overlap_groups = pen["overlap_groups"]

    mp = pen["M_p"]
    if method == "ML":
        scale_df = max(n_obs, 1.0)
        log_df = max(n_obs / gamma, 1.0)
    else:
        scale_df = max(n_obs - gamma * mp, 1.0)
        log_df = max(n_obs / gamma - mp, 1.0)
    if known_scale is None:
        scale_est = max(Dp / scale_df, np.finfo(float).tiny)
    else:
        scale_est = max(float(known_scale), np.finfo(float).tiny)
    log_det_S = sum(
        rank_S_list[i] * np.log(current_sp[i]) + log_det_const[i]
        for i in range(n_pens)
        if active[i] and not overlapping[i]
    )
    dlogS_overlap: Dict[int, float] = {}
    for grp, r_dim, proj_subs in overlap_groups:
        ld_grp, dlogS_grp, _ = _overlap_log_det_and_grad(
            grp, r_dim, proj_subs, current_sp, compute_grad
        )
        log_det_S += ld_grp
        dlogS_overlap.update(dlogS_grp)

    score = (
        Dp / (2.0 * gamma * scale_est)
        + 0.5 * log_df * np.log(2.0 * np.pi * scale_est)
        + 0.5 * log_det_H
        - 0.5 * log_det_S
        - 0.5 * log_w_sum / gamma
    )
    if method != "ML":
        score += 0.5 * mp * np.log(gamma)
    grad = np.zeros(len(free_indices), dtype=float) if compute_grad else None
    H_trace = H_inv if H_logdet_inv is None else H_logdet_inv
    if compute_grad and H_trace is not None and grad is not None:
        for k_i, idx in enumerate(free_indices):
            s0, s1 = pen_bounds[idx]
            sub = pen_sub[idx]
            lam_i = current_sp[idx]
            b_sub = coef[s0:s1]
            dDp = lam_i * float(np.sum((pen_sqrt[idx] @ b_sub) ** 2))
            dlogH = lam_i * float(np.sum(H_trace[s0:s1, s0:s1] * sub))
            dlogS = (
                dlogS_overlap[idx]
                if overlapping[idx]
                else float(rank_S_list[idx])
            )
            grad[k_i] = 0.5 * (dDp / (gamma * scale_est) + dlogH - dlogS)
    return score, scale_est, grad


def _gcv_score_and_grad(
    R: np.ndarray,
    RtR: np.ndarray,
    Xty: np.ndarray,
    coef: np.ndarray,
    rss: float,
    n_obs: int,
    gamma: float,
    current_sp: List[float],
    c: Optional[np.ndarray],
    lower: bool,
    H_inv: Optional[np.ndarray],
    pen: Dict[str, Any],
    eye_p: np.ndarray,
    compute_grad: bool,
    known_scale: Optional[float] = None,
) -> Tuple[float, float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate GCV or known-scale UBRE objective, scale estimate, EDF, and gradient."""
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]

    if H_inv is not None:
        edf = float(np.sum(H_inv * RtR))
    elif c is not None:
        try:
            Z_Rt = linalg.solve_triangular(
                c,
                R.T,
                lower=lower,
                trans="N" if lower else "T",
                check_finite=False,
            )
            edf = float(np.sum(Z_Rt**2))
        except linalg.LinAlgError:
            H_inv = linalg.cho_solve((c, lower), eye_p, check_finite=False)
            edf = float(np.sum(H_inv * RtR))
    else:
        edf = 0.0

    if known_scale is not None:
        # mgcv UBRE objective for known scale: RSS/n - scale + 2*gamma*edf*scale/n.
        n_eff = max(float(n_obs), 1.0)
        scale_est = float(known_scale)
        score = rss / n_eff - scale_est + 2.0 * gamma * edf * scale_est / n_eff
        grad = np.zeros(len(free_indices), dtype=float) if compute_grad else None
        if compute_grad and H_inv is not None and grad is not None:
            res_grad_vec = H_inv @ (RtR @ coef - Xty)
            H_RtR_H = (H_inv @ RtR) @ H_inv
            for k_i, idx in enumerate(free_indices):
                s0, s1 = pen_bounds[idx]
                sub = pen_sub[idx]
                lam_i = current_sp[idx]
                drss = -2.0 * lam_i * float(
                    res_grad_vec[s0:s1] @ (sub @ coef[s0:s1])
                )
                dedf = -lam_i * float(
                    np.sum(H_RtR_H[s0:s1, s0:s1] * sub)
                )
                grad[k_i] = drss / n_eff + gamma * dedf * 2.0 * scale_est / n_eff
        return score, scale_est, edf, H_inv, grad
    raw_denom = n_obs - gamma * edf
    scale_est = rss / max(n_obs - edf, 1)
    grad = np.zeros(len(free_indices), dtype=float) if compute_grad else None
    if raw_denom <= 1e-6:
        score = 1e30 * (1.0 - raw_denom)
        if compute_grad and H_inv is not None and grad is not None:
            H_RtR_H = (H_inv @ RtR) @ H_inv
            for k_i, idx in enumerate(free_indices):
                s0, s1 = pen_bounds[idx]
                sub = pen_sub[idx]
                lam_i = current_sp[idx]
                dedf = -lam_i * float(np.sum(H_RtR_H[s0:s1, s0:s1] * sub))
                grad[k_i] = 1e30 * gamma * dedf
    else:
        score = (n_obs * rss) / (raw_denom**2)
        if compute_grad and H_inv is not None and grad is not None:
            res_grad_vec = H_inv @ (RtR @ coef - Xty)
            H_RtR_H = (H_inv @ RtR) @ H_inv
            for k_i, idx in enumerate(free_indices):
                s0, s1 = pen_bounds[idx]
                sub = pen_sub[idx]
                lam_i = current_sp[idx]
                drss = (
                    -2.0
                    * lam_i
                    * float(res_grad_vec[s0:s1] @ (sub @ coef[s0:s1]))
                )
                dedf = -lam_i * float(np.sum(H_RtR_H[s0:s1, s0:s1] * sub))
                grad[k_i] = (n_obs / (raw_denom**2)) * drss + (
                    2.0 * n_obs * rss * gamma / (raw_denom**3)
                ) * dedf
    return score, scale_est, edf, H_inv, grad


def _eval_wood_criterion(
    rho_vec: np.ndarray,
    R: np.ndarray,
    RtR: np.ndarray,
    Xty: np.ndarray,
    qty: np.ndarray,
    ss_orth: float,
    n_obs: int,
    log_w_sum: float,
    method: str,
    gamma: float,
    pen: Dict[str, Any],
    eye_p: np.ndarray,
    compute_details: bool = False,
    compute_grad: bool = False,
    known_scale: Optional[float] = None,
) -> Any:
    """Evaluate REML/ML/GCV/UBRE objective (and gradient or fit details) at log-sp rho_vec."""
    p = RtR.shape[0]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    pen_sqrt = pen["pen_sqrt"]
    active = pen["active"]

    current_sp = list(pen["sp_vals"])
    for i, idx in enumerate(free_indices):
        current_sp[idx] = float(np.exp(rho_vec[i]))

    S_total = np.zeros((p, p), dtype=float)
    for is_act, (s0, s1), sub, l_val in zip(active, pen_bounds, pen_sub, current_sp):
        if is_act:
            S_total[s0:s1, s0:s1] += l_val * sub

    H = RtR + S_total
    coef, log_det_H, c, lower, H_inv = _solve_penalized_system(
        H, Xty, eye_p, need_inv=(compute_details or (compute_grad and method != "ML"))
    )

    r_diff = qty - R @ coef
    rss = max(0.0, ss_orth + float(r_diff @ r_diff))
    Dp = rss + sum(
        l_val * float(np.sum((r_s @ coef[s0:s1]) ** 2))
        for is_act, (s0, s1), r_s, l_val in zip(active, pen_bounds, pen_sqrt, current_sp)
        if is_act
    )

    edf = 0.0
    if method in ("REML", "ML"):
        if method == "ML":
            # mgcv ML integrates only over the penalized range space U_r.
            log_det_H_eff, H_logdet_inv = _ml_range_logdet_and_inv(
                H, pen["U_range"], need_inv=compute_grad
            )
        else:
            log_det_H_eff, H_logdet_inv = log_det_H, None
        score, scale_est, grad = _reml_score_and_grad(
            Dp, log_det_H_eff, n_obs, log_w_sum, current_sp, coef, H_inv, pen,
            compute_grad, gamma=gamma, method=method, known_scale=known_scale,
            H_logdet_inv=H_logdet_inv,
        )
    else:
        score, scale_est, edf, H_inv, grad = _gcv_score_and_grad(
            R, RtR, Xty, coef, rss, n_obs, gamma, current_sp, c, lower, H_inv, pen,
            eye_p, compute_grad, known_scale=known_scale,
        )

    if compute_details and H_inv is not None and edf == 0.0:
        edf = float(np.sum(H_inv * RtR))

    if compute_grad:
        return score, grad
    return score, coef, H_inv, rss, scale_est, edf


def _optimize_wood_rho(
    RtR: np.ndarray,
    pen: Dict[str, Any],
    free_indices: List[int],
    p: int,
    method: str,
    _eval: Any,
    y_energy: float = 0.0,
) -> Tuple[np.ndarray, float, np.ndarray, Optional[np.ndarray], float, float, float, List[float], Dict[str, Any], bool]:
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
    if method in ("REML", "ML"):
        def _eval_opt(r: np.ndarray) -> Any:
            return _eval(r, compute_grad=True)
    else:
        _, _, _, _, init_scale_est, _ = _eval(rho_init, compute_details=True)
        opt_scale = max(float(init_scale_est), 1e-12 * y_energy, np.finfo(float).tiny)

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
    n_starts = 1
    hit_lo_descending = (opt.x <= lo + 0.1) & (opt.jac > 1e-8)
    at_lo = opt.x <= lo + 0.1
    at_hi = opt.x >= hi - 0.1
    stuck_interior = (~at_lo) & (~at_hi) & (np.abs(opt.jac) > 1e-6)
    # Skip restart when REML/ML cleanly converges to the upper bound (noise/linear smooths).
    needs_restart = (
        not opt.success
        or np.any(at_lo)
        or (method not in ("REML", "ML") and np.any(opt.x >= hi - 5.0))
        or np.any((opt.x >= hi - 5.0) & (opt.jac > 1e-8))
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
        r_grid = min(candidates, key=lambda r: _eval(r, compute_grad=False)[0])
        opt2 = optimize.minimize(
            _eval_opt,
            r_grid,
            jac=True,
            method="L-BFGS-B",
            bounds=rho_bounds,
            options={"ftol": 1e-14, "gtol": 1e-10},
        )
        n_starts += 1
        if opt2.fun < opt.fun:
            opt = opt2
    for _ in range(4):
        outward_lo = (opt.x <= lo + 0.1) & (opt.jac > 1e-8)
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
        if opt_new.fun < opt.fun:
            opt = opt_new
        else:
            break
    opt_x = opt.x.copy()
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
    outward_lo = (opt.x <= lo + 0.1) & (opt.jac > 1e-6)
    warn_outward = bool(np.any(outward_lo) or (not opt.success and at_lower_bound))
    best_score, best_coef, best_H_inv, best_rss, best_scale, best_edf = _eval(
        opt.x, compute_details=True
    )
    best_sp = list(sp_vals)
    for i, idx in enumerate(free_indices):
        best_sp[idx] = float(np.exp(opt.x[i]))
    return (
        opt_x, best_score, best_coef, best_H_inv, best_rss,
        best_scale, best_edf, best_sp, opt_updates, warn_outward,
    )


def _assess_fit_degeneracy(
    y_work: np.ndarray,
    weights: Optional[np.ndarray],
    n: int,
    n_obs: int,
    best_rss_out: float,
    total_edf: float,
    known_scale: Optional[float],
    R: np.ndarray,
    H_final: np.ndarray,
    p: int,
    compute_inference: bool,
    optimizer_info: Dict[str, Any],
) -> Tuple[bool, bool, bool, float]:
    """Detect constant response, zero scale, saturation, and rank/collinearity issues."""
    eps = np.finfo(float).eps
    active_mask = weights > 0 if weights is not None else np.ones(n, dtype=bool)
    y_active = y_work[active_mask]
    if y_active.size:
        y_max = float(np.max(np.abs(y_active)))
        constant_response = bool(
            np.ptp(y_active) <= eps * max(y_max, np.finfo(float).tiny)
        )
    else:
        constant_response = False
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
    known_scale: Optional[float],
    free_indices: List[int],
    opt_x: Optional[np.ndarray],
    scale_val: float,
    best_scale: float,
    zero_scale: bool,
    best_coef: np.ndarray,
    best_H_inv: np.ndarray,
    best_sp: List[float],
    pen: Dict[str, Any],
    RtR: np.ndarray,
    Vp: np.ndarray,
    S_final: np.ndarray,
    edf1_per_coef: np.ndarray,
    _eval: Any,
    optimizer_info: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute edf2/Vc and the outer criterion Hessian (stored in optimizer_info)."""
    edf2_per_coef = None
    vc_cov = None
    hess_aug = None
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
    elif opt_x is not None and free_indices:
        n_free = len(free_indices)
        hess = np.zeros((n_free, n_free), dtype=float)
        step = 1e-5 * np.maximum(1.0, np.abs(opt_x))
        for i in range(n_free):
            xp = opt_x.copy()
            xm = opt_x.copy()
            xp[i] += step[i]
            xm[i] -= step[i]
            gp = _eval(xp, compute_grad=True)[1]
            gm = _eval(xm, compute_grad=True)[1]
            hess[:, i] = (gp - gm) / (2.0 * step[i])
        hess = 0.5 * (hess + hess.T)
        if np.all(np.isfinite(hess)):
            optimizer_info["hessian_positive_definite"] = bool(
                np.all(np.linalg.eigvalsh(hess) > 0.0)
            )
            optimizer_info["hess"] = hess.copy()
    return edf2_per_coef, vc_cov


def fit_wood_engine(
    X: np.ndarray,
    y: np.ndarray,
    S_list: List[np.ndarray],
    sp_fixed: Optional[List[Optional[float]]] = None,
    method: str = "REML",
    gamma: float = 1.0,
    coef_slices: Optional[List[Tuple[int, int]]] = None,
    weights: Optional[np.ndarray] = None,
    compute_inference: bool = True,
    sp_opt: Optional[List[float]] = None,
    offset: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
    _qr_cache: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
) -> Dict[str, Any]:
    """Fit GAM using Wood (2011) REML or GCV criteria and compute full statistics.

    ``offset`` is a fixed additive linear-predictor offset; for Gaussian
    identity it is equivalent to fitting ``y - offset`` while keeping raw
    ``y`` for mgcv's adjusted R^2 denominator.
    """
    n, p = X.shape
    method = _normalize_wood_method(method)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive.")

    y_raw = np.asarray(y, dtype=float)
    if offset is not None:
        off = np.asarray(offset, dtype=float).ravel()
        if len(off) != n:
            raise ValueError(f"offset length ({len(off)}) must match n_samples ({n}).")
        if not np.all(np.isfinite(off)):
            raise ValueError("offset must be finite.")
        y_work = y_raw - off
    else:
        y_work = y_raw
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
    n_pens = pen["n_pens"]
    sp_vals = pen["sp_vals"]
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

    optimizer_info: Dict[str, Any] = {
        "success": True,
        "nit": 0,
        "nfev": 0,
        "grad_norm": 0.0,
        "hessian_positive_definite": None,
        "at_lower_bound": False,
        "at_upper_bound": False,
        "n_starts": 0,
        "message": "fixed smoothing parameters",
        "grad": None,
        "hess": None,
    }
    opt_x: Optional[np.ndarray] = None
    if len(free_indices) == 0:
        best_score, best_coef, best_H_inv, best_rss, _, best_edf = _eval(
            np.zeros(0), compute_details=True
        )
        best_scale = best_rss / max(n_obs - best_edf, 1)
        best_sp = sp_vals
    elif (
        sp_opt is not None
        and len(sp_opt) == n_pens
        and all(
            sp_opt[idx] is not None and np.isfinite(sp_opt[idx]) and sp_opt[idx] > 0.0
            for idx in free_indices
        )
    ):
        rho_opt = np.log(
            np.array([sp_opt[idx] / w_scale for idx in free_indices], dtype=float)
        )
        opt_x = rho_opt.copy()
        best_score, best_coef, best_H_inv, best_rss, best_scale, best_edf = _eval(
            rho_opt, compute_details=True
        )
        best_sp = list(sp_vals)
        for idx in free_indices:
            best_sp[idx] = float(sp_opt[idx] / w_scale)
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

    # mgcv reports scale.est = RSS/(n - edf): REML/ML use total rows, GCV/UBRE
    # use positive-weight rows; known scale fixes the residual variance.
    if known_scale is not None:
        scale_val = known_scale
    else:
        n_scale = n if method in ("REML", "ML") else n_obs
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
    S_final = np.zeros((p, p), dtype=float)
    S_unit = np.zeros((p, p), dtype=float)
    for (s0, s1), sub, l_val in zip(pen_bounds, pen_sub, best_sp):
        if s1 > s0:
            S_final[s0:s1, s0:s1] += l_val * sub
            if l_val > 0.0:
                s_norm = float(np.max(np.abs(sub)))
                if s_norm > 0.0:
                    S_unit[s0:s1, s0:s1] += sub / s_norm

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
                edf_per_term = [
                    float(np.sum(edf_per_coef[s0:s1])) for s0, s1 in coef_slices
                ]
                if constant_response:
                    f_stat_per_term = [0.0] * len(coef_slices)
                    p_values_per_term = [1.0] * len(coef_slices)
                else:
                    f_stat_per_term = [float("nan")] * len(coef_slices)
                    p_values_per_term = [float("nan")] * len(coef_slices)
                ref_df_per_term = [0.0] * len(coef_slices)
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

    if zero_scale:
        scale_out = 0.0
        Vp = np.zeros_like(Vp)
        Ve = np.zeros_like(Ve)
        se = np.zeros_like(se)
        if vc_cov is not None:
            vc_cov = np.zeros_like(vc_cov)
    elif is_saturated:
        scale_out = float("nan")
        Vp = np.full_like(Vp, np.nan)
        Ve = np.full_like(Ve, np.nan)
        se = np.full_like(se, np.nan)
        if vc_cov is not None:
            vc_cov = np.full_like(vc_cov, np.nan)
    else:
        scale_out = scale_val * w_scale

    if reported_method in ("REML", "ML"):
        score_out = best_score
        gcv_denom = n_obs - gamma * total_edf
        gcv_score = (
            (n_obs * best_rss_out) / (gcv_denom**2)
            if gcv_denom > 0.0
            else float(np.inf)
        )
    elif reported_method == "UBRE":
        score_out = best_score * w_scale
        gcv_score = score_out
    else:
        gcv_denom = n_obs - gamma * total_edf
        score_out = (
            (n_obs * best_rss_out) / (gcv_denom**2)
            if gcv_denom > 0.0
            else float(np.inf)
        )
        gcv_score = score_out
    if constant_response and known_scale is None:
        score_out = 0.0
        gcv_score = 0.0

    return {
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
