"""Penalized linear algebra and REML/ML/GCV/UBRE criterion evaluation for Wood (2011) GAMs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg

from .._linalg import _qr_compress


def _weighted_qr(
    X: np.ndarray,
    y_work: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compress (optionally weighted) design matrix and working response via QR."""
    if weights is not None:
        w_scale = float(np.mean(weights[weights > 0]))
        w_sqrt = np.sqrt(weights / w_scale)
        return _qr_compress(X * w_sqrt[:, None], y_work * w_sqrt)
    return _qr_compress(X, y_work)


def _eigh_pinv_solve(
    H: np.ndarray, Xty: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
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
            np.sum(np.log(ev_pos))
            + 2.0 * np.sum(np.log(np.maximum(np.abs(np.diag(R_d)), np.finfo(float).tiny)))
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
) -> tuple[np.ndarray, float, np.ndarray | None, bool, np.ndarray | None]:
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


def _setup_penalties(
    S_list: list[np.ndarray],
    sp_fixed: list[float | None] | None,
    p: int,
) -> dict[str, Any]:
    """Extract active penalty blocks, ranks, overlap groups, and null-space dimension M_p."""
    n_pens = len(S_list)
    sp_vals = [1.0] * n_pens
    free_indices: list[int] = []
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
    pen_bounds: list[tuple[int, int]] = []
    pen_sub: list[np.ndarray] = []
    pen_sqrt: list[np.ndarray] = []
    pen_U: list[np.ndarray] = []
    rank_S_list: list[int] = []
    log_det_const: list[float] = []
    supports: list[np.ndarray] = []
    active: list[bool] = []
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

    overlap_groups: list[tuple[list[int], int, dict[int, np.ndarray]]] = []
    overlap_U: list[tuple[int, int, np.ndarray]] = []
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


def _overlap_log_det_and_grad(
    grp: list[int],
    r_dim: int,
    proj_subs: dict[int, np.ndarray],
    current_sp: list[float],
    compute_grad: bool,
    compute_hess: bool = False,
) -> tuple[float, dict[int, float], dict[tuple[int, int], float]]:
    """Wood (2011) Appendix B similarity transform for log|sum lam_i S_i| and derivatives."""
    items = sorted(
        grp,
        key=lambda g_i: current_sp[g_i] * float(np.max(np.abs(proj_subs[g_i]))),
        reverse=True,
    )
    Q = np.eye(r_dim, dtype=float)
    start = 0
    clean_blocks: dict[int, int] = {}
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
    P_rots: dict[int, np.ndarray] = {}
    for g_i in items:
        P_rot = Q.T @ proj_subs[g_i] @ Q
        cut = clean_blocks[g_i]
        if cut < r_dim:
            P_rot[cut:, :] = 0.0
            P_rot[:, cut:] = 0.0
        P_rots[g_i] = P_rot
        S_rot += current_sp[g_i] * P_rot
    S_rot = 0.5 * (S_rot + S_rot.T)

    ldS: float | None = None
    S_inv_rot: np.ndarray | None = None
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

    dlogS_map: dict[int, float] = {}
    d2logS_map: dict[tuple[int, int], float] = {}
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
) -> tuple[float, np.ndarray | None]:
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


def _penalty_log_det_and_grad(
    pen: dict[str, Any],
    current_sp: list[float],
    compute_grad: bool,
) -> tuple[float, dict[int, float]]:
    """Compute penalty log-determinant and overlap-group derivatives wrt log-sp."""
    rank_S_list = pen["rank_S_list"]
    log_det_const = pen["log_det_const"]
    active = pen["active"]
    overlapping = pen["overlapping"]
    log_det_S = sum(
        rank_S_list[i] * np.log(current_sp[i]) + log_det_const[i]
        for i in range(pen["n_pens"])
        if active[i] and not overlapping[i]
    )
    dlogS_overlap: dict[int, float] = {}
    for grp, r_dim, proj_subs in pen["overlap_groups"]:
        ld_grp, dlogS_grp, _ = _overlap_log_det_and_grad(
            grp, r_dim, proj_subs, current_sp, compute_grad
        )
        log_det_S += ld_grp
        dlogS_overlap.update(dlogS_grp)
    return float(log_det_S), dlogS_overlap


def _assemble_penalty(
    pen_bounds: list[tuple[int, int]],
    pen_sub: list[np.ndarray],
    sp_vals: list[float],
    p: int,
    active: list[bool] | None = None,
) -> np.ndarray:
    """Assemble full penalty matrix ``S_total`` from active blocks and smoothing parameters."""
    S_total = np.zeros((p, p), dtype=float)
    flags = [True] * len(pen_bounds) if active is None else active
    for is_act, (s0, s1), sub, l_val in zip(flags, pen_bounds, pen_sub, sp_vals):
        if is_act and s1 > s0 and l_val > 0.0:
            S_total[s0:s1, s0:s1] += l_val * sub
    return S_total


def _penalty_energy(
    coef: np.ndarray,
    pen: dict[str, Any],
    sp_vals: list[float],
) -> float:
    """Evaluate ``coef' S_lambda coef`` via ``pen_sqrt`` factors to avoid cancellation at high sp."""
    total = 0.0
    for is_act, (s0, s1), sqrt_s, l_val in zip(
        pen["active"], pen["pen_bounds"], pen["pen_sqrt"], sp_vals
    ):
        if is_act and s1 > s0 and l_val > 0.0 and sqrt_s.shape[0] > 0:
            total += l_val * float(np.sum((sqrt_s @ coef[s0:s1]) ** 2))
    return total


def _reml_score_and_grad(
    Dp: float,
    log_det_H: float,
    n_obs: int,
    log_w_sum: float,
    current_sp: list[float],
    coef: np.ndarray,
    H_inv: np.ndarray | None,
    pen: dict[str, Any],
    compute_grad: bool,
    gamma: float = 1.0,
    method: str = "REML",
    known_scale: float | None = None,
    H_logdet_inv: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray | None]:
    """Evaluate REML or ML objective and optional gradient wrt log smoothing parameters."""
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    pen_sqrt = pen["pen_sqrt"]
    rank_S_list = pen["rank_S_list"]
    overlapping = pen["overlapping"]

    mp = pen["M_p"]
    if method == "ML":
        log_df = max(n_obs / gamma, 1.0)
    else:
        log_df = max(n_obs / gamma - mp, 1.0)
    scale_df = gamma * log_df
    if known_scale is None:
        scale_est = max(Dp / scale_df, np.finfo(float).tiny)
    else:
        scale_est = max(float(known_scale), np.finfo(float).tiny)
    log_det_S, dlogS_overlap = _penalty_log_det_and_grad(pen, current_sp, compute_grad)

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


def _pearson_phi_floor(
    raw_ss: float, Dp: float, denom_p: float, w_max: float = 1.0
) -> tuple[float, bool]:
    """Return Pearson scale ``phi`` with ``1e-150`` floor fallback matching P-REML/P-ML."""
    phi_floor = max(1e-150, w_max / 1e150)
    raw_phi = raw_ss / denom_p
    if raw_phi <= phi_floor:
        return max(Dp / denom_p, phi_floor), True
    return raw_phi, False


def _preml_score_and_grad(
    Dp: float,
    rss: float,
    log_det_H: float,
    n_obs: int,
    log_w_sum: float,
    current_sp: list[float],
    coef: np.ndarray,
    RtR: np.ndarray,
    Xty: np.ndarray,
    H_inv: np.ndarray | None,
    pen: dict[str, Any],
    compute_grad: bool,
    method: str = "P-REML",
    H_logdet_inv: np.ndarray | None = None,
    c: np.ndarray | None = None,
    lower: bool = False,
) -> tuple[float, float, np.ndarray | None]:
    """Evaluate Pearson-scale P-REML or P-ML objective and optional gradient wrt log-sp."""
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    pen_sqrt = pen["pen_sqrt"]
    rank_S_list = pen["rank_S_list"]
    overlapping = pen["overlapping"]

    mp = pen["M_p"]
    reml_ind = 1.0 if method == "P-REML" else 0.0
    # mgcv:::gam.fit3 divides Pearson SS by (n_obs - M_p) for both P-REML and P-ML.
    denom_p = max(float(n_obs - mp), 1.0)
    phi, is_floored = _pearson_phi_floor(rss, Dp, denom_p)
    log_df = max(float(n_obs) - reml_ind * float(mp), 1.0)

    log_det_S, dlogS_overlap = _penalty_log_det_and_grad(pen, current_sp, compute_grad)

    score = (
        0.5 * Dp / phi
        + 0.5 * log_df * np.log(2.0 * np.pi * phi)
        + 0.5 * log_det_H
        - 0.5 * log_det_S
        - 0.5 * log_w_sum
    )
    grad = np.zeros(len(free_indices), dtype=float) if compute_grad else None
    H_trace = H_inv if H_logdet_inv is None else H_logdet_inv
    if compute_grad and H_trace is not None and grad is not None:
        if is_floored:
            res_grad_vec = None
        elif H_inv is not None:
            res_grad_vec = H_inv @ (RtR @ coef - Xty)
        elif c is not None:
            res_grad_vec = linalg.cho_solve((c, lower), RtR @ coef - Xty, check_finite=False)
        else:
            res_grad_vec = None
        dscore_dphi = (0.5 * log_df / phi - 0.5 * Dp / (phi**2)) if not is_floored else 0.0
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
            g_val = 0.5 * dDp / phi + 0.5 * (dlogH - dlogS)
            if res_grad_vec is not None:
                drss = -2.0 * lam_i * float(res_grad_vec[s0:s1] @ (sub @ b_sub))
                g_val += (drss / denom_p) * dscore_dphi
            grad[k_i] = g_val
    return score, phi, grad


def _gcv_score_and_grad(
    R: np.ndarray,
    RtR: np.ndarray,
    Xty: np.ndarray,
    coef: np.ndarray,
    rss: float,
    n_obs: int,
    gamma: float,
    current_sp: list[float],
    c: np.ndarray | None,
    lower: bool,
    H_inv: np.ndarray | None,
    pen: dict[str, Any],
    eye_p: np.ndarray,
    compute_grad: bool,
    known_scale: float | None = None,
) -> tuple[float, float, float, np.ndarray | None, np.ndarray | None]:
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
    pen: dict[str, Any],
    eye_p: np.ndarray,
    compute_details: bool = False,
    compute_grad: bool = False,
    known_scale: float | None = None,
) -> Any:
    """Evaluate REML/ML/GCV/UBRE objective (and gradient or fit details) at log-sp rho_vec."""
    p = RtR.shape[0]
    free_indices = pen["free_indices"]
    pen_bounds = pen["pen_bounds"]
    pen_sub = pen["pen_sub"]
    active = pen["active"]

    current_sp = list(pen["sp_vals"])
    for i, idx in enumerate(free_indices):
        current_sp[idx] = float(np.exp(rho_vec[i]))

    S_total = _assemble_penalty(pen_bounds, pen_sub, current_sp, p, active=active)
    H = RtR + S_total
    coef, log_det_H, c, lower, H_inv = _solve_penalized_system(
        H, Xty, eye_p, need_inv=(compute_details or (compute_grad and method not in ("ML", "P-ML")))
    )

    r_diff = qty - R @ coef
    rss = max(0.0, ss_orth + float(r_diff @ r_diff))
    Dp = rss + _penalty_energy(coef, pen, current_sp)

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
    elif method in ("P-REML", "P-ML"):
        if method == "P-ML":
            log_det_H_eff, H_logdet_inv = _ml_range_logdet_and_inv(
                H, pen["U_range"], need_inv=compute_grad
            )
        else:
            log_det_H_eff, H_logdet_inv = log_det_H, None
        score, scale_est, grad = _preml_score_and_grad(
            Dp, rss, log_det_H_eff, n_obs, log_w_sum, current_sp, coef, RtR, Xty,
            H_inv, pen, compute_grad, method=method, H_logdet_inv=H_logdet_inv,
            c=c, lower=lower,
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
