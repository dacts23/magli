"""Shared linear-algebra, Kronecker, QR, and fit-summary math helpers."""

from __future__ import annotations

import numpy as np
from scipy import linalg


def _khatri_rao(marginals: list[np.ndarray]) -> np.ndarray:
    """Row-wise Kronecker (Khatri-Rao) product of marginal basis matrices."""
    n = marginals[0].shape[0]
    result = marginals[0]
    for B_next in marginals[1:]:
        result = (result[:, :, None] * B_next[:, None, :]).reshape(
            n, result.shape[1] * B_next.shape[1]
        )
    return result


def _kron_blocks(matrices: list[np.ndarray]) -> list[np.ndarray]:
    """Lift each marginal matrix M_i into the tensor space I_pre kron M_i kron I_post."""
    sizes = [m.shape[0] for m in matrices]
    blocks = []
    for i, M_i in enumerate(matrices):
        I_pre = np.eye(int(np.prod(sizes[:i])))
        I_post = np.eye(int(np.prod(sizes[i + 1 :])))
        blocks.append(np.kron(np.kron(I_pre, M_i), I_post))
    return blocks


def _kron_sum(penalties: list[np.ndarray]) -> np.ndarray:
    """Kronecker sum: sum_i I_0 kron ... kron P_i kron ... kron I_{d-1}."""
    total = int(np.prod([p.shape[0] for p in penalties]))
    return sum(_kron_blocks(penalties), np.zeros((total, total)))


def _qr_compress(
    X_w: np.ndarray, y_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compress weighted (X_w, y_w) to (R, Q^T y_w, orthogonal residual SS)."""
    n, p = X_w.shape
    if n > p:
        A = np.column_stack([X_w, y_w])
        R_aug = linalg.qr(A, mode="r", overwrite_a=True, check_finite=False)[0]
        R_top = R_aug[: p + 1, : p + 1].copy()
        return R_top[:p, :p], R_top[:p, p], float(R_top[p, p] ** 2)
    Q, R = np.linalg.qr(X_w)
    qty = Q.T @ y_w
    r_orth = y_w - Q @ qty
    return R, qty, float(np.dot(r_orth, r_orth))


def _is_constant_response(
    y_work: np.ndarray, weights: np.ndarray | None
) -> bool:
    """Return True when active (positive-weight) responses are constant up to float eps."""
    active_mask = weights > 0 if weights is not None else np.ones(len(y_work), dtype=bool)
    y_active = y_work[active_mask]
    if not y_active.size:
        return False
    y_max = float(np.max(np.abs(y_active)))
    return bool(
        np.ptp(y_active) <= np.finfo(float).eps * max(y_max, np.finfo(float).tiny)
    )


def _gcv_score(n_obs: int, rss: float, edof: float, gamma: float) -> float:
    """Compute GCV score (n * rss) / (n - gamma * edof)^2, or inf when denominator <= 0."""
    denom = n_obs - gamma * edof
    return (n_obs * rss) / (denom**2) if denom > 0.0 else float(np.inf)


def _fit_summary_stats(
    y: np.ndarray,
    y_hat: np.ndarray,
    weights: np.ndarray | None,
    rss: float,
    edf: float,
    *,
    n_total: int | None = None,
    y_rsq: np.ndarray | None = None,
) -> tuple[float, float, float, float, int]:
    """Compute null deviance, deviance explained, adjusted R^2, log-weight sum, and n.

    ``y`` is the working response for residuals/null deviance (``y - offset``
    when an offset is present); ``y_rsq`` optionally supplies the raw response
    used for mgcv's adjusted R^2 denominator.
    """
    if weights is not None:
        mask = weights > 0
        w_pos = weights[mask]
        y_pos = y[mask]
        y_hat_pos = y_hat[mask]
        n_obs = int(np.sum(mask))
        y_mean = float(np.average(y_pos, weights=w_pos))
        null_deviance = float(np.sum(w_pos * (y_pos - y_mean) ** 2))
        log_w_sum = float(np.sum(np.log(w_pos)))
        w_sqrt = np.sqrt(w_pos)
        y0_w = w_sqrt * (y_pos - y_mean)
        res_w = w_sqrt * (y_pos - y_hat_pos)
        if y_rsq is not None:
            yr_pos = y_rsq[mask]
            yr_mean = float(np.average(yr_pos, weights=w_pos))
            y0_rsq = w_sqrt * (yr_pos - yr_mean)
        else:
            y0_rsq = y0_w
    else:
        n_obs = len(y)
        y0_w = y - float(np.mean(y))
        null_deviance = float(np.sum(y0_w**2))
        log_w_sum = 0.0
        res_w = y - y_hat
        y0_rsq = y_rsq - float(np.mean(y_rsq)) if y_rsq is not None else y0_w

    n_count = n_total if n_total is not None else n_obs
    dev_explained = (
        float(1.0 - rss / null_deviance)
        if null_deviance > 0.0
        else float("nan")
    )
    var_y0 = float(np.var(y0_rsq))
    r_sq_adj = (
        1.0 - (float(np.var(res_w)) * (n_count - 1)) / (var_y0 * max(n_count - edf, 1.0))
        if var_y0 > 0.0
        else 0.0
    )
    return null_deviance, dev_explained, r_sq_adj, log_w_sum, n_count
