"""Wood (2013) approximate smooth-term significance test, a port of mgcv's ``testStat``."""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import integrate, stats


def _liu2(x: float, lam: np.ndarray, df: np.ndarray) -> float:
    """Liu-Tang-Zhang (2009) moment-matching fallback used by mgcv::psum.chisq."""
    lh = lam * df
    mu_q = float(np.sum(lh))
    lh = lh * lam
    c2 = float(np.sum(lh))
    lh = lh * lam
    c3 = float(np.sum(lh))
    if c2 <= 0.0:
        return 1.0 if x <= mu_q else 0.0
    s1 = c3 / c2**1.5
    t = (x - mu_q) / np.sqrt(2.0 * c2)
    if c3 == 0.0 or s1 == 0.0:
        return float(stats.norm.sf(t))
    a, df_liu = 1.0 / abs(s1), c2**3 / c3**2
    q = (t if s1 >= 0 else -t) * np.sqrt(2.0) * a + df_liu
    sf = stats.chi2.sf(q, df_liu)
    return float(sf if s1 >= 0 else 1.0 - sf)


def _psum_chisq(x: float, lam: np.ndarray, df: np.ndarray) -> float:
    """P(sum_j lam_j * chisq_{df_j} > x) via Imhof inversion (mgcv uses Davies, same quantity).

    The characteristic-function integral is evaluated with oscillatory
    quadrature (weighted sin/cos tail) for stability in small tails; if
    quadrature fails or cancellation dominates, falls back to the Liu et al.
    ``_liu2`` approximation (as mgcv does on Davies failure).
    """
    lam, df = np.asarray(lam, float), np.asarray(df, float)
    if not np.isfinite(x) or not np.all(np.isfinite(lam)):
        return 0.0 if (np.isposinf(x) or np.any(np.isneginf(lam))) else 1.0
    scale = float(np.sum(df * np.abs(lam)) + abs(x))
    if scale == 0.0:
        return 1.0
    if not np.isfinite(scale):
        return 0.0 if (x > 0.0 or np.any(lam < 0.0)) else 1.0
    lam, x = lam / scale, x / scale
    u_lam, inv = np.unique(lam, return_inverse=True)
    u_df = np.bincount(inv, weights=df)
    pairs = [(float(lam_i), float(d)) for lam_i, d in zip(u_lam, u_df) if d != 0.0]
    if not pairs:
        return 1.0 if x < 0.0 else 0.0
    if x <= 0.0 and all(lam_i >= 0.0 for lam_i, _ in pairs):
        return 1.0
    if x > 0.0 and all(lam_i <= 0.0 for lam_i, _ in pairs):
        return 0.0
    atan, log1p, sin, cos, exp = math.atan, math.log1p, math.sin, math.cos, math.exp

    def integrand(u: float) -> float:
        if u == 0.0:
            return 0.5 * (sum(d * lam_i for lam_i, d in pairs) - x)
        theta = -0.5 * x * u
        log_rho = 0.0
        for lam_i, d in pairs:
            lu = lam_i * u
            theta += 0.5 * d * atan(lu)
            log_rho += d * log1p(lu * lu)
        return sin(theta) * exp(-0.25 * log_rho) / u

    a = 0.5 * x
    use_weighted = x > 0.0 and abs(a) > 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if use_weighted:
            const = 0.25 * math.pi * sum(
                d * (1.0 if lam_i > 0.0 else (-1.0 if lam_i < 0.0 else 0.0))
                for lam_i, d in pairs
            )

            def parts(u: float) -> tuple[float, float]:
                phi = const
                log_rho = 0.0
                for lam_i, d in pairs:
                    lu = lam_i * u
                    phi += 0.5 * d * (
                        atan(lu)
                        - (
                            0.5 * math.pi
                            if lam_i > 0.0
                            else (-0.5 * math.pi if lam_i < 0.0 else 0.0)
                        )
                    )
                    log_rho += d * log1p(lu * lu)
                return phi, log_rho

            def amp_sin(u: float) -> float:
                phi, log_rho = parts(u)
                return exp(-0.25 * log_rho) / u * sin(phi)

            def amp_cos(u: float) -> float:
                phi, log_rho = parts(u)
                return exp(-0.25 * log_rho) / u * cos(phi)

            v0, e0 = integrate.quad(
                integrand, 0.0, 1.0, limit=200, epsabs=1e-14, epsrel=1e-12
            )
            v1, e1 = integrate.quad(
                amp_sin, 1.0, np.inf, weight="cos", wvar=a,
                limit=300, epsabs=1e-14, epsrel=1e-12,
            )
            v2, e2 = integrate.quad(
                amp_cos, 1.0, np.inf, weight="sin", wvar=a,
                limit=300, epsabs=1e-14, epsrel=1e-12,
            )
            val = v0 + v1 - v2
            err_p = (e0 + e1 + e2) / math.pi
        else:
            val, err = integrate.quad(
                integrand, 0.0, np.inf, limit=2000,
                epsabs=1e-14, epsrel=1e-12,
            )
            err_p = err / math.pi
    if not (np.isfinite(val) and np.isfinite(err_p)) or err_p > 1e-6:
        return float(np.clip(_liu2(x, lam, df), 0.0, 1.0))
    p = 0.5 + val / math.pi
    if p <= max(3.0 * err_p, 0.0) and p < 1e-8:
        return float(np.clip(_liu2(x, lam, df), 0.0, 1.0))
    return float(np.clip(p, 0.0, 1.0))

def _mroot_t(A: np.ndarray) -> np.ndarray:
    ev, U = np.linalg.eigh(0.5 * (A + A.T))
    if len(ev) == 0 or ev[-1] <= 0.0:
        return np.zeros((0, A.shape[0]))
    pos = ev > ev[-1] * np.finfo(float).eps
    return np.sqrt(ev[pos])[:, None] * U[:, pos].T


def _tail_r(mat: np.ndarray, q: int) -> np.ndarray:
    """Extract bottom-right (q, q) block of upper-triangular QR factor, zero-padding if m < p."""
    R_qr = np.linalg.qr(mat, mode="r")
    off = mat.shape[1] - q
    sub = R_qr[off:, off:]
    if sub.shape[0] == q:
        return sub
    Rm = np.zeros((q, q), dtype=float)
    Rm[: sub.shape[0], :] = sub
    return Rm


def wood_re_test(
    coef: np.ndarray,
    R: np.ndarray,
    S_total: np.ndarray,
    Vp: np.ndarray,
    scale: float,
    start: int,
    end: int,
    res_df: float = -1.0,
    other_re_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (stat, pval, rank) for zero-null-space smooths (re, ts, cs, cc, cp), following mgcv::reTest."""
    p, q = len(coef), end - start
    if other_re_mask is None or not np.any(other_re_mask):
        cols = [j for j in range(p) if j < start or j >= end] + list(range(start, end))
        LRB = np.vstack([R, _mroot_t(S_total)])[:, cols]
        Rm = _tail_r(LRB, q)
        L_R = R
    else:
        keep = ~other_re_mask
        R1, R2 = R[:, keep], R[:, other_re_mask]
        S1 = S_total[np.ix_(keep, keep)]
        S2 = S_total[np.ix_(other_re_mask, other_re_mask)]
        ev2, U2 = np.linalg.eigh(0.5 * (S2 + S2.T))
        pos2 = ev2 > ev2[-1] * np.finfo(float).eps ** 0.8
        S2_half = np.where(pos2, 1.0 / np.sqrt(np.maximum(ev2, 1e-300)), 0.0)[:, None] * U2.T
        A = S2_half @ R2.T
        L = np.linalg.qr(np.vstack([np.eye(R.shape[0]), A]), mode="r")
        tk = np.zeros(p, dtype=bool)
        tk[start:end] = True
        tk = tk[keep]
        cols = list(np.where(~tk)[0]) + list(np.where(tk)[0])
        LRB = np.vstack([L @ R1, _mroot_t(S1)])[:, cols]
        Rm = _tail_r(LRB, q)
        L_R = L @ R

    d = Rm @ coef[start:end]
    d_ss = float(np.sum(d**2))
    if scale <= 0.0:
        return (0.0, 1.0, float(q)) if d_ss == 0.0 else (float(np.inf), 0.0, float(q))
    with np.errstate(over="ignore", invalid="ignore"):
        stat = float(d_ss / scale)
        if not np.isfinite(stat):
            return float(np.inf), 0.0, float(q)
        A_ev = (L_R @ (Vp[:, start:end] @ Rm.T)) / scale
        if not np.all(np.isfinite(A_ev)):
            return float(np.inf), 0.0, float(q)
        ev = np.linalg.svd(A_ev, compute_uv=False) ** 2
    if not np.all(np.isfinite(ev)):
        return float(np.inf), 0.0, float(q)
    rank = int(np.sum(ev > ev[0] * np.finfo(float).eps ** 0.8)) if len(ev) and ev[0] > 0 else q
    if res_df > 0:
        k0 = max(1, round(res_df))
        pval = _psum_chisq(0.0, np.append(ev, -stat / k0), np.append(np.ones(len(ev)), k0))
    else:
        pval = _psum_chisq(stat, ev, np.ones(len(ev)))
    return stat, float(np.clip(pval, 0.0, 1.0)) if np.isfinite(pval) else 0.0, float(rank)


def wood_test_stat(
    p: np.ndarray, X: np.ndarray, V: np.ndarray, rank: float, res_df: float = -1.0
) -> tuple[float, float, float]:
    """Return (stat, pval, rank) for H0: smooth term == 0, following mgcv::testStat(type=0).

    ``X`` is the (weighted) design block of the term, ``V`` its Bayesian covariance block,
    ``rank`` the (fractional) reference df (edf1), ``res_df`` the residual df (<= 0 if the scale is known).
    """
    R = np.linalg.qr(X, mode="r")
    V = R @ V @ R.T
    V = 0.5 * (V + V.T)
    ev, U = np.linalg.eigh(V)
    ev, U = ev[::-1], U[:, ::-1]
    if ev.size == 0 or ev[0] <= 0.0:
        Rp = R @ p
        if Rp.size > 0 and float(np.dot(Rp, Rp)) > 0.0:
            r_out = min(float(rank), float(len(Rp))) if rank > 0.0 else float(len(Rp))
            return float(np.inf), 0.0, r_out
        return 0.0, 1.0, 0.0
    ev_scale = float(ev[0])
    ev = ev / ev_scale
    siv = np.where(U[0] == 0, 1.0, np.sign(U[0]))
    U = U * siv

    k = max(0, int(np.floor(rank)))
    nu = abs(rank - k)
    k1 = k + 1 if nu > 0 else k
    r_est = int(np.sum(ev > ev[0] * np.finfo(float).eps ** 0.9))
    if r_est < k1:
        k1 = k = r_est
        nu, rank = 0.0, float(r_est)
    if k1 == 0:
        return 0.0, 1.0, 0.0

    vec = U[:, :k1] if k1 < U.shape[1] else U
    if nu > 0 and k > 0:
        if k > 1:
            vec[:, : k - 1] = vec[:, : k - 1] / np.sqrt(ev[: k - 1])
        b12 = np.sqrt(max(0.5 * nu * (1 - nu), 0.0))
        B = np.array([[1.0, b12], [b12, nu]])
        D = np.diag(ev[k - 1 : k1] ** -0.5)
        B = D @ B @ D
        w, Ev = np.linalg.eigh(B)
        rB = Ev @ np.diag(np.sqrt(np.maximum(w, 0.0))) @ Ev.T
        vec1 = vec.copy()
        vec1[:, k - 1 : k1] = vec[:, k - 1 : k1] @ (rB @ np.diag([-1.0, 1.0])).T
        vec[:, k - 1 : k1] = vec[:, k - 1 : k1] @ rB.T
    else:
        vec = vec / np.sqrt(ev[0] if k == 0 else ev[:k])
        vec1 = vec
        if k == 1:
            rank = 1.0

    Rp = (R @ p) / np.sqrt(ev_scale)
    with np.errstate(over="ignore"):
        d = float(np.sum((vec.T @ Rp) ** 2))
        d1 = float(np.sum((vec1.T @ Rp) ** 2))
    if np.isposinf(d) and np.isposinf(d1):
        return d, 0.0, float(rank)

    pval = 2.0
    rank1 = rank
    if nu > 0:
        if k1 == 1:
            rank1 = 1.0
            val = np.array([1.0])
        else:
            val = np.ones(k1)
            rp = nu + 1
            val[k - 1] = (rp + np.sqrt(rp * (2 - rp))) / 2
            val[k1 - 1] = rp - val[k - 1]
        if res_df <= 0:
            pval = 0.5 * (_psum_chisq(d, val, np.ones(k1)) + _psum_chisq(d1, val, np.ones(k1)))
        else:
            k0 = max(1, round(res_df))
            lam_df = np.append(np.ones(len(val)), k0)
            pval = 0.5 * sum(
                _psum_chisq(0.0, np.append(val, -dd / k0), lam_df) for dd in (d, d1)
            )
    if not np.isfinite(pval) or pval > 1:
        if res_df <= 0:
            pval = 0.5 * (stats.chi2.sf(d, rank1) + stats.chi2.sf(d1, rank1))
        else:
            pval = 0.5 * (stats.f.sf(d / rank1, rank1, res_df) + stats.f.sf(d1 / rank1, rank1, res_df))
    return d, float(np.clip(pval, 0.0, 1.0)) if np.isfinite(pval) else 0.0, float(rank)
