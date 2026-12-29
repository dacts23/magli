"""Basis constructors and constraint absorption following Wood (2011, 2017).

Supported basis types:
- 'tp': Thin plate regression splines (default in Wood backend)
- 'ts': Thin plate regression splines with shrinkage
- 'cr': Cubic regression splines (knots at quantiles, natural boundaries)
- 'cs': Cubic regression splines with shrinkage
- 'cc': Cyclic cubic regression splines (Lancaster & Salkauskas)
- 'ps': P-splines (B-splines with discrete difference penalties)
- 'cp': Cyclic P-splines
- 'bs': B-splines with integrated derivative penalties
- 're': Random effects / ridge penalties
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy import linalg
from scipy.interpolate import BSpline
from scipy.sparse.linalg import ArpackError, eigsh
from scipy.spatial.distance import cdist
from scipy.special import gamma as sp_gamma

from .._terms import _match_levels
from .._validation import _missing_mask, _require_int


def _validate_strictly_increasing(xk: np.ndarray) -> None:
    if len(xk) < 2 or not np.all(np.isfinite(xk)) or not np.all(np.diff(xk) > 0):
        raise ValueError("knots must be finite and strictly increasing.")


def _prepare_knots_array(knots: np.ndarray | None) -> np.ndarray | None:
    """Convert supplied knots to 1D float array, sorting boundary pairs and validating order."""
    if knots is None:
        return None
    knots_arr = np.asarray(knots, dtype=float).ravel()
    if len(knots_arr) == 2:
        knots_arr = np.sort(knots_arr)
    _validate_strictly_increasing(knots_arr)
    return knots_arr


def _place_knots(x: np.ndarray, nk: int) -> np.ndarray:
    """R's place.knots: evenly spaced knot placement throughout unique x."""
    if not np.all(np.isfinite(x)):
        raise ValueError("Input data contains NaN or infinity.")
    xu = np.sort(np.unique(x))
    if nk > len(xu):
        raise ValueError("More knots than unique data values is not allowed.")
    if nk < 2:
        raise ValueError("Too few knots.")
    return np.asarray(np.quantile(xu, np.linspace(0.0, 1.0, nk)), dtype=float)


def _get_cr_FS(xk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute wiggliness penalty S and matrix F mapping knot values to second derivs."""
    n = len(xk)
    h = np.diff(xk)
    n2 = n - 2

    D = np.zeros((n2, n), dtype=float)
    idx = np.arange(n2)
    D[idx, idx] = 1.0 / h[:-1]
    D[idx, idx + 1] = -1.0 / h[:-1] - 1.0 / h[1:]
    D[idx, idx + 2] = 1.0 / h[1:]

    ab = np.zeros((2, n2), dtype=float)
    ab[0, :] = (h[:-1] + h[1:]) / 3.0
    ab[1, : n2 - 1] = h[1:-1] / 6.0
    B_inv_D = D / ab[0, 0] if n2 == 1 else linalg.solveh_banded(ab, D, lower=True)

    F = np.zeros((n, n), dtype=float)
    F[1:-1, :] = B_inv_D

    S = D.T @ B_inv_D
    return F, 0.5 * (S + S.T)


def _eval_cr_basis(x: np.ndarray, xk: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Evaluate cubic regression spline basis at points x with given knots and F."""
    n = len(x)
    nk = len(xk)
    X = np.zeros((n, nk), dtype=float)
    kmin, kmax = xk[0], xk[-1]

    m_low = x < kmin
    m_high = x > kmax
    m_mid = ~(m_low | m_high)

    if np.any(m_low):
        h = xk[1] - kmin
        xik = x[m_low] - kmin
        X[m_low, :] = (-xik * (h / 3.0))[:, None] * F[0, :] + (
            -xik * (h / 6.0)
        )[:, None] * F[1, :]
        X[m_low, 0] += 1.0 - xik / h
        X[m_low, 1] += xik / h

    if np.any(m_high):
        j = nk - 1
        h = kmax - xk[j - 1]
        xik = x[m_high] - kmax
        X[m_high, :] = (xik * (h / 6.0))[:, None] * F[j - 1, :] + (
            xik * (h / 3.0)
        )[:, None] * F[j, :]
        X[m_high, nk - 2] += -xik / h
        X[m_high, nk - 1] += 1.0 + xik / h

    if np.any(m_mid):
        x_mid = x[m_mid]
        j = np.clip(np.searchsorted(xk, x_mid, side="right") - 1, 0, nk - 2)
        xj, xj1 = xk[j], xk[j + 1]
        h = xj1 - xj
        ajm, ajp = xj1 - x_mid, x_mid - xj
        cjm = (ajm * (ajm * ajm / h - h)) / 6.0
        cjp = (ajp * (ajp * ajp / h - h)) / 6.0

        idx_mid = np.where(m_mid)[0]
        X[idx_mid, :] = cjm[:, None] * F[j, :] + cjp[:, None] * F[j + 1, :]
        np.add.at(X, (idx_mid, j), ajm / h)
        np.add.at(X, (idx_mid, j + 1), ajp / h)

    return X


def build_cr_basis(
    x: np.ndarray,
    k: int = 10,
    knots: np.ndarray | None = None,
    shrink: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Cubic regression spline basis ('cr') or with shrinkage ('cs').

    For 'cs' the 2D null space is canonicalized to (constant, centered linear)
    with shrinkage weights (0.01, 0.1) * smallest positive eigenvalue. R mgcv
    instead uses LAPACK eigenvectors for the same null space, so fits and
    penalties differ only by that arbitrary rotation while eigenvalues match.
    """
    x = np.asarray(x, dtype=float).ravel()
    if k < 3:
        raise ValueError(f"k must be at least 3 for bs='{'cs' if shrink else 'cr'}', got {k}.")
    xu = np.sort(np.unique(x))
    if len(xu) < k:
        raise ValueError(
            f"Insufficient unique covariate values ({len(xu)}) for k={k} knots."
        )
    if knots is None:
        xk = np.quantile(xu, np.linspace(0.0, 1.0, k))
    else:
        xk = np.asarray(knots, dtype=float).ravel()
        if len(xk) != k:
            raise ValueError(
                f"Number of supplied knots ({len(xk)}) != k ({k}) for cr smooth."
            )
        _validate_strictly_increasing(xk)

    F, S = _get_cr_FS(xk)
    X = _eval_cr_basis(x, xk, F)

    if shrink:
        es_val = np.linalg.eigvalsh(S)
        # Canonicalize the 2D null space (constant, linear) so shrinkage is rotation-invariant across LAPACK builds.
        u0 = np.ones(k, dtype=float) / np.sqrt(k)
        u1 = xk - float(np.mean(xk))
        u1 = u1 / float(np.linalg.norm(u1))
        s1 = float(es_val[2]) * 0.1
        S = S + (s1 * 0.1) * np.outer(u0, u0) + s1 * np.outer(u1, u1)
        S = 0.5 * (S + S.T)

    meta = {
        "bs": "cs" if shrink else "cr",
        "xp": xk,
        "F": F,
        "rank": k if shrink else k - 2,
        "null_space_dim": 0 if shrink else 2,
    }
    return X, [S], meta


def _cwrap(x0: float, x1: float, x: np.ndarray) -> np.ndarray:
    """Map x onto [x0, x1] cyclically."""
    h = x1 - x0
    x_out = x.copy()
    high = x_out > x1
    if np.any(high):
        x_out[high] = x0 + (x_out[high] - x1) % h
    low = x_out < x0
    if np.any(low):
        x_out[low] = x1 - (x0 - x_out[low]) % h
    return x_out


def build_cc_basis(
    x: np.ndarray,
    k: int = 10,
    knots: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Cyclic cubic regression spline ('cc') based on Lancaster & Salkauskas (1986)."""
    x = np.asarray(x, dtype=float).ravel()
    if k < 4:
        raise ValueError(f"k must be at least 4 for bs='cc', got {k}.")
    if knots is None:
        xk = _place_knots(x, k)
    else:
        knots_arr = np.asarray(knots, dtype=float).ravel()
        if len(knots_arr) == 2:
            knots_arr = np.sort(knots_arr)
        _validate_strictly_increasing(knots_arr)
        if len(knots_arr) == 2:
            xk = _place_knots(np.concatenate([knots_arr, x]), k)
        else:
            if len(knots_arr) != k:
                raise ValueError(
                    f"Number of supplied knots ({len(knots_arr)}) != k ({k}) for cc smooth."
                )
            xk = knots_arr

    h = np.diff(xk)
    n = len(xk) - 1
    idx = np.arange(n)
    prev_i = (idx - 1) % n
    next_i = (idx + 1) % n

    B = np.zeros((n, n), dtype=float)
    D = np.zeros((n, n), dtype=float)
    B[idx, prev_i] = h[prev_i] / 6.0
    B[idx, idx] = (h[prev_i] + h[idx]) / 3.0
    B[idx, next_i] = h[idx] / 6.0
    D[idx, prev_i] = 1.0 / h[prev_i]
    D[idx, idx] = -(1.0 / h[prev_i] + 1.0 / h[idx])
    D[idx, next_i] = 1.0 / h[idx]

    BD = np.linalg.solve(B, D)
    S = D.T @ BD
    S = 0.5 * (S + S.T)
    X = _eval_cc_basis(x, xk, BD)

    return X, [S], {"bs": "cc", "xp": xk, "BD": BD, "rank": n - 1, "null_space_dim": 1}


def _eval_cc_basis(x: np.ndarray, xk: np.ndarray, BD: np.ndarray) -> np.ndarray:
    """Evaluate cyclic cubic regression spline basis at points x with given knots and BD."""
    x_wrapped = _cwrap(xk[0], xk[-1], x)
    nx = len(x_wrapped)
    n = len(xk) - 1
    h = np.diff(xk)

    j = np.clip(np.searchsorted(xk, x_wrapped, side="right") - 1, 0, n - 1)
    hj = h[j]
    c1 = (xk[j + 1] - x_wrapped) ** 3 / (6.0 * hj)
    c2 = (x_wrapped - xk[j]) ** 3 / (6.0 * hj)
    c3 = (hj * (xk[j + 1] - x_wrapped)) / 6.0
    c4 = (hj * (x_wrapped - xk[j])) / 6.0
    c5 = (xk[j + 1] - x_wrapped) / hj
    c6 = (x_wrapped - xk[j]) / hj

    j_next = np.where(j + 1 == n, 0, j + 1)
    X = BD[j, :] * (c1 - c3)[:, None] + BD[j_next, :] * (c2 - c4)[:, None]
    idx = np.arange(nx)
    np.add.at(X, (idx, j), c5)
    np.add.at(X, (idx, j_next), c6)
    return X


def _spline_design(
    knots: np.ndarray,
    x: np.ndarray,
    ord: int,
    extrapolate_linear: bool = False,
    deriv: int = 0,
) -> np.ndarray:
    """Evaluate standard B-spline design matrix (or derivative of order `deriv`)."""
    n_bases = len(knots) - ord
    k_deg = ord - 1
    k_pad = np.concatenate(
        [
            np.repeat(knots[0] - 1.0, k_deg),
            knots,
            np.repeat(knots[-1] + 1.0, k_deg),
        ]
    )
    c = np.zeros((len(k_pad) - ord, n_bases), dtype=float)
    c[k_deg : k_deg + n_bases, :] = np.eye(n_bases)
    sp = BSpline(k_pad, c, k_deg, extrapolate=False)
    out = sp(x, nu=deriv)
    if deriv == 0 and extrapolate_linear and k_deg >= 1 and len(knots) > 2 * k_deg:
        lo, hi = knots[k_deg], knots[-k_deg - 1]
        fin = np.isfinite(x)
        m_lo, m_hi = fin & (x < lo), fin & (x > hi)
        if np.any(m_lo) or np.any(m_hi):
            dsp = sp.derivative(1)
            if np.any(m_lo):
                out[m_lo] = sp(lo) + (x[m_lo, None] - lo) * dsp(lo)
            if np.any(m_hi):
                out[m_hi] = sp(hi) + (x[m_hi, None] - hi) * dsp(hi)
    else:
        out[np.isfinite(x)[:, None] & np.isnan(out)] = 0.0
    return out


def _c_spline_des(x: np.ndarray, knots: np.ndarray, ord: int = 4) -> np.ndarray:
    """Cyclic B-spline basis."""
    knots = np.sort(np.asarray(knots, dtype=float).ravel())
    nk = len(knots)
    k1, kmax = knots[0], knots[-1]
    x_w = _cwrap(k1, kmax, x)
    xc = knots[nk - ord]
    knots_ext = np.concatenate([k1 - (kmax - knots[nk - ord : nk - 1]), knots])
    X = _spline_design(knots_ext, x_w, ord)
    ind = x_w > xc
    if np.any(ind):
        X[ind] += _spline_design(
            knots_ext, x_w[ind] - kmax + k1, ord
        )
    return X


def _uniform_knots_from_bounds(
    x: np.ndarray,
    knots_arr: np.ndarray | None,
    n_span: int,
    n_pad: int,
    bs_name: str,
) -> np.ndarray:
    """Build padded uniform knot sequence from data range or 2-element boundary knots."""
    if knots_arr is not None:
        xl, xu = float(np.min(knots_arr)), float(np.max(knots_arr))
        if xl > float(np.min(x)) or xu < float(np.max(x)):
            raise ValueError("knot range does not include data")
    else:
        xl, xu = float(np.min(x)), float(np.max(x))
    if xu <= xl:
        raise ValueError(f"Covariate must have at least 2 unique values for bs='{bs_name}'.")
    xr = xu - xl
    xl -= xr * 0.001
    xu += xr * 0.001
    dx = (xu - xl) / n_span
    return np.linspace(xl - dx * n_pad, xu + dx * n_pad, n_span + 1 + 2 * n_pad)


def build_ps_basis(
    x: np.ndarray,
    k: int = 10,
    knots: np.ndarray | None = None,
    m: tuple[int, int] = (2, 2),
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """P-spline basis ('ps') following Eilers & Marx and Wood (2017)."""
    x = np.asarray(x, dtype=float).ravel()
    m_basis, m_pen = m
    min_k = m_basis + 2
    if k < min_k:
        raise ValueError(f"k must be at least {min_k} for bs='ps' with m={m}, got {k}.")
    if m_pen >= k:
        raise ValueError(f"Penalty order m[1] ({m_pen}) must be less than k ({k}) for bs='ps'.")
    if len(np.unique(x)) < k:
        warnings.warn(
            "basis dimension is larger than number of unique covariates",
            UserWarning,
            stacklevel=2,
        )
    nk_interior = k - m_basis

    order = m_basis + 2
    knots_arr = _prepare_knots_array(knots)
    if knots_arr is None or len(knots_arr) == 2:
        knots_full = _uniform_knots_from_bounds(x, knots_arr, nk_interior - 1, m_basis + 1, "ps")
    else:
        expected_knots = k + m_basis + 2
        if len(knots_arr) != expected_knots:
            raise ValueError(
                f"Expected 2 boundary knots or {expected_knots} full knots for bs='ps' (k={k}, m={m}), got {len(knots_arr)}."
            )
        knots_full = knots_arr
        lo = float(knots_full[order - 1])
        hi = float(knots_full[len(knots_full) - order])
        if float(np.min(x)) < lo or float(np.max(x)) > hi:
            raise ValueError(f"x data must be in the range {lo} to {hi}")

    X = _spline_design(knots_full, x, order, extrapolate_linear=True)
    D = np.diff(np.eye(k), n=m_pen, axis=0)
    S = D.T @ D
    S = 0.5 * (S + S.T)

    return (
        X,
        [S],
        {
            "bs": "ps",
            "knots": knots_full,
            "ord": order,
            "m": m,
            "rank": k - m_pen,
            "null_space_dim": m_pen,
        },
    )


def build_cp_basis(
    x: np.ndarray,
    k: int = 10,
    knots: np.ndarray | None = None,
    m: tuple[int, int] = (2, 2),
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Cyclic P-spline basis ('cp')."""
    x = np.asarray(x, dtype=float).ravel()
    m_basis, m_pen = m
    if m_pen >= k:
        raise ValueError(f"Penalty order m[1] ({m_pen}) must be less than k ({k}) for bs='cp'.")
    min_k = max(m_basis + 1, m_pen + 1)
    if k < min_k:
        raise ValueError(f"k must be at least {min_k} for bs='cp', got {k}.")
    nk = k + 1

    knots_arr = _prepare_knots_array(knots)
    if knots_arr is None or len(knots_arr) == 2:
        x0, x1 = (
            (float(knots_arr[0]), float(knots_arr[1]))
            if knots_arr is not None
            else (float(np.min(x)), float(np.max(x)))
        )
        if x1 <= x0:
            raise ValueError("Covariate must have at least 2 unique values for bs='cp'.")
        if knots_arr is not None and (
            x0 > float(np.min(x)) or x1 < float(np.max(x))
        ):
            raise ValueError("knot range does not include data")
        knots_seq = np.linspace(x0, x1, nk)
    else:
        if len(knots_arr) != nk:
            raise ValueError(f"there should be {nk} supplied knots")
        knots_seq = knots_arr
        if float(np.min(x)) < float(knots_seq[0]) or float(np.max(x)) > float(knots_seq[-1]):
            raise ValueError("x out of range")

    order = m_basis + 2
    X = _c_spline_des(x, knots_seq, ord=order)

    if m_pen > 0:
        De = np.diff(np.eye(k + m_pen), n=m_pen, axis=0)
        D = De[:, m_pen:].copy()
        D[:, -m_pen:] += De[:, :m_pen]
    else:
        D = np.eye(k)
    S = D.T @ D
    S = 0.5 * (S + S.T)

    return (
        X,
        [S],
        {
            "bs": "cp",
            "knots": knots_seq,
            "ord": order,
            "m": m,
            "rank": k if m_pen == 0 else k - 1,
            "null_space_dim": 0 if m_pen == 0 else 1,
        },
    )


def build_bs_basis(
    x: np.ndarray,
    k: int = 10,
    knots: np.ndarray | None = None,
    m: tuple[int, int] = (3, 2),
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """B-spline basis ('bs') with integrated squared derivative penalty."""
    x = np.asarray(x, dtype=float).ravel()
    m1, m2 = m
    if k < m1 + 1:
        raise ValueError(f"k must be at least {m1 + 1} for bs='bs' with m={m}, got {k}.")
    if m2 > m1:
        raise ValueError(f"Penalty order m[1] ({m2}) must be <= spline degree m[0] ({m1}) for bs='bs'.")
    if len(np.unique(x)) < k:
        warnings.warn(
            "basis dimension is larger than number of unique covariates",
            UserWarning,
            stacklevel=2,
        )
    nk = k - m1 + 1

    order = m1 + 1
    knots_arr = _prepare_knots_array(knots)
    if knots_arr is None or len(knots_arr) == 2:
        knots_full = _uniform_knots_from_bounds(x, knots_arr, nk - 1, m1, "bs")
    else:
        expected_knots = k + m1 + 1
        if len(knots_arr) != expected_knots:
            raise ValueError(
                f"Expected 2 boundary knots or {expected_knots} full knots for bs='bs' (k={k}, m={m}), got {len(knots_arr)}."
            )
        knots_full = knots_arr
        lo = float(knots_full[order - 1])
        hi = float(knots_full[len(knots_full) - order])
        if float(np.min(x)) < lo or float(np.max(x)) > hi:
            raise ValueError(f"x data must be in the range {lo} to {hi}")

    X = _spline_design(knots_full, x, order, extrapolate_linear=True)

    k0 = knots_full[m1 : m1 + nk]
    h = np.diff(k0)
    pord = m1 - m2
    if pord > 0:
        xi, wi = np.polynomial.legendre.leggauss(pord + 1)
        pts = (0.5 * (k0[:-1, None] + k0[1:, None]) + 0.5 * h[:, None] * xi[None, :]).ravel()
        wts = (0.5 * h[:, None] * wi[None, :]).ravel()
    else:
        pts = 0.5 * (k0[:-1] + k0[1:])
        wts = h

    G = _spline_design(knots_full, pts, order, deriv=m2)
    S = G.T @ (wts[:, None] * G)
    S = 0.5 * (S + S.T)

    return (
        X,
        [S],
        {
            "bs": "bs",
            "knots": knots_full,
            "ord": order,
            "m": m,
            "rank": k - m2,
            "null_space_dim": m2,
        },
    )


def _eta_1d(r: np.ndarray) -> np.ndarray:
    """Thin plate spline Green's function for d=1, m=2: eta(r) = (1/12) * |r|^3."""
    r2 = r * r
    r2 *= 1.0 / 12.0
    out = np.abs(r)
    out *= r2
    return out


def _eta_1d_matmul(
    x_c: np.ndarray, knots: np.ndarray, UkZ: np.ndarray, chunk: int = 2048
) -> np.ndarray:
    """Evaluate _eta_1d(x_c[:, None] - knots[None, :]) @ UkZ in row chunks to bound memory."""
    n = len(x_c)
    out = np.empty((n, UkZ.shape[1]), dtype=float)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        r = x_c[start:end, None] - knots[None, :]
        eta = np.abs(r)
        r *= r
        eta *= r
        eta *= 1.0 / 12.0
        out[start:end] = eta @ UkZ
    return out


def _wood_qt(A: np.ndarray) -> np.ndarray:
    """Right-hand Householder factorization: A Q = [0, R]."""
    M, k = A.shape
    Q = np.eye(k)
    A_work = A.copy()
    for i in range(M):
        p = A_work[i, : k - i].copy()
        m = np.max(np.abs(p))
        if m > 0.0:
            p /= m
        lsq = np.sqrt(np.sum(p * p))
        if p[k - i - 1] < 0.0:
            lsq = -lsq
        p[k - i - 1] += lsq
        g = 1.0 / (lsq * p[k - i - 1]) if lsq != 0.0 else 0.0
        lsq *= m
        A_work[i + 1 :, : k - i] -= (A_work[i + 1 :, : k - i] @ p)[:, None] * (
            g * p
        )
        Q[:, : k - i] -= (Q[:, : k - i] @ p)[:, None] * (g * p)
        A_work[i, k - i - 1] = -lsq
        A_work[i, : k - i - 1] = 0.0
    return Q


def _top_k_eig(E: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k eigenpairs of symmetric E by magnitude, ordered descending by value."""
    m = E.shape[0]
    if m > 200 and 0 < k < m - 2:
        try:
            eigvals, eigvecs = eigsh(
                E, k=k, which="LM", v0=np.linspace(1.0, 2.0, m)
            )
            sort_idx = np.argsort(eigvals)[::-1]
            return eigvals[sort_idx], eigvecs[:, sort_idx]
        except ArpackError:
            pass
    eigvals, eigvecs = np.linalg.eigh(E)
    top_k = np.argsort(np.abs(eigvals))[::-1][:k]
    sort_idx = top_k[np.argsort(eigvals[top_k])[::-1]]
    return eigvals[sort_idx], eigvecs[:, sort_idx]


def _tp_default_m(d: int) -> int:
    """Default thin-plate penalty derivative order matching R mgcv: ceil((d+2)/2)."""
    return (d + 3) // 2


def _tp_null_dim(d: int, m: int) -> int:
    """Null-space polynomial dimension M = C(m + d - 1, d)."""
    return math.comb(m + d - 1, d)


def _tp_default_k(d: int, m: int | None = None) -> int:
    """Default thin-plate basis dimension matching R mgcv's M + c(8, 27, 100)."""
    m_eff = _tp_default_m(d) if m is None else _require_int(m, "m")
    if m_eff < 1 or 2 * m_eff <= d:
        raise ValueError(
            f"Thin plate penalty order m={m_eff} must satisfy 2*m > d (got d={d})."
        )
    return _tp_null_dim(d, m_eff) + (8, 27, 100)[min(d, 3) - 1]


def _tp_poly_exponents(d: int, m: int) -> list[tuple[int, ...]]:
    """All d-tuples of non-negative ints with sum < m, coordinate 0 varying fastest."""
    exps: list[tuple[int, ...]] = []

    def _rec(dim: int, rem: int, cur: list[int]) -> None:
        if dim == d:
            exps.append(tuple(reversed(cur)))
            return
        for p in range(rem):
            cur.append(p)
            _rec(dim + 1, rem - p, cur)
            cur.pop()

    _rec(0, m, [])
    return exps


def _eval_tp_poly(X_c: np.ndarray, exps: list[tuple[int, ...]]) -> np.ndarray:
    """Evaluate multivariate monomial basis on centered coordinates X_c (n, d)."""
    n = X_c.shape[0]
    if n == 0:
        return np.empty((0, len(exps)), dtype=float)
    cols: list[np.ndarray] = []
    for e in exps:
        col = np.ones(n, dtype=float)
        for j, pw in enumerate(e):
            if pw:
                col = col * (X_c[:, j] ** pw)
        cols.append(col)
    T = np.column_stack(cols)
    invalid = ~np.all(np.isfinite(X_c), axis=1)
    if np.any(invalid):
        T[invalid, :] = np.nan
    return T


def _eta_nd(r: np.ndarray, d: int, m: int) -> np.ndarray:
    """Isotropic thin-plate radial kernel eta_{m,d}(r) following Wood (2003)."""
    if d % 2 == 0:
        half_d = d // 2
        c = ((-1.0) ** (m + 1 + half_d)) / (
            (2.0 ** (2 * m - 1))
            * (np.pi**half_d)
            * math.factorial(m - 1)
            * math.factorial(m - half_d)
        )
        out = np.zeros_like(r, dtype=float)
        nz = r > 0.0
        rn = r[nz]
        out[nz] = c * (rn ** (2 * m - d)) * np.log(rn)
        return out
    c = sp_gamma(d / 2.0 - m) / (
        (2.0 ** (2 * m)) * (np.pi ** (d / 2.0)) * math.factorial(m - 1)
    )
    return np.asarray(c * (r ** (2 * m - d)), dtype=float)


def _eta_nd_from_sqdist(r2: np.ndarray, d: int, m: int) -> np.ndarray:
    """Evaluate even-dimension thin-plate radial kernel directly from squared distances."""
    half_d = d // 2
    c = ((-1.0) ** (m + 1 + half_d)) / (
        (2.0 ** (2 * m - 1))
        * (np.pi**half_d)
        * math.factorial(m - 1)
        * math.factorial(m - half_d)
    )
    p_pow = m - half_d
    nz = r2 > 0.0
    safe = np.where(nz, r2, 1.0)
    out = np.log(safe)
    out *= 0.5 * c
    if p_pow == 1:
        out *= r2
    else:
        out *= r2**p_pow
    out[~nz] = 0.0
    return out


def _eta_nd_matmul(
    X_c: np.ndarray,
    knots: np.ndarray,
    UkZ: np.ndarray,
    d: int,
    m: int,
    chunk: int = 2048,
) -> np.ndarray:
    """Evaluate _eta_nd(cdist(X_c, knots), d, m) @ UkZ in row chunks, propagating NaNs."""
    n = len(X_c)
    q = UkZ.shape[1]
    if n == 0:
        return np.empty((0, q), dtype=float)
    valid = np.all(np.isfinite(X_c), axis=1)
    even_d = d % 2 == 0

    def _chunk_mul(X_sub: np.ndarray) -> np.ndarray:
        if even_d:
            return _eta_nd_from_sqdist(cdist(X_sub, knots, metric="sqeuclidean"), d, m) @ UkZ
        return _eta_nd(cdist(X_sub, knots), d, m) @ UkZ

    if np.all(valid):
        out = np.empty((n, q), dtype=float)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            out[start:end] = _chunk_mul(X_c[start:end])
        return out
    out = np.full((n, q), np.nan, dtype=float)
    X_v = X_c[valid]
    if len(X_v) > 0:
        res_v = np.empty((len(X_v), q), dtype=float)
        for start in range(0, len(X_v), chunk):
            end = min(start + chunk, len(X_v))
            res_v[start:end] = _chunk_mul(X_v[start:end])
        out[valid] = res_v
    return out


def _tp_project(
    E: np.ndarray, T: np.ndarray, k_val: int, M: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-k eigen-projection and orthogonalized null-space basis for thin plate splines."""
    v_k, U_k = _top_k_eig(E, k_val)
    Q = _wood_qt(T.T @ U_k)
    UkZ = U_k @ Q[:, : k_val - M]
    return v_k, U_k, Q, UkZ


def _finalize_tp_basis(
    X: np.ndarray,
    v_k: np.ndarray,
    Q: np.ndarray,
    k_val: int,
    M: int,
    shrink: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble penalty matrix, RMS-scale columns/penalty, and apply optional ts shrinkage."""
    S_full = Q.T @ (v_k[:, None] * Q)
    S_full[k_val - M :, :] = 0.0
    S_full[:, k_val - M :] = 0.0
    S = 0.5 * (S_full + S_full.T)

    col_rms = np.sqrt(np.mean(X**2, axis=0))
    col_rms[col_rms == 0.0] = 1.0
    X = X / col_rms[None, :]
    S = S / (col_rms[:, None] * col_rms[None, :])
    S = 0.5 * (S + S.T)

    if shrink:
        es_val, es_vec = np.linalg.eigh(S)
        es_val[:M] = es_val[M] * 0.1
        S = es_vec @ (es_val[:, None] * es_vec.T)
        S = 0.5 * (S + S.T)
    return X, S, col_rms


def build_tp_basis(
    x: np.ndarray,
    k: int | None = None,
    m: int | None = None,
    shrink: bool = False,
    knots: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Thin plate regression spline basis ('tp' / 'ts') following Wood (2003).

    Supports 1D and multivariate (d >= 2) isotropic smooths. With more than
    2000 unique covariate rows, 1D uses 2000 deterministic evenly spaced
    quantile knots and d-D uses a fixed-seed (seed=1) random 2000-row subset
    matching R mgcv (avoiding stride aliasing on structured grids).
    """
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim not in (1, 2) or (x_arr.ndim == 2 and x_arr.shape[1] == 0):
        raise ValueError(
            f"Expected 1D or 2D array with >= 1 columns for thin plate basis, got shape {x_arr.shape}."
        )
    if x_arr.ndim == 2 and x_arr.shape[1] >= 2:
        d = x_arr.shape[1]
        m_eff = _tp_default_m(d) if m is None else _require_int(m, "m")
        if m_eff < 1 or 2 * m_eff <= d:
            raise ValueError(
                f"Thin plate penalty order m={m_eff} must satisfy 2*m > d (got d={d})."
            )
        exps = _tp_poly_exponents(d, m_eff)
        M = len(exps)
        k_val = _tp_default_k(d, m_eff) if k is None else _require_int(k, "k")
        if k_val < M + 1:
            raise ValueError(
                f"k must be at least {M + 1} for {d}D bs='{'ts' if shrink else 'tp'}' "
                f"with m={m_eff}, got {k_val}."
            )

        shift = np.mean(x_arr, axis=0)
        X_c = x_arr - shift[None, :]
        max_knots = max(2000, k_val)
        Xk: np.ndarray | None = None
        Xu: np.ndarray | None = None
        inv_idx: np.ndarray | None = None

        if knots is not None:
            K_arr = np.asarray(knots, dtype=float)
            if K_arr.ndim != 2 or K_arr.shape[1] != d or not np.all(np.isfinite(K_arr)):
                raise ValueError(
                    f"knots for {d}D thin plate spline must be a finite 2D array with {d} columns."
                )
            Xk = np.unique(K_arr - shift[None, :], axis=0)
            if len(Xk) < k_val:
                raise ValueError(
                    f"knots has only {len(Xk)} unique rows, cannot support basis dimension k={k_val}."
                )
        else:
            Xu, inv_raw = np.unique(X_c, axis=0, return_inverse=True)
            inv_idx = inv_raw.ravel()
            nu = len(Xu)
            if nu < k_val:
                raise ValueError(
                    f"Covariates have only {nu} unique rows, cannot support basis dimension k={k_val}."
                )
            if nu > max_knots:
                idx = np.random.default_rng(1).choice(nu, max_knots, replace=False)
                Xk = Xu[idx]

        if Xk is not None:
            E = _eta_nd(cdist(Xk, Xk), d, m_eff)
            T_k = _eval_tp_poly(Xk, exps)
            v_k, _, Q, UkZ = _tp_project(E, T_k, k_val, M)
            X_smooth = _eta_nd_matmul(X_c, Xk, UkZ, d, m_eff)
            X = np.column_stack([X_smooth, _eval_tp_poly(X_c, exps)])
            knot_coords = Xk
        else:
            assert Xu is not None and inv_idx is not None
            E = _eta_nd(cdist(Xu, Xu), d, m_eff)
            T = _eval_tp_poly(Xu, exps)
            v_k, U_k, Q, UkZ = _tp_project(E, T, k_val, M)
            X_u = (U_k * v_k[None, :]) @ Q
            X_u[:, k_val - M :] = T
            X = X_u[inv_idx, :]
            knot_coords = Xu

        X, S, col_rms = _finalize_tp_basis(X, v_k, Q, k_val, M, shrink)
        return (
            X,
            [S],
            {
                "bs": "ts" if shrink else "tp",
                "d": d,
                "m": m_eff,
                "exps": exps,
                "shift": shift,
                "col_rms": col_rms,
                "Xu": knot_coords,
                "UkZ": UkZ,
                "k": k_val,
                "M": M,
                "rank": k_val if shrink else k_val - M,
                "null_space_dim": 0 if shrink else M,
            },
        )

    k_val = 10 if k is None else _require_int(k, "k")
    if knots is not None:
        raise ValueError(f"knots is not supported for bs='{'ts' if shrink else 'tp'}'.")
    if m is not None and (isinstance(m, bool) or m != 2):
        raise ValueError(
            f"m must be 2 (or omitted) for bs='{'ts' if shrink else 'tp'}': "
            "this thin plate implementation uses a fixed 2nd-order penalty."
        )
    x = x_arr.ravel()
    M = 2
    if k_val < M + 1:
        raise ValueError(
            f"k must be at least {M + 1} for bs='{'ts' if shrink else 'tp'}', got {k_val}."
        )

    x_mean = float(np.mean(x))
    x_c = x - x_mean

    xu, inv_idx = np.unique(x_c, return_inverse=True)
    nu = len(xu)
    if nu < k_val:
        raise ValueError(
            f"Covariate has only {nu} unique values, cannot support basis dimension k={k_val}."
        )

    max_knots = max(2000, k_val)
    if nu > max_knots:
        xk = _place_knots(xu, max_knots)
        E = _eta_1d(xk[:, None] - xk[None, :])
        T = np.column_stack([np.ones(len(xk)), xk])
        v_k, _, Q, UkZ = _tp_project(E, T, k_val, M)
        X_smooth = _eta_1d_matmul(x_c, xk, UkZ)
        X = np.column_stack([X_smooth, np.ones(len(x_c)), x_c])
        knot_coords = xk
    else:
        E = _eta_1d(xu[:, None] - xu[None, :])
        T = np.column_stack([np.ones(nu), xu])
        v_k, U_k, Q, UkZ = _tp_project(E, T, k_val, M)
        X_u = (U_k * v_k[None, :]) @ Q
        X_u[:, k_val - M :] = T
        X = X_u[inv_idx, :]
        knot_coords = xu

    X, S, col_rms = _finalize_tp_basis(X, v_k, Q, k_val, M, shrink)
    return (
        X,
        [S],
        {
            "bs": "ts" if shrink else "tp",
            "shift": x_mean,
            "col_rms": col_rms,
            "Xu": knot_coords,
            "UkZ": UkZ,
            "k": k_val,
            "M": M,
            "rank": k_val if shrink else k_val - M,
            "null_space_dim": 0 if shrink else M,
        },
    )


def predict_smooth_basis(x: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    """Evaluate basis functions on new covariate values x using stored metadata."""
    bs = meta["bs"]
    if bs == "re":
        x_re = np.asarray(x).ravel()
        missing, matched, idx = _match_levels(x_re, meta["levels"])
        B = np.zeros((len(x_re), len(meta["levels"])), dtype=float)
        if np.any(missing):
            B[missing, :] = np.nan
        unseen = (~missing) & (~matched)
        if np.any(unseen):
            vals = ", ".join(sorted({repr(v) for v in x_re[unseen]}))
            warnings.warn(
                f"Unseen level(s) {vals} for random effect; using zero contribution.",
                UserWarning,
                stacklevel=2,
            )
        if np.any(matched):
            B[matched, idx[matched]] = 1.0
        return B
    if bs in ("tp", "ts") and int(meta.get("d", 1)) > 1:
        d = int(meta["d"])
        X_arr = np.asarray(x, dtype=float)
        if X_arr.ndim == 1:
            if len(X_arr) != d:
                raise ValueError(
                    f"Expected 2D array with {d} columns for {d}D bs='{bs}', got 1D of length {len(X_arr)}."
                )
            X_arr = X_arr.reshape(1, d)
        elif X_arr.ndim != 2 or X_arr.shape[1] != d:
            raise ValueError(
                f"Expected 2D array with {d} columns for {d}D bs='{bs}', got shape {X_arr.shape}."
            )
        if len(X_arr) == 0:
            return np.empty((0, int(meta["k"])), dtype=float)
        X_c = X_arr - meta["shift"][None, :]
        X_smooth = _eta_nd_matmul(X_c, meta["Xu"], meta["UkZ"], d, int(meta["m"]))
        T_new = _eval_tp_poly(X_c, meta["exps"])
        return np.column_stack([X_smooth, T_new]) / meta["col_rms"][None, :]
    x = np.asarray(x, dtype=float).ravel()
    if bs in ("tp", "ts"):
        shift = meta["shift"]
        X_smooth = _eta_1d_matmul(x - shift, meta["Xu"], meta["UkZ"])
        T_new = np.column_stack([np.ones(len(x)), x - shift])
        invalid = ~np.isfinite(x)
        if np.any(invalid):
            T_new[invalid, :] = np.nan
        return np.column_stack([X_smooth, T_new]) / meta["col_rms"][None, :]
    if bs in ("cr", "cs"):
        return _eval_cr_basis(x, meta["xp"], meta["F"])
    if bs == "cc":
        return _eval_cc_basis(x, meta["xp"], meta["BD"])
    if bs == "cp":
        return _c_spline_des(x, meta["knots"], meta["ord"])
    if bs in ("ps", "bs", "b"):
        return _spline_design(
            meta["knots"], x, meta["ord"], extrapolate_linear=True
        )
    raise ValueError(f"Unknown basis type bs='{bs}' in predict_smooth_basis.")


def _pair_m(
    m: Any, default: tuple[int, int], *, bs_mode: bool = False
) -> tuple[int, int]:
    """Coerce m to a (basis, penalty) pair matching R mgcv's scalar rules."""
    if m is None:
        return default
    if isinstance(m, (int, np.integer)) and not isinstance(m, bool):
        m_int = int(m)
        if m_int < 0:
            raise ValueError(f"m must be non-negative, got {m!r}.")
        return (m_int, max(0, m_int - 1)) if bs_mode else (m_int, m_int)
    if isinstance(m, (tuple, list)) and len(m) == 2:
        pair = (_require_int(m[0], "m[0]"), _require_int(m[1], "m[1]"))
        if pair[0] < 0 or pair[1] < 0:
            raise ValueError(f"m entries must be non-negative, got {m!r}.")
        return pair
    raise ValueError(
        f"m must be a non-negative order or pair like {default}, got {m!r}."
    )


def build_smooth_basis(
    x: np.ndarray,
    bs: str = "tp",
    k: int | None = None,
    knots: np.ndarray | None = None,
    m: int | tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Dispatch to the requested basis constructor.

    Note: ``bs='re'`` treats numeric and string values as categorical levels
    (mgcv factor semantics); mgcv's numeric 1-column continuous ridge is not
    represented by magli's numpy array contract.
    """
    bs = bs.lower()
    if bs in ("tp", "ts"):
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 2 and x_arr.shape[1] >= 2:
            m_val = None if m is None else _require_int(m, "m")
            return build_tp_basis(
                x_arr, k=k, m=m_val, shrink=(bs == "ts"), knots=knots
            )
        return build_tp_basis(
            x_arr,
            k=10 if k is None else k,
            knots=knots,
            m=m,  # type: ignore[arg-type]
            shrink=(bs == "ts"),
        )
    k = 10 if k is None else k
    if bs in ("cr", "cs", "cc"):
        if m is not None:
            raise ValueError(f"m is not supported for bs='{bs}'.")
        if bs == "cc":
            return build_cc_basis(x, k=k, knots=knots)
        return build_cr_basis(x, k=k, knots=knots, shrink=(bs == "cs"))
    if bs == "ps":
        return build_ps_basis(x, k=k, knots=knots, m=_pair_m(m, (2, 2)))
    if bs == "cp":
        return build_cp_basis(x, k=k, knots=knots, m=_pair_m(m, (2, 2)))
    if bs in ("bs", "b"):
        return build_bs_basis(
            x, k=k, knots=knots, m=_pair_m(m, (3, 2), bs_mode=True)
        )
    if bs == "re":
        if knots is not None:
            raise ValueError("knots is not supported for bs='re'.")
        if m is not None:
            raise ValueError("m is not supported for bs='re'.")
        try:
            xu, inv_idx = np.unique(np.asarray(x).ravel(), return_inverse=True)
        except TypeError as exc:
            raise ValueError(
                "Random effect basis bs='re' requires uniformly typed "
                "categorical values; mixed or unorderable types found."
            ) from exc
        K = len(xu)
        if K < 2:
            raise ValueError(
                f"Random effect basis bs='re' requires at least 2 levels (got {K})."
            )
        return (
            np.eye(K)[inv_idx],
            [np.eye(K)],
            {"bs": "re", "levels": xu, "rank": K, "null_space_dim": 0},
        )
    raise ValueError(
        f"Unknown basis type bs='{bs}'. Supported types: 'tp', 'ts', 'cr', 'cs', 'cc', 'ps', 'cp', 'bs', 're'."
    )


def rescale_penalty(
    X: np.ndarray, S_list: list[np.ndarray]
) -> tuple[list[np.ndarray], list[float]]:
    """Rescale penalty matrix by norm(X, 'I')^2."""
    if not S_list:
        return [], []
    maXX = float(np.max(np.sum(np.abs(X), axis=1)) ** 2) or 1.0
    S_scaled, scales = [], []
    for S in S_list:
        maS = float(np.max(np.sum(np.abs(S), axis=0)) / maXX) or 1.0
        S_scaled.append(S / maS)
        scales.append(maS)
    return S_scaled, scales


def absorb_sum_to_zero_constraint(
    X: np.ndarray,
    S_list: list[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Absorb sample sum-to-zero constraint C beta = 0 where C = 1^T X."""
    C = np.sum(X, axis=0, keepdims=True)
    Q, _ = np.linalg.qr(C.T, mode="complete")
    Z = Q[:, 1:]
    X_tilde = X @ Z
    S_tilde = []
    for S in S_list:
        ZS = Z.T @ S @ Z
        S_tilde.append(0.5 * (ZS + ZS.T))
    return X_tilde, S_tilde, Z


def _nat_param(
    X: np.ndarray,
    S: np.ndarray,
    rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Natural parameterization matching R ``mgcv:::nat.param(..., type=1, unit.fnorm=TRUE)``."""
    tol = float(np.finfo(float).eps ** 0.8)
    n, p = X.shape
    Q, R = np.linalg.qr(X, mode="reduced")
    max_diag = float(np.max(np.abs(np.diag(R)))) if R.size else 0.0
    if (
        n < p
        or R.shape[0] < p
        or max_diag <= 0.0
        or np.any(np.abs(np.diag(R)) <= tol * max_diag)
    ):
        raise ValueError(
            "smooth model matrix not full rank for bs='fs'; "
            "reduce k or provide more distinct predictor values."
        )
    R_inv = linalg.solve_triangular(R, np.eye(p), lower=False)
    RSR = R_inv.T @ S @ R_inv
    RSR = 0.5 * (RSR + RSR.T)
    # driver="evr" matches R's eigen(..., symmetric=TRUE) orientation on the 2D null space.
    evals, evecs = linalg.eigh(RSR, driver="evr", check_finite=False)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    max_ev = float(np.max(evals)) if len(evals) else 0.0
    pos_rank = int(np.sum(evals > max_ev * tol)) if max_ev > 0.0 else 0
    if rank is None or rank < 1 or rank > S.shape[0]:
        rank = pos_rank
    elif rank > pos_rank:
        raise ValueError(
            "smooth model matrix not full rank for bs='fs'; "
            "reduce k or provide more distinct predictor values."
        )
    rank = min(max(int(rank), 0), p)
    null_exists = rank < p
    D = evals[:rank].copy()
    X_nat = Q @ evecs
    P = R_inv @ evecs
    if rank > 0:
        E = np.concatenate([np.sqrt(np.maximum(D, 0.0)), np.ones(p - rank)])
        P = P / E[None, :]
        X_nat = X_nat / E[None, :]
        ms = float(np.mean(X_nat[:, :rank] ** 2))
        if ms <= 0.0:
            raise ValueError(
                "smooth model matrix not full rank for bs='fs'; "
                "reduce k or provide more distinct predictor values."
            )
        scale = 1.0 / float(np.sqrt(ms))
        X_nat[:, :rank] *= scale
        P[:, :rank] *= scale
        D = np.full(rank, scale ** 2, dtype=float)
    if null_exists:
        msf = float(np.mean(X_nat[:, rank:] ** 2))
        if msf <= 0.0:
            raise ValueError(
                "smooth model matrix not full rank for bs='fs'; "
                "reduce k or provide more distinct predictor values."
            )
        scalef = 1.0 / float(np.sqrt(msf))
        X_nat[:, rank:] *= scalef
        P[:, rank:] *= scalef
    return X_nat, D, P, rank


def build_fs_basis(
    x_cont: np.ndarray,
    g_fac: np.ndarray,
    k: int = 10,
    base_bs: str = "tp",
    knots: np.ndarray | None = None,
    m: int | tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Build random factor-smooth interaction basis matching R ``mgcv:::smooth.construct.fs.smooth.spec``."""
    base_bs_l = base_bs.lower()
    if base_bs_l in ("re", "fs"):
        raise ValueError(f"bs='fs' cannot use base_bs='{base_bs}'.")
    try:
        levels, inv_idx = np.unique(np.asarray(g_fac).ravel(), return_inverse=True)
    except TypeError as exc:
        raise ValueError(
            "Factor-smooth basis bs='fs' requires uniformly typed "
            "categorical values; mixed or unorderable types found."
        ) from exc
    nf = len(levels)
    if nf < 2:
        raise ValueError(
            f"Factor-smooth basis bs='fs' requires at least 2 factor levels (got {nf})."
        )
    X_raw, S_base, base_meta = build_smooth_basis(
        np.asarray(x_cont, dtype=float), bs=base_bs_l, k=k, knots=knots, m=m
    )
    if len(S_base) > 1:
        raise ValueError(
            f"'fs' smooth cannot use a multiply penalized basis (got bs='{base_bs}')."
        )
    base_rank = base_meta.get("rank")
    X_nat, D, P, rank = _nat_param(X_raw, S_base[0], rank=base_rank)
    p = X_nat.shape[1]
    null_d = p - rank
    X_fs = np.zeros((X_nat.shape[0], nf * p), dtype=float)
    if X_nat.shape[0] > 0:
        rows = np.arange(X_nat.shape[0])[:, None]
        cols = inv_idx[:, None] * p + np.arange(p)[None, :]
        X_fs[rows, cols] = X_nat

    S_list: list[np.ndarray] = [
        np.diag(np.tile(np.concatenate([D, np.zeros(null_d)]), nf))
    ]
    for i in range(null_d):
        um = np.zeros(p, dtype=float)
        um[rank + i] = 1.0
        S_list.append(np.diag(np.tile(um, nf)))

    meta: dict[str, Any] = {
        "bs": "fs",
        "base_meta": base_meta,
        "P": P,
        "levels": levels,
        "base_rank": rank,
        "base_null_dim": null_d,
        "base_p": p,
        "rank": [rank * nf] + [nf] * null_d,
        "null_space_dim": 0,
    }
    return X_fs, S_list, meta


def predict_fs_basis(
    x_cont: np.ndarray,
    g_fac: np.ndarray,
    meta: dict[str, Any],
) -> np.ndarray:
    """Evaluate a compiled ``bs='fs'`` basis on new data; unseen levels return zero rows."""
    n = len(x_cont)
    levels = meta["levels"]
    nf = len(levels)
    p = int(meta["base_p"])
    if n == 0:
        return np.empty((0, nf * p), dtype=float)
    x_arr = np.asarray(x_cont)
    g_arr = np.asarray(g_fac)
    miss = _missing_mask(x_arr) | _missing_mask(g_arr)
    if np.any(miss):
        x_clean = np.array(
            [0.0 if m else float(v) for v, m in zip(x_arr, miss)], dtype=float
        )
    else:
        x_clean = np.asarray(x_arr, dtype=float)
    Xb = predict_smooth_basis(x_clean, meta["base_meta"]) @ meta["P"]
    X_out = np.zeros((n, nf * p), dtype=float)
    _, matched, idx = _match_levels(g_arr, levels)
    matched &= ~miss
    if np.any(matched):
        rows = np.flatnonzero(matched)
        cols = idx[rows, None] * p + np.arange(p)[None, :]
        X_out[rows[:, None], cols] = Xb[rows]
    if np.any(miss):
        X_out[miss, :] = np.nan
    return X_out
