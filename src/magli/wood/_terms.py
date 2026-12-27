"""Term classes for Wood GAM backend: spline, tensor product, factor, and linear terms."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import linalg

from .._linalg import _khatri_rao, _kron_blocks
from .._terms import _FactorTerm, _LinearTerm
from .._terms import _Term as _WoodTerm
from .._validation import (
    _expand_per_axis,
    _is_factor_column,
    _missing_mask,
    _pop_alias,
    _require_bool,
    _require_int,
    _require_nonneg_float,
)
from ._smooths import (
    _pair_m,
    _tp_default_k,
    _tp_default_m,
    _tp_null_dim,
    absorb_sum_to_zero_constraint,
    build_fs_basis,
    build_smooth_basis,
    predict_fs_basis,
    predict_smooth_basis,
    rescale_penalty,
)


def _factor_levels(col: np.ndarray) -> np.ndarray:
    """Return sorted unique levels for a categorical/factor column."""
    try:
        return np.unique(np.asarray(col).ravel())
    except TypeError as exc:
        raise ValueError(
            "Factor 'by' requires uniformly typed values; mixed or unorderable types found."
        ) from exc


def _factor_by_mask(by_col: np.ndarray, level: Any) -> np.ndarray:
    """Return 1.0 where ``by_col == level``, 0.0 for other/unseen levels, NaN where missing."""
    arr = np.asarray(by_col).ravel()
    miss = _missing_mask(arr)
    out = np.zeros(len(arr), dtype=float)
    lev_kind = np.asarray(level).dtype.kind
    if arr.dtype == object or arr.dtype.kind != lev_kind:
        if not (
            (arr.dtype.kind in ("U", "S") and lev_kind not in ("U", "S"))
            or (lev_kind in ("U", "S") and arr.dtype.kind not in ("U", "S", "O"))
        ):
            for i in range(len(arr)):
                if not miss[i] and arr[i] == level:
                    out[i] = 1.0
    else:
        eq = arr == level
        out[(~miss) & np.asarray(eq, dtype=bool)] = 1.0
    if np.any(miss):
        out[miss] = np.nan
    return out


def _resolve_xt_base_bs(xt: Any) -> str:
    """Resolve ``xt`` marginal basis name for ``bs='fs'`` (matches R ``mgcv`` default ``'tp'``)."""
    if xt is None:
        return "tp"
    if isinstance(xt, str):
        return xt.lower()
    if isinstance(xt, dict):
        bs = xt.get("bs", "tp")
        if not isinstance(bs, str):
            raise ValueError(f"xt['bs'] must be a string, got {bs!r}.")
        return bs.lower()
    raise ValueError(f"xt must be a basis name string or dict with 'bs', got {xt!r}.")


def _split_factor_by_sp(
    raw_sp: Any,
    fx: bool,
    n_levels: int,
    d: int,
    select: bool,
    select_extra: tuple[int, int],
) -> list[list[float | None] | None]:
    """Resolve ``sp`` / ``fx`` across ``n_levels`` expanded factor-``by`` smooths."""
    if fx:
        return [[0.0] * d for _ in range(n_levels)]
    if raw_sp is None:
        return [None] * n_levels
    is_seq = isinstance(raw_sp, (list, tuple, np.ndarray)) and not (
        isinstance(raw_sp, np.ndarray) and raw_sp.ndim == 0
    )
    if not is_seq:
        parsed = _parse_wood_sp(raw_sp, False, select, d=d, select_extra=select_extra)
        return [list(parsed) if parsed is not None else None for _ in range(n_levels)]
    seq = list(raw_sp)
    has_nested = any(
        isinstance(v, (list, tuple, np.ndarray))
        and not (isinstance(v, np.ndarray) and v.ndim == 0)
        for v in seq
    )
    if has_nested:
        if len(seq) != n_levels:
            raise ValueError(
                f"Factor-by sp sequence length ({len(seq)}) must match number of factor levels ({n_levels})."
            )
        return [
            _parse_wood_sp(el, False, select, d=d, select_extra=select_extra)
            for el in seq
        ]
    if d == 1 and not (select and select_extra[1] == 1):
        if len(seq) == n_levels:
            return [
                _parse_wood_sp(el, False, select, d=1, select_extra=select_extra)
                for el in seq
            ]
        if len(seq) == 1:
            parsed = _parse_wood_sp(seq[0], False, select, d=1, select_extra=select_extra)
            return [list(parsed) if parsed is not None else None for _ in range(n_levels)]
        raise ValueError(
            f"Factor-by sp sequence length ({len(seq)}) must match number of factor levels ({n_levels})."
        )
    # Broadcast a single penalty vector across all levels (e.g. te(x1, x2, by=g, sp=[s1, s2])
    # or s(x, by=g, sp=[main, null]) with select=True).
    parsed = _parse_wood_sp(seq, False, select, d=d, select_extra=select_extra)
    return [list(parsed) if parsed is not None else None for _ in range(n_levels)]


def _apply_spline_select_and_sp(term: _WoodSplineTerm) -> None:
    """Append null-space penalty if ``select=True`` and align ``_penalty_user_sp``."""
    if term.select and not (
        term._user_sp is not None and all(v == 0.0 for v in term._user_sp)
    ):
        had_null = len(term._penalties)
        _append_select_null_penalty(term._penalties)
        added_null = len(term._penalties) > had_null
        if term._user_sp is not None:
            if not added_null:
                if len(term._user_sp) > len(term._penalties):
                    raise ValueError(
                        f"Smooth has no null-space penalty to assign extra sp "
                        f"(got {len(term._user_sp)} values for {len(term._penalties)} penalty)."
                    )
                term._penalty_user_sp = list(term._user_sp)
            elif len(term._user_sp) == 2:
                term._penalty_user_sp = list(term._user_sp)
            elif any(v is not None and v != 0.0 for v in term._user_sp):
                raise ValueError(
                    "select=True adds a null-space penalty; specify sp as "
                    "(main, null_space) or use sp=0 for fx=TRUE."
                )
            else:
                term._penalty_user_sp = [*list(term._user_sp), None]
        else:
            term._penalty_user_sp = None
    else:
        term._penalty_user_sp = (
            list(term._user_sp[: len(term._penalties)])
            if term._user_sp is not None
            else None
        )


def _apply_tensor_select_and_sp(term: _WoodTensorTerm) -> None:
    """Append null-space penalty if ``select=True`` and align ``_penalty_user_sp``."""
    if term.select and not (
        term._user_sp is not None and all(v == 0.0 for v in term._user_sp)
    ):
        if term._user_sp is not None:
            if len(term._user_sp) == term.d + 1:
                zeros = [
                    i for i, v in enumerate(term._user_sp[: term.d]) if v == 0.0
                ]
                if 0 < len(zeros) < term.d:
                    keep = [i for i in range(term.d) if i not in zeros]
                    term._penalties = [term._penalties[i] for i in keep]
                    base_user_sp = [term._user_sp[i] for i in keep]
                else:
                    base_user_sp = list(term._user_sp[: term.d])
                null_user_sp: list[float | None] | None = [term._user_sp[-1]]
            else:
                zeros = [i for i, v in enumerate(term._user_sp) if v == 0.0]
                if 0 < len(zeros) < len(term._user_sp):
                    keep = [i for i in range(len(term._user_sp)) if i not in zeros]
                    term._penalties = [term._penalties[i] for i in keep]
                    base_user_sp = [term._user_sp[i] for i in keep]
                else:
                    base_user_sp = list(term._user_sp)
                null_user_sp = None
            had_null = len(term._penalties)
            _append_select_null_penalty(term._penalties)
            added_null = len(term._penalties) > had_null
            if added_null:
                if null_user_sp is None and any(
                    v is not None and v != 0.0 for v in base_user_sp
                ):
                    raise ValueError(
                        "select=True adds a null-space penalty; specify sp of "
                        "length d+1 or use sp=0 for fx=TRUE."
                    )
                term._penalty_user_sp = base_user_sp + (
                    null_user_sp if null_user_sp is not None else [None]
                )
            else:
                if null_user_sp is not None:
                    raise ValueError(
                        f"Tensor smooth has no null-space penalty to assign extra sp "
                        f"(got {len(term._user_sp)} values for {len(term._penalties)} penalties)."
                    )
                term._penalty_user_sp = base_user_sp
        else:
            term._penalty_user_sp = None
            _append_select_null_penalty(term._penalties)
    else:
        term._penalty_user_sp = (
            list(term._user_sp[: len(term._penalties)])
            if term._user_sp is not None
            else None
        )


def _validate_by(by: int | None) -> int | None:
    """Validate optional varying-coefficient feature index."""
    if by is None:
        return None
    if not isinstance(by, (int, np.integer)) or isinstance(by, bool) or int(by) < 0:
        raise ValueError("by must be a non-negative integer feature index.")
    return int(by)


def _cached_columns(term: Any, curr_cols: np.ndarray) -> np.ndarray | None:
    """Return cached compiled design block if curr_cols exactly matches training columns."""
    if (
        term._cached_cols is not None
        and curr_cols.shape == term._cached_cols.shape
        and np.array_equal(curr_cols, term._cached_cols)
    ):
        return term._cached_X
    return None


def _by_allows_constraint(by_col: np.ndarray) -> bool:
    """mgcv keeps the smooth constraint for constant nonnegative numeric by."""
    if np.all(by_col == 0.0):
        return False  # documented magli extension; mgcv gam errors on zero by
    by_sd = float(np.std(by_col, ddof=1)) if by_col.size > 1 else 0.0
    by_mean = float(np.mean(by_col))
    return bool(by_sd <= by_mean * np.finfo(float).eps * 1000.0)


def _apply_by_and_constraint(
    X_raw: np.ndarray,
    S_scaled: list[np.ndarray],
    x: np.ndarray,
    by: int | None,
    absorb_cons: bool,
    *,
    skip_cons: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, bool]:
    """Apply optional varying-coefficient ``by`` scaling and sum-to-zero absorption."""
    by_absorbs = False
    if by is not None:
        by_col = np.asarray(x[:, by], dtype=float).ravel()
        X_raw = X_raw * by_col[:, None]
        by_absorbs = _by_allows_constraint(by_col)

    if skip_cons or not absorb_cons or (by is not None and not by_absorbs):
        return X_raw, S_scaled, np.eye(X_raw.shape[1]), False
    X_abs, pens, Z = absorb_sum_to_zero_constraint(X_raw, S_scaled)
    return X_abs, pens, Z, True


def _append_select_null_penalty(penalties: list[np.ndarray]) -> None:
    """Append R mgcv's null-space penalty H = U_0 U_0^T for select=True."""
    if not penalties:
        return
    S_sum = sum(penalties)
    ev, evec = np.linalg.eigh(S_sum)
    null_mask = ev <= np.finfo(float).eps ** 0.66 * max(float(ev[-1]), 1e-12)
    if np.any(null_mask):
        U0 = evec[:, null_mask]
        H = U0 @ U0.T
        penalties.append(0.5 * (H + H.T))


def _dependent_smooth_columns(
    X1: np.ndarray, X2: np.ndarray, tol: float
) -> np.ndarray:
    """Indices of X2 columns dependent on X1, mirroring mgcv::fixDependence."""
    if X2.shape[1] == 0:
        return np.array([], dtype=int)
    Q1, R1, _ = linalg.qr(X1, mode="economic", pivoting=True, check_finite=False)
    R11 = abs(float(R1[0, 0])) if R1.size else 0.0
    if R11 == 0.0:
        return np.array([], dtype=int)
    r1 = int(np.sum(np.abs(np.diag(R1)) > R11 * tol))
    Q1 = Q1[:, :r1]
    proj = X2 - Q1 @ (Q1.T @ X2)
    _, R2, piv = linalg.qr(proj, mode="economic", pivoting=True, check_finite=False)
    r = R2.shape[0]
    if r == 0:
        return np.arange(X2.shape[1], dtype=int)
    k = r
    while k > 0 and np.mean(np.abs(R2[k - 1 : r, k - 1 : r])) < R11 * tol:
        k -= 1
    if k >= r:
        return np.array([], dtype=int)
    return np.asarray(piv[k:r], dtype=int)


def _drop_smooth_columns(term: Any, drop: np.ndarray) -> None:
    """Drop smooth coefficient columns and matching penalty rows/cols in place."""
    keep = np.ones(term.n_coefs, dtype=bool)
    keep[np.asarray(drop, dtype=int)] = False
    term._Z = term._Z[:, keep]
    term._penalties = [S[np.ix_(keep, keep)] for S in term._penalties]
    if term._cached_X is not None:
        term._cached_X = term._cached_X[:, keep]
    term.n_coefs = int(np.sum(keep))


def _augment_smooth_matrix(
    X: np.ndarray, penalties: list[np.ndarray], n: int, np_total: int, start: int
) -> np.ndarray:
    """Build mgcv::augment.smX equivalent [X; penalty sqrt] for side constraints."""
    p = X.shape[1]
    Xa = np.zeros((n + np_total, p), dtype=float)
    Xa[:n, :] = X
    if penalties and p > 0:
        ind0 = np.mean(np.abs(penalties[0]), axis=0) != 0.0
        if np.any(ind0):
            sqrmaX = float(np.mean(np.abs(X[:, ind0])) ** 2)
        else:
            sqrmaX = float(np.mean(np.abs(X)) ** 2)
        St = np.zeros((p, p), dtype=float)
        for S in penalties:
            ind = np.mean(np.abs(S), axis=0) != 0.0
            if not np.any(ind):
                continue
            denom = float(np.mean(np.abs(S[np.ix_(ind, ind)])))
            if denom > 0.0:
                St += S * (sqrmaX / denom)
        St = 0.5 * (St + St.T)
        if np.any(St):
            ev, vec = np.linalg.eigh(St)
            ev = np.maximum(ev, 0.0)
            M = (vec * np.sqrt(ev)[None, :]) @ vec.T
            Xa[n + start : n + start + p, :] = M
    return Xa


def apply_side_constraints(
    terms: list[Any], x: np.ndarray, fit_intercept: bool
) -> None:
    """Apply mgcv gam.side-equivalent identifiability drops to overlapping smooths."""
    infos = []
    smooth_terms = []
    for idx, term in enumerate(terms):
        if isinstance(term, _WoodSplineTerm):
            if term.bs in ("re", "fs"):
                continue
            dim, feats, by = term.d, list(term.features), term.by
            by_lev = term.by_level if term._by_is_factor else None
        elif isinstance(term, _WoodTensorTerm):
            if all(b == "re" for b in term.bs_per):
                continue
            dim, feats, by = term.d, term.features, term.by
            by_lev = term.by_level if term._by_is_factor else None
        else:
            continue
        keys = {(f, by, by_lev) for f in feats}
        infos.append((dim, idx, term, keys))
        smooth_terms.append((idx, term))
    if len(infos) < 2:
        return
    # mgcv assigns global penalty-block offsets over all smooth terms in formula order.
    offsets = {}
    cursor = 0
    for idx, term in smooth_terms:
        offsets[idx] = cursor
        cursor += term.n_coefs
    np_total = cursor

    infos.sort(key=lambda item: (item[0], item[1]))
    n = x.shape[0]
    tol = np.sqrt(np.finfo(float).eps)
    processed: list[tuple[int, set[tuple[int, int | None, Any]]]] = []
    aug_cache = {}
    for _dim, idx, term, keys in infos:
        B = term.build_columns(x)
        pens = term.build_penalties()
        user_sp = getattr(term, "_penalty_user_sp", None)
        if user_sp is None:
            user_sp = getattr(term, "_user_sp", None)
        if user_sp is not None:
            pens = [
                P
                for idx_p, P in enumerate(pens)
                if not (idx_p < len(user_sp) and user_sp[idx_p] == 0.0)
            ]
        Xa = _augment_smooth_matrix(B, pens, n, np_total, offsets[idx])
        aug_cache[idx] = Xa
        prev = [aug_cache[p_idx] for (p_idx, pkeys) in processed if pkeys & keys]
        if prev:
            blocks = (
                [np.concatenate([np.ones(n), np.zeros(np_total)])[:, None]]
                if fit_intercept
                else []
            )
            blocks.extend(prev)
            X1 = np.hstack(blocks)
            drop = _dependent_smooth_columns(X1, Xa, tol)
            if drop.size:
                _drop_smooth_columns(term, drop)
                keep = np.ones(Xa.shape[1], dtype=bool)
                keep[np.asarray(drop, dtype=int)] = False
                aug_cache[idx] = Xa[:, keep]
        processed.append((idx, keys))


def _marginal_null_dim(bs: str, m: Any) -> int:
    """Return uncentered penalty null-space dimension for a marginal Wood basis."""
    bs_l = str(bs).lower()
    if bs_l in ("cs", "ts", "re"):
        return 0
    if bs_l == "cc":
        return 1
    if bs_l in ("tp", "cr"):
        return 2
    try:
        if bs_l == "cp":
            return 0 if _pair_m(m, (2, 2))[1] == 0 else 1
        if bs_l == "ps":
            return _pair_m(m, (2, 2))[1]
        if bs_l in ("bs", "b"):
            return _pair_m(m, (3, 2), bs_mode=True)[1]
    except ValueError:
        return 2
    return 2


def _select_extra_range(
    bs_per: list[str],
    m_per: list[Any],
    interaction: bool,
    absorb_cons: bool,
    by: int | None,
) -> tuple[int, int]:
    """Return (min_extra, max_extra) null-space penalties added by select=True."""
    m_nulls = [_marginal_null_dim(b, m_i) for b, m_i in zip(bs_per, m_per)]
    if interaction:
        prod_ti = int(
            np.prod(
                [mn if b == "re" else max(mn - 1, 0) for b, mn in zip(bs_per, m_nulls)]
            )
        )
        e = int(prod_ti > 0)
        return (e, e)
    prod_null = int(np.prod(m_nulls))
    null_abs = (
        max(prod_null - 1, 0)
        if (absorb_cons and "re" not in bs_per)
        else prod_null
    )
    if by is not None:
        return (int(min(null_abs, prod_null) > 0), int(max(null_abs, prod_null) > 0))
    e = int(null_abs > 0)
    return (e, e)


def _parse_wood_sp(
    sp: float | Sequence[float | None] | None,
    fx: bool,
    select: bool,
    d: int,
    *,
    select_extra: tuple[int, int] | None = None,
) -> list[float | None] | None:
    """Validate fx, scalar/sequence sp, and select=True penalty lengths for Wood terms."""
    fx = _require_bool(fx, "fx")
    if fx and sp is not None:
        raise ValueError("Specify only one of 'fx=True' or 'sp'.")
    if fx:
        sp = 0.0
    lo_e, hi_e = (
        (0, 0) if not select else ((1, 1) if select_extra is None else select_extra)
    )
    if sp is None:
        return None
    if isinstance(sp, (list, tuple, np.ndarray)) and not (
        isinstance(sp, np.ndarray) and sp.ndim == 0
    ):
        vals: list[float | None] = [
            None if v is None else _require_nonneg_float(v, "lam' / 'sp")
            for v in sp
        ]
        if hi_e == 0:
            partial_zero_te = (
                select
                and d > 1
                and len(vals) == d + 1
                and 0 < sum(v == 0.0 for v in vals[:d]) < d
            )
            if len(vals) != d and not partial_zero_te:
                raise ValueError(
                    "sp sequence must have length 1 for this smooth."
                    if d == 1
                    else f"sp length ({len(vals)}) must match number of features ({d})."
                )
        elif lo_e == 1:
            if len(vals) == d and any(v is not None and v != 0.0 for v in vals):
                raise ValueError(
                    "select=True adds a null-space penalty; specify sp as "
                    "(main, null_space) or use sp=0 for fx=TRUE."
                    if d == 1
                    else "select=True adds a null-space penalty; specify sp of "
                    "length d+1 or use sp=0 for fx=TRUE."
                )
            if len(vals) not in (d, d + 1):
                raise ValueError(
                    "select=True requires sp of length 2 (main, null_space)."
                    if d == 1
                    else f"sp length ({len(vals)}) must be {d} or {d + 1}."
                )
        elif len(vals) not in (d, d + 1):
            raise ValueError(
                "select=True requires sp of length 1 or 2 for this smooth."
                if d == 1
                else f"sp length ({len(vals)}) must be {d} or {d + 1}."
            )
        return vals
    val = _require_nonneg_float(sp, "lam' / 'sp")
    if lo_e == 1 and val != 0.0:
        raise ValueError(
            "select=True adds a null-space penalty; specify sp as "
            "(main, null_space) or use sp=0 for fx=TRUE."
            if d == 1
            else "select=True adds a null-space penalty; specify sp of "
            "length d+1 or use sp=0 for fx=TRUE."
        )
    return [val] * d


class _WoodSplineTerm(_WoodTerm):
    """Univariate or multivariate isotropic smooth term s(...), or factor-smooth bs='fs'."""

    def __init__(
        self,
        feature: int,
        k: int | None = None,
        bs: str = "tp",
        sp: float | None = None,
        fx: bool = False,
        m: int | tuple[int, int] | None = None,
        knots: np.ndarray | None = None,
        constraint: str | None = None,
        by: int | None = None,
        select: bool = False,
        absorb_cons: bool = True,
        *,
        features: list[int] | None = None,
        by_factor: bool | None = None,
        xt: Any = None,
        fs_factor: int | None = None,
    ) -> None:
        self.features = (
            [int(f) for f in features] if features is not None else [int(feature)]
        )
        self.feature = self.features[0]
        self.d = len(self.features)
        self.bs = bs.lower()
        self.select = _require_bool(select, "select")
        self.absorb_cons = _require_bool(absorb_cons, "absorb_cons")
        self.xt = xt
        self.fs_factor = int(fs_factor) if fs_factor is not None else None
        self.by_factor: bool | None = (
            None if by_factor is None else _require_bool(by_factor, "by_factor")
        )
        self.by_level: Any = None
        self._by_is_factor: bool = False
        self._fs_cont_idx: int = self.feature
        self._fs_fac_idx: int | None = None
        if constraint is not None and constraint != "periodic":
            raise ValueError(
                f"Unsupported constraint '{constraint}' for Wood backend. "
                "Wood backend natively supports 'periodic' (bs='cc'). For soft shape "
                "constraints (monotonicity, convexity), use magli.eilers.GAMCore."
            )
        if constraint == "periodic" and self.bs not in ("cc", "cp"):
            self.bs = "cc"
        self.m = m
        self.knots = knots
        self.by = _validate_by(by)
        if self.by_factor is not None and self.by is None:
            raise ValueError("'by_factor' requires 'by=' to be specified.")
        if self.bs == "fs":
            if self.by is not None:
                raise ValueError("bs='fs' cannot be combined with 'by='.")
            if features is None or len(features) != 2:
                raise ValueError(
                    "bs='fs' requires exactly 2 features: s(x, g, bs='fs')."
                )
            if self.features[0] == self.features[1]:
                raise ValueError("bs='fs' requires 2 distinct features.")
            if self.fs_factor is not None and self.fs_factor not in self.features:
                raise ValueError("fs_factor must be one of the two s(..., bs='fs') features.")
            _resolve_xt_base_bs(self.xt)
            self.k = 10 if k is None else _require_int(k, "n_splines (k)")
            if self.k < 3:
                raise ValueError("n_splines (k) must be at least 3.")
        else:
            if self.xt is not None:
                raise ValueError("'xt' is only supported for bs='fs'.")
            if self.fs_factor is not None:
                raise ValueError("'fs_factor' is only supported for bs='fs'.")
            if self.d > 1:
                if self.bs not in ("tp", "ts"):
                    raise ValueError(
                        f"Smooth bs='{self.bs}' accepts only 1 feature; "
                        "use bs='tp' or 'ts' for multivariate smooths."
                    )
                if len(set(self.features)) != self.d:
                    raise ValueError("Multivariate s() requires distinct features.")
                m_eff = _tp_default_m(self.d) if m is None else _require_int(m, "m")
                if m_eff < 1 or 2 * m_eff <= self.d:
                    raise ValueError(
                        f"Thin plate penalty order m={m_eff} must satisfy 2*m > d (got d={self.d})."
                    )
                min_k = _tp_null_dim(self.d, m_eff) + 1
                self.k = (
                    _tp_default_k(self.d, m_eff)
                    if k is None
                    else _require_int(k, "n_splines (k)")
                )
                if self.k < min_k:
                    raise ValueError(
                        f"n_splines (k) must be at least {min_k} for {self.d}D "
                        f"bs='{self.bs}' with m={m_eff}, got {self.k}."
                    )
            else:
                self.k = 10 if k is None else _require_int(k, "n_splines (k)")
                min_k = 1 if self.bs == "re" else 3
                if self.k < min_k:
                    raise ValueError(f"n_splines (k) must be at least {min_k}.")
        fx_b = _require_bool(fx, "fx")
        if fx_b and sp is not None:
            raise ValueError("Specify only one of 'fx=True' or 'sp'.")
        self._fx = fx_b
        self._raw_sp: Any = sp
        self._sel_range = _select_extra_range(
            [self.bs], [self.m], False, self.absorb_cons, self.by
        )
        # Defer sp length validation for bs='fs' and potential factor-by until compile/expand.
        if self.bs == "fs" or (self.by is not None and self.by_factor is not False):
            self.sp: list[float | None] | None = None
            self._user_sp: list[float | None] | None = None
        else:
            self.sp = _parse_wood_sp(sp, fx_b, select, d=1, select_extra=self._sel_range)
            self._user_sp = list(self.sp) if self.sp is not None else None
        self._penalty_user_sp: list[float | None] | None = None
        self._Z: np.ndarray | None = None
        self._penalties: list[np.ndarray] = []
        self._meta: dict[str, Any] = {}
        self._cached_cols: np.ndarray | None = None
        self._cached_X: np.ndarray | None = None
        self._has_centering_cons: bool = False
        self.n_coefs = 0

    def _resolve_fs_cols(self, x: np.ndarray, table_cat_cols: set[int] | tuple[int, ...] = ()) -> tuple[int, int]:
        f0, f1 = self.features[0], self.features[1]
        if self.fs_factor is not None:
            g_idx = self.fs_factor
            x_idx = f1 if f0 == g_idx else f0
            return x_idx, g_idx
        cat_set = set(table_cat_cols)
        is_cat0 = _is_factor_column(x[:, f0], table_is_cat=(f0 in cat_set))
        is_cat1 = _is_factor_column(x[:, f1], table_is_cat=(f1 in cat_set))
        if is_cat0 and is_cat1:
            raise ValueError("fs smooths can only have one factor argument.")
        if not is_cat0 and not is_cat1:
            raise ValueError(
                "bs='fs' requires one factor column; wrap an integer-coded factor with f(g)."
            )
        return (f1, f0) if is_cat0 else (f0, f1)

    def _extract_smooth_input(self, x: np.ndarray) -> np.ndarray:
        if self.bs == "re":
            return np.asarray(x[:, self.feature]).ravel()
        if self.d == 1:
            return np.asarray(x[:, self.feature], dtype=float).ravel()
        return np.asarray(x[:, self.features], dtype=float)

    def _extract_cols(self, x: np.ndarray) -> np.ndarray:
        if self.bs == "fs":
            assert self._fs_fac_idx is not None
            return np.asarray(x[:, [self._fs_cont_idx, self._fs_fac_idx]])
        cols = list(self.features) + ([self.by] if self.by is not None else [])
        return (
            np.asarray(x[:, cols])
            if (self.bs == "re" or self._by_is_factor)
            else np.asarray(x[:, cols], dtype=float)
        )

    def _compile_fs(self, x: np.ndarray, table_cat_cols: set[int] | tuple[int, ...] = ()) -> None:
        x_idx, g_idx = self._resolve_fs_cols(x, table_cat_cols)
        self._fs_cont_idx = x_idx
        self._fs_fac_idx = g_idx
        base_bs = _resolve_xt_base_bs(self.xt)
        X_fs, S_list, self._meta = build_fs_basis(
            np.asarray(x[:, x_idx], dtype=float).ravel(),
            np.asarray(x[:, g_idx]).ravel(),
            k=self.k,
            base_bs=base_bs,
            knots=self.knots,
            m=self.m,
        )
        self._penalties, _ = rescale_penalty(X_fs, S_list)
        n_pens = len(self._penalties)
        if self._fx:
            self._user_sp = [0.0] * n_pens
        elif self._raw_sp is None:
            self._user_sp = None
        elif isinstance(self._raw_sp, (list, tuple, np.ndarray)) and not (
            isinstance(self._raw_sp, np.ndarray) and self._raw_sp.ndim == 0
        ):
            vals = [
                None if v is None else _require_nonneg_float(v, "lam' / 'sp")
                for v in self._raw_sp
            ]
            if len(vals) != n_pens:
                raise ValueError(
                    f"sp length ({len(vals)}) must match number of bs='fs' penalties ({n_pens})."
                )
            self._user_sp = vals
        else:
            v = _require_nonneg_float(self._raw_sp, "lam' / 'sp")
            self._user_sp = [v] * n_pens
        self._penalty_user_sp = (
            list(self._user_sp) if self._user_sp is not None else None
        )
        self._Z = np.eye(X_fs.shape[1])
        self._has_centering_cons = False
        self.n_coefs = X_fs.shape[1]
        self._cached_cols = self._extract_cols(x)
        self._cached_X = X_fs

    def expand_factor_by(
        self, x: np.ndarray, table_cat_cols: set[int] | tuple[int, ...] = ()
    ) -> list[_WoodSplineTerm] | None:
        """Expand a factor-``by`` smooth into one term per unique level, matching R ``mgcv``."""
        if self.by is None or self.bs == "fs":
            return None
        is_fac = (
            bool(self.by_factor)
            if self.by_factor is not None
            else _is_factor_column(x[:, self.by], table_is_cat=(self.by in set(table_cat_cols)))
        )
        if not is_fac:
            return None
        by_col = np.asarray(x[:, self.by]).ravel()
        levels = _factor_levels(by_col)
        col = self._extract_smooth_input(x)
        X_raw, S_list, meta = build_smooth_basis(
            col, bs=self.bs, k=self.k, knots=self.knots, m=self.m
        )
        S_scaled, _ = rescale_penalty(X_raw, S_list)
        if self.bs == "re" or not self.absorb_cons:
            X_base, S_base, Z_base, has_cons = (
                X_raw, S_scaled, np.eye(X_raw.shape[1]), False
            )
        else:
            X_base, S_base, Z_base = absorb_sum_to_zero_constraint(X_raw, S_scaled)
            has_cons = True
        sp_per_lvl = _split_factor_by_sp(
            self._raw_sp, self._fx, len(levels), 1, self.select, self._sel_range
        )
        expanded: list[_WoodSplineTerm] = []
        for lev, sp_lvl in zip(levels, sp_per_lvl):
            t = copy.copy(self)
            t.by_level = lev
            t._by_is_factor = True
            t._meta = meta
            t._Z = Z_base.copy()
            t._penalties = [P.copy() for P in S_base]
            t._has_centering_cons = has_cons
            t.sp = list(sp_lvl) if sp_lvl is not None else None
            t._user_sp = list(sp_lvl) if sp_lvl is not None else None
            _apply_spline_select_and_sp(t)
            mask = _factor_by_mask(by_col, lev)
            X_lvl = X_base * mask[:, None]
            t.n_coefs = X_lvl.shape[1]
            t._cached_cols = t._extract_cols(x)
            t._cached_X = X_lvl
            expanded.append(t)
        return expanded

    def compile(
        self, x: np.ndarray, table_cat_cols: set[int] | tuple[int, ...] = ()
    ) -> None:
        if self.bs == "fs":
            self._compile_fs(x, table_cat_cols)
            return
        if self.by is not None and self._user_sp is None and (self._fx or self._raw_sp is not None):
            self.sp = _parse_wood_sp(
                self._raw_sp, self._fx, self.select, d=1, select_extra=self._sel_range
            )
            self._user_sp = list(self.sp) if self.sp is not None else None
        col = self._extract_smooth_input(x)
        X_raw, S_list, self._meta = build_smooth_basis(
            col, bs=self.bs, k=self.k, knots=self.knots, m=self.m
        )
        S_scaled, _ = rescale_penalty(X_raw, S_list)
        X_abs, self._penalties, self._Z, self._has_centering_cons = (
            _apply_by_and_constraint(
                X_raw, S_scaled, x, self.by, self.absorb_cons, skip_cons=(self.bs == "re")
            )
        )
        _apply_spline_select_and_sp(self)
        self.n_coefs = X_abs.shape[1]
        self._cached_cols = self._extract_cols(x)
        self._cached_X = X_abs

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        if self.bs == "fs":
            if self._Z is None:
                self.compile(x)
            curr_cols = self._extract_cols(x)
            cached = _cached_columns(self, curr_cols)
            if cached is not None:
                return cached
            assert self._fs_fac_idx is not None
            return predict_fs_basis(
                np.asarray(x[:, self._fs_cont_idx]).ravel(),
                np.asarray(x[:, self._fs_fac_idx]).ravel(),
                self._meta,
            )
        col = self._extract_smooth_input(x)
        if self._Z is None:
            self.compile(x)
        curr_cols = self._extract_cols(x)
        cached = _cached_columns(self, curr_cols)
        if cached is not None:
            return cached
        B = predict_smooth_basis(col, self._meta) @ self._Z
        if self.by is not None:
            if self._by_is_factor:
                B = B * _factor_by_mask(x[:, self.by], self.by_level)[:, None]
            else:
                by_col = np.asarray(x[:, self.by], dtype=float).ravel()
                B = B * by_col[:, None]
        return B

    def build_penalties(self) -> list[np.ndarray]:
        return [p.copy() for p in self._penalties]


class _WoodTensorTerm(_WoodTerm):
    """Tensor product smooth te(x1, x2, bs='cr', k=5), or ti() pure interaction."""

    def __init__(
        self,
        features: list[int],
        k: int | list[int] = 5,
        bs: str | list[str] = "cr",
        sp: float | list[float] | None = None,
        fx: bool = False,
        m: int | list[Any] | None = None,
        knots: np.ndarray | list[Any] | None = None,
        interaction: bool = False,
        by: int | None = None,
        select: bool = False,
        absorb_cons: bool = True,
        *,
        by_factor: bool | None = None,
    ) -> None:
        self.interaction = interaction
        self.select = _require_bool(select, "select")
        self.absorb_cons = _require_bool(absorb_cons, "absorb_cons")
        self.kind = "ti" if interaction else "te"
        self.features = [int(f) for f in features]
        self.d = len(self.features)
        if self.d < 2:
            raise ValueError(
                "Tensor product term requires at least 2 features."
            )

        self.k_per = _expand_per_axis(
            k, self.d, "k", lambda v: _require_int(v, "n_splines (k)")
        )
        self.bs_per = _expand_per_axis(
            bs, self.d, "bs", lambda v: str(v).lower()
        )
        for kv, bsv in zip(self.k_per, self.bs_per):
            min_k = 1 if bsv == "re" else 3
            if kv < min_k:
                raise ValueError(f"n_splines (k) must be at least {min_k}.")

        self.by = _validate_by(by)
        self.by_factor: bool | None = (
            None if by_factor is None else _require_bool(by_factor, "by_factor")
        )
        if self.by_factor is not None and self.by is None:
            raise ValueError("'by_factor' requires 'by=' to be specified.")
        self.by_level: Any = None
        self._by_is_factor: bool = False
        self.m_per = _expand_per_axis(m, self.d, "m", seq_types=(list, tuple))
        self._sel_range = _select_extra_range(
            self.bs_per, self.m_per, self.interaction, self.absorb_cons, self.by
        )
        fx_b = _require_bool(fx, "fx")
        if fx_b and sp is not None:
            raise ValueError("Specify only one of 'fx=True' or 'sp'.")
        self._fx = fx_b
        self._raw_sp: Any = sp
        if self.by is not None and self.by_factor is not False:
            self.sp: list[float | None] | None = None
            self._user_sp: list[float | None] | None = None
        else:
            self.sp = _parse_wood_sp(
                sp, fx_b, select, d=self.d, select_extra=self._sel_range
            )
            self._user_sp = list(self.sp) if self.sp is not None else None
        self._penalty_user_sp: list[float | None] | None = None
        self.knots_per: list[np.ndarray | None]
        if (
            isinstance(knots, (list, tuple))
            and knots
            and not any(isinstance(v, (list, tuple, np.ndarray)) or v is None for v in knots)
        ):
            self.knots_per = [np.asarray(knots, dtype=float)] * self.d
        else:
            self.knots_per = _expand_per_axis(knots, self.d, "knots", seq_types=(list, tuple))

        self._Z: np.ndarray | None = None
        self._penalties: list[np.ndarray] = []
        self._marginal_meta: list[dict] = []
        self._marginal_Z: list[np.ndarray] = []
        self._marginal_Xp_inv: list[np.ndarray | None] = []
        self._cached_cols: np.ndarray | None = None
        self._cached_X: np.ndarray | None = None
        self._has_centering_cons: bool = False
        self.n_coefs = 0

    def _extract_cols(self, x: np.ndarray) -> np.ndarray:
        cols = self.features + ([self.by] if self.by is not None else [])
        return (
            np.asarray(x[:, cols])
            if ("re" in self.bs_per or self._by_is_factor)
            else np.asarray(x[:, cols], dtype=float)
        )

    def _build_base(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray], list[dict], list[np.ndarray], list[np.ndarray | None]]:
        marg_X, marg_S = [], []
        marg_meta: list[dict] = []
        marg_Z: list[np.ndarray] = []
        marg_Xp_inv: list[np.ndarray | None] = []
        for i in range(self.d):
            col = (
                np.asarray(x[:, self.features[i]]).ravel()
                if self.bs_per[i] == "re"
                else np.asarray(x[:, self.features[i]], dtype=float).ravel()
            )
            Xi, Si, meta_i = build_smooth_basis(
                col,
                bs=self.bs_per[i],
                k=self.k_per[i],
                m=self.m_per[i],
                knots=self.knots_per[i],
            )
            Zi = None
            if self.interaction:  # mgcv ti(): absorb marginal constraint before np=TRUE reparameterization
                if self.bs_per[i] == "re":
                    Zi = np.eye(Xi.shape[1])
                else:
                    Xi, Si, Zi = absorb_sum_to_zero_constraint(Xi, Si)
                marg_Z.append(Zi)
            if self.bs_per[i] not in ("cr", "cs", "cc", "re"):  # cr/cs/cc set noterp=TRUE in mgcv; re is unordered factor
                x_p = np.linspace(float(col.min()), float(col.max()), Xi.shape[1])
                X_p = predict_smooth_basis(x_p, meta_i)
                if Zi is not None:
                    X_p = X_p @ Zi
                svd_u, svd_s, svd_vt = np.linalg.svd(X_p)
                if (
                    svd_s[0] > 0.0
                    and svd_s[-1] / svd_s[0] >= np.finfo(float).eps ** 0.66
                ):  # mgcv np=TRUE marginal reparameterization
                    Xp_inv = (svd_vt.T / svd_s[None, :]) @ svd_u.T
                    Xi = Xi @ Xp_inv
                    S_0 = Xp_inv.T @ Si[0] @ Xp_inv
                    Si = [0.5 * (S_0 + S_0.T)]
                    marg_Xp_inv.append(Xp_inv)
                else:
                    warnings.warn(
                        "Tensor marginal reparameterization skipped due to "
                        "ill-conditioning.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    marg_Xp_inv.append(None)
            else:
                marg_Xp_inv.append(None)
            ev_max = np.linalg.eigvalsh(Si[0])[-1]
            if ev_max > 0:
                Si[0] = Si[0] / ev_max
            marg_X.append(Xi)
            marg_S.append(Si[0])
            marg_meta.append(meta_i)

        X_te = _khatri_rao(marg_X)
        TS_list = [0.5 * (P_i + P_i.T) for P_i in _kron_blocks(marg_S)]
        S_scaled, _ = rescale_penalty(X_te, TS_list)
        return X_te, S_scaled, marg_meta, marg_Z, marg_Xp_inv

    def expand_factor_by(
        self, x: np.ndarray, table_cat_cols: set[int] | tuple[int, ...] = ()
    ) -> list[_WoodTensorTerm] | None:
        """Expand a factor-``by`` tensor smooth into one term per unique level."""
        if self.by is None:
            return None
        is_fac = (
            bool(self.by_factor)
            if self.by_factor is not None
            else _is_factor_column(x[:, self.by], table_is_cat=(self.by in set(table_cat_cols)))
        )
        if not is_fac:
            return None
        by_col = np.asarray(x[:, self.by]).ravel()
        levels = _factor_levels(by_col)
        X_te, S_scaled, marg_meta, marg_Z, marg_Xp_inv = self._build_base(x)
        if self.interaction or "re" in self.bs_per or not self.absorb_cons:
            X_base, S_base, Z_base, has_cons = (
                X_te, S_scaled, np.eye(X_te.shape[1]), False
            )
        else:
            X_base, S_base, Z_base = absorb_sum_to_zero_constraint(X_te, S_scaled)
            has_cons = True
        sp_per_lvl = _split_factor_by_sp(
            self._raw_sp, self._fx, len(levels), self.d, self.select, self._sel_range
        )
        expanded: list[_WoodTensorTerm] = []
        for lev, sp_lvl in zip(levels, sp_per_lvl):
            t = copy.copy(self)
            t.by_level = lev
            t._by_is_factor = True
            t._marginal_meta = list(marg_meta)
            t._marginal_Z = list(marg_Z)
            t._marginal_Xp_inv = list(marg_Xp_inv)
            t._Z = Z_base.copy()
            t._penalties = [P.copy() for P in S_base]
            t._has_centering_cons = has_cons
            t.sp = list(sp_lvl) if sp_lvl is not None else None
            t._user_sp = list(sp_lvl) if sp_lvl is not None else None
            _apply_tensor_select_and_sp(t)
            mask = _factor_by_mask(by_col, lev)
            X_lvl = X_base * mask[:, None]
            t.n_coefs = X_lvl.shape[1]
            t._cached_cols = t._extract_cols(x)
            t._cached_X = X_lvl
            expanded.append(t)
        return expanded

    def compile(self, x: np.ndarray) -> None:
        if self.by is not None and self._user_sp is None and (self._fx or self._raw_sp is not None):
            self.sp = _parse_wood_sp(
                self._raw_sp, self._fx, self.select, d=self.d, select_extra=self._sel_range
            )
            self._user_sp = list(self.sp) if self.sp is not None else None
        X_te, S_scaled, self._marginal_meta, self._marginal_Z, self._marginal_Xp_inv = (
            self._build_base(x)
        )
        X_abs, self._penalties, self._Z, self._has_centering_cons = (
            _apply_by_and_constraint(
                X_te,
                S_scaled,
                x,
                self.by,
                self.absorb_cons,
                skip_cons=(self.interaction or "re" in self.bs_per),
            )
        )
        _apply_tensor_select_and_sp(self)
        self.n_coefs = X_abs.shape[1]
        self._cached_cols = self._extract_cols(x)
        self._cached_X = X_abs

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        if self._Z is None:
            self.compile(x)
        curr_cols = self._extract_cols(x)
        cached = _cached_columns(self, curr_cols)
        if cached is not None:
            return cached
        marg_X = [
            predict_smooth_basis(
                np.asarray(x[:, self.features[i]]).ravel()
                if self.bs_per[i] == "re"
                else np.asarray(x[:, self.features[i]], dtype=float).ravel(),
                self._marginal_meta[i],
            )
            for i in range(self.d)
        ]
        if self.interaction:
            marg_X = [B @ Z for B, Z in zip(marg_X, self._marginal_Z)]
        marg_X = [
            B @ Xp_inv if Xp_inv is not None else B
            for B, Xp_inv in zip(marg_X, self._marginal_Xp_inv)
        ]
        res = _khatri_rao(marg_X) @ self._Z
        if self.by is not None:
            if self._by_is_factor:
                res = res * _factor_by_mask(x[:, self.by], self.by_level)[:, None]
            else:
                by_col = np.asarray(x[:, self.by], dtype=float).ravel()
                res = res * by_col[:, None]
        return res

    def build_penalties(self) -> list[np.ndarray]:
        return [p.copy() for p in self._penalties]


class _WoodFactorTerm(_FactorTerm):
    """Categorical factor term f(feature)."""

    def __init__(
        self, feature: int, coding: str = "dummy", full_levels: bool = False
    ) -> None:
        super().__init__(feature, lam=0.0, coding=coding, full_levels=full_levels)


_WoodLinearTerm = _LinearTerm


def _default_spline_m_1d(bs_val: str, spline_order: int) -> tuple[int, int] | None:
    bs_lower = str(bs_val).lower()
    order = int(spline_order)
    if bs_lower in ("bs", "b"):
        return (order, min(2, max(0, order)))
    if bs_lower in ("ps", "cp"):
        return (order - 1, 2)
    return None


def instantiate_wood_terms(
    configs: list[dict[str, Any]],
    select: bool = False,
    fit_intercept: bool = True,
    spline_order: int = 3,
) -> list[_WoodTerm]:
    """Instantiate Wood term objects from parsed formula config dicts."""
    n_onehot = sum(
        1
        for cfg in configs
        if cfg["type"] == "f" and cfg["kwargs"].get("coding", "dummy") == "one-hot"
    )
    if n_onehot > 0 and (fit_intercept or n_onehot > 1):
        raise ValueError(
            "f(..., coding='one-hot') in the Wood backend is collinear with the intercept "
            "(or another one-hot factor); use coding='dummy', fit_intercept=False, or s(..., bs='re')."
        )
    terms: list[_WoodTerm] = []
    spline_order = _require_int(spline_order, "spline_order")
    promote_dummy = (not fit_intercept) and n_onehot == 0
    promoted = False
    for cfg in configs:
        kind = cfg["type"]
        feats = cfg["features"]
        kw = dict(cfg["kwargs"])

        if kind == "s":
            bs_val = str(kw.pop("bs", "tp")).lower()
            constraint_val = kw.pop("constraint", None)
            if constraint_val == "periodic" and bs_val not in ("cc", "cp"):
                bs_val = "cc"
            k_val = _pop_alias(kw, "k", "n_splines")
            sp_val = _pop_alias(kw, "sp", "lam", None)
            fx_val = kw.pop("fx", False)
            by_val = kw.pop("by", None)
            by_factor_val = kw.pop("by_factor", None)
            xt_val = kw.pop("xt", None)
            fs_factor_val = kw.pop("fs_factor", None)
            absorb = True
            m_val = kw.pop("m", None)
            if m_val is None and spline_order != 3:
                eff_bs = _resolve_xt_base_bs(xt_val) if bs_val == "fs" else bs_val
                m_val = _default_spline_m_1d(eff_bs, spline_order)
            terms.append(
                _WoodSplineTerm(
                    feature=feats[0],
                    k=k_val,
                    bs=bs_val,
                    sp=sp_val,
                    fx=fx_val,
                    m=m_val,
                    knots=kw.pop("knots", None),
                    constraint=constraint_val,
                    by=by_val,
                    select=select,
                    absorb_cons=absorb,
                    features=feats,
                    by_factor=by_factor_val,
                    xt=xt_val,
                    fs_factor=fs_factor_val,
                )
            )
        elif kind in ("te", "ti"):
            bs_val = kw.pop("bs", "cr")
            k_val = _pop_alias(kw, "k", "n_splines")
            k_val = 5 if k_val is None else k_val
            sp_val = _pop_alias(kw, "sp", "lam", None)
            fx_val = kw.pop("fx", False)
            by_val = kw.pop("by", None)
            by_factor_val = kw.pop("by_factor", None)
            absorb = True
            m_val = kw.pop("m", None)
            if m_val is None and spline_order != 3:
                bs_per = [bs_val] * len(feats) if isinstance(bs_val, str) else list(bs_val)
                m_list = [_default_spline_m_1d(b, spline_order) for b in bs_per]
                if any(v is not None for v in m_list):
                    m_val = tuple(m_list)
            terms.append(
                _WoodTensorTerm(
                    features=feats,
                    k=k_val,
                    bs=bs_val,
                    sp=sp_val,
                    fx=fx_val,
                    m=m_val,
                    knots=kw.pop("knots", None),
                    interaction=kind == "ti",
                    by=by_val,
                    select=select,
                    absorb_cons=absorb,
                    by_factor=by_factor_val,
                )
            )
        elif kind == "f":
            coding_val = kw.pop("coding", "dummy")
            full_levels = False
            if coding_val == "dummy" and promote_dummy and not promoted:
                full_levels = True
                promoted = True
            terms.append(
                _WoodFactorTerm(
                    feature=feats[0], coding=coding_val, full_levels=full_levels
                )
            )
        elif kind == "l":
            terms.append(_WoodLinearTerm(feature=feats[0]))
        else:
            raise ValueError(f"Unknown term type '{kind}' in formula.")
        if kw:
            raise ValueError(f"Unrecognised kwargs for {kind}(): {list(kw)}")
    return terms


def expand_and_compile_wood_terms(
    base_terms: list[_WoodTerm],
    x: np.ndarray,
    table_cat_cols: set[int] | tuple[int, ...] = (),
) -> list[_WoodTerm]:
    """Expand factor-``by`` terms and compile all terms without mutating ``base_terms``."""
    out: list[_WoodTerm] = []
    for term in base_terms:
        if isinstance(term, (_WoodSplineTerm, _WoodTensorTerm)):
            expanded = term.expand_factor_by(x, table_cat_cols=table_cat_cols)
            if expanded is not None:
                out.extend(expanded)
                continue
            t = copy.copy(term)
            if isinstance(t, _WoodSplineTerm):
                t.compile(x, table_cat_cols=table_cat_cols)
            else:
                t.compile(x)
            out.append(t)
        else:
            t_other = copy.copy(term)
            t_other.compile(x)
            out.append(t_other)
    return out
