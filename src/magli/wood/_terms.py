"""Term classes for Wood GAM backend: spline, tensor product, factor, and linear terms."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import linalg

from .._base import (
    _expand_per_axis,
    _khatri_rao,
    _kron_blocks,
    _pop_alias,
    _require_bool,
    _require_int,
    _require_nonneg_float,
)
from ..eilers._terms import _FactorTerm, _LinearTerm, _Term as _WoodTerm
from ._smooths import (
    _pair_m,
    absorb_sum_to_zero_constraint,
    build_smooth_basis,
    predict_smooth_basis,
    rescale_penalty,
)


def _validate_by(by: Optional[int]) -> Optional[int]:
    """Validate optional varying-coefficient feature index."""
    if by is None:
        return None
    if not isinstance(by, (int, np.integer)) or isinstance(by, bool) or int(by) < 0:
        raise ValueError("by must be a non-negative integer feature index.")
    return int(by)


def _cached_columns(term: Any, curr_cols: np.ndarray) -> Optional[np.ndarray]:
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
    return by_sd <= by_mean * np.finfo(float).eps * 1000.0


def _append_select_null_penalty(penalties: List[np.ndarray]) -> None:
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
    X: np.ndarray, penalties: List[np.ndarray], n: int, np_total: int, start: int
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
    terms: List[Any], x: np.ndarray, fit_intercept: bool
) -> None:
    """Apply mgcv gam.side-equivalent identifiability drops to overlapping smooths."""
    infos = []
    smooth_terms = []
    for idx, term in enumerate(terms):
        if isinstance(term, _WoodSplineTerm):
            if term.bs == "re":
                continue
            dim, feats, by = 1, [term.feature], term.by
        elif isinstance(term, _WoodTensorTerm):
            if all(b == "re" for b in term.bs_per):
                continue
            dim, feats, by = term.d, term.features, term.by
        else:
            continue
        keys = {(f, by) for f in feats}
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
    processed = []
    aug_cache = {}
    for dim, idx, term, keys in infos:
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
    bs_per: List[str],
    m_per: List[Any],
    interaction: bool,
    absorb_cons: bool,
    by: Optional[int],
) -> Tuple[int, int]:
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
    sp: Optional[Union[float, List[Optional[float]]]],
    fx: bool,
    select: bool,
    d: int,
    *,
    select_extra: Optional[Tuple[int, int]] = None,
) -> Optional[List[Optional[float]]]:
    """Validate fx, scalar/sequence sp, and select=True penalty lengths for Wood terms."""
    fx = _require_bool(fx, "fx")
    if fx and sp is not None:
        raise ValueError("Specify only one of 'fx=True' or 'sp'.")
    if fx:
        sp = 0.0
    lo_e, hi_e = (
        (0, 0) if not select else ((1, 1) if select_extra is None else select_extra)
    )
    is_seq = isinstance(sp, (list, tuple, np.ndarray)) and not (
        isinstance(sp, np.ndarray) and sp.ndim == 0
    )
    if sp is None:
        return None
    if is_seq:
        vals = [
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
    """Univariate smooth term s(x, bs='tp', k=10)."""

    def __init__(
        self,
        feature: int,
        k: int = 10,
        bs: str = "tp",
        sp: Optional[float] = None,
        fx: bool = False,
        m: Optional[Union[int, Tuple[int, int]]] = None,
        knots: Optional[np.ndarray] = None,
        constraint: Optional[str] = None,
        by: Optional[int] = None,
        select: bool = False,
        absorb_cons: bool = True,
    ) -> None:
        self.feature = int(feature)
        self.k = _require_int(k, "n_splines (k)")
        self.bs = bs.lower()
        self.select = _require_bool(select, "select")
        self.absorb_cons = _require_bool(absorb_cons, "absorb_cons")
        if constraint is not None and constraint != "periodic":
            raise ValueError(
                f"Unsupported constraint '{constraint}' for Wood backend. "
                "Wood backend natively supports 'periodic' (bs='cc'). For soft shape "
                "constraints (monotonicity, convexity), use magli.eilers.GAMCore."
            )
        if constraint == "periodic" and self.bs not in ("cc", "cp"):
            self.bs = "cc"
        min_k = 1 if self.bs == "re" else 3
        if self.k < min_k:
            raise ValueError(f"n_splines (k) must be at least {min_k}.")
        self.m = m
        self.knots = knots
        self.by = _validate_by(by)
        sel_range = _select_extra_range(
            [self.bs], [self.m], False, self.absorb_cons, self.by
        )
        self.sp = _parse_wood_sp(sp, fx, select, d=1, select_extra=sel_range)
        self._user_sp: Optional[List[Optional[float]]] = (
            list(self.sp) if self.sp is not None else None
        )
        self._penalty_user_sp: Optional[List[Optional[float]]] = None
        self._Z: Optional[np.ndarray] = None
        self._penalties: List[np.ndarray] = []
        self._meta: Dict[str, Any] = {}
        self._cached_cols: Optional[np.ndarray] = None
        self._cached_X: Optional[np.ndarray] = None
        self._has_centering_cons: bool = False
        self.n_coefs = 0

    def _extract_cols(self, x: np.ndarray) -> np.ndarray:
        cols = [self.feature] + ([self.by] if self.by is not None else [])
        return (
            np.asarray(x[:, cols])
            if self.bs == "re"
            else np.asarray(x[:, cols], dtype=float)
        )

    def compile(self, x: np.ndarray) -> None:
        col = (
            np.asarray(x[:, self.feature]).ravel()
            if self.bs == "re"
            else np.asarray(x[:, self.feature], dtype=float).ravel()
        )
        X_raw, S_list, self._meta = build_smooth_basis(
            col, bs=self.bs, k=self.k, knots=self.knots, m=self.m
        )
        S_scaled, _ = rescale_penalty(X_raw, S_list)
        by_absorbs = False
        if self.by is not None:
            by_col = np.asarray(x[:, self.by], dtype=float).ravel()
            X_raw = X_raw * by_col[:, None]
            by_absorbs = _by_allows_constraint(by_col)

        if (
            self.bs == "re"
            or not self.absorb_cons
            or (self.by is not None and not by_absorbs)
        ):
            X_abs = X_raw
            self._penalties = S_scaled
            self._Z = np.eye(X_raw.shape[1])
            self._has_centering_cons = False
        else:
            X_abs, self._penalties, self._Z = absorb_sum_to_zero_constraint(
                X_raw, S_scaled
            )
            self._has_centering_cons = True
        if self.select and not (
            self._user_sp is not None and all(v == 0.0 for v in self._user_sp)
        ):
            had_null = len(self._penalties)
            _append_select_null_penalty(self._penalties)
            added_null = len(self._penalties) > had_null
            if self._user_sp is not None:
                if not added_null:
                    if len(self._user_sp) > len(self._penalties):
                        raise ValueError(
                            f"Smooth has no null-space penalty to assign extra sp "
                            f"(got {len(self._user_sp)} values for {len(self._penalties)} penalty)."
                        )
                    self._penalty_user_sp = list(self._user_sp)
                elif len(self._user_sp) == 2:
                    self._penalty_user_sp = list(self._user_sp)
                elif any(v is not None and v != 0.0 for v in self._user_sp):
                    raise ValueError(
                        "select=True adds a null-space penalty; specify sp as "
                        "(main, null_space) or use sp=0 for fx=TRUE."
                    )
                else:
                    self._penalty_user_sp = list(self._user_sp) + [None]
            else:
                self._penalty_user_sp = None
        else:
            self._penalty_user_sp = (
                list(self._user_sp[: len(self._penalties)])
                if self._user_sp is not None
                else None
            )
        self.n_coefs = X_abs.shape[1]
        self._cached_cols = self._extract_cols(x)
        self._cached_X = X_abs

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        col = (
            np.asarray(x[:, self.feature]).ravel()
            if self.bs == "re"
            else np.asarray(x[:, self.feature], dtype=float).ravel()
        )
        if self._Z is None:
            self.compile(x)
        curr_cols = self._extract_cols(x)
        cached = _cached_columns(self, curr_cols)
        if cached is not None:
            return cached
        B = predict_smooth_basis(col, self._meta) @ self._Z
        if self.by is not None:
            by_col = np.asarray(x[:, self.by], dtype=float).ravel()
            B = B * by_col[:, None]
        return B

    def build_penalties(self) -> List[np.ndarray]:
        return [p.copy() for p in self._penalties]


class _WoodTensorTerm(_WoodTerm):
    """Tensor product smooth te(x1, x2, bs='cr', k=5), or ti() pure interaction."""

    def __init__(
        self,
        features: List[int],
        k: Union[int, List[int]] = 5,
        bs: Union[str, List[str]] = "cr",
        sp: Optional[Union[float, List[float]]] = None,
        fx: bool = False,
        m: Optional[Union[int, List[Any]]] = None,
        knots: Optional[Union[np.ndarray, List[Any]]] = None,
        interaction: bool = False,
        by: Optional[int] = None,
        select: bool = False,
        absorb_cons: bool = True,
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
        self.m_per = _expand_per_axis(m, self.d, "m", seq_types=(list, tuple))
        sel_range = _select_extra_range(
            self.bs_per, self.m_per, self.interaction, self.absorb_cons, self.by
        )
        self.sp = _parse_wood_sp(sp, fx, select, d=self.d, select_extra=sel_range)
        self._user_sp: Optional[List[Optional[float]]] = (
            list(self.sp) if self.sp is not None else None
        )
        self._penalty_user_sp: Optional[List[Optional[float]]] = None
        if (
            isinstance(knots, (list, tuple))
            and knots
            and not any(isinstance(v, (list, tuple, np.ndarray)) or v is None for v in knots)
        ):
            self.knots_per = [knots] * self.d
        else:
            self.knots_per = _expand_per_axis(knots, self.d, "knots", seq_types=(list, tuple))

        self._Z: Optional[np.ndarray] = None
        self._penalties: List[np.ndarray] = []
        self._marginal_meta: List[Dict] = []
        self._marginal_Z: List[np.ndarray] = []
        self._marginal_Xp_inv: List[Optional[np.ndarray]] = []
        self._cached_cols: Optional[np.ndarray] = None
        self._cached_X: Optional[np.ndarray] = None
        self._has_centering_cons: bool = False
        self.n_coefs = 0

    def _extract_cols(self, x: np.ndarray) -> np.ndarray:
        cols = self.features + ([self.by] if self.by is not None else [])
        return (
            np.asarray(x[:, cols])
            if "re" in self.bs_per
            else np.asarray(x[:, cols], dtype=float)
        )

    def compile(self, x: np.ndarray) -> None:
        marg_X, marg_S = [], []
        self._marginal_meta, self._marginal_Z, self._marginal_Xp_inv = [], [], []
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
                self._marginal_Z.append(Zi)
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
                    self._marginal_Xp_inv.append(Xp_inv)
                else:
                    warnings.warn(
                        "Tensor marginal reparameterization skipped due to "
                        "ill-conditioning.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._marginal_Xp_inv.append(None)
            else:
                self._marginal_Xp_inv.append(None)
            ev_max = np.linalg.eigvalsh(Si[0])[-1]
            if ev_max > 0:
                Si[0] = Si[0] / ev_max
            marg_X.append(Xi)
            marg_S.append(Si[0])
            self._marginal_meta.append(meta_i)

        X_te = _khatri_rao(marg_X)
        TS_list = [0.5 * (P_i + P_i.T) for P_i in _kron_blocks(marg_S)]

        S_scaled, _ = rescale_penalty(X_te, TS_list)
        by_absorbs = False
        if self.by is not None:
            by_col = np.asarray(x[:, self.by], dtype=float).ravel()
            X_te = X_te * by_col[:, None]
            by_absorbs = _by_allows_constraint(by_col)

        if (
            self.interaction
            or not self.absorb_cons
            or "re" in self.bs_per
            or (self.by is not None and not by_absorbs)
        ):
            X_abs, self._penalties = X_te, S_scaled
            self._Z = np.eye(X_te.shape[1])
            self._has_centering_cons = False
        else:
            X_abs, self._penalties, self._Z = absorb_sum_to_zero_constraint(
                X_te, S_scaled
            )
            self._has_centering_cons = True
        if self.select and not (
            self._user_sp is not None and all(v == 0.0 for v in self._user_sp)
        ):
            if self._user_sp is not None:
                if len(self._user_sp) == self.d + 1:
                    zeros = [
                        i for i, v in enumerate(self._user_sp[: self.d]) if v == 0.0
                    ]
                    if 0 < len(zeros) < self.d:
                        keep = [i for i in range(self.d) if i not in zeros]
                        self._penalties = [self._penalties[i] for i in keep]
                        base_user_sp = [self._user_sp[i] for i in keep]
                    else:
                        base_user_sp = list(self._user_sp[: self.d])
                    null_user_sp: Optional[List[Optional[float]]] = [self._user_sp[-1]]
                else:
                    zeros = [i for i, v in enumerate(self._user_sp) if v == 0.0]
                    if 0 < len(zeros) < len(self._user_sp):
                        keep = [i for i in range(len(self._user_sp)) if i not in zeros]
                        self._penalties = [self._penalties[i] for i in keep]
                        base_user_sp = [self._user_sp[i] for i in keep]
                    else:
                        base_user_sp = list(self._user_sp)
                    null_user_sp = None
                had_null = len(self._penalties)
                _append_select_null_penalty(self._penalties)
                added_null = len(self._penalties) > had_null
                if added_null:
                    if null_user_sp is None and any(
                        v is not None and v != 0.0 for v in base_user_sp
                    ):
                        raise ValueError(
                            "select=True adds a null-space penalty; specify sp of "
                            "length d+1 or use sp=0 for fx=TRUE."
                        )
                    self._penalty_user_sp = base_user_sp + (
                        null_user_sp if null_user_sp is not None else [None]
                    )
                else:
                    if null_user_sp is not None:
                        raise ValueError(
                            f"Tensor smooth has no null-space penalty to assign extra sp "
                            f"(got {len(self._user_sp)} values for {len(self._penalties)} penalties)."
                        )
                    self._penalty_user_sp = base_user_sp
            else:
                self._penalty_user_sp = None
                _append_select_null_penalty(self._penalties)
        else:
            self._penalty_user_sp = (
                list(self._user_sp[: len(self._penalties)])
                if self._user_sp is not None
                else None
            )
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
            by_col = np.asarray(x[:, self.by], dtype=float).ravel()
            res = res * by_col[:, None]
        return res

    def build_penalties(self) -> List[np.ndarray]:
        return [p.copy() for p in self._penalties]


class _WoodFactorTerm(_FactorTerm):
    """Categorical factor term f(feature)."""

    def __init__(
        self, feature: int, coding: str = "dummy", full_levels: bool = False
    ) -> None:
        super().__init__(feature, lam=0.0, coding=coding, full_levels=full_levels)


_WoodLinearTerm = _LinearTerm


def _default_spline_m_1d(bs_val: str, spline_order: int) -> Optional[Tuple[int, int]]:
    bs_lower = str(bs_val).lower()
    order = int(spline_order)
    if bs_lower in ("bs", "b"):
        return (order, min(2, max(0, order)))
    if bs_lower in ("ps", "cp"):
        return (order - 1, 2)
    return None


def instantiate_wood_terms(
    configs: List[Dict[str, Any]],
    select: bool = False,
    fit_intercept: bool = True,
    spline_order: int = 3,
) -> List[_WoodTerm]:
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
    terms: List[_WoodTerm] = []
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
            k_val = 10 if k_val is None else k_val
            sp_val = _pop_alias(kw, "sp", "lam", None)
            fx_val = kw.pop("fx", False)
            by_val = kw.pop("by", None)
            absorb = True
            m_val = kw.pop("m", None)
            if m_val is None and spline_order != 3:
                m_val = _default_spline_m_1d(bs_val, spline_order)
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
                )
            )
        elif kind in ("te", "ti"):
            bs_val = kw.pop("bs", "cr")
            k_val = _pop_alias(kw, "k", "n_splines")
            k_val = 5 if k_val is None else k_val
            sp_val = _pop_alias(kw, "sp", "lam", None)
            fx_val = kw.pop("fx", False)
            by_val = kw.pop("by", None)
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
