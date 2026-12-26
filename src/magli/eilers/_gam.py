"""Multi-term GAM with formula interface, grid search, and diagnostics."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product as cartesian_product
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import block_diag, cho_factor, cho_solve, solve_triangular

from .._base import _GAMBase
from .._families import resolve_family
from .._formula import parse_formula
from .._linalg import (
    _fit_summary_stats,
    _gcv_score,
    _is_constant_response,
    _qr_compress,
)
from .._plotting import plot_gamcore_decomposition
from .._validation import (
    _active_x,
    _bind_named_configs,
    _iter_1d,
    _require_bool,
    _require_int,
    _require_nonneg_float,
    _resolve_weights_arg,
    _validate_xyw,
)
from ..wood._tests import wood_test_stat
from ._family_fit import _fit_family
from ._gridsearch import run_eilers_gridsearch
from ._solver import _pirls_factors
from ._terms import (
    _FactorTerm,
    _LinearTerm,
    _SplineTerm,
    _TensorTerm,
    _Term,
    instantiate_terms,
)


class GAMCore(_GAMBase):
    r"""Multi-term Generalized Additive Model (Eilers & Marx backend).

    Fits multivariate additive models :math:`y = \beta_0 + \sum_j f_j(x_j) + \epsilon`
    using P-splines with difference penalties and optional shape constraints.

    Parameters
    ----------
    formula : str
        Model formula (e.g. ``"s(0) + s(1, constraint='monotonic_inc') + l(2)"``).
    spline_order : int, default=3
        Spline polynomial degree.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept :math:`\beta_0`.
    """

    _scale_is_var = False

    def __init__(
        self,
        formula: str,
        spline_order: int = 3,
        fit_intercept: bool = True,
        family: str = "gaussian",
        link: Optional[str] = None,
    ) -> None:
        self._init_params = {
            "formula": formula,
            "spline_order": spline_order,
            "fit_intercept": fit_intercept,
            "family": family,
            "link": link,
        }
        self.formula = formula
        self.spline_order = _require_int(spline_order, "spline_order")
        if self.spline_order < 1:
            raise ValueError("spline_order must be >= 1.")
        self.fit_intercept = _require_bool(fit_intercept, "fit_intercept", allow_int01=True)
        self.family = family
        self.link = link
        self._fam = resolve_family(family, link)

        configs = parse_formula(formula)
        raw_offset_features = [
            cfg["features"][0] for cfg in configs if cfg["type"] == "offset"
        ]
        configs = [cfg for cfg in configs if cfg["type"] != "offset"]
        (
            self._uses_named_features,
            self._bound_columns,
            configs,
            self._offset_features,
        ) = _bind_named_configs(configs, raw_offset_features)
        self._terms: List[_Term] = instantiate_terms(configs, self.spline_order)
        self._term_configs = configs

        self._coef_slices: List[Tuple[int, int]] = []
        self.coef_: Optional[np.ndarray] = None
        self.statistics_: Optional[Dict[str, Any]] = None
        self._design_matrix_: Optional[np.ndarray] = None
        self._training_x: Optional[np.ndarray] = None
        self._training_y: Optional[np.ndarray] = None
        self._training_weights: Optional[np.ndarray] = None
        self._training_fitted: Optional[np.ndarray] = None
        self._training_explicit_offset: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"GAMCore(formula='{self.formula}') [{status}]"

    def _build_penalty(self) -> np.ndarray:
        blocks = [t.build_penalty() for t in self._terms]
        if self.fit_intercept:
            blocks.append(np.zeros((1, 1)))
        return blocks[0] if len(blocks) == 1 else block_diag(*blocks)

    @staticmethod
    def _hstack_weighted_terms(
        terms: List[_Term],
        x: np.ndarray,
        weights: Optional[np.ndarray],
        fit_intercept: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build design matrix (and weighted copy), tolerating unseen factor levels on weight-0 rows."""
        has_zero_w = weights is not None and bool(np.any(weights == 0))
        pos = (weights > 0) if has_zero_w else None
        blocks: List[np.ndarray] = []
        for t in terms:
            if has_zero_w and isinstance(t, _FactorTerm):
                try:
                    blocks.append(t.build_columns(x))
                except ValueError:
                    B = np.zeros((len(x), t.n_coefs), dtype=float)
                    B[pos] = t.build_columns(x[pos])
                    blocks.append(B)
            else:
                blocks.append(t.build_columns(x))
        if fit_intercept:
            blocks.append(np.ones((len(x), 1), dtype=float))
        X = np.hstack(blocks).astype(float) if blocks else np.zeros((len(x), 0), dtype=float)
        if weights is not None:
            return X, X * np.sqrt(weights)[:, None]
        return X, X

    def _build_training_model_matrix(self) -> np.ndarray:
        return self._hstack_weighted_terms(
            self._terms,
            self._training_x,
            self._training_weights,
            self.fit_intercept,
        )[0]

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
        sample_weight: Optional[ArrayLike] = None,
    ) -> "GAMCore":
        r"""Fit the multi-term P-spline GAM model.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Feature covariate matrix.
        y : array_like of shape (n_samples,)
            Target values.
        weights : array_like of shape (n_samples,), optional
            Observation weights.
        offset : array_like of shape (n_samples,), optional
            Fixed additive linear-predictor offset; formula ``offset(j)``
            terms are also supported and summed with this vector.
        sample_weight : array_like of shape (n_samples,), optional
            Alias for ``weights`` for scikit-learn compatibility.

        Returns
        -------
        self : GAMCore
            Fitted model instance.
        """
        w_in = _resolve_weights_arg(weights, sample_weight)
        x_raw, fit_cols = self._prepare_fit_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(
            x_raw, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = (
            np.sum(y_arr, axis=1)
            if (self._fam.name == "binomial" and y_arr.ndim == 2)
            else None
        )
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        state = self._snapshot_fit_state()
        try:
            self._compile(_active_x(x_arr, w_arr))
            self._set_feature_names_in(fit_cols)
            self._training_binom_trials = trials
            self._fit_internal(x_arr, y_arr, weights=w_arr, offset=offset)
        except Exception:
            self._restore_fit_state(state)
            raise
        return self

    def _fit_internal(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: Optional[np.ndarray] = None,
        gamma: float = 1.4,
        offset: Optional[ArrayLike] = None,
    ) -> None:
        if not self._fam.is_gaussian_identity: return _fit_family(self, x, y, weights=weights, gamma=gamma, offset=offset)  # noqa: E701
        self._training_weights = (
            None if weights is None else np.asarray(weights, dtype=float).copy()
        )
        self._training_y = np.asarray(y, dtype=float).copy()
        self._training_x = np.array(x, copy=True)
        explicit_offset = (
            None
            if offset is None
            else self._validate_explicit_offset(offset, len(x)).copy()
        )
        offset_vec = self._evaluate_offset(x)
        if explicit_offset is not None:
            offset_vec = offset_vec + explicit_offset
        self._training_explicit_offset = explicit_offset
        y_work = y - offset_vec
        n = len(x)
        X, X_w = self._hstack_weighted_terms(self._terms, x, weights, self.fit_intercept)
        self._design_matrix_ = X if self._store_design_matrix else None
        P = self._build_penalty()
        self._compute_coef_slices()

        if weights is not None:
            w_sqrt = np.sqrt(weights)
            y_w = y_work * w_sqrt
        else:
            w_sqrt = None
            y_w = y_work

        R, qty, _ = _qr_compress(X_w, y_w)
        if any(
            isinstance(t, _SplineTerm) and t.has_shape_constraint
            for t in self._terms
        ):
            w_scale = float(np.mean(weights[weights > 0])) if weights is not None else 1.0
            coef, _, B_q, V_inv = _solve_constrained(
                R, qty, P, self._terms, self._coef_slices, self.fit_intercept,
                weight_scale=w_scale,
            )
        else:
            _, B_q, V_inv = _pirls_factors(R, P)
            coef = B_q @ qty

        rss = float(np.sum((y_w - X_w @ coef) ** 2))
        self.coef_ = coef
        self._training_fitted = np.asarray(
            X @ coef + offset_vec, dtype=float
        ).copy()
        F_mat = B_q @ R
        edof_per_coef = np.diag(F_mat)
        edof = float(np.sum(edof_per_coef))

        null_deviance, dev_explained, r_sq_adj, log_w_sum, n_obs = _fit_summary_stats(
            y_work, X @ coef, weights, rss, edof, y_rsq=y
        )
        df_res = max(n_obs - edof, 1.0)
        is_saturated = bool(n_obs <= edof + 1e-5 * max(1.0, float(n_obs)))
        constant_response = _is_constant_response(y_work, weights)

        Ve_unscaled = B_q @ B_q.T
        if is_saturated:
            scale = float("nan")
            cov = np.full_like(Ve_unscaled, np.nan)
            Vp = np.full_like(V_inv, np.nan)
            se = np.full(len(coef), np.nan)
        else:
            scale = np.sqrt(rss / df_res)
            cov = Ve_unscaled * scale**2
            Vp = V_inv * scale**2
            se = np.sqrt(np.diag(cov))
        edf1_per_coef = 2.0 * edof_per_coef - np.einsum("ij,ji->i", F_mat, F_mat)
        edf_per_term: List[float] = []
        ref_df_per_term: List[float] = []
        term_ranks: List[float] = []
        f_stat_per_term: List[float] = []
        p_values_per_term: List[float] = []
        term_R_blocks: List[np.ndarray] = []
        w_sum = float(np.sum(weights)) if weights is not None else float(n)
        for t, (s0, s1) in zip(self._terms, self._coef_slices):
            q = s1 - s0
            if isinstance(t, (_SplineTerm, _TensorTerm)) and self.fit_intercept:
                if weights is not None:
                    mean_row = (w_sqrt @ X_w[:, s0:s1])[None, :] / w_sum
                else:
                    mean_row = X_w[:, s0:s1].mean(axis=0, keepdims=True)
                Rc = R[:, s0:s1] - R[:, -1:] @ mean_row
                B_Xc = F_mat[:, s0:s1] - F_mat[:, -1:] @ mean_row
                term_edf = float(np.trace(B_Xc[s0:s1]))
                rank = min(
                    float(q),
                    max(0.0, float(2.0 * term_edf - np.sum(F_mat[s0:s1, :] * B_Xc.T))),
                )
            else:
                Rc = R[:, s0:s1]
                term_edf = float(np.sum(edof_per_coef[s0:s1]))
                rank = min(float(q), float(np.sum(edf1_per_coef[s0:s1])))
            term_R_blocks.append(Rc)
            edf_per_term.append(term_edf)
            term_ranks.append(float(rank))
            if is_saturated:
                f_stat_per_term.append(float("nan"))
                p_values_per_term.append(float("nan"))
                ref_df_per_term.append(0.0)
                continue
            elif constant_response and (
                self.fit_intercept or isinstance(t, (_SplineTerm, _TensorTerm))
            ):
                f_stat_per_term.append(0.0)
                p_values_per_term.append(1.0)
                ref_df_per_term.append(0.0)
                continue
            try:
                if rank <= 0.0:
                    stat, pval, rank = 0.0, 1.0, float(q)
                else:
                    stat, pval, rank = wood_test_stat(
                        coef[s0:s1], Rc, Vp[s0:s1, s0:s1], rank, df_res
                    )
                    stat = stat / rank if rank > 0.0 else 0.0
            except np.linalg.LinAlgError:
                stat, pval, rank = 0.0, 1.0, float(q)
            f_stat_per_term.append(stat)
            p_values_per_term.append(pval)
            ref_df_per_term.append(rank)

        self.statistics_ = {
            "edof": edof,
            "edof1": float(np.sum(edf1_per_coef)),
            "edof_per_coef": edof_per_coef,
            "edf_per_term": edf_per_term,
            "ref_df_per_term": ref_df_per_term,
            "f_stat_per_term": f_stat_per_term,
            "p_values_per_term": p_values_per_term,
            "scale": scale,
            "cov": cov,
            "Vp": Vp,
            "Ve": cov,
            "Vc": None,
            "Vp_unscaled": V_inv,
            "Ve_unscaled": Ve_unscaled,
            "se": se,
            "rss": rss,
            "null_deviance": null_deviance,
            "deviance_explained": dev_explained,
            "r_sq_adj": r_sq_adj,
            "n_samples": n_obs,
            "GCV": _gcv_score(n_obs, rss, edof, gamma),
            "log_weights_sum": log_w_sum,
            "offset": offset_vec.copy(),
            "constant_response": constant_response,
            "saturated": is_saturated,
            "R": R,
            "_term_R": term_R_blocks,
            "_term_rank": term_ranks,
        }

    def gridsearch(
        self,
        x: ArrayLike,
        y: ArrayLike,
        lam: Optional[Union[List[ArrayLike], ArrayLike]] = None,
        n_splines: Optional[Union[List[ArrayLike], ArrayLike]] = None,
        gamma: float = 1.4,
        search_terms: Optional[Union[List[Union[int, str]], str]] = None,
        n_jobs: int = 1,
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
        sample_weight: Optional[ArrayLike] = None,
        **kwargs,
    ) -> "GAMCore":
        """Select optimal hyper-parameters via GCV grid search."""
        lam_alt = kwargs.pop("lam_grids", None)
        nsp_alt = kwargs.pop("n_splines_grids", None)
        if lam is not None and lam_alt is not None:
            raise ValueError("Specify only one of 'lam' or 'lam_grids', not both.")
        if n_splines is not None and nsp_alt is not None:
            raise ValueError("Specify only one of 'n_splines' or 'n_splines_grids', not both.")
        if lam is None:
            lam = lam_alt
        if n_splines is None:
            n_splines = nsp_alt
        if kwargs:
            raise ValueError(
                f"Unrecognised kwargs for gridsearch(): {list(kwargs.keys())}"
            )
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")

        w_in = _resolve_weights_arg(weights, sample_weight)
        x_raw, fit_cols = self._prepare_fit_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(
            x_raw, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = np.sum(y_arr, axis=1) if y_arr.ndim == 2 else None
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        self._validate_feature_indices(x_arr.shape[1] if x_arr.ndim > 1 else 1)

        res = self._gridsearch(
            x_arr,
            y_arr,
            lam=lam,
            n_splines=n_splines,
            gamma=gamma,
            search_terms=search_terms,
            n_jobs=n_jobs,
            weights=w_arr,
            offset=offset,
            fit_cols=fit_cols,
        )
        res._training_binom_trials = trials
        return res

    def _resolve_search_terms(
        self,
        search_terms: Optional[Union[List[Union[int, str]], str]],
    ) -> Set[int]:
        penalised = [i for i, t in enumerate(self._terms) if not isinstance(t, _LinearTerm)]
        defaults = penalised if penalised else list(range(len(self._terms)))
        type_map = {"s": _SplineTerm, "te": _TensorTerm, "f": _FactorTerm, "l": _LinearTerm}
        return set(self._parse_search_terms(search_terms, type_map, defaults))

    def _expand_partial_grids(
        self,
        user_grids: list,
        search_idx: Set[int],
        grid_type: str,
    ) -> list:
        full = []
        user_idx = 0
        for i, t in enumerate(self._terms):
            if grid_type == "lam":
                n_slots = t.d if isinstance(t, _TensorTerm) else 1
            else:
                n_slots = (
                    t.d
                    if isinstance(t, _TensorTerm)
                    else 1
                    if isinstance(t, _SplineTerm)
                    else 0
                )
            if n_slots == 0:
                continue
            if i in search_idx:
                full.extend(user_grids[user_idx : user_idx + n_slots])
                user_idx += n_slots
            elif grid_type == "lam":
                vals = t.lam_per if isinstance(t, _TensorTerm) else [t.lam]
                full.extend([np.array([v]) for v in vals])
            else:
                vals = (
                    t.n_splines_per
                    if isinstance(t, _TensorTerm)
                    else [t.n_splines]
                )
                full.extend([np.array([v]) for v in vals])
        return full

    def _normalize_nested_grids(
        self,
        grids: Any,
        n_slots: int,
        n_searched: int,
        search_idx: Set[int],
        grid_type: str,
        name: str,
    ) -> list:
        if len(grids) == n_searched and n_searched != n_slots:
            return self._expand_partial_grids(list(grids), search_idx, grid_type)
        if len(grids) != n_slots:
            slot_lbl = "n_splines" if grid_type == "nsp" else "lam"
            raise ValueError(
                f"{name} has {len(grids)} elements, "
                f"but model requires {n_slots} {slot_lbl} slots "
                f"({self.formula})."
            )
        return list(grids)

    @staticmethod
    def _check_nonempty_nested(grids: Any, name: str) -> bool:
        if (isinstance(grids, np.ndarray) and grids.size == 0) or (
            isinstance(grids, (list, tuple)) and len(grids) == 0
        ):
            raise ValueError(f"{name} must not be empty.")
        return isinstance(grids, (list, tuple)) and any(
            isinstance(v, (list, tuple, np.ndarray)) for v in grids
        )

    def _build_k_combos(
        self,
        n_splines_grids: Optional[Union[List[ArrayLike], ArrayLike]],
        search_idx: Set[int],
    ) -> List[Any]:
        """Resolve and validate candidate n_splines combinations across terms."""
        if n_splines_grids is None:
            k_combo = [
                int(t.n_splines)
                if isinstance(t, _SplineTerm)
                else tuple(int(k) for k in t.n_splines_per)
                if isinstance(t, _TensorTerm)
                else None
                for t in self._terms
            ]
            return [tuple(k_combo)]

        n_nsp_slots = sum(
            t.d if isinstance(t, _TensorTerm) else 1
            for t in self._terms
            if isinstance(t, (_SplineTerm, _TensorTerm))
        )
        n_nsp_searched = sum(
            t.d if isinstance(t, _TensorTerm) else 1
            for i, t in enumerate(self._terms)
            if i in search_idx and isinstance(t, (_SplineTerm, _TensorTerm))
        )
        if n_nsp_slots == 0 or n_nsp_searched == 0:
            raise ValueError(
                "n_splines/k gridsearch requires at least one selected smooth term."
            )

        is_nested_nsp = self._check_nonempty_nested(n_splines_grids, "n_splines_grids")
        if isinstance(n_splines_grids, np.ndarray) and n_splines_grids.ndim == 2:
            n_splines_grids = [row for row in n_splines_grids]
            is_nested_nsp = True
        if not is_nested_nsp:
            shared = _iter_1d(n_splines_grids)
            if n_nsp_searched and n_nsp_searched != n_nsp_slots:
                n_splines_grids = self._expand_partial_grids(
                    [shared] * n_nsp_searched, search_idx, "nsp"
                )
            else:
                n_splines_grids = [shared] * max(n_nsp_slots, 1)
        else:
            n_splines_grids = self._normalize_nested_grids(
                n_splines_grids, n_nsp_slots, n_nsp_searched, search_idx, "nsp", "n_splines_grids"
            )

        nsp_idx = 0
        k_combo_elements: List[List] = []
        for ti, t in enumerate(self._terms):
            if isinstance(t, _SplineTerm):
                if ti in search_idx:
                    min_k = (
                        (2 * t.spline_order)
                        if getattr(t, "constraint", None) == "periodic"
                        else (t.spline_order + 1)
                    )
                    vals = [_require_int(v, "n_splines") for v in _iter_1d(n_splines_grids[nsp_idx])]
                    if not vals:
                        raise ValueError("n_splines_grids entries must not be empty.")
                    for v in vals:
                        if v < min_k:
                            raise ValueError(
                                f"n_splines_grids[{nsp_idx}] has value {v}, "
                                f"must be >= {min_k} for spline_order ({t.spline_order})"
                                + (
                                    " with periodic constraint."
                                    if t.constraint == "periodic"
                                    else "."
                                )
                            )
                    k_combo_elements.append(vals)
                else:
                    k_combo_elements.append([int(t.n_splines)])
                nsp_idx += 1
            elif isinstance(t, _TensorTerm):
                if ti in search_idx:
                    grids = []
                    for d_i in range(t.d):
                        deg_i = t.spline_order_per[d_i]
                        min_k = deg_i + 1
                        g_vals = [
                            _require_int(v, "n_splines")
                            for v in _iter_1d(n_splines_grids[nsp_idx + d_i])
                        ]
                        if not g_vals:
                            raise ValueError("n_splines_grids entries must not be empty.")
                        for v in g_vals:
                            if v < min_k:
                                raise ValueError(
                                    f"n_splines_grids[{nsp_idx + d_i}] has value {v}, "
                                    f"must be >= {min_k} for spline_order ({deg_i})."
                                )
                        grids.append(g_vals)
                    k_combo_elements.append(
                        [tuple(v for v in c) for c in cartesian_product(*grids)]
                    )
                else:
                    k_combo_elements.append([tuple(int(k) for k in t.n_splines_per)])
                nsp_idx += t.d
            else:
                k_combo_elements.append([None])

        return list(dict.fromkeys(cartesian_product(*k_combo_elements)))

    def _build_lam_combos(
        self,
        lam_grids: Optional[Union[List[ArrayLike], ArrayLike]],
        search_idx: Set[int],
    ) -> List[Tuple[float, ...]]:
        """Resolve and validate candidate smoothing parameter combinations across terms."""
        slot_term_map: List[Tuple[int, int]] = []
        default_fixed: List[float] = []
        for ti, t in enumerate(self._terms):
            if isinstance(t, _TensorTerm):
                for d_i in range(t.d):
                    slot_term_map.append((ti, d_i))
                    default_fixed.append(float(t.lam_per[d_i]))
            else:
                slot_term_map.append((ti, 0))
                default_fixed.append(float(t.lam))

        total_slots = len(slot_term_map)
        searched_slot_indices = [
            si for si, (ti, _) in enumerate(slot_term_map) if ti in search_idx
        ]

        if lam_grids is None:
            lam_grids = np.logspace(-3, 3, 11)

        is_nested_lam = self._check_nonempty_nested(lam_grids, "lam_grids")

        if isinstance(lam_grids, np.ndarray) and lam_grids.ndim == 2:
            n_cols = lam_grids.shape[1]
            if n_cols == len(searched_slot_indices):
                raw_combos = []
                for row in lam_grids:
                    combo = list(default_fixed)
                    for si, val in zip(searched_slot_indices, row):
                        combo[si] = _require_nonneg_float(val, "lam")
                    raw_combos.append(tuple(combo))
                lam_combos = list(dict.fromkeys(raw_combos))
            elif n_cols == total_slots:
                lam_combos = list(dict.fromkeys(
                    tuple(
                        _require_nonneg_float(row[si], "lam") if ti in search_idx else default_fixed[si]
                        for si, (ti, _) in enumerate(slot_term_map)
                    )
                    for row in lam_grids
                ))
            else:
                raise ValueError(
                    f"2D lam_grids has {n_cols} columns, expected {len(searched_slot_indices)} "
                    f"for searched slots or {total_slots} for all slots."
                )
        elif is_nested_lam:
            lam_grids = self._normalize_nested_grids(
                lam_grids, total_slots, len(searched_slot_indices), search_idx, "lam", "lam_grids"
            )
            raw_combos = list(
                cartesian_product(*[_iter_1d(g) for g in lam_grids])
            )
            final_combos = []
            for c in raw_combos:
                combo = list(c)
                for si, (ti, _) in enumerate(slot_term_map):
                    if ti not in search_idx:
                        combo[si] = default_fixed[si]
                final_combos.append(tuple(_require_nonneg_float(v, "lam") for v in combo))
            lam_combos = list(dict.fromkeys(final_combos))
        else:
            lam_combos = []
            for val in _iter_1d(lam_grids):
                combo = list(default_fixed)
                val_f = _require_nonneg_float(val, "lam")
                for si in searched_slot_indices:
                    combo[si] = val_f
                lam_combos.append(tuple(combo))
            lam_combos = list(dict.fromkeys(lam_combos))

        if not lam_combos:
            raise ValueError("lam_grids must not be empty.")
        return lam_combos

    def _build_combos(
        self,
        lam_grids: Optional[Union[List[ArrayLike], ArrayLike]],
        n_splines_grids: Optional[Union[List[ArrayLike], ArrayLike]],
        search_terms: Optional[Union[List[Union[int, str]], str]] = None,
    ) -> Tuple[List[Any], List[Tuple[float, ...]]]:
        search_idx = self._resolve_search_terms(search_terms)
        all_k_combos = self._build_k_combos(n_splines_grids, search_idx)
        lam_combos = self._build_lam_combos(lam_grids, search_idx)
        return all_k_combos, lam_combos

    def _gridsearch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lam: Optional[Union[List[ArrayLike], ArrayLike]] = None,
        n_splines: Optional[Union[List[ArrayLike], ArrayLike]] = None,
        gamma: float = 1.4,
        search_terms: Optional[Union[List[Union[int, str]], str]] = None,
        n_jobs: int = 1,
        weights: Optional[np.ndarray] = None,
        offset: Optional[ArrayLike] = None,
        fit_cols: Optional[List[Any]] = None,
    ) -> "GAMCore":
        if not self._fam.is_gaussian_identity:
            return run_eilers_gridsearch(
                self,
                x,
                y,
                lam=lam,
                n_splines=n_splines,
                gamma=gamma,
                search_terms=search_terms,
                n_jobs=n_jobs,
                weights=weights,
                offset=offset,
                fit_cols=fit_cols,
            )
        x_compile = _active_x(x, weights)
        all_k_combos, lam_combos = self._build_combos(
            lam, n_splines, search_terms
        )
        n_obs = int(np.sum(weights > 0)) if weights is not None else len(y)
        w_scale = float(np.mean(weights[weights > 0])) if weights is not None else 1.0
        w_sqrt = np.sqrt(weights) if weights is not None else None
        offset_vec = self._evaluate_offset(x, offset)
        y_work = y - offset_vec
        y_w = y_work * w_sqrt if w_sqrt is not None else y_work

        def _precompute_k(k_combo):
            configs_copy = [
                {**cfg, "kwargs": dict(cfg["kwargs"])}
                for cfg in self._term_configs
            ]
            for ci, cfg in enumerate(configs_copy):
                k_val = k_combo[ci]
                if cfg["type"] == "s" and k_val is not None:
                    cfg["kwargs"].pop("k", None)
                    cfg["kwargs"]["n_splines"] = k_val
                elif cfg["type"] == "te" and k_val is not None:
                    cfg["kwargs"].pop("k", None)
                    cfg["kwargs"]["n_splines"] = (
                        list(k_val) if len(k_val) > 1 else k_val[0]
                    )
            terms_copy = instantiate_terms(configs_copy, self.spline_order)
            for t in terms_copy:
                t.compile(x_compile)
            _, X_k = self._hstack_weighted_terms(terms_copy, x, weights, self.fit_intercept)
            R, qty, ss_orth = _qr_compress(X_k, y_w)
            RtR = R.T @ R
            Rt_qty = R.T @ qty
            bases_list, m = _precompute_penalty_bases(
                terms_copy, self.fit_intercept
            )
            return R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_copy

        n_jobs = _require_int(n_jobs, "n_jobs")
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer.")
        n_k = len(all_k_combos)
        workers = (os.cpu_count() or 4) if n_jobs == -1 else n_jobs
        if n_jobs != 1 and n_k > 1:
            with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
                precomputed = list(ex.map(_precompute_k, all_k_combos))
        else:
            precomputed = [_precompute_k(c) for c in all_k_combos]

        def _eval_k_combo(k_idx, lam_items=None):
            R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_k = (
                precomputed[k_idx]
            )
            has_shape = any(
                isinstance(t, _SplineTerm) and t.has_shape_constraint
                for t in terms_k
            )
            slices_k = [b[1] for b in bases_list]
            P_buf = np.zeros((m, m))
            B_buf = np.empty((m, m))
            best_gcv_k = np.inf
            best_l_idx = 0

            items = enumerate(lam_combos) if lam_items is None else lam_items
            for l_idx, l_combo in items:
                _assemble_penalty_from_bases(bases_list, l_combo, m, out=P_buf)
                if has_shape:
                    coef, edf = _solve_constrained_grid(
                        R, RtR, Rt_qty, qty, P_buf, terms_k, slices_k,
                        self.fit_intercept, B_buf, weight_scale=w_scale,
                    )
                else:
                    np.add(RtR, P_buf, out=B_buf)
                    try:
                        coef, c_chol, lower = _chol_solve_guarded(B_buf, Rt_qty)
                        edf = _chol_edf(c_chol, lower, R)
                    except np.linalg.LinAlgError:
                        U1_fb, B_q_fb, _ = _pirls_factors(R, P_buf)
                        coef = B_q_fb @ qty
                        edf = float(np.sum(U1_fb**2))
                r_diff = qty - R @ coef
                rss = max(0.0, ss_orth + float(np.dot(r_diff, r_diff)))

                gcv = _gcv_score(n_obs, rss, edf, gamma)
                if gcv < best_gcv_k:
                    best_gcv_k = gcv
                    best_l_idx = l_idx

            return best_gcv_k, k_idx, best_l_idx

        if n_jobs != 1 and n_k > 1:
            with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
                k_results = list(ex.map(_eval_k_combo, range(n_k)))
        elif n_jobs != 1 and len(lam_combos) > 1:
            n_chunks = min(workers, len(lam_combos))
            all_items = list(enumerate(lam_combos))
            chunks = [all_items[i::n_chunks] for i in range(n_chunks)]
            with ThreadPoolExecutor(max_workers=n_chunks) as ex:
                k_results = list(ex.map(lambda ch: _eval_k_combo(0, ch), chunks))
        else:
            k_results = [_eval_k_combo(i) for i in range(n_k)]

        _, best_k_idx, best_l_idx = min(k_results, key=lambda r: r[0])
        state = self._snapshot_fit_state()
        prev_configs = [
            {**cfg, "kwargs": dict(cfg["kwargs"])} for cfg in self._term_configs
        ]
        try:
            self._terms = precomputed[best_k_idx][-1]
            _set_lams_from_combo(self._terms, lam_combos[best_l_idx])
            for cfg, term in zip(self._term_configs, self._terms):
                kw = cfg["kwargs"]
                kw.pop("sp", None)
                if isinstance(term, _SplineTerm):
                    kw.pop("k", None)
                    kw["n_splines"] = term.n_splines
                    kw["lam"] = term.lam
                elif isinstance(term, _TensorTerm):
                    kw.pop("k", None)
                    kw["n_splines"] = list(term.n_splines_per)
                    kw["lam"] = list(term.lam_per)
                else:
                    kw["lam"] = term.lam
            self.n_features_in_ = x_compile.shape[1] if x_compile.ndim > 1 else 1
            self._set_feature_names_in(fit_cols)
            self._fit_internal(x, y, weights=weights, gamma=gamma, offset=offset)
        except Exception:
            self._term_configs = prev_configs
            self._restore_fit_state(state)
            raise
        return self

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 200,
        extrap_frac: float = 0.15,
        figsize: Optional[Tuple[int, int]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple:
        return plot_gamcore_decomposition(
            self,
            x,
            y,
            n_grid=n_grid,
            extrap_frac=extrap_frac,
            figsize=figsize,
            feature_names=feature_names,
        )


def _chol_solve_guarded(
    B_buf: np.ndarray, Rt_qty: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Factor B_buf with jitter + pivot guard and solve B_buf @ coef = Rt_qty."""
    m = B_buf.shape[0]
    # shortcut: fixed 1e-8 jitter matches _pirls_factors/pygam on standard scales; scale with diag(RtR) if dropping strict pygam parity.
    B_buf.flat[:: m + 1] += 1e-8
    diag_B = np.diag(B_buf).copy()
    c_chol, lower = cho_factor(B_buf, overwrite_a=True, check_finite=False)
    if np.any(
        np.diag(c_chol) ** 2 <= 1e-12 * np.maximum(diag_B, np.finfo(float).tiny)
    ):
        raise np.linalg.LinAlgError("Numerically rank-deficient normal matrix.")
    coef = cho_solve((c_chol, lower), Rt_qty, check_finite=False)
    if not np.all(np.isfinite(coef)):
        raise np.linalg.LinAlgError("Non-finite Cholesky solution.")
    return coef, c_chol, lower


def _chol_edf(c_chol: np.ndarray, lower: bool, R: np.ndarray) -> float:
    """Compute EDF = tr((R^T R + P)^{-1} R^T R) from Cholesky factor."""
    Z_Rt = solve_triangular(
        c_chol, R.T, lower=lower, trans="N" if lower else "T", check_finite=False
    )
    return float(np.sum(Z_Rt**2))


def _constrained_converged(
    coef: np.ndarray, coef_new: np.ndarray, tol: float
) -> bool:
    return bool(
        np.linalg.norm(coef - coef_new)
        < tol * min(1.0, max(float(np.linalg.norm(coef_new)), 1e-12))
    )


def _init_constrained_coef(m: int) -> np.ndarray:
    return np.ones(m) * np.sqrt(np.finfo(float).eps)


def _solve_constrained(
    R: np.ndarray,
    qty: np.ndarray,
    P: np.ndarray,
    terms: List[_Term],
    coef_slices: List[Tuple[int, int]],
    fit_intercept: bool,
    max_iter: int = 100,
    tol: float = 1e-4,
    weight_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = R.shape[1]
    coef = _init_constrained_coef(m)
    for _ in range(max_iter):
        blocks = [
            t.build_constraint_penalty(coef[s:e], weight_scale=weight_scale)
            if isinstance(t, _SplineTerm)
            else np.zeros((t.n_coefs, t.n_coefs))
            for t, (s, e) in zip(terms, coef_slices)
        ]
        if fit_intercept:
            blocks.append(np.zeros((1, 1)))
        C = blocks[0] if len(blocks) == 1 else block_diag(*blocks)
        P_eff = P + C
        U1, B_q, V_inv = _pirls_factors(R, P_eff)
        coef_new = B_q @ qty
        if _constrained_converged(coef, coef_new, tol):
            return coef_new, U1, B_q, V_inv
        coef = coef_new
    return coef, U1, B_q, V_inv


def _solve_constrained_grid(
    R: np.ndarray,
    RtR: np.ndarray,
    Rt_qty: np.ndarray,
    qty: np.ndarray,
    P: np.ndarray,
    terms: List[_Term],
    coef_slices: List[Tuple[int, int]],
    fit_intercept: bool,
    B_buf: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-4,
    weight_scale: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Cholesky fast path for shape-constrained gridsearch with SVD fallback."""
    m = R.shape[1]
    coef = _init_constrained_coef(m)
    c_chol = None
    lower = False
    try:
        for _ in range(max_iter):
            np.add(RtR, P, out=B_buf)
            for t, (s, e) in zip(terms, coef_slices):
                if isinstance(t, _SplineTerm) and t.has_shape_constraint:
                    B_buf[s:e, s:e] += t.build_constraint_penalty(coef[s:e], weight_scale=weight_scale)
            coef_new, c_chol, lower = _chol_solve_guarded(B_buf, Rt_qty)
            if _constrained_converged(coef, coef_new, tol):
                coef = coef_new
                break
            coef = coef_new
        return coef, _chol_edf(c_chol, lower, R)
    except np.linalg.LinAlgError:
        coef_fb, U1_fb, _, _ = _solve_constrained(
            R, qty, P, terms, coef_slices, fit_intercept,
            max_iter=max_iter, tol=tol, weight_scale=weight_scale,
        )
        return coef_fb, float(np.sum(U1_fb**2))


def _set_lams_from_combo(terms: List[_Term], l_combo: tuple) -> None:
    lam_idx = 0
    for t in terms:
        if isinstance(t, _TensorTerm):
            t.lam_per = [float(v) for v in l_combo[lam_idx : lam_idx + t.d]]
            t.lam = t.lam_per[0]
            lam_idx += t.d
        else:
            t.lam = float(l_combo[lam_idx])
            lam_idx += 1


def _assemble_penalty_from_bases(
    bases_list: list,
    l_combo: tuple,
    m: int,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    P = np.zeros((m, m)) if out is None else out
    if out is not None:
        P[:] = 0
    lam_idx = 0
    for base_mats, (start, end) in bases_list:
        for mat in base_mats:
            P[start:end, start:end] += float(l_combo[lam_idx]) * mat
            lam_idx += 1
    return P


def _precompute_penalty_bases(
    terms: List[_Term],
    fit_intercept: bool,
) -> Tuple[list, int]:
    bases_list = []
    off = 0
    for t in terms:
        pb = t.penalty_bases()
        bases_list.append((pb, (off, off + t.n_coefs)))
        off += t.n_coefs
    return bases_list, off + (1 if fit_intercept else 0)

