"""Multi-term GAM with formula interface and REML/GCV optimization (Wood backend)."""

from __future__ import annotations

import copy
from itertools import product as cartesian_product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .._base import _GAMBase, _iter_1d, _normalize_wood_method, _require_bool, _require_int, _validate_scale, _validate_xyw
from .._formula import parse_formula
from .._plotting import plot_gamcore_decomposition
from ._optimizer import fit_wood_engine
from ._terms import (
    _WoodFactorTerm,
    _WoodLinearTerm,
    _WoodSplineTerm,
    _WoodTensorTerm,
    _WoodTerm,
    apply_side_constraints,
    instantiate_wood_terms,
)


class GAMCore(_GAMBase):
    r"""Multi-term Generalized Additive Model with formula interface (Wood backend).

    Fits multivariate additive models :math:`y = \beta_0 + \sum_j f_j(x_j) + \epsilon`
    using Simon Wood's continuous REML or GCV smoothing parameter optimization.

    Parameters
    ----------
    formula : str
        Additive formula expression (e.g. ``"s(0, k=10) + te(1, 2) + l(3)"``).
    method : {'REML', 'ML', 'GCV.Cp', 'GCV'}, default='REML'
        Smoothing optimization criterion (case-insensitive; ``'GCV'`` is an
        alias for ``'GCV.Cp'``). Magli defaults to ``'REML'`` whereas R
        ``mgcv::gam`` defaults to ``'GCV.Cp'``. Penalized criteria
        (``P-REML``/``P-ML``/``GACV.Cp``/``NCV``) are not implemented and
        raise a clear ``ValueError``.
    gamma : float, default=1.0
        GCV penalty inflation multiplier.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized global intercept. With ``False``, every
        smooth remains sum-to-zero constrained as in R mgcv's ``-1``/``0+``
        formulas, so a smooth-only model cannot represent a nonzero mean.
    spline_order : int, default=3
        Default spline polynomial order.
    select : bool, default=False
        If True, applies extra null-space shrinkage penalties for feature selection.
    scale : float, optional
        Known residual variance (Gaussian identity scope). If supplied,
        ``GCV.Cp`` switches to the known-scale UBRE criterion (matching R
        ``mgcv``), ``REML``/``ML`` use the fixed scale in the objective and
        inference, and AIC/BIC use edf2 without the extra scale parameter.
    """

    _scale_is_var = True

    def __init__(
        self,
        formula: str,
        method: str = "REML",
        gamma: float = 1.0,
        fit_intercept: bool = True,
        spline_order: int = 3,
        select: bool = False,
        scale: Optional[float] = None,
    ) -> None:
        self.formula = formula
        self.method = _normalize_wood_method(method)
        self.gamma = float(gamma)
        if not np.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")
        self.fit_intercept = _require_bool(fit_intercept, "fit_intercept", allow_int01=True)
        self.spline_order = _require_int(spline_order, "spline_order")
        if self.spline_order < 1:
            raise ValueError("spline_order must be >= 1.")
        self.select = _require_bool(select, "select")
        self.scale = _validate_scale(scale)

        configs = parse_formula(formula)
        self._offset_features = [
            int(cfg["features"][0]) for cfg in configs if cfg["type"] == "offset"
        ]
        configs = [cfg for cfg in configs if cfg["type"] != "offset"]
        deduped = []
        seen = set()
        for cfg in configs:
            key = (
                cfg["type"],
                tuple(cfg["features"]),
                tuple(sorted((k, repr(v)) for k, v in cfg["kwargs"].items())),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(cfg)
        configs = deduped
        self._term_configs = configs
        self._terms: List[_WoodTerm] = instantiate_wood_terms(
            configs,
            select=self.select,
            fit_intercept=self.fit_intercept,
            spline_order=self.spline_order,
        )

        self._coef_slices: List[Tuple[int, int]] = []
        self.coef_: Optional[np.ndarray] = None
        self.statistics_: Optional[Dict[str, Any]] = None
        self._design_matrix_: Optional[np.ndarray] = None
        self._training_weights: Optional[np.ndarray] = None
        self._training_y: Optional[np.ndarray] = None
        self._training_x: Optional[np.ndarray] = None
        self._training_fitted: Optional[np.ndarray] = None
        self._training_explicit_offset: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"GAMCore(formula='{self.formula}', method='{self.method}') [{status}]"

    def _compile(self, x: np.ndarray) -> None:
        super()._compile(x)
        apply_side_constraints(self._terms, x, self.fit_intercept)

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
    ) -> "GAMCore":
        r"""Fit multi-term GAM model using REML or GCV criteria.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Design covariate data.
        y : array_like of shape (n_samples,)
            Response values.
        weights : array_like of shape (n_samples,), optional
            Non-negative prior observation weights :math:`w_i`.
        offset : array_like of shape (n_samples,), optional
            Fixed additive linear-predictor offset (Gaussian identity scope).
            Formula ``offset(j)`` terms are also supported and summed with
            this vector.

        Returns
        -------
        self : GAMCore
            Fitted model instance.
        """
        x_arr, y_arr, w_arr = _validate_xyw(x, y, weights)
        state = self._snapshot_fit_state()
        try:
            self._compile(x_arr)
            return self._fit_compiled(x_arr, y_arr, w_arr, offset=offset)
        except Exception:
            self._restore_fit_state(state)
            raise

    def _fit_compiled(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        w_arr: Optional[np.ndarray],
        compute_inference: bool = True,
        clear_cache: bool = True,
        sp_opt: Optional[List[float]] = None,
        offset: Optional[ArrayLike] = None,
    ) -> "GAMCore":
        self._compute_coef_slices()
        X = self._build_model_matrix(x_arr)
        if clear_cache:
            for term in self._terms:
                if hasattr(term, "_cached_X"):
                    term._cached_X = None
                    term._cached_cols = None
        self._design_matrix_ = X if self._store_design_matrix else None
        p = X.shape[1]

        S_list: List[np.ndarray] = []
        sp_fixed: List[Optional[float]] = []
        pen_counts: List[int] = []

        for i, term in enumerate(self._terms):
            start, end = self._coef_slices[i]
            pens = term.build_penalties()
            pen_counts.append(len(pens))
            user_sp = getattr(term, "_penalty_user_sp", None)
            if user_sp is None:
                user_sp = (
                    term._user_sp
                    if hasattr(term, "_user_sp")
                    else getattr(term, "sp", None)
                )
            term_sps = user_sp if user_sp is not None else [None] * len(pens)
            for pen_idx, P_sub in enumerate(pens):
                P_full = np.zeros((p, p), dtype=float)
                P_full[start:end, start:end] = P_sub
                S_list.append(P_full)
                sp_fixed.append(
                    term_sps[pen_idx] if pen_idx < len(term_sps) else None
                )

        explicit_offset = (
            None
            if offset is None
            else self._validate_explicit_offset(offset, len(x_arr)).copy()
        )
        offset_vec = self._evaluate_offset(x_arr)
        if explicit_offset is not None:
            offset_vec = offset_vec + explicit_offset
        fit_res = fit_wood_engine(
            X=X,
            y=y_arr,
            S_list=S_list,
            sp_fixed=(
                sp_fixed if any(sp is not None for sp in sp_fixed) else None
            ),
            method=self.method,
            gamma=self.gamma,
            coef_slices=self._coef_slices,
            weights=w_arr,
            compute_inference=compute_inference,
            sp_opt=sp_opt,
            offset=offset_vec,
            scale=self.scale,
        )

        self.coef_ = fit_res["coef"]
        self._training_x = np.array(x_arr, copy=True)
        self._training_explicit_offset = explicit_offset
        self._training_fitted = np.asarray(
            X @ self.coef_ + offset_vec, dtype=float
        ).copy()

        sp_idx = 0
        for term, n_pens in zip(self._terms, pen_counts):
            if n_pens > 0:
                term.sp = fit_res["sp"][sp_idx : sp_idx + n_pens]
                sp_idx += n_pens

        self.statistics_ = {
            "edof": fit_res["edof"],
            "edof1": fit_res["edof1"],
            "edof_per_coef": fit_res["edof_per_coef"],
            "scale": fit_res["scale"],
            "cov": fit_res["Vp"],
            "Vp": fit_res["Vp"],
            "Ve": fit_res["Ve"],
            "Vc": fit_res["Vc"],
            "Vp_unscaled": fit_res["Vp_unscaled"],
            "Ve_unscaled": fit_res["Ve_unscaled"],
            "se": fit_res["se"],
            "rss": fit_res["rss"],
            "deviance": fit_res["deviance"],
            "null_deviance": fit_res["null_deviance"],
            "deviance_explained": fit_res["deviance_explained"],
            "r_sq_adj": fit_res["r_sq_adj"],
            "n_samples": fit_res["n_samples"],
            "GCV": fit_res["GCV"],
            "score": fit_res["score"],
            "method": fit_res["method"],
            "scale_estimated": fit_res.get("scale_estimated", True),
            "sp": fit_res["free_sp"],
            "free_sp": fit_res["free_sp"],
            "full_sp": fit_res["full_sp"],
            "edf_per_term": fit_res["edf_per_term"],
            "f_stat_per_term": fit_res["f_stat_per_term"],
            "p_values_per_term": fit_res["p_values_per_term"],
            "ref_df_per_term": fit_res["ref_df_per_term"],
            "edof_aic": fit_res["edof_aic"],
            "log_weights_sum": fit_res["log_weights_sum"],
            "optimizer": fit_res["optimizer"],
            "zero_scale": fit_res["zero_scale"],
            "zero_scale_floor": fit_res["zero_scale_floor"],
            "constant_response": fit_res["constant_response"],
            "saturated": fit_res["saturated"],
            "R": fit_res["R"],
            "_S_final": fit_res["_S_final"],
            "_S_unit": fit_res["_S_unit"],
            "_pen_bounds": fit_res["_pen_bounds"],
            "_edof1_per_coef": fit_res["_edof1_per_coef"],
            "offset": offset_vec.copy(),
        }
        self._training_weights = (
            None if w_arr is None else np.asarray(w_arr, dtype=float).copy()
        )
        self._training_y = np.asarray(y_arr, dtype=float).copy()
        return self

    def gridsearch(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_splines_grids: Optional[Any] = None,
        gamma: Optional[float] = None,
        n_splines: Optional[Any] = None,
        search_terms: Optional[Any] = None,
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
        **kwargs: Any,
    ) -> "GAMCore":
        """Search over candidate basis dimensions k for smooth terms via GCV.

        Candidate configurations are always ranked by their GCV score
        (``statistics_['GCV']``), regardless of ``self.method``; each candidate
        uses ``self.method`` for continuous smoothing-parameter estimation.
        """
        k_kw = kwargs.pop("k", None)
        if kwargs:
            raise ValueError(
                f"Unrecognised kwargs for gridsearch(): {list(kwargs.keys())}"
            )
        supplied_grids = [
            name
            for name, val in (
                ("n_splines_grids", n_splines_grids),
                ("n_splines", n_splines),
                ("k", k_kw),
            )
            if val is not None
        ]
        if len(supplied_grids) > 1:
            raise ValueError(
                f"Specify only one of {', '.join(supplied_grids)}, not multiple."
            )
        gamma = self.gamma if gamma is None else float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")
        x_arr, y_arr, w_arr = _validate_xyw(x, y, weights)
        self._validate_feature_indices(x_arr.shape[1] if x_arr.ndim > 1 else 1)

        if n_splines_grids is None:
            n_splines_grids = n_splines if n_splines is not None else k_kw

        all_smooth = [
            i
            for i, t in enumerate(self._terms)
            if isinstance(t, _WoodTensorTerm)
            or (isinstance(t, _WoodSplineTerm) and t.bs != "re")
        ]
        if not all_smooth:
            if n_splines_grids is not None:
                raise ValueError(
                    f"n_splines/k gridsearch requires at least one smooth term (got '{self.formula}')."
                )
            prev_gamma = self.gamma
            self.gamma = gamma
            try:
                return self.fit(x_arr, y_arr, weights=w_arr, offset=offset)
            except Exception:
                self.gamma = prev_gamma
                raise

        selected = self._parse_search_terms(
            search_terms,
            {
                "s": _WoodSplineTerm,
                "te": lambda t: isinstance(t, _WoodTensorTerm) and t.kind == "te",
                "ti": lambda t: isinstance(t, _WoodTensorTerm) and t.kind == "ti",
                "f": _WoodFactorTerm,
                "l": _WoodLinearTerm,
            },
            all_smooth,
        )
        smooth_set = set(all_smooth)
        smooth_indices = [i for i in selected if i in smooth_set]
        if not smooth_indices:
            if n_splines_grids is not None:
                raise ValueError(
                    "search_terms did not select any smooth term for n_splines/k gridsearch."
                )
            prev_gamma = self.gamma
            self.gamma = gamma
            try:
                return self.fit(x_arr, y_arr, weights=w_arr, offset=offset)
            except Exception:
                self.gamma = prev_gamma
                raise

        if n_splines_grids is None:
            grids = [
                np.array([4, 6, 8])
                if isinstance(self._terms[i], _WoodTensorTerm)
                else np.arange(6, 16, 2)
                for i in smooth_indices
            ]
        elif isinstance(n_splines_grids, np.ndarray) and n_splines_grids.ndim == 2:
            if n_splines_grids.shape[0] != len(smooth_indices):
                raise ValueError(
                    f"Expected {len(smooth_indices)} grids (one per smooth term), got {n_splines_grids.shape[0]}."
                )
            grids = [_iter_1d(row) for row in n_splines_grids]
        elif isinstance(n_splines_grids, (list, tuple)) and any(
            isinstance(v, (list, tuple, np.ndarray)) for v in n_splines_grids
        ):
            if len(n_splines_grids) != len(smooth_indices):
                raise ValueError(
                    f"Expected {len(smooth_indices)} grids (one per smooth term), got {len(n_splines_grids)}."
                )
            grids = [_iter_1d(g) for g in n_splines_grids]
        else:
            grids = [_iter_1d(n_splines_grids)] * len(smooth_indices)

        if any(len(g) == 0 for g in grids):
            raise ValueError("n_splines_grids entries must be non-empty.")
        grids = [
            np.array([_require_int(v, "n_splines (k)") for v in g], dtype=int)
            for g in grids
        ]

        # Cache compiled terms by (term_idx, k) so unchanged bases are compiled once.
        n_features = x_arr.shape[1] if x_arr.ndim > 1 else 1
        x_compile = x_arr
        searched_set = set(smooth_indices)
        term_cache: Dict[Tuple[int, Optional[int]], _WoodTerm] = {}
        for i in range(len(self._terms)):
            if i not in searched_set:
                t = copy.copy(self._terms[i])
                t.compile(x_compile)
                term_cache[(i, None)] = t

        best_gcv = np.inf
        best_model: Optional[GAMCore] = None
        last_err: Optional[Exception] = None

        for combo in cartesian_product(*grids):
            configs_copy = [dict(cfg) for cfg in self._term_configs]
            k_by_term = {
                term_i: int(combo[idx_in_smooth])
                for idx_in_smooth, term_i in enumerate(smooth_indices)
            }
            cand_terms: List[_WoodTerm] = []
            try:
                for i, cfg in enumerate(configs_copy):
                    if i in k_by_term:
                        k_val = k_by_term[i]
                        term_kw = dict(cfg.get("kwargs", {}))
                        term_kw.pop("n_splines", None)
                        term_kw["k"] = k_val
                        cfg["kwargs"] = term_kw
                        cache_key: Tuple[int, Optional[int]] = (i, k_val)
                        if cache_key not in term_cache:
                            built = instantiate_wood_terms(
                                [cfg],
                                select=self.select,
                                fit_intercept=getattr(self._terms[i], "absorb_cons", True),
                                spline_order=self.spline_order,
                            )[0]
                            built.compile(x_compile)
                            term_cache[cache_key] = built
                    else:
                        cache_key = (i, None)
                    t_copy = copy.copy(term_cache[cache_key])
                    if hasattr(t_copy, "_user_sp"):
                        user_sp = t_copy._user_sp
                        t_copy.sp = list(user_sp) if user_sp is not None else None
                    cand_terms.append(t_copy)

                apply_side_constraints(cand_terms, x_compile, self.fit_intercept)
                cand_model = GAMCore.__new__(GAMCore)
                cand_model.formula = self.formula
                cand_model.method = self.method
                cand_model.gamma = gamma
                cand_model.fit_intercept = self.fit_intercept
                cand_model.spline_order = self.spline_order
                cand_model.select = self.select
                cand_model.scale = self.scale
                cand_model._offset_features = list(self._offset_features)
                cand_model._store_design_matrix = self._store_design_matrix
                cand_model.n_features_in_ = n_features
                cand_model._terms = cand_terms
                cand_model._term_configs = configs_copy
                cand_model._fit_compiled(
                    x_arr, y_arr, w_arr, compute_inference=False,
                    clear_cache=False, offset=offset,
                )
                if best_model is None or cand_model.statistics_["GCV"] < best_gcv:
                    best_gcv = cand_model.statistics_["GCV"]
                    best_model = cand_model
            except (ValueError, np.linalg.LinAlgError) as exc:
                last_err = exc
                continue

        if best_model is not None:
            _finalize_gridsearch_best(best_model, x_arr, y_arr, w_arr, offset)
            self.gamma = gamma
            self._adopt_fit(best_model)
            return self

        raise ValueError(f"All gridsearch candidates failed; last error: {last_err}") from last_err

    def _adopt_fit(self, other: "GAMCore") -> None:
        self.n_features_in_ = other.n_features_in_
        self._term_configs = other._term_configs
        self._terms = other._terms
        self._coef_slices = other._coef_slices
        self.coef_ = other.coef_
        self.statistics_ = other.statistics_
        self._design_matrix_ = other._design_matrix_
        self._training_weights = other._training_weights
        self._training_y = other._training_y
        self._training_x = other._training_x
        self._training_fitted = other._training_fitted
        self._training_explicit_offset = other._training_explicit_offset

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 200,
        figsize: Optional[Tuple[int, int]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple:
        """Plot partial dependence for all terms in the GAM."""
        return plot_gamcore_decomposition(
            self,
            x,
            y,
            n_grid=n_grid,
            extrap_frac=0.0,
            figsize=figsize,
            feature_names=feature_names,
        )


def _finalize_gridsearch_best(
    best_model: GAMCore,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    w_arr: Optional[np.ndarray],
    offset: Optional[ArrayLike],
) -> None:
    """Refit winning gridsearch candidate with full inference while preserving optimizer info."""
    prev_opt = dict(best_model.statistics_.get("optimizer") or {})
    best_model._fit_compiled(
        x_arr,
        y_arr,
        w_arr,
        compute_inference=True,
        clear_cache=True,
        sp_opt=best_model.statistics_.get(
            "full_sp", best_model.statistics_["sp"]
        ),
        offset=offset,
    )
    if prev_opt.get("n_starts", 0) > 0:
        opt_cur = best_model.statistics_["optimizer"]
        for key in (
            "success",
            "nit",
            "nfev",
            "grad_norm",
            "grad",
            "at_lower_bound",
            "at_upper_bound",
            "n_starts",
            "message",
        ):
            if key in prev_opt:
                opt_cur[key] = prev_opt[key]
