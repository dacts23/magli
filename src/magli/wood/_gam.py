"""Multi-term GAM with formula interface and REML/GCV optimization (Wood backend)."""

from __future__ import annotations

import copy
from itertools import product as cartesian_product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._base import _GAMBase
from .._families import resolve_family
from .._formula import parse_formula
from .._plotting import plot_gamcore_decomposition
from .._validation import (
    _bind_named_configs,
    _detect_table_cat_cols,
    _iter_1d,
    _normalize_wood_method,
    _require_bool,
    _require_int,
    _resolve_weights_arg,
    _validate_scale,
    _validate_xyw,
)
from ._optimizer import fit_wood_engine
from ._terms import (
    _WoodFactorTerm,
    _WoodLinearTerm,
    _WoodSplineTerm,
    _WoodTensorTerm,
    _WoodTerm,
    apply_side_constraints,
    expand_and_compile_wood_terms,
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
    method : {'REML', 'ML', 'P-REML', 'P-ML', 'GCV.Cp', 'GCV'}, default='REML'
        Smoothing optimization criterion (case-insensitive; ``'GCV'`` is an
        alias for ``'GCV.Cp'``). Magli defaults to ``'REML'`` whereas R
        ``mgcv::gam`` defaults to ``'GCV.Cp'``. Unimplemented criteria
        (``GACV.Cp``/``NCV``/``FREML``) raise a clear ``ValueError``.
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
        scale: float | None = None,
        family: str = "gaussian",
        link: str | None = None,
    ) -> None:
        self._init_params = {
            "formula": formula,
            "method": method,
            "gamma": gamma,
            "fit_intercept": fit_intercept,
            "spline_order": spline_order,
            "select": select,
            "scale": scale,
            "family": family,
            "link": link,
        }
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
        self.family = family
        self.link = link
        self._fam = resolve_family(family, link)

        configs = parse_formula(formula)
        raw_offset_features = [
            cfg["features"][0] for cfg in configs if cfg["type"] == "offset"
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
        (
            self._uses_named_features,
            self._bound_columns,
            configs,
            self._offset_features,
        ) = _bind_named_configs(deduped, raw_offset_features)
        self._term_configs = configs
        self._terms: list[_WoodTerm] = instantiate_wood_terms(
            configs,
            select=self.select,
            fit_intercept=self.fit_intercept,
            spline_order=self.spline_order,
        )
        self._base_terms: list[_WoodTerm] = list(self._terms)
        self._table_categorical_cols: set[int] = set()

        self._init_fit_state()

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"GAMCore(formula='{self.formula}', method='{self.method}') [{status}]"

    def _compile(self, x: np.ndarray) -> None:
        self._terms = list(self._base_terms)
        n_cols = x.shape[1] if x.ndim > 1 else 1
        self._validate_feature_indices(n_cols)
        self.n_features_in_ = n_cols
        needs_expand = any(
            getattr(t, "by", None) is not None or getattr(t, "bs", None) == "fs"
            for t in self._base_terms
        )
        if needs_expand:
            self._terms = expand_and_compile_wood_terms(
                self._base_terms, x, table_cat_cols=self._table_categorical_cols
            )
        else:
            for term in self._terms:
                term.compile(x)
        apply_side_constraints(self._terms, x, self.fit_intercept)

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> GAMCore:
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
            if (self._fam.supports_2col_binomial and y_arr.ndim == 2)
            else None
        )
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        state = self._snapshot_fit_state()
        try:
            self._table_categorical_cols = _detect_table_cat_cols(x, fit_cols)
            self._compile(x_arr)
            self._set_feature_names_in(fit_cols)
            self._training_binom_trials = trials
            return self._fit_compiled(x_arr, y_arr, w_arr, offset=offset)
        except Exception:
            self._restore_fit_state(state)
            raise

    def _fit_compiled(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        w_arr: np.ndarray | None,
        compute_inference: bool = True,
        clear_cache: bool = True,
        sp_opt: list[float] | None = None,
        offset: ArrayLike | None = None,
        _qr_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> GAMCore:
        self._compute_coef_slices()
        X = self._build_model_matrix(x_arr)
        if clear_cache:
            for term in self._terms:
                if isinstance(term, (_WoodSplineTerm, _WoodTensorTerm)):
                    term._cached_X = None
                    term._cached_cols = None
        self._design_matrix_ = X if self._store_design_matrix else None
        p = X.shape[1]

        S_list: list[np.ndarray] = []
        sp_fixed: list[float | None] = []
        pen_counts: list[int] = []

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
            _qr_cache=_qr_cache,
            family=self._fam,
            fit_intercept=self.fit_intercept,
            trials=getattr(self, "_training_binom_trials", None),
        )

        self.coef_ = fit_res["coef"]
        self._training_x = np.array(x_arr, copy=True)
        self._training_explicit_offset = explicit_offset
        if self._fam.is_gaussian_identity:
            self._training_fitted = np.asarray(
                X @ self.coef_ + offset_vec, dtype=float
            ).copy()
        else:
            self._training_fitted = np.asarray(
                self._fam.link.link_inv(X @ self.coef_ + offset_vec), dtype=float
            ).copy()

        sp_idx = 0
        for term, n_pens in zip(self._terms, pen_counts):
            if n_pens > 0 and isinstance(term, (_WoodSplineTerm, _WoodTensorTerm)):
                term.sp = fit_res["sp"][sp_idx : sp_idx + n_pens]
                sp_idx += n_pens

        stats = {k: v for k, v in fit_res.items() if k != "coef"}
        stats["cov"] = fit_res["Vp"]
        stats["sp"] = fit_res["free_sp"]
        stats["offset"] = offset_vec.copy()
        self.statistics_ = stats
        self._training_weights = (
            None if w_arr is None else np.asarray(w_arr, dtype=float).copy()
        )
        self._training_y = np.asarray(y_arr, dtype=float).copy()
        return self

    def gridsearch(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_splines_grids: Any | None = None,
        gamma: float | None = None,
        n_splines: Any | None = None,
        search_terms: Any | None = None,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        **kwargs: Any,
    ) -> GAMCore:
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
        w_in = _resolve_weights_arg(weights, sample_weight)
        x_raw, fit_cols = self._prepare_fit_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(
            x_raw, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = np.sum(y_arr, axis=1) if y_arr.ndim == 2 else None
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        self._validate_feature_indices(x_arr.shape[1] if x_arr.ndim > 1 else 1)
        self._evaluate_offset(x_arr, offset)
        cat_cols = _detect_table_cat_cols(x, fit_cols)
        base_terms = self._base_terms
        needs_expand = any(
            getattr(t, "by", None) is not None or getattr(t, "bs", None) == "fs"
            for t in base_terms
        )

        if n_splines_grids is None:
            n_splines_grids = n_splines if n_splines is not None else k_kw

        all_smooth = [
            i
            for i, t in enumerate(base_terms)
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
                return self.fit(x, y, weights=w_in, offset=offset)
            except Exception:
                self.gamma = prev_gamma
                raise

        saved_terms = self._terms
        self._terms = base_terms
        try:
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
        finally:
            self._terms = saved_terms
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
                return self.fit(x, y, weights=w_in, offset=offset)
            except Exception:
                self.gamma = prev_gamma
                raise

        grids = _resolve_wood_k_grids(n_splines_grids, smooth_indices, base_terms)

        # Cache compiled terms (expanded lists for factor-by) by (base_term_idx, k).
        n_features = x_arr.shape[1] if x_arr.ndim > 1 else 1
        x_compile = x_arr
        searched_set = set(smooth_indices)
        term_cache: dict[tuple[int, int | None], list[_WoodTerm]] = {}
        for i in range(len(base_terms)):
            if i not in searched_set:
                term_cache[(i, None)] = (
                    expand_and_compile_wood_terms([base_terms[i]], x_compile, table_cat_cols=cat_cols)
                    if needs_expand
                    else _compile_single_copy(base_terms[i], x_compile)
                )

        best_gcv = np.inf
        best_model: GAMCore | None = None
        last_err: Exception | None = None

        for combo in cartesian_product(*grids):
            k_by_term = {
                term_i: int(combo[idx_in_smooth])
                for idx_in_smooth, term_i in enumerate(smooth_indices)
            }
            try:
                cand_terms, configs_copy = self._build_gridsearch_candidate_terms(
                    k_by_term, base_terms, term_cache, x_compile, cat_cols, needs_expand
                )
                cand_model = self._clone_gridsearch_candidate(
                    gamma=gamma,
                    n_features=n_features,
                    base_terms=base_terms,
                    cat_cols=cat_cols,
                    cand_terms=cand_terms,
                    configs_copy=configs_copy,
                    trials=trials,
                )
                cand_model._fit_compiled(
                    x_arr, y_arr, w_arr, compute_inference=False,
                    clear_cache=False, offset=offset,
                )
                cand_stats = cand_model.statistics_
                if cand_stats is None:
                    raise RuntimeError("Fitted candidate is missing statistics.")
                cand_gcv = cand_stats["GCV"]
                if best_model is None or (
                    np.isfinite(cand_gcv)
                    and (not np.isfinite(best_gcv) or cand_gcv < best_gcv)
                ):
                    best_gcv = cand_gcv
                    best_model = cand_model
            except (ValueError, np.linalg.LinAlgError) as exc:
                last_err = exc
                continue

        if best_model is not None:
            _finalize_gridsearch_best(best_model, x_arr, y_arr, w_arr, offset)
            best_model._base_terms = instantiate_wood_terms(
                best_model._term_configs,
                select=self.select,
                fit_intercept=self.fit_intercept,
                spline_order=self.spline_order,
            )
            best_model._training_binom_trials = trials
            self.gamma = gamma
            if hasattr(self, "_init_params"):
                self._init_params["gamma"] = gamma
            self._adopt_fit(best_model)
            self._set_feature_names_in(fit_cols)
            return self

        raise ValueError(f"All gridsearch candidates failed; last error: {last_err}") from last_err

    def _build_gridsearch_candidate_terms(
        self,
        k_by_term: dict[int, int],
        base_terms: list[_WoodTerm],
        term_cache: dict[tuple[int, int | None], list[_WoodTerm]],
        x_compile: np.ndarray,
        cat_cols: set[int],
        needs_expand: bool,
    ) -> tuple[list[_WoodTerm], list[dict[str, Any]]]:
        """Build, cache, and side-constrain candidate term objects for a single k combo."""
        configs_copy = [dict(cfg) for cfg in self._term_configs]
        cand_terms: list[_WoodTerm] = []
        for i, cfg in enumerate(configs_copy):
            if i in k_by_term:
                k_val = k_by_term[i]
                term_kw = dict(cfg.get("kwargs", {}))
                term_kw.pop("n_splines", None)
                term_kw["k"] = k_val
                cfg["kwargs"] = term_kw
                cache_key: tuple[int, int | None] = (i, k_val)
                if cache_key not in term_cache:
                    built = instantiate_wood_terms(
                        [cfg],
                        select=self.select,
                        fit_intercept=self.fit_intercept,
                        spline_order=self.spline_order,
                    )[0]
                    term_cache[cache_key] = (
                        expand_and_compile_wood_terms([built], x_compile, table_cat_cols=cat_cols)
                        if needs_expand
                        else _compile_single_copy(built, x_compile)
                    )
            else:
                cache_key = (i, None)
            for cached_t in term_cache[cache_key]:
                t_copy = copy.copy(cached_t)
                if isinstance(t_copy, (_WoodSplineTerm, _WoodTensorTerm)):
                    user_sp = t_copy._user_sp
                    t_copy.sp = list(user_sp) if user_sp is not None else None
                cand_terms.append(t_copy)
        apply_side_constraints(cand_terms, x_compile, self.fit_intercept)
        return cand_terms, configs_copy

    def _clone_gridsearch_candidate(
        self,
        *,
        gamma: float,
        n_features: int,
        base_terms: list[_WoodTerm],
        cat_cols: set[int],
        cand_terms: list[_WoodTerm],
        configs_copy: list[dict[str, Any]],
        trials: np.ndarray | None,
    ) -> GAMCore:
        """Create a lightweight unfitted GAMCore clone sharing immutable configuration."""
        cand_model = GAMCore.__new__(GAMCore)
        cand_model._init_params = dict(self._init_params)
        cand_model._uses_named_features = self._uses_named_features
        cand_model._bound_columns = list(self._bound_columns)
        cand_model.formula = self.formula
        cand_model.method = self.method
        cand_model.gamma = gamma
        cand_model.fit_intercept = self.fit_intercept
        cand_model.spline_order = self.spline_order
        cand_model.select = self.select
        cand_model.scale = self.scale
        cand_model.family = self.family
        cand_model.link = self.link
        cand_model._fam = self._fam
        cand_model._offset_features = list(self._offset_features)
        cand_model._store_design_matrix = self._store_design_matrix
        cand_model.n_features_in_ = n_features
        cand_model._base_terms = list(base_terms)
        cand_model._table_categorical_cols = set(cat_cols)
        cand_model._terms = cand_terms
        cand_model._term_configs = configs_copy
        cand_model._training_binom_trials = trials
        return cand_model

    def _adopt_fit(self, other: GAMCore) -> None:
        self.n_features_in_ = other.n_features_in_
        if hasattr(other, "feature_names_in_"):
            self.feature_names_in_ = other.feature_names_in_
        self._term_configs = other._term_configs
        self._base_terms = other._base_terms
        self._table_categorical_cols = other._table_categorical_cols
        self._terms = other._terms
        self._coef_slices = other._coef_slices
        self.coef_ = other.coef_
        self.statistics_ = other.statistics_
        self._design_matrix_ = other._design_matrix_
        self._training_weights = other._training_weights
        self._training_binom_trials = getattr(other, "_training_binom_trials", None)
        self._training_y = other._training_y
        self._training_x = other._training_x
        self._training_fitted = other._training_fitted
        self._training_explicit_offset = other._training_explicit_offset

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 200,
        figsize: tuple[int, int] | None = None,
        feature_names: list[str] | None = None,
    ) -> tuple:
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


def _resolve_wood_k_grids(
    n_splines_grids: Any | None,
    smooth_indices: list[int],
    base_terms: list[_WoodTerm],
) -> list[np.ndarray]:
    """Resolve and validate per-term basis-dimension candidate grids for Wood GAMCore."""
    if n_splines_grids is None:
        from ._smooths import _tp_default_m, _tp_null_dim

        grids: list[Any] = []
        for i in smooth_indices:
            t = base_terms[i]
            if isinstance(t, _WoodTensorTerm):
                grids.append(np.array([4, 6, 8]))
            elif isinstance(t, _WoodSplineTerm) and t.d >= 2 and t.bs in ("tp", "ts"):
                m_eff = _tp_default_m(t.d) if t.m is None else _require_int(t.m, "m")
                start = max(6, _tp_null_dim(t.d, m_eff) + 2)
                grids.append(np.arange(start, start + 10, 2))
            else:
                grids.append(np.arange(6, 16, 2))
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
    return [
        np.array([_require_int(v, "n_splines (k)") for v in g], dtype=int)
        for g in grids
    ]


def _compile_single_copy(term: _WoodTerm, x: np.ndarray) -> list[_WoodTerm]:
    t = copy.copy(term)
    t.compile(x)
    return [t]


def _finalize_gridsearch_best(
    best_model: GAMCore,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    w_arr: np.ndarray | None,
    offset: ArrayLike | None,
) -> None:
    """Refit winning gridsearch candidate with full inference while preserving optimizer info."""
    prev_stats = best_model.statistics_
    if prev_stats is None:
        raise RuntimeError("Fitted candidate is missing statistics.")
    prev_opt = dict(prev_stats.get("optimizer") or {})
    best_model._fit_compiled(
        x_arr,
        y_arr,
        w_arr,
        compute_inference=True,
        clear_cache=True,
        sp_opt=prev_stats.get("full_sp", prev_stats["sp"]),
        offset=offset,
    )
    if prev_opt.get("n_starts", 0) > 0:
        cur_stats = best_model.statistics_
        if cur_stats is None:
            raise RuntimeError("Refitted candidate is missing statistics.")
        opt_cur = cur_stats["optimizer"]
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
