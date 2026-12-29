"""Shared base class for GAM backends."""

from __future__ import annotations

import copy
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from ._diagnostics import check_basis_dim, compare_anova
from ._diagnostics import concurvity as _concurvity_fn
from ._plotting import plot_diagnostics as _plot_diagnostics_fn
from ._prediction import (
    _TermsPrediction,
    compute_intervals,
    partial_dependence_aligned,
    partial_dependence_model,
    posterior_samples_model,
    predict_aligned,
    simulate_model,
    simultaneous_intervals_model,
)
from ._summary import build_summary_dict as _build_summary_dict_fn
from ._validation import (
    _check_univariate_x,
    _extract_table_columns,
    _replace_na_sentinels,
    _validate_scale,
)
from ._validation import (
    _validate_weights as _validate_weights,
)
from ._validation import (
    _validate_y as _validate_y,
)


def _normalize_predict_kwargs(
    kwargs: dict[str, Any],
    *,
    se_with_mean: bool = False,
    na_action: str = "pass",
    iterms_type: int | None = None,
    caller: str = "predict",
) -> tuple[bool, str, int | None]:
    """Normalize R-style predict aliases and validate unexpected keyword args."""
    if "seWithMean" in kwargs:
        se_with_mean = bool(kwargs.pop("seWithMean"))
    if "na.action" in kwargs:
        na_action = kwargs.pop("na.action")
    if "iterms.type" in kwargs:
        if iterms_type is not None:
            raise ValueError(
                "Specify only one of 'iterms_type' or 'iterms.type', not both."
            )
        iterms_type = kwargs.pop("iterms.type")
    if iterms_type is not None and (
        isinstance(iterms_type, bool) or iterms_type not in (1, 2)
    ):
        raise ValueError("iterms_type must be None, 1, or 2.")
    if kwargs:
        raise TypeError(
            f"{caller}() got unexpected keyword argument(s): {', '.join(kwargs)}"
        )
    return se_with_mean, na_action, iterms_type


class _GAMBase:
    r"""Shared lifecycle, prediction, inference, criteria, and diagnostic methods.

    Abstract base class inherited by both the Wood (:class:`magli.wood.GAMCore`)
    and Eilers-Marx (:class:`magli.eilers.GAMCore`) engines. Provides unified
    prediction, confidence/prediction interval computation, partial dependence
    evaluation, information criteria (AIC, BIC), log-likelihood, and visualization.

    Attributes
    ----------
    coef_ : ndarray of shape (n_coefficients,) or None
        Estimated regression coefficients in formula-term order (smooth/parametric
        terms as listed in the formula), followed by the intercept when present.
        Note that R mgcv stores parametric terms first and smooths afterwards.
    statistics_ : dict or None
        Dictionary of fit criteria, residual statistics, and covariance matrices.
    formula : str
        Model formula string.
    fit_intercept : bool
        Whether an intercept term :math:`\beta_0` is fitted.
    is_fitted : bool
        Boolean flag indicating whether the model has been fitted to data.
    n_terms : int
        Number of additive terms in the model specification.
    """

    _scale_is_var: bool = False
    _store_design_matrix: bool = False
    _estimator_type: str = "regressor"
    _uses_named_features: bool = False
    _bound_columns: list[str]
    _init_params: dict[str, Any]
    formula: str = ""
    fit_intercept: bool = True
    _terms: list[Any]
    _coef_slices: list[tuple[int, int]]
    coef_: np.ndarray | None = None
    statistics_: dict[str, Any] | None = None
    _design_matrix_: np.ndarray | None = None
    _training_x: np.ndarray | None = None
    _training_y: np.ndarray | None = None
    _training_weights: np.ndarray | None = None
    _training_binom_trials: np.ndarray | None = None
    _training_fitted: np.ndarray | None = None
    _training_explicit_offset: np.ndarray | None = None
    _offset_features: list[int]

    def _init_fit_state(self) -> None:
        """Initialize fitted outputs and cached training arrays to unfitted state."""
        self._coef_slices = []
        self.coef_ = None
        self.statistics_ = None
        self._design_matrix_ = None
        self._training_x = None
        self._training_y = None
        self._training_weights = None
        self._training_binom_trials = None
        self._training_fitted = None
        self._training_explicit_offset = None

    def _fitted_state(self) -> tuple[np.ndarray, dict[str, Any]]:
        """Assert fitted state and return narrowed (coef_, statistics_)."""
        self._check_fitted()
        assert self.coef_ is not None and self.statistics_ is not None
        return self.coef_, self.statistics_

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils._tags import RegressorTags, Tags, TargetTags

        return Tags(
            estimator_type="regressor",
            target_tags=TargetTags(required=True),
            regressor_tags=RegressorTags(),
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters for scikit-learn compatibility."""
        return dict(getattr(self, "_init_params", {}))

    def set_params(self, **params: Any) -> _GAMBase:
        """Set constructor parameters, rebuild model structure, and clear fit state."""
        if not params:
            return self
        init_params = getattr(self, "_init_params", {})
        invalid = [k for k in params if k not in init_params]
        if invalid:
            raise ValueError(
                f"Invalid parameter(s) {invalid} for estimator {type(self).__name__}. "
                "Check the list of available parameters with get_params()."
            )
        prev_dict = dict(self.__dict__)
        merged = dict(init_params)
        merged.update(params)
        for a, b in (("n_splines", "k"), ("lam", "sp")):
            if a in merged and b in merged:
                if a in params and b not in params:
                    merged[b] = None
                elif b in params and a not in params:
                    merged[a] = None
        try:
            self.__init__(**merged)  # type: ignore[misc]
            for attr in ("feature_names_in_", "n_features_in_"):
                if hasattr(self, attr):
                    delattr(self, attr)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(prev_dict)
            raise
        return self

    def score(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> float:
        """Return weighted R^2 score matching scikit-learn RegressorMixin.score."""
        family = getattr(self, "_fam", None)
        allow_2col = family is not None and family.supports_2col_binomial
        y_arr = _validate_y(y, allow_2col=allow_2col)
        w = _validate_weights(sample_weight, len(y_arr))
        if family is not None and allow_2col and y_arr.ndim == 2:
            y_arr, w = family.normalize_y_weights(y_arr, w)
        y_pred = np.asarray(self.predict(X, offset=offset), dtype=float)
        if len(y_pred) != len(y_arr):
            raise ValueError(
                f"X length ({len(y_pred)}) must match y length ({len(y_arr)})."
            )
        if w is None:
            y_mean = float(np.mean(y_arr))
            ss_res = float(np.sum((y_arr - y_pred) ** 2))
            ss_tot = float(np.sum((y_arr - y_mean) ** 2))
        else:
            y_mean = float(np.average(y_arr, weights=w))
            ss_res = float(np.sum(w * (y_arr - y_pred) ** 2))
            ss_tot = float(np.sum(w * (y_arr - y_mean) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def _col_name(self, idx: Any) -> str:
        if (
            getattr(self, "_uses_named_features", False)
            and isinstance(idx, (int, np.integer))
            and not isinstance(idx, bool)
            and 0 <= int(idx) < len(self._bound_columns)
        ):
            return str(self._bound_columns[int(idx)])
        return str(idx)

    def _prepare_fit_x(self, x: ArrayLike) -> tuple[np.ndarray, list[Any] | None]:
        raw_cols = list(x.columns) if hasattr(x, "columns") else None
        if getattr(self, "_uses_named_features", False):
            return _extract_table_columns(x, self._bound_columns, allow_series=False), list(
                self._bound_columns
            )
        return np.asarray(x), raw_cols

    def _set_feature_names_in(self, fit_cols: list[Any] | None) -> None:
        if fit_cols is not None:
            self.feature_names_in_ = np.array(fit_cols, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

    @property
    def is_fitted(self) -> bool:
        return self.coef_ is not None

    @property
    def n_terms(self) -> int:
        return len(self._terms)

    @property
    def edf_(self) -> float:
        _, st = self._fitted_state()
        return float(st["edof"])

    @property
    def scale_(self) -> float:
        """Estimated residual scale: variance (sigma^2) in magli.wood, standard deviation (sigma) in magli.eilers."""
        _, st = self._fitted_state()
        return float(st["scale"])

    @property
    def intercept_(self) -> float:
        coef, _ = self._fitted_state()
        return float(coef[-1]) if self.fit_intercept else 0.0

    def _scale_variance(self) -> float:
        """Return the fitted residual variance (sigma^2) for both backends."""
        _, st = self._fitted_state()
        s = float(st["scale"])
        return s if self._scale_is_var else s * s

    def fitted(
        self,
        x: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> np.ndarray:
        """Return training fitted values (or predictions for supplied ``x``)."""
        self._check_fitted()
        if x is not None:
            return np.asarray(self.predict(x, offset=offset), dtype=float)
        if self._training_fitted is None:
            raise RuntimeError("Training fitted values are not available.")
        return np.array(self._training_fitted, dtype=float, copy=True)

    def residuals(self, type: str = "deviance") -> np.ndarray:
        """Return family-aware residuals matching R ``residuals.gam``.

        ``type`` is one of ``'deviance'``, ``'pearson'``, ``'scaled.pearson'``,
        ``'working'``, or ``'response'``. For Gaussian identity models with
        weights ``w``: deviance/pearson are ``sqrt(w) * (y - mu)``, scaled
        pearson divides by ``sqrt(sigma^2)``, response is ``y - mu``, and
        working equals response except zero-weight rows are NaN (as in mgcv).
        Non-Gaussian residuals use the family's deviance, variance, and link derivative.
        """
        self._check_fitted()
        valid = ("deviance", "pearson", "scaled.pearson", "working", "response")
        if type not in valid:
            raise ValueError(
                f"Unknown residual type '{type}'. Choose one of {', '.join(valid)}."
            )
        if self._training_y is None or self._training_fitted is None:
            raise RuntimeError("Training data are not available for residuals.")
        y = np.asarray(self._training_y, dtype=float)
        mu = np.asarray(self._training_fitted, dtype=float)
        w = (
            np.ones_like(y)
            if self._training_weights is None
            else np.asarray(self._training_weights, dtype=float)
        )
        # Wood's Gaussian models do not have _fam yet; absence keeps the legacy path.
        family = getattr(self, "_fam", None)
        if family is not None and not family.is_gaussian_identity:
            if type == "response":
                return y - mu
            if type == "working":
                eta = self._training_eta(mu=mu)
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = (y - mu) / family.link.dmu_deta(eta)
                return np.where(w > 0.0, res, np.nan)
            if type == "deviance":
                return np.where(
                    w > 0.0,
                    np.sign(y - mu) * np.sqrt(family.deviance_resids(y, mu, w)),
                    0.0,
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                res = np.sqrt(w) * (y - mu) / np.sqrt(family.variance(family.clip_mu(mu)))
                if type == "scaled.pearson":
                    res = res / np.sqrt(self._scale_variance())
            return np.where(w > 0.0, res, 0.0)
        if type == "response":
            return y - mu
        if type == "working":
            res = y - mu
            if self._training_weights is not None:
                res = np.where(w > 0.0, res, np.nan)
            return res
        res = np.sqrt(w) * (y - mu)
        if type == "scaled.pearson":
            with np.errstate(divide="ignore", invalid="ignore"):
                res = res / np.sqrt(self._scale_variance())
        return res

    def vcov(
        self,
        sandwich: bool = False,
        freq: bool = False,
        dispersion: float | None = None,
        unconditional: bool = False,
    ) -> np.ndarray:
        """Return the coefficient covariance matrix in ``coef_`` order.

        Mirrors ``vcov.gam``: ``Vp`` by default for Wood (``Ve`` for Eilers,
        matching ``summary()`` and ``predict()``), ``Ve`` when ``freq=True``,
        stored ``Vc`` when ``unconditional=True`` and available (falling back
        to ``Vp`` like mgcv), and scales by ``dispersion / sig2`` when a known
        dispersion is supplied. ``sandwich=True`` computes mgcv's
        ``gam.sandwich`` estimate using the training model matrix.
        """
        _, st = self._fitted_state()
        if sandwich:
            if dispersion is not None:
                raise ValueError("dispersion cannot be combined with sandwich=True.")
            Vp = np.asarray(st.get("Vp", st.get("cov")), dtype=float)
            X = self.model_matrix()
            n = X.shape[0]
            df = max(float(n) - self.edf_, 1e-12)
            B2 = (
                0.0
                if (freq or not self._scale_is_var)
                else Vp - np.asarray(st.get("Ve", Vp), dtype=float)
            )
            y = np.asarray(self._training_y, dtype=float)
            mu = self.fitted()
            sig2 = self._scale_variance()
            if sig2 <= 0.0 and (st.get("zero_scale", False) or np.all(y == mu)):
                return np.zeros_like(Vp)
            family = getattr(self, "_fam", None)
            with np.errstate(divide="ignore", invalid="ignore"):
                # Matches mgcv:::gam.sandwich verbatim (unweighted residual score
                # even when prior weights are present).
                if (
                    family is not None
                    and not family.is_gaussian_identity
                    and family.link.name != family.canonical_link
                ):
                    eta = self._training_eta(X=X, mu=mu)
                    mu_c = family.clip_mu(mu)
                    v = (
                        family.link.dmu_deta(eta)
                        * (y - mu)
                        / (sig2 * family.variance(mu_c))
                    )
                else:
                    q_c = (
                        family.canonical_q
                        if (family is not None and not family.is_gaussian_identity)
                        else 1.0
                    )
                    v = q_c * (y - mu) / sig2
                Vs = (n / df) * (Vp @ (X.T @ ((v**2)[:, None] * X)) @ Vp) + B2
            return np.asarray(Vs, dtype=float)
        vc_unscaled = None
        if freq:
            vc = st.get("Ve")
            vc_unscaled = st.get("Ve_unscaled")
        elif unconditional and st.get("Vc") is not None:
            vc = st.get("Vc")
        elif not self._scale_is_var:
            vc = st.get("cov", st.get("Ve", st.get("Vp")))
            vc_unscaled = st.get("Ve_unscaled")
        else:
            vc = st.get("Vp", st.get("cov"))
            vc_unscaled = st.get("Vp_unscaled")
        if dispersion is not None:
            disp = _validate_scale(dispersion)
            assert disp is not None
            if vc_unscaled is not None:
                return disp * np.asarray(vc_unscaled, dtype=float).copy()
            vc = np.asarray(vc, dtype=float).copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                vc = disp * vc / self._scale_variance()
            return vc
        return np.asarray(vc, dtype=float).copy()

    def _build_training_model_matrix(self) -> np.ndarray:
        assert self._training_x is not None
        return self._build_model_matrix(self._training_x)

    def _lpmatrix_names(self, labels_all: list[str] | None = None) -> list[str]:
        if labels_all is None:
            labels_all = [self._term_label(t) for t in self._terms]
        coef_names: list[str] = []
        for j, term in enumerate(self._terms):
            lab = labels_all[j]
            q = int(term.n_coefs)
            if q <= 1:
                coef_names.append(lab)
            else:
                coef_names.extend(f"{lab}.{k + 1}" for k in range(q))
        if self.fit_intercept:
            coef_names.append("(Intercept)")
        return coef_names

    def model_matrix(self, x: ArrayLike | None = None, **kwargs: Any) -> np.ndarray:
        """Return the model matrix (``predict(type='lpmatrix')``) in ``coef_`` order.

        With no ``x`` the stored training covariates are used, matching R
        ``model.matrix.gam``. Extra keyword arguments are forwarded to
        :meth:`predict`.
        """
        self._check_fitted()
        kwargs.pop("type", None)
        if x is None:
            if self._training_x is None:
                raise RuntimeError("Training covariates are not available.")
            if not kwargs:
                return _TermsPrediction(
                    self._build_training_model_matrix(),
                    self._lpmatrix_names(),
                    None,
                )
            return cast(
                np.ndarray,
                self.predict(self._training_x, type="lpmatrix", **kwargs),
            )
        return cast(np.ndarray, self.predict(x, type="lpmatrix", **kwargs))

    def deviance(self) -> float:
        """Return the fitted model deviance (weighted RSS for Gaussian identity)."""
        _, st = self._fitted_state()
        if "deviance" in st:
            return float(st["deviance"])
        return float(st["rss"])

    def nobs(self) -> int:
        """Return the number of observations with positive prior weight."""
        _, st = self._fitted_state()
        if self._training_weights is not None:
            return int(np.sum(np.asarray(self._training_weights) > 0.0))
        if self._training_y is not None:
            return len(self._training_y)
        return int(st.get("n_samples", 0))

    def df_residual(self) -> float:
        """Return residual degrees of freedom ``n_samples - edf``.

        Uses ``statistics_['n_samples']`` (total rows for Wood, matching mgcv's
        ``df.residual``; positive-weight rows for Eilers, matching its internal
        scale denominator).
        """
        _, st = self._fitted_state()
        n = int(st.get("n_samples", 0))
        if n == 0 and self._training_y is not None:
            n = len(self._training_y)
        return float(n - self.edf_)

    def influence(self) -> np.ndarray:
        """Return hat-matrix diagonal (leverage) values at the training data."""
        _, st = self._fitted_state()
        X = self.model_matrix()
        family = getattr(self, "_fam", None)
        if family is not None and not family.is_gaussian_identity:
            w = np.asarray(st["working_weights"], dtype=float)
        else:
            w = (
                np.ones(X.shape[0], dtype=float)
                if self._training_weights is None
                else np.asarray(self._training_weights, dtype=float)
            )
        Vp_unsc = st.get("Vp_unscaled")
        if Vp_unsc is not None:
            Vp_u = np.asarray(Vp_unsc, dtype=float)
            hat = w * np.sum((X @ Vp_u) * X, axis=1)
        else:
            Vp = np.asarray(st.get("Vp", st["cov"]), dtype=float)
            sig2 = self._scale_variance()
            with np.errstate(divide="ignore", invalid="ignore"):
                hat = w * np.sum((X @ Vp) * X, axis=1) / sig2
            if sig2 <= 0.0 or not np.isfinite(sig2):
                hat = np.where(np.isfinite(hat), hat, 0.0)
        return np.asarray(hat, dtype=float)

    hat_values = influence
    hat = influence

    def cooks_distance(self) -> np.ndarray:
        """Return Cook's distance values matching ``cooks.distance.gam``."""
        _, st = self._fitted_state()
        res = self.residuals(type="pearson")
        hat = self.influence()
        sig2 = self._scale_variance()
        p = max(float(self.edf_), np.finfo(float).tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            cooks = (res / (1.0 - hat)) ** 2 * hat / (sig2 * p)
        if sig2 <= 0.0 and (st.get("zero_scale", False) or np.all(res == 0.0)):
            cooks = np.zeros_like(res)
        return np.asarray(cooks, dtype=float)

    def concurvity(self, full: bool = True) -> Any:
        """Compute mgcv-style concurvity measures for smooth terms."""
        return _concurvity_fn(self, full=full)

    def sp_vcov(self, reg: float = 0.001) -> np.ndarray | None:
        """Return the approximate smoothing-parameter covariance matrix.

        Mirrors mgcv 1.9.4 ``sp.vcov`` for REML/ML/P-REML/P-ML Wood fits:
        ``solve(hess + reg)`` (with ``reg`` added to every matrix entry as in
        mgcv) where ``hess`` is the stored outer criterion Hessian. For
        ``REML``/``ML`` with estimated scale the Hessian includes the log-scale
        parameter as its final row/column (``(n_free_sp + 1, n_free_sp + 1)``,
        or ``1 x 1`` when all ``sp`` are fixed); for ``P-REML``/``P-ML`` it has
        shape ``(n_free_sp, n_free_sp)`` with no log-scale block (``None`` when
        all ``sp`` are fixed). Returns ``None`` for GCV/UBRE and Eilers models.
        """
        _, st = self._fitted_state()
        if st.get("method") not in ("REML", "ML", "P-REML", "P-ML"):
            return None
        opt = st.get("optimizer") or {}
        hess = opt.get("hess")
        if hess is None:
            return None
        hess = np.asarray(hess, dtype=float)
        if hess.size == 0:
            return None
        return np.linalg.solve(hess + float(reg), np.eye(hess.shape[0]))

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() or gridsearch() first.")

    def _reshape_x(self, x: ArrayLike) -> np.ndarray:
        if getattr(self, "_uses_named_features", False):
            return _replace_na_sentinels(
                _extract_table_columns(x, self._bound_columns, allow_series=True)
            )
        x_arr = np.asarray(x)
        if x_arr.ndim > 2:
            raise ValueError(f"Expected 1D or 2D array, got {x_arr.ndim}D.")
        x_arr = _replace_na_sentinels(x_arr)
        n_feat = self._required_feature_count() or getattr(self, "n_features_in_", 1)
        if x_arr.ndim == 0:
            if n_feat > 1:
                raise ValueError(f"Expected {n_feat} features, got scalar.")
            return x_arr.reshape(1, 1)
        if x_arr.ndim == 1:
            if n_feat > 1:
                if len(x_arr) != n_feat:
                    raise ValueError(
                        f"Expected 2D array with {n_feat} features (or 1D of length {n_feat}), got 1D of length {len(x_arr)}."
                    )
                return x_arr.reshape(1, -1)
            return x_arr.reshape(-1, 1)
        if x_arr.shape[1] < n_feat:
            raise ValueError(
                f"Expected at least {n_feat} features, got {x_arr.shape[1]}."
            )
        return x_arr

    def _parse_search_terms(
        self,
        search_terms: Any,
        type_map: dict[str, Any],
        default_indices: list[int],
    ) -> list[int]:
        """Resolve search_terms spec (None, 'all', type name, or index list) into ordered term indices."""
        if search_terms is None:
            return list(default_indices)
        items = [search_terms] if isinstance(search_terms, (int, str)) else list(search_terms)
        allowed = set()
        for item in items:
            if isinstance(item, int) and not isinstance(item, bool):
                if item < 0 or item >= len(self._terms):
                    raise IndexError(
                        f"Term index {item} out of range (0..{len(self._terms) - 1})."
                    )
                allowed.add(item)
            elif isinstance(item, str):
                key = item.lower()
                if key == "all":
                    allowed.update(range(len(self._terms)))
                elif key in type_map:
                    pred = type_map[key]
                    allowed.update(
                        i for i, t in enumerate(self._terms)
                        if (isinstance(t, pred) if isinstance(pred, type) else pred(t))
                    )
                else:
                    raise ValueError(
                        f"Unknown term type '{item}'. Expected {', '.join(type_map)}, or all."
                    )
            else:
                raise TypeError(
                    f"Invalid search_terms element: {item!r}. Expected int or str."
                )
        return [i for i in range(len(self._terms)) if i in allowed]

    def __copy__(self):
        # Models hold mutable per-term compile state; a shallow copy would let a
        # refit corrupt the original's basis metadata while keeping old coefs.
        return copy.deepcopy(self)

    _FIT_STATE_ATTRS: tuple[str, ...] = (
        "_base_terms",
        "_terms",
        "_table_categorical_cols",
        "_coef_slices",
        "coef_",
        "statistics_",
        "_design_matrix_",
        "n_features_in_",
        "feature_names_in_",
        "edge_knots_",
        "knots_",
        "_training_weights",
        "_training_binom_trials",
        "_training_y",
        "_training_x",
        "_training_fitted",
        "_training_explicit_offset",
    )

    def _snapshot_fit_state(self) -> dict[str, Any]:
        present = [name for name in self._FIT_STATE_ATTRS if hasattr(self, name)]
        return {
            "_present": present,
            **{name: copy.deepcopy(getattr(self, name)) for name in present},
        }

    def _training_eta(
        self, X: np.ndarray | None = None, mu: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute training linear predictor using the stored training matrix."""
        if self._training_x is not None:
            X_mat = (
                self._build_training_model_matrix()
                if X is None
                else np.asarray(X, dtype=float)
            )
            coef, _ = self._fitted_state()
            off = self._evaluate_offset(
                self._training_x, self._training_explicit_offset
            )
            return np.asarray(X_mat @ coef + off, dtype=float)
        family = getattr(self, "_fam", None)
        mu_arr = self.fitted() if mu is None else mu
        if family is not None and not family.is_gaussian_identity:
            return np.asarray(family.link.link(family.clip_mu(mu_arr)), dtype=float)
        return np.asarray(mu_arr, dtype=float)

    def _restore_fit_state(self, state: dict[str, Any]) -> None:
        present = set(state["_present"])
        for name in self._FIT_STATE_ATTRS:
            prop = getattr(type(self), name, None)
            if isinstance(prop, property) and prop.fset is None:
                continue
            if name in present:
                setattr(self, name, state[name])
            elif hasattr(self, name):
                delattr(self, name)

    def _clear_fit_state(self) -> None:
        """Reset all fitted outputs and cached training arrays to unfitted state."""
        self._init_fit_state()
        if hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        for name in ("edge_knots_", "knots_"):
            prop = getattr(type(self), name, None)
            if isinstance(prop, property) and prop.fset is None:
                continue
            if hasattr(self, name):
                setattr(self, name, None)

    def _used_feature_indices(self) -> list[int]:
        """Return sorted unique column indices referenced by model terms and offsets."""
        used = set()
        for term in getattr(self, "_terms", None) or []:
            feats = list(
                getattr(term, "features", None)
                or [getattr(term, "feature", 0)]
            )
            by = getattr(term, "by", None)
            if by is not None:
                feats.append(by)
            for f in feats:
                used.add(int(f))
        for f in getattr(self, "_offset_features", None) or []:
            used.add(int(f))
        return sorted(used)

    def _required_feature_count(self) -> int:
        """Return the number of leading columns required by all model terms."""
        used = self._used_feature_indices()
        return max(used) + 1 if used else 0

    def _validate_feature_indices(self, n_cols: int) -> None:
        """Raise a clear ValueError when any term feature index exceeds n_cols."""
        for j, term in enumerate(getattr(self, "_terms", None) or []):
            feats = list(
                getattr(term, "features", None)
                or [getattr(term, "feature", 0)]
            )
            by = getattr(term, "by", None)
            if by is not None:
                feats.append(by)
            for f in feats:
                if int(f) < 0 or int(f) >= n_cols:
                    raise ValueError(
                        f"Feature index {int(f)} in term {j} "
                        f"({self._term_label(term)}) is out of range for "
                        f"input with {n_cols} column(s)."
                    )
        for f in getattr(self, "_offset_features", None) or []:
            if int(f) < 0 or int(f) >= n_cols:
                raise ValueError(
                    f"Feature index {int(f)} in offset({int(f)}) is out of "
                    f"range for input with {n_cols} column(s)."
                )

    def _resolve_weights_and_offset(
        self,
        n: int,
        weights: ArrayLike | None,
        offset: ArrayLike | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Validate supplied weights/offset or fall back to matching stored training arrays."""
        if weights is not None:
            w_arr = _validate_weights(weights, n)
        else:
            stored = getattr(self, "_training_weights", None)
            w_arr = (
                np.asarray(stored, dtype=float)
                if stored is not None and len(stored) == n
                else None
            )
        off_arr: np.ndarray | None
        if offset is not None:
            off_arr = self._validate_explicit_offset(offset, n)
        else:
            stored_off = getattr(self, "_training_explicit_offset", None)
            off_arr = (
                np.asarray(stored_off, dtype=float)
                if stored_off is not None and len(stored_off) == n
                else None
            )
        return w_arr, off_arr

    @staticmethod
    def _validate_explicit_offset(
        offset: ArrayLike, n: int, *, allow_nan: bool = False
    ) -> np.ndarray:
        """Validate an explicit additive offset vector."""
        if np.iscomplexobj(offset):
            raise ValueError("offset must be real-valued, not complex.")
        try:
            off_raw = np.asarray(offset, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("offset must be real-valued numeric data.") from exc
        if off_raw.ndim > 2 or (off_raw.ndim == 2 and off_raw.shape[1] != 1):
            raise ValueError(
                f"offset must be 1D (or column vector of shape (n, 1)), got shape {off_raw.shape}."
            )
        off = off_raw.ravel()
        if len(off) != n:
            raise ValueError(
                f"offset length ({len(off)}) must match n_samples ({n})."
            )
        if not allow_nan and not np.all(np.isfinite(off)):
            raise ValueError("offset must be finite.")
        return off

    def _evaluate_offset(
        self,
        x: np.ndarray,
        offset: ArrayLike | None = None,
        *,
        allow_nan: bool = False,
    ) -> np.ndarray:
        """Evaluate formula offset column(s) plus an optional explicit offset."""
        n = len(x)
        total = np.zeros(n, dtype=float)
        for f in getattr(self, "_offset_features", None) or []:
            try:
                col = np.asarray(x[:, int(f)], dtype=float).ravel()
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"offset() feature {int(f)} must be numeric."
                ) from exc
            if not allow_nan and not np.all(np.isfinite(col)):
                raise ValueError("offset() column contains NaN or infinity.")
            total = total + col
        if offset is not None:
            total = total + self._validate_explicit_offset(
                offset, n, allow_nan=allow_nan
            )
        return total

    def _compile(self, x: np.ndarray) -> None:
        n_cols = x.shape[1] if x.ndim > 1 else 1
        self._validate_feature_indices(n_cols)
        self.n_features_in_ = n_cols
        for term in self._terms:
            term.compile(x)

    def _compute_coef_slices(self) -> None:
        slices = []
        offset = 0
        for t in self._terms:
            slices.append((offset, offset + t.n_coefs))
            offset += t.n_coefs
        self._coef_slices = slices

    @staticmethod
    def _hstack_terms(
        terms: list[Any], x: np.ndarray, fit_intercept: bool
    ) -> np.ndarray:
        blocks = [t.build_columns(x) for t in terms]
        if fit_intercept:
            blocks.append(np.ones((len(x), 1), dtype=float))
        if not blocks:
            return np.zeros((len(x), 0), dtype=float)
        return np.hstack(blocks).astype(float)

    def _build_model_matrix(self, x: np.ndarray) -> np.ndarray:
        return self._hstack_terms(self._terms, x, self.fit_intercept)

    def _term_label(self, term: Any) -> str:
        tname = term.__class__.__name__
        if "FactorTerm" in tname:
            return f"f({self._col_name(term.feature)})"
        if "LinearTerm" in tname:
            return f"l({self._col_name(term.feature)})"
        if getattr(term, "bs", None) == "fs":
            feats = getattr(term, "features", [term.feature])
            return f"s({','.join(self._col_name(f) for f in feats)})"
        by = getattr(term, "by", None)
        if by is not None and getattr(term, "_by_is_factor", False):
            lvl = getattr(term, "by_level", "")
            lvl_str = (
                f"{lvl:g}"
                if isinstance(lvl, (int, float, np.number))
                and not isinstance(lvl, (bool, np.bool_))
                else str(lvl)
            )
            suffix = f":{self._col_name(by)}{lvl_str}"
            if "SplineTerm" in tname:
                feats = getattr(term, "features", None) or [term.feature]
                return f"s({','.join(self._col_name(f) for f in feats)}){suffix}"
            kind = getattr(term, "kind", "te")
            feats = getattr(term, "features", [])
            return f"{kind}({','.join(self._col_name(f) for f in feats)}){suffix}"
        by_str = f",by={self._col_name(by)}" if by is not None else ""
        if "SplineTerm" in tname:
            feats = getattr(term, "features", None) or [term.feature]
            return f"s({','.join(self._col_name(f) for f in feats)}{by_str})"
        kind = getattr(term, "kind", "te")
        feats = getattr(term, "features", [])
        return f"{kind}({','.join(self._col_name(f) for f in feats)}{by_str})"

    def predict(
        self,
        x: ArrayLike,
        type: str = "response",
        se_fit: bool = False,
        *,
        terms: Any | None = None,
        exclude: Any | None = None,
        unconditional: bool = False,
        se_with_mean: bool = False,
        na_action: str = "pass",
        offset: ArrayLike | None = None,
        iterms_type: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Predict target values or individual additive term contributions for feature data.

        Evaluates the fitted model :math:`\hat{y} = \hat{\beta}_0 + \sum_j \hat{f}_j(x_j)`
        or returns a matrix of separate term evaluations :math:`\hat{f}_j(x_j)`.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Input evaluation points. If 1D, reshaped to `(n_samples, 1)`.
        type : {'response', 'link', 'terms', 'iterms', 'lpmatrix'}, default='response'
            Prediction target:

            - 'response' / 'link' : Overall linear predictor (Gaussian identity
              link, so both are identical), including any supplied ``offset``.
            - 'terms' / 'iterms' : Per-term contributions ordered like R mgcv:
              parametric terms first (formula order), then smooth terms (formula
              order). The returned array carries ``.names``, ``.columns``, and
              ``.constant`` (intercept, or ``None`` without an intercept). For
              ``type='iterms'`` with ``se_fit=True``, smooths with absorbed
              sum-to-zero constraints include the uncertainty of the centering
              mean (matching R ``mgcv::predict.gam``).
            - 'lpmatrix' : Model matrix in ``coef_`` order, carrying ``.names``.
              Note ``coef_`` itself remains in formula-term order with the
              intercept last.
        se_fit : bool, default=False
            Whether to calculate standard error estimates using the selected
            covariance matrix (``Vp`` default, ``Ve`` for Eilers, or stored
            smoothing-corrected ``Vc`` when ``unconditional=True``).
        terms : sequence or str, optional
            Subset of term labels/indices for ``type='terms'``/``'iterms'``.
        exclude : sequence or str, optional
            Term labels/indices whose contributions are excluded.
        unconditional : bool, default=False
            Use stored smoothing-parameter-uncertainty covariance ``Vc`` for
            standard errors when available (Wood free-REML/ML fits); otherwise
            warn and fall back to ``Vp``.
        se_with_mean : bool, default=False
            For ``type='terms'``, include intercept covariance in term SEs.
            Alias ``seWithMean`` is also accepted.
        na_action : {'pass', 'omit', 'exclude'}, default='pass'
            Missing-value handling; ``omit``/``exclude`` drop incomplete rows.
            Alias ``na.action`` is also accepted.
        offset : array_like, optional
            Additive offset added to the response/link linear predictor
            (length ``len(x)``). Formula ``offset(j)`` columns are evaluated
            automatically for response/link predictions; offsets are excluded
            from ``type='terms'``/``'iterms'``/``'lpmatrix'`` like R ``mgcv``.
        iterms_type : {None, 1, 2}, optional
            Controls centering-mean uncertainty for ``type='iterms'`` with
            ``se_fit=True`` (alias ``iterms.type`` is also accepted). ``None``
            or ``1`` includes full ``cmX`` uncertainty; ``2`` zeros out smooth
            columns of ``cmX`` (keeping parametric and intercept means), as in
            R ``mgcv``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_terms)
            Fitted values. If `type='terms'`, returns an array where column `j` corresponds
            to term `j`.
        se : ndarray of shape (n_samples,) or (n_samples, n_terms), optional
            Standard error estimates corresponding to `y_pred`. Only returned if `se_fit=True`.

        Raises
        ------
        RuntimeError
            If the model has not been fitted prior to calling predict.
        ValueError
            If `type` is not `'response'` or `'terms'`.

        See Also
        --------
        partial_dependence : Evaluate contribution of a single term.
        confidence_intervals : Pointwise confidence intervals for the linear predictor.
        prediction_intervals : Pointwise prediction intervals for new observations.

        Notes
        -----
        Standard error calculation uses the fitted parameter covariance matrix:

        .. math::

            \operatorname{SE}(\hat{y}_i) = \sqrt{X_i V_\beta X_i^T}

        where :math:`X_i` is the row of the model matrix for sample :math:`i`.
        :mod:`magli.wood` uses the Bayesian posterior covariance
        :math:`V_p = (X^T W X + S)^{-1} \hat{\sigma}^2` (matching R ``mgcv``),
        whereas :mod:`magli.eilers` uses the frequentist sandwich covariance
        :math:`V_e = (X^T W X + S)^{-1} X^T W X (X^T W X + S)^{-1} \hat{\sigma}^2`
        (matching ``pygam``). For individual terms (``type='terms'``), only the
        sub-block of :math:`V_\beta` corresponding to that term's coefficients is used.

        Examples
        --------
        >>> import numpy as np
        >>> from magli.eilers import LinGAM
        >>> x = np.linspace(0, 1, 50)
        >>> y = 2.0 * x**2 + np.random.default_rng(0).normal(0, 0.05, size=50)
        >>> model = LinGAM(n_splines=6).fit(x, y)
        >>> preds, ses = model.predict(np.array([0.2, 0.8]), se_fit=True)
        >>> preds.shape
        (2,)
        >>> ses.shape
        (2,)
        """
        se_with_mean, na_action, iterms_type = _normalize_predict_kwargs(
            kwargs,
            se_with_mean=se_with_mean,
            na_action=na_action,
            iterms_type=iterms_type,
            caller="predict",
        )
        self._check_fitted()
        x_arr = self._reshape_x(x)
        return self._predict_aligned(
            x_arr,
            type=type,
            se_fit=se_fit,
            terms=terms,
            exclude=exclude,
            unconditional=unconditional,
            se_with_mean=se_with_mean,
            na_action=na_action,
            offset=offset,
            iterms_type=iterms_type,
        )

    def predict_proba(
        self,
        x: ArrayLike,
        *,
        offset: ArrayLike | None = None,
        na_action: str = "pass",
    ) -> np.ndarray:
        """Return ``(n_samples, 2)`` class probabilities ``[1 - p, p]``.

        Supported for ``binomial`` and ``quasibinomial`` models only.
        """
        family = getattr(self, "_fam", None)
        if family is None or not family.supports_2col_binomial:
            fam_name = family.name if family is not None else "gaussian"
            raise ValueError(
                "predict_proba() is only supported for binomial and "
                f"quasibinomial families, got '{fam_name}'."
            )
        p = np.asarray(
            self.predict(
                x,
                type="response",
                se_fit=False,
                offset=offset,
                na_action=na_action,
            ),
            dtype=float,
        )
        return np.column_stack([1.0 - p, p])

    def _predict_aligned(
        self,
        x_arr: np.ndarray,
        type: str = "response",
        se_fit: bool = False,
        *,
        terms: Any | None = None,
        exclude: Any | None = None,
        unconditional: bool = False,
        se_with_mean: bool = False,
        na_action: str = "pass",
        offset: ArrayLike | None = None,
        iterms_type: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        return predict_aligned(
            self,
            x_arr,
            type=type,
            se_fit=se_fit,
            terms=terms,
            exclude=exclude,
            unconditional=unconditional,
            se_with_mean=se_with_mean,
            na_action=na_action,
            offset=offset,
            iterms_type=iterms_type,
        )

    def partial_dependence(
        self, term_idx: int, x: ArrayLike, se_fit: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Evaluate the partial contribution of a single model term.

        Computes the raw term contribution :math:`\hat{f}_j(x_j) = B_j(x_j)
        \hat{\beta}_j` for the specified term index, excluding the intercept
        and other terms. Wood smooths with an absorbed sum-to-zero constraint
        have zero mean over the training rows, but unabsorbed terms (for
        example ``by=`` varying-coefficient smooths, ``bs='re'`` random
        effects, and Eilers terms) are not re-centered here.

        Parameters
        ----------
        term_idx : int
            Zero-based index of the term in the model formula (e.g. 0 for the first term).
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Evaluation data. For single-column terms (``s``, ``f``, ``l``), a
            1D array sweeps that term's feature (pass a 2D row ``[[...]]`` to
            evaluate a single observation). For multi-column terms (``te``,
            ``ti``, or ``by=``), a 1D array of length ``n_features`` is treated
            as a single observation row.
        se_fit : bool, default=False
            Whether to return standard error estimates for the term contribution.

        Returns
        -------
        contrib : ndarray of shape (n_samples,)
            Partial contribution of the specified term across evaluation points.
        se : ndarray of shape (n_samples,), optional
            Standard error of the term contribution. Only returned if `se_fit=True`.

        Raises
        ------
        IndexError
            If `term_idx` is out of bounds for the fitted model.

        See Also
        --------
        predict : Predict overall response or all terms simultaneously.
        plot_decomposition : Visualize all term partial dependencies in subplots.

        Examples
        --------
        >>> import numpy as np
        >>> from magli.eilers import GAMCore
        >>> X = np.column_stack([np.linspace(0, 1, 50), np.linspace(-1, 1, 50)])
        >>> y = np.sin(X[:, 0]) + X[:, 1]
        >>> model = GAMCore("s(0) + l(1)").fit(X, y)
        >>> pdep_s0 = model.partial_dependence(0, X[:3])
        >>> pdep_s0.shape
        (3,)
        """
        return partial_dependence_model(self, term_idx, x, se_fit=se_fit)

    def _partial_dependence_aligned(
        self, term_idx: int, x: ArrayLike, se_fit: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        return partial_dependence_aligned(self, term_idx, x, se_fit=se_fit)

    def confidence_intervals(
        self,
        x: ArrayLike,
        width: float = 0.95,
        offset: ArrayLike | None = None,
    ) -> np.ndarray:
        r"""Compute pointwise confidence intervals for the true mean function :math:`E[y|x]`.

        Calculates upper and lower confidence bounds reflecting epistemic parameter
        uncertainty in the estimated spline coefficients.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Evaluation points.
        width : float, default=0.95
            Nominal coverage probability of the interval (e.g. 0.95 for a 95% interval).
            Must be strictly between 0 and 1.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Two-column array where column 0 contains the lower bound and column 1
            contains the upper bound: `[lower_bound, upper_bound]`.

        See Also
        --------
        prediction_intervals : Prediction intervals incorporating residual noise :math:`\sigma^2`.
        predict : Point predictions without uncertainty bounds.

        Notes
        -----
        The confidence interval is given by:

        .. math::

            \hat{y}(x) \pm z_{1-\alpha/2} \sqrt{X(x) V_\beta X(x)^T}

        where :math:`V_\beta` is the fitted parameter covariance matrix (Bayesian
        :math:`V_p = (X^T W X + S)^{-1} \hat{\sigma}^2` in :mod:`magli.wood`, or
        frequentist sandwich :math:`V_e = (X^T W X + S)^{-1} X^T W X (X^T W X + S)^{-1} \hat{\sigma}^2`
        in :mod:`magli.eilers`) and :math:`z_{1-\alpha/2}` is the normal quantile
        (in :mod:`magli.wood`) or Student's :math:`t` quantile (in :mod:`magli.eilers`).

        Examples
        --------
        >>> import numpy as np
        >>> from magli.eilers import LinGAM
        >>> x = np.linspace(0, 1, 40)
        >>> y = np.exp(x) + np.random.default_rng(1).normal(0, 0.05, size=40)
        >>> model = LinGAM(n_splines=6).fit(x, y)
        >>> ci = model.confidence_intervals(np.array([0.5]), width=0.95)
        >>> ci.shape
        (1, 2)
        >>> bool(ci[0, 0] < ci[0, 1])
        True
        """
        return compute_intervals(self, x, width, False, offset=offset)

    def prediction_intervals(
        self,
        x: ArrayLike,
        width: float = 0.95,
        offset: ArrayLike | None = None,
    ) -> np.ndarray:
        r"""Compute pointwise prediction intervals for future observable responses :math:`y_{\text{new}}`.

        Unlike confidence intervals which quantify uncertainty in the expected mean :math:`E[y|x]`,
        prediction intervals also account for aleatoric observation noise :math:`\epsilon \sim \mathcal{N}(0, \sigma^2)`.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Evaluation points.
        width : float, default=0.95
            Nominal coverage probability of the interval (e.g. 0.95 for a 95% interval).

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Two-column array where column 0 is the lower prediction limit and column 1
            is the upper prediction limit.

        See Also
        --------
        confidence_intervals : Confidence intervals for the mean response.

        Notes
        -----
        The total variance for a new observation combines parameter variance and residual variance:

        .. math::

            \operatorname{Var}(y_{\text{new}} | x) = X(x) V_\beta X(x)^T + \hat{\sigma}^2

        The prediction interval is:

        .. math::

            \hat{y}(x) \pm t_{n - \text{edf}, 1-\alpha/2} \sqrt{\operatorname{Var}(y_{\text{new}} | x)}

        Examples
        --------
        >>> import numpy as np
        >>> from magli.eilers import LinGAM
        >>> x = np.linspace(0, 1, 40)
        >>> y = np.sin(x) + np.random.default_rng(2).normal(0, 0.1, size=40)
        >>> model = LinGAM(n_splines=6).fit(x, y)
        >>> pi = model.prediction_intervals(np.array([0.5]), width=0.95)
        >>> ci = model.confidence_intervals(np.array([0.5]), width=0.95)
        >>> bool((pi[0, 1] - pi[0, 0]) > (ci[0, 1] - ci[0, 0]))
        True
        """
        return compute_intervals(self, x, width, True, offset=offset)

    def posterior_samples(
        self,
        x: ArrayLike,
        n_draws: int = 1000,
        *,
        type: str = "response",
        unconditional: bool = False,
        freq: bool = False,
        offset: ArrayLike | None = None,
        na_action: str = "pass",
        seed: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Draw ``(n_draws, n_samples)`` posterior samples of the mean or linear predictor.

        Samples coefficient perturbations from :math:`\mathcal{N}(0, V_\beta)` via
        symmetric eigendecomposition with negative eigenvalues clamped to ``0.0``.
        """
        return posterior_samples_model(
            self,
            x,
            n_draws=n_draws,
            type=type,
            unconditional=unconditional,
            freq=freq,
            offset=offset,
            na_action=na_action,
            seed=seed,
        )

    def simultaneous_intervals(
        self,
        x: ArrayLike,
        width: float = 0.95,
        *,
        n_draws: int = 1000,
        type: str = "response",
        unconditional: bool = False,
        freq: bool = False,
        offset: ArrayLike | None = None,
        na_action: str = "pass",
        seed: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Compute Wood (2017) max-:math:`t` simultaneous confidence bands.

        Returns an array of shape ``(n_samples, 2)`` with ordered ``[lo, hi]`` bounds.
        """
        return simultaneous_intervals_model(
            self,
            x,
            width=width,
            n_draws=n_draws,
            type=type,
            unconditional=unconditional,
            freq=freq,
            offset=offset,
            na_action=na_action,
            seed=seed,
        )

    def simulate(
        self,
        x: ArrayLike,
        n_draws: int = 1000,
        *,
        unconditional: bool = False,
        freq: bool = False,
        offset: ArrayLike | None = None,
        trials: int | ArrayLike | None = None,
        na_action: str = "pass",
        seed: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        """Draw ``(n_draws, n_samples)`` response-level posterior predictive samples."""
        return simulate_model(
            self,
            x,
            n_draws=n_draws,
            unconditional=unconditional,
            freq=freq,
            offset=offset,
            trials=trials,
            na_action=na_action,
            seed=seed,
        )

    def loglikelihood(self) -> float:
        r"""Compute the Gaussian log-likelihood of the fitted model.

        Evaluates the log-likelihood function under Gaussian errors:

        .. math::

            \ell(\beta, \sigma^2) = -\frac{n}{2}\ln(2\pi\sigma^2) - \frac{\text{RSS}}{2\sigma^2} + \frac{1}{2}\sum_i \ln w_i

        where :math:`\text{RSS} = \sum_i w_i (y_i - \hat{y}_i)^2` is the weighted residual
        sum of squares and :math:`\sigma^2` is the estimated scale parameter.

        Returns
        -------
        loglik : float
            Gaussian log-likelihood value.

        See Also
        --------
        aic : Akaike Information Criterion.
        bic : Bayesian Information Criterion.
        """
        _, st = self._fitted_state()
        family = getattr(self, "_fam", None)
        if family is not None and not family.is_gaussian_identity:
            if self._training_y is None or self._training_fitted is None:
                raise RuntimeError("Training data are not available for loglikelihood.")
            y = np.asarray(self._training_y, dtype=float)
            mu = np.asarray(self._training_fitted, dtype=float)
            w = (
                np.ones_like(y)
                if self._training_weights is None
                else np.asarray(self._training_weights, dtype=float)
            )
            scale_estimated = bool(st.get("scale_estimated", True))
            trials = getattr(self, "_training_binom_trials", None)
            if family.name in ("gamma", "inverse_gaussian"):
                if not scale_estimated:
                    disp_arg: float | None = float(st["scale"])
                else:
                    reml_s = st.get("reml_scale")
                    disp_raw = (
                        float(reml_s)
                        if (reml_s is not None and np.isfinite(reml_s))
                        else self._scale_variance()
                    )
                    disp_arg = disp_raw if np.isfinite(disp_raw) else None
                return float(
                    family.loglik(
                        y, mu, w, scale=disp_arg, trials=trials, scale_known=not scale_estimated
                    )
                )
            scale_arg = None if scale_estimated else float(st["scale"])
            return float(family.loglik(y, mu, w, scale=scale_arg, trials=trials))
        n = self.nobs()
        rss = st["rss"]
        s = st["scale"]
        log_w = st.get("log_weights_sum", 0.0)
        if not st.get("scale_estimated", True):
            # mgcv known-scale Gaussian logLik/AIC uses dev1 = scale * sum(w)
            # (constant in residuals) rather than the residual deviance.
            w = (
                np.ones(int(st["n_samples"]), dtype=float)
                if self._training_weights is None
                else np.asarray(self._training_weights, dtype=float)
            )
            sumw = float(np.sum(w))
            n_rows = float(n)
            scale_val = max(float(s), np.finfo(float).tiny)
            return float(
                -0.5 * n_rows * (np.log(2.0 * np.pi * scale_val * sumw / n_rows) + 1.0)
                - 1.0
                + 0.5 * log_w
            )
        if self._scale_is_var:
            s2 = rss / n
            if st.get("zero_scale", False):
                s2 = max(
                    s2,
                    float(
                        st.get("zero_scale_floor", 100.0 * np.finfo(float).eps**2)
                    ),
                )
        else:
            s2 = s**2 if np.isfinite(s) else rss / n
        s2 = max(s2, np.finfo(float).tiny)
        return float(
            -0.5 * n * np.log(2.0 * np.pi * s2) - 0.5 * rss / s2 + 0.5 * log_w
        )

    def _ll_df(self) -> float:
        """Degrees of freedom for AIC/BIC; mgcv uses edf2 when available and adds 1 only for estimated scale."""
        coef, st = self._fitted_state()
        scale_estimated = st.get("scale_estimated", True)
        df = float(st.get("edof_aic", st["edof"])) + (1.0 if scale_estimated else 0.0)
        return float(min(df, len(coef) + 1)) if self._scale_is_var else df

    def aic(self) -> float:
        r"""Compute the Akaike Information Criterion (AIC).

        Calculates:

        .. math::

            \text{AIC} = -2\ell + 2 \cdot \text{EDF}

        where :math:`\ell` is the log-likelihood and :math:`\text{EDF}` includes the
        degrees of freedom of the fitted model (accounting for smoothing parameter
        uncertainty via ``edf2`` when available, matching R's ``mgcv``).

        Returns
        -------
        aic_score : float
            AIC score (lower values indicate a preferred model).
        """
        self._check_fitted()
        return float(-2.0 * self.loglikelihood() + 2.0 * self._ll_df())

    def bic(self) -> float:
        r"""Compute the Bayesian Information Criterion (BIC).

        Calculates:

        .. math::

            \text{BIC} = -2\ell + \ln(n) \cdot \text{EDF}

        penalizing model complexity more heavily than AIC for sample sizes :math:`n > 7`.

        Returns
        -------
        bic_score : float
            BIC score (lower values indicate a preferred model).
        """
        self._check_fitted()
        n = self.nobs()
        return float(-2.0 * self.loglikelihood() + np.log(n) * self._ll_df())

    def deviance_explained(self) -> float:
        r"""Compute the fraction of null deviance explained (pseudo :math:`R^2`).

        Calculates:

        .. math::

            R^2_{\text{dev}} = 1 - \frac{\text{Deviance}_{\text{model}}}{\text{Deviance}_{\text{null}}}

        Returns
        -------
        r2 : float
            Proportion of null deviance explained, ``1 - deviance / null_deviance``.
            May be negative for poor or no-intercept fits and is ``NaN`` when the
            active response has zero variance (constant response).
        """
        _, st = self._fitted_state()
        return float(st["deviance_explained"])

    def summary_dict(
        self, freq: bool = False, dispersion: float | None = None
    ) -> dict[str, Any]:
        """Return structured mgcv-like summary tables and metadata."""
        return _build_summary_dict_fn(self, freq=freq, dispersion=dispersion)

    def summary_tables(
        self, freq: bool = False, dispersion: float | None = None
    ) -> dict[str, Any]:
        """Alias for :meth:`summary_dict`."""
        return self.summary_dict(freq=freq, dispersion=dispersion)

    def summary(
        self,
        freq: bool = False,
        dispersion: float | None = None,
        structured: bool = False,
    ) -> str | dict[str, Any]:
        r"""Generate a formatted regression table summarizing terms, significance, and fit criteria.

        Outputs parametric coefficient estimates (intercept, linear/factor terms)
        with standard errors, test statistics, and p-values, followed by smooth
        terms with effective degrees of freedom (EDF), reference df, test
        statistics, and approximate p-values matching R's ``summary.gam``.
        Supports mgcv-style ``freq`` (use frequentist ``Ve`` covariance) and
        ``dispersion`` (known dispersion chi-square/z inference) options.
        Returns a structured dict when ``structured=True`` (or via
        :meth:`summary_dict`); otherwise returns the rendered string.

        Returns
        -------
        summary_str : str or dict
            Multi-line formatted summary table string, or structured tables.
        """
        data = self.summary_dict(freq=freq, dispersion=dispersion)
        return data if structured else data["summary"]

    def _diagnostics_title(self) -> str:
        return f"{type(self).__name__} Diagnostics: {self.formula}"

    def _overall_plot_title(self) -> str:
        _, s = self._fitted_state()
        if self._scale_is_var:
            return f"GAM Fit (Score={s['score']:.3f}, EDF={s['edof']:.1f}, n={s['n_samples']})"
        constrained = [
            f"s({self._col_name(t.feature)})={t.constraint}"
            for t in self._terms
            if getattr(t, "constraint", None)
        ]
        c_info = f"  constraints: {', '.join(constrained)}" if constrained else ""
        crit_lbl = "UBRE" if "UBRE" in s else "GCV"
        return f"GAM Fit  ({crit_lbl}={s[crit_lbl]:.3f}, EDF={s['edof']:.1f}, n={s['n_samples']}){c_info}"

    def plot_diagnostics(
        self,
        x: ArrayLike,
        y: ArrayLike,
        figsize: tuple[int, int] | None = None,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> tuple[Any, np.ndarray]:
        r"""Generate a four-panel diagnostic plot for model validation and residual inspection.

        Creates four diagnostic subplots in ``mgcv::gam.check`` order:
        1. Normal Q-Q plot of residuals.
        2. Residuals vs. linear predictor.
        3. Histogram of residuals.
        4. Response vs. fitted values with a 1:1 reference line and :math:`R^2`.

        Residuals are weighted deviance residuals ``sqrt(w) * (y - mu)`` using
        ``weights`` or stored training weights when lengths match (matching
        :meth:`check`).

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Feature data corresponding to observations `y`.
        y : array_like of shape (n_samples,)
            True observed target values.
        figsize : tuple of (int, int), optional
            Figure dimension `(width, height)` in inches. Default is `(10, 9)`.
        weights : array_like of shape (n_samples,), optional
            Observation weights for residual diagnostics. Defaults to stored
            training weights when their length matches ``y``.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The generated figure object.
        axes : ndarray of matplotlib.axes.Axes of shape (4,)
            Flat array containing the 4 subplot axis objects.

        See Also
        --------
        plot_decomposition : Visualize individual additive term contributions.
        """
        return _plot_diagnostics_fn(
            self, x, y, figsize=figsize, weights=weights, offset=offset
        )

    def check(
        self,
        x: ArrayLike,
        y: ArrayLike,
        subsample: int = 5000,
        n_rep: int = 400,
        seed: int | None = None,
        plot: bool = False,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
    ) -> dict[str, Any]:
        """Run mgcv-style basis dimension checks using weighted residuals.

        If ``weights`` is omitted, stored training weights are used when their
        length matches ``y``; weighted residuals are ``sqrt(w) * (y - mu)``.
        """
        return check_basis_dim(
            self,
            x,
            y,
            subsample=subsample,
            n_rep=n_rep,
            seed=seed,
            plot=plot,
            weights=weights,
            offset=offset,
        )

    def anova(
        self,
        *others: _GAMBase,
        test: str | None = None,
        dispersion: float | None = None,
        freq: bool = False,
    ) -> dict[str, Any]:
        """Compare nested Gaussian GAM fits (F or chi-square) or return structured single-model tables."""
        return compare_anova(
            self, *others, test=test, dispersion=dispersion, freq=freq
        )


def _init_fixed_family_lingam(
    cls_name: str,
    expected_family: str,
    accepted: tuple[str, ...],
    family_pos: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Validate and inject a fixed family for univariate LinGAM subclasses."""
    if len(args) > family_pos:
        if "family" in kwargs:
            raise TypeError(
                f"{cls_name}.__init__() got multiple values for argument 'family'"
            )
        if args[family_pos] not in accepted:
            raise ValueError(f"{cls_name} requires family='{expected_family}'")
        return args, kwargs
    if "family" in kwargs and kwargs["family"] not in accepted:
        raise ValueError(f"{cls_name} requires family='{expected_family}'")
    return args, {**kwargs, "family": expected_family}


class _UnivariateGuardMixin:
    """Reject multi-column inputs on univariate LinGAM prediction/simulation methods."""

    def predict(
        self,
        x: ArrayLike,
        type: str = "response",
        se_fit: bool = False,
        **kwargs: Any,
    ) -> Any:
        _check_univariate_x(x)
        return super().predict(x, type=type, se_fit=se_fit, **kwargs)  # type: ignore[misc]

    def predict_proba(
        self,
        x: ArrayLike,
        *,
        offset: ArrayLike | None = None,
        na_action: str = "pass",
    ) -> np.ndarray:
        _check_univariate_x(x)
        return super().predict_proba(x, offset=offset, na_action=na_action)  # type: ignore[misc]

    def posterior_samples(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().posterior_samples(x, *args, **kwargs)  # type: ignore[misc]

    def simultaneous_intervals(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().simultaneous_intervals(x, *args, **kwargs)  # type: ignore[misc]

    def simulate(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().simulate(x, *args, **kwargs)  # type: ignore[misc]

    def partial_dependence(
        self, term_idx: int, x: ArrayLike, se_fit: bool = False
    ) -> Any:
        _check_univariate_x(x)
        return super().partial_dependence(term_idx, x, se_fit=se_fit)  # type: ignore[misc]

    def check(self, x: ArrayLike, *args: Any, **kwargs: Any) -> Any:
        _check_univariate_x(x)
        return super().check(x, *args, **kwargs)  # type: ignore[misc]

    def plot_diagnostics(self, x: ArrayLike, *args: Any, **kwargs: Any) -> Any:
        _check_univariate_x(x)
        return super().plot_diagnostics(x, *args, **kwargs)  # type: ignore[misc]
