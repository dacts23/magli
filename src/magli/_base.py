"""Shared base class, plotting, and tensor helpers for GAM backends."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, stats
from ._diagnostics import check_basis_dim, compare_anova
from ._plotting import plot_diagnostics as _plot_diagnostics_fn


def _pop_alias(kw: Dict[str, Any], primary: str, alias: str, default: Any = None) -> Any:
    """Pop either primary or alias from kw, raising ValueError if both are present."""
    if primary in kw and alias in kw:
        raise ValueError(f"Specify only one of '{primary}' or '{alias}', not both.")
    return kw.pop(primary) if primary in kw else kw.pop(alias, default)


def _resolve_lingam_params(
    n_splines: Optional[int],
    k: Optional[int],
    lam: Optional[float],
    sp: Optional[float],
    spline_order: int,
    *,
    default_lam: Optional[float],
) -> Tuple[int, Optional[float], int]:
    """Validate alias pairs (n_splines/k, lam/sp) and spline_order for LinGAM."""
    if n_splines is not None and k is not None:
        raise ValueError("Specify only one of 'n_splines' or 'k', not both.")
    if lam is not None and sp is not None:
        raise ValueError("Specify only one of 'lam' or 'sp', not both.")
    n_splines_val = _require_int(
        k if k is not None else (10 if n_splines is None else n_splines),
        "n_splines",
    )
    lam_arg = sp if sp is not None else (default_lam if lam is None else lam)
    lam_val = _require_nonneg_float(lam_arg, "lam' / 'sp") if lam_arg is not None else None
    return n_splines_val, lam_val, _require_int(spline_order, "spline_order")


def _active_x(x: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """Return rows of x with positive observation weights."""
    return x[weights > 0] if (weights is not None and np.any(weights == 0)) else x


def _missing_mask(values: np.ndarray) -> np.ndarray:
    """Boolean mask for None/NaN/inf values in numeric or object arrays."""
    arr = np.asarray(values)
    if arr.dtype.kind in ("f", "c"):
        return ~np.isfinite(arr)
    return np.array(
        [
            v is None
            or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
            for v in arr
        ],
        dtype=bool,
    )


def _require_int(val: Any, name: str) -> int:
    """Validate and coerce an integer parameter, rejecting bools and floats."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}.")
    return int(val)


def _require_nonneg_float(val: Any, name: str = "lam") -> float:
    """Validate and coerce a finite non-negative float parameter, rejecting bools."""
    if isinstance(val, (bool, complex, np.complexfloating)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"Smoothing parameter '{name}' must be finite and non-negative.")
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"Smoothing parameter '{name}' must be finite and non-negative.")
    return f


def _expand_per_axis(
    val: Any,
    d: int,
    name: str,
    coerce: Any = None,
    *,
    seq_types: Tuple[type, ...] = (list, tuple, np.ndarray),
) -> List[Any]:
    """Expand a scalar or length-d sequence parameter into a per-axis list."""
    if isinstance(val, seq_types) and not (isinstance(val, np.ndarray) and val.ndim == 0):
        if len(val) != d:
            raise ValueError(
                f"{name} length ({len(val)}) must match number of features ({d})."
            )
        return [coerce(v) for v in val] if coerce is not None else list(val)
    item = coerce(val) if coerce is not None else val
    return [item] * d


def _iter_1d(val: Any) -> List[Any]:
    """Return a 1D Python list preserving raw list/tuple elements before NumPy upcasting."""
    return list(val) if isinstance(val, (list, tuple)) else list(np.atleast_1d(val))


def _check_univariate_x(x: ArrayLike) -> None:
    """Reject multi-column 2D inputs passed to single-term LinGAM models."""
    x_arr = np.asarray(x)
    if x_arr.ndim == 2 and x_arr.shape[1] != 1:
        raise ValueError(
            f"LinGAM expects 1D or single-column (n, 1) input, got shape {x_arr.shape}. "
            "Use GAMCore for multi-feature models."
        )


def _validate_weights(
    weights: Optional[ArrayLike], n: int
) -> Optional[np.ndarray]:
    """Validate and return 1D observation weights array, or None."""
    if weights is None:
        return None
    if np.iscomplexobj(weights):
        raise ValueError("weights must be real-valued, not complex.")
    try:
        w_raw = np.asarray(weights, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be real-valued numeric data.") from exc
    if w_raw.ndim > 2 or (w_raw.ndim == 2 and w_raw.shape[1] != 1):
        raise ValueError(
            f"weights must be 1D (or column vector of shape (n, 1)), got shape {w_raw.shape}."
        )
    w = w_raw.ravel()
    if len(w) != n:
        raise ValueError(
            f"weights length ({len(w)}) must match n_samples ({n})."
        )
    if not np.all(np.isfinite(w)) or np.any(w < 0) or np.all(w == 0):
        raise ValueError(
            "weights must be finite, non-negative, and not all zero."
        )
    return w


def _validate_y(y: ArrayLike) -> np.ndarray:
    """Validate and return 1D finite real response array."""
    if np.iscomplexobj(y):
        raise ValueError("Input data must be real-valued, not complex.")
    try:
        y_raw = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input data must be real-valued numeric data.") from exc
    if y_raw.ndim > 2 or (y_raw.ndim == 2 and y_raw.shape[1] != 1):
        raise ValueError(
            f"y must be 1D (or column vector of shape (n, 1)), got shape {y_raw.shape}."
        )
    y_arr = y_raw.ravel()
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Input data contains NaN or infinity.")
    return y_arr


def _validate_xyw(
    x: ArrayLike, y: ArrayLike, weights: Optional[ArrayLike] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Validate x, y, and optional weights; preserve non-float (string factor) columns in x."""
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    elif x_arr.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got {x_arr.ndim}D.")
    if x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError("Input x must be non-empty.")
    if x_arr.dtype.kind in ("i", "u"):
        pass
    elif x_arr.dtype.kind == "c":
        raise ValueError("Input data must be real-valued, not complex.")
    elif x_arr.dtype.kind == "f":
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("Input data contains NaN or infinity.")
    else:
        for col_idx in range(x_arr.shape[1]):
            col = x_arr[:, col_idx]
            try:
                col_float = np.asarray(col, dtype=float)
            except (ValueError, TypeError):
                if any(isinstance(v, (complex, np.complexfloating)) for v in col):
                    raise ValueError("Input data must be real-valued, not complex.")
                if any(
                    v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
                    for v in col
                ):
                    raise ValueError("Input data contains None, NaN, or infinity.")
                continue
            if not np.all(np.isfinite(col_float)):
                raise ValueError("Input data contains NaN or infinity.")
    y_arr = _validate_y(y)
    if len(x_arr) != len(y_arr):
        raise ValueError(
            f"x length ({len(x_arr)}) must match y length ({len(y_arr)})."
        )
    w_arr = _validate_weights(weights, len(y_arr))
    return x_arr, y_arr, w_arr


def _khatri_rao(marginals: List[np.ndarray]) -> np.ndarray:
    """Row-wise Kronecker (Khatri-Rao) product of marginal basis matrices."""
    n = marginals[0].shape[0]
    result = marginals[0]
    for B_next in marginals[1:]:
        result = (result[:, :, None] * B_next[:, None, :]).reshape(n, -1)
    return result


def _kron_blocks(matrices: List[np.ndarray]) -> List[np.ndarray]:
    """Lift each marginal matrix M_i into the tensor space I_pre kron M_i kron I_post."""
    sizes = [m.shape[0] for m in matrices]
    blocks = []
    for i, M_i in enumerate(matrices):
        I_pre = np.eye(int(np.prod(sizes[:i])))
        I_post = np.eye(int(np.prod(sizes[i + 1 :])))
        blocks.append(np.kron(np.kron(I_pre, M_i), I_post))
    return blocks


def _kron_sum(penalties: List[np.ndarray]) -> np.ndarray:
    """Kronecker sum: sum_i I_0 kron ... kron P_i kron ... kron I_{d-1}."""
    total = int(np.prod([p.shape[0] for p in penalties]))
    return sum(_kron_blocks(penalties), np.zeros((total, total)))


def _qr_compress(
    X_w: np.ndarray, y_w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compress weighted (X_w, y_w) to (R, Q^T y_w, orthogonal residual SS)."""
    n, p = X_w.shape
    if n > p:
        R_aug = linalg.qr(np.column_stack([X_w, y_w]), mode="r", check_finite=False)[0]
        return R_aug[:p, :p], R_aug[:p, p], float(R_aug[p, p] ** 2)
    Q, R = np.linalg.qr(X_w)
    qty = Q.T @ y_w
    r_orth = y_w - Q @ qty
    return R, qty, float(np.dot(r_orth, r_orth))


def _fit_summary_stats(
    y: np.ndarray,
    y_hat: np.ndarray,
    weights: Optional[np.ndarray],
    rss: float,
    edf: float,
    *,
    n_total: Optional[int] = None,
) -> Tuple[float, float, float, float, int]:
    """Compute null deviance, deviance explained, adjusted R^2, log-weight sum, and n."""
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
    else:
        n_obs = len(y)
        y0_w = y - float(np.mean(y))
        null_deviance = float(np.sum(y0_w**2))
        log_w_sum = 0.0
        res_w = y - y_hat

    n_count = n_total if n_total is not None else n_obs
    dev_explained = (
        float(1.0 - rss / null_deviance)
        if null_deviance > 0.0
        else float("nan")
    )
    var_y0 = float(np.var(y0_w))
    r_sq_adj = (
        1.0 - (float(np.var(res_w)) * (n_count - 1)) / (var_y0 * max(n_count - edf, 1.0))
        if var_y0 > 0.0
        else 0.0
    )
    return null_deviance, dev_explained, r_sq_adj, log_w_sum, n_count


class _GAMBase:
    r"""Shared lifecycle, prediction, inference, criteria, and diagnostic methods.

    Abstract base class inherited by both the Wood (:class:`magli.wood.GAMCore`)
    and Eilers-Marx (:class:`magli.eilers.GAMCore`) engines. Provides unified
    prediction, confidence/prediction interval computation, partial dependence
    evaluation, information criteria (AIC, BIC), log-likelihood, and visualization.

    Attributes
    ----------
    coef_ : ndarray of shape (n_coefficients,) or None
        Estimated regression coefficients across all model terms and intercept.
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
    formula: str = ""
    fit_intercept: bool = True
    _terms: List[Any]
    _coef_slices: List[Tuple[int, int]]
    coef_: Optional[np.ndarray] = None
    statistics_: Optional[Dict[str, Any]] = None
    _design_matrix_: Optional[np.ndarray] = None

    @property
    def is_fitted(self) -> bool:
        return self.coef_ is not None

    @property
    def n_terms(self) -> int:
        return len(self._terms)

    @property
    def edf_(self) -> float:
        self._check_fitted()
        return float(self.statistics_["edof"])

    @property
    def scale_(self) -> float:
        """Estimated residual scale: variance (sigma^2) in magli.wood, standard deviation (sigma) in magli.eilers."""
        self._check_fitted()
        return float(self.statistics_["scale"])

    @property
    def intercept_(self) -> float:
        self._check_fitted()
        return float(self.coef_[-1]) if self.fit_intercept else 0.0

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() or gridsearch() first.")

    def _reshape_x(self, x: ArrayLike) -> np.ndarray:
        x_arr = np.asarray(x)
        if x_arr.ndim > 2:
            raise ValueError(f"Expected 1D or 2D array, got {x_arr.ndim}D.")
        n_feat = getattr(self, "n_features_in_", 1)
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
        type_map: Dict[str, Any],
        default_indices: List[int],
    ) -> List[int]:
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

    def _snapshot_fit_state(self) -> Dict[str, Any]:
        names = (
            "_terms",
            "_coef_slices",
            "coef_",
            "statistics_",
            "_design_matrix_",
            "n_features_in_",
            "edge_knots_",
            "knots_",
            "_training_weights",
            "_training_y",
        )
        present = [name for name in names if hasattr(self, name)]
        return {
            "_present": present,
            **{name: copy.deepcopy(getattr(self, name)) for name in present},
        }

    def _restore_fit_state(self, state: Dict[str, Any]) -> None:
        names = (
            "_terms",
            "_coef_slices",
            "coef_",
            "statistics_",
            "_design_matrix_",
            "n_features_in_",
            "edge_knots_",
            "knots_",
            "_training_weights",
            "_training_y",
        )
        present = set(state["_present"])
        for name in names:
            if name in present:
                setattr(self, name, state[name])
            elif hasattr(self, name):
                delattr(self, name)

    def _compile(self, x: np.ndarray) -> None:
        self.n_features_in_ = x.shape[1] if x.ndim > 1 else 1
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
        terms: List[Any], x: np.ndarray, fit_intercept: bool
    ) -> np.ndarray:
        blocks = [t.build_columns(x) for t in terms]
        if fit_intercept:
            blocks.append(np.ones((len(x), 1), dtype=float))
        return np.hstack(blocks).astype(float)

    def _build_model_matrix(self, x: np.ndarray) -> np.ndarray:
        return self._hstack_terms(self._terms, x, self.fit_intercept)

    def predict(
        self,
        x: ArrayLike,
        type: str = "response",
        se_fit: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        r"""Predict target values or individual additive term contributions for feature data.

        Evaluates the fitted model :math:`\hat{y} = \hat{\beta}_0 + \sum_j \hat{f}_j(x_j)`
        or returns a matrix of separate term evaluations :math:`\hat{f}_j(x_j)`.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Input evaluation points. If 1D, reshaped to `(n_samples, 1)`.
        type : {'response', 'terms'}, default='response'
            Prediction target:

            - 'response' : Returns the overall linear predictor :math:`\hat{y} = X\hat{\beta}`.
            - 'terms' : Returns a 2D matrix of shape `(n_samples, n_terms)` containing
              the centered contribution of each individual additive term.
        se_fit : bool, default=False
            Whether to calculate standard error estimates for each prediction using
            the model covariance matrix (Bayesian :math:`V_p = (X^T W X + S)^{-1} \hat{\sigma}^2`
            in :mod:`magli.wood`, or frequentist sandwich :math:`V_e = (X^T W X + S)^{-1} X^T W X (X^T W X + S)^{-1} \hat{\sigma}^2`
            in :mod:`magli.eilers`).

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
        self._check_fitted()
        x_arr = self._reshape_x(x)

        cov = self.statistics_.get("cov")
        if type == "terms":
            n = len(x_arr)
            terms_fit = np.zeros((n, len(self._terms)), dtype=float)
            terms_se = (
                np.zeros((n, len(self._terms)), dtype=float) if se_fit else None
            )
            for j, term in enumerate(self._terms):
                B_j = term.build_columns(x_arr)
                start, end = self._coef_slices[j]
                terms_fit[:, j] = B_j @ self.coef_[start:end]
                if se_fit and cov is not None:
                    cov_j = cov[start:end, start:end]
                    terms_se[:, j] = np.sqrt(
                        np.maximum(np.sum((B_j @ cov_j) * B_j, axis=1), 0.0)
                    )
            return (terms_fit, terms_se) if se_fit else terms_fit

        if type != "response":
            raise ValueError(f"Unknown predict type '{type}'. Choose 'response' or 'terms'.")

        X = self._build_model_matrix(x_arr)
        lp = X @ self.coef_
        if se_fit:
            se = (
                np.sqrt(np.maximum(np.sum((X @ cov) * X, axis=1), 0.0))
                if cov is not None
                else np.zeros_like(lp)
            )
            return lp, se
        return lp

    def partial_dependence(
        self, term_idx: int, x: ArrayLike, se_fit: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        r"""Evaluate the centered partial contribution of a single model term.

        Computes :math:`\hat{f}_j(x_j) = B_j(x_j) \hat{\beta}_j` for the specified term
        index, isolating its isolated effect from the intercept and all other covariates.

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
        self._check_fitted()
        if term_idx < 0 or term_idx >= len(self._terms):
            raise IndexError(
                f"term_idx {term_idx} out of range (0..{len(self._terms) - 1})."
            )
        x_arr = np.asarray(x)
        if x_arr.ndim > 2:
            raise ValueError(f"Expected 1D or 2D array, got {x_arr.ndim}D.")
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1)
        term = self._terms[term_idx]
        req_cols = list(
            getattr(term, "features", [getattr(term, "feature", 0)])
        )
        if getattr(term, "by", None) is not None:
            req_cols.append(term.by)
        if x_arr.ndim == 1:
            if len(req_cols) > 1:
                n_feat = getattr(self, "n_features_in_", max(req_cols) + 1)
                if len(x_arr) == n_feat:
                    x_arr = x_arr.reshape(1, -1)
                else:
                    raise ValueError(
                        f"Term {term_idx} requires columns {req_cols}; pass a 2D array x."
                    )
            else:
                feat_idx = req_cols[0]
                if feat_idx > 0:
                    mat = np.zeros((len(x_arr), feat_idx + 1), dtype=x_arr.dtype)
                    mat[:, feat_idx] = x_arr
                    x_arr = mat
                else:
                    x_arr = x_arr.reshape(-1, 1)
        elif x_arr.shape[1] <= max(req_cols):
            raise ValueError(
                f"Term {term_idx} requires column(s) {req_cols}, got shape {x_arr.shape}."
            )
        B_term = self._terms[term_idx].build_columns(x_arr)
        start, end = self._coef_slices[term_idx]
        contrib = B_term @ self.coef_[start:end]
        if se_fit:
            cov = self.statistics_.get("cov")
            cov_sub = (
                cov[start:end, start:end]
                if cov is not None
                else np.zeros((end - start, end - start))
            )
            se = np.sqrt(
                np.maximum(np.sum((B_term @ cov_sub) * B_term, axis=1), 0.0)
            )
            return contrib, se
        return contrib

    def confidence_intervals(self, x: ArrayLike, width: float = 0.95) -> np.ndarray:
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
        return self._compute_intervals(x, width, prediction=False)

    def prediction_intervals(self, x: ArrayLike, width: float = 0.95) -> np.ndarray:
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
        return self._compute_intervals(x, width, prediction=True)

    def _compute_intervals(
        self, x: ArrayLike, width: float, prediction: bool
    ) -> np.ndarray:
        self._check_fitted()
        if not (0.0 < width < 1.0):
            raise ValueError("width must be strictly between 0 and 1.")
        lp, se_fit = self.predict(x, se_fit=True)
        var = se_fit**2
        if prediction:
            s = self.statistics_["scale"]
            var = var + (s if self._scale_is_var else s**2)

        alpha = (1.0 - width) / 2.0
        df = max(self.statistics_["n_samples"] - self.statistics_["edof"], 1.0)
        # mgcv confidence bands use normal quantiles with the Bayesian covariance
        dist = stats.norm if (self._scale_is_var and not prediction) else stats.t(df=df)
        q_lo = dist.ppf(alpha)
        q_hi = dist.ppf(1.0 - alpha)

        se = np.sqrt(np.maximum(var, 0.0))
        return np.column_stack([lp + q_lo * se, lp + q_hi * se])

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
        self._check_fitted()
        n = self.statistics_["n_samples"]
        rss = self.statistics_["rss"]
        s = self.statistics_["scale"]
        if self._scale_is_var:
            s2 = rss / n
            if self.statistics_.get("zero_scale", False):
                s2 = max(
                    s2,
                    float(
                        self.statistics_.get(
                            "zero_scale_floor", 100.0 * np.finfo(float).eps**2
                        )
                    ),
                )
        else:
            s2 = s**2
        s2 = max(s2, np.finfo(float).tiny)
        log_w = self.statistics_.get("log_weights_sum", 0.0)
        return float(
            -0.5 * n * np.log(2.0 * np.pi * s2) - 0.5 * rss / s2 + 0.5 * log_w
        )

    def _ll_df(self) -> float:
        """Degrees of freedom for AIC/BIC; mgcv uses edf2 (smoothing-parameter-uncertainty corrected) when available."""
        st = self.statistics_
        df = st.get("edof_aic", st["edof"]) + 1
        return float(min(df, len(self.coef_) + 1)) if self._scale_is_var else float(df)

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
        n = self.statistics_["n_samples"]
        return float(
            -2.0 * self.loglikelihood() + np.log(n) * self._ll_df()
        )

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
        self._check_fitted()
        return float(self.statistics_["deviance_explained"])

    def summary(self) -> str:
        r"""Generate a formatted regression table summarizing terms, significance, and fit criteria.

        Outputs parametric coefficient estimates (intercept, linear terms) with standard
        errors, t-statistics, and p-values, followed by smooth terms with effective degrees
        of freedom (EDF), rank, test statistics, and approximate p-values matching R's
        ``summary.gam`` Wood (2013). Reports ``Scale est. (var)`` in :mod:`magli.wood`
        and ``Scale est. (sd)`` in :mod:`magli.eilers`.

        Returns
        -------
        summary_str : str
            Multi-line formatted summary table string.

        See Also
        --------
        deviance_explained : Pseudo R-squared metric.
        aic : Akaike Information Criterion.
        bic : Bayesian Information Criterion.

        References
        ----------
        - Wood (2013): Wood, S. N. (2013). "On p-values for smooth components of an extended
               generalized additive model." *Biometrika*, 100(1), 221-228.
        """
        self._check_fitted()
        n = self.statistics_["n_samples"]
        score_name = "REML" if getattr(self, "method", None) == "REML" else "GCV"
        score_val = self.statistics_.get("score", self.statistics_["GCV"])

        lines = [
            "",
            "Family: gaussian ",
            "Link function: identity ",
            "",
            f"Formula: {self.formula}",
            "",
        ]

        param_rows = []
        tiny = np.finfo(float).tiny
        df_res = max(n - self.statistics_["edof"], 1.0)
        if self.fit_intercept:
            b0 = self.coef_[-1]
            se0 = self.statistics_["se"][-1]
            if se0 > 0.0:
                t0 = b0 / se0
                p0 = float(2.0 * stats.t.sf(np.abs(t0), df=df_res))
            else:
                t0 = 0.0
                p0 = 1.0
            param_rows.append(("(Intercept)", b0, se0, t0, p0))

        for i, t in enumerate(self._terms):
            tname = type(t).__name__
            if "FactorTerm" in tname:
                levels = (
                    t._levels[1:]
                    if t.coding == "dummy" and not getattr(t, "full_levels", False)
                    else t._levels
                )
                for j, level in enumerate(levels):
                    k = self._coef_slices[i][0] + j
                    b, se_b = self.coef_[k], self.statistics_["se"][k]
                    if se_b > 0.0:
                        tb = b / se_b
                        pb = float(2.0 * stats.t.sf(np.abs(tb), df=df_res))
                    else:
                        tb = 0.0
                        pb = 1.0
                    lvl_str = f"{level:g}" if isinstance(level, (int, float, np.number)) else str(level)
                    param_rows.append((f"f({t.feature}){lvl_str}", b, se_b, tb, pb))
            if "LinearTerm" in tname:
                start, _ = self._coef_slices[i]
                b = self.coef_[start]
                se_b = self.statistics_["se"][start]
                if se_b > 0.0:
                    tb = b / se_b
                    pb = float(2.0 * stats.t.sf(np.abs(tb), df=df_res))
                else:
                    tb = 0.0
                    pb = 1.0
                param_rows.append((f"l({t.feature})", b, se_b, tb, pb))

        if param_rows:
            lines.append("Parametric coefficients:")
            lines.append("            Estimate Std. Error t value Pr(>|t|)")
            for name, b, se_b, tb, pb in param_rows:
                lines.append(
                    f"{name:11s} {b:10.4f} {se_b:10.4f} {tb:7.3f} {pb:8.4g}"
                )
            lines.append("")

        smooth_rows = []
        for i, t in enumerate(self._terms):
            tname = type(t).__name__
            if "SplineTerm" in tname or "TensorTerm" in tname:
                by_str = f",by={t.by}" if getattr(t, "by", None) is not None else ""
                if "SplineTerm" in tname:
                    label = f"s({t.feature}{by_str})"
                else:
                    kind = getattr(t, "kind", "te")
                    label = f"{kind}({','.join(str(f) for f in t.features)}{by_str})"
                smooth_rows.append(
                    (
                        label,
                        self.statistics_["edf_per_term"][i],
                        self.statistics_["ref_df_per_term"][i],
                        self.statistics_["f_stat_per_term"][i],
                        self.statistics_["p_values_per_term"][i],
                    )
                )

        if smooth_rows:
            lines.append("Approximate significance of smooth terms:")
            lines.append("          edf Ref.df      F p-value")
            for label, edf, ref_df, f_stat, pval in smooth_rows:
                lines.append(
                    f"{label:9s} {edf:6.2f} {ref_df:6.3f} {f_stat:6.3f} {pval:8.4g}"
                )
            lines.append("")

        scale_lbl = "Scale est. (var)" if self._scale_is_var else "Scale est. (sd)"
        lines.extend(
            [
                f"R-sq.(adj) = {self.statistics_['r_sq_adj']:.4f}   Deviance explained = {self.statistics_['deviance_explained'] * 100:.1f}%",
                f"{score_name} = {score_val:10.4f}  {scale_lbl} = {self.statistics_['scale']:.4f}   n = {n}",
            ]
        )
        if self.statistics_.get("constant_response", False):
            lines.append(
                "Note: constant response; smooth term tests are undefined (F=0, p=1)."
            )
        elif self.statistics_.get("saturated", False):
            lines.append(
                "Note: saturated model (n <= edof); term tests and scale are undefined."
            )
        elif self.statistics_.get("zero_scale", False):
            lines.append(
                "Note: exact fit (zero residual scale); scale reported as 0."
            )
        lines.append("")
        return "\n".join(lines)

    def _diagnostics_title(self) -> str:
        return f"{type(self).__name__} Diagnostics: {self.formula}"

    def _overall_plot_title(self) -> str:
        s = self.statistics_
        if self._scale_is_var:
            return f"GAM Fit (Score={s['score']:.3f}, EDF={s['edof']:.1f}, n={s['n_samples']})"
        constrained = [
            f"s({t.feature})={t.constraint}"
            for t in self._terms
            if getattr(t, "constraint", None)
        ]
        c_info = f"  constraints: {', '.join(constrained)}" if constrained else ""
        return f"GAM Fit  (GCV={s['GCV']:.3f}, EDF={s['edof']:.1f}, n={s['n_samples']}){c_info}"

    def plot_diagnostics(
        self,
        x: ArrayLike,
        y: ArrayLike,
        figsize: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Any, np.ndarray]:
        r"""Generate a four-panel diagnostic plot for model validation and residual inspection.

        Creates four diagnostic subplots:
        1. Observed vs. Fitted values with a 1:1 reference line and :math:`R^2`.
        2. Residuals vs. Fitted values checking for homoscedasticity and non-linear drift.
        3. Normal Q-Q plot assessing residual normality.
        4. Residual Distribution histogram with superimposed Gaussian kernel density.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Feature data corresponding to observations `y`.
        y : array_like of shape (n_samples,)
            True observed target values.
        figsize : tuple of (int, int), optional
            Figure dimension `(width, height)` in inches. Default is `(10, 9)`.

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
        return _plot_diagnostics_fn(self, x, y, figsize=figsize)

    def check(
        self,
        x: ArrayLike,
        y: ArrayLike,
        subsample: int = 5000,
        n_rep: int = 400,
        seed: Optional[int] = None,
        plot: bool = False,
        weights: Optional[ArrayLike] = None,
    ) -> Dict[str, Any]:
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
        )

    def anova(
        self,
        *others: "_GAMBase",
        test: Optional[str] = None,
        dispersion: Optional[float] = None,
        freq: bool = False,
    ) -> Dict[str, Any]:
        """Compare nested Gaussian GAM fits (F or chi-square) or return structured single-model tables."""
        return compare_anova(
            self, *others, test=test, dispersion=dispersion, freq=freq
        )
