"""Shared base class, plotting, and tensor helpers for GAM backends."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, stats
from ._diagnostics import check_basis_dim, compare_anova, concurvity as _concurvity_fn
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


_WOOD_METHOD_ALIASES = {
    "REML": "REML",
    "ML": "ML",
    "GCV.CP": "GCV.CP",
    "GCV": "GCV.CP",
}


def _normalize_wood_method(method: Any) -> str:
    """Normalize Wood smoothing-selection method aliases and reject unsupported methods."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method must be a non-empty string ('REML' or 'GCV.Cp').")
    key = method.strip().upper()
    if key in _WOOD_METHOD_ALIASES:
        return _WOOD_METHOD_ALIASES[key]
    if key in ("P-REML", "P-ML", "FREML", "NCV", "UBRE", "GACV.CP"):
        raise ValueError(
            f"Unknown method '{method}': not implemented in magli; "
            "choose 'REML', 'ML', or 'GCV.Cp'."
        )
    raise ValueError(
        f"Unknown method '{method}'. Choose 'REML', 'ML', or 'GCV.Cp' "
        "('GCV' is accepted as an alias for 'GCV.Cp')."
    )


def _validate_scale(scale: Any) -> Optional[float]:
    """Validate optional known residual variance scale."""
    if scale is None:
        return None
    if isinstance(scale, bool):
        raise ValueError("scale must be finite and positive when supplied.")
    try:
        scale_val = float(scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("scale must be finite and positive when supplied.") from exc
    if not np.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError("scale must be finite and positive when supplied.")
    return scale_val


def _require_bool(val: Any, name: str, *, allow_int01: bool = False) -> bool:
    """Validate a boolean parameter, rejecting strings/other coercions.

    With ``allow_int01=True`` integer 0/1 values are accepted for backwards
    compatibility (e.g. ``fit_intercept=1``).
    """
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if (
        allow_int01
        and isinstance(val, (int, np.integer))
        and not isinstance(val, bool)
        and int(val) in (0, 1)
    ):
        return bool(val)
    raise ValueError(f"{name} must be a boolean, got {val!r}.")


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
        result = (result[:, :, None] * B_next[:, None, :]).reshape(
            n, result.shape[1] * B_next.shape[1]
        )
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
    y_rsq: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float, int]:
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


class _TermsPrediction(np.ndarray):
    """ndarray of per-term predictions carrying mgcv-like names/constant metadata."""

    names: List[str]
    constant: Optional[float]

    def __new__(cls, arr: np.ndarray, names: List[str], constant: Optional[float]):
        obj = np.asarray(arr).view(cls)
        obj.names = list(names)
        obj.constant = constant
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self.names = getattr(obj, "names", None)
        self.constant = getattr(obj, "constant", None)

    @property
    def columns(self) -> List[str]:
        return self.names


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
    formula: str = ""
    fit_intercept: bool = True
    _terms: List[Any]
    _coef_slices: List[Tuple[int, int]]
    coef_: Optional[np.ndarray] = None
    statistics_: Optional[Dict[str, Any]] = None
    _design_matrix_: Optional[np.ndarray] = None
    _training_x: Optional[np.ndarray] = None
    _training_y: Optional[np.ndarray] = None
    _training_weights: Optional[np.ndarray] = None
    _training_fitted: Optional[np.ndarray] = None
    _training_explicit_offset: Optional[np.ndarray] = None
    _offset_features: List[int] = []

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

    def _scale_variance(self) -> float:
        """Return the fitted residual variance (sigma^2) for both backends."""
        self._check_fitted()
        s = float(self.statistics_["scale"])
        return s if self._scale_is_var else s * s

    def fitted(
        self,
        x: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Return training fitted values (or predictions for supplied ``x``)."""
        self._check_fitted()
        if x is not None:
            return np.asarray(self.predict(x, offset=offset), dtype=float)
        if self._training_fitted is None:
            raise RuntimeError("Training fitted values are not available.")
        return np.array(self._training_fitted, dtype=float, copy=True)

    def residuals(self, type: str = "deviance") -> np.ndarray:
        """Return Gaussian residuals matching R ``residuals.gam``.

        ``type`` is one of ``'deviance'``, ``'pearson'``, ``'scaled.pearson'``,
        ``'working'``, or ``'response'``. For Gaussian identity models with
        weights ``w``: deviance/pearson are ``sqrt(w) * (y - mu)``, scaled
        pearson divides by ``sqrt(sigma^2)``, response is ``y - mu``, and
        working equals response except zero-weight rows are NaN (as in mgcv).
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
        dispersion: Optional[float] = None,
        unconditional: bool = False,
    ) -> np.ndarray:
        """Return the coefficient covariance matrix in ``coef_`` order.

        Mirrors ``vcov.gam``: ``Vp`` by default for Wood (``Ve`` for Eilers,
        matching ``summary()`` and ``predict()``), ``Ve`` when ``freq=True``,
        stored ``Vc`` when ``unconditional=True`` and available (falling back
        to ``Vp`` like mgcv), and scales by ``dispersion / sig2`` when a known
        dispersion is supplied. ``sandwich=True`` computes mgcv's Gaussian
        sandwich estimate using the training model matrix.
        """
        self._check_fitted()
        st = self.statistics_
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
            with np.errstate(divide="ignore", invalid="ignore"):
                # Matches mgcv's Gaussian gam.sandwich, which uses the
                # unweighted residual score even when prior weights are present.
                v = (y - mu) / sig2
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
            dispersion = _validate_scale(dispersion)
            if vc_unscaled is not None:
                return dispersion * np.asarray(vc_unscaled, dtype=float).copy()
            vc = np.asarray(vc, dtype=float).copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                vc = dispersion * vc / self._scale_variance()
            return vc
        return np.asarray(vc, dtype=float).copy()

    def _build_training_model_matrix(self) -> np.ndarray:
        return self._build_model_matrix(self._reshape_x(self._training_x))

    def _lpmatrix_names(self, labels_all: Optional[List[str]] = None) -> List[str]:
        if labels_all is None:
            labels_all = [self._term_label(t) for t in self._terms]
        coef_names: List[str] = []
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

    def model_matrix(self, x: Optional[ArrayLike] = None, **kwargs: Any) -> np.ndarray:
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
            x_arr = self._reshape_x(self._training_x)
        else:
            x_arr = self._reshape_x(x)
        return self.predict(x_arr, type="lpmatrix", **kwargs)

    def deviance(self) -> float:
        """Return the fitted model deviance (weighted RSS for Gaussian identity)."""
        self._check_fitted()
        if "deviance" in self.statistics_:
            return float(self.statistics_["deviance"])
        return float(self.statistics_["rss"])

    def nobs(self) -> int:
        """Return the number of observations with positive prior weight."""
        self._check_fitted()
        if self._training_weights is not None:
            return int(np.sum(np.asarray(self._training_weights) > 0.0))
        if self._training_y is not None:
            return int(len(self._training_y))
        return int(self.statistics_.get("n_samples", 0))

    def df_residual(self) -> float:
        """Return residual degrees of freedom ``n_samples - edf``.

        Uses ``statistics_['n_samples']`` (total rows for Wood, matching mgcv's
        ``df.residual``; positive-weight rows for Eilers, matching its internal
        scale denominator).
        """
        self._check_fitted()
        n = int(self.statistics_.get("n_samples", 0))
        if n == 0 and self._training_y is not None:
            n = len(self._training_y)
        return float(n - self.edf_)

    df_residuals = df_residual

    def influence(self) -> np.ndarray:
        """Return hat-matrix diagonal (leverage) values at the training data."""
        self._check_fitted()
        X = self.model_matrix()
        w = (
            np.ones(X.shape[0], dtype=float)
            if self._training_weights is None
            else np.asarray(self._training_weights, dtype=float)
        )
        Vp_unsc = self.statistics_.get("Vp_unscaled")
        if Vp_unsc is not None:
            Vp_u = np.asarray(Vp_unsc, dtype=float)
            hat = w * np.sum((X @ Vp_u) * X, axis=1)
        else:
            Vp = np.asarray(self.statistics_.get("Vp", self.statistics_["cov"]), dtype=float)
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
        self._check_fitted()
        res = self.residuals(type="pearson")
        hat = self.influence()
        sig2 = self._scale_variance()
        p = max(float(self.edf_), np.finfo(float).tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            cooks = (res / (1.0 - hat)) ** 2 * hat / (sig2 * p)
        if sig2 <= 0.0 and (self.statistics_.get("zero_scale", False) or np.all(res == 0.0)):
            cooks = np.zeros_like(res)
        return np.asarray(cooks, dtype=float)

    def concurvity(self, full: bool = True) -> Any:
        """Compute mgcv-style concurvity measures for smooth terms."""
        return _concurvity_fn(self, full=full)

    def sp_vcov(self, reg: float = 0.001) -> Optional[np.ndarray]:
        """Return the approximate smoothing-parameter covariance matrix.

        Mirrors mgcv 1.9.4 ``sp.vcov`` for REML Wood fits:
        ``solve(hess + reg)`` (with ``reg`` added to every matrix entry as in
        mgcv) where ``hess`` is the stored outer criterion Hessian. As in
        mgcv 1.9.4, when the scale is estimated the Hessian includes the
        log-scale parameter as its final row/column, so free-sp fits return a
        ``(n_free_sp + 1, n_free_sp + 1)`` matrix and fixed-sp fits return a
        ``1 x 1`` scale block. Returns ``None`` for GCV and Eilers models.
        """
        self._check_fitted()
        st = self.statistics_
        if st.get("method") not in ("REML", "ML"):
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
        x_arr = np.asarray(x)
        if x_arr.ndim > 2:
            raise ValueError(f"Expected 1D or 2D array, got {x_arr.ndim}D.")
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

    _FIT_STATE_ATTRS: Tuple[str, ...] = (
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
        "_training_x",
        "_training_fitted",
        "_training_explicit_offset",
    )

    def _snapshot_fit_state(self) -> Dict[str, Any]:
        present = [name for name in self._FIT_STATE_ATTRS if hasattr(self, name)]
        return {
            "_present": present,
            **{name: copy.deepcopy(getattr(self, name)) for name in present},
        }

    def _restore_fit_state(self, state: Dict[str, Any]) -> None:
        present = set(state["_present"])
        for name in self._FIT_STATE_ATTRS:
            if name in present:
                setattr(self, name, state[name])
            elif hasattr(self, name):
                delattr(self, name)

    def _clear_fit_state(self) -> None:
        """Reset all fitted outputs and cached training arrays to unfitted state."""
        for name in (
            "coef_",
            "statistics_",
            "_design_matrix_",
            "_training_x",
            "_training_y",
            "_training_weights",
            "_training_fitted",
            "_training_explicit_offset",
        ):
            setattr(self, name, None)
        self._coef_slices = []
        for name in ("edge_knots_", "knots_"):
            prop = getattr(type(self), name, None)
            if isinstance(prop, property) and prop.fset is None:
                continue
            if hasattr(self, name):
                setattr(self, name, None)

    def _used_feature_indices(self) -> List[int]:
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
        weights: Optional[ArrayLike],
        offset: Optional[ArrayLike],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
        offset: Optional[ArrayLike] = None,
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
        terms: List[Any], x: np.ndarray, fit_intercept: bool
    ) -> np.ndarray:
        blocks = [t.build_columns(x) for t in terms]
        if fit_intercept:
            blocks.append(np.ones((len(x), 1), dtype=float))
        if not blocks:
            return np.zeros((len(x), 0), dtype=float)
        return np.hstack(blocks).astype(float)

    def _build_model_matrix(self, x: np.ndarray) -> np.ndarray:
        return self._hstack_terms(self._terms, x, self.fit_intercept)

    @staticmethod
    def _term_label(term: Any) -> str:
        tname = term.__class__.__name__
        if "FactorTerm" in tname:
            return f"f({term.feature})"
        if "LinearTerm" in tname:
            return f"l({term.feature})"
        by_str = (
            f",by={term.by}" if getattr(term, "by", None) is not None else ""
        )
        if "SplineTerm" in tname:
            return f"s({term.feature}{by_str})"
        kind = getattr(term, "kind", "te")
        feats = getattr(term, "features", [])
        return f"{kind}({','.join(str(f) for f in feats)}{by_str})"

    def _select_term_indices(
        self, selection: Any, labels: List[str], *, exclude: bool = False
    ) -> List[int]:
        """Resolve term labels or 0-based indices from a terms/exclude selection."""
        if selection is None:
            return []
        items = list(selection) if isinstance(selection, (list, tuple, set)) else [selection]
        chosen: List[int] = []
        invalid = not exclude and not items
        for item in items:
            if isinstance(item, str):
                matches = [idx for idx, lab in enumerate(labels) if lab == item]
                if matches:
                    chosen.extend(matches)
                else:
                    invalid = True
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                idx = int(item)
                if 0 <= idx < len(labels):
                    chosen.append(idx)
                else:
                    invalid = True
            else:
                invalid = True
        if invalid:
            import warnings

            msg = (
                "non-existent exclude terms requested - ignoring"
                if exclude
                else "non-existent terms requested - ignoring"
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        return sorted(set(chosen))

    def _predict_terms(
        self,
        x_arr: np.ndarray,
        type: str,
        se_fit: bool,
        labels_all: List[str],
        excluded_idx: set,
        terms: Optional[Any],
        cov: Optional[np.ndarray],
        se_with_mean: bool,
        iterms_type: Optional[int],
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Evaluate per-term predictions (and optional SEs) in mgcv order."""
        n = len(x_arr)
        # mgcv orders parametric terms first (formula order), then smooths
        # (formula order); coefficient order in coef_ stays formula order.
        param_idx = []
        smooth_idx = []
        for j, term in enumerate(self._terms):
            tname = term.__class__.__name__
            if "SplineTerm" in tname or "TensorTerm" in tname:
                smooth_idx.append(j)
            else:
                param_idx.append(j)
        order = param_idx + smooth_idx
        if terms is not None:
            chosen = set(self._select_term_indices(terms, labels_all))
            if chosen:
                order = [j for j in order if j in chosen]
        if excluded_idx:
            order = [j for j in order if j not in excluded_idx]
        names = [labels_all[j] for j in order]
        constant = float(self.coef_[-1]) if self.fit_intercept else None
        terms_fit = np.zeros((n, len(order)), dtype=float)
        terms_se = np.zeros((n, len(order)), dtype=float) if se_fit else None
        intercept_idx = len(self.coef_) - 1 if self.fit_intercept else None
        cmX: Optional[np.ndarray] = None
        if (
            type == "iterms"
            and se_fit
            and not se_with_mean
            and cov is not None
            and self._training_x is not None
            and any(
                getattr(self._terms[j], "_has_centering_cons", False)
                for j in order
            )
        ):
            X_train = self._build_training_model_matrix()
            cmX = (
                np.mean(X_train, axis=0)
                if X_train.shape[0] > 0
                else np.zeros(len(self.coef_), dtype=float)
            )
            if iterms_type == 2:
                for j_s, t_s in enumerate(self._terms):
                    tn_s = t_s.__class__.__name__
                    if "SplineTerm" in tn_s or "TensorTerm" in tn_s:
                        s0_s, s1_s = self._coef_slices[j_s]
                        cmX[s0_s:s1_s] = 0.0
        for col, j in enumerate(order):
            term = self._terms[j]
            B_j = term.build_columns(x_arr)
            start, end = self._coef_slices[j]
            terms_fit[:, col] = B_j @ self.coef_[start:end]
            if se_fit:
                if se_with_mean and intercept_idx is not None:
                    idx = list(range(start, end)) + [intercept_idx]
                    B_aug = np.column_stack([B_j, np.ones((n, 1), dtype=float)])
                    cov_sub = (
                        cov[np.ix_(idx, idx)]
                        if cov is not None
                        else np.zeros((len(idx), len(idx)))
                    )
                    terms_se[:, col] = np.sqrt(
                        np.maximum(
                            np.sum((B_aug @ cov_sub) * B_aug, axis=1), 0.0
                        )
                    )
                elif (
                    type == "iterms"
                    and cmX is not None
                    and getattr(term, "_has_centering_cons", False)
                ):
                    X1 = np.broadcast_to(cmX, (n, len(self.coef_))).copy()
                    X1[:, start:end] = B_j
                    terms_se[:, col] = np.sqrt(
                        np.maximum(np.sum((X1 @ cov) * X1, axis=1), 0.0)
                    )
                else:
                    cov_j = (
                        cov[start:end, start:end]
                        if cov is not None
                        else np.zeros((end - start, end - start))
                    )
                    terms_se[:, col] = np.sqrt(
                        np.maximum(np.sum((B_j @ cov_j) * B_j, axis=1), 0.0)
                    )
        fit_out = _TermsPrediction(terms_fit, names, constant)
        if se_fit:
            return fit_out, _TermsPrediction(terms_se, names, None)
        return fit_out

    def predict(
        self,
        x: ArrayLike,
        type: str = "response",
        se_fit: bool = False,
        *,
        terms: Optional[Any] = None,
        exclude: Optional[Any] = None,
        unconditional: bool = False,
        se_with_mean: bool = False,
        na_action: str = "pass",
        offset: Optional[ArrayLike] = None,
        iterms_type: Optional[int] = None,
        **kwargs: Any,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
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
                f"predict() got unexpected keyword argument(s): {', '.join(kwargs)}"
            )
        self._check_fitted()
        x_arr = self._reshape_x(x)
        n_orig = len(x_arr)
        if type not in ("response", "link", "terms", "iterms", "lpmatrix"):
            raise ValueError(
                f"Unknown predict type '{type}'. Choose 'response', 'link', "
                "'terms', 'iterms', or 'lpmatrix'."
            )
        na_key = "pass" if na_action is None else str(na_action).lower()
        if na_key not in ("pass", "omit", "exclude"):
            raise ValueError("na_action must be 'pass', 'omit', or 'exclude'.")
        row_missing = np.zeros(n_orig, dtype=bool)
        for col in self._used_feature_indices():
            if col < x_arr.shape[1]:
                row_missing |= _missing_mask(x_arr[:, col])
        offset_arr: Optional[np.ndarray] = None
        if offset is not None:
            offset_arr = self._validate_explicit_offset(
                offset, n_orig, allow_nan=True
            )
            row_missing |= _missing_mask(offset_arr)
        if na_key in ("omit", "exclude") and np.any(row_missing):
            keep = ~row_missing
            x_arr = x_arr[keep]
            if offset_arr is not None:
                offset_arr = offset_arr[keep]
        n = len(x_arr)

        labels_all = [self._term_label(t) for t in self._terms]
        excluded_idx = set(
            self._select_term_indices(exclude, labels_all, exclude=True)
        )
        cov = self.statistics_.get("cov")
        if unconditional:
            vc = self.statistics_.get("Vc")
            if vc is None:
                import warnings

                warnings.warn(
                    "Smoothness uncertainty corrected covariance not available",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                cov = vc

        if type == "lpmatrix":
            X = self._build_model_matrix(x_arr)
            return _TermsPrediction(X, self._lpmatrix_names(labels_all), None)

        if type in ("terms", "iterms"):
            return self._predict_terms(
                x_arr,
                type,
                se_fit,
                labels_all,
                excluded_idx,
                terms,
                cov,
                se_with_mean,
                iterms_type,
            )

        X = self._build_model_matrix(x_arr)
        if excluded_idx:
            X = X.copy()
            for j in excluded_idx:
                s0, s1 = self._coef_slices[j]
                X[:, s0:s1] = 0.0
        formula_offset = (
            self._evaluate_offset(x_arr, allow_nan=True)
            if getattr(self, "_offset_features", None)
            else np.zeros(n, dtype=float)
        )
        lp = X @ self.coef_ + formula_offset
        if offset_arr is not None:
            lp = lp + offset_arr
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
                n_feat = self._required_feature_count() or getattr(
                    self, "n_features_in_", max(req_cols) + 1
                )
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

    def confidence_intervals(
        self,
        x: ArrayLike,
        width: float = 0.95,
        offset: Optional[ArrayLike] = None,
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
        return self._compute_intervals(x, width, prediction=False, offset=offset)

    def prediction_intervals(
        self,
        x: ArrayLike,
        width: float = 0.95,
        offset: Optional[ArrayLike] = None,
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
        return self._compute_intervals(x, width, prediction=True, offset=offset)

    def _compute_intervals(
        self,
        x: ArrayLike,
        width: float,
        prediction: bool,
        offset: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        self._check_fitted()
        if not (0.0 < width < 1.0):
            raise ValueError("width must be strictly between 0 and 1.")
        lp, se_fit = self.predict(x, se_fit=True, offset=offset)
        var = se_fit**2
        if prediction:
            s = self.statistics_["scale"]
            var = var + (s if self._scale_is_var else s**2)

        alpha = (1.0 - width) / 2.0
        df = max(self.statistics_["n_samples"] - self.statistics_["edof"], 1.0)
        # mgcv confidence bands (and known-scale prediction intervals) use normal quantiles
        use_norm = self._scale_is_var and (
            not prediction or not self.statistics_.get("scale_estimated", True)
        )
        dist = stats.norm if use_norm else stats.t(df=df)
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
        log_w = self.statistics_.get("log_weights_sum", 0.0)
        if not self.statistics_.get("scale_estimated", True):
            # mgcv known-scale Gaussian logLik/AIC uses dev1 = scale * sum(w)
            # (constant in residuals) rather than the residual deviance.
            w = (
                np.ones(int(n), dtype=float)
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
            s2 = s**2 if np.isfinite(s) else rss / n
        s2 = max(s2, np.finfo(float).tiny)
        return float(
            -0.5 * n * np.log(2.0 * np.pi * s2) - 0.5 * rss / s2 + 0.5 * log_w
        )

    def _ll_df(self) -> float:
        """Degrees of freedom for AIC/BIC; mgcv uses edf2 when available and adds 1 only for estimated scale."""
        st = self.statistics_
        scale_estimated = st.get("scale_estimated", True)
        df = float(st.get("edof_aic", st["edof"])) + (1.0 if scale_estimated else 0.0)
        return float(min(df, len(self.coef_) + 1)) if self._scale_is_var else df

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

    def _term_rows(
        self,
        *,
        se_all: Optional[np.ndarray] = None,
        cov_scaled: Optional[np.ndarray] = None,
        est_disp: Optional[bool] = None,
        recompute_param_terms: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Collect parametric coefficient rows, parametric term rows, and smooth rows."""
        st = self.statistics_
        n = int(st["n_samples"])
        residual_df = float(n - float(st["edof"]))
        if est_disp is None:
            est_disp = bool(st.get("scale_estimated", True))
        if se_all is None:
            se_all = np.asarray(st["se"], dtype=float)
        p_rows: List[Dict[str, Any]] = []
        p_terms_rows: List[Dict[str, Any]] = []
        s_rows: List[Dict[str, Any]] = []

        def _param_row(name: str, idx: int) -> Dict[str, Any]:
            b = float(self.coef_[idx])
            se_b = float(se_all[idx])
            if not np.isfinite(se_b) or (
                est_disp and bool(st.get("saturated", False))
            ):
                stat_b, p_b = float("nan"), float("nan")
            elif se_b > 0.0:
                stat_b = b / se_b
                if est_disp:
                    p_b = (
                        float(2.0 * stats.t.sf(abs(stat_b), df=residual_df))
                        if residual_df > 0.0
                        else float("nan")
                    )
                else:
                    p_b = float(2.0 * stats.norm.sf(abs(stat_b)))
            elif b != 0.0:
                stat_b = float(np.copysign(np.inf, b))
                p_b = 0.0 if (not est_disp or residual_df > 0.0) else float("nan")
            else:
                stat_b, p_b = float("nan"), float("nan")
            return {
                "name": name,
                "estimate": b,
                "se": se_b,
                "t": stat_b,
                "stat": stat_b,
                "p_value": p_b,
            }

        def _param_term_row(name: str, i: int, start: int, end: int) -> Dict[str, Any]:
            if recompute_param_terms and cov_scaled is not None:
                b_vec = np.asarray(self.coef_[start:end], dtype=float)
                if est_disp and bool(st.get("saturated", False)):
                    return {
                        "name": name,
                        "df": float(len(b_vec)),
                        "f": float("nan"),
                        "chi_sq": float("nan"),
                        "stat": float("nan"),
                        "p_value": float("nan"),
                    }
                V = cov_scaled[start:end, start:end]
                if len(b_vec) == 1:
                    var_b = float(V[0, 0])
                    if var_b > 0.0:
                        chi_b = float(b_vec[0] * b_vec[0] / var_b)
                    elif b_vec[0] != 0.0:
                        return {
                            "name": name,
                            "df": 1.0,
                            "f": float("inf") if est_disp else float("nan"),
                            "chi_sq": float("inf"),
                            "stat": float("inf"),
                            "p_value": 0.0 if (not est_disp or residual_df > 0.0) else float("nan"),
                        }
                    else:
                        chi_b = float("nan")
                    df_b = 1.0
                else:
                    ev, vec = np.linalg.eigh(0.5 * (V + V.T))
                    max_ev = float(ev[-1]) if ev.size else 0.0
                    tol = max(max_ev, 0.0) * np.finfo(float).eps ** 0.5
                    keep = ev > tol
                    df_b = float(np.sum(keep))
                    if df_b <= 0.0:
                        chi_b = 0.0
                    else:
                        V_pinv = (vec[:, keep] / ev[keep][None, :]) @ vec[:, keep].T
                        chi_b = float(b_vec @ V_pinv @ b_vec)
                if est_disp:
                    f_b = chi_b / df_b if df_b > 0.0 else float("nan")
                    p_b = (
                        float(stats.f.sf(f_b, df_b, residual_df))
                        if df_b > 0.0 and residual_df > 0.0 and np.isfinite(f_b)
                        else float("nan")
                    )
                    stat_b = f_b
                else:
                    f_b = float("nan")
                    stat_b = chi_b
                    p_b = (
                        float(stats.chi2.sf(chi_b, df_b))
                        if df_b > 0.0 and np.isfinite(chi_b)
                        else float("nan")
                    )
                return {
                    "name": name,
                    "df": df_b,
                    "f": f_b,
                    "chi_sq": chi_b,
                    "stat": stat_b,
                    "p_value": p_b,
                }
            f_val = float(st["f_stat_per_term"][i])
            df_val = float(st["ref_df_per_term"][i])
            return {
                "name": name,
                "df": df_val,
                "f": f_val,
                "chi_sq": f_val * df_val,
                "stat": f_val,
                "p_value": float(st["p_values_per_term"][i]),
            }

        if getattr(self, "fit_intercept", False):
            p_rows.append(_param_row("(Intercept)", len(self.coef_) - 1))
        for i, t in enumerate(self._terms):
            tname = type(t).__name__
            start, end = self._coef_slices[i]
            if "FactorTerm" in tname:
                levels = (
                    t._levels[1:]
                    if t.coding == "dummy" and not getattr(t, "full_levels", False)
                    else t._levels
                )
                for j, level in enumerate(levels):
                    lvl_str = (
                        f"{level:g}"
                        if isinstance(level, (int, float, np.number))
                        else str(level)
                    )
                    p_rows.append(_param_row(f"f({t.feature}){lvl_str}", start + j))
                p_terms_rows.append(_param_term_row(f"f({t.feature})", i, start, end))
            elif "LinearTerm" in tname:
                p_rows.append(_param_row(f"l({t.feature})", start))
                p_terms_rows.append(_param_term_row(f"l({t.feature})", i, start, end))
            elif "SplineTerm" in tname or "TensorTerm" in tname:
                label = self._term_label(t)
                f_val = float(st["f_stat_per_term"][i])
                ref_val = float(st["ref_df_per_term"][i])
                if est_disp:
                    f_out, chi_out = f_val, f_val * ref_val
                else:
                    f_out, chi_out = float("nan"), f_val
                s_rows.append(
                    {
                        "term": label,
                        "edf": float(st["edf_per_term"][i]),
                        "ref_df": ref_val,
                        "f": f_out,
                        "chi_sq": chi_out,
                        "stat": f_val,
                        "p_value": float(st["p_values_per_term"][i]),
                    }
                )
        return p_rows, p_terms_rows, s_rows

    def _recompute_smooth_tests_for_dispersion(
        self,
        st: Dict[str, Any],
        disp_used: float,
        sig2: float,
        s_rows: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Recompute smooth term chi-square tests with Vp scaled by known dispersion."""
        R_fit = st.get("R")
        term_R = st.get("_term_R")
        Vp = st.get("Vp")
        Vp_unsc_stored = st.get("Vp_unscaled")
        if Vp_unsc_stored is not None:
            Vp_unsc_arr: Optional[np.ndarray] = np.asarray(Vp_unsc_stored, dtype=float)
        elif Vp is not None and np.isfinite(sig2) and sig2 > 0.0:
            Vp_unsc_arr = np.asarray(Vp, dtype=float) / sig2
        else:
            Vp_unsc_arr = None
        if not (
            R_fit is not None
            and Vp_unsc_arr is not None
            and np.all(np.isfinite(Vp_unsc_arr))
        ):
            return s_rows
        R_arr = np.asarray(R_fit, dtype=float)
        Vp_scaled = disp_used * Vp_unsc_arr
        S_final = st.get("_S_final")
        if S_final is not None:
            from .wood._optimizer import _compute_term_tests

            if self._training_weights is not None:
                w_pos = np.asarray(self._training_weights, dtype=float)
                w_pos = w_pos[w_pos > 0.0]
                w_scale = float(np.mean(w_pos)) if w_pos.size else 1.0
            else:
                w_scale = 1.0
            edf_c = np.asarray(st["edof_per_coef"], dtype=float)
            edf1_c = np.asarray(st.get("_edof1_per_coef", edf_c), dtype=float)
            _, stats_all, pvals_all, refs_all = _compute_term_tests(
                np.asarray(self.coef_, dtype=float),
                R_arr,
                np.asarray(S_final, dtype=float),
                Vp_scaled,
                disp_used / w_scale,
                self._coef_slices,
                st.get("_pen_bounds", []),
                edf_c,
                edf1_c,
                -1.0,
                S_unit=st.get("_S_unit"),
                ref_df_override=(
                    None
                    if (st.get("saturated") or st.get("constant_response"))
                    else st.get("ref_df_per_term")
                ),
            )
        else:
            from .wood._tests import wood_test_stat

            stats_all, pvals_all, refs_all = [], [], []
            fallback_ranks = st.get("_term_rank", st["ref_df_per_term"])
            for i, t in enumerate(self._terms):
                tname = type(t).__name__
                if "SplineTerm" not in tname and "TensorTerm" not in tname:
                    stats_all.append(float("nan"))
                    pvals_all.append(float("nan"))
                    refs_all.append(float("nan"))
                    continue
                start, end = self._coef_slices[i]
                X_t = term_R[i] if term_R is not None else R_arr[:, start:end]
                rank_in = float(st["ref_df_per_term"][i])
                if rank_in <= 0.0:
                    rank_in = float(fallback_ranks[i])
                stat_s, p_s, rank_s = wood_test_stat(
                    np.asarray(self.coef_[start:end], dtype=float),
                    X_t,
                    Vp_scaled[start:end, start:end],
                    rank_in,
                    -1.0,
                )
                stats_all.append(float(stat_s))
                pvals_all.append(float(p_s))
                refs_all.append(float(rank_s))
        new_s_rows = []
        for i, t in enumerate(self._terms):
            tname = type(t).__name__
            if "SplineTerm" not in tname and "TensorTerm" not in tname:
                continue
            label = self._term_label(t)
            new_s_rows.append(
                {
                    "term": label,
                    "edf": float(st["edf_per_term"][i]),
                    "ref_df": float(refs_all[i]),
                    "f": float("nan"),
                    "chi_sq": float(stats_all[i]),
                    "stat": float(stats_all[i]),
                    "p_value": float(pvals_all[i]),
                }
            )
        return new_s_rows

    def summary_dict(
        self, freq: bool = False, dispersion: Optional[float] = None
    ) -> Dict[str, Any]:
        """Return structured mgcv-like summary tables and metadata."""
        self._check_fitted()
        st = self.statistics_
        n = int(st["n_samples"])
        residual_df = float(n - float(st["edof"]))
        if dispersion is not None:
            dispersion = _validate_scale(dispersion)

        cov = st.get("Ve") if freq else st.get("cov", st.get("Vp"))
        if cov is None:
            cov = st.get("Vp")
        cov = (
            np.asarray(cov, dtype=float)
            if cov is not None
            else np.eye(len(self.coef_), dtype=float)
        )
        scale_model = float(st["scale"])
        sig2 = scale_model if self._scale_is_var else scale_model**2
        unsc_key = "Ve_unscaled" if (freq or not self._scale_is_var) else "Vp_unscaled"
        cov_unscaled_stored = st.get(unsc_key)
        if cov_unscaled_stored is not None:
            cov_unscaled = np.asarray(cov_unscaled_stored, dtype=float)
        elif sig2 > 0.0:
            cov_unscaled = cov / sig2
        else:
            cov_unscaled = np.full_like(cov, np.nan)
        est_disp = dispersion is None and bool(st.get("scale_estimated", True))
        if dispersion is not None:
            cov_scaled = dispersion * cov_unscaled
            disp_used = dispersion
        else:
            cov_scaled = cov
            disp_used = sig2

        # Default path preserves the exact existing statistics; freq/dispersion
        # recompute tables from the requested covariance/scale.
        recompute = bool(freq or not est_disp)
        se_all = (
            np.sqrt(np.maximum(np.diag(cov_scaled), 0.0))
            if recompute
            else np.asarray(st["se"], dtype=float)
        )
        p_rows, p_terms_rows, s_rows = self._term_rows(
            se_all=se_all,
            cov_scaled=cov_scaled,
            est_disp=est_disp,
            recompute_param_terms=recompute,
        )
        if dispersion is not None:
            s_rows = self._recompute_smooth_tests_for_dispersion(
                st, disp_used, sig2, s_rows
            )

        score_val = float(st.get("score", st["GCV"]))
        method = str(st.get("method", getattr(self, "method", "GCV"))).upper()
        if method == "REML":
            method_label = "-REML"
        elif method == "ML":
            method_label = "-ML"
        elif method == "UBRE":
            method_label = "UBRE"
        else:
            method_label = "GCV"
        p_coeff = np.array([row["estimate"] for row in p_rows], dtype=float)
        p_t = np.array([row["stat"] for row in p_rows], dtype=float)
        p_pv = np.array([row["p_value"] for row in p_rows], dtype=float)
        p_terms_df = np.array([row["df"] for row in p_terms_rows], dtype=float)
        p_terms_chi = np.array([row["chi_sq"] for row in p_terms_rows], dtype=float)
        p_terms_pv = np.array([row["p_value"] for row in p_terms_rows], dtype=float)
        s_edf = np.array([row["edf"] for row in s_rows], dtype=float)
        s_stat = np.array([row["stat"] for row in s_rows], dtype=float)
        s_chi = np.array([row.get("chi_sq", row["stat"]) for row in s_rows], dtype=float)
        s_pv = np.array([row["p_value"] for row in s_rows], dtype=float)
        # Reorder coefficient-vector metadata to mgcv order (parametric first,
        # then smooth blocks) while p_table/pTerms/s_table keep mgcv row order.
        param_indices: List[int] = []
        smooth_indices: List[int] = []
        if getattr(self, "fit_intercept", False):
            param_indices.append(len(self.coef_) - 1)
        for i, t in enumerate(self._terms):
            start, end = self._coef_slices[i]
            tname = type(t).__name__
            if "SplineTerm" in tname or "TensorTerm" in tname:
                smooth_indices.extend(range(start, end))
            else:
                param_indices.extend(range(start, end))
        perm = np.asarray(param_indices + smooth_indices, dtype=int)
        if perm.size == len(self.coef_):
            se_order = se_all[perm]
            cov_scaled_order = cov_scaled[np.ix_(perm, perm)]
            cov_unscaled_order = cov_unscaled[np.ix_(perm, perm)]
        else:
            se_order = se_all
            cov_scaled_order = cov_scaled
            cov_unscaled_order = cov_unscaled
        rank_val = int(
            st.get("optimizer", {}).get("rank", len(self.coef_))
            if isinstance(st.get("optimizer"), dict)
            else len(self.coef_)
        )
        data: Dict[str, Any] = {
            "p_table": p_rows,
            "p_terms_table": p_terms_rows,
            "pTerms_table": p_terms_rows,
            "s_table": s_rows,
            "p_coeff": p_coeff,
            "se": se_order,
            "p_t": p_t,
            "p_pv": p_pv,
            "pTerms_df": p_terms_df,
            "pTerms_chi_sq": p_terms_chi,
            "pTerms_pv": p_terms_pv,
            "edf": s_edf,
            "chi_sq": s_chi,
            "s_pv": s_pv,
            "residual_df": residual_df,
            "m": len(s_rows),
            "scale": disp_used,
            "dispersion": disp_used,
            "r_sq": float(st["r_sq_adj"]),
            "dev_expl": float(st["deviance_explained"]),
            "n": n,
            "formula": self.formula,
            "method": method_label,
            "sp_criterion": score_val,
            "rank": rank_val,
            "np": len(self.coef_),
            "cov_unscaled": cov_unscaled_order,
            "cov_scaled": cov_scaled_order,
            "est_disp": est_disp,
            "freq": bool(freq),
        }
        data["summary"] = self._render_summary(data)
        return data

    def summary_tables(
        self, freq: bool = False, dispersion: Optional[float] = None
    ) -> Dict[str, Any]:
        """Alias for :meth:`summary_dict`."""
        return self.summary_dict(freq=freq, dispersion=dispersion)

    def _render_summary(self, data: Dict[str, Any]) -> str:
        """Render structured summary tables as the human-readable summary string."""
        lines = [
            "",
            "Family: gaussian ",
            "Link function: identity ",
            "",
            f"Formula: {data['formula']}",
            "",
        ]
        p_rows = data["p_table"]
        est_disp = bool(data.get("est_disp", True))
        if p_rows:
            lines.append("Parametric coefficients:")
            if est_disp:
                lines.append("            Estimate Std. Error t value Pr(>|t|)")
            else:
                lines.append("            Estimate Std. Error z value Pr(>|z|)")
            for row in p_rows:
                lines.append(
                    f"{row['name']:11s} {row['estimate']:10.4f} {row['se']:10.4f} "
                    f"{row['stat']:7.3f} {row['p_value']:8.4g}"
                )
            lines.append("")
        s_rows = data["s_table"]
        if s_rows:
            lines.append("Approximate significance of smooth terms:")
            if est_disp:
                lines.append("          edf Ref.df      F p-value")
                for row in s_rows:
                    lines.append(
                        f"{row['term']:9s} {row['edf']:6.2f} {row['ref_df']:6.3f} "
                        f"{row['stat']:6.3f} {row['p_value']:8.4g}"
                    )
            else:
                lines.append("          edf Ref.df Chi.sq p-value")
                for row in s_rows:
                    lines.append(
                        f"{row['term']:9s} {row['edf']:6.2f} {row['ref_df']:6.3f} "
                        f"{row['stat']:6.2f} {row['p_value']:8.4g}"
                    )
            lines.append("")
        scale_val = float(data["scale"])
        if self._scale_is_var:
            scale_lbl = "Scale est."
            scale_disp = scale_val
        else:
            scale_lbl = "Scale est. (sd)"
            scale_disp = (
                float(np.sqrt(max(scale_val, 0.0)))
                if np.isfinite(scale_val)
                else scale_val
            )
        lines.extend(
            [
                f"R-sq.(adj) = {data['r_sq']:.4f}   Deviance explained = {data['dev_expl'] * 100:.1f}%",
                f"{data['method']} = {data['sp_criterion']:10.4f}  {scale_lbl} = {scale_disp:.4f}   n = {data['n']}",
            ]
        )
        if data.get("est_disp", True):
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

    def summary(
        self,
        freq: bool = False,
        dispersion: Optional[float] = None,
        structured: bool = False,
    ) -> Union[str, Dict[str, Any]]:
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
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
    ) -> Tuple[Any, np.ndarray]:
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
        seed: Optional[int] = None,
        plot: bool = False,
        weights: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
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
            offset=offset,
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
