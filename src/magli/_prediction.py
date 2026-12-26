"""Prediction, term evaluation, partial dependence, and interval helpers."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._validation import (
    _extract_table_columns,
    _missing_mask,
    _replace_na_sentinels,
)


class _TermsPrediction(np.ndarray):
    """ndarray of per-term predictions carrying mgcv-like names/constant metadata."""

    names: list[str]
    constant: float | None

    def __new__(cls, arr: np.ndarray, names: list[str], constant: float | None):
        obj = np.asarray(arr).view(cls)
        obj.names = list(names)
        obj.constant = constant
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self.names = getattr(obj, "names", [])
        self.constant = getattr(obj, "constant", None)

    @property
    def columns(self) -> list[str]:
        return self.names


def select_term_indices(
    selection: Any, labels: list[str], *, exclude: bool = False
) -> list[int]:
    """Resolve term labels or 0-based indices from a terms/exclude selection."""
    if selection is None:
        return []
    items = list(selection) if isinstance(selection, (list, tuple, set)) else [selection]
    chosen: list[int] = []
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
        msg = (
            "non-existent exclude terms requested - ignoring"
            if exclude
            else "non-existent terms requested - ignoring"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
    return sorted(set(chosen))


def predict_terms(
    model: Any,
    x_arr: np.ndarray,
    type: str,
    se_fit: bool,
    labels_all: list[str],
    excluded_idx: set[int],
    terms: Any | None,
    cov: np.ndarray | None,
    se_with_mean: bool,
    iterms_type: int | None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate per-term predictions (and optional SEs) in mgcv order."""
    coef, _ = model._fitted_state()
    n = len(x_arr)
    # mgcv orders parametric terms first (formula order), then smooths
    # (formula order); coefficient order in coef_ stays formula order.
    param_idx: list[int] = []
    smooth_idx: list[int] = []
    for j, term in enumerate(model._terms):
        tname = term.__class__.__name__
        if "SplineTerm" in tname or "TensorTerm" in tname:
            smooth_idx.append(j)
        else:
            param_idx.append(j)
    order = param_idx + smooth_idx
    if terms is not None:
        chosen = set(select_term_indices(terms, labels_all))
        if chosen:
            order = [j for j in order if j in chosen]
    if excluded_idx:
        order = [j for j in order if j not in excluded_idx]
    names = [labels_all[j] for j in order]
    constant = float(coef[-1]) if model.fit_intercept else None
    terms_fit = np.zeros((n, len(order)), dtype=float)
    terms_se = np.zeros((n, len(order)), dtype=float) if se_fit else None
    intercept_idx = len(coef) - 1 if model.fit_intercept else None
    cmX: np.ndarray | None = None
    if (
        type == "iterms"
        and se_fit
        and not se_with_mean
        and cov is not None
        and model._training_x is not None
        and any(
            getattr(model._terms[j], "_has_centering_cons", False)
            for j in order
        )
    ):
        X_train = model._build_training_model_matrix()
        cmX = (
            np.mean(X_train, axis=0)
            if X_train.shape[0] > 0
            else np.zeros(len(coef), dtype=float)
        )
        if iterms_type == 2:
            for j_s, t_s in enumerate(model._terms):
                tn_s = t_s.__class__.__name__
                if "SplineTerm" in tn_s or "TensorTerm" in tn_s:
                    s0_s, s1_s = model._coef_slices[j_s]
                    cmX[s0_s:s1_s] = 0.0
    for col, j in enumerate(order):
        term = model._terms[j]
        B_j = term.build_columns(x_arr)
        start, end = model._coef_slices[j]
        terms_fit[:, col] = B_j @ coef[start:end]
        if terms_se is not None:
            if se_with_mean and intercept_idx is not None:
                idx = [*list(range(start, end)), intercept_idx]
                B_aug = np.column_stack([B_j, np.ones((n, 1), dtype=float)])
                cov_sub = (
                    cov[np.ix_(idx, idx)]
                    if cov is not None
                    else np.zeros((len(idx), len(idx)))
                )
                terms_se[:, col] = np.sqrt(
                    np.maximum(np.sum((B_aug @ cov_sub) * B_aug, axis=1), 0.0)
                )
            elif (
                type == "iterms"
                and cmX is not None
                and cov is not None
                and getattr(term, "_has_centering_cons", False)
            ):
                X1 = np.broadcast_to(cmX, (n, len(coef))).copy()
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
    if terms_se is not None:
        return fit_out, _TermsPrediction(terms_se, names, None)
    return fit_out


def predict_aligned(
    model: Any,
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
    """Run prediction on an already-reshaped covariate array."""
    coef, st = model._fitted_state()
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
    for col in model._used_feature_indices():
        if col < x_arr.shape[1]:
            row_missing |= _missing_mask(x_arr[:, col])
    offset_arr: np.ndarray | None = None
    if offset is not None:
        offset_arr = model._validate_explicit_offset(offset, n_orig, allow_nan=True)
        row_missing |= _missing_mask(offset_arr)
    if na_key in ("omit", "exclude") and np.any(row_missing):
        keep = ~row_missing
        x_arr = x_arr[keep]
        if offset_arr is not None:
            offset_arr = offset_arr[keep]
    n = len(x_arr)

    labels_all = [model._term_label(t) for t in model._terms]
    excluded_idx = set(select_term_indices(exclude, labels_all, exclude=True))
    cov = st.get("cov")
    if unconditional:
        vc = st.get("Vc")
        if vc is None:
            warnings.warn(
                "Smoothness uncertainty corrected covariance not available",
                UserWarning,
                stacklevel=2,
            )
        else:
            cov = vc

    if type in ("terms", "iterms"):
        return predict_terms(
            model,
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

    X = model._build_model_matrix(x_arr)
    if excluded_idx:
        X = X.copy()
        for j in excluded_idx:
            s0, s1 = model._coef_slices[j]
            X[:, s0:s1] = 0.0
    if type == "lpmatrix":
        return _TermsPrediction(X, model._lpmatrix_names(labels_all), None)
    formula_offset = (
        model._evaluate_offset(x_arr, allow_nan=True)
        if getattr(model, "_offset_features", None)
        else np.zeros(n, dtype=float)
    )
    lp = X @ coef + formula_offset
    if offset_arr is not None:
        lp = lp + offset_arr
    # Wood's Gaussian models do not have _fam yet; absence keeps the legacy identity path.
    family = getattr(model, "_fam", None)
    response_family = (
        family
        if type == "response" and family is not None and not family.is_gaussian_identity
        else None
    )
    if se_fit:
        se = (
            np.sqrt(np.maximum(np.sum((X @ cov) * X, axis=1), 0.0))
            if cov is not None
            else np.zeros_like(lp)
        )
        if response_family is not None:
            mu = response_family.link.link_inv(lp)
            se_mu = np.abs(response_family.link.dmu_deta(lp)) * se
            return mu, se_mu
        return lp, se
    if response_family is not None:
        return response_family.link.link_inv(lp)
    return lp


def partial_dependence_model(
    model: Any, term_idx: int, x: ArrayLike, se_fit: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate partial contribution of a single term (handling named columns)."""
    model._check_fitted()
    if term_idx < 0 or term_idx >= len(model._terms):
        raise IndexError(
            f"term_idx {term_idx} out of range (0..{len(model._terms) - 1})."
        )
    term = model._terms[term_idx]
    req_cols = list(getattr(term, "features", [getattr(term, "feature", 0)]))
    if getattr(term, "by", None) is not None:
        req_cols.append(term.by)
    if getattr(model, "_uses_named_features", False):
        req_names = [model._bound_columns[c] for c in req_cols]
        sub: np.ndarray | None = None
        if hasattr(x, "columns"):
            sub = _extract_table_columns(x, req_names, allow_series=False)
        elif (
            hasattr(x, "index")
            and not isinstance(x, np.ndarray)
            and np.ndim(x) == 1
        ):
            idx = list(getattr(x, "index"))  # noqa: B009
            if all(n in idx for n in req_names):
                sub = _extract_table_columns(x, req_names, allow_series=True)
            elif len(req_cols) == 1 and (
                getattr(x, "name", None) == req_names[0]
                or not any(isinstance(k, str) for k in idx)
            ):
                return partial_dependence_aligned(
                    model, term_idx, np.asarray(x), se_fit=se_fit
                )
            else:
                _extract_table_columns(x, req_names, allow_series=True)
        if sub is not None:
            n_cols = max(req_cols) + 1
            out_dtype = (
                object if sub.dtype.kind not in ("i", "u", "f", "b") else sub.dtype
            )
            x_full = np.zeros((sub.shape[0], n_cols), dtype=out_dtype)
            for pos, col_idx in enumerate(req_cols):
                x_full[:, col_idx] = sub[:, pos]
            return partial_dependence_aligned(model, term_idx, x_full, se_fit=se_fit)
        x_raw = np.asarray(x)
        if x_raw.ndim == 1 and len(req_cols) == 1:
            return partial_dependence_aligned(model, term_idx, x_raw, se_fit=se_fit)
        raise ValueError(
            "This model uses named column formulas; pass a DataFrame or table-like "
            f"object with '.columns' containing: {', '.join(repr(n) for n in req_names)}."
        )
    return partial_dependence_aligned(model, term_idx, x, se_fit=se_fit)


def partial_dependence_aligned(
    model: Any, term_idx: int, x: ArrayLike, se_fit: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate single-term contribution on an already column-aligned input."""
    coef, st = model._fitted_state()
    x_arr = _replace_na_sentinels(np.asarray(x))
    if x_arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D array, got {x_arr.ndim}D.")
    if x_arr.ndim == 0:
        x_arr = x_arr.reshape(1)
    term = model._terms[term_idx]
    req_cols = list(getattr(term, "features", [getattr(term, "feature", 0)]))
    if getattr(term, "by", None) is not None:
        req_cols.append(term.by)
    if x_arr.ndim == 1:
        if len(req_cols) > 1:
            n_feat = model._required_feature_count() or getattr(
                model, "n_features_in_", max(req_cols) + 1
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
    B_term = term.build_columns(x_arr)
    start, end = model._coef_slices[term_idx]
    contrib = B_term @ coef[start:end]
    if se_fit:
        cov = st.get("cov")
        cov_sub = (
            cov[start:end, start:end]
            if cov is not None
            else np.zeros((end - start, end - start))
        )
        se = np.sqrt(np.maximum(np.sum((B_term @ cov_sub) * B_term, axis=1), 0.0))
        return contrib, se
    return contrib


def compute_intervals(
    model: Any,
    x: ArrayLike,
    width: float,
    prediction: bool,
    offset: ArrayLike | None = None,
) -> np.ndarray:
    """Compute pointwise confidence or prediction intervals."""
    _, st = model._fitted_state()
    if not (0.0 < width < 1.0):
        raise ValueError("width must be strictly between 0 and 1.")
    family = getattr(model, "_fam", None)
    if family is not None and not family.is_gaussian_identity:
        if prediction:
            raise NotImplementedError(
                "prediction intervals are not defined for non-Gaussian families"
            )
        lp, se_fit = model.predict(x, type="link", se_fit=True, offset=offset)
        alpha = (1.0 - width) / 2.0
        use_t = (not model._scale_is_var) and bool(st.get("scale_estimated", True))
        if use_t:
            df = max(float(st["n_samples"]) - float(st["edof"]), 1.0)
            q = stats.t(df=df).ppf(1.0 - alpha)
        else:
            q = stats.norm.ppf(1.0 - alpha)
        bounds = family.link.link_inv(
            np.column_stack([lp - q * se_fit, lp + q * se_fit])
        )
        return np.sort(bounds, axis=1)
    lp, se_fit = model.predict(x, se_fit=True, offset=offset)
    var = se_fit**2
    if prediction:
        s = st["scale"]
        var = var + (s if model._scale_is_var else s**2)

    alpha = (1.0 - width) / 2.0
    df = max(st["n_samples"] - st["edof"], 1.0)
    # mgcv confidence bands (and known-scale prediction intervals) use normal quantiles
    use_norm = model._scale_is_var and (
        not prediction or not st.get("scale_estimated", True)
    )
    dist = stats.norm if use_norm else stats.t(df=df)
    q_lo = dist.ppf(alpha)
    q_hi = dist.ppf(1.0 - alpha)

    se = np.sqrt(np.maximum(var, 0.0))
    return np.column_stack([lp + q_lo * se, lp + q_hi * se])
