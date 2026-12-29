"""Shared input, parameter, table, and weight validation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_WOOD_METHOD_ALIASES = {
    "REML": "REML",
    "ML": "ML",
    "P-REML": "P-REML",
    "P-ML": "P-ML",
    "GCV.CP": "GCV.CP",
    "GCV": "GCV.CP",
}


def _resolve_weights_arg(
    weights: ArrayLike | None, sample_weight: ArrayLike | None
) -> ArrayLike | None:
    """Return weights or sample_weight, raising if both are supplied."""
    if weights is not None and sample_weight is not None:
        raise ValueError("Specify only one of 'weights' or 'sample_weight', not both.")
    return weights if weights is not None else sample_weight


def _bind_named_configs(
    configs: list[dict[str, Any]], raw_offset_features: list[Any]
) -> tuple[bool, list[str], list[dict[str, Any]], list[int]]:
    """Map string column names in parsed formula configs to 0-based indices."""
    names: list[str] = []
    seen: dict[str, int] = {}

    def _reg(ref: Any) -> Any:
        if isinstance(ref, str):
            if ref not in seen:
                seen[ref] = len(names)
                names.append(ref)
            return seen[ref]
        return int(ref)

    has_named = (
        any(isinstance(f, str) for f in raw_offset_features)
        or any(isinstance(f, str) for cfg in configs for f in cfg["features"])
        or any(isinstance(cfg["kwargs"].get("by"), str) for cfg in configs)
        or any(isinstance(cfg["kwargs"].get("fs_factor"), str) for cfg in configs)
    )
    if not has_named:
        return False, [], configs, [int(f) for f in raw_offset_features]

    resolved_configs: list[dict[str, Any]] = []
    for cfg in configs:
        kw = dict(cfg["kwargs"])
        feats = [_reg(f) for f in cfg["features"]]
        if isinstance(kw.get("by"), str):
            kw["by"] = _reg(kw["by"])
        if isinstance(kw.get("fs_factor"), str):
            kw["fs_factor"] = _reg(kw["fs_factor"])
        resolved_configs.append({"type": cfg["type"], "features": feats, "kwargs": kw})
    resolved_offsets = [_reg(f) for f in raw_offset_features]
    return True, names, resolved_configs, resolved_offsets


def _replace_na_sentinels(arr: np.ndarray) -> np.ndarray:
    """Replace pandas NAType/NaTType sentinels in object arrays with np.nan."""
    if arr.dtype == object and any(_is_na_sentinel(v) for v in arr.flat):
        return np.array(
            [np.nan if _is_na_sentinel(v) else v for v in arr.flat],
            dtype=object,
        ).reshape(arr.shape)
    return arr


def _check_unique_keys(keys: list[Any], names: list[str]) -> None:
    """Raise ValueError if any required key is missing or duplicated."""
    missing = [n for n in names if n not in keys]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(repr(n) for n in missing)}."
        )
    dups = [n for n in names if keys.count(n) > 1]
    if dups:
        raise ValueError(
            f"Ambiguous duplicate column name(s): {', '.join(repr(n) for n in dups)}."
        )


def _extract_table_columns(
    x: Any, names: list[str], *, allow_series: bool = True
) -> np.ndarray:
    """Extract ordered columns from a DataFrame/table (.columns) or 1-row Series (.index)."""
    if hasattr(x, "columns"):
        _check_unique_keys(list(x.columns), names)
        col_arrays = [np.asarray(x[n]) for n in names]
        if col_arrays and len(col_arrays[0]) == 0:
            return np.empty((0, len(col_arrays)), dtype=float)
        if any(a.dtype.kind not in ("i", "u", "f") for a in col_arrays):
            out = np.empty((len(col_arrays[0]), len(col_arrays)), dtype=object)
            for j, a in enumerate(col_arrays):
                out[:, j] = a
            return out
        return np.column_stack(col_arrays)

    if (
        allow_series
        and hasattr(x, "index")
        and not isinstance(x, np.ndarray)
        and np.ndim(x) == 1
    ):
        _check_unique_keys(list(x.index), names)
        vals = [x[n] for n in names]
        if any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.number))
            or _is_na_sentinel(v)
            for v in vals
        ):
            out = np.empty((1, len(vals)), dtype=object)
            out[0, :] = [np.nan if _is_na_sentinel(v) else v for v in vals]
            return out
        return np.asarray([vals])

    raise ValueError(
        "This model uses named column formulas; pass a DataFrame or table-like "
        f"object with '.columns' containing: {', '.join(repr(n) for n in names)}."
    )


def _pop_alias(kw: dict[str, Any], primary: str, alias: str, default: Any = None) -> Any:
    """Pop either primary or alias from kw, raising ValueError if both are present."""
    if primary in kw and alias in kw:
        raise ValueError(f"Specify only one of '{primary}' or '{alias}', not both.")
    return kw.pop(primary) if primary in kw else kw.pop(alias, default)


def _resolve_lingam_params(
    n_splines: int | None,
    k: int | None,
    lam: float | None,
    sp: float | None,
    spline_order: int,
    *,
    default_lam: float | None,
) -> tuple[int, float | None, int]:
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


def _active_x(x: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """Return rows of x with positive observation weights."""
    return x[weights > 0] if (weights is not None and np.any(weights == 0)) else x


def _is_na_sentinel(v: Any) -> bool:
    """Return True for pandas NAType/NaTType sentinels without importing pandas."""
    return type(v).__name__ in ("NAType", "NaTType")


def _is_missing_scalar(v: Any) -> bool:
    """Return True for None, pandas NA sentinels, or non-finite floats."""
    return (
        v is None
        or _is_na_sentinel(v)
        or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
    )


def _missing_mask(values: np.ndarray) -> np.ndarray:
    """Boolean mask for None/NA/NaN/inf values in numeric or object arrays."""
    arr = np.asarray(values)
    if arr.dtype.kind in ("i", "u", "b", "U", "S"):
        return np.zeros(arr.shape, dtype=bool)
    if arr.dtype.kind in ("f", "c"):
        return ~np.isfinite(arr)
    return np.array([_is_missing_scalar(v) for v in arr], dtype=bool)


def _is_factor_column(col: np.ndarray, *, table_is_cat: bool = False) -> bool:
    """Return True when a column should be treated as a categorical factor."""
    if table_is_cat:
        return True
    arr = np.asarray(col)
    if arr.dtype.kind in ("b", "U", "S", "T"):
        return True
    if arr.dtype == object:
        for v in arr:
            if _is_missing_scalar(v):
                continue
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.number)
            ):
                return True
    return False


def _detect_table_cat_cols(x: Any, col_names: list[Any] | None = None) -> set[int]:
    """Return column indices whose table dtype is categorical, bool, or string."""
    if not (hasattr(x, "columns") and hasattr(x, "dtypes")):
        return set()
    names = col_names if col_names is not None else list(x.columns)
    dtypes = x.dtypes
    has_iloc = hasattr(dtypes, "iloc")
    cats: set[int] = set()
    for idx, name in enumerate(names):
        if has_iloc and col_names is None:
            dt = dtypes.iloc[idx]
        elif name in dtypes:
            dt = dtypes[name]
            if hasattr(dt, "iloc"):
                dt = dt.iloc[0]
        else:
            continue
        if (
            hasattr(dt, "categories")
            or getattr(dt, "kind", None) in ("b", "U", "S", "T")
            or getattr(dt, "name", "") in ("string", "str", "boolean")
            or type(dt).__name__ in ("StringDtype", "BooleanDtype")
        ):
            cats.add(idx)
    return cats


def _require_int(val: Any, name: str) -> int:
    """Validate and coerce an integer parameter, rejecting bools and floats."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}.")
    return int(val)


def _normalize_wood_method(method: Any) -> str:
    """Normalize Wood smoothing-selection method aliases and reject unsupported methods."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method must be a non-empty string ('REML' or 'GCV.Cp').")
    key = method.strip().upper()
    if key in _WOOD_METHOD_ALIASES:
        return _WOOD_METHOD_ALIASES[key]
    if key in ("FREML", "NCV", "UBRE", "GACV.CP"):
        raise ValueError(
            f"Unknown method '{method}': not implemented in magli; "
            "choose 'REML', 'ML', 'P-REML', 'P-ML', or 'GCV.Cp'."
        )
    raise ValueError(
        f"Unknown method '{method}'. Choose 'REML', 'ML', 'P-REML', 'P-ML', "
        "or 'GCV.Cp' ('GCV' is accepted as an alias for 'GCV.Cp')."
    )


def _require_pos_float(val: Any, msg: str) -> float:
    """Validate and coerce a finite positive real float, rejecting bools/complex."""
    if isinstance(
        val, (bool, np.bool_, complex, np.complexfloating)
    ) or not isinstance(val, (int, float, np.number)):
        raise ValueError(msg)
    out = float(val)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(msg)
    return out


def _validate_gamma(gamma: Any) -> float:
    """Validate positive finite GCV/REML inflation multiplier, rejecting bools/complex."""
    return _require_pos_float(gamma, "gamma must be finite and positive.")


def _validate_scale(scale: Any) -> float | None:
    """Validate optional known residual variance scale."""
    if scale is None:
        return None
    return _require_pos_float(scale, "scale must be finite and positive when supplied.")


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
    if isinstance(val, (bool, complex, np.complexfloating)) or not isinstance(
        val, (int, float, np.number)
    ):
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
    seq_types: tuple[type, ...] = (list, tuple, np.ndarray),
) -> list[Any]:
    """Expand a scalar or length-d sequence parameter into a per-axis list."""
    if isinstance(val, seq_types) and not (isinstance(val, np.ndarray) and val.ndim == 0):
        seq = list(val)  # type: ignore[call-overload]
        if len(seq) != d:
            raise ValueError(
                f"{name} length ({len(seq)}) must match number of features ({d})."
            )
        return [coerce(v) for v in seq] if coerce is not None else seq
    item = coerce(val) if coerce is not None else val
    return [item] * d


def _iter_1d(val: Any) -> list[Any]:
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
    weights: ArrayLike | None, n: int
) -> np.ndarray | None:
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


def _validate_y(y: ArrayLike, *, allow_2col: bool = False) -> np.ndarray:
    """Validate and return 1D finite real response array (or ``(n, 2)`` when ``allow_2col``)."""
    if np.iscomplexobj(y):
        raise ValueError("Input data must be real-valued, not complex.")
    try:
        y_raw = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input data must be real-valued numeric data.") from exc
    if allow_2col and y_raw.ndim == 2 and y_raw.shape[1] == 2:
        if not np.all(np.isfinite(y_raw)):
            raise ValueError("Input data contains NaN or infinity.")
        return y_raw
    if y_raw.ndim > 2 or (y_raw.ndim == 2 and y_raw.shape[1] != 1):
        raise ValueError(
            f"y must be 1D (or column vector of shape (n, 1)), got shape {y_raw.shape}."
        )
    y_arr = y_raw.ravel()
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Input data contains NaN or infinity.")
    return y_arr


def _validate_xyw(
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    allow_2col: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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
            if col.dtype.kind in ("U", "S", "T"):
                continue
            if col.dtype.kind in ("M", "m"):
                if np.any(np.isnat(col)):
                    raise ValueError("Input data contains NaN or infinity.")
                continue
            try:
                col_float = np.asarray(col, dtype=float)
            except (ValueError, TypeError):
                if any(isinstance(v, (complex, np.complexfloating)) for v in col):
                    raise ValueError("Input data must be real-valued, not complex.") from None
                if any(_is_missing_scalar(v) for v in col):
                    raise ValueError("Input data contains None, NaN, or infinity.") from None
                continue
            if not np.all(np.isfinite(col_float)):
                raise ValueError("Input data contains NaN or infinity.")
    y_arr = _validate_y(y, allow_2col=allow_2col)
    if len(x_arr) != len(y_arr):
        raise ValueError(
            f"x length ({len(x_arr)}) must match y length ({len(y_arr)})."
        )
    w_arr = _validate_weights(weights, len(y_arr))
    return x_arr, y_arr, w_arr
