"""Backend-agnostic GAM term base class and parametric (factor/linear) terms."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._validation import _missing_mask, _require_nonneg_float


class _Term:
    """Base class for all GAM terms."""

    n_coefs: int = 0

    def compile(self, x: np.ndarray) -> None:
        """One-time setup using training data."""

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def build_penalties(self) -> list[np.ndarray]:
        return []


class _FactorTerm(_Term):
    """Categorical / factor term with one-hot or dummy encoding."""

    __slots__ = ("_levels", "coding", "feature", "full_levels", "lam", "n_coefs")

    def __init__(
        self,
        feature: int,
        lam: float = 1.0,
        coding: str = "one-hot",
        full_levels: bool = False,
    ) -> None:
        if coding not in ("one-hot", "dummy"):
            raise ValueError(
                f"Unknown coding '{coding}'. Choose 'one-hot' or 'dummy'."
            )
        lam = _require_nonneg_float(lam, "lam")
        self.feature = int(feature)
        self.lam = lam
        self.coding = coding
        self.full_levels = bool(full_levels)
        self._levels: np.ndarray | None = None
        self.n_coefs = 0

    def compile(self, x: np.ndarray) -> None:
        raw = np.asarray(x[:, self.feature]).ravel()
        try:
            levels = np.unique(raw)
        except TypeError as exc:
            raise ValueError(
                f"Factor term feature {self.feature} contains mixed or "
                "unorderable types; use a uniformly typed categorical column."
            ) from exc
        self._levels = levels
        self.n_coefs = (
            len(levels)
            if (self.coding == "one-hot" or self.full_levels)
            else len(levels) - 1
        )
        if self.n_coefs <= 0:
            raise ValueError(
                f"Factor term feature {self.feature} requires at least 2 levels "
                f"for dummy coding (got {len(levels)})."
            )

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        if self._levels is None:
            self.compile(x)
        levels = self._levels
        assert levels is not None
        col = np.asarray(x[:, self.feature]).ravel()
        missing = _missing_mask(col)
        B = np.zeros((len(col), len(levels)), dtype=float)
        if np.any(missing):
            B[missing, :] = np.nan
        valid_rows = np.flatnonzero(~missing)
        if valid_rows.size:
            valid_vals = col[valid_rows]
            # Homogeneous non-object dtypes with matching kind use O(n log L) searchsorted.
            if (
                valid_vals.dtype != object
                and levels.dtype != object
                and valid_vals.dtype.kind == levels.dtype.kind
            ):
                pos = np.searchsorted(levels, valid_vals)
                in_bounds = pos < len(levels)
                safe_pos = np.where(in_bounds, pos, 0)
                matched = in_bounds & (levels[safe_pos] == valid_vals)
                if not np.all(matched):
                    vals = ", ".join(sorted({repr(v) for v in valid_vals[~matched]}))
                    raise ValueError(
                        f"Unseen level(s) {vals} for factor feature {self.feature}; "
                        f"training levels: {list(levels)}"
                    )
                B[valid_rows, safe_pos] = 1.0
            else:
                level_map: dict[tuple[bool, Any], int] = {
                    (isinstance(lv, (bool, np.bool_)), lv): j for j, lv in enumerate(levels)
                }
                idx = np.empty(valid_rows.size, dtype=int)
                unseen_vals: set[str] = set()
                for i, v in enumerate(valid_vals):
                    key = (isinstance(v, (bool, np.bool_)), v)
                    j = level_map.get(key)
                    if j is None:
                        unseen_vals.add(repr(v))
                    else:
                        idx[i] = j
                if unseen_vals:
                    raise ValueError(
                        f"Unseen level(s) {', '.join(sorted(unseen_vals))} for factor feature "
                        f"{self.feature}; training levels: {list(levels)}"
                    )
                B[valid_rows, idx] = 1.0
        return B[:, 1:] if (self.coding == "dummy" and not self.full_levels) else B

    def build_penalty(self, lam: float | None = None) -> np.ndarray:
        val = lam if lam is not None else self.lam
        return val * np.eye(self.n_coefs)

    def penalty_bases(self) -> list[np.ndarray]:
        return [np.eye(self.n_coefs)]


class _LinearTerm(_Term):
    """Linear (unpenalised by default) term."""

    __slots__ = ("feature", "lam", "n_coefs")

    def __init__(self, feature: int, lam: float = 0.0) -> None:
        lam = _require_nonneg_float(lam, "lam")
        self.feature = int(feature)
        self.lam = lam
        self.n_coefs = 1

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x[:, self.feature], dtype=float).ravel().reshape(-1, 1)

    def build_penalty(self, lam: float | None = None) -> np.ndarray:
        return np.array([[lam if lam is not None else self.lam]], dtype=float)

    def penalty_bases(self) -> list[np.ndarray]:
        return [np.array([[1.0]])]


def _is_smooth_term(term: object) -> bool:
    """Return True when a compiled term is a spline or tensor smooth."""
    tname = type(term).__name__
    return "SplineTerm" in tname or "TensorTerm" in tname
