"""Backend-agnostic GAM term base class and parametric (factor/linear) terms."""

from __future__ import annotations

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
        B = np.empty((len(col), len(levels)), dtype=float)
        B.fill(np.nan)
        valid = ~missing
        if np.any(valid):
            B_val = (col[valid, None] == levels[None, :]).astype(float)
            unseen = ~np.any(B_val > 0.0, axis=1)
            if np.any(unseen):
                vals = ", ".join(sorted({repr(v) for v in col[valid][unseen]}))
                raise ValueError(
                    f"Unseen level(s) {vals} for factor feature {self.feature}; "
                    f"training levels: {list(levels)}"
                )
            B[valid, :] = B_val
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
