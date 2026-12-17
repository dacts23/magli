"""GAM term classes: spline, tensor, factor, and linear."""

from typing import Dict, List, Optional, Union

import numpy as np

from .._base import (
    _khatri_rao,
    _kron_blocks,
    _kron_sum,
    _pop_alias,
    _require_int,
    _require_nonneg_float,
)
from ._bspline import b_spline_basis
from ._penalty import (
    circular_second_diff_penalty,
    ridge_penalty,
    second_diff_penalty,
    shape_constraint_penalty,
)

_CONSTRAINTS = frozenset({
    None, 'mono_inc', 'mono_dec', 'monotonic_inc', 'monotonic_dec', 'convex', 'concave', 'periodic',
})
_SHAPE_CONSTRAINTS = frozenset({'mono_inc', 'mono_dec', 'convex', 'concave'})


class _Term:
    """Base class for all GAM terms."""

    n_coefs: int = 0

    def compile(self, x: np.ndarray) -> None:
        """One-time setup using training data."""

    def build_penalties(self) -> List[np.ndarray]:
        return []


class _SplineTerm(_Term):
    """Univariate penalised B-spline smooth term."""

    __slots__ = (
        'feature', 'n_splines', 'lam', 'spline_order',
        '_edge_knots', 'constraint', 'n_coefs',
    )

    def __init__(
        self,
        feature: int,
        n_splines: int = 10,
        lam: float = 1.0,
        spline_order: int = 3,
        constraint: Optional[str] = None,
    ) -> None:
        if constraint in ('monotonic_inc', 'monotonic_dec'):
            constraint = 'mono_inc' if constraint == 'monotonic_inc' else 'mono_dec'
        if constraint not in _CONSTRAINTS:
            raise ValueError(
                f"Unknown constraint '{constraint}'. "
                f"Choose from: {sorted(c for c in _CONSTRAINTS if c is not None)}."
            )
        spline_order = _require_int(spline_order, "spline_order")
        n_splines = _require_int(n_splines, "n_splines")
        if spline_order < 1:
            raise ValueError("spline_order must be >= 1.")
        lam = _require_nonneg_float(lam, "lam")
        min_k = (2 * spline_order) if constraint == 'periodic' else (spline_order + 1)
        if n_splines < min_k:
            raise ValueError(
                f"n_splines ({n_splines}) must be at least {min_k} "
                f"for spline_order ({spline_order})"
                + (" with periodic constraint." if constraint == 'periodic' else ".")
            )
        self.feature = int(feature)
        self.n_splines = n_splines
        self.lam = lam
        self.spline_order = spline_order
        self.constraint = constraint
        self.n_coefs = (
            n_splines - spline_order
            if constraint == 'periodic'
            else n_splines
        )
        self._edge_knots: Optional[np.ndarray] = None

    def compile(self, x: np.ndarray) -> None:
        col = np.asarray(x[:, self.feature], dtype=float).ravel()
        self._edge_knots = np.array([col.min(), col.max()])

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        return b_spline_basis(
            np.asarray(x[:, self.feature], dtype=float),
            self.n_splines,
            self.spline_order,
            self._edge_knots,  # type: ignore[arg-type]
            periodic=self.constraint == 'periodic',
        )

    def build_penalty(self, lam: Optional[float] = None) -> np.ndarray:
        l = lam if lam is not None else self.lam
        K_eff = self.n_coefs
        if self.constraint == 'periodic':
            return circular_second_diff_penalty(K_eff, l)
        return second_diff_penalty(K_eff, l)

    @property
    def has_shape_constraint(self) -> bool:
        return self.constraint in _SHAPE_CONSTRAINTS

    def build_constraint_penalty(
        self, coef_sub: np.ndarray, weight_scale: float = 1.0
    ) -> np.ndarray:
        if self.constraint in _SHAPE_CONSTRAINTS:
            return shape_constraint_penalty(
                coef_sub,
                self.constraint,
                lam_con=1e9 * weight_scale,
                l2_con=1e-3 * weight_scale,
            )
        return np.zeros((self.n_coefs, self.n_coefs))

    def penalty_bases(self) -> List[np.ndarray]:
        return [self.build_penalty(1.0)]


class _TensorTerm(_Term):
    """Tensor-product B-spline interaction term (2+D)."""

    __slots__ = (
        'features', 'd', 'n_splines_per', 'lam_per', 'lam',
        'spline_order', 'spline_order_per', '_edge_knots', 'n_coefs',
    )

    def __init__(
        self,
        features: List[int],
        n_splines: Union[int, List[int]] = 5,
        lam: Union[float, List[float]] = 1.0,
        spline_order: Union[int, List[int]] = 3,
    ) -> None:
        self.features = [int(f) for f in features]
        self.d = len(self.features)
        if self.d < 2:
            raise ValueError("Tensor term requires at least 2 features.")

        if isinstance(spline_order, (int, np.integer)) and not isinstance(spline_order, bool):
            self.spline_order_per = [int(spline_order)] * self.d
        elif isinstance(spline_order, (list, tuple, np.ndarray)):
            if len(spline_order) != self.d:
                raise ValueError(
                    f"spline_order length ({len(spline_order)}) must match "
                    f"number of features ({self.d})."
                )
            self.spline_order_per = [_require_int(v, "spline_order") for v in spline_order]
        else:
            self.spline_order_per = [_require_int(spline_order, "spline_order")] * self.d
        if any(o < 1 for o in self.spline_order_per):
            raise ValueError("spline_order must be >= 1.")

        if isinstance(n_splines, (int, np.integer)) and not isinstance(n_splines, bool):
            self.n_splines_per = [int(n_splines)] * self.d
        elif isinstance(n_splines, (list, tuple, np.ndarray)):
            if len(n_splines) != self.d:
                raise ValueError(
                    f"n_splines length ({len(n_splines)}) must match "
                    f"number of features ({self.d})."
                )
            self.n_splines_per = [_require_int(v, "n_splines") for v in n_splines]
        else:
            self.n_splines_per = [_require_int(n_splines, "n_splines")] * self.d

        if any(k <= o for k, o in zip(self.n_splines_per, self.spline_order_per)):
            raise ValueError(
                f"n_splines ({self.n_splines_per}) must be greater than spline_order ({self.spline_order_per})."
            )

        if isinstance(lam, (int, float, np.number)) and not isinstance(lam, bool):
            self.lam_per = [_require_nonneg_float(lam, "lam")] * self.d
        elif isinstance(lam, (list, tuple, np.ndarray)):
            if len(lam) != self.d:
                raise ValueError(
                    f"lam length ({len(lam)}) must match "
                    f"number of features ({self.d})."
                )
            self.lam_per = [_require_nonneg_float(v, "lam") for v in lam]
        else:
            self.lam_per = [_require_nonneg_float(lam, "lam")] * self.d

        self.lam = self.lam_per[0]
        self.spline_order = self.spline_order_per[0]
        self.n_coefs = int(np.prod(self.n_splines_per))
        self._edge_knots: List[np.ndarray] = []

    def compile(self, x: np.ndarray) -> None:
        cols = np.asarray(x[:, self.features], dtype=float)
        self._edge_knots = [
            np.array([cols[:, i].min(), cols[:, i].max()]) for i in range(self.d)
        ]

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        cols = np.asarray(x[:, self.features], dtype=float)
        return _khatri_rao([
            b_spline_basis(
                cols[:, i],
                self.n_splines_per[i],
                self.spline_order_per[i],
                self._edge_knots[i],
            )
            for i in range(self.d)
        ])

    def build_penalty(self, lam: Optional[List[float]] = None) -> np.ndarray:
        lams = lam if lam is not None else self.lam_per
        if isinstance(lams, (int, float)):
            lams = [float(lams)] * self.d
        return _kron_sum([
            second_diff_penalty(self.n_splines_per[i], lams[i])
            for i in range(self.d)
        ])

    def penalty_bases(self) -> List[np.ndarray]:
        S_list = [second_diff_penalty(sz, 1.0) for sz in self.n_splines_per]
        return _kron_blocks(S_list)


class _FactorTerm(_Term):
    """Categorical / factor term with one-hot or dummy encoding."""

    __slots__ = ('feature', 'lam', 'coding', '_levels', 'n_coefs')

    def __init__(
        self,
        feature: int,
        lam: float = 1.0,
        coding: str = 'one-hot',
    ) -> None:
        if coding not in ('one-hot', 'dummy'):
            raise ValueError(
                f"Unknown coding '{coding}'. Choose 'one-hot' or 'dummy'."
            )
        lam = _require_nonneg_float(lam, "lam")
        self.feature = int(feature)
        self.lam = lam
        self.coding = coding
        self._levels: Optional[np.ndarray] = None
        self.n_coefs = 0

    def compile(self, x: np.ndarray) -> None:
        self._levels = np.unique(np.asarray(x[:, self.feature]).ravel())
        self.n_coefs = (
            len(self._levels)
            if self.coding == 'one-hot'
            else len(self._levels) - 1
        )
        if self.n_coefs <= 0:
            raise ValueError(
                f"Factor term feature {self.feature} requires at least 2 levels "
                f"for dummy coding (got {len(self._levels)})."
            )

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        if self._levels is None:
            self.compile(x)
        col = np.asarray(x[:, self.feature]).ravel()
        B = (col[:, None] == self._levels[None, :]).astype(float)
        return B[:, 1:] if self.coding == 'dummy' else B

    def build_penalty(self, lam: Optional[float] = None) -> np.ndarray:
        return ridge_penalty(self.n_coefs, lam if lam is not None else self.lam)

    def penalty_bases(self) -> List[np.ndarray]:
        return [np.eye(self.n_coefs)]


class _LinearTerm(_Term):
    """Linear (unpenalised by default) term."""

    __slots__ = ('feature', 'lam', 'n_coefs')

    def __init__(self, feature: int, lam: float = 0.0) -> None:
        lam = _require_nonneg_float(lam, "lam")
        self.feature = int(feature)
        self.lam = lam
        self.n_coefs = 1

    def build_columns(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x[:, self.feature], dtype=float).ravel().reshape(-1, 1)

    def build_penalty(self, lam: Optional[float] = None) -> np.ndarray:
        return np.array([[lam if lam is not None else self.lam]], dtype=float)

    def penalty_bases(self) -> List[np.ndarray]:
        return [np.array([[1.0]])]


def instantiate_terms(
    configs: List[Dict],
    spline_order: int,
) -> List[_Term]:
    """Create term objects from parsed config dicts."""
    terms: List[_Term] = []
    for cfg in configs:
        t = cfg['type']
        feats = cfg['features']
        kw = dict(cfg['kwargs'])

        if t == 's':
            term_order = kw.pop('spline_order', spline_order)
            k_val = _pop_alias(kw, 'n_splines', 'k')
            lam_val = _pop_alias(kw, 'lam', 'sp')
            terms.append(_SplineTerm(
                feats[0],
                k_val if k_val is not None else 10,
                lam_val if lam_val is not None else 1.0,
                term_order,
                constraint=kw.pop('constraint', None),
            ))
        elif t == 'te':
            term_order = kw.pop('spline_order', spline_order)
            k_val = _pop_alias(kw, 'n_splines', 'k')
            lam_val = _pop_alias(kw, 'lam', 'sp')
            terms.append(_TensorTerm(
                feats,
                k_val if k_val is not None else 5,
                lam_val if lam_val is not None else 1.0,
                term_order,
            ))
        elif t == 'f':
            lam_val = _pop_alias(kw, 'lam', 'sp')
            terms.append(_FactorTerm(
                feats[0],
                lam_val if lam_val is not None else 1.0,
                kw.pop('coding', 'one-hot'),
            ))
        elif t == 'l':
            lam_val = _pop_alias(kw, 'lam', 'sp')
            terms.append(_LinearTerm(
                feats[0],
                lam_val if lam_val is not None else 0.0,
            ))
        elif t == 'ti':
            raise ValueError("ti() is only supported by magli.wood.GAMCore.")
        else:
            raise ValueError(f"Unknown term type: {t}")

        if kw:
            raise ValueError(
                f"Unrecognised kwargs for {t}(): {list(kw.keys())}"
            )
    return terms
