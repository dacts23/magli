"""Single-term penalised B-spline GAM (Eilers & Marx backend)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._plotting import plot_lingam_decomposition
from .._validation import (
    _check_univariate_x,
    _iter_1d,
    _require_bool,
    _require_int,
    _require_nonneg_float,
    _resolve_lingam_params,
)
from ._gam import GAMCore
from ._terms import _SplineTerm


class LinGAM(GAMCore):
    r"""Single-term Penalized B-spline GAM (Eilers & Marx backend).

    Fits univariate P-spline models :math:`y = \beta_0 + f(x) + \epsilon` using
    uniform B-spline bases, discrete difference penalties :math:`D_d`, and
    optional active-set shape constraints (monotonicity, convexity).

    Parameters
    ----------
    n_splines : int, default=10
        Number of evenly spaced B-spline basis functions.
    lam : float, default=1.0
        Smoothing parameter :math:`\lambda \ge 0`. After :meth:`fit` or
        :meth:`gridsearch`, the ``lam`` property returns the active value;
        assigning a new ``lam`` resets the fitted state.
    spline_order : int, default=3
        Degree of the B-spline polynomial basis (3 = cubic B-splines).
    constraint : {None, 'periodic', 'monotonic_inc', 'monotonic_dec', 'convex', 'concave'}, default=None
        Shape constraint enforced via active-set asymmetric difference penalties.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept.

    Notes
    -----
    ``LinGAM`` is univariate (one covariate); use :class:`GAMCore` for
    multi-term or multi-feature models.
    """

    _store_design_matrix = True

    def __init__(
        self,
        n_splines: int | None = None,
        lam: float | None = None,
        spline_order: int = 3,
        constraint: str | None = None,
        k: int | None = None,
        sp: float | None = None,
        fit_intercept: bool = True,
        family: str = "gaussian",
        link: str | None = None,
    ) -> None:
        n_splines_val, lam_f, spline_order_val = _resolve_lingam_params(
            n_splines, k, lam, sp, spline_order, default_lam=1.0
        )
        fit_intercept = _require_bool(fit_intercept, "fit_intercept", allow_int01=True)
        super().__init__(
            f"s(0, n_splines={n_splines_val}, lam={lam_f!r}, constraint={constraint!r})",
            spline_order=spline_order_val,
            fit_intercept=fit_intercept,
            family=family,
            link=link,
        )
        self._init_params = {
            "n_splines": n_splines,
            "lam": lam,
            "spline_order": spline_order,
            "constraint": constraint,
            "k": k,
            "sp": sp,
            "fit_intercept": fit_intercept,
            "family": family,
            "link": link,
        }

    @property
    def formula(self) -> str:
        return (
            f"s(0, n_splines={self.n_splines}, lam={self.lam!r}, "
            f"constraint={self.constraint!r})"
        )

    @formula.setter
    def formula(self, _val: str) -> None:
        pass

    @property
    def _term(self) -> _SplineTerm:
        return self._terms[0]  # type: ignore[return-value]

    @property
    def n_splines(self) -> int:
        return self._term.n_splines

    @n_splines.setter
    def n_splines(self, val: int) -> None:
        val = _require_int(val, "n_splines")
        min_k = (
            (2 * self.spline_order)
            if self.constraint == "periodic"
            else (self.spline_order + 1)
        )
        if val < min_k:
            raise ValueError(
                f"n_splines ({val}) must be at least {min_k} "
                f"for spline_order ({self.spline_order})."
            )
        if val != self._term.n_splines:
            self._clear_fit_state()
            self._term._edge_knots = None
        self._term.n_splines = val
        self._term.n_coefs = (
            val - self.spline_order
            if self.constraint == "periodic"
            else val
        )
        self._term_configs[0]["kwargs"]["n_splines"] = val
        if hasattr(self, "_init_params"):
            key = "k" if self._init_params.get("k") is not None else "n_splines"
            self._init_params[key] = val

    k = n_splines

    @property
    def lam(self) -> float:
        """Active smoothing parameter (updated by gridsearch); setter resets fit state."""
        return self._term.lam

    @lam.setter
    def lam(self, val: float) -> None:
        val = _require_nonneg_float(val, "lam")
        if val != self._term.lam:
            self._clear_fit_state()
            self._term._edge_knots = None
        self._term.lam = val
        self._term_configs[0]["kwargs"]["lam"] = val
        if hasattr(self, "_init_params"):
            key = "sp" if self._init_params.get("sp") is not None else "lam"
            self._init_params[key] = val

    sp = lam

    @property
    def constraint(self) -> str | None:
        return self._term.constraint

    @property
    def n_coefs(self) -> int:
        """Effective number of spline coefficients (reduced for periodic)."""
        return self._term.n_coefs

    @property
    def edge_knots_(self) -> np.ndarray | None:
        return self._term._edge_knots

    @property
    def design_matrix_(self) -> np.ndarray | None:
        return self._design_matrix_

    @property
    def knots_(self) -> np.ndarray | None:
        ek = self.edge_knots_
        if ek is None:
            return None
        scale = (ek[1] - ek[0]) or 1.0
        return (
            np.linspace(0.0, 1.0, 1 + self.n_splines - self.spline_order)
            * scale
            + ek[0]
        )

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        cons = f", constraint='{self.constraint}'" if self.constraint else ""
        return (
            f"LinGAM(n_splines={self.n_splines}, lam={self.lam:.4g}, "
            f"spline_order={self.spline_order}{cons}) [{status}]"
        )

    def _diagnostics_title(self) -> str:
        cons = f", constraint='{self.constraint}'" if self.constraint else ""
        return f"LinGAM Diagnostics (K={self.n_splines}, lam={self.lam:.4f}{cons})"

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> LinGAM:
        _check_univariate_x(x)
        super().fit(x, y, weights=weights, offset=offset, sample_weight=sample_weight)
        return self

    def predict(
        self,
        x: ArrayLike,
        type: str = "response",
        se_fit: bool = False,
        **kwargs,
    ):
        _check_univariate_x(x)
        return super().predict(x, type=type, se_fit=se_fit, **kwargs)

    def predict_proba(
        self,
        x: ArrayLike,
        *,
        offset: ArrayLike | None = None,
        na_action: str = "pass",
    ) -> np.ndarray:
        _check_univariate_x(x)
        return super().predict_proba(x, offset=offset, na_action=na_action)

    def posterior_samples(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().posterior_samples(x, *args, **kwargs)

    def simultaneous_intervals(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().simultaneous_intervals(x, *args, **kwargs)

    def simulate(self, x: ArrayLike, *args: Any, **kwargs: Any) -> np.ndarray:
        _check_univariate_x(x)
        return super().simulate(x, *args, **kwargs)

    def partial_dependence(
        self, term_idx: int, x: ArrayLike, se_fit: bool = False
    ):
        _check_univariate_x(x)
        return super().partial_dependence(term_idx, x, se_fit=se_fit)

    def gridsearch(  # type: ignore[override]  # univariate LinGAM narrows GAMCore signature
        self,
        x: ArrayLike,
        y: ArrayLike,
        lam: ArrayLike | None = None,
        n_splines: ArrayLike | None = None,
        gamma: float = 1.4,
        n_jobs: int = 1,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> LinGAM:
        r"""Tune smoothing parameter `lam` and basis count `n_splines` via GCV grid search.

        The Eilers-Marx backend always ranks candidates by GCV.

        Parameters
        ----------
        x : array_like of shape (n_samples,) or (n_samples, 1)
            Covariate values.
        y : array_like of shape (n_samples,)
            Response values.
        lam : array_like of float, optional
            Candidate smoothing parameter values. Default is log-spaced grid.
        n_splines : array_like of int, optional
            Candidate spline counts.
        gamma : float, default=1.4
            GCV inflation multiplier.
        n_jobs : int, default=1
            Number of parallel threads for grid evaluation.
        weights : array_like of shape (n_samples,), optional
            Observation weights.
        sample_weight : array_like of shape (n_samples,), optional
            Alias for ``weights`` for scikit-learn compatibility.

        Returns
        -------
        self : LinGAM
            Fitted optimal model.
        """
        _check_univariate_x(x)
        nsp = [_iter_1d(n_splines)] if n_splines is not None else None
        lam_g = _iter_1d(lam) if lam is not None else None
        super().gridsearch(
            x,
            y,
            lam=lam_g,
            n_splines=nsp,
            gamma=gamma,
            n_jobs=n_jobs,
            weights=weights,
            offset=offset,
            sample_weight=sample_weight,
        )
        return self

    def plot_decomposition(  # type: ignore[override]  # univariate LinGAM narrows GAMCore signature
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 300,
        figsize: tuple[int, int] = (16, 5),
    ) -> tuple:
        cons_str = f", constraint='{self.constraint}'" if self.constraint else ""
        return plot_lingam_decomposition(
            self,
            x,
            y,
            k_smooth=self.n_coefs,
            prefix="B",
            basis_title=f"B-Spline Basis (K_eff={self.n_coefs})",
            fit_title="Weighted Basis Functions + Fit",
            suptitle=f"GAM Decomposition (K={self.n_splines}{cons_str}, lam={self.lam:.4f})",
            knots=self.knots_,
            show_weighted=True,
            n_grid=n_grid,
            figsize=figsize,
        )


class LogisticGAM(LinGAM):
    """Univariate Eilers GAM with a binomial response and logit link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "binomial":
            raise ValueError("LogisticGAM requires family='binomial'")
        kwargs["family"] = "binomial"
        super().__init__(*args, **kwargs)


class PoissonGAM(LinGAM):
    """Univariate Eilers GAM with a Poisson response and log link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "poisson":
            raise ValueError("PoissonGAM requires family='poisson'")
        kwargs["family"] = "poisson"
        super().__init__(*args, **kwargs)


class GammaGAM(LinGAM):
    """Univariate Eilers GAM with a Gamma response and default log link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "gamma":
            raise ValueError("GammaGAM requires family='gamma'")
        kwargs["family"] = "gamma"
        super().__init__(*args, **kwargs)


class InvGaussGAM(LinGAM):
    """Univariate Eilers GAM with an inverse Gaussian response and default 1/mu^2 link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] not in ("inverse_gaussian", "inv_gauss"):
            raise ValueError("InvGaussGAM requires family='inverse_gaussian'")
        kwargs["family"] = "inverse_gaussian"
        super().__init__(*args, **kwargs)
