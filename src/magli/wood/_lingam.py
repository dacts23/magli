"""Single-term penalised GAM: LinGAM class (Wood backend)."""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .._base import _check_univariate_x, _validate_xyw
from .._plotting import plot_gamcore_decomposition, plot_lingam_decomposition
from ._gam import GAMCore
from ._terms import _WoodSplineTerm, _default_spline_m_1d


class LinGAM(GAMCore):
    r"""Single-term Penalized GAM using Simon Wood's (2011) penalized regression splines.

    Fits univariate smooth models :math:`y = \beta_0 + f(x) + \epsilon` with automated
    smoothing parameter estimation via Restricted Maximum Likelihood (REML) or
    Generalized Cross Validation (GCV).

    Parameters
    ----------
    n_splines : int, default=10
        Maximum basis dimension :math:`k`. Must be >= 3.
    lam : float, optional
        Fixed smoothing parameter :math:`\lambda`. If None, estimated via REML or GCV.
    spline_order : int, default=3
        Spline polynomial order (cubic splines = 3).
    constraint : {None, 'periodic'}, default=None
        Boundary constraint. 'periodic' sets `bs='cc'` (cyclic cubic splines).
    k : int, optional
        Alias for `n_splines`.
    sp : float, optional
        Alias for `lam`.
    bs : {'tp', 'ts', 'cr', 'cs', 'cc', 'ps', 'cp', 'bs'}, default='tp'
        Spline basis constructor.
    method : {'REML', 'GCV'}, default='REML'
        Smoothing optimization criterion.
    gamma : float, default=1.0
        GCV inflation multiplier.
    """

    def __init__(
        self,
        n_splines: Optional[int] = None,
        lam: Optional[float] = None,
        spline_order: int = 3,
        constraint: Optional[str] = None,
        k: Optional[int] = None,
        sp: Optional[float] = None,
        bs: str = "tp",
        method: str = "REML",
        gamma: float = 1.0,
    ) -> None:
        if n_splines is not None and k is not None:
            raise ValueError("Specify only one of 'n_splines' or 'k', not both.")
        if lam is not None and sp is not None:
            raise ValueError("Specify only one of 'lam' or 'sp', not both.")
        n_splines_val = int(k if k is not None else (10 if n_splines is None else n_splines))
        lam_arg = sp if sp is not None else lam

        if constraint == "periodic" and bs.lower() not in ("cc", "cp"):
            bs = "cc"
        elif constraint is not None and constraint != "periodic":
            raise ValueError(
                f"Unsupported constraint '{constraint}' for Wood backend. "
                "Wood backend natively supports 'periodic' (bs='cc'). For soft shape "
                "constraints (monotonicity, convexity), use magli.eilers.LinGAM."
            )

        if n_splines_val < 3:
            raise ValueError("n_splines (k) must be at least 3.")
        if lam_arg is not None and (not np.isfinite(float(lam_arg)) or float(lam_arg) < 0):
            raise ValueError(
                "Smoothing parameter 'lam' / 'sp' must be finite and non-negative."
            )

        self.constraint = constraint
        self.edge_knots_: Optional[np.ndarray] = None
        self.knots_: Optional[np.ndarray] = None

        bs_lower = bs.lower()
        m_param = _default_spline_m_1d(bs_lower, int(spline_order))
        lam_val = float(lam_arg) if lam_arg is not None else None
        super().__init__(
            f"s(0, k={n_splines_val}, bs={bs_lower!r}, sp={lam_val!r}, m={m_param!r})",
            method=method,
            gamma=gamma,
            fit_intercept=True,
            spline_order=int(spline_order),
        )

    @property
    def formula(self) -> str:
        return f"s(0, k={self.n_splines}, bs={self.bs!r}, sp={self.lam!r}, m={self._term.m!r})"

    @formula.setter
    def formula(self, _val: str) -> None:
        pass

    @property
    def _term(self) -> _WoodSplineTerm:
        return self._terms[0]  # type: ignore[return-value]

    @property
    def n_splines(self) -> int:
        return self._term.k

    @n_splines.setter
    def n_splines(self, val: int) -> None:
        val = int(val)
        if val < 3:
            raise ValueError("n_splines (k) must be at least 3.")
        if val != self._term.k:
            self.coef_ = None
            self._term._Z = None
        self._term.k = val
        self._term_configs[0]["kwargs"]["k"] = val

    k = n_splines

    @property
    def lam(self) -> Optional[float]:
        return self._term.sp[0] if self._term.sp else None

    @lam.setter
    def lam(self, val: Optional[float]) -> None:
        new_val = float(val) if val is not None else None
        if new_val is not None and (not np.isfinite(new_val) or new_val < 0):
            raise ValueError("Smoothing parameter 'lam' / 'sp' must be finite and non-negative.")
        if new_val != self.lam:
            self.coef_ = None
        self._term.sp = [new_val] if new_val is not None else None
        self._term._user_sp = (
            list(self._term.sp) if self._term.sp is not None else None
        )
        self._term_configs[0]["kwargs"]["sp"] = new_val

    sp = lam

    @property
    def bs(self) -> str:
        return self._term.bs

    @property
    def n_coefs(self) -> int:
        """Effective number of model coefficients (smooth + intercept)."""
        return len(self.coef_) if self.coef_ is not None else self.n_splines

    @property
    def design_matrix_(self) -> Optional[np.ndarray]:
        return self._design_matrix_

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        sp_str = f"sp={self.lam:.4g}" if self.lam is not None else "sp=auto"
        cons_str = (
            f", constraint='{self.constraint}'" if self.constraint else ""
        )
        return (
            f"LinGAM(k={self.n_splines}, bs='{self.bs}', {sp_str}, "
            f"method='{self.method}'{cons_str}) [{status}]"
        )

    def _diagnostics_title(self) -> str:
        return f"LinGAM Diagnostics (k={self.n_splines}, bs='{self.bs}', sp={self.lam:.4f})"

    def _set_knots_attrs(self, x: ArrayLike) -> None:
        col = np.asarray(x).ravel()
        try:
            col_f = np.asarray(col, dtype=float)
            self.edge_knots_ = np.array(
                [float(np.min(col_f)), float(np.max(col_f))]
            )
        except (ValueError, TypeError):
            self.edge_knots_ = None
        meta = self._term._meta
        xp = meta.get("xp") if meta.get("xp") is not None else meta.get("knots")
        if xp is None and meta.get("Xu") is not None:
            xp = np.asarray(meta["Xu"], dtype=float) + float(meta.get("shift", 0.0))
        self.knots_ = (
            np.asarray(xp)
            if xp is not None
            else (
                np.linspace(
                    self.edge_knots_[0], self.edge_knots_[1], self.n_splines
                )
                if self.edge_knots_ is not None
                else None
            )
        )

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: Optional[ArrayLike] = None,
    ) -> "LinGAM":
        r"""Fit single-term GAM model using Simon Wood's REML or GCV criterion.

        Parameters
        ----------
        x : array_like of shape (n_samples,) or (n_samples, 1)
            Covariate values.
        y : array_like of shape (n_samples,)
            Response values.
        weights : array_like of shape (n_samples,), optional
            Non-negative prior observation weights :math:`w_i`. Default is None.

        Returns
        -------
        self : LinGAM
            Fitted model instance.
        """
        _check_univariate_x(x)
        super().fit(x, y, weights=weights)
        if weights is not None:
            w_arr = np.asarray(weights, dtype=float).ravel()
            x_act = np.asarray(x)[w_arr > 0] if np.any(w_arr == 0) else x
        else:
            x_act = x
        self._set_knots_attrs(x_act)
        return self

    def gridsearch(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_splines: Optional[ArrayLike] = None,
        lam: Optional[ArrayLike] = None,
        gamma: Optional[float] = None,
        weights: Optional[ArrayLike] = None,
    ) -> "LinGAM":
        r"""Select optimal basis dimension `k` (and optionally `lam`) via REML or GCV.

        Parameters
        ----------
        x : array_like of shape (n_samples,) or (n_samples, 1)
            Covariate values.
        y : array_like of shape (n_samples,)
            Response values.
        n_splines : array_like of int, optional
            Candidate values for basis dimension :math:`k`.
        lam : array_like of float, optional
            Candidate smoothing parameter values :math:`\lambda`.
        gamma : float, default=1.0
            GCV penalty inflation multiplier.
        weights : array_like of shape (n_samples,), optional
            Observation weights.

        Returns
        -------
        best_model : LinGAM
            Optimal fitted model.
        """
        gamma = self.gamma if gamma is None else float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")
        _check_univariate_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(x, y, weights)
        x_compile = x_arr[w_arr > 0] if (w_arr is not None and np.any(w_arr == 0)) else x_arr
        if self.bs == "re":
            if lam is None:
                self.gamma = gamma
                return self.fit(x_arr, y_arr, weights=w_arr)
            k_list = [self.n_splines]
        else:
            k_list = [
                int(v)
                for v in np.atleast_1d(
                    np.arange(5, 25, 2) if n_splines is None else n_splines
                )
            ]
        lam_list = (
            (list(self._term._user_sp[:1]) if self._term._user_sp is not None else [None])
            if lam is None
            else [float(v) for v in np.atleast_1d(lam)]
        )
        if not k_list or not lam_list:
            raise ValueError("n_splines and lam grids must be non-empty.")
        if any(v is not None and (not np.isfinite(v) or v < 0.0) for v in lam_list):
            raise ValueError("Smoothing parameter 'lam' / 'sp' must be finite and non-negative.")

        crit_key = (
            "GCV"
            if (len(k_list) > 1 or (len(lam_list) > 1 and any(v == 0.0 for v in lam_list)))
            else "score"
        )
        best_score = np.inf
        best_cand: Optional[LinGAM] = None
        last_err: Optional[Exception] = None

        for k_cand in k_list:
            try:
                cand_base = LinGAM(
                    n_splines=k_cand,
                    lam=None,
                    constraint=self.constraint,
                    bs=self.bs,
                    method=self.method,
                    gamma=gamma,
                    spline_order=self.spline_order,
                )
                cand_base._compile(x_compile)
            except (ValueError, np.linalg.LinAlgError) as exc:
                last_err = exc
                continue

            for l_cand in lam_list:
                try:
                    cand = copy.copy(cand_base)
                    term_copy = copy.copy(cand_base._terms[0])
                    cand._terms = [term_copy]
                    cand._term_configs = [
                        {
                            **cand_base._term_configs[0],
                            "kwargs": dict(cand_base._term_configs[0]["kwargs"]),
                        }
                    ]
                    cand.lam = l_cand
                    cand._fit_compiled(x_arr, y_arr, w_arr, compute_inference=False)
                    if best_cand is None or cand.statistics_[crit_key] < best_score:
                        best_score = cand.statistics_[crit_key]
                        best_cand = cand
                except (ValueError, np.linalg.LinAlgError) as exc:
                    last_err = exc
                    continue

        if best_cand is not None:
            best_cand._fit_compiled(x_arr, y_arr, w_arr, compute_inference=True)
            best_cand._set_knots_attrs(x_compile)
            self.gamma = gamma
            self.n_features_in_ = best_cand.n_features_in_
            self._term_configs = best_cand._term_configs
            self._terms = best_cand._terms
            self._coef_slices = best_cand._coef_slices
            self.coef_ = best_cand.coef_
            self.statistics_ = best_cand.statistics_
            self._design_matrix_ = best_cand._design_matrix_
            self.edge_knots_ = best_cand.edge_knots_
            self.knots_ = best_cand.knots_
            return self

        raise ValueError(f"All gridsearch candidates failed; last error: {last_err}") from last_err

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 300,
        figsize: Tuple[int, int] = (16, 5),
        show_weighted: bool = False,
    ) -> Tuple:
        """Plot basis decomposition, coefficients, and overall fit."""
        if self.bs == "re":
            return plot_gamcore_decomposition(
                self, x, y, n_grid=n_grid, extrap_frac=0.0, figsize=figsize
            )
        k_smooth = self._term.n_coefs
        fit_title = (
            "Weighted Basis Functions + Fit"
            if show_weighted
            else "Overall Model Fit"
        )
        return plot_lingam_decomposition(
            self,
            x,
            y,
            k_smooth=k_smooth,
            prefix="b",
            basis_title=f"Basis Functions (dim={k_smooth})",
            fit_title=fit_title,
            suptitle=f"LinGAM Decomposition (k={self.n_splines}, bs='{self.bs}', sp={self.lam:.4f}, method={self.method})",
            knots=None if self.bs in ("tp", "ts") else self.knots_,
            show_weighted=show_weighted,
            n_grid=n_grid,
            figsize=figsize,
        )
