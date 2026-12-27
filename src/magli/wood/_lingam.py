"""Single-term penalised GAM: LinGAM class (Wood backend)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._plotting import plot_gamcore_decomposition, plot_lingam_decomposition
from .._validation import (
    _check_univariate_x,
    _iter_1d,
    _require_bool,
    _require_int,
    _require_nonneg_float,
    _resolve_lingam_params,
    _resolve_weights_arg,
    _validate_xyw,
)
from ._criteria import _weighted_qr
from ._gam import GAMCore, _finalize_gridsearch_best
from ._terms import _default_spline_m_1d, _WoodSplineTerm


class LinGAM(GAMCore):
    r"""Single-term Penalized GAM using Simon Wood's (2011) penalized regression splines.

    Fits univariate smooth models :math:`y = \beta_0 + f(x) + \epsilon` with automated
    smoothing parameter estimation via Restricted Maximum Likelihood (REML) or
    Generalized Cross Validation (GCV).

    Parameters
    ----------
    n_splines : int, default=10
        Maximum basis dimension :math:`k`. Must be >= 3 for spline bases and
        >= 1 for ``bs='re'``.
    lam : float, optional
        Fixed smoothing parameter :math:`\lambda`. If None, estimated via REML
        or GCV during :meth:`fit`; after fitting, the ``lam`` property returns
        the fitted/estimated value. Assigning a new ``lam`` resets the fitted
        state so the next :meth:`fit` uses the new value.
    spline_order : int, default=3
        Spline polynomial order (cubic splines = 3).
    constraint : {None, 'periodic'}, default=None
        Boundary constraint. 'periodic' sets `bs='cc'` (cyclic cubic splines).
    k : int, optional
        Alias for `n_splines`.
    sp : float, optional
        Alias for `lam`.
    bs : {'tp', 'ts', 'cr', 'cs', 'cc', 'ps', 'cp', 'bs', 're'}, default='tp'
        Spline basis constructor (``'re'`` treats values as categorical random-effect levels).
    method : {'REML', 'ML', 'P-REML', 'P-ML', 'GCV.Cp', 'GCV'}, default='REML'
        Smoothing optimization criterion (case-insensitive; ``'GCV'`` aliases
        ``'GCV.Cp'``). Magli defaults to ``'REML'`` whereas R ``mgcv`` defaults
        to ``'GCV.Cp'``; unsupported methods raise ``ValueError``.
    gamma : float, default=1.0
        GCV inflation multiplier.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept. With ``False``, the Wood
        smooth remains sum-to-zero constrained (matching R ``mgcv``'s ``-1``/
        ``0+`` semantics), so a smooth-only model cannot represent a nonzero
        mean.
    scale : float, optional
        Known residual variance; see :class:`GAMCore`.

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
        bs: str = "tp",
        method: str = "REML",
        gamma: float = 1.0,
        fit_intercept: bool = True,
        scale: float | None = None,
        family: str = "gaussian",
        link: str | None = None,
    ) -> None:
        n_splines_val, lam_val, spline_order_val = _resolve_lingam_params(
            n_splines, k, lam, sp, spline_order, default_lam=None
        )

        if constraint == "periodic" and bs.lower() not in ("cc", "cp"):
            bs = "cc"
        elif constraint is not None and constraint != "periodic":
            raise ValueError(
                f"Unsupported constraint '{constraint}' for Wood backend. "
                "Wood backend natively supports 'periodic' (bs='cc'). For soft shape "
                "constraints (monotonicity, convexity), use magli.eilers.LinGAM."
            )

        bs_lower = bs.lower()
        min_k = 1 if bs_lower == "re" else 3
        if n_splines_val < min_k:
            raise ValueError(f"n_splines (k) must be at least {min_k}.")

        self.constraint = constraint
        self.edge_knots_: np.ndarray | None = None
        self.knots_: np.ndarray | None = None

        m_param = _default_spline_m_1d(bs_lower, spline_order_val)
        fit_intercept = _require_bool(fit_intercept, "fit_intercept", allow_int01=True)
        super().__init__(
            f"s(0, k={n_splines_val}, bs={bs_lower!r}, sp={lam_val!r}, m={m_param!r})",
            method=method,
            gamma=gamma,
            fit_intercept=fit_intercept,
            spline_order=spline_order_val,
            scale=scale,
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
            "bs": bs,
            "method": method,
            "gamma": gamma,
            "fit_intercept": fit_intercept,
            "scale": scale,
            "family": family,
            "link": link,
        }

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
        val = _require_int(val, "n_splines")
        min_k = 1 if self.bs == "re" else 3
        if val < min_k:
            raise ValueError(f"n_splines (k) must be at least {min_k}.")
        if val != self._term.k:
            self._clear_fit_state()
            self._term._Z = None
            self._term.n_coefs = 0
            self._term.sp = (
                list(self._term._user_sp) if self._term._user_sp is not None else None
            )
        self._term.k = val
        self._term_configs[0]["kwargs"]["k"] = val
        if hasattr(self, "_init_params"):
            key = "k" if self._init_params.get("k") is not None else "n_splines"
            self._init_params[key] = val

    k = n_splines

    @property
    def lam(self) -> float | None:
        """Fixed smoothing parameter, or the fitted estimate after :meth:`fit`."""
        return self._term.sp[0] if self._term.sp else None

    @lam.setter
    def lam(self, val: float | None) -> None:
        new_val = _require_nonneg_float(val, "lam' / 'sp") if val is not None else None
        if new_val != self.lam:
            self._clear_fit_state()
        self._term.sp = [new_val] if new_val is not None else None
        self._term._user_sp = (
            list(self._term.sp) if self._term.sp is not None else None
        )
        self._term_configs[0]["kwargs"]["sp"] = new_val
        if hasattr(self, "_init_params"):
            key = "sp" if self._init_params.get("sp") is not None else "lam"
            self._init_params[key] = new_val

    sp = lam

    @property
    def bs(self) -> str:
        return self._term.bs

    @property
    def n_coefs(self) -> int:
        """Effective number of smooth basis coefficients (after constraints once fitted)."""
        return self._term.n_coefs if self._term.n_coefs else self.n_splines

    @property
    def design_matrix_(self) -> np.ndarray | None:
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
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> LinGAM:
        r"""Fit single-term GAM model using Simon Wood's REML, ML, GCV, or UBRE criterion.

        Parameters
        ----------
        x : array_like of shape (n_samples,) or (n_samples, 1)
            Covariate values.
        y : array_like of shape (n_samples,)
            Response values.
        weights : array_like of shape (n_samples,), optional
            Non-negative prior observation weights :math:`w_i`. Default is None.
        offset : array_like of shape (n_samples,), optional
            Fixed additive linear-predictor offset (Gaussian identity scope).
        sample_weight : array_like of shape (n_samples,), optional
            Alias for ``weights`` for scikit-learn compatibility.

        Returns
        -------
        self : LinGAM
            Fitted model instance.
        """
        _check_univariate_x(x)
        w_in = _resolve_weights_arg(weights, sample_weight)
        fit_cols = list(x.columns) if hasattr(x, "columns") else None
        x_arr, y_arr, w_arr = _validate_xyw(
            x, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = (
            np.sum(y_arr, axis=1)
            if (self._fam.supports_2col_binomial and y_arr.ndim == 2)
            else None
        )
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        state = self._snapshot_fit_state()
        try:
            self._compile(x_arr)
            self._set_feature_names_in(fit_cols)
            self._training_binom_trials = trials
            self._fit_compiled(x_arr, y_arr, w_arr, offset=offset)
            self._set_knots_attrs(x_arr)
        except Exception:
            self._restore_fit_state(state)
            raise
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
        n_splines: ArrayLike | None = None,
        lam: ArrayLike | None = None,
        gamma: float | None = None,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> LinGAM:
        r"""Select optimal basis dimension `k` (and optionally `lam`) via REML, ML, GCV, or UBRE.

        Candidate selection criterion: with ``method='REML'`` and a grid that
        varies only ``lam`` at a fixed ``k`` with all positive candidates,
        candidates are ranked by the REML score (``statistics_['score']``).
        If the grid varies ``k`` or includes ``lam=0``, candidates are ranked
        by GCV (REML scores are not comparable across basis dimensions and a
        zero penalty gives a degenerate REML score). With ``method='GCV.Cp'``
        candidates are always ranked by GCV.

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
        offset : array_like of shape (n_samples,), optional
            Fixed additive linear-predictor offset (Gaussian identity scope).

        Returns
        -------
        best_model : LinGAM
            Optimal fitted model.
        """
        gamma = self.gamma if gamma is None else float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")
        _check_univariate_x(x)
        w_in = _resolve_weights_arg(weights, sample_weight)
        fit_cols = list(x.columns) if hasattr(x, "columns") else None
        x_arr, y_arr, w_arr = _validate_xyw(
            x, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = np.sum(y_arr, axis=1) if y_arr.ndim == 2 else None
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        offset_vec = self._evaluate_offset(x_arr, offset)
        x_compile = x_arr
        if self.bs == "re":
            if lam is None:
                prev_gamma = self.gamma
                self.gamma = gamma
                try:
                    return self.fit(x, y, weights=w_in, offset=offset)
                except Exception:
                    self.gamma = prev_gamma
                    raise
            k_list = [self.n_splines]
        else:
            default_k = [self.n_splines] if lam is not None else np.arange(5, 25, 2)
            k_list = [
                _require_int(v, "n_splines")
                for v in _iter_1d(default_k if n_splines is None else n_splines)
            ]
        lam_list = (
            (list(self._term._user_sp[:1]) if self._term._user_sp is not None else [None])
            if lam is None
            else [_require_nonneg_float(v, "lam' / 'sp") for v in _iter_1d(lam)]
        )
        if not k_list or not lam_list:
            raise ValueError("n_splines and lam grids must be non-empty.")

        crit_key = (
            "GCV"
            if (len(k_list) > 1 or (len(lam_list) > 1 and any(v == 0.0 for v in lam_list)))
            else "score"
        )
        best_score = np.inf
        best_cand: LinGAM | None = None
        last_err: Exception | None = None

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
                    fit_intercept=self.fit_intercept,
                    scale=self.scale,
                    family=self.family,
                    link=self.link,
                )
                cand_base._compile(x_compile)
            except (ValueError, np.linalg.LinAlgError) as exc:
                last_err = exc
                continue

            qr_cache = None
            if len(lam_list) > 1 and self._fam.is_gaussian_identity:
                cand_base._compute_coef_slices()
                qr_cache = _weighted_qr(
                    cand_base._build_model_matrix(x_arr), y_arr - offset_vec, w_arr
                )

            for l_cand in lam_list:
                try:
                    cand = _clone_lam_candidate(cand_base, l_cand, trials)
                    cand._fit_compiled(
                        x_arr, y_arr, w_arr, compute_inference=False,
                        clear_cache=False, offset=offset, _qr_cache=qr_cache,
                    )
                    cand_stats = cand.statistics_
                    if cand_stats is None:
                        raise RuntimeError("Fitted candidate is missing statistics.")
                    if best_cand is None or cand_stats[crit_key] < best_score:
                        best_score = cand_stats[crit_key]
                        best_cand = cand
                except (ValueError, np.linalg.LinAlgError) as exc:
                    last_err = exc
                    continue

        if best_cand is not None:
            _finalize_gridsearch_best(best_cand, x_arr, y_arr, w_arr, offset)
            best_cand._training_binom_trials = trials
            self.gamma = gamma
            self._adopt_fit(best_cand)
            self._set_feature_names_in(fit_cols)
            self._set_knots_attrs(x_compile)
            return self

        raise ValueError(f"All gridsearch candidates failed; last error: {last_err}") from last_err

    def plot_decomposition(  # type: ignore[override]  # univariate LinGAM narrows GAMCore signature
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 300,
        figsize: tuple[int, int] = (16, 5),
        show_weighted: bool = False,
    ) -> tuple:
        """Plot basis decomposition, coefficients, and overall fit."""
        self._check_fitted()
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


def _clone_lam_candidate(
    cand_base: LinGAM, l_cand: float | None, trials: np.ndarray | None
) -> LinGAM:
    """Lightweight clone avoiding deepcopying cached basis arrays across lam candidates."""
    cand = LinGAM.__new__(LinGAM)
    cand.__dict__.update(cand_base.__dict__)
    cand._init_params = dict(cand_base._init_params)
    cand._terms = [copy.copy(cand_base._terms[0])]
    cand._term_configs = [
        {
            **cand_base._term_configs[0],
            "kwargs": dict(cand_base._term_configs[0]["kwargs"]),
        }
    ]
    cand.lam = l_cand
    cand._training_binom_trials = trials
    return cand


class LogisticGAM(LinGAM):
    """Univariate Wood GAM with a binomial response and logit link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "binomial":
            raise ValueError("LogisticGAM requires family='binomial'")
        kwargs["family"] = "binomial"
        super().__init__(*args, **kwargs)


class PoissonGAM(LinGAM):
    """Univariate Wood GAM with a Poisson response and log link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "poisson":
            raise ValueError("PoissonGAM requires family='poisson'")
        kwargs["family"] = "poisson"
        super().__init__(*args, **kwargs)


class GammaGAM(LinGAM):
    """Univariate Wood GAM with a Gamma response and default log link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] != "gamma":
            raise ValueError("GammaGAM requires family='gamma'")
        kwargs["family"] = "gamma"
        super().__init__(*args, **kwargs)


class InvGaussGAM(LinGAM):
    """Univariate Wood GAM with an inverse Gaussian response and default 1/mu^2 link."""

    def __init__(self, *args, **kwargs) -> None:
        if "family" in kwargs and kwargs["family"] not in ("inverse_gaussian", "inv_gauss"):
            raise ValueError("InvGaussGAM requires family='inverse_gaussian'")
        kwargs["family"] = "inverse_gaussian"
        super().__init__(*args, **kwargs)
