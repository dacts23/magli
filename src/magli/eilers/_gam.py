"""Multi-term GAM with formula interface, grid search, and diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import block_diag

from .._base import _GAMBase
from .._families import Family, resolve_family
from .._formula import parse_formula
from .._linalg import (
    _fit_summary_stats,
    _gcv_score,
    _is_constant_response,
    _qr_compress,
)
from .._plotting import plot_gamcore_decomposition
from .._validation import (
    _active_x,
    _bind_named_configs,
    _require_bool,
    _require_int,
    _resolve_weights_arg,
    _validate_xyw,
)
from ..wood._tests import wood_test_stat
from ._family_fit import _fit_family
from ._gridsearch import (
    _assemble_penalty_from_bases as _assemble_penalty_from_bases,
)
from ._gridsearch import (
    _precompute_penalty_bases as _precompute_penalty_bases,
)
from ._gridsearch import (
    build_combos,
    run_eilers_gridsearch,
)
from ._solver import (
    _pirls_factors,
)
from ._solver import (
    _solve_constrained as _solve_constrained,
)
from ._solver import (
    _solve_constrained_grid as _solve_constrained_grid,
)
from ._terms import (
    _FactorTerm,
    _LinearTerm,
    _SplineTerm,
    _TensorTerm,
    _Term,
    instantiate_terms,
)


class GAMCore(_GAMBase):
    r"""Multi-term Generalized Additive Model (Eilers & Marx backend).

    Fits multivariate additive models :math:`y = \beta_0 + \sum_j f_j(x_j) + \epsilon`
    using P-splines with difference penalties and optional shape constraints.

    Parameters
    ----------
    formula : str
        Model formula (e.g. ``"s(0) + s(1, constraint='monotonic_inc') + l(2)"``).
    spline_order : int, default=3
        Spline polynomial degree.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept :math:`\beta_0`.
    family : {'gaussian', 'binomial'}, default='gaussian'
        Response family.
    link : {'identity', 'logit'}, optional
        Response link; defaults to the family's canonical link.
    """

    _scale_is_var = False

    def __init__(
        self,
        formula: str,
        spline_order: int = 3,
        fit_intercept: bool = True,
        family: str = "gaussian",
        link: str | None = None,
    ) -> None:
        self._init_params = {
            "formula": formula,
            "spline_order": spline_order,
            "fit_intercept": fit_intercept,
            "family": family,
            "link": link,
        }
        self.formula = formula
        self.spline_order = _require_int(spline_order, "spline_order")
        if self.spline_order < 1:
            raise ValueError("spline_order must be >= 1.")
        self.fit_intercept = _require_bool(fit_intercept, "fit_intercept", allow_int01=True)
        self.family = family
        self.link = link
        self._fam: Family = resolve_family(family, link)

        configs = parse_formula(formula)
        raw_offset_features = [
            cfg["features"][0] for cfg in configs if cfg["type"] == "offset"
        ]
        configs = [cfg for cfg in configs if cfg["type"] != "offset"]
        (
            self._uses_named_features,
            self._bound_columns,
            configs,
            self._offset_features,
        ) = _bind_named_configs(configs, raw_offset_features)
        self._terms: list[_Term] = instantiate_terms(configs, self.spline_order)
        self._term_configs = configs
        self._init_fit_state()

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"GAMCore(formula='{self.formula}') [{status}]"

    def _build_penalty(self) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for t in self._terms:
            if not isinstance(t, (_SplineTerm, _TensorTerm, _FactorTerm, _LinearTerm)):
                raise TypeError(f"Unsupported term type: {type(t).__name__}")
            blocks.append(t.build_penalty())
        if self.fit_intercept:
            blocks.append(np.zeros((1, 1)))
        return blocks[0] if len(blocks) == 1 else block_diag(*blocks)

    @staticmethod
    def _hstack_weighted_terms(
        terms: list[_Term],
        x: np.ndarray,
        weights: np.ndarray | None,
        fit_intercept: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build design matrix (and weighted copy), tolerating unseen factor levels on weight-0 rows."""
        pos = (weights > 0) if (weights is not None and bool(np.any(weights == 0))) else None
        blocks: list[np.ndarray] = []
        for t in terms:
            if pos is not None and isinstance(t, _FactorTerm):
                try:
                    blocks.append(t.build_columns(x))
                except ValueError:
                    B = np.zeros((len(x), t.n_coefs), dtype=float)
                    B[pos] = t.build_columns(x[pos])
                    blocks.append(B)
            else:
                blocks.append(t.build_columns(x))
        if fit_intercept:
            blocks.append(np.ones((len(x), 1), dtype=float))
        X = np.hstack(blocks).astype(float) if blocks else np.zeros((len(x), 0), dtype=float)
        if weights is not None:
            return X, X * np.sqrt(weights)[:, None]
        return X, X

    def _build_training_model_matrix(self) -> np.ndarray:
        assert self._training_x is not None
        return self._hstack_weighted_terms(
            self._terms,
            self._training_x,
            self._training_weights,
            self.fit_intercept,
        )[0]

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
    ) -> GAMCore:
        r"""Fit the multi-term P-spline GAM model.

        Parameters
        ----------
        x : array_like of shape (n_samples, n_features) or (n_samples,)
            Feature covariate matrix.
        y : array_like of shape (n_samples,)
            Target values.
        weights : array_like of shape (n_samples,), optional
            Observation weights.
        offset : array_like of shape (n_samples,), optional
            Fixed additive linear-predictor offset; formula ``offset(j)``
            terms are also supported and summed with this vector.
        sample_weight : array_like of shape (n_samples,), optional
            Alias for ``weights`` for scikit-learn compatibility.

        Returns
        -------
        self : GAMCore
            Fitted model instance.
        """
        w_in = _resolve_weights_arg(weights, sample_weight)
        x_raw, fit_cols = self._prepare_fit_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(x_raw, y, w_in)
        state = self._snapshot_fit_state()
        try:
            self._compile(_active_x(x_arr, w_arr))
            self._set_feature_names_in(fit_cols)
            self._fit_internal(x_arr, y_arr, weights=w_arr, offset=offset)
        except Exception:
            self._restore_fit_state(state)
            raise
        return self

    def _fit_internal(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        gamma: float = 1.4,
        offset: ArrayLike | None = None,
    ) -> None:
        if not self._fam.is_gaussian_identity: return _fit_family(self, x, y, weights=weights, gamma=gamma, offset=offset)  # noqa: E701
        self._training_weights = (
            None if weights is None else np.asarray(weights, dtype=float).copy()
        )
        self._training_y = np.asarray(y, dtype=float).copy()
        self._training_x = np.array(x, copy=True)
        explicit_offset = (
            None
            if offset is None
            else self._validate_explicit_offset(offset, len(x)).copy()
        )
        offset_vec = self._evaluate_offset(x)
        if explicit_offset is not None:
            offset_vec = offset_vec + explicit_offset
        self._training_explicit_offset = explicit_offset
        y_work = y - offset_vec
        n = len(x)
        X, X_w = self._hstack_weighted_terms(self._terms, x, weights, self.fit_intercept)
        self._design_matrix_ = X if self._store_design_matrix else None
        P = self._build_penalty()
        self._compute_coef_slices()

        if weights is not None:
            w_sqrt = np.sqrt(weights)
            y_w = y_work * w_sqrt
        else:
            w_sqrt = None
            y_w = y_work

        R, qty, _ = _qr_compress(X_w, y_w)
        if any(
            isinstance(t, _SplineTerm) and t.has_shape_constraint
            for t in self._terms
        ):
            w_scale = float(np.mean(weights[weights > 0])) if weights is not None else 1.0
            coef, _, B_q, V_inv = _solve_constrained(
                R, qty, P, self._terms, self._coef_slices, self.fit_intercept,
                weight_scale=w_scale,
            )
        else:
            _, B_q, V_inv = _pirls_factors(R, P)
            coef = B_q @ qty

        rss = float(np.sum((y_w - X_w @ coef) ** 2))
        self.coef_ = coef
        self._training_fitted = np.asarray(
            X @ coef + offset_vec, dtype=float
        ).copy()
        F_mat = B_q @ R
        edof_per_coef = np.diag(F_mat)
        edof = float(np.sum(edof_per_coef))

        null_deviance, dev_explained, r_sq_adj, log_w_sum, n_obs = _fit_summary_stats(
            y_work, X @ coef, weights, rss, edof, y_rsq=y
        )
        df_res = max(n_obs - edof, 1.0)
        is_saturated = bool(n_obs <= edof + 1e-5 * max(1.0, float(n_obs)))
        constant_response = _is_constant_response(y_work, weights)

        Ve_unscaled = B_q @ B_q.T
        if is_saturated:
            scale = float("nan")
            cov = np.full_like(Ve_unscaled, np.nan)
            Vp = np.full_like(V_inv, np.nan)
            se = np.full(len(coef), np.nan)
        else:
            scale = np.sqrt(rss / df_res)
            cov = Ve_unscaled * scale**2
            Vp = V_inv * scale**2
            se = np.sqrt(np.diag(cov))
        edf1_per_coef = 2.0 * edof_per_coef - np.einsum("ij,ji->i", F_mat, F_mat)
        edf_per_term: list[float] = []
        ref_df_per_term: list[float] = []
        term_ranks: list[float] = []
        f_stat_per_term: list[float] = []
        p_values_per_term: list[float] = []
        term_R_blocks: list[np.ndarray] = []
        w_sum = float(np.sum(weights)) if weights is not None else float(n)
        for t, (s0, s1) in zip(self._terms, self._coef_slices):
            q = s1 - s0
            if isinstance(t, (_SplineTerm, _TensorTerm)) and self.fit_intercept:
                if w_sqrt is not None:
                    mean_row = (w_sqrt @ X_w[:, s0:s1])[None, :] / w_sum
                else:
                    mean_row = X_w[:, s0:s1].mean(axis=0, keepdims=True)
                Rc = R[:, s0:s1] - R[:, -1:] @ mean_row
                B_Xc = F_mat[:, s0:s1] - F_mat[:, -1:] @ mean_row
                term_edf = float(np.trace(B_Xc[s0:s1]))
                rank = min(
                    float(q),
                    max(0.0, float(2.0 * term_edf - np.sum(F_mat[s0:s1, :] * B_Xc.T))),
                )
            else:
                Rc = R[:, s0:s1]
                term_edf = float(np.sum(edof_per_coef[s0:s1]))
                rank = min(float(q), float(np.sum(edf1_per_coef[s0:s1])))
            term_R_blocks.append(Rc)
            edf_per_term.append(term_edf)
            term_ranks.append(float(rank))
            if is_saturated:
                f_stat_per_term.append(float("nan"))
                p_values_per_term.append(float("nan"))
                ref_df_per_term.append(0.0)
                continue
            elif constant_response and (
                self.fit_intercept or isinstance(t, (_SplineTerm, _TensorTerm))
            ):
                f_stat_per_term.append(0.0)
                p_values_per_term.append(1.0)
                ref_df_per_term.append(0.0)
                continue
            try:
                if rank <= 0.0:
                    stat, pval, rank = 0.0, 1.0, float(q)
                else:
                    stat, pval, rank = wood_test_stat(
                        coef[s0:s1], Rc, Vp[s0:s1, s0:s1], rank, df_res
                    )
                    stat = stat / rank if rank > 0.0 else 0.0
            except np.linalg.LinAlgError:
                stat, pval, rank = 0.0, 1.0, float(q)
            f_stat_per_term.append(stat)
            p_values_per_term.append(pval)
            ref_df_per_term.append(rank)

        self.statistics_ = {
            "edof": edof,
            "edof1": float(np.sum(edf1_per_coef)),
            "edof_per_coef": edof_per_coef,
            "edf_per_term": edf_per_term,
            "ref_df_per_term": ref_df_per_term,
            "f_stat_per_term": f_stat_per_term,
            "p_values_per_term": p_values_per_term,
            "scale": scale,
            "cov": cov,
            "Vp": Vp,
            "Ve": cov,
            "Vc": None,
            "Vp_unscaled": V_inv,
            "Ve_unscaled": Ve_unscaled,
            "se": se,
            "rss": rss,
            "null_deviance": null_deviance,
            "deviance_explained": dev_explained,
            "r_sq_adj": r_sq_adj,
            "n_samples": n_obs,
            "GCV": _gcv_score(n_obs, rss, edof, gamma),
            "log_weights_sum": log_w_sum,
            "offset": offset_vec.copy(),
            "constant_response": constant_response,
            "saturated": is_saturated,
            "R": R,
            "_term_R": term_R_blocks,
            "_term_rank": term_ranks,
        }

    def gridsearch(
        self,
        x: ArrayLike,
        y: ArrayLike,
        lam: list[ArrayLike] | ArrayLike | None = None,
        n_splines: list[ArrayLike] | ArrayLike | None = None,
        gamma: float = 1.4,
        search_terms: list[int | str] | str | None = None,
        n_jobs: int = 1,
        weights: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        **kwargs: Any,
    ) -> GAMCore:
        """Select optimal hyper-parameters via GCV grid search."""
        lam_alt = kwargs.pop("lam_grids", None)
        nsp_alt = kwargs.pop("n_splines_grids", None)
        if lam is not None and lam_alt is not None:
            raise ValueError("Specify only one of 'lam' or 'lam_grids', not both.")
        if n_splines is not None and nsp_alt is not None:
            raise ValueError("Specify only one of 'n_splines' or 'n_splines_grids', not both.")
        if lam is None:
            lam = lam_alt
        if n_splines is None:
            n_splines = nsp_alt
        if kwargs:
            raise ValueError(
                f"Unrecognised kwargs for gridsearch(): {list(kwargs.keys())}"
            )
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive.")

        w_in = _resolve_weights_arg(weights, sample_weight)
        x_raw, fit_cols = self._prepare_fit_x(x)
        x_arr, y_arr, w_arr = _validate_xyw(x_raw, y, w_in)
        self._validate_feature_indices(x_arr.shape[1] if x_arr.ndim > 1 else 1)

        return run_eilers_gridsearch(
            self,
            x_arr,
            y_arr,
            lam=lam,
            n_splines=n_splines,
            gamma=gamma,
            search_terms=search_terms,
            n_jobs=n_jobs,
            weights=w_arr,
            offset=offset,
            fit_cols=fit_cols,
        )

    def _build_combos(
        self,
        lam_grids: list[ArrayLike] | ArrayLike | None,
        n_splines_grids: list[ArrayLike] | ArrayLike | None,
        search_terms: list[int | str] | str | None = None,
    ) -> tuple[list[Any], list[tuple[float, ...]]]:
        return build_combos(self, lam_grids, n_splines_grids, search_terms)

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 200,
        extrap_frac: float = 0.15,
        figsize: tuple[int, int] | None = None,
        feature_names: list[str] | None = None,
    ) -> tuple[Any, ...]:
        return plot_gamcore_decomposition(
            self,
            x,
            y,
            n_grid=n_grid,
            extrap_frac=extrap_frac,
            figsize=figsize,
            feature_names=feature_names,
        )
