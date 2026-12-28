"""Multi-term GAM with formula interface, grid search, and diagnostics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import block_diag

from .._base import _GAMBase
from .._families import resolve_family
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
from ._family_fit import _compute_eilers_term_tests, _fit_family, _prepare_fit_inputs
from ._gridsearch import (
    _apply_gridsearch_winner,
    _assemble_penalty_from_bases,
    _instantiate_k_combo_terms,
    _precompute_penalty_bases,
    _resolve_n_jobs,
    build_combos,
    run_eilers_gridsearch,
)
from ._solver import (
    _chol_edf,
    _chol_solve_guarded,
    _pirls_factors,
    _solve_constrained,
    _solve_constrained_grid,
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
        self._fam = resolve_family(family, link)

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
        if not blocks:
            return np.zeros((0, 0), dtype=float)
        return blocks[0] if len(blocks) == 1 else block_diag(*blocks)

    @staticmethod
    def _hstack_weighted_terms(
        terms: list[_Term],
        x: np.ndarray,
        weights: np.ndarray | None,
        fit_intercept: bool,
        *,
        weighted: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build design matrix (and weighted copy), tolerating unseen factor levels on weight-0 rows."""
        pos = weights > 0 if (weights is not None and bool(np.any(weights == 0))) else None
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
        if weighted and weights is not None:
            return X, X * np.sqrt(weights)[:, None]
        return X, X

    def _build_training_model_matrix(self) -> np.ndarray:
        if self._training_x is None:
            raise RuntimeError("Training covariates are not available.")
        return self._hstack_weighted_terms(
            self._terms,
            self._training_x,
            self._training_weights,
            self.fit_intercept,
            weighted=False,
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
        x_arr, y_arr, w_arr = _validate_xyw(
            x_raw, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = (
            np.sum(y_arr, axis=1)
            if (self._fam.supports_2col_binomial and y_arr.ndim == 2)
            else None
        )
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        state = self._snapshot_fit_state()
        try:
            self._compile(_active_x(x_arr, w_arr))
            self._set_feature_names_in(fit_cols)
            self._training_binom_trials = trials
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
        if not self._fam.is_gaussian_identity:
            _fit_family(self, x, y, weights=weights, gamma=gamma, offset=offset)
            return
        X, X_w, P, offset_vec = _prepare_fit_inputs(self, x, y, weights, offset)
        y_work = y - offset_vec
        n = len(x)

        if weights is not None:
            w_sqrt: np.ndarray | None = np.sqrt(weights)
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
                R, qty, P, self._terms, self._coef_slices,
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
        w_sum = float(np.sum(weights)) if weights is not None else float(n)
        (
            edf_per_term,
            ref_df_per_term,
            term_ranks,
            f_stat_per_term,
            p_values_per_term,
            term_R_blocks,
        ) = _compute_eilers_term_tests(
            self._terms,
            self._coef_slices,
            coef,
            R,
            F_mat,
            X_w,
            edof_per_coef,
            edf1_per_coef,
            Vp,
            df_res,
            fit_intercept=self.fit_intercept,
            w_sqrt=w_sqrt,
            w_sum=w_sum,
            is_saturated=is_saturated,
            constant_response=constant_response,
            scale_estimated=True,
            saturated_first=True,
        )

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
            "deviance": rss,
            "null_deviance": null_deviance,
            "deviance_explained": dev_explained,
            "r_sq_adj": r_sq_adj,
            "n_samples": n_obs,
            "scale_estimated": True,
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
        x_arr, y_arr, w_arr = _validate_xyw(
            x_raw, y, w_in, allow_2col=self._fam.supports_2col_binomial
        )
        trials = np.sum(y_arr, axis=1) if y_arr.ndim == 2 else None
        y_arr, w_arr = self._fam.normalize_y_weights(y_arr, w_arr)
        self._validate_feature_indices(x_arr.shape[1] if x_arr.ndim > 1 else 1)

        res = self._gridsearch(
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
        res._training_binom_trials = trials
        return res

    def _build_combos(
        self,
        lam_grids: list[ArrayLike] | ArrayLike | None,
        n_splines_grids: list[ArrayLike] | ArrayLike | None,
        search_terms: list[int | str] | str | None = None,
    ) -> tuple[list[Any], list[tuple[float, ...]]]:
        return build_combos(self, lam_grids, n_splines_grids, search_terms)

    def _gridsearch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lam: list[ArrayLike] | ArrayLike | None = None,
        n_splines: list[ArrayLike] | ArrayLike | None = None,
        gamma: float = 1.4,
        search_terms: list[int | str] | str | None = None,
        n_jobs: int = 1,
        weights: np.ndarray | None = None,
        offset: ArrayLike | None = None,
        fit_cols: list[Any] | None = None,
    ) -> GAMCore:
        if not self._fam.is_gaussian_identity:
            return run_eilers_gridsearch(
                self,
                x,
                y,
                lam=lam,
                n_splines=n_splines,
                gamma=gamma,
                search_terms=search_terms,
                n_jobs=n_jobs,
                weights=weights,
                offset=offset,
                fit_cols=fit_cols,
            )
        x_compile = _active_x(x, weights)
        all_k_combos, lam_combos = self._build_combos(
            lam, n_splines, search_terms
        )
        n_obs = int(np.sum(weights > 0)) if weights is not None else len(y)
        w_scale = float(np.mean(weights[weights > 0])) if weights is not None else 1.0
        w_sqrt = np.sqrt(weights) if weights is not None else None
        offset_vec = self._evaluate_offset(x, offset)
        y_work = y - offset_vec
        y_w = y_work * w_sqrt if w_sqrt is not None else y_work

        def _precompute_k(k_combo: Any):
            terms_copy = _instantiate_k_combo_terms(
                self._term_configs, k_combo, self.spline_order, x_compile
            )
            _, X_k = self._hstack_weighted_terms(terms_copy, x, weights, self.fit_intercept)
            R, qty, ss_orth = _qr_compress(X_k, y_w)
            RtR = R.T @ R
            Rt_qty = R.T @ qty
            bases_list, m = _precompute_penalty_bases(
                terms_copy, self.fit_intercept
            )
            return R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_copy

        n_jobs, workers = _resolve_n_jobs(n_jobs)
        n_k = len(all_k_combos)
        if n_jobs != 1 and n_k > 1:
            with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
                precomputed = list(ex.map(_precompute_k, all_k_combos))
        else:
            precomputed = [_precompute_k(c) for c in all_k_combos]

        def _eval_k_combo(k_idx: int, lam_items: list[tuple[int, tuple[float, ...]]] | None = None):
            R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_k = (
                precomputed[k_idx]
            )
            has_shape = any(
                isinstance(t, _SplineTerm) and t.has_shape_constraint
                for t in terms_k
            )
            slices_k = [b[1] for b in bases_list]
            P_buf = np.zeros((m, m))
            B_buf = np.empty((m, m))
            best_gcv_k = np.inf
            best_l_idx = 0

            items = enumerate(lam_combos) if lam_items is None else lam_items
            for l_idx, l_combo in items:
                _assemble_penalty_from_bases(bases_list, l_combo, m, out=P_buf)
                if has_shape:
                    coef, edf = _solve_constrained_grid(
                        R, RtR, Rt_qty, qty, P_buf, terms_k, slices_k,
                        self.fit_intercept, B_buf, weight_scale=w_scale,
                    )
                else:
                    np.add(RtR, P_buf, out=B_buf)
                    try:
                        coef, c_chol, lower = _chol_solve_guarded(B_buf, Rt_qty)
                        edf = _chol_edf(c_chol, lower, R)
                    except np.linalg.LinAlgError:
                        U1_fb, B_q_fb, _ = _pirls_factors(R, P_buf)
                        coef = B_q_fb @ qty
                        edf = float(np.sum(U1_fb**2))
                r_diff = qty - R @ coef
                rss = max(0.0, ss_orth + float(np.dot(r_diff, r_diff)))

                gcv = _gcv_score(n_obs, rss, edf, gamma)
                if gcv < best_gcv_k:
                    best_gcv_k = gcv
                    best_l_idx = l_idx

            return best_gcv_k, k_idx, best_l_idx

        if n_jobs != 1 and n_k > 1:
            with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
                k_results = list(ex.map(_eval_k_combo, range(n_k)))
        elif n_jobs != 1 and len(lam_combos) > 1:
            n_chunks = min(workers, len(lam_combos))
            all_items = list(enumerate(lam_combos))
            chunks = [all_items[i::n_chunks] for i in range(n_chunks)]
            with ThreadPoolExecutor(max_workers=n_chunks) as ex:
                k_results = list(ex.map(lambda ch: _eval_k_combo(0, ch), chunks))
        else:
            k_results = [_eval_k_combo(i) for i in range(n_k)]

        _, best_k_idx, best_l_idx = min(k_results)
        return _apply_gridsearch_winner(
            self,
            precomputed[best_k_idx][-1],
            lam_combos[best_l_idx],
            x_compile,
            x,
            y,
            weights=weights,
            gamma=gamma,
            offset=offset,
            fit_cols=fit_cols,
        )

    def plot_decomposition(
        self,
        x: ArrayLike,
        y: ArrayLike,
        n_grid: int = 200,
        extrap_frac: float = 0.15,
        figsize: tuple[int, int] | None = None,
        feature_names: list[str] | None = None,
    ) -> tuple:
        return plot_gamcore_decomposition(
            self,
            x,
            y,
            n_grid=n_grid,
            extrap_frac=extrap_frac,
            figsize=figsize,
            feature_names=feature_names,
        )

