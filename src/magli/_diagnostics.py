"""Basis-dimension checking and nested-model ANOVA helpers for GAMs."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.spatial import cKDTree

from ._terms import _is_smooth_term
from ._validation import (
    _require_int,
    _validate_scale,
    _validate_weights,
    _validate_xyw,
    _validate_y,
)


def _diagnostic_residuals(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    *,
    validate_x: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Validate (x, y, weights, offset) and compute linear predictor, fitted mean, and deviance residuals."""
    family = getattr(model, "_fam", None)
    allow_2col = family is not None and family.supports_2col_binomial
    x_in = model._reshape_x(x)
    if validate_x:
        x_arr, y_arr, _ = _validate_xyw(x_in, y, allow_2col=allow_2col)
    else:
        x_arr = x_in
        y_arr = _validate_y(y, allow_2col=allow_2col)
        if len(x_arr) != len(y_arr):
            raise ValueError(
                f"x length ({len(x_arr)}) must match y length ({len(y_arr)})."
            )
    if family is not None and allow_2col and y_arr.ndim == 2:
        if weights is not None:
            w_in = _validate_weights(weights, len(y_arr))
            y_arr, w_arr = family.normalize_y_weights(y_arr, w_in)
        else:
            y_arr, trials_w = family.normalize_y_weights(y_arr, None)
            tr_w = getattr(model, "_training_weights", None)
            tr_t = getattr(model, "_training_binom_trials", None)
            if (
                tr_w is not None
                and tr_t is not None
                and len(tr_w) == len(y_arr)
                and len(tr_t) == len(y_arr)
                and np.allclose(tr_t, trials_w)
            ):
                w_arr = np.asarray(tr_w, dtype=float)
            else:
                w_arr = trials_w
        _, off_arr = model._resolve_weights_and_offset(len(y_arr), None, offset)
    else:
        w_arr, off_arr = model._resolve_weights_and_offset(len(y_arr), weights, offset)
        if family is not None and not family.is_gaussian_identity:
            w_dom = np.ones_like(y_arr) if w_arr is None else w_arr
            y_arr = family.validate_y(y_arr, w_dom)
    if family is not None and not family.is_gaussian_identity:
        lin_pred = np.asarray(
            model._predict_aligned(x_arr, type="link", offset=off_arr), dtype=float
        )
        mu_fit = np.asarray(family.link.link_inv(lin_pred), dtype=float)
        w_eff = np.ones_like(y_arr) if w_arr is None else w_arr
        with np.errstate(divide="ignore", invalid="ignore"):
            rsd = np.where(
                w_eff > 0.0,
                np.sign(y_arr - mu_fit)
                * np.sqrt(family.deviance_resids(y_arr, mu_fit, w_eff)),
                0.0,
            )
    else:
        mu_fit = np.asarray(model._predict_aligned(x_arr, offset=off_arr), dtype=float)
        lin_pred = mu_fit
        rsd = y_arr - mu_fit
        if w_arr is not None:
            rsd = np.sqrt(w_arr) * rsd
    return x_arr, y_arr, w_arr, off_arr, lin_pred, mu_fit, rsd


def _term_contribution_without_by(
    model: Any, term_idx: int, x: np.ndarray
) -> np.ndarray:
    """Evaluate term contribution with its by-variable factor bypassed."""
    term = model._terms[term_idx]
    if getattr(term, "by", None) is None:
        return model._partial_dependence_aligned(term_idx, x)
    term_no_by = copy.copy(term)
    term_no_by.by = None
    start, end = model._coef_slices[term_idx]
    return term_no_by.build_columns(x) @ model.coef_[start:end]


def _format_optimizer_diag(
    stats: dict[str, Any], n_coef: int, method: str, scale_is_var: bool
) -> tuple[list[str], int]:
    """Format optimizer convergence and Hessian diagnostics for check()."""
    opt = stats.get("optimizer") or {}
    diag_lines: list[str] = []
    if opt:
        opt_name = "L-BFGS-B"
        if int(opt.get("nit", 0)) == 0 and int(opt.get("n_starts", 0)) == 0:
            opt_name = "none"
        diag_lines.append(f"Method: {method}   Optimizer: {opt_name}")
        msg = str(opt.get("message", ""))
        if int(opt.get("n_starts", 0)) == 0 or msg in (
            "fixed smoothing parameters",
            "smoothing parameters supplied",
        ):
            diag_lines.append("Model required no smoothing parameter selection")
        else:
            if opt.get("success", True):
                diag_lines.append(
                    f"full convergence after {int(opt.get('nit', 0))} iterations."
                )
            else:
                diag_lines.append(
                    f"did not converge after {int(opt.get('nit', 0))} iterations: {msg}"
                )
            grad = opt.get("grad")
            if grad is not None and np.asarray(grad).size:
                g = np.asarray(grad, dtype=float).ravel()
                diag_lines.append(
                    f"Gradient range [{np.min(g):.6g}, {np.max(g):.6g}]"
                )
            else:
                diag_lines.append(
                    f"Gradient norm {float(opt.get('grad_norm', 0.0)):.6g}"
                )
            scale_disp = float(stats.get("scale", float("nan")))
            if not scale_is_var:
                scale_disp = scale_disp * scale_disp
            score_disp = float(stats.get("score", float("nan")))
            diag_lines.append(
                f"(score {score_disp:.6g} & scale {scale_disp:.6g})."
            )
            hess = opt.get("hess")
            if hess is not None and np.asarray(hess).size:
                ev = np.linalg.eigvalsh(np.asarray(hess, dtype=float))
                if ev.size and float(np.min(ev)) > 0.0:
                    diag_lines.append(
                        f"Hessian positive definite, eigenvalue range "
                        f"[{np.min(ev):.6g},{np.max(ev):.6g}]."
                    )
                else:
                    diag_lines.append(
                        f"Hessian was not positive definite, eigenvalue range "
                        f"[{np.min(ev):.6g},{np.max(ev):.6g}]."
                    )
            elif opt.get("hessian_positive_definite") is True:
                diag_lines.append("Hessian positive definite.")
            elif opt.get("hessian_positive_definite") is False:
                diag_lines.append("Hessian was not positive definite.")
        rank = int(opt.get("rank", n_coef))
        diag_lines.append(f"Model rank = {rank} / {n_coef}")
    else:
        rank = n_coef
        diag_lines.append(f"Method: {method}   Optimizer: gridsearch")
        diag_lines.append("Model required no smoothing parameter selection")
        diag_lines.append(f"Model rank = {n_coef} / {n_coef}")
    return diag_lines, rank


def check_basis_dim(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    subsample: int = 5000,
    n_rep: int = 400,
    seed: int | None = None,
    plot: bool = False,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
) -> dict[str, Any]:
    """Run mgcv-style basis dimension adequacy checks using weighted residuals.

    Numerically zero weighted residuals (exact fits / constant responses) return
    NaN k-index and p-value as a safety guard instead of mgcv's roundoff-driven
    ``p=0``/``NaN`` values.
    """
    model._check_fitted()
    subsample = _require_int(subsample, "subsample")
    n_rep = _require_int(n_rep, "n_rep")
    if subsample < 1 or n_rep < 1:
        raise ValueError("subsample and n_rep must be >= 1.")
    x_arr, y_arr, w_arr, off_arr, _, _, rsd = _diagnostic_residuals(
        model, x, y, weights=weights, offset=offset
    )
    if not np.all(np.isfinite(rsd)):
        raise ValueError("Input data contains NaN or infinity.")
    rng = np.random.default_rng(seed)
    if len(rsd) > subsample:
        idx = rng.choice(len(rsd), size=subsample, replace=False)
        x_sub, y_sub, rsd_sub = x_arr[idx], y_arr[idx], rsd[idx]
        w_sub = w_arr[idx] if w_arr is not None else None
    else:
        x_sub, y_sub, rsd_sub = x_arr, y_arr, rsd
        w_sub = w_arr
    nr = len(rsd_sub)
    ms_rsd = float(np.mean(rsd_sub**2)) if nr > 0 else 0.0
    if nr > 0:
        y_scale = (
            float(np.mean(w_sub * y_sub**2))
            if w_sub is not None
            else float(np.mean(y_sub**2))
        )
    else:
        y_scale = 0.0
    # Safety guard (DG9): numerically zero residuals have no meaningful k-index
    # or permutation p-value; mgcv instead reports p=0 or roundoff-driven values.
    zero_rsd = ms_rsd <= np.finfo(float).eps * y_scale

    rows: list[dict[str, Any]] = []
    for i, t in enumerate(model._terms):
        if not _is_smooth_term(t):
            continue
        feats = (
            [t._fs_cont_idx]
            if getattr(t, "bs", None) == "fs"
            else list(getattr(t, "features", None) or [t.feature])
        )
        label = model._term_label(t)
        k_prime = int(t.n_coefs)
        edf = float(model.statistics_["edf_per_term"][i])
        k_index = float("nan")
        p_val = float("nan")

        if (
            getattr(t, "bs", None) != "re"
            and "re" not in (getattr(t, "bs_per", None) or ())
            and nr >= 4
            and not zero_rsd
        ):
            try:
                cols = np.column_stack(
                    [np.asarray(x_sub[:, f], dtype=float) for f in feats]
                )
            except (ValueError, TypeError):
                cols = None
            if cols is not None:
                if len(feats) == 1:
                    rsd_ord = rsd_sub[np.argsort(cols[:, 0], kind="mergesort")]
                    v_obs = float(np.mean(np.diff(rsd_ord) ** 2) / 2.0)
                    ve = np.empty(n_rep, dtype=float)
                    for r_i in range(n_rep):
                        ve[r_i] = np.mean(np.diff(rng.permutation(rsd_sub)) ** 2) / 2.0
                else:
                    x_base = x_sub.astype(
                        object if x_sub.dtype.kind not in ("i", "u", "f") else float,
                        copy=True,
                    )
                    f0 = _term_contribution_without_by(model, i, x_base)
                    coords = np.empty_like(cols, dtype=float)
                    norm_cols = np.empty_like(cols, dtype=float)
                    for c_j, f_idx in enumerate(feats):
                        col_j = cols[:, c_j]
                        c_min, c_max = float(np.min(col_j)), float(np.max(col_j))
                        shifted = col_j - c_min
                        span = float(np.max(shifted))
                        norm_cols[:, c_j] = shifted / span if span > 0.0 else 0.0
                        dx = (c_max - c_min) / 1000.0
                        if dx > 0.0:
                            x_p = x_base.copy()
                            x_p[:, f_idx] = col_j + dx
                            gr = float(
                                np.mean(
                                    np.abs(
                                        _term_contribution_without_by(model, i, x_p) - f0
                                    )
                                )
                            ) / dx
                            coords[:, c_j] = gr * norm_cols[:, c_j]
                        else:
                            coords[:, c_j] = 0.0
                    if np.all(coords == 0.0):
                        coords = norm_cols
                    nn = min(3, nr - 1)
                    raw_ni = cKDTree(coords).query(coords, k=nn + 1)[1]
                    not_self = raw_ni != np.arange(nr)[:, None]
                    keep = not_self & (np.cumsum(not_self, axis=1) <= nn)
                    ni = raw_ni[keep].reshape(nr, nn)
                    v_obs = float(np.mean((rsd_sub[:, None] - rsd_sub[ni]) ** 2) / 2.0)
                    ve = np.empty(n_rep, dtype=float)
                    for r_i in range(n_rep):
                        rsdr = rng.permutation(rsd_sub)
                        ve[r_i] = np.mean((rsdr[:, None] - rsdr[ni]) ** 2) / 2.0
                if np.isfinite(v_obs) and np.isfinite(ms_rsd) and ms_rsd > 0.0:
                    p_val = float(np.mean(ve < v_obs))
                    k_index = v_obs / ms_rsd

        rows.append(
            {
                "term": label,
                "k_prime": k_prime,
                "edf": edf,
                "k_index": k_index,
                "p_value": p_val,
            }
        )

    stats = getattr(model, "statistics_", {}) or {}
    method = stats.get("method")
    if method is None:
        if getattr(model, "_scale_is_var", False):
            method = "REML"
        else:
            method = "UBRE" if "UBRE" in stats else "GCV"
    opt = stats.get("optimizer") or {}
    diag_lines, rank = _format_optimizer_diag(
        stats, len(model.coef_), method, bool(getattr(model, "_scale_is_var", False))
    )

    lines = [
        *diag_lines,
        "",
        "Basis dimension (k) checking results. Low p-value (k-index < 1) may",
        "indicate that k is too low, especially if edf is close to k'.",
        "",
        "          k'   edf k-index p-value",
    ]
    for row in rows:
        ki = f"{row['k_index']:7.3f}" if np.isfinite(row["k_index"]) else "     NA"
        pv = f"{row['p_value']:7.4g}" if np.isfinite(row["p_value"]) else "     NA"
        lines.append(f"{row['term']:9s} {row['k_prime']:3d} {row['edf']:5.2f} {ki} {pv}")

    if plot:
        model.plot_diagnostics(x, y_arr, weights=w_arr, offset=off_arr)

    return {
        "terms": rows,
        "k_prime": [r["k_prime"] for r in rows],
        "edf": [r["edf"] for r in rows],
        "k_index": [r["k_index"] for r in rows],
        "p_value": [r["p_value"] for r in rows],
        "method": method,
        "optimizer": dict(opt) if opt else None,
        "rank": rank,
        "n": len(y_arr),
        "summary": "\n".join(lines),
    }


class _ConcurvityResult(np.ndarray):
    """Concurvity matrix with mgcv-style row and column labels."""

    rows: tuple[str, ...]
    columns: list[str]

    def __new__(cls, arr: np.ndarray, labels: list[str]):
        obj = np.asarray(arr, dtype=float).view(cls)
        obj.rows = ("worst", "observed", "estimate")
        obj.columns = list(labels)
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self.rows = getattr(obj, "rows", ("worst", "observed", "estimate"))
        self.columns = getattr(obj, "columns", [])


def _concurvity_measures(
    Xi: np.ndarray, Xj: np.ndarray, beta: np.ndarray
) -> tuple[float, float, float]:
    if Xj.shape[1] == 0:
        return 0.0, float("nan"), float("nan")
    eps = np.finfo(float).eps
    if Xi.shape[1] > 0:
        Ui, si, _ = np.linalg.svd(Xi, full_matrices=False)
        tol_i = max(Xi.shape) * eps * (float(si[0]) if si.size else 0.0)
        Qi = Ui[:, si > tol_i]
    else:
        Qi = np.zeros((Xi.shape[0], 0), dtype=float)
    Uj, sj, _ = np.linalg.svd(Xj, full_matrices=False)
    tol_j = max(Xj.shape) * eps * (float(sj[0]) if sj.size else 0.0)
    Qj = Uj[:, sj > tol_j]
    if Qi.shape[1] == 0 or Qj.shape[1] == 0:
        worst = 0.0
    else:
        sv = np.linalg.svd(Qi.T @ Qj, compute_uv=False)
        worst = float(min(1.0, sv[0] ** 2)) if sv.size else 0.0
    P_Xj = Qi.T @ Xj if Qi.shape[1] > 0 else np.zeros((0, Xj.shape[1]), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom_obs = float(np.sum((Xj @ beta) ** 2))
        observed = (
            float(min(1.0, np.sum((P_Xj @ beta) ** 2) / denom_obs))
            if denom_obs > 0.0
            else float("nan")
        )
        denom_est = float(np.sum(Xj**2))
        estimate = (
            float(min(1.0, np.sum(P_Xj**2) / denom_est))
            if denom_est > 0.0
            else float("nan")
        )
    return worst, observed, estimate


def concurvity(model: Any, full: bool = True) -> Any:
    """Compute mgcv-style concurvity for smooth terms.

    Uses the training model matrix in mgcv coefficient order (intercept,
    parametric terms, then smooths). ``full=True`` returns a 3 x n_groups
    matrix with rows ``worst``, ``observed``, and ``estimate``; ``full=False``
    returns a dict of the three pairwise matrices. As in mgcv 1.9.4, the
    ``para`` column covers the first model-matrix column (the intercept when
    present), and models without smooth terms raise ``ValueError``.
    """
    model._check_fitted()
    if getattr(model, "_training_x", None) is None:
        raise RuntimeError("Training covariates are not available.")
    Xfull = np.asarray(model.model_matrix(), dtype=float)
    coef = np.asarray(model.coef_, dtype=float)
    blocks: list[np.ndarray] = []
    coef_blocks: list[np.ndarray] = []
    smooth_groups: list[tuple[int, int, str]] = []
    col = 0
    if model.fit_intercept:
        blocks.append(Xfull[:, -1:])
        coef_blocks.append(coef[-1:])
        col = 1
    smooth_flags = [_is_smooth_term(term) for term in model._terms]
    for j, _term in enumerate(model._terms):
        if smooth_flags[j]:
            continue
        s0, s1 = model._coef_slices[j]
        q = s1 - s0
        blocks.append(Xfull[:, s0:s1])
        coef_blocks.append(coef[s0:s1])
        col += q
    for j, term in enumerate(model._terms):
        if not smooth_flags[j]:
            continue
        s0, s1 = model._coef_slices[j]
        q = s1 - s0
        smooth_groups.append((col, col + q, model._term_label(term)))
        blocks.append(Xfull[:, s0:s1])
        coef_blocks.append(coef[s0:s1])
        col += q
    if not smooth_groups:
        raise ValueError("nothing to do for this model (no smooth terms)")
    X = np.column_stack(blocks) if blocks else Xfull
    coef_mg = np.concatenate(coef_blocks) if coef_blocks else np.zeros(0)
    groups: list[tuple[int, int, str]] = list(smooth_groups)
    if min(st[0] for st in smooth_groups) > 0:
        # mgcv 1.9.4 prepends start=1 then computes stop=min(start)-1=0, so its
        # "para" group selects only the first model-matrix column.
        groups = [(0, 1, "para"), *groups]
    if np.any(~np.isfinite(X)):
        X = X[np.all(np.isfinite(X), axis=1)]
    _, Rfull = np.linalg.qr(X, mode="reduced")
    if Rfull.shape[0] < X.shape[1]:
        Rfull = np.vstack(
            [Rfull, np.zeros((X.shape[1] - Rfull.shape[0], X.shape[1]))]
        )
    labels = [g[2] for g in groups]
    m = len(groups)
    if full:
        out = np.zeros((3, m), dtype=float)
        all_cols = np.arange(X.shape[1])
        for i, (s0, s1, _) in enumerate(groups):
            cols = np.arange(s0, s1)
            other = np.setdiff1d(all_cols, cols)
            beta = coef_mg[s0:s1]
            out[:, i] = _concurvity_measures(Rfull[:, other], Rfull[:, cols], beta)
        return _ConcurvityResult(out, labels)
    measures = [np.ones((m, m), dtype=float) for _ in range(3)]
    for i, (s0_i, s1_i, _) in enumerate(groups):
        Xi = Rfull[:, s0_i:s1_i]
        for j, (s0_j, s1_j, _) in enumerate(groups):
            if i == j:
                continue
            Xj = Rfull[:, s0_j:s1_j]
            beta = coef_mg[s0_j:s1_j]
            w, o, e = _concurvity_measures(Xi, Xj, beta)
            measures[0][i, j] = w
            measures[1][i, j] = o
            measures[2][i, j] = e
    return {
        "worst": measures[0],
        "observed": measures[1],
        "estimate": measures[2],
    }


def compare_anova(
    model: Any,
    *others: Any,
    test: str | None = None,
    dispersion: float | None = None,
    freq: bool = False,
) -> dict[str, Any]:
    """Compare nested GAM fits via residual deviance and F/chi-square tests."""
    model._check_fitted()
    if not others:
        if test is not None:
            import warnings

            warnings.warn("test argument ignored", UserWarning, stacklevel=2)
        data = model.summary_dict(freq=freq, dispersion=dispersion)
        data["res_df"] = data["residual_df"]
        return data

    if test is not None and test not in ("F", "Chisq", "LRT"):
        raise ValueError(
            f"Un-supported test '{test}'. Choose 'F', 'Chisq', or 'LRT'."
        )
    if dispersion is not None:
        dispersion = _validate_scale(dispersion)

    models: tuple[Any, ...] = (model, *others)
    n_samples_set = set()
    family_keys: set[tuple[str, str]] = set()
    res_dfs: list[float] = []
    res_devs: list[float] = []
    responses = []
    weights_list = []
    for m in models:
        m._check_fitted()
        st = m.statistics_
        n = int(st["n_samples"])
        n_samples_set.add(n)
        fam_m = getattr(m, "_fam", None)
        family_keys.add(
            (fam_m.name, fam_m.link.name) if fam_m is not None else ("gaussian", "identity")
        )
        edf1 = float(st.get("edof1", st["edof"]))
        dfc = float(st.get("edof_aic", st["edof"])) - float(st["edof"])
        res_dfs.append(float(n - edf1 - dfc))
        res_devs.append(float(st["rss"]))
        responses.append(getattr(m, "_training_y", None))
        w_m = getattr(m, "_training_weights", None)
        if w_m is None:
            weights_list.append(np.ones(n, dtype=float))
        else:
            weights_list.append(np.asarray(w_m, dtype=float))
    if len(n_samples_set) != 1:
        raise ValueError("All models passed to anova() must be fitted on the same number of observations.")
    if len(family_keys) != 1:
        raise ValueError("All models passed to anova() must share the same family and link.")
    if all(y is not None for y in responses):
        y0 = np.asarray(responses[0], dtype=float)
        for y_other in responses[1:]:
            y_o = np.asarray(y_other, dtype=float)
            if y_o.shape != y0.shape or not np.array_equal(y0, y_o):
                raise ValueError(
                    "All models passed to anova() must be fitted to the same response."
                )
    w0 = weights_list[0]
    for w_o in weights_list[1:]:
        if w_o.shape != w0.shape or not np.array_equal(w0, w_o):
            raise ValueError(
                "All models passed to anova() must be fitted with the same weights."
            )

    big_idx = int(np.argmin(res_dfs))
    big_m = models[big_idx]
    big_s = float(big_m.statistics_["scale"])
    default_disp = big_s if big_m._scale_is_var else big_s**2
    disp_df = res_dfs[big_idx]
    all_known_scale = all(
        not bool(m.statistics_.get("scale_estimated", True)) for m in models
    )
    test_eff = (
        "Chisq"
        if (
            test in ("Chisq", "LRT")
            or (test is None and (dispersion is not None or all_known_scale))
        )
        else "F"
    )
    chi_scale = dispersion if dispersion is not None else default_disp

    dfs: list[float | None] = [None]
    devs: list[float | None] = [None]
    f_stats: list[float | None] = [None]
    chisqs: list[float | None] = [None]
    p_values: list[float | None] = [None]
    for i in range(1, len(models)):
        df_i = res_dfs[i - 1] - res_dfs[i]
        dev_i = res_devs[i - 1] - res_devs[i]
        f_i = float("nan")
        chi_i = float("nan")
        p_i = float("nan")
        if df_i != 0.0 and dev_i * df_i >= 0.0:
            abs_df = abs(df_i)
            abs_dev = abs(dev_i)
            if test_eff == "F":
                disp_i = dispersion if dispersion is not None else default_disp
                if disp_i > 0.0 and disp_df > 0.0:
                    f_i = float((abs_dev / abs_df) / disp_i)
                    if f_i >= 0.0:
                        p_i = float(stats.f.sf(f_i, abs_df, disp_df))
                    else:
                        f_i = float("nan")
            elif chi_scale > 0.0:
                chi_i = float(abs_dev / chi_scale)
                p_i = float(stats.chi2.sf(chi_i, abs_df))
        dfs.append(df_i)
        devs.append(dev_i)
        f_stats.append(f_i)
        chisqs.append(chi_i)
        p_values.append(p_i)

    lines = [
        "Analysis of Deviance Table",
        "",
    ]
    if test_eff == "F":
        lines.append("Model  Resid. Df Resid. Dev      Df Deviance       F  Pr(>F)")
    else:
        lines.append("Model  Resid. Df Resid. Dev      Df Deviance Pr(>Chi)")
    for i, m in enumerate(models):
        df_val = dfs[i]
        dv_val = devs[i]
        f_val = f_stats[i]
        p_val = p_values[i]
        df_s = f"{df_val:7.3f}" if df_val is not None else "       "
        dv_s = f"{dv_val:8.4f}" if dv_val is not None else "        "
        if test_eff == "F":
            stat_s = (
                f"{f_val:7.3f}"
                if f_val is not None and np.isfinite(f_val)
                else "       "
            )
        else:
            stat_s = ""
        p_s = (
            f"{p_val:8.4g}"
            if p_val is not None and np.isfinite(p_val)
            else "        "
        )
        lines.append(
            f"{i + 1:5d}  {res_dfs[i]:9.3f} {res_devs[i]:10.4f} {df_s} {dv_s} {stat_s} {p_s}  # {m.formula}"
        )

    return {
        "res_df": res_dfs,
        "res_dev": res_devs,
        "df": dfs,
        "deviance": devs,
        "f_stat": f_stats,
        "chisq": chisqs,
        "p_value": p_values,
        "test": test_eff,
        "summary": "\n".join(lines),
    }
