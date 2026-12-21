"""Basis-dimension checking and nested-model ANOVA helpers for GAMs."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.spatial import cKDTree


def _term_contribution_without_by(
    model: Any, term_idx: int, x: np.ndarray
) -> np.ndarray:
    """Evaluate term contribution with its by-variable factor bypassed."""
    term = model._terms[term_idx]
    if getattr(term, "by", None) is None:
        return model.partial_dependence(term_idx, x)
    term_no_by = copy.copy(term)
    term_no_by.by = None
    start, end = model._coef_slices[term_idx]
    return term_no_by.build_columns(x) @ model.coef_[start:end]


def check_basis_dim(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    subsample: int = 5000,
    n_rep: int = 400,
    seed: Optional[int] = None,
    plot: bool = False,
    weights: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Run mgcv-style basis dimension adequacy checks using weighted residuals.

    Numerically zero weighted residuals (exact fits / constant responses) return
    NaN k-index and p-value as a safety guard instead of mgcv's roundoff-driven
    ``p=0``/``NaN`` values.
    """
    from ._base import _require_int, _validate_weights, _validate_y

    model._check_fitted()
    subsample = _require_int(subsample, "subsample")
    n_rep = _require_int(n_rep, "n_rep")
    if subsample < 1 or n_rep < 1:
        raise ValueError("subsample and n_rep must be >= 1.")
    x_arr = model._reshape_x(x)
    y_arr = _validate_y(y)
    if len(x_arr) != len(y_arr):
        raise ValueError(f"x length ({len(x_arr)}) must match y length ({len(y_arr)}).")

    if weights is not None:
        w_arr = _validate_weights(weights, len(y_arr))
    else:
        stored = getattr(model, "_training_weights", None)
        w_arr = (
            np.asarray(stored, dtype=float)
            if stored is not None and len(stored) == len(y_arr)
            else None
        )
    rsd = y_arr - model.predict(x_arr)
    if w_arr is not None:
        rsd = np.sqrt(w_arr) * rsd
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

    rows: List[Dict[str, Any]] = []
    for i, t in enumerate(model._terms):
        tname = type(t).__name__
        if "SplineTerm" not in tname and "TensorTerm" not in tname:
            continue
        feats = list(getattr(t, "features", None) or [t.feature])
        by_str = f",by={t.by}" if getattr(t, "by", None) is not None else ""
        label = (
            f"s({t.feature}{by_str})"
            if "SplineTerm" in tname
            else f"{getattr(t, 'kind', 'te')}({','.join(str(f) for f in feats)}{by_str})"
        )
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
                    ni = cKDTree(coords).query(coords, k=nn + 1)[1][:, 1:]
                    v_obs = float(np.mean((rsd_sub[:, None] - rsd_sub[ni]) ** 2) / 2.0)
                    ve = np.empty(n_rep, dtype=float)
                    for r_i in range(n_rep):
                        rsdr = rng.permutation(rsd_sub)
                        ve[r_i] = np.mean((rsdr[:, None] - rsdr[ni]) ** 2) / 2.0
                if np.isfinite(v_obs) and np.isfinite(ms_rsd) and ms_rsd > 0.0:
                    p_val = float(np.mean(ve < v_obs))
                    k_index = v_obs / ms_rsd
            except (ValueError, TypeError):
                pass

        rows.append(
            {
                "term": label,
                "k_prime": k_prime,
                "edf": edf,
                "k_index": k_index,
                "p_value": p_val,
            }
        )

    lines = [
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
        model.plot_diagnostics(x_arr, y_arr)

    return {
        "terms": rows,
        "k_prime": [r["k_prime"] for r in rows],
        "edf": [r["edf"] for r in rows],
        "k_index": [r["k_index"] for r in rows],
        "p_value": [r["p_value"] for r in rows],
        "summary": "\n".join(lines),
    }


def _single_model_anova_result(model: Any) -> Dict[str, Any]:
    """Structured mgcv-like single-model anova/summary tables."""
    model._check_fitted()
    st = model.statistics_
    n = int(st["n_samples"])
    df_res = max(n - float(st["edof"]), 1.0)
    tiny = np.finfo(float).tiny

    p_rows: List[Dict[str, Any]] = []
    p_terms_rows: List[Dict[str, Any]] = []
    s_rows: List[Dict[str, Any]] = []

    def _add_param(name: str, idx: int) -> None:
        b = float(model.coef_[idx])
        se_b = float(st["se"][idx])
        if se_b > 0.0:
            tb = b / se_b
            pb = float(2.0 * stats.t.sf(abs(tb), df=df_res))
        else:
            tb, pb = 0.0, 1.0
        p_rows.append(
            {"name": name, "estimate": b, "se": se_b, "t": tb, "p_value": pb}
        )

    if getattr(model, "fit_intercept", False):
        _add_param("(Intercept)", len(model.coef_) - 1)
    for i, t in enumerate(model._terms):
        tname = type(t).__name__
        start = model._coef_slices[i][0]
        if "FactorTerm" in tname:
            levels = (
                t._levels[1:]
                if t.coding == "dummy" and not getattr(t, "full_levels", False)
                else t._levels
            )
            for j, level in enumerate(levels):
                lvl_str = (
                    f"{level:g}"
                    if isinstance(level, (int, float, np.number))
                    else str(level)
                )
                _add_param(f"f({t.feature}){lvl_str}", start + j)
            p_terms_rows.append(
                {
                    "name": f"f({t.feature})",
                    "df": float(st["ref_df_per_term"][i]),
                    "f": float(st["f_stat_per_term"][i]),
                    "p_value": float(st["p_values_per_term"][i]),
                }
            )
        elif "LinearTerm" in tname:
            _add_param(f"l({t.feature})", start)
            p_terms_rows.append(
                {
                    "name": f"l({t.feature})",
                    "df": float(st["ref_df_per_term"][i]),
                    "f": float(st["f_stat_per_term"][i]),
                    "p_value": float(st["p_values_per_term"][i]),
                }
            )
        elif "SplineTerm" in tname or "TensorTerm" in tname:
            by_str = f",by={t.by}" if getattr(t, "by", None) is not None else ""
            if "SplineTerm" in tname:
                label = f"s({t.feature}{by_str})"
            else:
                feats = getattr(t, "features", [])
                kind = getattr(t, "kind", "te")
                label = f"{kind}({','.join(str(f) for f in feats)}{by_str})"
            s_rows.append(
                {
                    "term": label,
                    "edf": float(st["edf_per_term"][i]),
                    "ref_df": float(st["ref_df_per_term"][i]),
                    "f": float(st["f_stat_per_term"][i]),
                    "p_value": float(st["p_values_per_term"][i]),
                }
            )

    return {
        "p_table": p_rows,
        "p_terms_table": p_terms_rows,
        "pTerms_table": p_terms_rows,
        "s_table": s_rows,
        "res_df": float(n - float(st["edof"])),
        "n": n,
        "summary": model.summary(),
    }


def compare_anova(
    model: Any,
    *others: Any,
    test: Optional[str] = None,
    dispersion: Optional[float] = None,
    freq: bool = False,
) -> Dict[str, Any]:
    """Compare nested Gaussian GAM fits via residual deviance and F/chi-square tests."""
    model._check_fitted()
    if not others:
        if test is not None:
            import warnings

            warnings.warn("test argument ignored", UserWarning, stacklevel=2)
        return _single_model_anova_result(model)

    if test is not None and test not in ("F", "Chisq", "LRT"):
        raise ValueError(
            f"Un-supported test '{test}'. Choose 'F', 'Chisq', or 'LRT'."
        )
    if dispersion is not None:
        if (
            isinstance(dispersion, bool)
            or not np.isfinite(float(dispersion))
            or float(dispersion) <= 0.0
        ):
            raise ValueError("dispersion must be finite and positive.")
        dispersion = float(dispersion)

    models: Tuple[Any, ...] = (model, *others)
    n_samples_set = set()
    res_dfs: List[float] = []
    res_devs: List[float] = []
    responses = []
    for m in models:
        m._check_fitted()
        st = m.statistics_
        n = int(st["n_samples"])
        n_samples_set.add(n)
        edf1 = float(st.get("edof1", st["edof"]))
        dfc = float(st.get("edof_aic", st["edof"])) - float(st["edof"])
        res_dfs.append(float(n - edf1 - dfc))
        res_devs.append(float(st["rss"]))
        responses.append(getattr(m, "_training_y", None))
    if len(n_samples_set) != 1:
        raise ValueError("All models passed to anova() must be fitted on the same number of observations.")
    if all(y is not None for y in responses):
        y0 = np.asarray(responses[0], dtype=float)
        for y_other in responses[1:]:
            y_o = np.asarray(y_other, dtype=float)
            if y_o.shape != y0.shape or not np.array_equal(y0, y_o):
                raise ValueError(
                    "All models passed to anova() must be fitted to the same response."
                )

    big_idx = int(np.argmin(res_dfs))
    big_m = models[big_idx]
    big_s = float(big_m.statistics_["scale"])
    default_disp = big_s if big_m._scale_is_var else big_s**2
    disp_df = res_dfs[big_idx]
    test_eff = (
        "Chisq"
        if (test in ("Chisq", "LRT") or (test is None and dispersion is not None))
        else "F"
    )
    chi_scale = dispersion if dispersion is not None else default_disp

    dfs: List[Optional[float]] = [None]
    devs: List[Optional[float]] = [None]
    f_stats: List[Optional[float]] = [None]
    chisqs: List[Optional[float]] = [None]
    p_values: List[Optional[float]] = [None]
    for i in range(1, len(models)):
        df_i = res_dfs[i - 1] - res_dfs[i]
        dev_i = res_devs[i - 1] - res_devs[i]
        f_i = float("nan")
        chi_i = float("nan")
        p_i = float("nan")
        if dev_i >= 0.0 and df_i > 0.0:
            if test_eff == "F":
                disp_i = dispersion if dispersion is not None else default_disp
                if disp_i > 0.0 and disp_df > 0.0:
                    f_i = float((dev_i / df_i) / disp_i)
                    if f_i >= 0.0:
                        p_i = float(stats.f.sf(f_i, df_i, disp_df))
                    else:
                        f_i = float("nan")
            else:
                chi_i = float(dev_i / chi_scale)
                p_i = float(stats.chi2.sf(chi_i, df_i))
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
        df_s = f"{dfs[i]:7.3f}" if dfs[i] is not None else "       "
        dv_s = f"{devs[i]:8.4f}" if devs[i] is not None else "        "
        if test_eff == "F":
            stat_s = (
                f"{f_stats[i]:7.3f}"
                if f_stats[i] is not None and np.isfinite(f_stats[i])
                else "       "
            )
        else:
            stat_s = ""
        p_s = (
            f"{p_values[i]:8.4g}"
            if p_values[i] is not None and np.isfinite(p_values[i])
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
