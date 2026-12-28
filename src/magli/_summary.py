"""Structured summary tables and formatted regression output for GAM models."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._terms import _is_smooth_term
from ._validation import _validate_scale


def _term_rows(
    model: Any,
    *,
    se_all: np.ndarray | None = None,
    cov_scaled: np.ndarray | None = None,
    est_disp: bool | None = None,
    recompute_param_terms: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect parametric coefficient rows, parametric term rows, and smooth rows."""
    st = model.statistics_
    n = int(st["n_samples"])
    residual_df = float(n - float(st["edof"]))
    if est_disp is None:
        est_disp = bool(st.get("scale_estimated", True))
    if se_all is None:
        se_all = np.asarray(st["se"], dtype=float)
    is_const_int = (
        est_disp
        and bool(st.get("constant_response", False))
        and not bool(st.get("saturated", False))
        and bool(getattr(model, "fit_intercept", False))
    )
    p_rows: list[dict[str, Any]] = []
    p_terms_rows: list[dict[str, Any]] = []
    s_rows: list[dict[str, Any]] = []

    def _param_row(name: str, idx: int) -> dict[str, Any]:
        b = float(model.coef_[idx])
        se_b = float(se_all[idx])
        if is_const_int and name != "(Intercept)":
            stat_b, p_b = 0.0, 1.0
        elif not np.isfinite(se_b) or (
            est_disp and bool(st.get("saturated", False))
        ):
            stat_b, p_b = float("nan"), float("nan")
        elif se_b > 0.0:
            stat_b = b / se_b
            if est_disp:
                p_b = (
                    float(2.0 * stats.t.sf(abs(stat_b), df=residual_df))
                    if residual_df > 0.0
                    else float("nan")
                )
            else:
                p_b = float(2.0 * stats.norm.sf(abs(stat_b)))
        elif b != 0.0:
            stat_b = float(np.copysign(np.inf, b))
            p_b = 0.0 if (not est_disp or residual_df > 0.0) else float("nan")
        else:
            stat_b, p_b = float("nan"), float("nan")
        return {
            "name": name,
            "estimate": b,
            "se": se_b,
            "t": stat_b,
            "stat": stat_b,
            "p_value": p_b,
        }

    def _param_term_row(name: str, i: int, start: int, end: int) -> dict[str, Any]:
        if is_const_int:
            return {
                "name": name,
                "df": 0.0,
                "f": 0.0,
                "chi_sq": 0.0,
                "stat": 0.0,
                "p_value": 1.0,
            }
        if recompute_param_terms and cov_scaled is not None:
            b_vec = np.asarray(model.coef_[start:end], dtype=float)
            if est_disp and bool(st.get("saturated", False)):
                return {
                    "name": name,
                    "df": float(len(b_vec)),
                    "f": float("nan"),
                    "chi_sq": float("nan"),
                    "stat": float("nan"),
                    "p_value": float("nan"),
                }
            V = cov_scaled[start:end, start:end]
            if not (np.all(np.isfinite(V)) and np.all(np.isfinite(b_vec))):
                return {
                    "name": name,
                    "df": float(len(b_vec)),
                    "f": float("nan"),
                    "chi_sq": float("nan"),
                    "stat": float("nan"),
                    "p_value": float("nan"),
                }
            if len(b_vec) == 1:
                var_b = float(V[0, 0])
                if var_b > 0.0:
                    chi_b = float(b_vec[0] * b_vec[0] / var_b)
                elif b_vec[0] != 0.0:
                    return {
                        "name": name,
                        "df": 1.0,
                        "f": float("inf") if est_disp else float("nan"),
                        "chi_sq": float("inf"),
                        "stat": float("inf"),
                        "p_value": 0.0 if (not est_disp or residual_df > 0.0) else float("nan"),
                    }
                else:
                    chi_b = float("nan")
                df_b = 1.0
            else:
                ev, vec = np.linalg.eigh(0.5 * (V + V.T))
                max_ev = float(ev[-1]) if ev.size else 0.0
                tol = max(max_ev, 0.0) * np.finfo(float).eps ** 0.5
                keep = ev > tol
                df_b = float(np.sum(keep))
                if df_b <= 0.0:
                    if np.any(b_vec != 0.0):
                        return {
                            "name": name,
                            "df": float(len(b_vec)),
                            "f": float("inf") if est_disp else float("nan"),
                            "chi_sq": float("inf"),
                            "stat": float("inf"),
                            "p_value": 0.0 if (not est_disp or residual_df > 0.0) else float("nan"),
                        }
                    chi_b = 0.0
                else:
                    V_pinv = (vec[:, keep] / ev[keep][None, :]) @ vec[:, keep].T
                    chi_b = float(b_vec @ V_pinv @ b_vec)
            if est_disp:
                f_b = chi_b / df_b if df_b > 0.0 else float("nan")
                p_b = (
                    float(stats.f.sf(f_b, df_b, residual_df))
                    if df_b > 0.0 and residual_df > 0.0 and np.isfinite(f_b)
                    else float("nan")
                )
                stat_b = f_b
            else:
                f_b = float("nan")
                stat_b = chi_b
                p_b = (
                    float(stats.chi2.sf(chi_b, df_b))
                    if df_b > 0.0 and np.isfinite(chi_b)
                    else float("nan")
                )
            return {
                "name": name,
                "df": df_b,
                "f": f_b,
                "chi_sq": chi_b,
                "stat": stat_b,
                "p_value": p_b,
            }
        f_val = float(st["f_stat_per_term"][i])
        df_val = float(st["ref_df_per_term"][i])
        return {
            "name": name,
            "df": df_val,
            "f": f_val,
            "chi_sq": f_val * df_val,
            "stat": f_val,
            "p_value": float(st["p_values_per_term"][i]),
        }

    if getattr(model, "fit_intercept", False):
        p_rows.append(_param_row("(Intercept)", len(model.coef_) - 1))
    for i, t in enumerate(model._terms):
        tname = type(t).__name__
        start, end = model._coef_slices[i]
        if "FactorTerm" in tname:
            levels = (
                t._levels[1:]
                if t.coding == "dummy" and not getattr(t, "full_levels", False)
                else t._levels
            )
            col = model._col_name(t.feature)
            for j, level in enumerate(levels):
                lvl_str = (
                    f"{level:g}"
                    if isinstance(level, (int, float, np.number))
                    else str(level)
                )
                p_rows.append(_param_row(f"f({col}){lvl_str}", start + j))
            p_terms_rows.append(_param_term_row(f"f({col})", i, start, end))
        elif "LinearTerm" in tname:
            col = model._col_name(t.feature)
            p_rows.append(_param_row(f"l({col})", start))
            p_terms_rows.append(_param_term_row(f"l({col})", i, start, end))
        elif _is_smooth_term(t):
            label = model._term_label(t)
            f_val = float(st["f_stat_per_term"][i])
            ref_val = float(st["ref_df_per_term"][i])
            if est_disp:
                f_out, chi_out = f_val, f_val * ref_val
            else:
                f_out, chi_out = float("nan"), f_val
            s_rows.append(
                {
                    "term": label,
                    "edf": float(st["edf_per_term"][i]),
                    "ref_df": ref_val,
                    "f": f_out,
                    "chi_sq": chi_out,
                    "stat": f_val,
                    "p_value": float(st["p_values_per_term"][i]),
                }
            )
    return p_rows, p_terms_rows, s_rows


def _recompute_smooth_tests_for_dispersion(
    model: Any,
    st: dict[str, Any],
    disp_used: float,
    sig2: float,
    s_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recompute smooth term chi-square tests with Vp scaled by known dispersion."""
    R_fit = st.get("R")
    term_R = st.get("_term_R")
    Vp = st.get("Vp")
    Vp_unsc_stored = st.get("Vp_unscaled")
    if Vp_unsc_stored is not None:
        Vp_unsc_arr: np.ndarray | None = np.asarray(Vp_unsc_stored, dtype=float)
    elif Vp is not None and np.isfinite(sig2) and sig2 > 0.0:
        Vp_unsc_arr = np.asarray(Vp, dtype=float) / sig2
    else:
        Vp_unsc_arr = None
    if not (
        R_fit is not None
        and Vp_unsc_arr is not None
        and np.all(np.isfinite(Vp_unsc_arr))
    ):
        return s_rows
    R_arr = np.asarray(R_fit, dtype=float)
    Vp_scaled = disp_used * Vp_unsc_arr
    S_final = st.get("_S_final")
    if S_final is not None:
        from .wood._inference import _compute_term_tests

        fam_obj = getattr(model, "_fam", None)
        if (
            model._training_weights is not None
            and (fam_obj is None or fam_obj.is_gaussian_identity)
        ):
            w_pos = np.asarray(model._training_weights, dtype=float)
            w_pos = w_pos[w_pos > 0.0]
            w_scale = float(np.mean(w_pos)) if w_pos.size else 1.0
        else:
            w_scale = 1.0
        edf_c = np.asarray(st["edof_per_coef"], dtype=float)
        edf1_c = np.asarray(st.get("_edof1_per_coef", edf_c), dtype=float)
        # Match gam(..., sp=m$sp, scale=dispersion) (mgcv::summary.gam forgets to update
        # object$sig2 <- dispersion before calling reTest(), leaving bs='re' unscaled).
        _, stats_all, pvals_all, refs_all = _compute_term_tests(
            np.asarray(model.coef_, dtype=float),
            R_arr,
            np.asarray(S_final, dtype=float),
            Vp_scaled,
            disp_used / w_scale,
            model._coef_slices,
            st.get("_pen_bounds", []),
            edf_c,
            edf1_c,
            -1.0,
            S_unit=st.get("_S_unit"),
            ref_df_override=(
                None
                if (st.get("saturated") or st.get("constant_response"))
                else st.get("ref_df_per_term")
            ),
        )
    else:
        from .wood._tests import wood_test_stat

        stats_all, pvals_all, refs_all = [], [], []
        fallback_ranks = st.get("_term_rank", st["ref_df_per_term"])
        for i, t in enumerate(model._terms):
            if not _is_smooth_term(t):
                stats_all.append(float("nan"))
                pvals_all.append(float("nan"))
                refs_all.append(float("nan"))
                continue
            start, end = model._coef_slices[i]
            X_t = term_R[i] if term_R is not None else R_arr[:, start:end]
            rank_in = float(st["ref_df_per_term"][i])
            if not np.isfinite(rank_in) or rank_in <= 0.0:
                rank_in = float(fallback_ranks[i])
            if not np.isfinite(rank_in) or rank_in <= 0.0:
                stats_all.append(float("nan"))
                pvals_all.append(float("nan"))
                refs_all.append(float("nan"))
                continue
            stat_s, p_s, rank_s = wood_test_stat(
                np.asarray(model.coef_[start:end], dtype=float),
                X_t,
                Vp_scaled[start:end, start:end],
                rank_in,
                -1.0,
            )
            stats_all.append(float(stat_s))
            pvals_all.append(float(p_s))
            refs_all.append(float(rank_s))
    new_s_rows = []
    for i, t in enumerate(model._terms):
        tname = type(t).__name__
        if "SplineTerm" not in tname and "TensorTerm" not in tname:
            continue
        label = model._term_label(t)
        new_s_rows.append(
            {
                "term": label,
                "edf": float(st["edf_per_term"][i]),
                "ref_df": float(refs_all[i]),
                "f": float("nan"),
                "chi_sq": float(stats_all[i]),
                "stat": float(stats_all[i]),
                "p_value": float(pvals_all[i]),
            }
        )
    return new_s_rows


def _render_summary(model: Any, data: dict[str, Any]) -> str:
    """Render structured summary tables as the human-readable summary string."""
    family = getattr(model, "_fam", None)
    fam_name = family.name if family is not None else "gaussian"
    link_name = family.link.name if family is not None else "identity"
    lines = [
        "",
        f"Family: {fam_name} ",
        f"Link function: {link_name} ",
        "",
        f"Formula: {data['formula']}",
        "",
    ]
    p_rows = data["p_table"]
    est_disp = bool(data.get("est_disp", True))
    if p_rows:
        lines.append("Parametric coefficients:")
        if est_disp:
            lines.append("            Estimate Std. Error t value Pr(>|t|)")
        else:
            lines.append("            Estimate Std. Error z value Pr(>|z|)")
        for row in p_rows:
            lines.append(
                f"{row['name']:11s} {row['estimate']:10.4f} {row['se']:10.4f} "
                f"{row['stat']:7.3f} {row['p_value']:8.4g}"
            )
        lines.append("")
    s_rows = data["s_table"]
    if s_rows:
        lines.append("Approximate significance of smooth terms:")
        if est_disp:
            lines.append("          edf Ref.df      F p-value")
            for row in s_rows:
                lines.append(
                    f"{row['term']:9s} {row['edf']:6.2f} {row['ref_df']:6.3f} "
                    f"{row['stat']:6.3f} {row['p_value']:8.4g}"
                )
        else:
            lines.append("          edf Ref.df Chi.sq p-value")
            for row in s_rows:
                lines.append(
                    f"{row['term']:9s} {row['edf']:6.2f} {row['ref_df']:6.3f} "
                    f"{row['stat']:6.2f} {row['p_value']:8.4g}"
                )
        lines.append("")
    scale_val = float(data["scale"])
    if model._scale_is_var:
        scale_lbl = "Scale est."
        scale_disp = scale_val
    else:
        scale_lbl = "Scale est. (sd)"
        scale_disp = (
            float(np.sqrt(max(scale_val, 0.0)))
            if np.isfinite(scale_val)
            else scale_val
        )
    lines.extend(
        [
            f"R-sq.(adj) = {data['r_sq']:.4f}   Deviance explained = {data['dev_expl'] * 100:.1f}%",
            f"{data['method']} = {data['sp_criterion']:10.4f}  {scale_lbl} = {scale_disp:.4f}   n = {data['n']}",
        ]
    )
    if data.get("est_disp", True):
        if model.statistics_.get("constant_response", False):
            lines.append(
                "Note: constant response; smooth term tests are undefined (F=0, p=1)."
            )
        elif model.statistics_.get("saturated", False):
            lines.append(
                "Note: saturated model (n <= edof); term tests and scale are undefined."
            )
        elif model.statistics_.get("zero_scale", False):
            lines.append(
                "Note: exact fit (zero residual scale); scale reported as 0."
            )
    lines.append("")
    return "\n".join(lines)


def build_summary_dict(
    model: Any, freq: bool = False, dispersion: float | None = None
) -> dict[str, Any]:
    """Return structured mgcv-like summary tables and metadata."""
    model._check_fitted()
    st = model.statistics_
    n = int(st["n_samples"])
    residual_df = float(n - float(st["edof"]))
    if dispersion is not None:
        dispersion = _validate_scale(dispersion)

    cov = st.get("Ve") if freq else st.get("cov", st.get("Vp"))
    if cov is None:
        cov = st.get("Vp")
    cov = (
        np.asarray(cov, dtype=float)
        if cov is not None
        else np.eye(len(model.coef_), dtype=float)
    )
    scale_model = float(st["scale"])
    sig2 = scale_model if model._scale_is_var else scale_model**2
    unsc_key = "Ve_unscaled" if (freq or not model._scale_is_var) else "Vp_unscaled"
    cov_unscaled_stored = st.get(unsc_key)
    if cov_unscaled_stored is not None:
        cov_unscaled = np.asarray(cov_unscaled_stored, dtype=float)
    elif sig2 > 0.0:
        cov_unscaled = cov / sig2
    else:
        cov_unscaled = np.full_like(cov, np.nan)
    est_disp = dispersion is None and bool(st.get("scale_estimated", True))
    if dispersion is not None:
        cov_scaled = dispersion * cov_unscaled
        disp_used = dispersion
    else:
        cov_scaled = cov
        disp_used = sig2

    # Default path preserves the exact existing statistics; freq/dispersion
    # recompute tables from the requested covariance/scale.
    recompute = bool(freq or not est_disp)
    se_all = (
        np.sqrt(np.maximum(np.diag(cov_scaled), 0.0))
        if recompute
        else np.asarray(st["se"], dtype=float)
    )
    p_rows, p_terms_rows, s_rows = _term_rows(
        model,
        se_all=se_all,
        cov_scaled=cov_scaled,
        est_disp=est_disp,
        recompute_param_terms=recompute,
    )
    if dispersion is not None:
        s_rows = _recompute_smooth_tests_for_dispersion(
            model, st, disp_used, sig2, s_rows
        )

    family = getattr(model, "_fam", None)
    non_gaussian = family is not None and not family.is_gaussian_identity
    score_val = float(st.get("score", st["GCV"]))
    est_disp_flag = bool(st.get("scale_estimated", True))
    default_method = (
        "UBRE" if (non_gaussian and not est_disp_flag and "UBRE" in st) else "GCV"
    )
    method = str(st.get("method", getattr(model, "method", default_method))).upper()
    if method == "REML":
        method_label = "-REML"
    elif method == "ML":
        method_label = "-ML"
    elif method in ("P-REML", "P-ML"):
        method_label = method
    elif method == "UBRE" or (
        non_gaussian and not est_disp_flag and "UBRE" in st and method == "GCV"
    ):
        method_label = "UBRE"
    else:
        method_label = "GCV"
    p_coeff = np.array([row["estimate"] for row in p_rows], dtype=float)
    p_t = np.array([row["stat"] for row in p_rows], dtype=float)
    p_pv = np.array([row["p_value"] for row in p_rows], dtype=float)
    p_terms_df = np.array([row["df"] for row in p_terms_rows], dtype=float)
    p_terms_chi = np.array([row["chi_sq"] for row in p_terms_rows], dtype=float)
    p_terms_pv = np.array([row["p_value"] for row in p_terms_rows], dtype=float)
    s_edf = np.array([row["edf"] for row in s_rows], dtype=float)
    s_chi = np.array([row.get("chi_sq", row["stat"]) for row in s_rows], dtype=float)
    s_pv = np.array([row["p_value"] for row in s_rows], dtype=float)
    # Reorder coefficient-vector metadata to mgcv order (parametric first,
    # then smooth blocks) while p_table/pTerms/s_table keep mgcv row order.
    param_indices: list[int] = []
    smooth_indices: list[int] = []
    if getattr(model, "fit_intercept", False):
        param_indices.append(len(model.coef_) - 1)
    for i, t in enumerate(model._terms):
        start, end = model._coef_slices[i]
        tname = type(t).__name__
        if "SplineTerm" in tname or "TensorTerm" in tname:
            smooth_indices.extend(range(start, end))
        else:
            param_indices.extend(range(start, end))
    perm = np.asarray(param_indices + smooth_indices, dtype=int)
    if perm.size == len(model.coef_):
        se_order = se_all[perm]
        cov_scaled_order = cov_scaled[np.ix_(perm, perm)]
        cov_unscaled_order = cov_unscaled[np.ix_(perm, perm)]
    else:
        se_order = se_all
        cov_scaled_order = cov_scaled
        cov_unscaled_order = cov_unscaled
    rank_val = int(
        st.get("optimizer", {}).get("rank", len(model.coef_))
        if isinstance(st.get("optimizer"), dict)
        else len(model.coef_)
    )
    data: dict[str, Any] = {
        "p_table": p_rows,
        "p_terms_table": p_terms_rows,
        "pTerms_table": p_terms_rows,
        "s_table": s_rows,
        "p_coeff": p_coeff,
        "se": se_order,
        "p_t": p_t,
        "p_pv": p_pv,
        "pTerms_df": p_terms_df,
        "pTerms_chi_sq": p_terms_chi,
        "pTerms_pv": p_terms_pv,
        "edf": s_edf,
        "chi_sq": s_chi,
        "s_pv": s_pv,
        "residual_df": residual_df,
        "m": len(s_rows),
        "scale": disp_used,
        "dispersion": disp_used,
        "r_sq": float(st["r_sq_adj"]),
        "dev_expl": float(st["deviance_explained"]),
        "n": n,
        "formula": model.formula,
        "method": method_label,
        "sp_criterion": score_val,
        "rank": rank_val,
        "np": len(model.coef_),
        "cov_unscaled": cov_unscaled_order,
        "cov_scaled": cov_scaled_order,
        "est_disp": est_disp,
        "freq": bool(freq),
    }
    data["summary"] = _render_summary(model, data)
    return data
