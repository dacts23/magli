"""Plotting helpers for GAM decomposition and residual diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._validation import _check_univariate_x, _validate_weights, _validate_xyw


def _import_pyplot() -> Any:
    """Import matplotlib.pyplot lazily with a helpful install hint."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting. Install it with: pip install magli[plot]"
        ) from exc
    return plt


def _profile_predictors(
    x_arr: np.ndarray,
    n_grid: int,
    extrap_frac: float,
    cat_cols: set[int] | tuple[int, ...] = (),
) -> tuple[np.ndarray, list[float], list[float], list[np.ndarray], list[bool]]:
    """Compute medians, bounds, grids, and numeric flags for each predictor column."""
    medians_list, feat_mins, feat_maxs, feat_grids, is_numeric = [], [], [], [], []
    cat_set = set(cat_cols)
    for j in range(x_arr.shape[1]):
        col = x_arr[:, j]
        try:
            col_f = np.asarray(col, dtype=float)
        except (ValueError, TypeError):
            col_f = None
        if col_f is not None and j not in cat_set:
            c_min, c_max, c_med = float(np.min(col_f)), float(np.max(col_f)), float(np.median(col_f))
            c_rng = (c_max - c_min) or 1.0
            grid = np.linspace(c_min - extrap_frac * c_rng, c_max + extrap_frac * c_rng, n_grid)
            is_numeric.append(True)
        else:
            if col_f is not None:
                c_min, c_max = float(np.min(col_f)), float(np.max(col_f))
                c_rng = (c_max - c_min) or 1.0
                grid = np.linspace(c_min - extrap_frac * c_rng, c_max + extrap_frac * c_rng, n_grid)
                c_med = col[int(np.argmin(np.abs(col_f - float(np.median(col_f)))))]
            else:
                c_med = col[0]
                c_min, c_max = 0.0, 1.0
                grid = np.linspace(0.0, 1.0, n_grid)
            is_numeric.append(False)
        feat_mins.append(c_min)
        feat_maxs.append(c_max)
        medians_list.append(c_med)
        feat_grids.append(grid)
    return np.array(medians_list, dtype=object), feat_mins, feat_maxs, feat_grids, is_numeric


def _categorical_only_cols(terms: list[Any]) -> set[int]:
    """Return feature indices treated as discrete in overall profiling."""
    factor_cols: set[int] = set()
    re_cols: set[int] = set()
    cont_raw: set[int] = set()
    for term in terms:
        tname = type(term).__name__
        if "FactorTerm" in tname:
            factor_cols.add(term.feature)
        elif getattr(term, "bs", None) == "re":
            re_cols.add(term.feature)
        elif getattr(term, "bs", None) == "fs":
            if getattr(term, "_fs_fac_idx", None) is not None:
                re_cols.add(term._fs_fac_idx)
            cont_raw.add(getattr(term, "_fs_cont_idx", term.feature))
        elif "TensorTerm" in tname:
            bs_per = getattr(term, "bs_per", None)
            for k, f in enumerate(term.features):
                if bs_per and bs_per[k] == "re":
                    re_cols.add(f)
                else:
                    cont_raw.add(f)
        elif "SplineTerm" in tname:
            for f in getattr(term, "features", None) or [term.feature]:
                cont_raw.add(f)
        elif "LinearTerm" in tname:
            cont_raw.add(term.feature)
        if getattr(term, "by", None) is not None:
            if getattr(term, "_by_is_factor", False):
                factor_cols.add(term.by)
            else:
                cont_raw.add(term.by)
    return factor_cols | (re_cols - cont_raw)


def _plot_category_bars(
    ax: Any,
    model: Any,
    term_idx: int,
    x_arr: np.ndarray,
    medians: np.ndarray,
    feat_idx: int,
    by_idx: int | None,
    by_val: Any = 1.0,
) -> None:
    """Plot bar chart of partial dependence contributions across discrete levels."""
    unique_lvls = np.unique(np.asarray(x_arr[:, feat_idx]).ravel())
    contribs = []
    for lvl in unique_lvls:
        x_lvl = medians.copy().reshape(1, -1)
        x_lvl[0, feat_idx] = lvl
        if by_idx is not None:
            x_lvl[0, by_idx] = by_val
        contribs.append(model._partial_dependence_aligned(term_idx, x_lvl)[0])
    ax.bar(
        range(len(contribs)),
        contribs,
        color=["C2" if v >= 0 else "C3" for v in contribs],
        edgecolor="k",
        lw=0.5,
    )
    ax.axhline(0, color="gray", ls="-", lw=0.5)
    ax.set_xticks(range(len(contribs)))
    ax.set_xticklabels(unique_lvls, fontsize=8)


def _plot_tensor_panel(
    ax: Any,
    plt: Any,
    model: Any,
    term_idx: int,
    term: Any,
    x_arr: np.ndarray,
    medians: np.ndarray,
    feat_grids: list[np.ndarray],
    is_numeric: list[bool],
    n_grid: int,
    fname_fn: Any,
) -> None:
    """Plot 2D surface, mixed curves, categorical heatmap, or 3D+ projection for a tensor term."""
    by_idx = getattr(term, "by", None)
    by_val: Any = term.by_level if getattr(term, "_by_is_factor", False) else 1.0
    bs_per = getattr(term, "bs_per", None)
    if term.d == 2:
        f0_idx, f1_idx = term.features[0], term.features[1]
        num0 = is_numeric[f0_idx] and not (bs_per and bs_per[0] == "re")
        num1 = is_numeric[f1_idx] and not (bs_per and bs_per[1] == "re")
        if num0 and num1:
            ng2d = min(n_grid, 60 if model._scale_is_var else 75)
            g0 = np.linspace(feat_grids[f0_idx][0], feat_grids[f0_idx][-1], ng2d)
            g1 = np.linspace(feat_grids[f1_idx][0], feat_grids[f1_idx][-1], ng2d)
            f0, f1 = np.meshgrid(g0, g1, indexing="ij")
            x_2d = np.tile(medians, (ng2d * ng2d, 1))
            x_2d[:, f0_idx], x_2d[:, f1_idx] = f0.ravel(), f1.ravel()
            if by_idx is not None:
                x_2d[:, by_idx] = by_val
            im = ax.pcolormesh(
                f0, f1, model._partial_dependence_aligned(term_idx, x_2d).reshape(ng2d, ng2d),
                shading="auto", cmap="RdBu_r",
            )
            plt.colorbar(im, ax=ax, label="Contribution")
            ax.set(xlabel=fname_fn(f0_idx), ylabel=fname_fn(f1_idx))
        elif num0 != num1:
            num_idx, cat_idx = (f0_idx, f1_idx) if num0 else (f1_idx, f0_idx)
            fv = feat_grids[num_idx]
            unique_lvls = np.unique(np.asarray(x_arr[:, cat_idx]).ravel())
            for lvl in unique_lvls:
                x_sweep = np.tile(medians, (n_grid, 1))
                x_sweep[:, num_idx] = fv
                x_sweep[:, cat_idx] = lvl
                if by_idx is not None:
                    x_sweep[:, by_idx] = by_val
                ax.plot(fv, model._partial_dependence_aligned(term_idx, x_sweep), lw=1.5, label=str(lvl))
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            ax.set(xlabel=fname_fn(num_idx), ylabel="Contribution")
            if len(unique_lvls) <= 10:
                ax.legend(fontsize=7)
        else:
            u0 = np.unique(np.asarray(x_arr[:, f0_idx]).ravel())
            u1 = np.unique(np.asarray(x_arr[:, f1_idx]).ravel())
            g0_idx, g1_idx = np.meshgrid(np.arange(len(u0)), np.arange(len(u1)), indexing="ij")
            x_2d = np.tile(medians, (len(u0) * len(u1), 1))
            x_2d[:, f0_idx], x_2d[:, f1_idx] = u0[g0_idx.ravel()], u1[g1_idx.ravel()]
            if by_idx is not None:
                x_2d[:, by_idx] = by_val
            im = ax.imshow(
                model._partial_dependence_aligned(term_idx, x_2d).reshape(len(u0), len(u1)).T,
                origin="lower", aspect="auto", cmap="RdBu_r",
            )
            plt.colorbar(im, ax=ax, label="Contribution")
            ax.set_xticks(range(len(u0)))
            ax.set_xticklabels(u0, fontsize=8)
            ax.set_yticks(range(len(u1)))
            ax.set_yticklabels(u1, fontsize=8)
            ax.set(xlabel=fname_fn(f0_idx), ylabel=fname_fn(f1_idx))
    else:
        proj_feat = next(
            (
                f for k, f in enumerate(term.features)
                if is_numeric[f] and not (bs_per and bs_per[k] == "re")
            ),
            None,
        )
        if proj_feat is not None:
            fv = feat_grids[proj_feat]
            x_sweep = np.tile(medians, (n_grid, 1))
            x_sweep[:, proj_feat] = fv
            if by_idx is not None:
                x_sweep[:, by_idx] = by_val
            ax.plot(fv, model._partial_dependence_aligned(term_idx, x_sweep), "C2-", lw=1.5)
            ax.set_xlabel(f"{fname_fn(proj_feat)} (projection)")
        else:
            f0_idx = term.features[0]
            _plot_category_bars(ax, model, term_idx, x_arr, medians, f0_idx, by_idx, by_val=by_val)
            ax.set_xlabel(f"{fname_fn(f0_idx)} (projection)")
    if getattr(term, "_by_is_factor", False):
        lbl = model._term_label(term)
        title = (
            f"{lbl}   K=({','.join(str(k) for k in term.n_splines_per)})   {term.n_coefs} coefs"
            if hasattr(term, "n_splines_per")
            else lbl
        )
    else:
        feats_str = ",".join(model._col_name(f) for f in term.features)
        by_str = f", by={model._col_name(by_idx)}" if by_idx is not None else ""
        kind = getattr(term, "kind", "s" if "SplineTerm" in type(term).__name__ else "te")
        title = (
            f"{kind}({feats_str}{by_str})   K=({','.join(str(k) for k in term.n_splines_per)})   {term.n_coefs} coefs"
            if hasattr(term, "n_splines_per")
            else f"{kind}({feats_str}{by_str})"
        )
    ax.set_title(title)


def _shade_extrap(
    ax: Any, grid: np.ndarray, fmin: float, fmax: float, label: str | None = None
) -> None:
    ax.axvspan(grid[0], fmin, alpha=0.06, color="red")
    ax.axvspan(fmax, grid[-1], alpha=0.06, color="red", label=label)


def plot_gamcore_decomposition(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    n_grid: int = 200,
    extrap_frac: float = 0.0,
    figsize: tuple[int, int] | None = None,
    feature_names: list[str] | None = None,
) -> tuple[Any, np.ndarray]:
    """Plot overall fit and per-term partial dependence panels for a fitted GAM."""
    plt = _import_pyplot()
    model._check_fitted()
    family = getattr(model, "_fam", None)
    allow_2col = family is not None and family.supports_2col_binomial
    x_arr, y_arr, _ = _validate_xyw(model._reshape_x(x), y, allow_2col=allow_2col)
    if family is not None and allow_2col and y_arr.ndim == 2:
        y_arr, _ = family.normalize_y_weights(y_arr, None)
    if feature_names is None and getattr(model, "_uses_named_features", False):
        feature_names = list(model._bound_columns)

    def _fname(idx: int) -> str:
        return feature_names[idx] if feature_names is not None and idx < len(feature_names) else f"x[{idx}]"

    p_predictors = x_arr.shape[1]
    n_terms = len(model._terms)
    n_term_cols = min(3, n_terms)
    n_rows = 1 + (int(np.ceil(n_terms / n_term_cols)) if n_terms > 0 else 0)
    n_cols = max(n_term_cols, 1)

    fig = plt.figure(figsize=figsize or (n_cols * 5, n_rows * 4))
    gs = fig.add_gridspec(n_rows, n_cols, hspace=0.4, wspace=0.35)
    medians, feat_mins, feat_maxs, feat_grids, is_numeric = _profile_predictors(
        x_arr, n_grid, extrap_frac, cat_cols=_categorical_only_cols(model._terms)
    )

    ax_overall = fig.add_subplot(gs[0, :])
    term_feats = [
        f for t in model._terms
        for f in (getattr(t, "features", None) or [getattr(t, "feature", 0)])
        if f < p_predictors
    ]
    first_feat = next(
        (f for f in term_feats if is_numeric[f]),
        next((j for j, num in enumerate(is_numeric) if num), term_feats[0] if term_feats else 0),
    )
    if is_numeric[first_feat]:
        grid = feat_grids[first_feat]
        x_overall = np.tile(medians, (len(grid), 1))
        x_overall[:, first_feat] = grid
        y_overall = model._predict_aligned(x_overall)
        sort_idx = np.argsort(x_overall[:, first_feat])
        ax_overall.plot(x_overall[sort_idx, first_feat], y_overall[sort_idx], "C0-", lw=2, label="GAM fit")
        ax_overall.scatter(np.asarray(x_arr[:, first_feat], dtype=float), y_arr, alpha=0.4, color="gray", s=10, label="Data")
        if extrap_frac > 0:
            _shade_extrap(ax_overall, grid, feat_mins[first_feat], feat_maxs[first_feat], label="Extrapolated")
    else:
        unique_lvls = np.unique(np.asarray(x_arr[:, first_feat]).ravel())
        lvl_pos = {lvl: idx for idx, lvl in enumerate(unique_lvls)}
        x_lvls = np.tile(medians, (len(unique_lvls), 1))
        x_lvls[:, first_feat] = unique_lvls
        ax_overall.scatter([lvl_pos[v] for v in np.asarray(x_arr[:, first_feat]).ravel()], y_arr, alpha=0.4, color="gray", s=10, label="Data")
        ax_overall.plot(range(len(unique_lvls)), model._predict_aligned(x_lvls), "C0o-", lw=2, label="GAM fit")
        ax_overall.set_xticks(range(len(unique_lvls)))
        ax_overall.set_xticklabels(unique_lvls, fontsize=8)
    ax_overall.set(xlabel=_fname(first_feat) if (feature_names or p_predictors > 1) else "x", ylabel="y", title=model._overall_plot_title())
    ax_overall.legend(fontsize=7, loc="best")

    for i, term in enumerate(model._terms):
        ax = fig.add_subplot(gs[1 + i // n_term_cols, i % n_term_cols])
        tname = type(term).__name__
        if "SplineTerm" in tname and getattr(term, "bs", None) == "fs":
            cont_idx = term._fs_cont_idx
            fac_idx = term._fs_fac_idx
            fv = feat_grids[cont_idx]
            levels = term._meta["levels"]
            for lvl in levels:
                x_sweep = np.tile(medians, (n_grid, 1))
                x_sweep[:, cont_idx] = fv
                x_sweep[:, fac_idx] = lvl
                ax.plot(fv, model._partial_dependence_aligned(i, x_sweep), lw=1.5, label=str(lvl))
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            ax.set(
                xlabel=_fname(cont_idx),
                ylabel="Contribution",
                title=f"{model._term_label(term)} [fs]   k={term.k}",
            )
            if len(levels) <= 10:
                ax.legend(fontsize=7)
        elif (
            "SplineTerm" in tname
            and getattr(term, "bs", None) not in ("fs", "re")
            and len(getattr(term, "features", [term.feature])) > 1
        ):
            _plot_tensor_panel(
                ax, plt, model, i, term, x_arr, medians, feat_grids, is_numeric, n_grid, _fname
            )
        elif "SplineTerm" in tname and getattr(term, "bs", None) != "re":
            fv = feat_grids[term.feature]
            x_sweep = np.tile(medians, (n_grid, 1))
            x_sweep[:, term.feature] = fv
            by_idx = getattr(term, "by", None)
            is_fac_by = getattr(term, "_by_is_factor", False)
            if by_idx is not None:
                x_sweep[:, by_idx] = term.by_level if is_fac_by else 1.0
            feat_lbl = model._col_name(term.feature)
            by_str = f", by={model._col_name(by_idx)}" if by_idx is not None else ""
            cons = getattr(term, "constraint", None)
            lbl = (
                model._term_label(term)
                if is_fac_by
                else f"s({feat_lbl}{by_str})" + (f" [{cons}]" if cons else "")
            )
            ax.plot(fv, model._partial_dependence_aligned(i, x_sweep), "C1-", lw=2, label=lbl)
            if extrap_frac > 0:
                _shade_extrap(ax, fv, feat_mins[term.feature], feat_maxs[term.feature])
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            if hasattr(term, "n_splines"):
                title = f"s({feat_lbl})   K={term.n_splines}, lam={term.lam:.3f}" + (f"  [{cons}]" if cons else "")
            elif is_fac_by:
                title = f"{lbl}  k={term.k}, sp={(term.sp[0] if term.sp else 0.0):.3g}"
            else:
                title = f"s({feat_lbl}{by_str})  k={term.k}, sp={(term.sp[0] if term.sp else 0.0):.3g}"
            ax.set(xlabel=_fname(term.feature), ylabel="Contribution", title=title)
            ax.legend(fontsize=7)
        elif "TensorTerm" in tname:
            _plot_tensor_panel(
                ax, plt, model, i, term, x_arr, medians, feat_grids, is_numeric, n_grid, _fname
            )
        elif "FactorTerm" in tname or getattr(term, "bs", None) == "re":
            by_idx = getattr(term, "by", None)
            by_val = term.by_level if getattr(term, "_by_is_factor", False) else 1.0
            feat_lbl = model._col_name(term.feature)
            _plot_category_bars(ax, model, i, x_arr, medians, term.feature, by_idx, by_val=by_val)
            if getattr(term, "bs", None) == "re":
                by_str = f", by={model._col_name(by_idx)}" if by_idx is not None else ""
                title = f"s({feat_lbl}{by_str}, bs='re')"
            elif model._scale_is_var:
                title = f"f({feat_lbl})"
            else:
                title = f"f({feat_lbl})   lam={term.lam:.3f}"
            ax.set(ylabel="Contribution", title=title)
        elif "LinearTerm" in tname:
            fv = feat_grids[term.feature]
            x_sweep = np.tile(medians, (n_grid, 1))
            x_sweep[:, term.feature] = fv
            beta = model.coef_[model._coef_slices[i][0]]
            feat_lbl = model._col_name(term.feature)
            ax.plot(fv, model._partial_dependence_aligned(i, x_sweep), "C4-", lw=2)
            if extrap_frac > 0:
                _shade_extrap(ax, fv, feat_mins[term.feature], feat_maxs[term.feature])
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            ax.set(xlabel=_fname(term.feature), ylabel="Contribution", title=f"l({feat_lbl})   beta={beta:.4f}")

    fig.suptitle(f"GAMCore Decomposition: {model.formula}", fontsize=12, fontweight="bold")
    return fig, np.array(fig.axes)


def plot_lingam_decomposition(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    k_smooth: int,
    prefix: str,
    basis_title: str,
    fit_title: str,
    suptitle: str,
    knots: np.ndarray | None = None,
    show_weighted: bool = False,
    n_grid: int = 300,
    figsize: tuple[int, int] = (16, 5),
) -> tuple[Any, np.ndarray]:
    """Plot basis functions, coefficient bar chart, and overall fit for a single-term GAM."""
    plt = _import_pyplot()
    model._check_fitted()
    _check_univariate_x(x)
    family = getattr(model, "_fam", None)
    allow_2col = family is not None and family.supports_2col_binomial
    x_arr, y_arr, _ = _validate_xyw(x, y, allow_2col=allow_2col)
    if family is not None and allow_2col and y_arr.ndim == 2:
        y_arr, _ = family.normalize_y_weights(y_arr, None)
    x_arr = np.asarray(x_arr, dtype=float).ravel()

    x_grid = np.linspace(np.min(x_arr), np.max(x_arr), n_grid)
    X_grid = model._build_model_matrix(x_grid.reshape(-1, 1))
    B_grid = X_grid[:, :k_smooth]
    eta_pred = X_grid @ model.coef_
    y_pred = (
        family.link.link_inv(eta_pred)
        if (family is not None and not family.is_gaussian_identity and not show_weighted)
        else eta_pred
    )

    cmap = plt.get_cmap(
        "tab10" if k_smooth <= 10 else "tab20" if k_smooth <= 20 else "hsv"
    )
    colors = [
        cmap(i % 10 if k_smooth <= 10 else i % 20 if k_smooth <= 20 else i / k_smooth)
        for i in range(k_smooth)
    ]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    ax1 = axes[0]
    for j in range(k_smooth):
        ax1.plot(
            x_grid,
            B_grid[:, j],
            color=colors[j],
            ls="-",
            alpha=0.8,
            label=f"{prefix}_{j}",
        )
    if knots is not None and show_weighted:
        for i_knot, knot in enumerate(knots):
            ax1.axvline(
                knot,
                color="gray",
                ls="--",
                lw=1,
                label="Knots" if i_knot == 0 else None,
            )
        ax1.minorticks_on()
    ax1.set(xlabel="x", ylabel="B_j(x)", title=basis_title)
    if show_weighted or k_smooth <= 12:
        ax1.legend(fontsize=6 if show_weighted else 7, loc="upper right")

    ax2 = axes[1]
    vals = model.coef_[:k_smooth]
    labels = [f"{prefix}_{j}" for j in range(k_smooth)]
    bar_colors = colors
    if model.fit_intercept:
        vals = np.append(vals, model.coef_[-1])
        labels = [*labels, "intercept"]
        bar_colors = [*colors, "dimgray"]
    ax2.bar(range(len(vals)), vals, color=bar_colors)
    ax2.set_xticks(range(len(vals)))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax2.axhline(0, color="k")
    ax2.set(ylabel="Coefficient value", title="Estimated Coefficients")

    ax3 = axes[2]
    ax3.scatter(x_arr, y_arr, alpha=0.5, color="gray", s=12, label="Data")
    if show_weighted:
        intercept_val = model.intercept_
        for j in range(k_smooth):
            ax3.plot(
                x_grid,
                model.coef_[j] * B_grid[:, j] + intercept_val,
                color=colors[j],
                lw=1,
                ls="-",
            )
        ax3.plot(x_grid, y_pred, "k-", label="Fit (sum)")
        if knots is not None:
            for knot in knots:
                ax3.axvline(knot, color="gray", ls="--", lw=1)
        ax3.minorticks_on()
        ax3.legend(fontsize=6, loc="upper left")
    else:
        ax3.plot(x_grid, y_pred, "k-", lw=2, label="GAM fit")
        ax3.legend(fontsize=7, loc="upper left")
    ax3.set(xlabel="x", ylabel="y", title=fit_title)

    fig.suptitle(suptitle)
    return fig, axes


def plot_diagnostics(
    model: Any,
    x: ArrayLike,
    y: ArrayLike,
    figsize: tuple[int, int] | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
) -> tuple[Any, np.ndarray]:
    """Generate a four-panel residual diagnostic plot for a fitted GAM.

    Panels follow ``mgcv::gam.check`` order: normal Q-Q of residuals,
    residuals vs. linear predictor, residual histogram, and response vs.
    fitted values. Residuals are weighted deviance residuals
    ``sqrt(w) * (y - mu)`` using supplied ``weights`` or stored training
    weights when lengths match (matching ``check()``).
    """
    plt = _import_pyplot()
    model._check_fitted()
    family = getattr(model, "_fam", None)
    allow_2col = family is not None and family.supports_2col_binomial
    x_arr, y_arr, _ = _validate_xyw(model._reshape_x(x), y, allow_2col=allow_2col)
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
    y_fit = model._predict_aligned(x_arr, offset=off_arr)
    if family is not None and not family.is_gaussian_identity:
        w_eff = np.ones_like(y_arr) if w_arr is None else w_arr
        residuals = np.sign(y_arr - y_fit) * np.sqrt(
            family.deviance_resids(y_arr, y_fit, w_eff)
        )
        lin_pred = model._predict_aligned(x_arr, type="link", offset=off_arr)
        dev_expl = float(model.deviance_explained())
        panel4_title = (
            f"Response vs. Fitted Values (Dev. expl.={dev_expl * 100:.1f}%)"
            if np.isfinite(dev_expl)
            else "Response vs. Fitted Values"
        )
    else:
        raw_res = y_arr - y_fit
        residuals = raw_res if w_arr is None else np.sqrt(w_arr) * raw_res
        lin_pred = y_fit
        if w_arr is None:
            ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
            r2 = 1.0 - float(np.sum(raw_res**2)) / ss_tot if ss_tot > 0.0 else 0.0
        else:
            w_sum = float(np.sum(w_arr))
            y_mean = float(np.sum(w_arr * y_arr) / w_sum) if w_sum > 0.0 else 0.0
            ss_tot = float(np.sum(w_arr * (y_arr - y_mean) ** 2))
            r2 = 1.0 - float(np.sum(w_arr * raw_res**2)) / ss_tot if ss_tot > 0.0 else 0.0
        panel4_title = f"Response vs. Fitted Values ($R^2$={r2:.3f})"

    fig, axes = plt.subplots(2, 2, figsize=figsize or (10, 9))
    axes = axes.ravel()

    # 1. Normal Q-Q plot (mgcv qq.gam panel).
    ax = axes[0]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Normal Q-Q")
    ax.set_xlabel("theoretical quantiles")
    ax.set_ylabel("deviance residuals")
    ax.get_lines()[0].set_markerfacecolor("steelblue")
    ax.get_lines()[0].set_markeredgecolor("k")
    ax.get_lines()[0].set_alpha(0.6)
    ax.get_lines()[1].set_color("r")

    # 2. Residuals vs. linear predictor (mgcv gam.check panel).
    ax = axes[1]
    ax.scatter(lin_pred, residuals, alpha=0.5, edgecolors="k", s=20)
    ax.axhline(0, color="r", linestyle="--", lw=1.5)
    ax.set(
        xlabel="linear predictor",
        ylabel="residuals",
        title="Resids vs. linear pred.",
    )

    # 3. Histogram of residuals.
    ax = axes[2]
    ax.hist(
        residuals,
        bins="auto",
        color="steelblue",
        edgecolor="k",
        alpha=0.7,
    )
    ax.set(xlabel="Residuals", ylabel="Frequency", title="Histogram of residuals")

    # 4. Response vs. fitted values.
    ax = axes[3]
    ax.scatter(y_fit, y_arr, alpha=0.5, edgecolors="k", s=20)
    lims = [min(y_arr.min(), y_fit.min()), max(y_arr.max(), y_fit.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="1:1")
    ax.set(
        xlabel="Fitted Values",
        ylabel="Response",
        title=panel4_title,
    )
    ax.legend()

    fig.suptitle(model._diagnostics_title(), fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    return fig, axes
