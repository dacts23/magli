"""Non-Gaussian Eilers fit path, kept separate from the Gaussian fast path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .._linalg import _is_constant_response
from ..wood._tests import wood_test_stat
from ._solver import solve_pirls_family
from ._terms import _SplineTerm, _TensorTerm

if TYPE_CHECKING:
    from ._gam import GAMCore


def _fit_family(
    model: GAMCore,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    gamma: float = 1.4,
    offset: ArrayLike | None = None,
) -> None:
    """Fit a non-Gaussian GAM and populate the standard Eilers statistics schema."""
    model._training_weights = (
        None if weights is None else np.asarray(weights, dtype=float).copy()
    )
    model._training_y = np.asarray(y, dtype=float).copy()
    model._training_x = np.array(x, copy=True)
    explicit_offset = (
        None if offset is None else model._validate_explicit_offset(offset, len(x)).copy()
    )
    offset_vec = model._evaluate_offset(x)
    if explicit_offset is not None:
        offset_vec = offset_vec + explicit_offset
    model._training_explicit_offset = explicit_offset

    n = len(x)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    X = model._hstack_weighted_terms(model._terms, x, weights, model.fit_intercept)[0]
    model._design_matrix_ = X if model._store_design_matrix else None
    P = model._build_penalty()
    model._compute_coef_slices()

    result = solve_pirls_family(
        X,
        y,
        weights,
        offset_vec,
        P,
        model._fam,
        model._terms,
        model._coef_slices,
        model.fit_intercept,
    )
    coef = result["coef"]
    mu = result["mu"]
    R = result["R"]
    B_q = result["B_q"]
    V_inv = result["V_inv"]
    working_weights = result["working_weights"]
    model.coef_ = coef
    model._training_fitted = np.asarray(
        model._fam.link.link_inv(X @ coef + offset_vec), dtype=float
    ).copy()

    F_mat = B_q @ R
    edof_per_coef = np.diag(F_mat)
    edof = float(result["edf"])
    edf1_per_coef = 2.0 * edof_per_coef - np.einsum("ij,ji->i", F_mat, F_mat)

    deviance = float(result["deviance"])
    null_deviance = model._fam.null_deviance(y, w, offset_vec, model.fit_intercept)
    dev_explained = 1.0 - deviance / null_deviance if null_deviance > 0.0 else float("nan")
    n_obs = int(np.sum(w > 0.0))
    log_w_sum = float(np.sum(np.log(w[w > 0.0]))) if weights is not None else 0.0
    scale_estimated = not model._fam.known_scale
    is_saturated = bool(n_obs <= edof + 1e-5 * max(1.0, float(n_obs)))
    constant_response = _is_constant_response(y, weights)

    active = w > 0.0
    if scale_estimated:
        if is_saturated:
            scale_var = float("nan")
        else:
            mu_c = model._fam.clip_mu(mu[active])
            V_act = np.maximum(model._fam.variance(mu_c), np.finfo(float).tiny)
            pearson_ss = float(np.sum(w[active] * (y[active] - mu[active]) ** 2 / V_act))
            scale_var = pearson_ss / max(float(n_obs) - edof, 1.0)
        scale_out = float(np.sqrt(scale_var)) if np.isfinite(scale_var) else float("nan")
        denom_gcv = float(n_obs) - gamma * edof
        crit_val = (
            float(n_obs * deviance / denom_gcv**2)
            if n_obs > 0 and denom_gcv > 0.0
            else float("nan")
        )
        df2_test = max(float(n_obs) - edof, 1.0)
    else:
        scale_var = float(model._fam.default_scale)
        scale_out = scale_var
        crit_val = deviance / n_obs - scale_var + 2.0 * gamma * edof * scale_var / n_obs
        df2_test = -1.0

    Ve_unscaled = B_q @ B_q.T
    Vp = scale_var * V_inv
    Ve = scale_var * Ve_unscaled
    cov = Ve
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    w_sqrt = np.sqrt(working_weights[active])
    X_w = X[active] * w_sqrt[:, None]
    w_sum = float(np.sum(working_weights[active]))
    edf_per_term: list[float] = []
    ref_df_per_term: list[float] = []
    term_ranks: list[float] = []
    f_stat_per_term: list[float] = []
    p_values_per_term: list[float] = []
    term_R_blocks: list[np.ndarray] = []
    for term, (s0, s1) in zip(model._terms, model._coef_slices):
        q = s1 - s0
        if isinstance(term, (_SplineTerm, _TensorTerm)) and model.fit_intercept:
            mean_row = (w_sqrt @ X_w[:, s0:s1])[None, :] / w_sum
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
        if constant_response and (
            model.fit_intercept or isinstance(term, (_SplineTerm, _TensorTerm))
        ):
            f_stat_per_term.append(0.0)
            p_values_per_term.append(1.0)
            ref_df_per_term.append(0.0)
            continue
        if is_saturated and scale_estimated:
            f_stat_per_term.append(float("nan"))
            p_values_per_term.append(float("nan"))
            ref_df_per_term.append(0.0)
            continue
        try:
            if rank <= 0.0:
                stat, pval, rank = 0.0, 1.0, float(q)
            else:
                stat, pval, rank = wood_test_stat(
                    coef[s0:s1], Rc, Vp[s0:s1, s0:s1], rank, df2_test
                )
            if df2_test > 0.0:
                stat = stat / rank if rank > 0.0 else 0.0
        except np.linalg.LinAlgError:
            stat, pval, rank = 0.0, 1.0, float(q)
        f_stat_per_term.append(stat)
        p_values_per_term.append(pval)
        ref_df_per_term.append(rank)

    stats_dict: dict[str, object] = {
        "edof": edof,
        "edof1": float(np.sum(edf1_per_coef)),
        "edof_per_coef": edof_per_coef,
        "edf_per_term": edf_per_term,
        "ref_df_per_term": ref_df_per_term,
        "f_stat_per_term": f_stat_per_term,
        "p_values_per_term": p_values_per_term,
        "scale": scale_out,
        "scale_estimated": scale_estimated,
        "cov": cov,
        "Vp": Vp,
        "Ve": Ve,
        "Vc": None,
        "Vp_unscaled": V_inv,
        "Ve_unscaled": Ve_unscaled,
        "se": se,
        "deviance": deviance,
        "rss": deviance,
        "null_deviance": null_deviance,
        "deviance_explained": dev_explained,
        "r_sq_adj": float("nan"),
        "n_samples": n_obs,
        "GCV": crit_val,
        "log_weights_sum": log_w_sum,
        "offset": offset_vec.copy(),
        "constant_response": constant_response,
        "saturated": is_saturated,
        "working_weights": working_weights,
        "R": R,
        "_term_R": term_R_blocks,
        "_term_rank": term_ranks,
    }
    if not scale_estimated:
        stats_dict["UBRE"] = crit_val
    model.statistics_ = stats_dict
