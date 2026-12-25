"""GCV grid-search combo builders and runner for the Eilers & Marx P-spline backend."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product as cartesian_product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._linalg import _gcv_score, _qr_compress
from .._validation import _active_x, _iter_1d, _require_int, _require_nonneg_float
from ._solver import (
    _chol_edf,
    _chol_solve_guarded,
    _pirls_factors,
    _solve_constrained_grid,
    solve_pirls_family,
)
from ._terms import (
    _FactorTerm,
    _LinearTerm,
    _SplineTerm,
    _TensorTerm,
    _Term,
    instantiate_terms,
)


def _set_lams_from_combo(terms: list[_Term], l_combo: tuple[float, ...]) -> None:
    lam_idx = 0
    for t in terms:
        if isinstance(t, _TensorTerm):
            t.lam_per = [float(v) for v in l_combo[lam_idx : lam_idx + t.d]]
            t.lam = t.lam_per[0]
            lam_idx += t.d
        elif isinstance(t, (_SplineTerm, _FactorTerm, _LinearTerm)):
            t.lam = float(l_combo[lam_idx])
            lam_idx += 1
        else:
            raise TypeError(f"Unsupported term type: {type(t).__name__}")


def _assemble_penalty_from_bases(
    bases_list: list[tuple[list[np.ndarray], tuple[int, int]]],
    l_combo: tuple[float, ...],
    m: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    P = np.zeros((m, m)) if out is None else out
    if out is not None:
        P[:] = 0
    lam_idx = 0
    for base_mats, (start, end) in bases_list:
        for mat in base_mats:
            P[start:end, start:end] += float(l_combo[lam_idx]) * mat
            lam_idx += 1
    return P


def _precompute_penalty_bases(
    terms: list[_Term],
    fit_intercept: bool,
) -> tuple[list[tuple[list[np.ndarray], tuple[int, int]]], int]:
    bases_list: list[tuple[list[np.ndarray], tuple[int, int]]] = []
    off = 0
    for t in terms:
        if not isinstance(t, (_SplineTerm, _TensorTerm, _FactorTerm, _LinearTerm)):
            raise TypeError(f"Unsupported term type: {type(t).__name__}")
        pb = t.penalty_bases()
        bases_list.append((pb, (off, off + t.n_coefs)))
        off += t.n_coefs
    return bases_list, off + (1 if fit_intercept else 0)


def resolve_search_terms(
    model: Any,
    search_terms: list[int | str] | str | None,
) -> set[int]:
    penalised = [i for i, t in enumerate(model._terms) if not isinstance(t, _LinearTerm)]
    defaults = penalised if penalised else list(range(len(model._terms)))
    type_map = {"s": _SplineTerm, "te": _TensorTerm, "f": _FactorTerm, "l": _LinearTerm}
    return set(model._parse_search_terms(search_terms, type_map, defaults))


def expand_partial_grids(
    terms: list[_Term],
    user_grids: list[Any],
    search_idx: set[int],
    grid_type: str,
) -> list[Any]:
    full: list[Any] = []
    user_idx = 0
    for i, t in enumerate(terms):
        if grid_type == "lam":
            n_slots = t.d if isinstance(t, _TensorTerm) else 1
        else:
            n_slots = (
                t.d
                if isinstance(t, _TensorTerm)
                else 1
                if isinstance(t, _SplineTerm)
                else 0
            )
        if n_slots == 0:
            continue
        if i in search_idx:
            full.extend(user_grids[user_idx : user_idx + n_slots])
            user_idx += n_slots
        elif grid_type == "lam":
            if isinstance(t, _TensorTerm):
                vals: list[float] = list(t.lam_per)
            elif isinstance(t, (_SplineTerm, _FactorTerm, _LinearTerm)):
                vals = [t.lam]
            else:
                raise TypeError(f"Unsupported term type: {type(t).__name__}")
            full.extend([np.array([v]) for v in vals])
        else:
            if isinstance(t, _TensorTerm):
                k_vals: list[int] = list(t.n_splines_per)
            elif isinstance(t, _SplineTerm):
                k_vals = [t.n_splines]
            else:
                continue
            full.extend([np.array([v]) for v in k_vals])
    return full


def normalize_nested_grids(
    terms: list[_Term],
    formula: str,
    grids: Any,
    n_slots: int,
    n_searched: int,
    search_idx: set[int],
    grid_type: str,
    name: str,
) -> list[Any]:
    if len(grids) == n_searched and n_searched != n_slots:
        return expand_partial_grids(terms, list(grids), search_idx, grid_type)
    if len(grids) != n_slots:
        slot_lbl = "n_splines" if grid_type == "nsp" else "lam"
        raise ValueError(
            f"{name} has {len(grids)} elements, "
            f"but model requires {n_slots} {slot_lbl} slots "
            f"({formula})."
        )
    return list(grids)


def check_nonempty_nested(grids: Any, name: str) -> bool:
    if (isinstance(grids, np.ndarray) and grids.size == 0) or (
        isinstance(grids, (list, tuple)) and len(grids) == 0
    ):
        raise ValueError(f"{name} must not be empty.")
    return isinstance(grids, (list, tuple)) and any(
        isinstance(v, (list, tuple, np.ndarray)) for v in grids
    )


def build_k_combos(
    terms: list[_Term],
    formula: str,
    n_splines_grids: list[ArrayLike] | ArrayLike | None,
    search_idx: set[int],
) -> list[Any]:
    """Resolve and validate candidate n_splines combinations across terms."""
    if n_splines_grids is None:
        k_combo = [
            int(t.n_splines)
            if isinstance(t, _SplineTerm)
            else tuple(int(k) for k in t.n_splines_per)
            if isinstance(t, _TensorTerm)
            else None
            for t in terms
        ]
        return [tuple(k_combo)]

    n_nsp_slots = sum(
        t.d if isinstance(t, _TensorTerm) else 1
        for t in terms
        if isinstance(t, (_SplineTerm, _TensorTerm))
    )
    n_nsp_searched = sum(
        t.d if isinstance(t, _TensorTerm) else 1
        for i, t in enumerate(terms)
        if i in search_idx and isinstance(t, (_SplineTerm, _TensorTerm))
    )
    if n_nsp_slots == 0 or n_nsp_searched == 0:
        raise ValueError(
            "n_splines/k gridsearch requires at least one selected smooth term."
        )

    is_nested_nsp = check_nonempty_nested(n_splines_grids, "n_splines_grids")
    grids_seq: Any = n_splines_grids
    if isinstance(grids_seq, np.ndarray) and grids_seq.ndim == 2:
        grids_seq = list(grids_seq)
        is_nested_nsp = True
    if not is_nested_nsp:
        shared = _iter_1d(grids_seq)
        if n_nsp_searched and n_nsp_searched != n_nsp_slots:
            grids_seq = expand_partial_grids(
                terms, [shared] * n_nsp_searched, search_idx, "nsp"
            )
        else:
            grids_seq = [shared] * max(n_nsp_slots, 1)
    else:
        grids_seq = normalize_nested_grids(
            terms, formula, grids_seq, n_nsp_slots, n_nsp_searched,
            search_idx, "nsp", "n_splines_grids",
        )

    nsp_idx = 0
    k_combo_elements: list[list[Any]] = []
    for ti, t in enumerate(terms):
        if isinstance(t, _SplineTerm):
            if ti in search_idx:
                min_k = (
                    (2 * t.spline_order)
                    if getattr(t, "constraint", None) == "periodic"
                    else (t.spline_order + 1)
                )
                vals = [_require_int(v, "n_splines") for v in _iter_1d(grids_seq[nsp_idx])]
                if not vals:
                    raise ValueError("n_splines_grids entries must not be empty.")
                for v in vals:
                    if v < min_k:
                        raise ValueError(
                            f"n_splines_grids[{nsp_idx}] has value {v}, "
                            f"must be >= {min_k} for spline_order ({t.spline_order})"
                            + (
                                " with periodic constraint."
                                if t.constraint == "periodic"
                                else "."
                            )
                        )
                k_combo_elements.append(vals)
            else:
                k_combo_elements.append([int(t.n_splines)])
            nsp_idx += 1
        elif isinstance(t, _TensorTerm):
            if ti in search_idx:
                grids: list[list[int]] = []
                for d_i in range(t.d):
                    deg_i = t.spline_order_per[d_i]
                    min_k = deg_i + 1
                    g_vals = [
                        _require_int(v, "n_splines")
                        for v in _iter_1d(grids_seq[nsp_idx + d_i])
                    ]
                    if not g_vals:
                        raise ValueError("n_splines_grids entries must not be empty.")
                    for v in g_vals:
                        if v < min_k:
                            raise ValueError(
                                f"n_splines_grids[{nsp_idx + d_i}] has value {v}, "
                                f"must be >= {min_k} for spline_order ({deg_i})."
                            )
                    grids.append(g_vals)
                k_combo_elements.append(
                    [tuple(v for v in c) for c in cartesian_product(*grids)]
                )
            else:
                k_combo_elements.append([tuple(int(k) for k in t.n_splines_per)])
            nsp_idx += t.d
        else:
            k_combo_elements.append([None])

    return list(dict.fromkeys(cartesian_product(*k_combo_elements)))


def build_lam_combos(
    terms: list[_Term],
    formula: str,
    lam_grids: list[ArrayLike] | ArrayLike | None,
    search_idx: set[int],
) -> list[tuple[float, ...]]:
    """Resolve and validate candidate smoothing parameter combinations across terms."""
    slot_term_map: list[tuple[int, int]] = []
    default_fixed: list[float] = []
    for ti, t in enumerate(terms):
        if isinstance(t, _TensorTerm):
            for d_i in range(t.d):
                slot_term_map.append((ti, d_i))
                default_fixed.append(float(t.lam_per[d_i]))
        elif isinstance(t, (_SplineTerm, _FactorTerm, _LinearTerm)):
            slot_term_map.append((ti, 0))
            default_fixed.append(float(t.lam))
        else:
            raise TypeError(f"Unsupported term type: {type(t).__name__}")

    total_slots = len(slot_term_map)
    searched_slot_indices = [
        si for si, (ti, _) in enumerate(slot_term_map) if ti in search_idx
    ]

    grids_seq: Any = np.logspace(-3, 3, 11) if lam_grids is None else lam_grids
    is_nested_lam = check_nonempty_nested(grids_seq, "lam_grids")

    if isinstance(grids_seq, np.ndarray) and grids_seq.ndim == 2:
        n_cols = grids_seq.shape[1]
        if n_cols == len(searched_slot_indices):
            raw_combos = []
            for row in grids_seq:
                combo = list(default_fixed)
                for si, val in zip(searched_slot_indices, row):
                    combo[si] = _require_nonneg_float(val, "lam")
                raw_combos.append(tuple(combo))
            lam_combos = list(dict.fromkeys(raw_combos))
        elif n_cols == total_slots:
            lam_combos = list(
                dict.fromkeys(
                    tuple(
                        _require_nonneg_float(row[si], "lam")
                        if ti in search_idx
                        else default_fixed[si]
                        for si, (ti, _) in enumerate(slot_term_map)
                    )
                    for row in grids_seq
                )
            )
        else:
            raise ValueError(
                f"2D lam_grids has {n_cols} columns, expected {len(searched_slot_indices)} "
                f"for searched slots or {total_slots} for all slots."
            )
    elif is_nested_lam:
        grids_seq = normalize_nested_grids(
            terms, formula, grids_seq, total_slots, len(searched_slot_indices),
            search_idx, "lam", "lam_grids",
        )
        raw_nested = list(cartesian_product(*[_iter_1d(g) for g in grids_seq]))
        final_combos = []
        for c in raw_nested:
            combo = list(c)
            for si, (ti, _) in enumerate(slot_term_map):
                if ti not in search_idx:
                    combo[si] = default_fixed[si]
            final_combos.append(tuple(_require_nonneg_float(v, "lam") for v in combo))
        lam_combos = list(dict.fromkeys(final_combos))
    else:
        lam_combos = []
        for val in _iter_1d(grids_seq):
            combo = list(default_fixed)
            val_f = _require_nonneg_float(val, "lam")
            for si in searched_slot_indices:
                combo[si] = val_f
            lam_combos.append(tuple(combo))
        lam_combos = list(dict.fromkeys(lam_combos))

    if not lam_combos:
        raise ValueError("lam_grids must not be empty.")
    return lam_combos


def build_combos(
    model: Any,
    lam_grids: list[ArrayLike] | ArrayLike | None,
    n_splines_grids: list[ArrayLike] | ArrayLike | None,
    search_terms: list[int | str] | str | None = None,
) -> tuple[list[Any], list[tuple[float, ...]]]:
    search_idx = resolve_search_terms(model, search_terms)
    all_k_combos = build_k_combos(model._terms, model.formula, n_splines_grids, search_idx)
    lam_combos = build_lam_combos(model._terms, model.formula, lam_grids, search_idx)
    return all_k_combos, lam_combos


def _run_family_gridsearch(
    model: Any,
    x: np.ndarray,
    y: np.ndarray,
    lam: list[ArrayLike] | ArrayLike | None,
    n_splines: list[ArrayLike] | ArrayLike | None,
    gamma: float,
    search_terms: list[int | str] | str | None,
    n_jobs: int,
    weights: np.ndarray | None,
    offset: ArrayLike | None,
    fit_cols: list[Any] | None,
) -> Any:
    """Execute UBRE gridsearch for known-scale exponential-family models."""
    x_compile = _active_x(x, weights)
    all_k_combos, lam_combos = build_combos(model, lam, n_splines, search_terms)
    n_obs = int(np.sum(weights > 0)) if weights is not None else len(y)
    offset_vec = model._evaluate_offset(x, offset)
    lam_order = sorted(range(len(lam_combos)), key=lambda i: lam_combos[i], reverse=True)

    def _precompute_k(k_combo: Any):
        configs_copy = [
            {**cfg, "kwargs": dict(cfg["kwargs"])} for cfg in model._term_configs
        ]
        for ci, cfg in enumerate(configs_copy):
            k_val = k_combo[ci]
            if cfg["type"] == "s" and k_val is not None:
                cfg["kwargs"].pop("k", None)
                cfg["kwargs"]["n_splines"] = k_val
            elif cfg["type"] == "te" and k_val is not None:
                cfg["kwargs"].pop("k", None)
                cfg["kwargs"]["n_splines"] = (
                    list(k_val) if len(k_val) > 1 else k_val[0]
                )
        terms_copy = instantiate_terms(configs_copy, model.spline_order)
        for t in terms_copy:
            t.compile(x_compile)
        X_k, _ = model._hstack_weighted_terms(terms_copy, x, weights, model.fit_intercept)
        bases_list, m = _precompute_penalty_bases(terms_copy, model.fit_intercept)
        return X_k, bases_list, m, terms_copy

    n_jobs = _require_int(n_jobs, "n_jobs")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    n_k = len(all_k_combos)
    workers = (os.cpu_count() or 4) if n_jobs == -1 else n_jobs
    if n_jobs != 1 and n_k > 1:
        with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
            precomputed = list(ex.map(_precompute_k, all_k_combos))
    else:
        precomputed = [_precompute_k(c) for c in all_k_combos]

    def _eval_k_combo(k_idx: int) -> tuple[float, int, int]:
        X_k, bases_list, m, terms_k = precomputed[k_idx]
        slices_k = [b[1] for b in bases_list]
        P_buf = np.zeros((m, m))
        beta_init: np.ndarray | None = None
        best_ubre = np.inf
        best_l_idx = lam_order[0]
        for l_idx in lam_order:
            _assemble_penalty_from_bases(bases_list, lam_combos[l_idx], m, out=P_buf)
            result = solve_pirls_family(
                X_k,
                y,
                weights,
                offset_vec,
                P_buf,
                model._fam,
                terms_k,
                slices_k,
                model.fit_intercept,
                beta_init=beta_init,
            )
            beta_init = result["coef"]
            ubre = result["deviance"] / n_obs - 1.0 + 2.0 * gamma * result["edf"] / n_obs
            if ubre < best_ubre:
                best_ubre = ubre
                best_l_idx = l_idx
        return best_ubre, k_idx, best_l_idx

    if n_jobs != 1 and n_k > 1:
        with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
            k_results = list(ex.map(_eval_k_combo, range(n_k)))
    else:
        k_results = [_eval_k_combo(i) for i in range(n_k)]

    _, best_k_idx, best_l_idx = min(k_results, key=lambda r: r[0])
    state = model._snapshot_fit_state()
    prev_configs = [
        {**cfg, "kwargs": dict(cfg["kwargs"])} for cfg in model._term_configs
    ]
    try:
        model._terms = precomputed[best_k_idx][-1]
        _set_lams_from_combo(model._terms, lam_combos[best_l_idx])
        for cfg, term in zip(model._term_configs, model._terms):
            kw = cfg["kwargs"]
            kw.pop("sp", None)
            if isinstance(term, _SplineTerm):
                kw.pop("k", None)
                kw["n_splines"] = term.n_splines
                kw["lam"] = term.lam
            elif isinstance(term, _TensorTerm):
                kw.pop("k", None)
                kw["n_splines"] = list(term.n_splines_per)
                kw["lam"] = list(term.lam_per)
            elif isinstance(term, (_FactorTerm, _LinearTerm)):
                kw["lam"] = term.lam
        model.n_features_in_ = x_compile.shape[1] if x_compile.ndim > 1 else 1
        model._set_feature_names_in(fit_cols)
        model._fit_internal(x, y, weights=weights, gamma=gamma, offset=offset)
    except Exception:
        model._term_configs = prev_configs
        model._restore_fit_state(state)
        raise
    return model


def run_eilers_gridsearch(
    model: Any,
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
) -> Any:
    """Execute GCV gridsearch over candidate spline counts and smoothing penalties."""
    if not model._fam.is_gaussian_identity:
        return _run_family_gridsearch(
            model, x, y, lam, n_splines, gamma, search_terms, n_jobs, weights, offset, fit_cols
        )
    x_compile = _active_x(x, weights)
    all_k_combos, lam_combos = build_combos(model, lam, n_splines, search_terms)
    n_obs = int(np.sum(weights > 0)) if weights is not None else len(y)
    w_scale = float(np.mean(weights[weights > 0])) if weights is not None else 1.0
    w_sqrt = np.sqrt(weights) if weights is not None else None
    offset_vec = model._evaluate_offset(x, offset)
    y_work = y - offset_vec
    y_w = y_work * w_sqrt if w_sqrt is not None else y_work

    def _precompute_k(k_combo: Any):
        configs_copy = [
            {**cfg, "kwargs": dict(cfg["kwargs"])} for cfg in model._term_configs
        ]
        for ci, cfg in enumerate(configs_copy):
            k_val = k_combo[ci]
            if cfg["type"] == "s" and k_val is not None:
                cfg["kwargs"].pop("k", None)
                cfg["kwargs"]["n_splines"] = k_val
            elif cfg["type"] == "te" and k_val is not None:
                cfg["kwargs"].pop("k", None)
                cfg["kwargs"]["n_splines"] = (
                    list(k_val) if len(k_val) > 1 else k_val[0]
                )
        terms_copy = instantiate_terms(configs_copy, model.spline_order)
        for t in terms_copy:
            t.compile(x_compile)
        _, X_k = model._hstack_weighted_terms(terms_copy, x, weights, model.fit_intercept)
        R, qty, ss_orth = _qr_compress(X_k, y_w)
        RtR = R.T @ R
        Rt_qty = R.T @ qty
        bases_list, m = _precompute_penalty_bases(terms_copy, model.fit_intercept)
        return R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_copy

    n_jobs = _require_int(n_jobs, "n_jobs")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    n_k = len(all_k_combos)
    workers = (os.cpu_count() or 4) if n_jobs == -1 else n_jobs
    if n_jobs != 1 and n_k > 1:
        with ThreadPoolExecutor(max_workers=min(workers, n_k)) as ex:
            precomputed = list(ex.map(_precompute_k, all_k_combos))
    else:
        precomputed = [_precompute_k(c) for c in all_k_combos]

    def _eval_k_combo(k_idx: int, lam_items: Any = None) -> tuple[float, int, int]:
        R, RtR, Rt_qty, qty, ss_orth, bases_list, m, terms_k = precomputed[k_idx]
        has_shape = any(
            isinstance(t, _SplineTerm) and t.has_shape_constraint for t in terms_k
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
                    model.fit_intercept, B_buf, weight_scale=w_scale,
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

    _, best_k_idx, best_l_idx = min(k_results, key=lambda r: r[0])
    state = model._snapshot_fit_state()
    prev_configs = [
        {**cfg, "kwargs": dict(cfg["kwargs"])} for cfg in model._term_configs
    ]
    try:
        model._terms = precomputed[best_k_idx][-1]
        _set_lams_from_combo(model._terms, lam_combos[best_l_idx])
        for cfg, term in zip(model._term_configs, model._terms):
            kw = cfg["kwargs"]
            kw.pop("sp", None)
            if isinstance(term, _SplineTerm):
                kw.pop("k", None)
                kw["n_splines"] = term.n_splines
                kw["lam"] = term.lam
            elif isinstance(term, _TensorTerm):
                kw.pop("k", None)
                kw["n_splines"] = list(term.n_splines_per)
                kw["lam"] = list(term.lam_per)
            elif isinstance(term, (_FactorTerm, _LinearTerm)):
                kw["lam"] = term.lam
        model.n_features_in_ = x_compile.shape[1] if x_compile.ndim > 1 else 1
        model._set_feature_names_in(fit_cols)
        model._fit_internal(x, y, weights=weights, gamma=gamma, offset=offset)
    except Exception:
        model._term_configs = prev_configs
        model._restore_fit_state(state)
        raise
    return model
