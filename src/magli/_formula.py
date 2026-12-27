"""Formula string parser for Generalized Additive Model (GAM) terms."""

from __future__ import annotations

import ast
from typing import Any


def _eval_ast(node: ast.AST) -> Any:
    return node.id if isinstance(node, ast.Name) else ast.literal_eval(node)


def _unwrap_factor_call(node: ast.AST, context: str) -> tuple[Any, bool]:
    """Unwrap a 1-arg ``f(col)`` marker call, returning ``(col, True)`` or ``(val, False)``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.lower() == "f":
        if len(node.args) != 1 or node.keywords:
            raise ValueError(
                f"'f()' inside {context} must take exactly 1 positional feature argument "
                "and no keyword arguments."
            )
        return _eval_ast(node.args[0]), True
    return _eval_ast(node), False


def _flatten_plus(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_plus(node.left) + _flatten_plus(node.right)
    return [node]


def parse_formula(formula: str) -> list[dict[str, Any]]:
    r"""Parse an additive model formula string into structured term specifications.

    Parses formula expressions composed of additive terms joined by ``+``,
    supporting univariate smooths (``s()``), tensor product smooths (``te()``),
    pure tensor interactions (``ti()``), categorical factor terms (``f()``), and
    linear terms (``l()``).

    Parameters
    ----------
    formula : str
        Formula string describing the additive model structure.
        Terms are separated by ``+``:

        - ``s(j, ...)`` : Univariate smooth of feature index `j`.
          Supports options: `k` (basis dimension), `bs` (basis family: 'tp', 'cr',
          'cs', 'cc', 'ps', 'cp', 'bs', 're'), `sp` / `lam` (fixed smoothing parameter;
          use ``0`` for an unpenalized smooth, equivalent to ``fx=TRUE`` in R ``mgcv``),
          `m` (penalty order tuple), `by` (varying coefficient feature index),
          `constraint` ('periodic', 'monotonic_inc', 'monotonic_dec', 'convex', 'concave').
        - ``te(j1, j2, ...)`` : Full tensor product smooth of 2 or more features.
          Constructed via Kronecker products of marginal bases with multiple penalties.
        - ``ti(j1, j2, ...)`` : Pure tensor product interaction with marginal main
          effects removed, enabling functional ANOVA decomposition (e.g. ``s(0) + s(1) + ti(0, 1)``).
        - ``l(j)`` : Strictly linear parametric term :math:`\beta_j x_j`.
        - ``f(j, coding='dummy')`` : Categorical factor term with reference coding.
        - ``offset(j)`` : Fixed additive offset from numeric column ``j`` (no
          coefficients or penalty; Gaussian identity scope).

    Returns
    -------
    term_configs : list of dict
        List of parsed term dictionaries. Each dictionary contains:
        - ``'type'`` : str in ``{'s', 'te', 'ti', 'f', 'l', 'offset'}``.
        - ``'features'`` : list of int indicating the 0-based column indices.
        - ``'kwargs'`` : dict of optional keyword arguments passed to the term.

    Raises
    ------
    ValueError
        If the formula is empty, has invalid Python syntax, specifies an unknown
        term type, or provides fewer feature arguments than required.

    See Also
    --------
    magli.wood.GAMCore : Wood backend model class taking formula strings.
    magli.eilers.GAMCore : Eilers backend model class taking formula strings.

    Examples
    --------
    >>> from magli._formula import parse_formula
    >>> terms = parse_formula("s(0, k=12, bs='cr') + te(1, 2, k=8) + l(3)")
    >>> len(terms)
    3
    >>> terms[0]['type']
    's'
    >>> terms[0]['features']
    [0]
    >>> terms[0]['kwargs']
    {'k': 12, 'bs': 'cr'}
    >>> terms[1]['type']
    'te'
    >>> terms[1]['features']
    [1, 2]
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("Formula must be a non-empty string.")
    try:
        tree = ast.parse(formula.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse formula '{formula}'.") from exc

    result: list[dict[str, Any]] = []
    has_int = False
    has_str = False
    for node in _flatten_plus(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            raise ValueError(f"Cannot parse term in '{formula}'.")
        func_name = node.func.id.lower()
        if func_name not in ("s", "te", "ti", "f", "l", "offset"):
            raise ValueError(
                f"Unknown term type '{func_name}'. Expected s, te, ti, f, l, or offset."
            )
        if any(kw.arg is None for kw in node.keywords):
            raise ValueError(
                f"Starred '**kwargs' unpacking is not supported in formula '{formula}'."
            )
        kwargs: dict[str, Any] = {}
        by_is_f = False
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg in kwargs:
                raise ValueError(
                    f"Duplicate keyword argument '{kw.arg}' in '{func_name}()' of formula '{formula}'."
                )
            if kw.arg == "by" and func_name in ("s", "te", "ti"):
                kwargs[kw.arg], by_is_f = _unwrap_factor_call(kw.value, f"'{func_name}(..., by=...)'")
            else:
                kwargs[kw.arg] = _eval_ast(kw.value)
        if by_is_f:
            if "by_factor" in kwargs and kwargs["by_factor"] is False:
                raise ValueError(
                    f"Conflicting 'by=f(...)' and 'by_factor=False' in '{func_name}()'."
                )
            kwargs["by_factor"] = True

        is_fs = (
            func_name == "s"
            and isinstance(kwargs.get("bs"), str)
            and kwargs["bs"].lower() == "fs"
        )
        is_iso_tp = func_name == "s" and (
            kwargs.get("bs") is None
            or (
                isinstance(kwargs.get("bs"), str)
                and kwargs["bs"].lower() in ("tp", "ts")
            )
        )
        positional: list[Any] = []
        fs_factor: Any = None
        for a in node.args:
            val, is_f = _unwrap_factor_call(a, f"'{func_name}()'") if is_fs else (_eval_ast(a), False)
            if is_f:
                if fs_factor is not None:
                    raise ValueError("Only one feature in 's(..., bs=\"fs\")' may be wrapped in 'f()'.")
                fs_factor = val
            positional.append(val)
        if fs_factor is not None:
            kwargs["fs_factor"] = fs_factor

        min_feats = 2 if (func_name in ("te", "ti") or is_fs) else 1
        if len(positional) < min_feats:
            raise ValueError(
                f"'{func_name}()' requires at least {min_feats} feature index(es)."
            )
        if is_fs and len(positional) > 2:
            raise ValueError(
                f"'s(..., bs=\"fs\")' accepts exactly 2 positional features (got {len(positional)})."
            )
        if (
            func_name in ("s", "f", "l", "offset")
            and not is_fs
            and not is_iso_tp
            and len(positional) > 1
        ):
            raise ValueError(
                f"'{func_name}()' accepts only 1 positional feature index (got {len(positional)}). "
                f"Use keyword arguments (e.g. '{func_name}({positional[0]}, k={positional[1]})')."
            )
        for p in positional:
            if isinstance(p, int) and not isinstance(p, bool) and p >= 0:
                has_int = True
            elif isinstance(p, str) and p.strip():
                has_str = True
            else:
                raise ValueError(
                    f"Feature references in '{func_name}()' must be non-negative integers "
                    f"or non-empty column names, got {positional!r}."
                )
        if "by" in kwargs and kwargs["by"] is not None:
            by_val = kwargs["by"]
            if isinstance(by_val, int) and not isinstance(by_val, bool) and by_val >= 0:
                has_int = True
            elif isinstance(by_val, str) and by_val.strip():
                has_str = True
            elif isinstance(by_val, str):
                raise ValueError(
                    f"'by' column name in '{func_name}()' must be a non-empty string."
                )
            elif by_is_f:
                raise ValueError(
                    f"'by=f(...)' feature reference in '{func_name}()' must be a non-negative integer "
                    f"or non-empty column name, got {by_val!r}."
                )
        if has_int and has_str:
            raise ValueError(
                "Cannot mix integer column indices and string column names in the same formula."
            )
        if func_name == "offset" and kwargs:
            raise ValueError(
                f"'offset()' does not accept keyword arguments: {list(kwargs.keys())}."
            )
        result.append(
            {
                "type": func_name,
                "features": list(positional) if len(positional) > 1 else positional[:1],
                "kwargs": kwargs,
            }
        )
    return result
