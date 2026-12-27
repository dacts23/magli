"""Tests for named DataFrame column formulas and scikit-learn compatibility."""

from __future__ import annotations

import numpy as np
import pytest

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli._formula import parse_formula
from magli.eilers import GAMCore as EilersGAMCore
from magli.eilers import LinGAM as EilersLinGAM
from magli.wood import GAMCore as WoodGAMCore
from magli.wood import LinGAM as WoodLinGAM


class _SimpleRow:
    """Zero-dependency Series-like single-row stub exposing .index and __getitem__."""

    def __init__(self, data: dict):
        self._keys = list(data.keys())
        self._vals = dict(data)

    @property
    def index(self):
        return list(self._keys)

    def __getitem__(self, key):
        return self._vals[key]

    @property
    def ndim(self):
        return 1

    def __len__(self):
        return len(self._keys)


class _SimpleTable:
    """Zero-dependency DataFrame-like stub exposing .columns and __getitem__."""

    def __init__(self, columns: list[str], arrays: list[np.ndarray]):
        self.columns = list(columns)
        self._arrays = list(arrays)

    def __getitem__(self, key):
        matches = [i for i, c in enumerate(self.columns) if c == key]
        if len(matches) == 1:
            return self._arrays[matches[0]]
        return _SimpleTable(
            [self.columns[i] for i in matches],
            [self._arrays[i] for i in matches],
        )

    def row(self, i: int) -> _SimpleRow:
        return _SimpleRow({c: self._arrays[j][i] for j, c in enumerate(self.columns)})

    def slice_rows(self, sl: slice) -> _SimpleTable:
        return _SimpleTable(self.columns, [a[sl] for a in self._arrays])

    def select(self, cols: list[str]) -> _SimpleTable:
        return _SimpleTable(cols, [self[c] for c in cols])


def _make_dataset(seed: int = 42, n: int = 120):
    rng = np.random.default_rng(seed)
    age = rng.uniform(0.0, 1.0, n)
    region = rng.choice(["low", "mid", "high"], size=n)
    income = rng.normal(0.0, 1.0, n)
    exposure = rng.uniform(0.1, 0.5, n)
    gross_margin = rng.uniform(-1.0, 1.0, n)
    reg_eff = np.where(region == "low", 0.0, np.where(region == "mid", 0.8, -0.5))
    y = (
        1.5
        + np.sin(2.0 * np.pi * age)
        + reg_eff
        + 0.7 * income
        + exposure
        + 0.3 * gross_margin
        + rng.normal(0.0, 0.15, n)
    )
    arr = np.empty((n, 5), dtype=object)
    arr[:, 0] = age
    arr[:, 1] = region
    arr[:, 2] = income
    arr[:, 3] = exposure
    arr[:, 4] = gross_margin
    cols = ["age", "region", "income", "exposure", "gross margin"]
    tbl = _SimpleTable(cols, [age, region, income, exposure, gross_margin])
    return tbl, arr, y, age, region, income, exposure, gross_margin


# ---------------------------------------------------------------------------
# Formula parsing validation
# ---------------------------------------------------------------------------


def test_formula_parser_named_and_mixed_errors():
    parsed = parse_formula("s(age, k=8, by=exposure) + f('gross margin') + offset(exp)")
    assert parsed[0] == {"type": "s", "features": ["age"], "kwargs": {"k": 8, "by": "exposure"}}
    assert parsed[1] == {"type": "f", "features": ["gross margin"], "kwargs": {}}
    assert parsed[2] == {"type": "offset", "features": ["exp"], "kwargs": {}}

    for bad in (
        "s(age) + l(1)",
        "s(0) + f(region)",
        "s(age, by=1)",
        "s(0, by=exposure)",
        "s(age) + offset(0)",
        "s('   ')",
        "s('')",
        "s(age, by='  ')",
    ):
        with pytest.raises(ValueError):
            parse_formula(bad)


# ---------------------------------------------------------------------------
# Named columns: zero-dep stub tests (both backends)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_cls", [WoodGAMCore, EilersGAMCore])
def test_named_columns_exact_parity_and_alignment_stub(backend_cls):
    tbl, arr, y, age, region, income, exposure, gross_margin = _make_dataset()
    named_formula = "s(age, k=8) + f(region) + l(income) + offset(exposure)"
    int_formula = "s(0, k=8) + f(1) + l(2) + offset(3)"
    if backend_cls is EilersGAMCore:
        named_formula = "s(age, n_splines=8, lam=1.0) + f(region) + l(income) + offset(exposure)"
        int_formula = "s(0, n_splines=8, lam=1.0) + f(1) + l(2) + offset(3)"

    m_named = backend_cls(named_formula).fit(tbl, y)
    m_int = backend_cls(int_formula).fit(arr[:, :4], y)

    np.testing.assert_allclose(m_named.coef_, m_int.coef_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m_named.predict(tbl), m_int.predict(arr[:, :4]), atol=1e-12)
    assert list(m_named.feature_names_in_) == ["age", "region", "income", "exposure"]

    # Reordered + extra columns
    reordered = _SimpleTable(
        ["extra", "exposure", "income", "region", "age"],
        [gross_margin, exposure, income, region, age],
    )
    np.testing.assert_allclose(m_named.predict(reordered), m_int.predict(arr[:, :4]), atol=1e-12)

    # Single-row table and single-row Series-like object
    np.testing.assert_allclose(m_named.predict(tbl.slice_rows(slice(0, 1))), m_int.predict(arr[:1, :4]), atol=1e-12)
    np.testing.assert_allclose(m_named.predict(tbl.row(0)), m_int.predict(arr[:1, :4]), atol=1e-12)

    # partial_dependence: full table, subset table, 1-row Series, 1D sweep
    np.testing.assert_allclose(m_named.partial_dependence(0, tbl), m_int.partial_dependence(0, arr[:, :4]), atol=1e-12)
    np.testing.assert_allclose(
        m_named.partial_dependence(0, tbl.select(["age"])),
        m_int.partial_dependence(0, age),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        m_named.partial_dependence(2, tbl.row(0)),
        m_int.partial_dependence(2, arr[:1, :4]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        m_named.partial_dependence(0, age[:10]),
        m_int.partial_dependence(0, age[:10]),
        atol=1e-12,
    )

    # Error cases
    with pytest.raises(ValueError, match="columns"):
        m_named.fit(arr[:, :4], y)
    with pytest.raises(ValueError, match="columns"):
        m_named.predict(arr[:, :4])
    with pytest.raises(ValueError, match="Missing"):
        m_named.predict(tbl.select(["age", "region", "income"]))
    dup_tbl = _SimpleTable(
        ["age", "age", "region", "income", "exposure"],
        [age, age, region, income, exposure],
    )
    with pytest.raises(ValueError, match="duplicate"):
        m_named.predict(dup_tbl)
    with pytest.raises(ValueError, match="columns"):
        m_named.partial_dependence(0, arr[:5, :4])

    # Labels in summary / terms / lpmatrix / concurvity / check / anova
    summ = m_named.summary()
    assert "s(age)" in summ
    assert "f(region)mid" in summ
    assert "l(income)" in summ
    sdict = m_named.summary_dict()
    assert [r["term"] for r in sdict["s_table"]] == ["s(age)"]
    assert any(r["name"] == "l(income)" for r in sdict["p_table"])

    terms_pred = m_named.predict(tbl, type="terms")
    assert terms_pred.names == ["f(region)", "l(income)", "s(age)"]
    terms_excl = m_named.predict(tbl, type="terms", exclude=["s(age)"])
    assert terms_excl.names == ["f(region)", "l(income)"]
    lpm = m_named.model_matrix(tbl)
    assert any(name.startswith("s(age).") for name in lpm.names)
    assert m_named.model_matrix().names == lpm.names
    assert m_named.concurvity().columns == ["para", "s(age)"]
    chk = m_named.check(tbl, y, n_rep=20, seed=0)
    assert [r["term"] for r in chk["terms"]] == ["s(age)"]
    anv = m_named.anova()
    assert [r["term"] for r in anv["s_table"]] == ["s(age)"]

    # Integer labels remain unchanged
    int_terms = m_int.predict(arr[:, :4], type="terms")
    assert int_terms.names == ["f(1)", "l(2)", "s(0)"]
    assert "f(1)mid" in m_int.summary()


def test_named_tensor_ti_by_quoted_and_gridsearch():
    tbl, arr, y, _age, _region, _income, _exposure, _gross_margin = _make_dataset(seed=7, n=100)

    # Wood: te, ti, by=, quoted column name with space, and gridsearch
    mw = WoodGAMCore("s(age, k=6) + s(income, k=6) + ti(age, income, k=4) + s('gross margin', k=5, by=exposure)")
    mw.fit(tbl, y)
    assert "ti(age,income)" in mw.summary()
    assert "s(gross margin,by=exposure)" in mw.summary()
    assert mw.concurvity().columns[-1] == "s(gross margin,by=exposure)"
    # partial_dependence on multi-col term requires table/columns
    with pytest.raises(ValueError, match="columns"):
        mw.partial_dependence(2, arr[:5])
    pd_ti = mw.partial_dependence(2, tbl.select(["age", "income"]))
    assert pd_ti.shape == (len(y),)

    mw_te = WoodGAMCore("te(age, 'gross margin', k=4) + l(income)")
    mw_te.gridsearch(tbl, y, n_splines=[3, 4])
    assert list(mw_te.feature_names_in_) == ["age", "gross margin", "income"]
    assert "te(age,gross margin)" in mw_te.summary()
    assert mw_te.predict(tbl).shape == (len(y),)

    # Wood gridsearch with no smooth terms preserves named-column fit
    mw_lin = WoodGAMCore("l(age) + f(region)").gridsearch(tbl, y)
    assert list(mw_lin.feature_names_in_) == ["age", "region"]
    assert mw_lin.predict(tbl).shape == (len(y),)

    # Eilers: te, quoted column name, and gridsearch
    me = EilersGAMCore("te(age, 'gross margin', n_splines=5) + l(income)")
    me.gridsearch(tbl, y, lam=[0.1, 1.0])
    assert list(me.feature_names_in_) == ["age", "gross margin", "income"]
    assert "te(age,gross margin)" in me.summary()
    assert me.predict(tbl).shape == (len(y),)


def test_named_columns_pandas_and_plot_decomposition():
    pd = pytest.importorskip("pandas")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tbl, _, y, age, region, income, exposure, gross_margin = _make_dataset(seed=11, n=90)
    df = pd.DataFrame(
        {
            "gross margin": gross_margin,
            "exposure": exposure,
            "income": income,
            "region": region,
            "age": age,
        }
    )
    m = WoodGAMCore("s(age, k=7) + f(region) + l(income) + offset(exposure)").fit(df, y)
    np.testing.assert_allclose(m.predict(df.iloc[:1]), m.predict(df.iloc[0]), atol=1e-12)
    np.testing.assert_allclose(m.predict(df), m.predict(tbl), atol=1e-12)

    # pandas Series sweeps (column & unnamed numeric Series) vs mistyped 1-row Series
    np.testing.assert_allclose(
        m.partial_dependence(0, df["age"]),
        m.partial_dependence(0, age),
        atol=1e-12,
    )
    grid = np.linspace(0.0, 1.0, 20)
    np.testing.assert_allclose(
        m.partial_dependence(0, pd.Series(grid)),
        m.partial_dependence(0, grid),
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="Missing"):
        m.partial_dependence(0, df[["income"]].iloc[0])

    # check(plot=True) on named DataFrame
    chk = m.check(df, y, n_rep=20, seed=0, plot=True)
    plt.close("all")
    assert [r["term"] for r in chk["terms"]] == ["s(age)"]

    # WoodLinGAM(bs="re").gridsearch preserves feature_names_in_
    m_re = WoodLinGAM(bs="re").gridsearch(df[["region"]], y)
    assert list(m_re.feature_names_in_) == ["region"]

    fig, axes = m.plot_decomposition(df, y, n_grid=25)
    try:
        xlabels = [ax.get_xlabel() for ax in axes]
        titles = [ax.get_title() for ax in axes]
        assert "age" in xlabels
        assert "income" in xlabels
        assert any("s(age" in t for t in titles)
        assert any("f(region)" in t for t in titles)
        assert any("l(income" in t for t in titles)
    finally:
        plt.close(fig)

    # Eilers plot_decomposition with named columns
    me = EilersGAMCore("s(age, n_splines=7) + l(income)").fit(df, y)
    fig2, axes2 = me.plot_decomposition(df, y, n_grid=25)
    try:
        assert "age" in [ax.get_xlabel() for ax in axes2]
        assert "income" in [ax.get_xlabel() for ax in axes2]
    finally:
        plt.close(fig2)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_named_columns_mgcv_parity():
    pd = pytest.importorskip("pandas")
    _, _, y, age, region, income, exposure, _ = _make_dataset(seed=123, n=120)
    df = pd.DataFrame(
        {"age": age, "region": region, "income": income, "exposure": exposure}
    )
    m = WoodGAMCore("s(age, k=8, bs='cr') + f(region) + l(income) + offset(exposure)", method="REML")
    m.fit(df, y)

    r_code = """
    df <- data.frame(
      y = as.numeric(payload$y),
      age = as.numeric(payload$age),
      region = factor(payload$region),
      income = as.numeric(payload$income),
      exposure = as.numeric(payload$exposure)
    )
    fit <- gam(y ~ s(age, k=8, bs='cr') + region + income + offset(exposure), data=df, method='REML')
    cat(toJSON(list(pred = as.numeric(fitted(fit)), edf = sum(fit$edf)), auto_unbox=TRUE))
    """
    r_res = run_r(
        r_code,
        {"y": y, "age": age, "region": region.tolist(), "income": income, "exposure": exposure},
    )
    np.testing.assert_allclose(m.predict(df), np.asarray(r_res["pred"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(m.edf_, float(r_res["edf"]), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(RSCRIPT_PATH is None, reason="Rscript with mgcv not available")
def test_review_fixes_mgcv_parity():
    pd = pytest.importorskip("pandas")
    _, _, y, age, region, income, _, _ = _make_dataset(seed=321, n=120)
    df = pd.DataFrame({"age": age, "region": region, "income": income})
    grid = np.linspace(0.05, 0.95, 25)

    # Config 1 (Fix 1): partial_dependence on pandas column Series & named sweep Series
    X_num = np.column_stack([age, income])
    m = WoodGAMCore("s(age, k=8, bs='cr') + l(income)", method="REML").fit(df, y)
    m_int = WoodGAMCore("s(0, k=8, bs='cr') + l(1)", method="REML").fit(X_num, y)
    np.testing.assert_allclose(m.coef_, m_int.coef_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m.edf_, m_int.edf_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m.scale_, m_int.scale_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m.predict(df), m_int.predict(X_num), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        m.partial_dependence(0, df["age"]),
        m_int.partial_dependence(0, age),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        m.partial_dependence(0, pd.Series(grid, name="age")),
        m_int.partial_dependence(0, grid),
        atol=1e-12,
        rtol=1e-12,
    )

    r_code_1 = """
    df <- data.frame(
      y = as.numeric(payload$y),
      age = as.numeric(payload$age),
      income = as.numeric(payload$income)
    )
    grid_df <- data.frame(age = as.numeric(payload$grid), income = rep(0, length(payload$grid)))
    fit <- gam(y ~ s(age, k=8, bs='cr') + income, data=df, method='REML')
    t_fit <- predict(fit, type='terms')
    t_grid <- predict(fit, newdata=grid_df, type='terms')
    cat(toJSON(list(
      pred = as.numeric(fitted(fit)),
      edf = sum(fit$edf),
      scale = as.numeric(fit$sig2),
      s_age_fit = as.numeric(t_fit[, 's(age)']),
      s_age_grid = as.numeric(t_grid[, 's(age)'])
    ), auto_unbox=TRUE, digits=16))
    """
    r1 = run_r(r_code_1, {"y": y, "age": age, "income": income, "grid": grid})
    np.testing.assert_allclose(
        m.partial_dependence(0, df["age"]), np.asarray(r1["s_age_fit"]), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        m.partial_dependence(0, pd.Series(grid, name="age")),
        np.asarray(r1["s_age_grid"]),
        atol=1e-4,
        rtol=1e-4,
    )
    np.testing.assert_allclose(m.predict(df), np.asarray(r1["pred"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(m.edf_, float(r1["edf"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(m.scale_, float(r1["scale"]), atol=1e-4, rtol=1e-4)

    # Config 2 (Fix 2): WoodLinGAM(bs="re").gridsearch(df[["region"]], y) preserves feature_names_in_
    m_re = WoodLinGAM(bs="re", method="REML").gridsearch(df[["region"]], y)
    m_re_arr = WoodLinGAM(bs="re", method="REML").gridsearch(region, y)
    assert list(m_re.feature_names_in_) == ["region"]
    np.testing.assert_allclose(m_re.coef_, m_re_arr.coef_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m_re.edf_, m_re_arr.edf_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m_re.scale_, m_re_arr.scale_, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        m_re.predict(df[["region"]]), m_re_arr.predict(region), atol=1e-12, rtol=1e-12
    )

    r_code_2 = """
    df <- data.frame(y = as.numeric(payload$y), region = factor(payload$region))
    fit <- gam(y ~ s(region, bs='re'), data=df, method='REML')
    cat(toJSON(list(
      pred = as.numeric(fitted(fit)),
      edf = sum(fit$edf),
      scale = as.numeric(fit$sig2)
    ), auto_unbox=TRUE, digits=16))
    """
    r2 = run_r(r_code_2, {"y": y, "region": region.tolist()})
    np.testing.assert_allclose(
        m_re.predict(df[["region"]]), np.asarray(r2["pred"]), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(m_re.edf_, float(r2["edf"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(m_re.scale_, float(r2["scale"]), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Pure-Python sklearn API tests (always run)
# ---------------------------------------------------------------------------


def test_get_set_params_and_aliases_pure_python():
    wl = WoodLinGAM(k=8, sp=0.5, method="GCV")
    assert wl._estimator_type == "regressor"
    p = wl.get_params()
    assert p["k"] == 8 and p["n_splines"] is None
    assert p["sp"] == 0.5 and p["lam"] is None
    assert p["method"] == "GCV"

    # Alias switching via set_params clears the omitted sibling
    wl.set_params(n_splines=12)
    assert wl.get_params()["n_splines"] == 12
    assert wl.get_params()["k"] is None
    assert wl.n_splines == 12

    wl.set_params(lam=2.0)
    assert wl.get_params()["lam"] == 2.0
    assert wl.get_params()["sp"] is None
    assert wl.lam == 2.0

    # Conflicting aliases raise and roll back
    with pytest.raises(ValueError, match="only one"):
        wl.set_params(k=6, n_splines=10)
    assert wl.n_splines == 12

    # Unknown parameter raises ValueError
    with pytest.raises(ValueError, match="Invalid parameter"):
        wl.set_params(not_a_param=1)

    # Structural change clears fit state
    x = np.linspace(0, 1, 40)
    y = np.sin(2 * np.pi * x)
    wl.fit(x, y)
    assert wl.is_fitted
    wl.set_params(bs="cr")
    assert not wl.is_fitted

    # Eilers LinGAM aliases
    el = EilersLinGAM(k=9, sp=0.25)
    assert el.get_params()["k"] == 9 and el.get_params()["n_splines"] is None
    el.set_params(n_splines=11)
    assert el.get_params()["n_splines"] == 11 and el.get_params()["k"] is None


def test_score_and_sample_weight_pure_python():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 60)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.05, 60)
    w = rng.uniform(0.5, 2.0, 60)
    off = 0.5 * x

    for cls in (WoodLinGAM, EilersLinGAM):
        m_w = cls(k=8).fit(x, y, weights=w, offset=off)
        m_sw = cls(k=8).fit(x, y, sample_weight=w, offset=off)
        np.testing.assert_allclose(m_w.coef_, m_sw.coef_, atol=1e-12)

        with pytest.raises(ValueError, match="only one"):
            cls(k=8).fit(x, y, weights=w, sample_weight=w)

        with pytest.raises(ValueError, match="only one"):
            cls(k=8).gridsearch(x, y, weights=w, sample_weight=w)

        m_gs_w = cls().gridsearch(x, y, n_splines=[6, 8], weights=w)
        m_gs_sw = cls().gridsearch(x, y, n_splines=[6, 8], sample_weight=w)
        np.testing.assert_allclose(m_gs_w.coef_, m_gs_sw.coef_, atol=1e-12)

        pred = m_w.predict(x, offset=off)
        expected_r2 = 1.0 - np.sum(w * (y - pred) ** 2) / np.sum(
            w * (y - np.average(y, weights=w)) ** 2
        )
        np.testing.assert_allclose(
            m_w.score(x, y, sample_weight=w, offset=off), expected_r2, atol=1e-12
        )

    # Constant response edge case (matches sklearn r2_score exact ss_res == 0 rule)
    y_const = np.full_like(x, 5.0)
    m_c_exact = WoodGAMCore("l(0)", fit_intercept=False).fit(x, np.zeros_like(x))
    assert m_c_exact.score(x, y_const, offset=y_const) == 1.0
    m_c = WoodGAMCore("s(0, k=6)").fit(x, y_const)
    # QR roundoff gives tiny nonzero ss_res (~1e-29), so exact-zero rule returns 0.0 (same as sklearn)
    assert m_c.score(x, y_const) == (1.0 if np.all(m_c.predict(x) == y_const) else 0.0)
    m_imp = WoodGAMCore("s(0, k=6)").fit(x, y)
    assert m_imp.score(x, y_const) == 0.0


# ---------------------------------------------------------------------------
# Live scikit-learn integration tests
# ---------------------------------------------------------------------------


def test_sklearn_clone_pipeline_cv_and_gridsearch():
    pytest.importorskip("sklearn")
    from sklearn.base import clone, is_regressor
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (80, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.1, 80)
    x1 = X[:, 0]
    w = rng.uniform(0.5, 2.0, 80)

    models = [
        (WoodLinGAM(k=8), x1),
        (WoodLinGAM(sp=0.5), x1),
        (WoodGAMCore("s(0, k=7) + l(1)", method="GCV", gamma=1), X),
        (EilersLinGAM(k=8), x1),
        (EilersLinGAM(sp=0.5), x1),
        (EilersGAMCore("s(0, n_splines=7) + l(1)"), X),
    ]
    for est, data in models:
        assert is_regressor(est)
        c_pre = clone(est)
        assert not c_pre.is_fitted
        est.fit(data, y)
        assert est.is_fitted
        c_post = clone(est)
        assert not c_post.is_fitted
        assert c_post.get_params() == est.get_params()

    # Fitted Wood LinGAM preserves fitted .lam while clone resets to auto (lam=None)
    wl_auto = WoodLinGAM(k=8).fit(x1, y)
    assert wl_auto.lam is not None
    wl_clone = clone(wl_auto)
    assert wl_clone.lam is None and wl_clone.get_params()["lam"] is None

    # Pipeline with StandardScaler and sample_weight routing
    for est in (WoodGAMCore("s(0, k=7) + l(1)"), EilersGAMCore("s(0, n_splines=7) + l(1)")):
        pipe = Pipeline([("scale", StandardScaler()), ("gam", est)])
        pipe.fit(X, y, gam__sample_weight=w)
        assert pipe.predict(X).shape == (len(y),)
        sc = pipe.score(X, y)
        assert sc > 0.8

    # cross_val_score
    for est in (WoodLinGAM(k=8), EilersLinGAM(k=8, lam=1.0)):
        scores = cross_val_score(est, x1.reshape(-1, 1), y, cv=3)
        assert len(scores) == 3 and np.all(np.isfinite(scores))

    # GridSearchCV on both backends
    gs_wood = GridSearchCV(
        WoodLinGAM(),
        {"k": [6, 8], "method": ["REML", "GCV"]},
        cv=3,
    ).fit(x1.reshape(-1, 1), y)
    assert gs_wood.best_score_ > 0.8

    gs_wood_core = GridSearchCV(
        WoodGAMCore("s(0, k=6) + l(1)"),
        {"gamma": [1.0, 1.4], "method": ["REML", "GCV"]},
        cv=3,
    ).fit(X, y)
    assert gs_wood_core.best_score_ > 0.8

    gs_eilers = GridSearchCV(
        EilersLinGAM(),
        {"n_splines": [6, 8], "lam": [0.1, 1.0]},
        cv=3,
    ).fit(x1.reshape(-1, 1), y)
    assert gs_eilers.best_score_ > 0.8

    # Named-column GridSearchCV and pandas-output Pipeline when pandas is installed
    try:
        import pandas as pd
    except ImportError:
        return
    df_num = pd.DataFrame({"age": X[:, 0], "income": X[:, 1]})
    gs_named = GridSearchCV(
        WoodGAMCore("s(age, k=6) + l(income)"),
        {"gamma": [1.0, 1.4]},
        cv=3,
    ).fit(df_num, y)
    assert gs_named.best_score_ > 0.8
    pipe_pd = Pipeline(
        [
            ("scale", StandardScaler().set_output(transform="pandas")),
            ("gam", WoodGAMCore("s(age, k=6) + l(income)")),
        ]
    ).fit(df_num, y)
    assert pipe_pd.score(df_num, y) > 0.8
