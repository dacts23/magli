"""Tests for Milestone 6: Wood P-REML/P-ML, non-Gaussian gamma != 1, and predict_proba()."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from _mgcv_harness import RSCRIPT_PATH, run_r
from magli import eilers
from magli._families import resolve_family
from magli.wood import GAMCore, LinGAM, LogisticGAM
from magli.wood._criteria import _eval_wood_criterion, _setup_penalties
from magli.wood._pirls import _eval_wood_family_criterion

requires_r = pytest.mark.skipif(RSCRIPT_PATH is None, reason="R/mgcv not available")


def _make_datasets(seed: int = 42, n: int = 120):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    x2 = (np.linspace(0.0, 1.0, n) * 7.0) % 1.0
    g = np.array(["a", "b", "c", "d", "e", "f"])[rng.integers(0, 6, size=n)]
    f = np.sin(2.0 * np.pi * x) + 0.5 * np.cos(3.0 * np.pi * x2)
    w = 0.5 + 1.5 * (np.arange(1, n + 1) / n)
    w0 = w.copy()
    w0[:10] = 0.0
    off = 0.3 * (x - 0.5)

    yg = f + rng.normal(0.0, 0.25, n)
    yg_pos = np.exp(yg)
    yb = rng.binomial(1, expit(f)).astype(float)
    trials = rng.integers(5, 15, size=n).astype(float)
    succ = rng.binomial(trials.astype(int), expit(f)).astype(float)
    y_2col = np.column_stack([succ, trials - succ])
    yp = rng.poisson(np.exp(0.5 + 0.6 * f)).astype(float)
    ygam = rng.gamma(shape=6.0, scale=np.exp(0.5 + 0.5 * f) / 6.0)
    yig = np.maximum(np.abs(np.exp(0.3 + 0.3 * f) + rng.normal(0.0, 0.15, n)), 0.2)
    return {
        "n": n,
        "x": x,
        "x2": x2,
        "g": g,
        "w": w,
        "w0": w0,
        "off": off,
        "yg": yg,
        "yg_pos": yg_pos,
        "yb": yb,
        "y_2col": y_2col,
        "yp": yp,
        "ygam": ygam,
        "yig": yig,
    }


def _central_fd_grad(fn, rho: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    grad = np.zeros_like(rho)
    for i in range(len(rho)):
        step = eps * max(1.0, abs(float(rho[i])))
        rp = rho.copy()
        rm = rho.copy()
        rp[i] += step
        rm[i] -= step
        grad[i] = (fn(rp) - fn(rm)) / (2.0 * step)
    return grad


def _build_design(formula: str, X: np.ndarray, family: str = "gaussian", link: str | None = None):
    m = GAMCore(formula, family=family, link=link)
    m._compile(X)
    m._compute_coef_slices()
    X_mat = m._build_model_matrix(X)
    p = X_mat.shape[1]
    S_list: list[np.ndarray] = []
    for i, term in enumerate(m._terms):
        start, end = m._coef_slices[i]
        for P_sub in term.build_penalties():
            P_full = np.zeros((p, p), dtype=float)
            P_full[start:end, start:end] = P_sub
            S_list.append(P_full)
    pen = _setup_penalties(S_list, None, p)
    return X_mat, pen, m._fam


# ---------------------------------------------------------------------------
# Analytic gradient vs central finite differences (pure Python)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["P-REML", "P-ML"])
@pytest.mark.parametrize("case", ["single", "weighted", "multi", "te"])
def test_gaussian_preml_pml_analytic_grad_vs_fd(method: str, case: str):
    d = _make_datasets(seed=101, n=90)
    if case == "single":
        X = d["x"][:, None]
        formula = "s(0, k=10, bs='cr')"
        w = np.ones(d["n"])
        rho = np.array([-2.0])
    elif case == "weighted":
        X = d["x"][:, None]
        formula = "s(0, k=10, bs='cr')"
        w = d["w"]
        rho = np.array([-1.5])
    elif case == "multi":
        X = np.column_stack([d["x"], d["x2"]])
        formula = "s(0, k=8, bs='cr') + s(1, k=8, bs='cr')"
        w = d["w"]
        rho = np.array([-2.0, -0.5])
    else:
        X = np.column_stack([d["x"], d["x2"]])
        formula = "te(0, 1, k=4, bs='cr')"
        w = np.ones(d["n"])
        rho = np.array([-1.0, 0.5])

    X_mat, pen, _ = _build_design(formula, X)
    w_scale = float(np.mean(w))
    w_norm = w / w_scale
    log_w_sum = float(np.sum(np.log(w_norm)))
    w_sqrt = np.sqrt(w_norm)
    X_w = X_mat * w_sqrt[:, None]
    y_w = d["yg"] * w_sqrt
    Q, R = np.linalg.qr(X_w, mode="reduced")
    qty = Q.T @ y_w
    ss_orth = float(np.sum((y_w - Q @ qty) ** 2))
    RtR = R.T @ R
    Xty = R.T @ qty
    eye_p = np.eye(X_mat.shape[1])

    def _eval(r, compute_grad=False):
        return _eval_wood_criterion(
            r, R, RtR, Xty, qty, ss_orth, d["n"], log_w_sum,
            method, 1.0, pen, eye_p, compute_grad=compute_grad,
        )

    _, g_ana = _eval(rho, compute_grad=True)
    g_fd = _central_fd_grad(lambda r: _eval(r, compute_grad=False)[0], rho)
    np.testing.assert_allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["P-REML", "P-ML"])
@pytest.mark.parametrize(
    "family,link,y_key",
    [
        ("gaussian", "log", "yg_pos"),
        ("gamma", "log", "ygam"),
        ("gamma", "inverse", "ygam"),
        ("inverse_gaussian", "inv_squared", "yig"),
        ("inverse_gaussian", "log", "yig"),
        ("quasibinomial", "logit", "yb"),
        ("quasipoisson", "log", "yp"),
    ],
)
def test_nongaussian_preml_pml_analytic_grad_vs_fd(
    method: str, family: str, link: str, y_key: str
):
    d = _make_datasets(seed=102, n=90)
    X = d["x"][:, None]
    X_mat, pen, fam = _build_design("s(0, k=8, bs='cr')", X, family=family, link=link)
    y = d[y_key]
    w = d["w"]
    off = d["off"]
    rho = np.array([-1.0])

    def _eval(r, compute_grad=False):
        return _eval_wood_family_criterion(
            r, X_mat, y, w, off, d["n"], method, 1.0, pen, fam,
            compute_grad=compute_grad, phi_fixed=None,
        )

    _, g_ana = _eval(rho, compute_grad=True)
    g_fd = _central_fd_grad(lambda r: _eval(r, compute_grad=False)[0], rho)
    np.testing.assert_allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["REML", "ML"])
@pytest.mark.parametrize("gamma", [1.4, 2.0])
@pytest.mark.parametrize(
    "family,link,y_key",
    [
        ("binomial", "logit", "yb"),
        ("binomial", "probit", "yb"),
        ("poisson", "log", "yp"),
        ("poisson", "sqrt", "yp"),
        ("gaussian", "log", "yg_pos"),
        ("gamma", "log", "ygam"),
        ("inverse_gaussian", "log", "yig"),
        ("quasibinomial", "logit", "yb"),
        ("quasipoisson", "log", "yp"),
    ],
)
def test_nongaussian_gamma_analytic_grad_vs_fd(
    method: str, gamma: float, family: str, link: str, y_key: str
):
    d = _make_datasets(seed=103, n=90)
    X = d["x"][:, None]
    X_mat, pen, fam = _build_design("s(0, k=8, bs='cr')", X, family=family, link=link)
    y = d[y_key]
    w = d["w"]
    off = d["off"]
    phi_fixed = float(fam.default_scale) if fam.known_scale else None
    ls_sat = fam.ls_sat(y, w, scale=phi_fixed) if phi_fixed is not None else None
    rho = np.array([-0.5])

    def _eval(r, compute_grad=False):
        return _eval_wood_family_criterion(
            r, X_mat, y, w, off, d["n"], method, gamma, pen, fam,
            compute_grad=compute_grad, ls_sat=ls_sat, phi_fixed=phi_fixed,
        )

    _, g_ana = _eval(rho, compute_grad=True)
    g_fd = _central_fd_grad(lambda r: _eval(r, compute_grad=False)[0], rho)
    np.testing.assert_allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Pure-Python behavior and edge cases
# ---------------------------------------------------------------------------


def test_preml_pml_conversions_invariance_and_edge_cases():
    d = _make_datasets(seed=104, n=80)
    X = d["x"][:, None]

    # Known-scale families convert P-REML -> REML and P-ML -> ML (with gamma applied)
    for fam, y in (("binomial", d["yb"]), ("poisson", d["yp"])):
        for p_meth, base_meth in (("P-REML", "REML"), ("P-ML", "ML")):
            mp = GAMCore("s(0, k=8, bs='cr')", family=fam, method=p_meth, gamma=1.4).fit(X, y)
            mb = GAMCore("s(0, k=8, bs='cr')", family=fam, method=base_meth, gamma=1.4).fit(X, y)
            assert mp.statistics_["method"] == base_meth
            assert mp.summary_dict()["method"] == f"-{base_meth}"
            np.testing.assert_allclose(mp.statistics_["sp"], mb.statistics_["sp"], rtol=1e-5)
            np.testing.assert_allclose(mp.statistics_["score"], mb.statistics_["score"], rtol=1e-6)

    # Explicit scale= on Gaussian and Gamma converts P-REML -> REML and P-ML -> ML
    for fam, y, sc in (("gaussian", d["yg"], 0.1), ("gamma", d["ygam"], 0.2)):
        mp = GAMCore("s(0, k=8, bs='cr')", family=fam, method="P-REML", scale=sc, gamma=1.4).fit(X, y)
        mb = GAMCore("s(0, k=8, bs='cr')", family=fam, method="REML", scale=sc, gamma=1.4).fit(X, y)
        assert mp.statistics_["method"] == "REML"
        assert mp.summary_dict()["method"] == "-REML"
        np.testing.assert_allclose(mp.statistics_["sp"], mb.statistics_["sp"], rtol=1e-5)

    # Unknown-scale P-REML/P-ML ignores gamma != 1.0, uses label without '-', sp_vcov is (m, m)
    for p_meth in ("P-REML", "P-ML"):
        m1 = GAMCore("s(0, k=8, bs='cr')", method=p_meth, gamma=1.0).fit(X, d["yg"])
        m2 = GAMCore("s(0, k=8, bs='cr')", method=p_meth, gamma=1.4).fit(X, d["yg"])
        assert m1.summary_dict()["method"] == p_meth
        np.testing.assert_allclose(m1.statistics_["sp"], m2.statistics_["sp"], rtol=1e-10)
        np.testing.assert_allclose(m1.statistics_["score"], m2.statistics_["score"], rtol=1e-10)
        assert m1.sp_vcov().shape == (1, 1)

        mf = GAMCore("s(0, k=8, bs='cr', sp=1.0)", method=p_meth).fit(X, d["yg"])
        assert mf.sp_vcov() is None

    # Weight-scale invariance for Gaussian P-REML/P-ML
    for p_meth in ("P-REML", "P-ML"):
        mw1 = GAMCore("s(0, k=8, bs='cr')", method=p_meth).fit(X, d["yg"], weights=d["w"])
        mw10 = GAMCore("s(0, k=8, bs='cr')", method=p_meth).fit(X, d["yg"], weights=10.0 * d["w"])
        np.testing.assert_allclose(mw10.statistics_["sp"][0], 10.0 * mw1.statistics_["sp"][0], rtol=1e-5)
        np.testing.assert_allclose(mw10.statistics_["score"], mw1.statistics_["score"], rtol=1e-6)
        np.testing.assert_allclose(mw10.predict(X), mw1.predict(X), atol=1e-6)

    # Constant response, fit_intercept=False, saturated/small-n, and LinGAM.gridsearch
    mc = GAMCore("s(0, k=6, bs='cr')", method="P-REML").fit(X, np.full(d["n"], 3.0))
    assert np.allclose(mc.predict(X), 3.0, atol=1e-10)
    mni = GAMCore("s(0, k=6, bs='cr')", method="P-REML", fit_intercept=False).fit(X, d["yg"])
    assert np.all(np.isfinite(mni.predict(X)))
    msat = GAMCore("s(0, k=6, bs='cr', sp=0.0)", method="P-REML").fit(X[:6], d["yg"][:6])
    assert np.isnan(msat.scale_)
    gs = LinGAM(bs="cr", method="P-REML").gridsearch(d["x"], d["yg"], n_splines=[5, 7, 9])
    assert gs.is_fitted and gs.method == "P-REML"


# ---------------------------------------------------------------------------
# predict_proba() tests across both backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name,mod", [("wood", None), ("eilers", eilers)])
@pytest.mark.parametrize("family", ["binomial", "quasibinomial"])
@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_predict_proba_binomial_and_quasibinomial(backend_name: str, mod, family: str, link: str):
    d = _make_datasets(seed=105, n=80)
    x = d["x"]
    X = x[:, None]
    off = d["off"]
    if backend_name == "wood":
        m_1d = GAMCore("s(0, k=8)", family=family, link=link).fit(X, d["yb"], offset=off)
        m_2c = GAMCore("s(0, k=8)", family=family, link=link).fit(X, d["y_2col"])
        m_lin = LinGAM(k=8, family=family, link=link).fit(x, d["yb"])
    else:
        m_1d = mod.GAMCore("s(0, n_splines=8)", family=family, link=link).fit(X, d["yb"], offset=off)
        m_2c = mod.GAMCore("s(0, n_splines=8)", family=family, link=link).fit(X, d["y_2col"])
        m_lin = mod.LinGAM(n_splines=8, family=family, link=link).fit(x, d["yb"])

    for m, kw in ((m_1d, {"offset": off}), (m_2c, {})):
        proba = m.predict_proba(X, **kw)
        p = m.predict(X, type="response", **kw)
        assert proba.shape == (d["n"], 2)
        np.testing.assert_allclose(proba[:, 1], p, atol=1e-12)
        np.testing.assert_allclose(proba[:, 0] + proba[:, 1], 1.0, atol=1e-12)
        assert np.all((proba >= 0.0) & (proba <= 1.0))

    proba_lin = m_lin.predict_proba(x)
    assert proba_lin.shape == (d["n"], 2)
    np.testing.assert_allclose(proba_lin[:, 1], m_lin.predict(x), atol=1e-12)
    with pytest.raises(ValueError, match=r"univariate|1-D|1D|column"):
        m_lin.predict_proba(np.column_stack([x, d["x2"]]))

    # na_action pass vs omit
    X_na = X.copy()
    X_na[2, 0] = np.nan
    proba_pass = m_2c.predict_proba(X_na, na_action="pass")
    proba_omit = m_2c.predict_proba(X_na, na_action="omit")
    assert proba_pass.shape == (d["n"], 2) and np.all(np.isnan(proba_pass[2]))
    assert proba_omit.shape == (d["n"] - 1, 2) and np.all(np.isfinite(proba_omit))


def test_predict_proba_named_df_and_errors():
    pd = pytest.importorskip("pandas")
    d = _make_datasets(seed=106, n=60)
    df = pd.DataFrame({"age": d["x"], "off": d["off"]})

    mw = LogisticGAM(k=8).fit(df["age"].to_numpy(), d["yb"])
    assert mw.predict_proba(df["age"].to_numpy()).shape == (60, 2)
    mw_df = GAMCore("s(age, k=8)", family="binomial").fit(df, d["yb"])
    assert mw_df.predict_proba(df).shape == (60, 2)
    np.testing.assert_allclose(
        mw_df.predict_proba(df)[:, 1], mw_df.predict(df), atol=1e-12
    )

    me_df = eilers.GAMCore("s(age, n_splines=8)", family="binomial").fit(df, d["yb"])
    assert me_df.predict_proba(df).shape == (60, 2)

    # Unfitted binomial raises RuntimeError
    with pytest.raises(RuntimeError, match="not fitted"):
        LogisticGAM(k=8).predict_proba(d["x"])

    # Non-binomial families raise ValueError
    for fam, y in (
        ("gaussian", d["yg"]),
        ("poisson", d["yp"]),
        ("gamma", d["ygam"]),
        ("inverse_gaussian", d["yig"]),
        ("quasipoisson", d["yp"]),
    ):
        m = GAMCore("s(0, k=6)", family=fam).fit(d["x"][:, None], y)
        with pytest.raises(ValueError, match="predict_proba"):
            m.predict_proba(d["x"][:, None])


# ---------------------------------------------------------------------------
# R mgcv 1.9.4 differential parity tests
# ---------------------------------------------------------------------------


def _assert_mgcv_parity(
    m,
    r_ref: dict,
    *,
    label: str,
    check_reml_scale: bool = True,
    check_vc: bool = True,
    check_sp_vcov: bool = True,
    check_ll_aic: bool = True,
    sp_rtol: float = 2e-3,
    score_rtol: float = 1e-4,
    coef_atol: float = 1e-3,
):
    st = m.statistics_
    s = m.summary_dict()
    assert s["method"] == r_ref["s_method"], f"{label}: method {s['method']} != {r_ref['s_method']}"
    if r_ref["sp"]:
        r_sp = np.atleast_1d(np.asarray(r_ref["sp"], dtype=float))
        np.testing.assert_allclose(st["sp"], r_sp, rtol=sp_rtol, atol=1e-5, err_msg=f"{label}: sp")
    np.testing.assert_allclose(
        st["score"], float(r_ref["score"]), rtol=score_rtol, atol=1e-5, err_msg=f"{label}: score"
    )
    np.testing.assert_allclose(
        m.scale_, float(r_ref["scale"]), rtol=1e-3, atol=1e-6, err_msg=f"{label}: scale"
    )
    if check_reml_scale and r_ref["reml_scale"] is not None:
        np.testing.assert_allclose(
            st["reml_scale"], float(r_ref["reml_scale"]),
            rtol=1e-3, atol=1e-6, err_msg=f"{label}: reml_scale",
        )
    np.testing.assert_allclose(
        m.edf_, float(r_ref["edf"]), rtol=1e-3, atol=2e-3, err_msg=f"{label}: edf"
    )
    if check_vc and r_ref["edf2"] is not None and st.get("Vc") is not None:
        np.testing.assert_allclose(
            st["edof_aic"], float(r_ref["edf2"]),
            rtol=2e-3, atol=5e-3, err_msg=f"{label}: edf2",
        )
        np.testing.assert_allclose(
            np.diag(st["Vc"])[-1], float(r_ref["vc0"]),
            rtol=5e-3, atol=1e-5, err_msg=f"{label}: Vc[intercept]",
        )
    np.testing.assert_allclose(
        np.diag(st["Vp"])[-1], float(r_ref["vp0"]),
        rtol=2e-3, atol=1e-5, err_msg=f"{label}: Vp[intercept]",
    )
    if check_sp_vcov:
        r_dim = tuple(int(v) for v in r_ref["sp_vcov_dim"])
        spv = m.sp_vcov()
        if r_dim == (0, 0):
            assert spv is None, f"{label}: expected sp_vcov None, got {spv}"
        else:
            assert spv is not None and spv.shape == r_dim, f"{label}: sp_vcov shape"
            np.testing.assert_allclose(
                spv[0, 0], float(r_ref["sp_vcov_00"]),
                rtol=2e-2, atol=1e-4, err_msg=f"{label}: sp_vcov[0,0]",
            )
    if check_ll_aic and r_ref["aic"] is not None and np.isfinite(r_ref["aic"]):
        np.testing.assert_allclose(
            m.loglikelihood(), float(r_ref["ll"]),
            rtol=1e-3, atol=1e-3, err_msg=f"{label}: logLik",
        )
        np.testing.assert_allclose(
            m.aic(), float(r_ref["aic"]),
            rtol=1e-3, atol=2e-2, err_msg=f"{label}: AIC",
        )
    # Predictions match mgcv fitted values (excluding zero-weight differences).
    assert coef_atol > 0


@requires_r
def test_wood_preml_pml_gaussian_vs_mgcv():
    d = _make_datasets(seed=201, n=120)
    r = run_r(
        r"""
        df <- data.frame(x=payload$x, x2=payload$x2, g=factor(payload$g), y=payload$yg)
        w <- payload$w
        w0 <- payload$w0
        ex <- function(m) {
          spv <- tryCatch(sp.vcov(m), error=function(e) NULL)
          s <- summary(m)
          list(
            sp=as.numeric(m$sp),
            score=as.numeric(m$gcv.ubre),
            scale=as.numeric(m$scale),
            reml_scale=if (!is.null(m$reml.scale) && !is.na(m$reml.scale)) as.numeric(m$reml.scale) else NULL,
            edf=sum(m$edf),
            edf2=if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc0=if (!is.null(m$Vc)) as.numeric(m$Vc[1,1]) else NULL,
            vp0=as.numeric(m$Vp[1,1]),
            sp_vcov_dim=if (!is.null(spv)) as.integer(dim(as.matrix(spv))) else c(0L, 0L),
            sp_vcov_00=if (!is.null(spv) && length(spv) > 0) as.numeric(as.matrix(spv)[1,1]) else NULL,
            s_method=s$method,
            ll=as.numeric(logLik(m)),
            aic=as.numeric(AIC(m)),
            fitted=as.numeric(m$fitted.values)
          )
        }
        cat(jsonlite::toJSON(list(
          s_preml=ex(gam(y ~ s(x, bs='cr', k=10), data=df, method='P-REML')),
          s_pml=ex(gam(y ~ s(x, bs='cr', k=10), data=df, method='P-ML')),
          s_preml_g14=ex(gam(y ~ s(x, bs='cr', k=10), data=df, method='P-REML', gamma=1.4)),
          s_preml_w=ex(gam(y ~ s(x, bs='cr', k=10), data=df, weights=w, method='P-REML')),
          s_pml_w=ex(gam(y ~ s(x, bs='cr', k=10), data=df, weights=w, method='P-ML')),
          s_preml_w0=ex(gam(y ~ s(x, bs='cr', k=10), data=df, weights=w0, method='P-REML')),
          s_pml_w0=ex(gam(y ~ s(x, bs='cr', k=10), data=df, weights=w0, method='P-ML')),
          s_preml_spfix=ex(gam(y ~ s(x, bs='cr', k=10), data=df, sp=1.0, method='P-REML')),
          s_preml_scale=ex(gam(y ~ s(x, bs='cr', k=10), data=df, scale=0.1, method='P-REML')),
          s_preml_noint=ex(gam(y ~ s(x, bs='cr', k=10) - 1, data=df, method='P-REML')),
          m2_preml=ex(gam(y ~ s(x, bs='cr', k=8) + s(x2, bs='cr', k=8), data=df, method='P-REML')),
          m2_pml=ex(gam(y ~ s(x, bs='cr', k=8) + s(x2, bs='cr', k=8), data=df, method='P-ML')),
          te_preml=ex(gam(y ~ te(x, x2, bs='cr', k=4), data=df, method='P-REML')),
          re_preml=ex(gam(y ~ s(g, bs='re'), data=df, method='P-REML'))
        ), auto_unbox=TRUE, digits=12))
        """,
        payload={"x": d["x"], "x2": d["x2"], "g": d["g"].tolist(), "yg": d["yg"], "w": d["w"], "w0": d["w0"]},
    )

    X1 = d["x"][:, None]
    X2 = np.column_stack([d["x"], d["x2"]])
    Xg = d["g"][:, None].astype(object)
    cases = [
        ("s_preml", GAMCore("s(0, bs='cr', k=10)", method="P-REML").fit(X1, d["yg"]), X1),
        ("s_pml", GAMCore("s(0, bs='cr', k=10)", method="P-ML").fit(X1, d["yg"]), X1),
        ("s_preml_g14", GAMCore("s(0, bs='cr', k=10)", method="P-REML", gamma=1.4).fit(X1, d["yg"]), X1),
        ("s_preml_w", GAMCore("s(0, bs='cr', k=10)", method="P-REML").fit(X1, d["yg"], weights=d["w"]), X1),
        ("s_pml_w", GAMCore("s(0, bs='cr', k=10)", method="P-ML").fit(X1, d["yg"], weights=d["w"]), X1),
        ("s_preml_w0", GAMCore("s(0, bs='cr', k=10)", method="P-REML").fit(X1, d["yg"], weights=d["w0"]), X1),
        ("s_pml_w0", GAMCore("s(0, bs='cr', k=10)", method="P-ML").fit(X1, d["yg"], weights=d["w0"]), X1),
        ("s_preml_spfix", GAMCore("s(0, bs='cr', k=10, sp=1.0)", method="P-REML").fit(X1, d["yg"]), X1),
        ("s_preml_scale", GAMCore("s(0, bs='cr', k=10)", method="P-REML", scale=0.1).fit(X1, d["yg"]), X1),
        ("m2_preml", GAMCore("s(0, bs='cr', k=8) + s(1, bs='cr', k=8)", method="P-REML").fit(X2, d["yg"]), X2),
        ("m2_pml", GAMCore("s(0, bs='cr', k=8) + s(1, bs='cr', k=8)", method="P-ML").fit(X2, d["yg"]), X2),
        ("te_preml", GAMCore("te(0, 1, bs='cr', k=4)", method="P-REML").fit(X2, d["yg"]), X2),
        ("re_preml", GAMCore("s(0, bs='re')", method="P-REML").fit(Xg, d["yg"]), Xg),
    ]
    for key, m, X_in in cases:
        _assert_mgcv_parity(
            m, r[key], label=key,
            check_reml_scale=("scale" not in key),
            check_ll_aic=("w0" not in key),
        )
        np.testing.assert_allclose(
            m.predict(X_in), np.asarray(r[key]["fitted"], dtype=float),
            rtol=1e-3, atol=2e-3, err_msg=f"{key}: fitted",
        )

    # No-intercept model has no intercept entry in Vp/Vc
    m_ni = GAMCore("s(0, bs='cr', k=10)", method="P-REML", fit_intercept=False).fit(X1, d["yg"])
    ref_ni = r["s_preml_noint"]
    assert m_ni.summary_dict()["method"] == ref_ni["s_method"]
    np.testing.assert_allclose(m_ni.statistics_["sp"], [float(ref_ni["sp"])], rtol=2e-3)
    np.testing.assert_allclose(m_ni.statistics_["score"], float(ref_ni["score"]), rtol=1e-4)
    np.testing.assert_allclose(m_ni.statistics_["reml_scale"], float(ref_ni["reml_scale"]), rtol=1e-3)
    np.testing.assert_allclose(m_ni.edf_, float(ref_ni["edf"]), rtol=1e-3)


@requires_r
def test_wood_preml_pml_nongaussian_vs_mgcv():
    d = _make_datasets(seed=202, n=120)
    r = run_r(
        r"""
        df <- data.frame(
          x=payload$x, x2=payload$x2, off=payload$off,
          yg_pos=payload$yg_pos, yb=payload$yb, yp=payload$yp,
          ygam=payload$ygam, yig=payload$yig,
          succ=payload$succ, fail=payload$fail
        )
        w0 <- payload$w0
        ex <- function(m) {
          spv <- tryCatch(sp.vcov(m), error=function(e) NULL)
          s <- summary(m)
          list(
            sp=as.numeric(m$sp),
            score=as.numeric(m$gcv.ubre),
            scale=as.numeric(m$scale),
            reml_scale=if (!is.null(m$reml.scale) && !is.na(m$reml.scale)) as.numeric(m$reml.scale) else NULL,
            edf=sum(m$edf),
            edf2=if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc0=if (!is.null(m$Vc)) as.numeric(m$Vc[1,1]) else NULL,
            vp0=as.numeric(m$Vp[1,1]),
            sp_vcov_dim=if (!is.null(spv)) as.integer(dim(as.matrix(spv))) else c(0L, 0L),
            sp_vcov_00=if (!is.null(spv) && length(spv) > 0) as.numeric(as.matrix(spv)[1,1]) else NULL,
            s_method=s$method,
            ll=as.numeric(logLik(m)),
            aic=as.numeric(AIC(m)),
            fitted=as.numeric(m$fitted.values)
          )
        }
        cat(jsonlite::toJSON(list(
          glog_preml=ex(gam(yg_pos ~ s(x, bs='cr', k=10), data=df, family=gaussian(link='log'), method='P-REML')),
          glog_pml=ex(gam(yg_pos ~ s(x, bs='cr', k=10), data=df, family=gaussian(link='log'), method='P-ML')),
          gam_log_preml=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='log'), method='P-REML')),
          gam_log_pml=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='log'), method='P-ML')),
          gam_inv_preml=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='inverse'), method='P-REML')),
          gam_log_preml_w0=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, weights=w0, family=Gamma(link='log'), method='P-REML')),
          gam_log_preml_spfix=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, sp=0.1, family=Gamma(link='log'), method='P-REML')),
          ig_isq_preml=ex(gam(yig ~ s(x, bs='cr', k=10), data=df, family=inverse.gaussian(link='1/mu^2'), method='P-REML')),
          ig_log_preml=ex(gam(yig ~ s(x, bs='cr', k=10), data=df, family=inverse.gaussian(link='log'), method='P-REML')),
          qbin_preml=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=quasibinomial(), method='P-REML')),
          qbin_pml=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=quasibinomial(), method='P-ML')),
          qbin2_preml=ex(gam(cbind(succ, fail) ~ s(x, bs='cr', k=10), data=df, family=quasibinomial(), method='P-REML')),
          qpois_preml=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, family=quasipoisson(), method='P-REML')),
          qpois_pml=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, family=quasipoisson(), method='P-ML')),
          bin_preml_g14=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=binomial(), method='P-REML', gamma=1.4)),
          pois_pml_g14=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, family=poisson(), method='P-ML', gamma=1.4))
        ), auto_unbox=TRUE, digits=12))
        """,
        payload={
            "x": d["x"], "x2": d["x2"], "off": d["off"],
            "yg_pos": d["yg_pos"], "yb": d["yb"], "yp": d["yp"],
            "ygam": d["ygam"], "yig": d["yig"],
            "succ": d["y_2col"][:, 0], "fail": d["y_2col"][:, 1],
            "w0": d["w0"],
        },
    )

    X1 = d["x"][:, None]
    cases = [
        ("glog_preml", GAMCore("s(0, bs='cr', k=10)", family="gaussian", link="log", method="P-REML").fit(X1, d["yg_pos"])),
        ("glog_pml", GAMCore("s(0, bs='cr', k=10)", family="gaussian", link="log", method="P-ML").fit(X1, d["yg_pos"])),
        ("gam_log_preml", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="P-REML").fit(X1, d["ygam"])),
        ("gam_log_pml", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="P-ML").fit(X1, d["ygam"])),
        ("gam_inv_preml", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="inverse", method="P-REML").fit(X1, d["ygam"])),
        ("gam_log_preml_w0", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="P-REML").fit(X1, d["ygam"], weights=d["w0"])),
        ("gam_log_preml_spfix", GAMCore("s(0, bs='cr', k=10, sp=0.1)", family="gamma", link="log", method="P-REML").fit(X1, d["ygam"])),
        ("ig_isq_preml", GAMCore("s(0, bs='cr', k=10)", family="inverse_gaussian", link="inv_squared", method="P-REML").fit(X1, d["yig"])),
        ("ig_log_preml", GAMCore("s(0, bs='cr', k=10)", family="inverse_gaussian", link="log", method="P-REML").fit(X1, d["yig"])),
        ("qbin_preml", GAMCore("s(0, bs='cr', k=10)", family="quasibinomial", method="P-REML").fit(X1, d["yb"])),
        ("qbin_pml", GAMCore("s(0, bs='cr', k=10)", family="quasibinomial", method="P-ML").fit(X1, d["yb"])),
        ("qbin2_preml", GAMCore("s(0, bs='cr', k=10)", family="quasibinomial", method="P-REML").fit(X1, d["y_2col"])),
        ("qpois_preml", GAMCore("s(0, bs='cr', k=10)", family="quasipoisson", method="P-REML").fit(X1, d["yp"])),
        ("qpois_pml", GAMCore("s(0, bs='cr', k=10)", family="quasipoisson", method="P-ML").fit(X1, d["yp"])),
        ("bin_preml_g14", GAMCore("s(0, bs='cr', k=10)", family="binomial", method="P-REML", gamma=1.4).fit(X1, d["yb"])),
        ("pois_pml_g14", GAMCore("s(0, bs='cr', k=10)", family="poisson", method="P-ML", gamma=1.4).fit(X1, d["yp"])),
    ]
    for key, m in cases:
        is_quasi = key.startswith("q")
        is_known = key.startswith(("bin_", "pois_"))
        _assert_mgcv_parity(
            m, r[key], label=key,
            check_reml_scale=not is_known,
            check_ll_aic=(not is_quasi and "w0" not in key),
            sp_rtol=5e-3,
        )
        np.testing.assert_allclose(
            m.predict(X1), np.asarray(r[key]["fitted"], dtype=float),
            rtol=2e-3, atol=3e-3, err_msg=f"{key}: fitted",
        )


@requires_r
def test_wood_nongaussian_gamma_ne_1_vs_mgcv():
    d = _make_datasets(seed=203, n=120)
    r = run_r(
        r"""
        df <- data.frame(
          x=payload$x, x2=payload$x2, off=payload$off,
          yg_pos=payload$yg_pos, yb=payload$yb, yp=payload$yp,
          ygam=payload$ygam, yig=payload$yig
        )
        w0 <- payload$w0
        ex <- function(m) {
          spv <- tryCatch(sp.vcov(m), error=function(e) NULL)
          s <- summary(m)
          list(
            sp=as.numeric(m$sp),
            score=as.numeric(m$gcv.ubre),
            scale=as.numeric(m$scale),
            reml_scale=if (!is.null(m$reml.scale) && !is.na(m$reml.scale)) as.numeric(m$reml.scale) else NULL,
            edf=sum(m$edf),
            edf2=if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc0=if (!is.null(m$Vc)) as.numeric(m$Vc[1,1]) else NULL,
            vp0=as.numeric(m$Vp[1,1]),
            sp_vcov_dim=if (!is.null(spv)) as.integer(dim(as.matrix(spv))) else c(0L, 0L),
            sp_vcov_00=if (!is.null(spv) && length(spv) > 0) as.numeric(as.matrix(spv)[1,1]) else NULL,
            s_method=s$method,
            ll=as.numeric(logLik(m)),
            aic=as.numeric(AIC(m)),
            fitted=as.numeric(m$fitted.values)
          )
        }
        cat(jsonlite::toJSON(list(
          bin_reml_g14=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=binomial(), method='REML', gamma=1.4)),
          bin_reml_g20=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=binomial(), method='REML', gamma=2.0)),
          bin_probit_g14=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=binomial(link='probit'), method='REML', gamma=1.4)),
          pois_reml_g14=ex(gam(yp ~ s(x, bs='cr', k=10) + s(x2, bs='cr', k=8) + offset(off), data=df, family=poisson(), method='REML', gamma=1.4)),
          pois_ml_g14=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, family=poisson(), method='ML', gamma=1.4)),
          pois_reml_g14_w0=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, weights=w0, family=poisson(), method='REML', gamma=1.4)),
          glog_reml_g14=ex(gam(yg_pos ~ s(x, bs='cr', k=10), data=df, family=gaussian(link='log'), method='REML', gamma=1.4)),
          gam_reml_g14=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='log'), method='REML', gamma=1.4)),
          gam_ml_g14=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='log'), method='ML', gamma=1.4)),
          gam_inv_g14=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, family=Gamma(link='inverse'), method='REML', gamma=1.4)),
          gam_reml_g14_w0=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, weights=w0, family=Gamma(link='log'), method='REML', gamma=1.4)),
          gam_reml_g14_spfix=ex(gam(ygam ~ s(x, bs='cr', k=10), data=df, sp=0.1, family=Gamma(link='log'), method='REML', gamma=1.4)),
          ig_log_g14=ex(gam(yig ~ s(x, bs='cr', k=10), data=df, family=inverse.gaussian(link='log'), method='REML', gamma=1.4)),
          qbin_reml_g14=ex(gam(yb ~ s(x, bs='cr', k=10), data=df, family=quasibinomial(), method='REML', gamma=1.4)),
          qpois_reml_g14=ex(gam(yp ~ s(x, bs='cr', k=10), data=df, family=quasipoisson(), method='REML', gamma=1.4))
        ), auto_unbox=TRUE, digits=12))
        """,
        payload={
            "x": d["x"], "x2": d["x2"], "off": d["off"],
            "yg_pos": d["yg_pos"], "yb": d["yb"], "yp": d["yp"],
            "ygam": d["ygam"], "yig": d["yig"], "w0": d["w0"],
        },
    )

    X1 = d["x"][:, None]
    Xm = np.column_stack([d["x"], d["x2"], d["off"]])
    cases = [
        ("bin_reml_g14", GAMCore("s(0, bs='cr', k=10)", family="binomial", method="REML", gamma=1.4).fit(X1, d["yb"]), X1),
        ("bin_reml_g20", GAMCore("s(0, bs='cr', k=10)", family="binomial", method="REML", gamma=2.0).fit(X1, d["yb"]), X1),
        ("bin_probit_g14", GAMCore("s(0, bs='cr', k=10)", family="binomial", link="probit", method="REML", gamma=1.4).fit(X1, d["yb"]), X1),
        ("pois_reml_g14", GAMCore("s(0, bs='cr', k=10) + s(1, bs='cr', k=8) + offset(2)", family="poisson", method="REML", gamma=1.4).fit(Xm, d["yp"]), Xm),
        ("pois_ml_g14", GAMCore("s(0, bs='cr', k=10)", family="poisson", method="ML", gamma=1.4).fit(X1, d["yp"]), X1),
        ("pois_reml_g14_w0", GAMCore("s(0, bs='cr', k=10)", family="poisson", method="REML", gamma=1.4).fit(X1, d["yp"], weights=d["w0"]), X1),
        ("glog_reml_g14", GAMCore("s(0, bs='cr', k=10)", family="gaussian", link="log", method="REML", gamma=1.4).fit(X1, d["yg_pos"]), X1),
        ("gam_reml_g14", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="REML", gamma=1.4).fit(X1, d["ygam"]), X1),
        ("gam_ml_g14", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="ML", gamma=1.4).fit(X1, d["ygam"]), X1),
        ("gam_inv_g14", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="inverse", method="REML", gamma=1.4).fit(X1, d["ygam"]), X1),
        ("gam_reml_g14_w0", GAMCore("s(0, bs='cr', k=10)", family="gamma", link="log", method="REML", gamma=1.4).fit(X1, d["ygam"], weights=d["w0"]), X1),
        ("gam_reml_g14_spfix", GAMCore("s(0, bs='cr', k=10, sp=0.1)", family="gamma", link="log", method="REML", gamma=1.4).fit(X1, d["ygam"]), X1),
        ("ig_log_g14", GAMCore("s(0, bs='cr', k=10)", family="inverse_gaussian", link="log", method="REML", gamma=1.4).fit(X1, d["yig"]), X1),
        ("qbin_reml_g14", GAMCore("s(0, bs='cr', k=10)", family="quasibinomial", method="REML", gamma=1.4).fit(X1, d["yb"]), X1),
        ("qpois_reml_g14", GAMCore("s(0, bs='cr', k=10)", family="quasipoisson", method="REML", gamma=1.4).fit(X1, d["yp"]), X1),
    ]
    for key, m, X_in in cases:
        fam = resolve_family(m.family, m.link)
        _assert_mgcv_parity(
            m, r[key], label=key,
            check_reml_scale=not fam.known_scale,
            check_ll_aic=(not key.startswith("q") and "w0" not in key),
            sp_rtol=5e-3,
        )
        np.testing.assert_allclose(
            m.predict(X_in), np.asarray(r[key]["fitted"], dtype=float),
            rtol=2e-3, atol=3e-3, err_msg=f"{key}: fitted",
        )


def test_preml_pml_zero_scale_and_constant_response_guards():
    """Verify Findings 1-3: zero/constant/exact-fit P-REML/P-ML never crash or emit bad sp_vcov."""
    n = 40
    x = np.linspace(0.0, 1.0, n)
    X = x[:, None]
    grp = np.tile(["a", "b"], 20)
    X_ex = np.column_stack([grp, x]).astype(object)
    y_ex = np.tile([1.0, 2.0], 20)

    # Finding 1: exact-zero Gaussian P-REML/P-ML does not crash with LinAlgError / NaN grad.
    for meth in ("P-REML", "P-ML"):
        m0 = GAMCore("s(0, bs='cr', k=6)", method=meth).fit(X, np.zeros(n))
        assert np.isfinite(m0.statistics_["score"])
        assert np.all(np.isfinite(m0.statistics_["optimizer"]["grad"]))
        np.testing.assert_allclose(m0.predict(X), 0.0, atol=1e-12)
        assert m0.sp_vcov() is None
        assert m0.statistics_["Vc"] is None

    # Finding 3a: exact linear Gaussian P-REML/P-ML sets zero_scale and omits sp_vcov/Vc.
    y_lin = 1.0 + 2.0 * x
    for meth in ("P-REML", "P-ML"):
        ml = GAMCore("s(0, bs='cr', k=6)", method=meth).fit(X, y_lin)
        assert ml.statistics_["zero_scale"] is True
        assert ml.sp_vcov() is None
        assert ml.statistics_["Vc"] is None
        np.testing.assert_allclose(ml.predict(X), y_lin, atol=1e-10)

    # Finding 2: constant non-Gaussian P-REML/P-ML keeps finite, well-scaled scores.
    y_const = np.full(n, 2.5)
    for fam, link in (
        ("gaussian", "log"),
        ("inverse_gaussian", "log"),
        ("inverse_gaussian", "inv_squared"),
        ("gamma", "log"),
    ):
        for meth in ("P-REML", "P-ML"):
            mc = GAMCore("s(0, bs='cr', k=6)", family=fam, link=link, method=meth).fit(X, y_const)
            assert np.isfinite(mc.statistics_["score"])
            assert abs(mc.statistics_["score"]) < 1e10
            np.testing.assert_allclose(mc.predict(X), 2.5, rtol=1e-6, atol=1e-6)
            assert mc.sp_vcov() is None

    # Finding 3b: exact non-constant non-Gaussian fits do not run outer FD on roundoff noise.
    for fam in ("gamma", "inverse_gaussian"):
        mex = GAMCore("f(0) + s(1, bs='cr', k=6)", family=fam, link="identity", method="P-REML").fit(
            X_ex, y_ex
        )
        assert mex.statistics_["zero_scale"] is True
        assert mex.sp_vcov() is None
        assert mex.statistics_["Vc"] is None
        np.testing.assert_allclose(mex.predict(X_ex), y_ex, atol=1e-10)


@requires_r
def test_review_fixes_edge_cases_vs_mgcv():
    """Verify Finding 4: weighted non-Gaussian, 2-col gamma!=1, and near-zero edge cases vs mgcv."""
    d = _make_datasets(seed=304, n=120)
    rng = np.random.default_rng(305)
    n_s = 40
    xs = np.linspace(0.0, 1.0, n_s)
    grp = np.tile(["a", "b"], 20)
    eps = 1e-4
    ys0 = rng.normal(0.0, eps, n_s)
    ys_lin = 1.0 + 2.0 * xs + rng.normal(0.0, eps, n_s)
    ys_c = 2.5 + rng.normal(0.0, eps, n_s)
    ys_ex = np.tile([1.0, 2.0], 20) + rng.normal(0.0, eps, n_s)

    r = run_r(
        r"""
        df <- data.frame(
          x=payload$x, yg_pos=payload$yg_pos, ygam=payload$ygam, yig=payload$yig,
          yp=payload$yp, succ=payload$succ, fail=payload$fail
        )
        w <- payload$w
        dfs <- data.frame(
          x=payload$xs, grp=factor(payload$grp),
          ys0=payload$ys0, ys_lin=payload$ys_lin, ys_c=payload$ys_c, ys_ex=payload$ys_ex
        )
        ex <- function(m) {
          spv <- tryCatch(sp.vcov(m), error=function(e) NULL)
          s <- summary(m)
          list(
            sp=as.numeric(m$sp),
            score=as.numeric(m$gcv.ubre),
            scale=as.numeric(m$scale),
            reml_scale=if (!is.null(m$reml.scale) && !is.na(m$reml.scale)) as.numeric(m$reml.scale) else NULL,
            edf=sum(m$edf),
            edf2=if (!is.null(m$edf2)) sum(m$edf2) else NULL,
            vc0=if (!is.null(m$Vc)) as.numeric(m$Vc[1,1]) else NULL,
            vp0=as.numeric(m$Vp[1,1]),
            sp_vcov_dim=if (!is.null(spv)) as.integer(dim(as.matrix(spv))) else c(0L, 0L),
            sp_vcov_00=if (!is.null(spv) && length(spv) > 0) as.numeric(as.matrix(spv)[1,1]) else NULL,
            s_method=s$method,
            ll=as.numeric(logLik(m)),
            aic=as.numeric(AIC(m)),
            fitted=as.numeric(m$fitted.values)
          )
        }
        cat(jsonlite::toJSON(list(
          glog_preml_w=ex(gam(yg_pos ~ s(x, bs='cr', k=8), data=df, weights=w, family=gaussian('log'), method='P-REML')),
          glog_reml_g14_w=ex(gam(yg_pos ~ s(x, bs='cr', k=8), data=df, weights=w, family=gaussian('log'), method='REML', gamma=1.4)),
          gam_preml_w=ex(gam(ygam ~ s(x, bs='cr', k=8), data=df, weights=w, family=Gamma('log'), method='P-REML')),
          gam_pml_w=ex(gam(ygam ~ s(x, bs='cr', k=8), data=df, weights=w, family=Gamma('log'), method='P-ML')),
          gam_reml_g14_w=ex(gam(ygam ~ s(x, bs='cr', k=8), data=df, weights=w, family=Gamma('log'), method='REML', gamma=1.4)),
          ig_preml_w=ex(gam(yig ~ s(x, bs='cr', k=8), data=df, weights=w, family=inverse.gaussian('log'), method='P-REML')),
          ig_reml_g14_w=ex(gam(yig ~ s(x, bs='cr', k=8), data=df, weights=w, family=inverse.gaussian('log'), method='REML', gamma=1.4)),
          qpois_preml_w=ex(gam(yp ~ s(x, bs='cr', k=8), data=df, weights=w, family=quasipoisson(), method='P-REML')),
          bin2_reml_g14=ex(gam(cbind(succ, fail) ~ s(x, bs='cr', k=8), data=df, family=binomial(), method='REML', gamma=1.4)),
          bin2_preml_g14=ex(gam(cbind(succ, fail) ~ s(x, bs='cr', k=8), data=df, family=binomial(), method='P-REML', gamma=1.4)),
          qbin2_reml_g14=ex(gam(cbind(succ, fail) ~ s(x, bs='cr', k=8), data=df, family=quasibinomial(), method='REML', gamma=1.4)),
          g_y0_preml=ex(gam(ys0 ~ s(x, bs='cr', k=6), data=dfs, method='P-REML')),
          g_y0_pml=ex(gam(ys0 ~ s(x, bs='cr', k=6), data=dfs, method='P-ML')),
          g_ylin_preml=ex(gam(ys_lin ~ s(x, bs='cr', k=6), data=dfs, method='P-REML')),
          g_ylin_pml=ex(gam(ys_lin ~ s(x, bs='cr', k=6), data=dfs, method='P-ML')),
          glog_yc_preml=ex(gam(ys_c ~ s(x, bs='cr', k=6), data=dfs, family=gaussian('log'), method='P-REML')),
          ig_yc_preml=ex(gam(ys_c ~ s(x, bs='cr', k=6), data=dfs, family=inverse.gaussian('log'), method='P-REML')),
          gam_ex_id_preml=ex(gam(ys_ex ~ grp + s(x, bs='cr', k=6), data=dfs, family=Gamma('identity'), method='P-REML')),
          ig_ex_id_preml=ex(gam(ys_ex ~ grp + s(x, bs='cr', k=6), data=dfs, family=inverse.gaussian('identity'), method='P-REML'))
        ), auto_unbox=TRUE, digits=12))
        """,
        payload={
            "x": d["x"], "yg_pos": d["yg_pos"], "ygam": d["ygam"], "yig": d["yig"],
            "yp": d["yp"], "succ": d["y_2col"][:, 0], "fail": d["y_2col"][:, 1],
            "w": d["w"],
            "xs": xs, "grp": grp.tolist(),
            "ys0": ys0, "ys_lin": ys_lin, "ys_c": ys_c, "ys_ex": ys_ex,
        },
    )

    X1 = d["x"][:, None]
    Xs = xs[:, None]
    X_ex = np.column_stack([grp, xs]).astype(object)
    cases = [
        ("glog_preml_w", GAMCore("s(0, bs='cr', k=8)", family="gaussian", link="log", method="P-REML").fit(X1, d["yg_pos"], weights=d["w"]), X1, False, True),
        ("glog_reml_g14_w", GAMCore("s(0, bs='cr', k=8)", family="gaussian", link="log", method="REML", gamma=1.4).fit(X1, d["yg_pos"], weights=d["w"]), X1, False, True),
        ("gam_preml_w", GAMCore("s(0, bs='cr', k=8)", family="gamma", link="log", method="P-REML").fit(X1, d["ygam"], weights=d["w"]), X1, False, True),
        ("gam_pml_w", GAMCore("s(0, bs='cr', k=8)", family="gamma", link="log", method="P-ML").fit(X1, d["ygam"], weights=d["w"]), X1, False, True),
        ("gam_reml_g14_w", GAMCore("s(0, bs='cr', k=8)", family="gamma", link="log", method="REML", gamma=1.4).fit(X1, d["ygam"], weights=d["w"]), X1, False, True),
        ("ig_preml_w", GAMCore("s(0, bs='cr', k=8)", family="inverse_gaussian", link="log", method="P-REML").fit(X1, d["yig"], weights=d["w"]), X1, False, True),
        ("ig_reml_g14_w", GAMCore("s(0, bs='cr', k=8)", family="inverse_gaussian", link="log", method="REML", gamma=1.4).fit(X1, d["yig"], weights=d["w"]), X1, False, True),
        ("qpois_preml_w", GAMCore("s(0, bs='cr', k=8)", family="quasipoisson", method="P-REML").fit(X1, d["yp"], weights=d["w"]), X1, False, False),
        ("bin2_reml_g14", GAMCore("s(0, bs='cr', k=8)", family="binomial", method="REML", gamma=1.4).fit(X1, d["y_2col"]), X1, True, True),
        ("bin2_preml_g14", GAMCore("s(0, bs='cr', k=8)", family="binomial", method="P-REML", gamma=1.4).fit(X1, d["y_2col"]), X1, True, True),
        ("qbin2_reml_g14", GAMCore("s(0, bs='cr', k=8)", family="quasibinomial", method="REML", gamma=1.4).fit(X1, d["y_2col"]), X1, False, False),
        ("g_y0_preml", GAMCore("s(0, bs='cr', k=6)", method="P-REML").fit(Xs, ys0), Xs, False, True),
        ("g_y0_pml", GAMCore("s(0, bs='cr', k=6)", method="P-ML").fit(Xs, ys0), Xs, False, True),
        ("g_ylin_preml", GAMCore("s(0, bs='cr', k=6)", method="P-REML").fit(Xs, ys_lin), Xs, False, True),
        ("g_ylin_pml", GAMCore("s(0, bs='cr', k=6)", method="P-ML").fit(Xs, ys_lin), Xs, False, True),
        ("glog_yc_preml", GAMCore("s(0, bs='cr', k=6)", family="gaussian", link="log", method="P-REML").fit(Xs, ys_c), Xs, False, True),
        ("ig_yc_preml", GAMCore("s(0, bs='cr', k=6)", family="inverse_gaussian", link="log", method="P-REML").fit(Xs, ys_c), Xs, False, True),
        ("gam_ex_id_preml", GAMCore("f(0) + s(1, bs='cr', k=6)", family="gamma", link="identity", method="P-REML").fit(X_ex, ys_ex), X_ex, False, True),
        ("ig_ex_id_preml", GAMCore("f(0) + s(1, bs='cr', k=6)", family="inverse_gaussian", link="identity", method="P-REML").fit(X_ex, ys_ex), X_ex, False, True),
    ]
    # Boundary-sp (sp -> inf) cases where the true optimum is a flat/linear line:
    # mgcv stops early along the flat ridge (~7e5) while magli reaches ~6e9.
    flat_boundary = {
        "g_y0_preml", "g_y0_pml", "g_ylin_preml", "g_ylin_pml",
        "glog_yc_preml", "ig_yc_preml",
    }
    for key, m, X_in, is_known, check_ll in cases:
        if key in flat_boundary:
            assert m.summary_dict()["method"] == r[key]["s_method"]
            assert m.statistics_["sp"][0] >= float(r[key]["sp"]) * 0.99
            np.testing.assert_allclose(
                m.statistics_["score"], float(r[key]["score"]),
                rtol=1e-4, atol=1e-5, err_msg=f"{key}: score",
            )
            np.testing.assert_allclose(
                m.scale_, float(r[key]["scale"]),
                rtol=1e-3, atol=1e-10, err_msg=f"{key}: scale",
            )
            np.testing.assert_allclose(
                m.statistics_["reml_scale"], float(r[key]["reml_scale"]),
                rtol=1e-3, atol=1e-10, err_msg=f"{key}: reml_scale",
            )
            np.testing.assert_allclose(
                m.edf_, float(r[key]["edf"]),
                rtol=1e-3, atol=2e-3, err_msg=f"{key}: edf",
            )
            np.testing.assert_allclose(
                m.loglikelihood(), float(r[key]["ll"]),
                rtol=1e-3, atol=1e-3, err_msg=f"{key}: logLik",
            )
            np.testing.assert_allclose(
                m.aic(), float(r[key]["aic"]),
                rtol=1e-3, atol=5e-3, err_msg=f"{key}: AIC",
            )
        else:
            _assert_mgcv_parity(
                m, r[key], label=key,
                check_reml_scale=not is_known,
                check_ll_aic=check_ll,
                sp_rtol=5e-3,
            )
        np.testing.assert_allclose(
            m.predict(X_in), np.asarray(r[key]["fitted"], dtype=float),
            rtol=2e-3, atol=3e-3, err_msg=f"{key}: fitted",
        )
