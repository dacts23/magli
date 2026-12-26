"""Shared response-family and link functions for Gaussian, binomial, and Poisson GAMs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammaln, log_ndtr, logit, ndtr, ndtri, xlogy

_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
SUPPORTED_LINKS: dict[str, tuple[str, ...]] = {
    "gaussian": ("identity", "log", "inverse"),
    "binomial": ("logit", "probit", "cloglog"),
    "poisson": ("log", "sqrt", "identity"),
}


def _norm_pdf(eta: np.ndarray) -> np.ndarray:
    eta_arr = np.asarray(eta, dtype=float)
    return np.exp(-0.5 * eta_arr**2 - _LOG_SQRT_2PI)


def _inv_mills_pos(eta: np.ndarray) -> np.ndarray:
    """Compute ``phi(eta) / Phi(eta)`` stably for all finite ``eta``."""
    eta_arr = np.asarray(eta, dtype=float)
    out = np.empty_like(eta_arr, dtype=float)
    far_neg = eta_arr < -25.0
    if np.any(far_neg):
        z = eta_arr[far_neg]
        inv_z = 1.0 / z
        # Asymptotic expansion avoids 0/0 in extreme left tails.
        out[far_neg] = -z - inv_z + 2.0 * inv_z**3
    if np.any(~far_neg):
        z = eta_arr[~far_neg]
        out[~far_neg] = np.exp(-0.5 * z**2 - _LOG_SQRT_2PI - log_ndtr(z))
    return out


def _probit_q_terms(
    eta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return tail-safe ``(q, wf_unit, qp, qpp)`` for probit."""
    eta_arr = np.asarray(eta, dtype=float)
    r_pos = _inv_mills_pos(eta_arr)
    r_neg = _inv_mills_pos(-eta_arr)
    # q = phi / (Phi * (1 - Phi)) computed from the larger denominator.
    q = np.where(eta_arr >= 0.0, r_neg / np.maximum(ndtr(eta_arr), 1e-300), r_pos / np.maximum(ndtr(-eta_arr), 1e-300))
    a = r_neg - r_pos - eta_arr
    a_prime = r_neg * (r_neg - eta_arr) + r_pos * (eta_arr + r_pos) - 1.0
    qp = q * a
    qpp = q * (a**2 + a_prime)
    return q, r_pos * r_neg, qp, qpp


def _cloglog_q_terms(
    eta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return tail-safe ``(u, q, t, qp, qpp)`` for cloglog."""
    eta_c = np.clip(np.asarray(eta, dtype=float), -700.0, 50.0)
    u = np.exp(eta_c)
    small = u < 1e-7
    q = np.where(
        small,
        1.0 + 0.5 * u + (u**2) / 12.0,
        np.where(u > 37.0, u, u / np.maximum(-np.expm1(-u), np.finfo(float).tiny)),
    )
    t = np.where(
        small,
        1.0 - 0.5 * u + (u**2) / 12.0,
        np.where(u > 700.0, 0.0, q * np.exp(-np.minimum(u, 700.0))),
    )
    one_m_t = np.where(small, 0.5 * u - (u**2) / 12.0, 1.0 - t)
    qp = q * one_m_t
    qpp = q * (one_m_t * (1.0 - 2.0 * t) + u * t)
    return u, q, t, qp, qpp


def _binomial_lchoose(
    y: np.ndarray, w: np.ndarray, trials=None
) -> np.ndarray:
    """Return binomial log-combinatorial term, preserving trial counts under extra row weights."""
    if trials is None:
        return (
            gammaln(w + 1.0)
            - gammaln(w * y + 1.0)
            - gammaln(w * (1.0 - y) + 1.0)
        )
    t = np.asarray(trials, dtype=float)
    rep_w = np.divide(w, t, out=np.zeros_like(w), where=t > 0.0)
    return rep_w * (
        gammaln(t + 1.0)
        - gammaln(t * y + 1.0)
        - gammaln(t * (1.0 - y) + 1.0)
    )


@dataclass(frozen=True)
class Link:
    name: str

    @property
    def has_exp_eta_cap(self) -> bool:
        return self.name in ("logit", "probit", "cloglog", "log")

    def clip_eta(self, eta) -> np.ndarray:
        eta_arr = np.asarray(eta, dtype=float)
        return np.clip(eta_arr, -50.0, 50.0) if self.has_exp_eta_cap else eta_arr

    def link(self, mu):
        if self.name == "identity":
            return np.asarray(mu, dtype=float)
        if self.name == "log":
            return np.log(np.asarray(mu, dtype=float))
        if self.name == "logit":
            return logit(mu)
        if self.name == "probit":
            return ndtri(mu)
        if self.name == "cloglog":
            return np.log(-np.log1p(-np.asarray(mu, dtype=float)))
        if self.name == "sqrt":
            return np.sqrt(np.maximum(np.asarray(mu, dtype=float), 0.0))
        if self.name == "inverse":
            mu_arr = np.asarray(mu, dtype=float)
            return 1.0 / mu_arr
        raise ValueError(f"unsupported link {self.name!r}")

    def link_inv(self, eta):
        if self.name == "identity":
            return np.asarray(eta, dtype=float)
        if self.name == "log":
            return np.exp(np.clip(eta, -700.0, 700.0))
        if self.name == "logit":
            return expit(eta)
        if self.name == "probit":
            return ndtr(eta)
        if self.name == "cloglog":
            u = np.exp(np.clip(eta, -700.0, 37.0))
            return -np.expm1(-u)
        if self.name == "sqrt":
            return np.asarray(eta, dtype=float) ** 2
        if self.name == "inverse":
            eta_arr = np.asarray(eta, dtype=float)
            nz = eta_arr != 0.0
            return np.where(nz, 1.0 / np.where(nz, eta_arr, 1.0), np.inf)
        raise ValueError(f"unsupported link {self.name!r}")

    def dmu_deta(self, eta):
        if self.name == "identity":
            return np.ones_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        if self.name == "logit":
            tail = expit(-np.abs(eta))
            return tail * (1.0 - tail)
        if self.name == "probit":
            return _norm_pdf(eta)
        if self.name == "cloglog":
            eta_c = np.clip(eta, -700.0, 37.0)
            return np.exp(eta_c - np.exp(eta_c))
        if self.name == "sqrt":
            return 2.0 * np.asarray(eta, dtype=float)
        if self.name == "inverse":
            eta_arr = np.asarray(eta, dtype=float)
            nz = eta_arr != 0.0
            return np.where(nz, -1.0 / np.where(nz, eta_arr, 1.0) ** 2, np.inf)
        raise ValueError(f"unsupported link {self.name!r}")

    def d2mu_deta2(self, eta):
        if self.name == "identity":
            return np.zeros_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        if self.name == "logit":
            return self.dmu_deta(eta) * (1.0 - 2.0 * expit(eta))
        if self.name == "probit":
            eta_arr = np.asarray(eta, dtype=float)
            return -eta_arr * _norm_pdf(eta_arr)
        if self.name == "cloglog":
            eta_c = np.clip(eta, -700.0, 37.0)
            u = np.exp(eta_c)
            return (1.0 - u) * np.exp(eta_c - u)
        if self.name == "sqrt":
            return np.full_like(eta, 2.0, dtype=float)
        if self.name == "inverse":
            eta_arr = np.asarray(eta, dtype=float)
            nz = eta_arr != 0.0
            return np.where(nz, 2.0 / np.where(nz, eta_arr, 1.0) ** 3, np.inf)
        raise ValueError(f"unsupported link {self.name!r}")

    def d3mu_deta3(self, eta):
        if self.name == "identity":
            return np.zeros_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        if self.name == "logit":
            first = self.dmu_deta(eta)
            return first * (1.0 - 6.0 * first)
        if self.name == "probit":
            eta_arr = np.asarray(eta, dtype=float)
            return (eta_arr**2 - 1.0) * _norm_pdf(eta_arr)
        if self.name == "cloglog":
            eta_c = np.clip(eta, -700.0, 37.0)
            u = np.exp(eta_c)
            return (1.0 - 3.0 * u + u**2) * np.exp(eta_c - u)
        if self.name == "sqrt":
            return np.zeros_like(eta, dtype=float)
        if self.name == "inverse":
            eta_arr = np.asarray(eta, dtype=float)
            nz = eta_arr != 0.0
            return np.where(nz, -6.0 / np.where(nz, eta_arr, 1.0) ** 4, np.inf)
        raise ValueError(f"unsupported link {self.name!r}")


@dataclass(frozen=True)
class Family:
    name: str
    link: Link
    known_scale: bool
    default_scale: float
    canonical_link: str

    @property
    def is_gaussian_identity(self) -> bool:
        return self.name == "gaussian" and self.link.name == "identity"

    def normalize_y_weights(
        self, y, weights
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Convert 2-column binomial ``(successes, failures)`` into proportions and weights."""
        y_arr = np.asarray(y, dtype=float)
        if self.name == "binomial" and y_arr.ndim == 2 and y_arr.shape[1] == 2:
            if np.any(~np.isfinite(y_arr)) or np.any(y_arr < 0.0):
                raise ValueError(
                    "binomial (successes, failures) counts must be finite and non-negative"
                )
            trials = y_arr[:, 0] + y_arr[:, 1]
            if not np.any(trials > 0.0):
                raise ValueError(
                    "binomial (successes, failures) must have at least one positive trial count"
                )
            y_prop = np.divide(
                y_arr[:, 0], trials, out=np.zeros_like(trials), where=trials > 0.0
            )
            w_eff = (
                trials.copy()
                if weights is None
                else np.asarray(weights, dtype=float) * trials
            )
            if not np.any(w_eff > 0.0):
                raise ValueError("effective weights must have at least one positive entry")
            return y_prop, w_eff
        return self.validate_y(y_arr, weights), weights

    def validate_y(self, y, weights) -> np.ndarray:
        del weights
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            if self.name == "binomial" and y.ndim == 2 and y.shape[1] == 2:
                raise ValueError(
                    "pass two-column binomial responses through normalize_y_weights() first"
                )
            raise ValueError("y must be a one-dimensional array")
        if self.name == "gaussian" and np.any(~np.isfinite(y)):
            raise ValueError("gaussian y values must be finite")
        if self.name == "binomial" and (
            np.any(~np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0))
        ):
            raise ValueError("binomial y values must be between 0 and 1")
        if self.name == "poisson" and (np.any(~np.isfinite(y)) or np.any(y < 0.0)):
            raise ValueError("poisson y values must be finite and non-negative")
        return y

    def init_mu(self, y, weights) -> np.ndarray:
        y = self.validate_y(y, weights)
        if self.name == "gaussian":
            if self.link.name == "identity":
                return y.copy()
            if self.link.name == "log":
                pos = y > 0.0
                if np.all(pos):
                    return y.copy()
                if not np.any(pos):
                    raise ValueError(
                        "gaussian(log) requires at least one positive y value to initialize"
                    )
                fill = max(float(np.mean(y[pos])) * 0.1, 1e-3)
                return np.where(pos, y, fill)
            nz = y != 0.0
            if np.all(nz):
                return y.copy()
            if not np.any(nz):
                raise ValueError(
                    "gaussian(inverse) requires at least one non-zero y value to initialize"
                )
            sign = -1.0 if float(np.mean(y[nz])) < 0.0 else 1.0
            fill = sign * max(float(np.mean(np.abs(y[nz]))) * 0.1, 1e-3)
            return np.where(nz, y, fill)
        if self.name == "poisson":
            return y + 0.1
        w = np.asarray(weights, dtype=float)
        return (w * y + 0.5) / (w + 1.0)

    def variance(self, mu):
        if self.name == "gaussian":
            return np.ones_like(mu, dtype=float)
        if self.name == "poisson":
            return np.asarray(mu, dtype=float)
        return mu * (1.0 - mu)

    def dvar_dmu(self, mu):
        if self.name == "gaussian":
            return np.zeros_like(mu, dtype=float)
        if self.name == "poisson":
            return np.ones_like(mu, dtype=float)
        return 1.0 - 2.0 * mu

    def d2var_dmu2(self, mu):
        if self.name in ("gaussian", "poisson"):
            return np.zeros_like(mu, dtype=float)
        return np.full_like(mu, -2.0, dtype=float)

    def deviance_resids(self, y, mu, weights):
        y = np.asarray(y, dtype=float)
        w = np.asarray(weights, dtype=float)
        if self.name == "gaussian":
            return w * (y - mu) ** 2
        mu = self.clip_mu(mu)
        if self.name == "poisson":
            unit = xlogy(y, y) - xlogy(y, mu) - (y - mu)
            return np.maximum(2.0 * w * unit, 0.0)
        unit = xlogy(y, y) - xlogy(y, mu)
        unit += xlogy(1.0 - y, 1.0 - y) - xlogy(1.0 - y, 1.0 - mu)
        return np.maximum(2.0 * w * unit, 0.0)

    def deviance_from_eta(self, y, eta, weights) -> float:
        """Compute total deviance directly from raw linear predictor ``eta``."""
        y = np.asarray(y, dtype=float)
        eta = np.asarray(eta, dtype=float)
        w = np.asarray(weights, dtype=float)
        active = w > 0.0
        if self.name == "binomial":
            if self.link.name == "logit":
                abs_eta = np.abs(eta)
                # Overflow-free exact logit deviance avoids clipping plateaus past |eta| ~ 27.6.
                log1p_term = np.log1p(np.exp(-abs_eta))
                unit = (
                    xlogy(y, y)
                    + xlogy(1.0 - y, 1.0 - y)
                    + np.where(eta >= 0.0, log1p_term + (1.0 - y) * eta, log1p_term - y * eta)
                )
                return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
            if self.link.name == "probit":
                eta_safe = np.where(active, eta, 0.0)
                if np.any(~np.isfinite(eta_safe)):
                    return float("inf")
                lp = np.where(y > 0.0, y * log_ndtr(eta_safe), 0.0)
                lm = np.where(1.0 - y > 0.0, (1.0 - y) * log_ndtr(-eta_safe), 0.0)
                unit = xlogy(y, y) + xlogy(1.0 - y, 1.0 - y) - lp - lm
                return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
            if self.link.name == "cloglog":
                eta_safe = np.where(active, eta, 0.0)
                if np.any(~np.isfinite(eta_safe)) or np.any((eta_safe > 700.0) & (y < 1.0)):
                    return float("inf")
                tiny = np.finfo(float).tiny
                u = np.exp(np.clip(eta_safe, -700.0, 700.0))
                log_mu = np.where(
                    u < 1e-7,
                    np.log(np.maximum(u, tiny)) - 0.5 * u,
                    np.where(u > 37.0, 0.0, np.log(np.maximum(-np.expm1(-u), tiny))),
                )
                lp = np.where(y > 0.0, y * log_mu, 0.0)
                lm = np.where(1.0 - y > 0.0, -(1.0 - y) * u, 0.0)
                unit = xlogy(y, y) + xlogy(1.0 - y, 1.0 - y) - lp - lm
                return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
        if self.name == "poisson":
            if self.link.name == "log":
                if np.any(eta[active] > 700.0):
                    return float("inf")
                eta_safe = np.where(active, eta, 0.0)
                unit = xlogy(y, y) - y * eta_safe - (y - np.exp(eta_safe))
                return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
            # sqrt and identity links require strictly positive linear predictor on active rows.
            if np.any(~np.isfinite(eta[active])) or np.any(eta[active] <= 0.0):
                return float("inf")
            eta_safe = np.where(active, eta, 1.0)
            mu = self.link.link_inv(eta_safe)
            if np.any(~np.isfinite(mu[active])):
                return float("inf")
            return self.deviance(y, mu, w)
        if self.name == "gaussian":
            if self.link.name == "identity":
                eta_safe = np.where(active, eta, 0.0)
                return float(np.sum(w * (y - eta_safe) ** 2))
            if self.link.name == "log":
                if np.any(~np.isfinite(eta[active])) or np.any(eta[active] > 350.0):
                    return float("inf")
                eta_safe = np.where(active, eta, 0.0)
                dev = float(np.sum(w * (y - np.exp(eta_safe)) ** 2))
                return dev if np.isfinite(dev) else float("inf")
            if self.link.name == "inverse":
                if np.any(~np.isfinite(eta[active])) or np.any(eta[active] == 0.0):
                    return float("inf")
                eta_safe = np.where(active, eta, 1.0)
                dev = float(np.sum(w * (y - 1.0 / eta_safe) ** 2))
                return dev if np.isfinite(dev) else float("inf")
        mu = self.clip_mu(self.link.link_inv(np.clip(eta, -50.0, 50.0)))
        return self.deviance(y, mu, w)

    def deviance(self, y, mu, weights) -> float:
        return float(np.sum(self.deviance_resids(y, mu, weights)))

    def weights_and_derivs(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        w: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(W_F, W_N, dW_F_deta, dW_N_deta)`` for Fisher and signed Newton weights."""
        eps = np.finfo(float).eps
        dmu = self.link.dmu_deta(eta)
        d2mu = self.link.d2mu_deta2(eta)
        off_cap = (active & (np.abs(eta) < 50.0)) if self.link.has_exp_eta_cap else active

        if self.link.name == self.canonical_link:
            W_F = np.where(active, np.maximum(w * dmu, eps), 0.0)
            dW = np.where(off_cap & (W_F > eps), w * d2mu, 0.0)
            return W_F, W_F, dW, dW

        if self.name == "binomial" and self.link.name == "probit":
            q, wf_unit, qp, qpp = _probit_q_terms(eta)
            W_F_raw = w * wf_unit
            W_F = np.where(active, np.maximum(W_F_raw, eps), 0.0)
            W_N = np.where(active, W_F_raw - w * (y - mu) * qp, 0.0)
            dW_F = np.where(off_cap & (W_F > eps), w * (d2mu * q + dmu * qp), 0.0)
            dW_N = np.where(
                off_cap,
                w * (d2mu * q + 2.0 * dmu * qp - (y - mu) * qpp),
                0.0,
            )
            return W_F, W_N, dW_F, dW_N

        if self.name == "binomial" and self.link.name == "cloglog":
            u, q, t, qp, qpp = _cloglog_q_terms(eta)
            one_m_t = np.where(u < 1e-7, 0.5 * u - (u**2) / 12.0, 1.0 - t)
            W_F_raw = w * u * t
            W_F = np.where(active, np.maximum(W_F_raw, eps), 0.0)
            ymu_qp = (y - 1.0) * qp + t * one_m_t
            ymu_qpp = (y - 1.0) * qpp + t * (one_m_t * (1.0 - 2.0 * t) + u * t)
            W_N = np.where(active, W_F_raw - w * ymu_qp, 0.0)
            dW_F = np.where(off_cap & (W_F > eps), w * u * t * (2.0 - t - u), 0.0)
            dW_N = np.where(
                off_cap,
                w * (u * t * (2.0 - t - u) + u * t * one_m_t - ymu_qpp),
                0.0,
            )
            return W_F, W_N, dW_F, dW_N

        d3mu = self.link.d3mu_deta3(eta)
        mu_c = self.clip_mu(mu)
        V = self.variance(mu_c)
        dV = self.dvar_dmu(mu_c)
        d2V = self.d2var_dmu2(mu_c)
        pos_V = active & (V > 0.0)

        q = np.zeros_like(mu_c)
        qp = np.zeros_like(mu_c)
        qpp = np.zeros_like(mu_c)
        np.divide(dmu, V, out=q, where=pos_V)
        np.divide(d2mu - dmu * q * dV, V, out=qp, where=pos_V)
        np.divide(
            d3mu - 3.0 * d2mu * q * dV + (dmu * q**2) * (2.0 * dV**2 - V * d2V),
            V,
            out=qpp,
            where=pos_V,
        )

        W_F_raw = w * dmu * q
        W_F = np.where(active, np.maximum(W_F_raw, eps), 0.0)
        W_N = np.where(active, W_F_raw - w * (y - mu_c) * qp, 0.0)
        dW_F = np.where(off_cap & (W_F > eps), w * (d2mu * q + dmu * qp), 0.0)
        dW_N = np.where(
            off_cap,
            w * (d2mu * q + 2.0 * dmu * qp - (y - mu_c) * qpp),
            0.0,
        )
        return W_F, W_N, dW_F, dW_N

    def fisher_score_weights(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        w: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(W_F, score)`` using tail-safe ``q = dmu / V`` for PIRLS updates."""
        eps = np.finfo(float).eps
        if self.link.name == self.canonical_link:
            dmu = self.link.dmu_deta(eta)
            W_F = np.where(active, np.maximum(w * dmu, eps), 0.0)
            score = np.where(active, w * (y - mu), 0.0)
            return W_F, score
        if self.name == "binomial" and self.link.name == "probit":
            q, wf_unit, _, _ = _probit_q_terms(eta)
            W_F = np.where(active, np.maximum(w * wf_unit, eps), 0.0)
            score = np.where(active, w * (y - mu) * q, 0.0)
            return W_F, score
        if self.name == "binomial" and self.link.name == "cloglog":
            u, q, t, _, _ = _cloglog_q_terms(eta)
            W_F = np.where(active, np.maximum(w * u * t, eps), 0.0)
            score = np.where(active, w * (y * q - u), 0.0)
            return W_F, score
        dmu = self.link.dmu_deta(eta)
        mu_c = self.clip_mu(mu)
        V = self.variance(mu_c)
        q = np.zeros_like(mu_c)
        np.divide(dmu, V, out=q, where=active & (V > 0.0))
        W_F = np.where(active, np.maximum(w * dmu * q, eps), 0.0)
        score = np.where(active, w * (y - mu_c) * q, 0.0)
        return W_F, score

    def fallback_const_eta(
        self,
        y: np.ndarray,
        w: np.ndarray,
        off: np.ndarray,
        active: np.ndarray,
        eta_init: np.ndarray,
    ) -> float:
        """Return a domain-safe constant intercept ``eta0`` when initial estimates fail."""
        eta0 = float(np.average((eta_init - off)[active], weights=w[active]))
        if not np.isfinite(self.deviance_from_eta(y, eta0 + off, w)):
            if (
                self.name == "gaussian"
                and self.link.name == "inverse"
                and float(np.mean(y[active])) < 0.0
            ):
                eta0 = float(np.min(-off[active])) - 1.0
            else:
                eta0 = float(np.max(-off[active])) + 1.0
        return eta0

    def fallback_init_coef(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        off: np.ndarray,
        active: np.ndarray,
        eta_init: np.ndarray,
    ) -> np.ndarray:
        """Compute domain-safe constant-intercept starting coefficients for PIRLS."""
        eta0 = self.fallback_const_eta(y, w, off, active, eta_init)
        if np.all(X[:, -1] == 1.0):
            coef = np.zeros(X.shape[1], dtype=float)
            coef[-1] = eta0
            return coef
        return np.linalg.lstsq(
            X[active], np.full(int(np.sum(active)), eta0), rcond=None
        )[0]

    def _null_intercept_irls(
        self, y: np.ndarray, w: np.ndarray, off: np.ndarray, active: np.ndarray
    ) -> float:
        """Fit a 1-parameter intercept GLM with offset via step-halved Fisher scoring."""
        mu_init = self.init_mu(y, w)
        eta_init = self.link.link(mu_init)
        eta0 = self.fallback_const_eta(y, w, off, active, eta_init)
        dev = self.deviance_from_eta(y, eta0 + off, w)
        for _ in range(100):
            eta = eta0 + off
            mu = self.link.link_inv(eta)
            W_F, score = self.fisher_score_weights(y, mu, eta, w, active)
            denom = float(np.sum(W_F[active]))
            if denom <= 0.0 or not np.isfinite(denom):
                break
            step_dir = float(np.sum(score[active])) / denom
            if not np.isfinite(step_dir):
                break
            accepted = False
            for h in range(26):
                trial = eta0 + (0.5**h) * step_dir
                trial_dev = self.deviance_from_eta(y, trial + off, w)
                if np.isfinite(trial_dev) and trial_dev <= dev:
                    delta = abs(trial - eta0)
                    eta0, dev = trial, trial_dev
                    accepted = True
                    break
            if not accepted or delta <= 1e-12 * max(1.0, abs(eta0)):
                break
        return dev

    def null_deviance(self, y, weights, offset, fit_intercept) -> float:
        y = self.validate_y(y, weights)
        w = np.asarray(weights, dtype=float)
        off = np.zeros_like(y) if offset is None else np.asarray(offset, dtype=float)
        off = np.broadcast_to(off, y.shape)
        if not fit_intercept:
            return self.deviance_from_eta(y, off, w)

        active = w > 0.0
        if not np.any(active):
            return 0.0
        total = float(np.sum(w[active]))

        if self.is_gaussian_identity:
            intercept = float(np.sum(w[active] * (y[active] - off[active]))) / total
            return self.deviance(y, intercept + off, w)

        # Without an offset, every exponential family's intercept-only MLE equals the weighted mean.
        if np.all(off[active] == 0.0):
            y_bar = float(np.sum(w[active] * y[active])) / total
            if self.name == "poisson" and y_bar <= 0.0:
                return 0.0
            if self.name == "binomial" and (y_bar <= 0.0 or y_bar >= 1.0):
                return 0.0
            if self.name == "gaussian" and self.link.name == "log" and y_bar <= 0.0:
                return float(np.sum(w[active] * y[active] ** 2))
            return self.deviance(y, np.full_like(y, y_bar), w)

        if self.name == "poisson" and self.link.name == "log":
            sum_wy = float(np.sum(w[active] * y[active]))
            if sum_wy <= 0.0:
                return 0.0
            off_act = off[active]
            off_max = float(np.max(off_act))
            log_denom = off_max + float(np.log(np.sum(w[active] * np.exp(off_act - off_max))))
            eta0 = float(np.log(sum_wy)) - log_denom
            return self.deviance_from_eta(y, eta0 + off, w)

        if self.name == "binomial":
            target = float(np.sum(w[active] * y[active]))
            if target <= 0.0 or target >= total:
                return 0.0

            def score(eta0: float) -> float:
                eta = eta0 + off
                mu = self.link.link_inv(eta)
                _, sc = self.fisher_score_weights(y, mu, eta, w, active)
                return float(np.sum(sc[active]))

            lo, hi = -1.0, 1.0
            for _ in range(100):
                if score(lo) >= 0.0 and score(hi) <= 0.0:
                    break
                lo *= 2.0
                hi *= 2.0
            else:
                raise RuntimeError("could not bracket the binomial null-model intercept")
            eta0 = brentq(score, lo, hi, xtol=1e-12)
            return self.deviance_from_eta(y, eta0 + off, w)

        if self.name == "poisson" and self.link.name in ("sqrt", "identity"):
            sum_wy = float(np.sum(w[active] * y[active]))
            if sum_wy <= 0.0:
                return 0.0

            def p_score(eta0: float) -> float:
                eta = eta0 + off
                mu = self.link.link_inv(eta)
                _, sc = self.fisher_score_weights(y, mu, eta, w, active)
                return float(np.sum(sc[active]))

            lo = float(np.max(-off[active])) + 1e-12
            if p_score(lo) <= 0.0:
                return self.deviance_from_eta(y, lo + off, w)
            hi = lo + 1.0
            for _ in range(100):
                if p_score(hi) <= 0.0:
                    break
                hi = lo + (hi - lo) * 2.0
            else:
                return self._null_intercept_irls(y, w, off, active)
            eta0 = brentq(p_score, lo, hi, xtol=1e-12)
            return self.deviance_from_eta(y, eta0 + off, w)

        return self._null_intercept_irls(y, w, off, active)

    def loglik(
        self, y, mu, weights, scale: float | None = None, trials=None
    ) -> float:
        y = np.asarray(y, dtype=float)
        w = np.asarray(weights, dtype=float)
        active = w > 0.0
        n_obs = int(np.sum(active))
        if self.name == "gaussian":
            tiny = np.finfo(float).tiny
            log_w = float(np.sum(np.log(w[active]))) if n_obs > 0 else 0.0
            if scale is not None:
                sumw = float(np.sum(w[active]))
                scale_val = max(float(scale), tiny)
                return float(
                    -0.5 * n_obs * (np.log(2.0 * np.pi * scale_val * sumw / max(n_obs, 1)) + 1.0)
                    - 1.0
                    + 0.5 * log_w
                )
            dev = self.deviance(y, mu, w)
            s2 = max(dev / max(n_obs, 1), tiny)
            return float(-0.5 * n_obs * (np.log(2.0 * np.pi * s2) + 1.0) + 0.5 * log_w)
        mu = self.clip_mu(mu)
        if self.name == "poisson":
            return float(np.sum(w * (xlogy(y, mu) - mu - gammaln(y + 1.0))))
        lchoose = _binomial_lchoose(y, w, trials=trials)
        terms = xlogy(y, mu) + xlogy(1.0 - y, 1.0 - mu)
        return float(np.sum(lchoose + w * terms))

    def ls_sat(self, y, weights, scale: float = 1.0, trials=None) -> float:
        """Saturated log-likelihood matching ``mgcv::fix.family.ls()$ls``."""
        y = np.asarray(y, dtype=float)
        w = np.asarray(weights, dtype=float)
        if self.name == "gaussian":
            active = w > 0.0
            n_obs = int(np.sum(active))
            scale_val = max(float(scale), np.finfo(float).tiny)
            log_w = float(np.sum(np.log(w[active]))) if n_obs > 0 else 0.0
            return float(-0.5 * n_obs * np.log(2.0 * np.pi * scale_val) + 0.5 * log_w)
        if self.name == "poisson":
            return float(np.sum(w * (xlogy(y, y) - y - gammaln(y + 1.0))))
        lchoose = _binomial_lchoose(y, w, trials=trials)
        return float(np.sum(lchoose + w * (xlogy(y, y) + xlogy(1.0 - y, 1.0 - y))))

    def clip_mu(self, mu) -> np.ndarray:
        if self.name == "gaussian":
            return np.asarray(mu, dtype=float)
        if self.name == "poisson":
            return np.maximum(np.asarray(mu, dtype=float), np.finfo(float).tiny)
        return np.clip(mu, 1e-12, 1.0 - 1e-12)


def resolve_family(family: str = "gaussian", link: str | None = None) -> Family:
    supported = SUPPORTED_LINKS.get(family)
    if supported is None:
        raise ValueError(
            f"family {family!r} is not implemented yet; "
            "only 'gaussian', 'binomial', and 'poisson' are supported"
        )
    canonical = supported[0]
    link = canonical if link is None else link
    if link not in supported:
        raise ValueError(
            f"link {link!r} is not implemented for family {family!r}; "
            f"supported links are {', '.join(repr(x) for x in supported)}"
        )
    return Family(family, Link(link), family in ("binomial", "poisson"), 1.0, canonical)
