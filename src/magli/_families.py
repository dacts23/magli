"""Shared response-family and link functions for Gaussian, binomial, and Poisson GAMs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammaln, logit, xlogy


@dataclass(frozen=True)
class Link:
    name: str

    def link(self, mu):
        if self.name == "identity":
            return np.asarray(mu, dtype=float)
        if self.name == "log":
            return np.log(np.asarray(mu, dtype=float))
        return logit(mu)

    def link_inv(self, eta):
        if self.name == "identity":
            return np.asarray(eta, dtype=float)
        if self.name == "log":
            return np.exp(np.clip(eta, -700.0, 700.0))
        return expit(eta)

    def dmu_deta(self, eta):
        if self.name == "identity":
            return np.ones_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        tail = expit(-np.abs(eta))
        return tail * (1.0 - tail)

    def d2mu_deta2(self, eta):
        if self.name == "identity":
            return np.zeros_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        return self.dmu_deta(eta) * (1.0 - 2.0 * expit(eta))

    def d3mu_deta3(self, eta):
        if self.name == "identity":
            return np.zeros_like(eta, dtype=float)
        if self.name == "log":
            return self.link_inv(eta)
        first = self.dmu_deta(eta)
        return first * (1.0 - 6.0 * first)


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

    def validate_y(self, y, weights) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            if self.name == "binomial" and y.ndim == 2 and y.shape[1] == 2:
                raise ValueError(
                    "two-column binomial responses are not supported yet; "
                    "supply y in [0, 1] with prior weights"
                )
            raise ValueError("y must be a one-dimensional array")
        if self.name == "binomial" and (
            np.any(~np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0))
        ):
            raise ValueError("binomial y values must be between 0 and 1")
        if self.name == "poisson" and (np.any(~np.isfinite(y)) or np.any(y < 0.0)):
            raise ValueError("poisson y values must be finite and non-negative")
        return y

    def init_mu(self, y, weights) -> np.ndarray:
        y = self.validate_y(y, weights)
        if self.is_gaussian_identity:
            return y.copy()
        if self.name == "poisson":
            return y + 0.1
        w = np.asarray(weights, dtype=float)
        return (w * y + 0.5) / (w + 1.0)

    def variance(self, mu):
        if self.is_gaussian_identity:
            return np.ones_like(mu, dtype=float)
        if self.name == "poisson":
            return np.asarray(mu, dtype=float)
        return mu * (1.0 - mu)

    def dvar_dmu(self, mu):
        if self.is_gaussian_identity:
            return np.zeros_like(mu, dtype=float)
        if self.name == "poisson":
            return np.ones_like(mu, dtype=float)
        return 1.0 - 2.0 * mu

    def deviance_resids(self, y, mu, weights):
        y = np.asarray(y, dtype=float)
        w = np.asarray(weights, dtype=float)
        if self.is_gaussian_identity:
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
        if self.name == "binomial" and self.link.name == "logit":
            abs_eta = np.abs(eta)
            # Overflow-free exact logit deviance avoids clipping plateaus past |eta| ~ 27.6.
            log1p_term = np.log1p(np.exp(-abs_eta))
            unit = (
                xlogy(y, y)
                + xlogy(1.0 - y, 1.0 - y)
                + np.where(eta >= 0.0, log1p_term + (1.0 - y) * eta, log1p_term - y * eta)
            )
            return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
        if self.name == "poisson" and self.link.name == "log":
            active = w > 0.0
            if np.any(eta[active] > 700.0):
                return float("inf")
            eta_safe = np.where(active, eta, 0.0)
            unit = xlogy(y, y) - y * eta_safe - (y - np.exp(eta_safe))
            return float(np.sum(np.maximum(2.0 * w * unit, 0.0)))
        mu = self.clip_mu(self.link.link_inv(np.clip(eta, -50.0, 50.0)))
        return self.deviance(y, mu, w)

    def deviance(self, y, mu, weights) -> float:
        return float(np.sum(self.deviance_resids(y, mu, weights)))

    def null_deviance(self, y, weights, offset, fit_intercept) -> float:
        y = self.validate_y(y, weights)
        w = np.asarray(weights, dtype=float)
        off = np.zeros_like(y) if offset is None else np.asarray(offset, dtype=float)
        off = np.broadcast_to(off, y.shape)
        if not fit_intercept:
            return self.deviance(y, self.link.link_inv(off), w)

        if self.is_gaussian_identity:
            total = np.sum(w)
            intercept = 0.0 if total == 0.0 else np.sum(w * (y - off)) / total
            return self.deviance(y, intercept + off, w)

        if self.name == "poisson":
            active = w > 0.0
            sum_wy = float(np.sum(w[active] * y[active]))
            if not np.any(active) or sum_wy <= 0.0:
                return 0.0
            off_act = off[active]
            off_max = float(np.max(off_act))
            log_denom = off_max + float(np.log(np.sum(w[active] * np.exp(off_act - off_max))))
            eta0 = float(np.log(sum_wy)) - log_denom
            return self.deviance_from_eta(y, eta0 + off, w)

        target = float(np.sum(w * y))
        total = float(np.sum(w))
        if target <= 0.0 or target >= total:
            return 0.0

        def score(eta0):
            return target - np.sum(w * expit(eta0 + off))

        lo, hi = -1.0, 1.0
        for _ in range(100):
            if score(lo) >= 0.0 and score(hi) <= 0.0:
                break
            lo *= 2.0
            hi *= 2.0
        else:
            raise RuntimeError("could not bracket the binomial null-model intercept")
        eta0 = brentq(score, lo, hi, xtol=1e-12)
        return self.deviance(y, expit(eta0 + off), w)

    def loglik(self, y, mu, weights) -> float:
        y = np.asarray(y, dtype=float)
        w = np.asarray(weights, dtype=float)
        if self.is_gaussian_identity:
            return float(-0.5 * np.sum(w * (np.log(2.0 * np.pi) + (y - mu) ** 2)))
        mu = self.clip_mu(mu)
        if self.name == "poisson":
            return float(np.sum(w * (xlogy(y, mu) - mu - gammaln(y + 1.0))))
        terms = xlogy(y, mu) + xlogy(1.0 - y, 1.0 - mu)
        return float(np.sum(w * terms))

    def ls_sat(self, y, weights) -> float:
        """Saturated log-likelihood matching ``mgcv::fix.family.ls()$ls``."""
        if self.name == "poisson":
            y = np.asarray(y, dtype=float)
            w = np.asarray(weights, dtype=float)
            return float(np.sum(w * (xlogy(y, y) - y - gammaln(y + 1.0))))
        return 0.0

    def clip_mu(self, mu) -> np.ndarray:
        if self.is_gaussian_identity:
            return np.asarray(mu, dtype=float)
        if self.name == "poisson":
            return np.maximum(np.asarray(mu, dtype=float), np.finfo(float).tiny)
        return np.clip(mu, 1e-12, 1.0 - 1e-12)


def resolve_family(family: str = "gaussian", link: str | None = None) -> Family:
    canonical = {"gaussian": "identity", "binomial": "logit", "poisson": "log"}.get(family)
    if canonical is None:
        raise ValueError(
            f"family {family!r} is not implemented yet; "
            "only 'gaussian', 'binomial', and 'poisson' are supported"
        )
    link = canonical if link is None else link
    if link != canonical:
        raise ValueError(
            f"link {link!r} is not implemented for family {family!r}; "
            f"only {canonical!r} is supported"
        )
    return Family(family, Link(link), family in ("binomial", "poisson"), 1.0, canonical)
