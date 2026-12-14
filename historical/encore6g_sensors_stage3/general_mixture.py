"""Arbitrary-beam contrast GMM with bounded conditional-parameter caching.

The fit and mixture-conditioning formulas are the stage2 formulas copied into
this independent module. Covariance includes within-component and between-
component uncertainty. No dataset paths are read by this module.
"""
from collections import OrderedDict

import numpy as np
from scipy.linalg import helmert
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


class RelativeMixture:
    relative = True

    def __init__(self, weights, means, covariances, rank, fit_info=None,
                 max_cache_entries=256):
        self.weights = np.asarray(weights, dtype=float).copy()
        self.means = np.asarray(means, dtype=float).copy()
        self.covariances = np.asarray(covariances, dtype=float).copy()
        self.rank = np.asarray(rank, dtype=int).copy()
        self.n_components, self.n_beams = self.means.shape
        b, k = self.n_beams, self.n_components
        if b < 2 or self.covariances.shape != (k, b, b) or self.weights.shape != (k,):
            raise ValueError("Incompatible mixture dimensions.")
        if (not np.isfinite(self.weights).all() or np.any(self.weights <= 0)
                or not np.isclose(self.weights.sum(), 1.)
                or not np.isfinite(self.means).all()
                or not np.isfinite(self.covariances).all()):
            raise ValueError("Invalid mixture parameters.")
        if sorted(self.rank.tolist()) != list(range(b)) or max_cache_entries < 0:
            raise ValueError("Invalid rank or cache size.")
        self.anchor = int(self.rank[0])
        self.max_cache_entries = int(max_cache_entries)
        self.cache = OrderedDict()
        self.fit_info = fit_info or {}

    def _parameters(self, mask):
        mask = int(mask)
        if mask in self.cache:
            self.cache.move_to_end(mask)
            return self.cache[mask]
        b = self.n_beams
        if mask <= 0 or mask >= 1 << b:
            raise ValueError("Mask must be nonempty and contain only available beams.")
        selected = np.asarray([i for i in range(b) if mask & (1 << i)], dtype=int)
        hidden = np.asarray([i for i in range(b) if not mask & (1 << i)], dtype=int)
        anchor = self.anchor if self.anchor in selected else int(selected[0])
        other = selected[selected != anchor]
        h = np.zeros((len(other), b))
        if len(h):
            h[np.arange(len(other)), other] = 1.
            h[:, anchor] = -1.
        gains, inverses, logdets, conditional_covariances = [], [], [], []
        for covariance in self.covariances:
            if len(h):
                gram = h @ covariance @ h.T
                inverse = np.linalg.inv(gram)
                sign, logdet = np.linalg.slogdet(gram)
                if sign <= 0:
                    raise ValueError("Nonpositive observation covariance.")
                gain = covariance @ h.T @ inverse
                posterior = covariance - gain @ h @ covariance
            else:
                inverse, logdet = np.empty((0, 0)), 0.
                gain, posterior = np.empty((b, 0)), covariance.copy()
            gains.append(gain)
            inverses.append(inverse)
            logdets.append(logdet)
            conditional_covariances.append((posterior + posterior.T) / 2.)
        params = (selected, hidden, anchor, other, h, np.asarray(gains),
                  np.asarray(inverses), np.asarray(logdets), np.asarray(conditional_covariances))
        if self.max_cache_entries:
            self.cache[mask] = params
            while len(self.cache) > self.max_cache_entries:
                self.cache.popitem(last=False)
        return params

    def component_posterior(self, mask, observed):
        x = np.asarray(observed, dtype=float)
        selected, hidden, anchor, other, h, gains, inverses, logdet, covariance = self._parameters(mask)
        if x.ndim != 2 or x.shape[1] != self.n_beams:
            raise ValueError("Expected observed powers with shape (N,B).")
        if not np.isfinite(x[:, selected]).all() or (len(hidden) and not np.isnan(x[:, hidden]).all()):
            raise ValueError("Only acquired finite powers may be exposed.")
        contrasts = x[:, other] - x[:, anchor, None]
        residual = contrasts[:, None, :] - (self.means @ h.T)[None, :, :]
        component_mean = self.means[None, :, :] + np.einsum("nkd,kbd->nkb", residual, gains)
        quadratic = np.einsum("nkd,kde,nke->nk", residual, inverses, residual)
        log_weight = np.log(self.weights)[None, :] - .5 * (
            quadratic + logdet[None, :] + len(other) * np.log(2 * np.pi))
        posterior_weights = np.exp(log_weight - logsumexp(log_weight, axis=1, keepdims=True))
        return posterior_weights, component_mean, covariance

    def conditional(self, mask, observed):
        weights, component_mean, covariance = self.component_posterior(mask, observed)
        mean = np.einsum("nk,nkb->nb", weights, component_mean)
        offset = component_mean - mean[:, None, :]
        total_covariance = (np.einsum("nk,kbc->nbc", weights, covariance)
                            + np.einsum("nk,nkb,nkc->nbc", weights, offset, offset))
        return mean, total_covariance


def fit_mixture(powers, components=4, reg_covar=.25, seed=20261127,
                max_cache_entries=256):
    p = np.asarray(powers, dtype=float)
    if p.ndim != 2 or len(p) < components or p.shape[1] < 2 or not np.isfinite(p).all():
        raise ValueError("Expected enough finite complete training vectors with B>=2.")
    if not isinstance(components, (int, np.integer)) or components < 1 or reg_covar <= 0:
        raise ValueError("Positive component count and covariance regularization required.")
    b = p.shape[1]
    basis = helmert(b, full=False).T
    coordinates = p @ basis
    model = GaussianMixture(n_components=components, covariance_type="full", reg_covar=reg_covar,
                            n_init=1, max_iter=200, random_state=seed, init_params="kmeans")
    model.fit(coordinates)
    means = model.means_ @ basis.T
    covariances = np.einsum("bd,kde,ce->kbc", basis, model.covariances_, basis)
    rank = np.argsort(-p.mean(axis=0), kind="stable")
    return RelativeMixture(model.weights_, means, covariances, rank,
                           fit_info={"converged": bool(model.converged_), "iterations": int(model.n_iter_),
                                     "training_lower_bound": float(model.lower_bound_), "components": components,
                                     "reg_covar": reg_covar, "seed": seed},
                           max_cache_entries=max_cache_entries)
