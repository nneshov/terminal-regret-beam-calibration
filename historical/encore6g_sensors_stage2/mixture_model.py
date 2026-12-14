"""Contrast-only Gaussian mixture with exact conditional component updating.

The mixture is a comparator/candidate, not claimed as novel in itself. Online
conditioning accesses only paid contrasts. Full-vector centering occurs only
in fitting the training prior in a fixed zero-sum subspace.
"""
import numpy as np
from scipy.linalg import helmert
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


class RelativeMixture:
    relative = True

    def __init__(self, weights, means, covariances, rank, fit_info=None):
        self.weights = np.asarray(weights)
        self.means = np.asarray(means)
        self.covariances = np.asarray(covariances)
        self.rank = np.asarray(rank, dtype=int)
        self.anchor = int(self.rank[0])
        self.n_beams = self.means.shape[1]
        self.n_components = len(self.weights)
        self.cache = {}
        self.fit_info = fit_info or {}

    def _parameters(self, mask):
        if mask in self.cache:
            return self.cache[mask]
        b = self.n_beams
        selected = np.array([i for i in range(b) if mask & (1 << i)])
        hidden = np.array([i for i in range(b) if not mask & (1 << i)])
        if not len(selected):
            raise ValueError("At least one paid beam is required")
        anchor = self.anchor if self.anchor in selected else int(selected[0])
        other = selected[selected != anchor]
        h = np.zeros((len(other), b))
        if len(other):
            h[np.arange(len(other)), other] = 1
            h[:, anchor] = -1
        gains, inverses, logdets, conditional_covariances = [], [], [], []
        for cov in self.covariances:
            if len(h):
                gram = h @ cov @ h.T
                inverse = np.linalg.inv(gram)
                sign, logdet = np.linalg.slogdet(gram)
                if sign <= 0:
                    raise ValueError("Nonpositive conditional observation covariance")
                gain = cov @ h.T @ inverse
                post = cov - gain @ h @ cov
            else:
                inverse, logdet = np.empty((0, 0)), 0.
                gain, post = np.empty((b, 0)), cov.copy()
            gains.append(gain); inverses.append(inverse); logdets.append(logdet)
            conditional_covariances.append((post + post.T) / 2)
        params = (selected, hidden, anchor, other, h, np.asarray(gains), np.asarray(inverses),
                  np.asarray(logdets), np.asarray(conditional_covariances))
        self.cache[mask] = params
        return params

    def component_posterior(self, mask, observed):
        x = np.asarray(observed, dtype=float)
        selected, hidden, anchor, other, h, gains, inverses, logdet, cov = self._parameters(mask)
        if x.ndim != 2 or x.shape[1] != self.n_beams:
            raise ValueError("Expected a batch of masked power vectors")
        if not np.isfinite(x[:, selected]).all() or (len(hidden) and not np.isnan(x[:, hidden]).all()):
            raise ValueError("Only paid finite observations may be exposed")
        y = x[:, other] - x[:, anchor, None]
        residual = y[:, None, :] - (self.means @ h.T)[None, :, :]
        component_mean = self.means[None, :, :] + np.einsum("nkd,kbd->nkb", residual, gains)
        quadratic = np.einsum("nkd,kde,nke->nk", residual, inverses, residual)
        log_weight = np.log(self.weights)[None, :] - .5 * (quadratic + logdet[None, :] + len(other) * np.log(2 * np.pi))
        posterior_weights = np.exp(log_weight - logsumexp(log_weight, axis=1, keepdims=True))
        return posterior_weights, component_mean, cov

    def conditional(self, mask, observed):
        w, component_mean, cov = self.component_posterior(mask, observed)
        mean = np.einsum("nk,nkb->nb", w, component_mean)
        offset = component_mean - mean[:, None, :]
        total_cov = np.einsum("nk,kbc->nbc", w, cov) + np.einsum("nk,nkb,nkc->nbc", w, offset, offset)
        return mean, total_cov


def fit_mixture(powers, components=4, reg_covar=.25, seed=20261127):
    p = np.asarray(powers, dtype=float)
    b = p.shape[1]
    basis = helmert(b, full=False).T
    coordinates = p @ basis
    gmm = GaussianMixture(n_components=components, covariance_type="full", reg_covar=reg_covar,
                          n_init=1, max_iter=200, random_state=seed, init_params="kmeans")
    gmm.fit(coordinates)
    means = gmm.means_ @ basis.T
    covariances = np.einsum("bd,kde,ce->kbc", basis, gmm.covariances_, basis)
    rank = np.argsort(-p.mean(axis=0), kind="stable")
    return RelativeMixture(gmm.weights_, means, covariances, rank,
                           fit_info={"converged": bool(gmm.converged_), "iterations": int(gmm.n_iter_),
                                     "training_lower_bound": float(gmm.lower_bound_), "components": components,
                                     "reg_covar": reg_covar, "seed": seed})
