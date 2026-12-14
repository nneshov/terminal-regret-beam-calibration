"""Independent synthetic checks of mixture conditioning and relative moments."""
from pathlib import Path
import hashlib
import json
import sys
sys.dont_write_bytecode = True
STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE))

import numpy as np
from scipy.integrate import quad
from scipy.linalg import helmert
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from mixture_model import RelativeMixture
from benchmark.primitives import GaussianPowerModel, _conditional_excess, generate_paths, exact_mixture_ei
from learned_baseline import MaskedBoostingModel


class PaidFeatureRegressor:
    """Synthetic regressor that checks its hidden target coordinate is masked."""
    def __init__(self, beam):
        self.beam = beam
    def predict(self, features):
        assert np.isnan(features[:, self.beam]).all()
        return .25 * np.nansum(features, axis=1) + self.beam


def main():
    rng = np.random.default_rng(20261127)
    reports = []
    for b in (6, 8):
        basis = helmert(b, full=False).T
        weights = np.array([.3, .7])
        latent_means = rng.normal(0, 3, (2, b - 1))
        means = latent_means @ basis.T
        a = rng.normal(size=(2, b - 1, b - 1))
        latent_cov = np.einsum("kij,klj->kil", a, a) + .25 * np.eye(b - 1)
        covs = np.einsum("bi,kij,cj->kbc", basis, latent_cov, basis)
        model = RelativeMixture(weights, means, covs, np.arange(b))
        power = -85 + rng.normal(0, 5, (12, b))
        single = RelativeMixture([1.], means[:1], covs[:1], np.arange(b))
        gaussian = GaussianPowerModel(means[0], covs[0], True, np.arange(b))
        max_mean_error = max_cov_error = max_weight_error = max_ei_error = 0.
        ei_integrals = 0
        for k in range(1, b + 1):
            mask = (1 << k) - 1
            observed = np.full_like(power, np.nan)
            observed[:, :k] = power[:, :k]
            w, component_mean, conditional_cov = model.component_posterior(mask, observed)
            h = np.zeros((k - 1, b))
            if k > 1:
                h[np.arange(k - 1), np.arange(1, k)] = 1
                h[:, 0] = -1
            y = power[:, 1:k] - power[:, 0, None]
            independent_means, independent_cov, log_likelihood = [], [], []
            for j in range(2):
                if k > 1:
                    gram = h @ covs[j] @ h.T
                    gain = np.linalg.solve(gram, h @ covs[j]).T
                    m = means[j] + (y - h @ means[j]) @ gain.T
                    c = covs[j] - gain @ h @ covs[j]
                    ll = multivariate_normal.logpdf(y, mean=h @ means[j], cov=gram)
                else:
                    m = np.broadcast_to(means[j], (len(power), b))
                    c = covs[j]
                    ll = np.zeros(len(power))
                independent_means.append(m)
                independent_cov.append(c)
                log_likelihood.append(ll + np.log(weights[j]))
            independent_means = np.stack(independent_means, axis=1)
            independent_cov = np.array(independent_cov)
            logits = np.array(log_likelihood).T
            reference_w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            assert np.allclose(w, reference_w, atol=1e-10)
            assert np.allclose(component_mean, independent_means, atol=1e-10)
            assert np.allclose(conditional_cov, independent_cov, atol=1e-10)
            mean, cov = model.conditional(mask, observed)
            # Independent second-moment formula for the total covariance.
            ref_mean = np.sum(reference_w[:, :, None] * independent_means, axis=1)
            second = np.einsum("nk,kbc->nbc", reference_w, independent_cov)
            second += np.einsum("nk,nkb,nkc->nbc", reference_w, independent_means, independent_means)
            ref_cov = second - np.einsum("nb,nc->nbc", ref_mean, ref_mean)
            max_mean_error = max(max_mean_error, float(np.max(np.abs(mean - ref_mean))))
            max_cov_error = max(max_cov_error, float(np.max(np.abs(cov - ref_cov))))
            max_weight_error = max(max_weight_error, float(np.max(np.abs(w - reference_w))))
            assert np.allclose(mean, ref_mean, atol=1e-10)
            assert np.allclose(cov, ref_cov, atol=1e-10)
            assert np.allclose(mean[:, :k] - mean[:, 0, None],
                               power[:, :k] - power[:, 0, None], atol=1e-9)
            gm, gc = gaussian.conditional(mask, observed)
            sm, sc = single.conditional(mask, observed)
            assert np.allclose(gm, sm, atol=1e-10)
            assert np.allclose(sc, gc[None, :, :], atol=1e-10)
            shifted = observed + rng.normal(0, 30, (len(power), 1))
            shifted_w, shifted_cm, shifted_cc = model.component_posterior(mask, shifted)
            assert np.allclose(w, shifted_w, atol=1e-10)
            assert np.allclose(component_mean, shifted_cm, atol=1e-10)
            if k < b:
                best, hidden, excess, sd = _conditional_excess(model, mask, observed)
                rows = np.arange(len(power))
                component_gain = component_mean[:, :, hidden] - component_mean[rows, :, best][:, :, None]
                component_var = np.empty((len(power), 2, len(hidden)))
                for i in range(len(power)):
                    for j in range(2):
                        c = conditional_cov[j]
                        component_var[i, j] = c[hidden, hidden] + c[best[i], best[i]] - 2 * c[best[i], hidden]
                reference_gain = np.einsum("nk,nkh->nh", w, component_gain)
                reference_var = np.einsum("nk,nkh->nh", w, component_var + component_gain ** 2) - reference_gain ** 2
                assert np.allclose(excess, reference_gain, atol=1e-10)
                assert np.allclose(sd ** 2, np.maximum(reference_var, 0), atol=1e-10)
                if k in (1, b // 2, b - 1):
                    # Independent numerical integration of positive Gaussian
                    # excess, then component mixing. No moment-matching here.
                    for threshold in (0., 3., 6.):
                        analytic_ei = exact_mixture_ei(model, mask, observed, threshold)
                        for i in range(3):
                            for hindex in range(len(hidden)):
                                numerical = 0.
                                for j in range(2):
                                    location = float(component_gain[i, j, hindex] - threshold)
                                    scale = float(np.sqrt(max(component_var[i, j, hindex], 0.)))
                                    if scale == 0:
                                        value = max(location, 0.)
                                    else:
                                        cut = -location / scale
                                        points = [cut] if -12 < cut < 12 else None
                                        value = quad(
                                            lambda z: max(location + scale * z, 0.) *
                                            np.exp(-.5 * z*z) / np.sqrt(2*np.pi),
                                            -12., 12., points=points, epsabs=1e-11)[0]
                                    numerical += w[i, j] * value
                                    ei_integrals += 1
                                max_ei_error = max(max_ei_error, abs(analytic_ei[i, hindex] - numerical))
                                assert np.isclose(analytic_ei[i, hindex], numerical, atol=1e-8, rtol=1e-9)
                try:
                    model.conditional(mask, power)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Mixture accepted unmasked hidden powers.")
        # End-to-end paths preserve all these observation restrictions.
        paths = generate_paths(power, model, "ucb")
        shifted_paths = generate_paths(power + 17.25, model, "ucb")
        assert np.array_equal(paths.query_order, shifted_paths.query_order)
        for acquisition in ("mixture_ei", "mixture_ei_delta"):
            exact_paths = generate_paths(power, model, acquisition, acquisition_delta=3.)
            shifted_exact = generate_paths(power + 17.25, model, acquisition, acquisition_delta=3.)
            assert np.array_equal(exact_paths.query_order, shifted_exact.query_order)
        regressors = [None] + [PaidFeatureRegressor(j) for j in range(1, b)]
        booster = MaskedBoostingModel(regressors, np.array([0.] + [1.] * (b - 1)),
                                     np.arange(b), 0)
        booster_paths = generate_paths(power, booster, "ucb")
        assert np.all(np.sort(booster_paths.query_order, axis=1) == np.arange(b))
        reports.append(dict(
            n_beams=b, component_likelihood_matches_scipy=True,
            conditional_components_match_independent_solve=True,
            total_covariance_matches_second_moment_formula=True,
            omitted_minus_measured_best_variance_correct=True,
            one_component_equals_same_parameter_gaussian=True,
            acquired_contrasts_recovered=True, hidden_values_rejected=True,
            common_offset_invariant=True, masked_booster_integration=True,
            exact_component_ei_matches_independent_quadrature=True,
            exact_ei_and_ei_delta_paths_shift_invariant=True,
            scalar_ei_quadrature_checks=ei_integrals, maximum_ei_error=max_ei_error,
            maximum_mean_error=max_mean_error, maximum_covariance_error=max_cov_error,
            maximum_weight_error=max_weight_error))
    report = dict(status="passed", synthetic_only=True, models_fitted=False,
                  research_data_read=False, reports=reports,
                  source_hashes={name: hashlib.sha256((STAGE / name).read_bytes()).hexdigest()
                                 for name in ("mixture_model.py", "learned_baseline.py", "benchmark/primitives.py")})
    destination = Path(__file__).resolve().parent / "CONDITIONAL_AUDIT.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
