# Shared paid-query benchmark primitives

This module supplies six/eight-beam baselines for the next research stage. It reads no dataset files and performs no automatic experiment. Its verification uses synthetic data only. It has not accessed the locked stage2 evaluation records.

The implementation is in primitives.py. FROZEN_GRID.json records the requested candidate families and parameter grids before any stage2 benchmark fitting or performance run by this agent. SELF_CHECK.json records the synthetic checks.

## Model interface

A custom model, including the proposed mixture model, needs these attributes:

- n_beams: 6 or 8.
- relative: whether conditional means are centered relative powers.
- anchor: the first measured beam.
- rank: a permutation of beam indices used by the fixed-rank baseline.
- conditional(mask, observed): returns a conditional mean of shape (N,B) and covariance of shape (B,B) or (N,B,B).

The observed matrix has shape (N,B). Acquired entries are finite powers; unacquired entries are NaN. Each call contains rows sharing the same nonempty integer mask. The model receives neither date nor cell identity. A relative model must condition on paid contrasts and preserve the differences between acquired powers. Its returned covariance can vary by row, as with posterior mixture weights.

GaussianPowerModel accepts mean, covariance, relative, rank, and optional anchor/shrinkage directly. It can therefore load saved parameters without refitting. Alternatively, fit_gaussian(training_data, relative=True, shrinkage=0.1) fits the supplied training vectors and sets the anchor to their highest mean-power beam.

Both Gaussian arms use

\[
\widehat\Sigma_\lambda=(1-\lambda)\widehat\Sigma+
\lambda\frac{\operatorname{tr}(\widehat\Sigma)}{d}\Pi,
\]

where absolute powers use \(d=B,\Pi=I\), and centered relative powers use \(d=B-1,\Pi=I-\mathbf1\mathbf1^\top/B\). A fixed 1e-10 dB-squared target-variance floor handles a degenerate synthetic covariance. Each arm may independently select lambda from 0.01, 0.1, 0.3 using validation. The comparison does not isolate invariance as the only cause of a performance difference.

## Data and paths

Functions accept either a complete numeric array of shape (N,6) or (N,8), or a dictionary such as:

~~~python
data = {
    "powers": power_array,
    "date": date_array,
    "cell": cell_array,
}
~~~

Optional date, cell, cell_id, measurement_id and row_id arrays are copied into evaluation metadata. They are not policy inputs. Raw beam identifiers must already have a fixed mapping to the supplied columns.

generate_paths(data, model, acquisition="ucb", beta=1.0, acquisition_delta=0.0) creates a full paid path. Every prefix is a valid causal acquisition path. The function has no stopping-multiplier parameter.

Supported acquisitions:

- ucb: choose the largest conditional mean improvement plus beta times its standard deviation. The predeclared beta is 1.
- ei: choose the largest Gaussian expected improvement over the best measured power.
- ei_delta: choose the largest expected positive excess over best measured power plus acquisition_delta. Generate this path separately for each declared tolerance.
- fixedrank: query remaining beams in descending training mean-power order.

Ties use the smallest beam index, except that fixedrank follows its specified rank. The first probe is paid. No current full-vector mean or unmeasured power is supplied to a decision rule.

The returned PathTrace has:

| Field | Shape | Meaning |
|---|---|---|
| query_order | N by B | Complete causal query order |
| prefix_choice | N by B | Strongest acquired beam at each prefix |
| prefix_masks | N by B | Acquired-beam mask at each prefix |
| prefix_excess_mean | N by B by B | Omitted-beam mean advantage over acquired maximum |
| prefix_excess_sd | N by B by B | Corresponding modeled standard deviation |
| prefix_regret | N by B | Recorded regret, calculated after path generation for evaluation |
| metadata | dictionary | Optional date/cell identifiers |

Acquired beams have excess mean negative infinity and standard deviation zero in the stopping tensors. The complete-vector oracle is used to calculate regret only after all acquisition decisions have been constructed. It never enters the policy.

## Stopping and evaluation

evaluate_paths(trace, delta=3.0, q_stop=1.0) selects the first prefix satisfying

\[
\max_{b\notin M}
\{\mu_b(M)+q_{\mathrm{stop}}\sigma_b(M)\}\le\delta.
\]

The function returns chosen, cost, query_order, queried_mask, regret_db, n_beams, delta, q_stop and metadata. Entries after the paid stopping prefix are replaced by -1 in query_order. A positive-infinite stopping multiplier explicitly selects the full-scan fallback and avoids infinity-times-zero numerical ambiguity.

metric_values(result, delta=...) returns mean queries, query fraction, savings against a full scan, violation rate/count, mean/95th-percentile/maximum regret, and power-equivalent top-one agreement. If delta is omitted, it uses the result's recorded delta, or 3 dB for a static result. The legacy metric_values(data, result, delta=...) call is also accepted.

The violation threshold is regret > delta + 1e-7 dB. This tolerance handles decimal-power floating-point representations; it is not a relaxed physical tolerance.

grid_metrics(trace, deltas=..., q_grid=...) evaluates previously generated prefixes. The predeclared grids are delta in 1,3,6 dB; alpha in 0.01,0.05,0.1; and 81 equally spaced q values from 0 to 4 plus 6,10,infinity. No acquisition path changes when q_stop changes. When using ei_delta, generate and label the path for the intended acquisition_delta and normally evaluate its matching tolerance.

select_validation(rows, alpha=...) accepts candidates for one tolerance. Among candidates meeting the empirical alpha criterion, it selects minimum mean queries, then minimum violation rate, mean regret and declared parameter order. It requires an explicit full-scan fallback. When combining model, shrinkage and acquisition candidates, the caller must assign the overall parameter order before inspecting outcomes.

Use the same validation search allowance for competing model families. The module cannot establish that data supplied by its caller are training, validation or locked evaluation data. The experiment runner owns that boundary.

## Static alternatives

replay_static(data, subset) measures every member of a fixed nonempty subset and returns its measured maximum.

train_optimal_subsets(training_data, delta) returns two objects: best_by_size, mapping each subset size to a tuple of beams, and a list of all candidate training metrics. It enumerates all 63 or 255 nonempty subsets. At each size, it selects the lowest training violation fraction, then mean regret, then lexicographic subset. Select the deployed size on validation.

Also evaluate prefixes of the training mean-power rank at every size. These use the same static replay. Neither static family receives a free initial beam.

## Minimal use

~~~python
from benchmark import fit_gaussian, generate_paths, evaluate_paths, metric_values

model = fit_gaussian(training, relative=True, shrinkage=0.1)
paths = generate_paths(validation, model, acquisition="ucb", beta=1.0)
result = evaluate_paths(paths, delta=3.0, q_stop=1.5)
metrics = metric_values(result)
~~~

The example is an API illustration, not a newly selected configuration. Inputs are supplied by the experiment runner. For a custom mixture model, substitute its object for model; the same path and evaluation functions accept its row-specific covariance.

## Verification and interpretation

selfcheck.py checks six and eight beams, both Gaussian variants and all four acquisition rules. It verifies hidden-value rejection, exact complete posterior recovery, paid prefixes, full-scan regret, relative common-offset invariance and compatibility between shared and per-row covariance. A noninterference check changes powers of unqueried beams and verifies that the next query, chosen from the unchanged observed prefix, does not change. All fixtures are synthetic and use seed 20261127.

The Gaussian UCB/EI baselines are adaptations to this recorded-power benchmark. They do not reproduce the physical signal model, codebook, pilot budget or reported numerical results of [Xu, Zhang and Dai, Near-Optimal Near-Field Beam Training: From Searching to Inference, TWC 2025](https://doi.org/10.1109/TWC.2025.3571488). Gaussian posterior updates and these acquisition criteria are established prior methods.

The bounds in this module are model-based stopping scores. They are not conformal intervals or verified coverage guarantees. Revealed measurement counts are logical acquisition costs; translating them to physical radio overhead requires a separate acquisition model or experiment.
