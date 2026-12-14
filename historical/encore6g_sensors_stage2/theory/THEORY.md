# Critical-score calibration for a fixed adaptive beam-query path

Date: 27 November 2026.

This note gives the mathematical statement implemented by the current calibration module, its relation to binary conformal risk control, and the limits of the comparison with simultaneous path-residual calibration. It does not assert exchangeability of the recorded drive-test snapshots or claim a new general conformal principle.

## Setup and assumptions

An eligible record contains finite beam powers \(P=(P_1,\ldots,P_B)\), in dBm, with \(B=6\) or \(B=8\). The mathematics applies to any finite \(B\ge2\).

A fixed acquisition policy produces nested sets

\[
M_1\subset M_2\subset\cdots\subset M_B=\{1,\ldots,B\},
\qquad |M_k|=k.
\]

The next queried beam may depend on previously acquired powers. It must not depend on the stopping multiplier \(q\), or on unobserved powers. Model parameters, acquisition parameters, the first beam and all numerical conventions are fixed independently of the calibration sample. The tolerance \(\delta\ge0\) is fixed for the stated guarantee. A policy may be defined separately for each prespecified \(\delta\).

At prefix \(k\), select the strongest measured beam. Its recorded regret is

\[
R_k(P)=\max_{b\le B}P_b-\max_{j\in M_k}P_j.
\]

Thus \(R_1\ge\cdots\ge R_B=0\). Every observation, including the first, is charged. The acquisition path is generated as if scanning could continue to completion, but a deployed policy pays only for the prefix at which it stops.

For every omitted beam \(b\notin M_k\), let

\[
d_{k,b}(P)=P_b-\max_{j\in M_k}P_j.
\]

From acquired values, the fixed predictor returns a location \(\mu_{k,b}\) and a strictly positive scale \(\sigma_{k,b}\). These need not be correct Gaussian conditional moments. A fixed positive scale floor is permissible if applied identically during scoring and replay. No calibration label enters these prediction functions.

For \(k<B\), define the stopping score and its equivalent threshold:

\[
U_k(q)=\max_{b\notin M_k}\{\mu_{k,b}+q\sigma_{k,b}\},
\qquad
T_k=\min_{b\notin M_k}
\frac{\delta-\mu_{k,b}}{\sigma_{k,b}}.
\]

Strictly positive scales imply

\[
U_k(q)\le\delta \quad\Longleftrightarrow\quad q\le T_k.
\]

Set \(T_B=+\infty\). For finite \(q\), the stopping depth is

\[
\tau(q)=\min\{k:q\le T_k\}.
\]

An infinite selected multiplier is implemented explicitly as a full scan. This avoids evaluating infinity times zero and supplies the terminal safe fallback.

## Proposition 1: exact reduction to one critical score

Define

\[
C_\delta(P)=
\max_{\substack{1\le k<B\\R_k(P)>\delta}} T_k,
\]

with the maximum of an empty set equal to \(-\infty\). Then, for every finite \(q\),

\[
\boxed{
\mathbf1\{R_{\tau(q)}(P)>\delta\}
=\mathbf1\{q\le C_\delta(P)\}.
}
\]

**Proof.** If the returned prefix is bad, then its threshold satisfies \(q\le T_{\tau(q)}\), and it is included in the maximum defining \(C_\delta\). Therefore \(q\le C_\delta\).

Conversely, suppose \(q\le C_\delta\). Some bad prefix \(k\) has \(q\le T_k\), so \(\tau(q)\le k\). Nested acquisition and measured-maximum selection give \(R_{\tau(q)}\ge R_k>\delta\). The output is bad. If no bad prefix exists, every possible stopping depth is acceptable and both indicators are zero. \(\square\)

The result does not require \(T_k\), posterior uncertainty or the predicted risk to change monotonically with depth. It uses monotonicity of the actual measured-maximum regret. It also does not require a probability model for the beam powers.

### Numerical event in the current implementation

The implementation labels a violation when

\[
R_k>\delta+\varepsilon,\qquad \varepsilon=10^{-7}\text{ dB},
\]

while keeping the stopping threshold \(U_k(q)\le\delta\). Its exact-arithmetic identity is therefore

\[
\mathbf1\{R_{\tau(q)}>\delta+\varepsilon\}
=
\mathbf1\!\left\{
q\le
\max_{k:R_k>\delta+\varepsilon}T_k
\right\}.
\]

The same proof applies because these bad prefixes still form an initial segment. A paper should state the mathematical \(\varepsilon=0\) result and document the small numerical tolerance used for decimal input powers. It should not silently equate the two events.

## Proposition 2: finite-sample marginal control

Conditional on the fixed training and policy construction, suppose the \(n\) complete calibration records and one new record are jointly exchangeable. Compute their critical scores with the same fixed mapping. Let

\[
k_\alpha=\left\lceil(n+1)(1-\alpha)\right\rceil,
\qquad
c_\alpha=C_{(k_\alpha)},
\]

where the order statistic is taken from

\[
\{C_\delta(P_1),\ldots,C_\delta(P_n),+\infty\}.
\]

If \(c_\alpha\) is finite, choose a multiplier \(q\ge0\) strictly greater than \(c_\alpha\). If \(c_\alpha=-\infty\), choose \(q=0\). If \(c_\alpha=+\infty\), complete the scan.

Then

\[
\boxed{
\Pr\{R_{\tau(q)}(P_{n+1})>\delta\}\le\alpha.
}
\]

**Proof.** The standard exchangeable order-statistic argument, with ties handled by a strict upper-tail event, gives

\[
\Pr\{C_\delta(P_{n+1})>c_\alpha\}\le\alpha.
\]

By Proposition 1, a failure at finite \(q>c_\alpha\) implies
\(C_\delta(P_{n+1})\ge q>c_\alpha\). If \(c_\alpha=-\infty\), failure at \(q=0\) still implies \(C_\delta(P_{n+1})>-\infty\). A full scan has zero recorded regret. In every case the failure event is contained in the covered upper-tail event or is empty. \(\square\)

This statement is marginal over the calibration records and the new record. It is not conditional on a particular cell, day, observed feature vector, stopping depth or early-stopping subgroup. It does not cover unrecorded beams, continuous-time outages, or a physical acquisition process whose measurements differ from the replay vector.

The current rank_threshold function uses a deterministic additive guard,

\[
q=\max\{0,c_\alpha+\max(10^{-9},10^{-12}|c_\alpha|)\},
\]

for finite \(c_\alpha\), and explicit handling of infinities. The guard is a numerical convention, not an extra statistical correction. The theorem requires the corrected rank using \(n+1\); the optional uncorrected empirical-quantile mode does not inherit this proof.

## Relation to binary conformal risk control

For this fixed path, define \(L_i(q)=\mathbf1\{q\le C_i\}\). This is a nonincreasing binary loss. The usual conformal risk-control condition for a loss bounded by one is

\[
\frac{\sum_{i=1}^{n}L_i(q)+1}{n+1}\le\alpha.
\]

Let \(k_\alpha=\lceil(n+1)(1-\alpha)\rceil\le n\). The preceding inequality is equivalent to

\[
\#\{i:C_i\ge q\}\le n-k_\alpha,
\]

which in turn is equivalent to \(q>C_{(k_\alpha)}\). Thus the rank construction is the exact inversion of binary conformal risk control for this loss.

[Angelopoulos, Bates, Fisch, Lei and Schuster, Conformal Risk Control](https://arxiv.org/abs/2208.02814) already establish the broader principle of controlling expected monotone losses. The possible task-specific contribution here is the exact critical score computable from beam-query prefixes and its comparison with a stronger residual-coverage requirement. It is not a new general risk-control theorem or a method distinct from binary CRC merely because the threshold is computed by an order statistic.

## Proposition 3: comparison with simultaneous path residuals

For the identical model and identical fixed path, define

\[
S_{\mathrm{path}}(P)=
\max_{\substack{1\le k<B\\b\notin M_k}}
\frac{d_{k,b}(P)-\mu_{k,b}}{\sigma_{k,b}}.
\]

This score calibrates simultaneous upper bounds for every omitted beam at every visited prefix. For every record,

\[
\boxed{C_\delta(P)\le S_{\mathrm{path}}(P).}
\]

**Proof.** If there is no bad prefix, \(C_\delta=-\infty\). Otherwise, for each bad prefix \(k\), choose a beam \(b^*\) attaining the complete-vector maximum. It is unmeasured because \(R_k>\delta\ge0\). Then

\[
T_k
\le
\frac{\delta-\mu_{k,b^*}}{\sigma_{k,b^*}}
<
\frac{R_k-\mu_{k,b^*}}{\sigma_{k,b^*}}
 =
\frac{d_{k,b^*}-\mu_{k,b^*}}{\sigma_{k,b^*}}
\le S_{\mathrm{path}}.
\]

Take the maximum over the finitely many bad prefixes. \(\square\)

Calibrate both score arrays on the same records with the same rank and the same monotone numerical guard. Coordinatewise score ordering implies order-statistic ordering and hence

\[
q_{\mathrm{critical}}\le q_{\mathrm{path}}.
\]

For a fixed deployment record, \(U_k(q)\) is nondecreasing in \(q\). Therefore

\[
\tau(q_{\mathrm{critical}})
\le
\tau(q_{\mathrm{path}}).
\]

The critical-score procedure consequently uses no more paid observations on that record. This is a comparison between two calibration rules for the same acquisition path, not between arbitrary policies.

The associated regret moves in the opposite direction:

\[
R_{\tau(q_{\mathrm{critical}})}
\ge
R_{\tau(q_{\mathrm{path}})}.
\]

The theorem therefore does not establish lower risk or Pareto dominance. Critical calibration can stop earlier because it calibrates the requested terminal failure event, whereas simultaneous residual calibration protects additional events. Both have the same stated marginal target under their assumptions, but their actual violation rates may differ.

In exact arithmetic and nontrivial finite cases, the displayed proof gives a strict score inequality. Using the same monotone guard for both calibrated cutoffs makes the comparison valid without relying on representable strict separation in floating-point arithmetic.

## What minimality means

The empirical rank certificate admits \(q>C_{(k_\alpha)}\), subject to \(q\ge0\).

If the cutoff is negative, zero is the smallest admitted nonnegative multiplier. If the cutoff is nonnegative, the admitted real interval is open at its lower endpoint, so there is no smallest real multiplier; the cutoff is its infimum.

On a declared discrete threshold grid, the first grid point strictly above the cutoff is the smallest multiplier satisfying this particular certificate. Since cost is nondecreasing in \(q\), it also minimizes every record's paid count among those certified grid points on the same path. On a floating-point domain, a next-representable-value rule can play the same role, subject to faithful evaluation of the inequalities.

The implementation's additive safety guard can exceed the next representable value, so it should not be called the literal minimal floating-point threshold. None of these statements gives globally optimal measurement cost, optimal population risk, the best acquisition policy, or the best possible valid statistical procedure. Randomized procedures, additional distributional assumptions, different losses, different model classes and different calibration constructions are outside this comparison.

## Counterexamples showing why the conditions matter

### Query order that depends on the stopping multiplier

Take three powers \(P=(0,5,1)\) and \(\delta=1\). The initial query measures beam 0. Give every hidden beam initial location 2 and scale 1, so neither \(q=0\) nor \(q=1\) stops immediately.

At \(q=0\), query beam 1 next. Its power 5 is optimal. At \(q=1\), query beam 2 next. Its power 1 is 4 dB below the optimum. At either resulting second-prefix state, let the remaining beam's location be -1 and scale 1. Both runs stop at that state.

The loss is zero at \(q=0\) and one at \(q=1\). It cannot equal \(\mathbf1\{q\le C\}\) for one fixed score. The larger multiplier has changed the path, so the nested-family argument fails. Additional weak beams can be appended to obtain a six/eight-beam example.

### Returning something other than the measured maximum

Take powers \((5,0,6)\), query them in that order, and always return the latest measured beam. Prefix regrets are \((1,6,0)\). With \(\delta=2\), the first prefix is good and the second is bad.

Set \(T_1=2,T_2=3\). At \(q=1\), the procedure stops at the good first prefix, but the maximum threshold over bad prefixes is 3 and would predict failure. The proof fails because regret is not nonincreasing. Returning an unmeasured prediction likewise requires a separate argument and different accounting.

### Selecting a policy with the same calibration labels

Consider two candidate policies with independent Uniform(0,1) critical-score distributions. With one calibration record and \(\alpha=1/2\), each fixed policy's calibrated cutoff is its observed score and its marginal failure probability is \(1/2\).

Choose the policy having the smaller of the two calibration scores. The selected cutoff has expectation \(1/3\). Its independent test score is still uniform, so its failure probability is \(1-1/3=2/3\). Selecting a policy after seeing calibration outcomes invalidates the fixed-policy argument.

Model selection therefore needs an independent development split, or a separate simultaneous/selection-aware construction. Reporting several prespecified \((\delta,\alpha)\) statements does not itself provide a simultaneous guarantee for a data-selected pair.

### Dependent rows are not additional exchangeable days

Suppose 100 calibration rows repeat the same latent day-level critical score \(Z\), where \(Z\) is Uniform(0,1). A new day's score \(Z'\) is independent and uniform. Treating the 100 copies as calibration units gives cutoff \(Z\) at a nominal 5% level. Its actual new-day failure probability is \(1/2\).

All individual row marginals are identical, but the calibration rows together with the new-day record are not jointly exchangeable. The effective independent sampling unit matters.

### Equality at a critical-score atom

If every calibration and test score equals 1, a naive cutoff \(q=1\) fails with probability one because the failure event is \(q\le C\). A strictly larger cutoff avoids that atom. The distinction between \(>\) and \(\ge\) is therefore part of the statistical construction, not an optional numerical detail.

## Algorithm and computational cost

The following assumes full calibration feedback and already computed fixed-path prefix predictions.

~~~text
Input: calibration prefix records, tolerance delta, level alpha

For each calibration record i:
    C_i = -infinity
    For each incomplete prefix k:
        T_ik = min over omitted beams b of (delta - mu_ikb) / sigma_ikb
        R_ik = complete-vector maximum - measured-prefix maximum
        If R_ik > delta:
            C_i = max(C_i, T_ik)

k_alpha = ceil((n+1)*(1-alpha))
If k_alpha > n:
    choose full-scan fallback
Else:
    c = kth ordered calibration score
    choose an admissible multiplier strictly above c
    use q=0 if c=-infinity; full scan if c=+infinity

Deployment:
    buy the initial measurement
    follow the same fixed adaptive query rule
    after each paid prefix, stop if max_b(mu_b + q*sigma_b) <= delta
    return the strongest measured beam
~~~

Summing the omitted-beam counts over all prefixes gives \(B(B-1)/2\). Score computation therefore costs \(O(nB^2)\), plus an order-statistic selection. A suitable selection algorithm uses \(O(n)\) additional time; sorting all scores uses \(O(n\log n)\). Scores can be accumulated with \(O(n)\) extra memory, or streamed with constant working memory per record before storing the final scores. Stored full prefix tensors require \(O(nB^2)\) memory.

These costs exclude fitting the predictive model and generating its conditional moments and adaptive paths. They must not be presented as the total learning or inference complexity.

A naive grid of \(K\) multipliers that recomputes all stopping bounds costs \(O(KnB^2)\). A well-implemented grid can also cache \(T_k\), reducing its lookup work to \(O(nB^2+KnB)\). The critical-score reduction eliminates the multiplier grid for this binary calibration target; it is not evidence that every competing implementation must repeat posterior inference.

## What two calibration days permit

A finite corrected rank threshold requires

\[
\alpha\ge\frac{1}{n+1}.
\]

For day-level calibration units and only two calibration days, the minimum such alpha is \(1/3\). All prespecified targets 1%, 5% and 10% consequently select the full-scan fallback under a day-block guarantee.

Thousands of rows from those days do not establish a new-day 95% guarantee. Pooling their scores can provide an empirical chronological diagnostic; it needs that label. Taking the maximum of separate within-day row quantiles is also a heuristic against observed-day variation, not a proof of exchangeability or a day-block guarantee.

To protect every vector of a new exchangeable day, one could calibrate maxima of critical scores over complete calibration days. That changes the unit and the protected event. It still needs enough exchangeable days: at least 19 for a potentially finite 5% split-conformal cutoff, 9 for 10%, and 99 for 1%.

## Position relative to existing work

[Conformal Risk Control](https://arxiv.org/abs/2208.02814) is the direct general statistical predecessor. [COINS](https://arxiv.org/html/2609.07112v2) studies validity across sequential acquisition stages and utilities involving stopping and acquisition cost. [SCAN-BEST](https://arxiv.org/pdf/2503.13801) already applies conformal calibration to beam-selection power suboptimality.

The precise candidate contribution is therefore a beam-query formulation with a computable critical score, its exact relation to terminal regret on a fixed adaptive path, and evidence that this calibration target avoids unnecessary measurements compared with stronger simultaneous residual coverage. Whether that constitutes a useful publication contribution still depends on matched experiments, actual generalization and a further focused novelty review. The propositions alone do not establish acceptance or novelty.
