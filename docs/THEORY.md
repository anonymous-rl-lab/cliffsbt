# Conditional certificates for Generalization Cliffs

The package contains a lightweight reference implementation and fixed
verification cases. It does not train models, regenerate application results,
fit a population density, estimate unknown caps, or certify the full stratified
monitor.

## Files and reproduction

- `src/bt_monitor/certificates.py`: exact canonical quantities and explicitly scoped conditional bounds.
- `examples/check_certificates.py`: 12 fixed case groups, with no network access or training.
- `tests/test_certificates.py`: regression integration of the same cases.

After installing the package, run from the repository root:

```bash
python examples/check_certificates.py --output outputs/certificates.json
```

The checker uses the installed `bt_monitor` package. It writes only the requested
output file; it does not need pytest. `python scripts/reproduce.py theory` places
the JSON under `outputs/reproduction/theory/`.

## Three different guarantee objects

| Reference API | Target | Conditions |
|---|---|---|
| finite_panel_certificate | Discrepancy between empirical risk change and its transport estimate on one equal-size latent paired panel | Valid caps for that panel; genuine pairing discrepancy is not inferred from sorted arrays |
| iid_panel_population_transfer | Discrepancy for population risk change under the same IID trajectory sampling scheme | Valid empirical panel bound, IID identity trajectories, fixed time/horizon, cap-event confidence allocation |
| population_plugin_certificate | Discrepancy for population risk change from unpaired marginal batches | Internally IID batches; population caps; valid projected small-ball condition; fixed model/time/horizon |

An is_certified=True result is conditional on the explicitly attested assumptions
and supplied caps. The software does not verify their scientific validity.
Missing assumptions yield is_certified=False and a null bound. The finite
panel API intentionally declines unequal panel sizes. The unpaired population
API handles different batch sizes through exact weighted rank intervals.

The population small-ball condition is

    P(0 < Q_t(U) < delta,
      abs((1+H)*Q_t(U) - H*Q_prev(U)) <= a) <= 2*L_Z*a, 0 <= a <= radius.

Here the quantile functions are population quantities. A current-margin
density, empirical histogram, or randomly supplied L_Z does not establish
this condition. Caps for population risks, pairing discrepancy, remainder and
out-of-band jumps are distinct from empirical caps.

## What the reported radius bounds

The certificate is centred on the computed canonical transport score:

```text
abs(risk_change - transport_estimate) <= conditional_radius
risk_change <= min(1, transport_estimate + conditional_radius)
```

The radius alone is not a risk-change upper bound. The finite panel and population APIs report the transport estimate and a conditional discrepancy radius. Statistical confidence depends on their documented fixed-time sampling and valid-cap assumptions.

The unpaired population radius includes the clipped projected crossing-tube term
`min(1, inf_tau {2 * L_Z * (eta + tau) + A / tau})`, over the declared valid radius. Here `A = H * sigma_cross + (1+H) * epsilon_curr + H * epsilon_prev`. The numerical example grid records the same parameters as its generator. Its displayed `radius < 1` indicator refers to the discrepancy radius, not to the one-sided upper bound after adding the score.

Finite-sample quantile error passes through a square-root conversion and contributes order `N^(-1/4)` in this bound. The crossover, remainder, baseline-risk and out-of-band terms can stay positive as sample size grows. The theorem supplies an upper bound, not a lower bound proving that this rate is unavoidable. A useful radius depends jointly on those terms and on batch size; the illustrative grid does not define a universal deployment sample-size threshold.

## Numerical representation

canonical_step integrates exact empirical generalized inverse functions
on their common rank partition. Integer cross-products identify coincident
empirical ranks, including unequal sample sizes. There is no np.quantile
interpolation, fixed quantile-knot grid or omitted numerical quantile term.

Inputs are one-dimensional probability margins in [0,1]. A probability
matrix must be explicitly converted with top2_margin. A 2-D array is never
flattened into a margin stream. The band is open at both zero and delta.

The empirical Markov infimum uses left limits of the finite tube's step
thresholds and the infinite-bandwidth limit. The constrained population
infimum retains the declared radius, including L_Z=0 and insufficient-radius
cases. The canonical reference uses binary64 margins. For the projected margin
it encloses the intermediate arithmetic and resolves ambiguous rounding by exact
evaluation on those inputs. Ties count as errors, and equal-weight panel mass
is counted over identities. The labelled diagnostic rounds the maximum
remainder outwards before using it as a cap.

Assumption flags accept Python or NumPy booleans. The paired IID transfer
takes a certified S1.6 equal-size panel result, including its recorded scope
and panel sizes. S1.8 results are confined to the unpaired-batch bound.

## What the fixed cases establish

The 12 groups check historical recovery, concentrated remainder mass,
multiclass proxy folding, nonzero L1 crossover, exact unequal-size rank
integration, open-band endpoint atoms, empirical left-limit optimization,
constrained population branches, missing-condition guards, the distinct
Hoeffding transfer, one known-population draw, and normalized surrogate
optimization by exact small-set enumeration.

The labelled diagnostic intentionally uses future labels to compute caps.
Those caps are retrospective verification inputs, not deployable estimates.
The known-population draw has a constructed population with known assumptions;
one successful draw is not a confidence-coverage study.

These are theory implementation checks, not new RF, image or protein
application results. Do not pool them with performance benchmarks,
independent model seeds, or previously reported fuzz counts.

## Monitoring variants and compatibility code

Finite-knot, class-stratified, shrinkage, positive-pooled, Top-m and EMA
monitors remain empirically calibrated variants. They do not automatically
inherit the canonical population certificate.

The single installed package preserves the earlier monitoring and selection
numerics while disabling the legacy `population_high_prob_upper_bound` output.
Use `bt_monitor.certificates` for the conditional theoretical APIs. Run `bt-monitor spec` for the input requirements, outputs and compatible monitoring routines.

## Margin and event conventions

True signed probability margin is p_y minus the largest rival probability.
The online proxy is the difference between the two largest probabilities.
They agree on strictly correct points; in multiclass errors the proxy is not
generally the absolute true margin. Mathematical checks count true margin
ties as failures. Application results keep their recorded event definitions.

A risk bound at a specified future time is not an exact first-crossing-time
prediction or persistence certificate. Simultaneous bounds are required to
certify a sequence of future windows. No time-uniform or optional-stopping
guarantee is claimed here.

## Implemented acquisition surrogate

The implementation uses two facility-location terms plus logarithmic concave cell rewards. The coverage branch facility weight is `alpha_V=0.55`; the boundary branch facility weight is `alpha_S=0.65`. Boundary facility weights are proportional to squared boundary scores, with the documented uniform fallback when their sum is negligible. The gate is fixed while selecting a batch. The greedy guarantee applies to `F_code(S) - F_code(empty)`, including both initial occupancy and pre-existing facility coverage in the subtracted constant. These are surrogate-objective statements; post-refit error is evaluated empirically.
