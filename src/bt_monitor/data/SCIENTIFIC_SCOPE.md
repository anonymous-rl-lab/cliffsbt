# Generalization Cliffs, manuscript v18

The repository contains the installable `bt-monitor` Python library and the
records and scripts used to reconstruct the paper. Run the reproduction commands
from the unpacked repository root. The software includes the following distinct
measurements.

## Task errors and observed crossings

`TaskTransportLedger` aligns recurring sample IDs and their labeled outcomes
for one fixed model. On a fixed paired panel the change in error equals the
weighted mass of newly wrong predictions minus the mass of recoveries. In
intersection mode each adjacent step uses the IDs present in both windows.
Changing intersections can prevent cumulative closure. Apply
`FirstCrossingRule` or `PersistentCliffRule` to a measured risk sequence to
evaluate a chosen operational threshold. Prediction-state proxies quantify
departures and returns relative to baseline predictions when labels are absent.

## Geometry and warning

The geometry routines summarize initial margin distances and evaluate
conditional arrival approximations. The physical arrival study uses a specified
RF disturbance schedule, initial probes and a 24-window capped endpoint.
Its reconstruction and model-running entries are in the experiment index.

`monge_1d_ot_step` computes a finite-knot boundary-motion score.
`class_stratified_monge_ot_phcm` uses prediction probabilities and class
strata. Both take adjacent windows with a fixed classifier and class order.
A change in their scores can indicate approaching failure; measuring actual
error requires outcomes. The optional `bt_monitor.experimental.WarningCalibrator`
fits a supervised warning readout on labeled calibration episodes. Its threshold
is specific to that calibration design.

## Conditional bounds

`bt_monitor.certificates.canonical_step` integrates empirical quantile
couplings of two margin samples, including unequal batch sizes. For fixed-time
theoretical statements, the relevant bound centers on its signed global score.

- `finite_panel_certificate` requires a common latent panel and explicit
  bounds on its errors, crossings, jumps and projection remainder. Equal
  batch lengths alone do not establish pairing.
- `iid_panel_population_transfer` uses a valid S1.6 finite-panel result
  and attested independent trajectories and fixed time and horizon.
- `population_plugin_certificate` accepts unpaired marginal batches. Its
  caps, small-ball condition and sampling assumptions refer to the population.
- `labelled_panel_diagnostic` uses observed future outcomes to audit a
  completed trajectory.

The conditional result reports `is_certified`, `conditional_bound`,
`risk_change_lower` and `risk_change_upper`. A missing assumption or cap
leaves the certificate inactive. The radius measures discrepancy about the
signed score. The bounds do not cover arbitrary monitoring times or the
class-stratified and positive-pooled alarm scores. The earlier
`phcm_prospective_risk_certificate` supplies a finite-panel calculation;
its legacy population-bound field is always absent or null.

## Spending a fixed label budget

Given candidate features, group assignments or cells, counts of previously
labeled observations and boundary scores, `lambda_adaptive_facility_select`
selects candidate row indices. Local support controls the coverage–boundary
trade-off. Its approximation guarantee concerns the gain in a fixed
surrogate objective. Evaluate the effect on error after acquiring labels
and refitting. The paper compares query policies on the same RF warning time,
label budget and future evaluation windows.
