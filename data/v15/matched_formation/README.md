# Matched distance concentration under physical RF change

This experiment evaluates two weighted cohorts of the same physical waveform
identities using the same trained classifier and a fixed nonlinear impairment
schedule. Cohorts are constructed from anchor geometry and local probes, then
their weights and risk predictions are frozen before generating future paths.

## Design

- Model seeds: 2401, 2402, 2403, 2404, 2405. The original FastMLP48 training
  recipe is reconstructed and each fitted checkpoint is supplied.
- Waveform pool: 2,048 new identities, 512 per modulation class (BPSK, QPSK,
  8PSK, 16QAM). A waveform's random source is held fixed as its physical
  impairment parameters change.
- Initial impairment vector: `[0.015, 0.004, 0.160]`.
- Original schedule `Pwr_2_Med_All`: increment
  `[0.0078, 0.0019, 0.0150]` per window, for noise power, phase-noise variance
  and amplifier impairment respectively. The original nonlinear amplifier,
  phase-noise and AWGN transformations and 48-feature extractor are reused.
- Anchor probes: `t = -0.05, 0, +0.05`. A true-class margin and its feature
  gradient define distance `d = m / ||gradient m||`; the symmetric physical
  probe defines the projected inward speed `v`.
- Eligibility: positive true margin and positive projected inward speed at
  the anchor. The two cohorts have the same class composition, 25% per class.
  The original class labels are used for this geometric analysis.
- Linear programs minimize or maximize class-standardized squared distance
  deviations. They match class-by-speed-bin mass, first and second speed
  moments, conditional mean distance, and class/global median-side mass.
  Each point receives at most four times its class-balanced uniform weight.
  Common median anchors retain positive minimum mass, giving a shared actual
  weighted-CDF median rather than choosing different locations on a plateau.
- The first feasibility fit used only anchor data; its median plateau issue
  was corrected before any future path was generated. That feasibility record
  is retained in `anchor_only_feasibility_v1/`.
- Future path: 0 through 24 windows, step 0.1. Every fixed seed and time point
  is retained. The complete distance-distribution shape and future curvature
  are not constrained to be identical, so this design does not assume all
  hypotheses of homogeneous fixed-shape transport.

The frozen local prediction is `sum_i w_i 1[d_i - v_i t <= 0]`. The observed
quantity is the weighted **instantaneous classification error**, recomputed
from each model's prediction at each time. It is not a cumulative count of
samples that have ever crossed a boundary.

## Outcomes and inference

The primary endpoint is the broad-minus-narrow difference in the observed
transition width `t50 - t10`, averaged across the five model seeds. Threshold
times use the first upward passage of the fixed instantaneous-risk level,
linearly interpolated on the 0.1-window grid. A threshold not attained by the
24-window horizon is right-censored; 24 is never substituted as its crossing.
The five-seed primary paired t test is reported only if all widths are observed.

The 25% arrival, local prediction errors and risk-curve MAE are secondary
descriptions. Independent units are model seeds, not waveform or time-point
counts. The weights describe a controlled change in the evaluation population;
they do not constitute a training intervention.

## Recorded result

All ten seed/cohort curves attained the fixed 10%, 25% and 50% risk levels by
24 windows. The observed 10%-to-50% transition width was 7.860 windows in the
broad cohort and 7.232 in the narrow cohort. The paired broad-minus-narrow
difference was 0.628 windows (95% t interval 0.013 to 1.243; two-sided p=0.0471;
five model seeds, four positive differences). The mean 25% arrival was 8.593
versus 8.754 windows. This is a modest physical risk-shape contrast under the
stated anchor controls.

The local linear predictions were substantially early in absolute time:
predicted mean 25% arrivals were 2.428 and 2.841 windows, with absolute errors
of 6.165 and 5.913 windows in the broad and narrow cohorts. Mean risk-curve
MAE was 0.231 and 0.230. The result therefore does not establish accurate
long-horizon extrapolation from the initial linearized motion.

## Files

| File | Contents |
|---|---|
| `anchor_inputs.npz` | Original training features and training-only scaling; new anchor and symmetric probe inputs; classes and waveform seeds |
| `models/seed*.pt` | Fitted PyTorch state dictionaries |
| `cohorts/seed*.npz` | Eligibility indices, true margins, gradient norms, distances, speeds, both weights, and exact matching constraints |
| `anchor_cohort_summary.csv` | Means, medians, Q40/Q60, spread, speed summaries, effective sample sizes and frozen arrival predictions |
| `anchor_matching_diagnostics.json` | Matching residuals, speed KS distances and classwise diagnostics |
| `preparation.json` | Anchor preparation settings and environment |
| `frozen_local_risk_predictions.csv` | Complete local risk prediction made before future path evaluation |
| `protocol_freeze.json` | Outcome definitions, stopping/censoring rules, script and input hashes |
| `physical_paths.npz` | Actual true signed margins and predicted classes for every model, time and waveform identity |
| `risk_curves.csv` | Weighted actual and frozen local-prediction curves |
| `seed_metrics.csv` | All seed/cohort outcomes with censor flags |
| `paired_seed_contrasts.csv` | Primary and descriptive within-seed contrasts |
| `analysis_summary.json` | Complete censor counts, group summaries and primary paired inference |
| `evaluation_start.json`, `evaluation_completion.json` | Run timing, protocol and path-cache checksums |

## Commands

Run from the repository root. Use a new output directory for a new execution:

```bash
python scripts/run_v15_matched_formation.py prepare --output-dir outputs/matched_formation
python scripts/run_v15_matched_formation.py freeze --output-dir outputs/matched_formation
python scripts/run_v15_matched_formation.py evaluate --output-dir outputs/matched_formation --workers 4
```

`prepare` refuses to overwrite a frozen protocol. `freeze` refuses to proceed
when future outcomes already exist and validates all anchor matching criteria.
`evaluate` verifies frozen input and script hashes before generating paths; it
can resume an interrupted run from its unchanged time-point chunks. A completed
path cache is not overwritten.

Recompute derived results from the supplied caches without training or
simulation, and without modifying the supplied input data:

```bash
python scripts/derive_v15_matched_formation.py \
  --data-dir data/v15/matched_formation \
  --output-dir outputs/matched_formation_reanalysis
```

The read-only reanalysis validates input and path-cache checksums and checks
that its local prediction still agrees with the pre-evaluation frozen curve.
