# Physical-arrival first-crossing check

This check reruns the supplied physical RF generator with its original five
classifier seeds, six schedules, training configuration and random draws. It
retains the 240 individual anchor margins and the class-pooled drift and variance
rates actually used for prediction. The variance-rate floor remains `1e-5`, and
the denominator offset remains `1e-6`.

The original generator is checked against a fixed SHA-256 hash. The wrapper
inserts one observation-only callback after the original prediction and observed
risk calculations. It does not replace the training algorithm, change the
parameters, alter random-number consumption or modify the endpoint/brentq rule.

## Execute

```sh
python scripts/run_v14_arrival_root_audit.py --run --output-dir outputs/arrival_root_audit
```

The numerical check can subsequently be repeated without retraining:

```sh
python scripts/run_v14_arrival_root_audit.py --audit-cache --output-dir outputs/arrival_root_audit
```

The second command expects the complete 30-record input cache created by the
first. The included release cache resides in `data/v14/arrival_root_audit` and
can be passed to `--output-dir` for the same check.

## What is checked

For each record, the predicted population-risk curve is evaluated at 0.001-window
spacing over the original 24-window horizon, with an additional logarithmic grid
near zero. Detected sign changes about the 25% threshold are refined by brentq.
The output reports every detected root, whether the original brentq result is
the earliest detected root, and whether an endpoint below threshold concealed an
earlier crossing. Every curve is retained, including decreasing segments or
multiple crossings if present.

This is a numerical check of the supplied 30 prediction curves, not a general
monotonicity proof. The risk curve is an instantaneous Gaussian marginal-risk
approximation; its threshold crossing is not a trajectory-level stochastic
first-passage distribution. The 30 records reuse five independently trained
models, so this replay does not add 30 independent experimental replicates.

`inputs/` contains the actual prediction arrays and the 25 observed deployment
risks. `curves/` contains every evaluated prediction curve. The CSV files report
per-record root diagnostics and agreement with the supplied source CSV at its
three-decimal precision. `summary.json` records the numerical check, source hash,
execution scope and agreement results.

## Recorded replay result

The complete simulation and five model fits finished in 179.9 seconds in the
recorded environment. Each of the 30 predicted curves had one detected 25% root;
all 30 original brentq selections agreed with the earliest detected root, and
none concealed an earlier crossing behind a below-threshold endpoint. All 30
curves were nondecreasing on the fixed grid within the stated `1e-9` tolerance.

All observed arrival records and all gate decisions agreed with the supplied
source CSV. The replay is not numerically identical to that CSV: the maximum
absolute difference was 0.010 windows in predicted arrival, 0.010 windows in
absolute arrival error, 0.001 in the phase-wrap diagnostic and 0.012 in the
nonlinearity diagnostic. These differences exceed the source's three-decimal
rounding for some records; they are explicitly retained rather than described
as exact numerical reproduction. The original published arrival records remain
unchanged. The replay again yielded 29 observed crossings and one right-censored
PA-heavy record (seed 2404).
