# HIS7 gate-by-occupancy factorial follow-up

This folder contains a complete matched training experiment and its analysis.
The same two-empty-block, initial-300/500-label design as the fixed-total HIS7
study is used to cross the boundary gate and the occupancy prior independently.
The earlier diagonal outcomes were known when the follow-up was designed.
This is a conditional mechanistic follow-up on the same measured assay and seed
design, not a separate assay or an independent confirmation of selected effects.

## Design and execution

- Initial labels: 300 or 500, class-balanced, with exactly two of five blocks empty.
- Query budget: 48 measured variants; no changes to candidate/test identities,
  model, features, training epochs or acquisition hyperparameters across policies.
- Seeds: 73, 79, 83, 89, 97, 101, 103, 107, 109, 113.
- All five block rotations are evaluated within every seed.
- Four policies: G_U (global gate, uniform occupancy prior), L_U (local gate,
  uniform prior), G_A (global gate, actual prior), L_A (local gate, actual prior).
- The shared initial classifier and all four post-query classifiers are trained
  in every design cell: 100 matched cells, 400 policy records and 19,200 queries.
- The protocol and complete test families were written before new factorial
  outcomes. The first two cases checked the original diagonal protocol; they
  were retained without outcome-based changes. The remaining design was then
  completed unchanged. All four arms were rerun, not spliced from old and new fits.
- Five rotations are averaged within each seed. The inferential unit is ten
  paired seed means. These are algorithmic seeds, not independent biological
  replicates.

`protocol.json` specifies the full design, outcome, contrasts and stopping rule.
`plan_freeze.json` records its hash and the absence of case outcomes at that point.
`execution_environment.json` records software versions and generating code hashes.
All outcomes, including unfavourable and uncertain component contrasts, are kept.

## Reproduce

From the repository root, the result-level analysis is:

```bash
python scripts/derive_v14_his7_factorial.py --output-dir /tmp/his7_factorial_analysis
```

Re-execute the complete experiment in a new result directory:

```bash
python scripts/run_v14_his7_factorial.py --output-dir /tmp/his7_factorial_training --freeze-plan
python scripts/run_v14_his7_factorial.py --output-dir /tmp/his7_factorial_training --run
python scripts/run_v14_his7_factorial.py --output-dir /tmp/his7_factorial_training --verify
python scripts/derive_v14_his7_factorial.py --data-dir /tmp/his7_factorial_training
```

Both scripts resolve repository inputs relative to their own paths. Absolute
locations in these examples are output destinations, not embedded dependencies.
The runner requires the repository's training dependencies including CPU PyTorch;
the result-level derivation requires NumPy, pandas and SciPy. Optional seed,
rotation and total arguments execute a subset of the same frozen plan and support
resume; complete verification requires all 100 cells. A reused case must have a
matching protocol hash and prediction-cache hash.

## Contents

- `cases/*.json`: case-level policy outcomes, protocol hash, cache hash and runtime.
- `cases/*.npz`: initial, candidate, test and selected indices; candidate
  probabilities; test probabilities before and after every update.
- `factorial_rows.csv`: complete 400-row outcome table, including query composition.
- `query_records.csv`: every selected candidate, block, acquisition rank and
  pre-query score. Functional labels in this table are revealed after selection.
- `case_manifest.csv`: hashes for every case record and probability cache.
- `seed_means.csv`: the 80 rotation-averaged policy/seed/initial-total records.
- `policy_summary.csv`: policy errors, 95% intervals and update benefits.
- `primary_component_contrasts.csv`: all ten planned component contrasts.
- `primary_component_seed_differences.csv`: seed differences behind those tests.
- `update_benefit_contrasts.csv`: all eight baseline-to-update comparisons.
- `joint_policy_contrasts.csv`: repeated diagonal comparisons, labelled descriptive.
- `earlier_diagonal_comparison.csv`: direct correspondence to the earlier records.
- `selection_overlap_rows.csv`: query overlap between each relevant policy pair.
- `regional_error_*.csv`: post hoc descriptive diagnostics in initially empty and
  initially supported blocks, retaining the same paired seed aggregation.
- `top80_tie_diagnostic.csv`: ranking-cutoff ties in the optional Top-80 summaries.
- `table_policy_results.tex`, `table_primary_contrasts.tex`: table-body fragments.

## Inference

The ten primary tests contain four simple component effects and one interaction
at each initial budget. Positive simple effects denote reductions in post-query
classification error. The interaction is

E(G_U) - E(L_U) - E(G_A) + E(L_A).

It measures how the gate effect changes when the occupancy prior changes. It is
not itself the complete policy improvement. Nominal two-sided paired t tests,
95% t intervals, BH q values across all ten tests, and Holm-adjusted p values
across the same ten tests are supplied. The eight before-to-after update tests
form a separate explicitly declared secondary family. Regional results and joint
diagonal summaries are descriptive and do not inherit a primary-family correction.

## Main outcomes

At 300 initial labels, post-query errors for G_U / L_U / G_A / L_A are
20.4709 / 20.2080 / 20.0457 / 19.6046%. The four simple component-effect intervals
include zero.

At 500 initial labels, the corresponding errors are
23.3863 / 18.8914 / 20.2606 / 17.9486%. Replacing only the global gate under a
uniform prior reduces error by 4.4949 percentage points (95% CI 2.1382 to 6.8515;
Holm p=0.01754). Replacing the uniform prior while keeping the local gate provides
a further 0.9429 points (0.4950 to 1.3907; Holm p=0.01025). Actual prior counts
also help under the global gate (3.1257 points; 1.4180 to 4.8334; Holm p=0.02016).
The gate effect under an actual prior is 2.3120 points (0.6869 to 3.9371; nominal
p=0.01052, Holm p=0.07363). The 500-label interaction has nominal p=0.03093 but
Holm p=0.18555; it is not a multiplicity-resolved interaction.

These are controlled comparisons of components of the same fixed acquisition
objective. They identify separate useful contributions in this condition, without
asserting that either component is sufficient for all support designs or datasets.

## Relation to the earlier fixed-total records

All 200 initial-model errors and all 100 G_U post-query errors agree with the
corresponding earlier diagonal records. Among the 100 L_A post-query errors,
90 agree exactly to 1e-9 percentage points; ten rotation-level errors differ,
with a maximum difference of 1.0286 points. The mean L_A shifts are -0.02286
points at 300 labels and +0.02400 points at 500. The full correspondence is
retained; no earlier outcomes were substituted into the new factorial inference.
All reported factorial tests use the four jointly rerun arms. The earlier full
support-grid results remain a separate result set.

Top-80 rankings often have exact ties from saturated probabilities: 370/400
updated-model records have a tied cutoff. Consequently this descriptive count
can depend on ordering among ties, including across runtime versions. The new
mechanistic conclusions use classification error and acquisition composition,
not Top-80 hit counts. The raw counts and tie diagnostics remain available.
