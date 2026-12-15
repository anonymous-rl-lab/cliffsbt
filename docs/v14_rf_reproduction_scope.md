# RF reproduction scope

The fixed-192-label acquisition experiment and the 20-window intervention
experiment can be reconstructed from their supplied per-seed result records.
Their original training generators are not included in the supplied source
archives. The RF warning and physical-arrival generators are separate,
available experiments; they do not replace these two missing generators.

| Experiment | Supplied records | Reproduction supported |
| :--- | :--- | ---: |
| Fixed 192 initial station labels | 240 rows: 5 seeds, 4 allocations, 4 acquisition budgets and 3 policies | Per-seed comparisons and publication displays |
| 20-window intervention | 40 rows: 5 seeds and 8 policies, including 20-window risk trajectories rounded to three decimals | Summary statistics, timing comparisons and publication displays |

Run the publication reconstruction with:

```sh
python scripts/reproduce.py quick --verify
```

The focused support and trigger-timing analysis is also available:

```sh
python scripts/derive_v13_support.py --output-dir outputs/support_update
```

Both original source archives contain byte-identical versions of the two result
CSVs used by this release. Their hashes and record dimensions are retained in
`data/v14/rf_validation/source_record_provenance.json`. Neither the result CSVs
nor the related RF acquisition-grid generator establishes the exact training
protocol for these two experiments. No RF fixed-192 or intervention training
run, or additional independent seed, is claimed by this check.

## Inputs needed for end-to-end training

For fixed-192 acquisition, restoration requires the original per-seed initial
label assignments, candidate and test pools (or their complete generation
configuration and random-number sequence), training calls, selection settings
and selected example identities. The current records retain policy-level errors,
initial errors, boundary scores and query shares; these do not uniquely identify
the training run.

For the intervention experiment, restoration additionally requires the complete
20-window signal schedule and sampling configuration, raw monitoring scores or
margins, calibration and trigger settings, timing of retraining and evaluation,
and acquisition-pool identities. Rounded error trajectories alone cannot recover
those inputs. The observed trigger times and errors remain useful result-level
evidence within the stated five-seed experiment.

The existing RF grid and warning source entries remain executable under their
own documented protocols. Recreating the missing experiments from a newly
chosen protocol would be a new experiment and would need separate labeling.
