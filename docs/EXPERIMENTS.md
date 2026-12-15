# Experiment and analysis entries

## Current fixed-total and certificate entries

```bash
python scripts/derive_v11_statistics.py --output-dir outputs/statistics
python scripts/derive_v12_statistics.py --output-dir outputs/budget_response
python scripts/run_v10_upgrades.py --run-cert-table --data-dir outputs/certificates
python scripts/run_v10_upgrades.py --run-his7-spatial --data-dir outputs/his7_fixed_total
```

The first two commands perform paired analyses of included records. The second additionally reports each HIS7 policy's absolute response to increasing the initial total, and RF query composition in the half-empty condition. The certificate command recomputes a conditional numerical illustration. The HIS7 training command runs all ten seeds and every cyclic block rotation at both 300 and 500 initial labels. It uses the included cache and writes new results outside the source directory. Its block-feature K5 policy retains the block-conditioned feature layout described in the SI.

For current display reconstruction, use `python scripts/reproduce.py quick --verify`. Additional RF fixed-total, control-only calibration and RF closed-loop results are supplied as records with aggregation routines. Their scope is documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Additional model workflows


Run from the repository root, or invoke `experiments/v9/run.py` by absolute path. `--check` is read-only readiness, and `--run` executes. No training/check entry downloads inputs. Install `.[reproduce,experiments]` for numerical training dependencies.

## Gate identification and confirmation

```bash
python experiments/v9/run.py gate --dataset rf --phase confirmation --check
python experiments/v9/run.py gate --dataset rf --phase confirmation --run --workers 5
python experiments/v9/run.py gate --dataset his7 --phase confirmation --run --workers 5
```

| Phase | RF seeds | HIS7 seeds | Primary policy |
|---|---|---|---|
| Identification | 301,302,303,304,305 | 31,37,41,43,47,53,59,61,67,71 | Full |
| Confirmation | 331,332,333,334,335 | 73,79,83,89,97,101,103,107,109,113 | Support-only |

All runs retain Full, Binary-empty, Support-only, Fixed mixture and shared-feature TypiClust. Objective-based policies share the optimizer; TypiClust shares the task features. Unqueried labels do not enter selection. Identical ordered selections share a deterministic same-seed fit, with reuse recorded.

RF keeps five ambient-support levels and four budgets. HIS7 keeps five conditions, 300 labels (150:150), 1,750 candidates, 1,750 test variants and 48 queries. Rotation follows seed-list position. Confirmation changes seeds only. Recorded execution plans are not external registrations. `--seeds` produces a custom run; `--smoke` produces the runner's reduced one-seed check.

### Inputs

Default `--input-mode frozen` uses:

```text
data/v9/inputs/rf/benchmark_arrays.npz
data/v9/inputs/his7/benchmark_arrays.npz
data/v9/inputs/his7/substitutions.json
data/v9/inputs/his7/run_manifest.json
```

RF stores station, candidate, ambient and test inputs; source examples are still generated per seed. HIS7 stores the measured 13,000-row panel, feature/label/component arrays and original identities. These are inputs, not fitted predictions. Override with `--rf-cache`/`--his7-cache`; HIS7 sidecars stay beside the NPZ.

```bash
python experiments/v9/run.py gate --dataset rf --phase identification --input-mode regenerate --run
python experiments/v9/run.py gate --dataset his7 --phase identification \
  --input-mode regenerate --his7-input /path/to/proteingym_dms_HIS7.parquet --run
```

HIS7 regeneration preserves original row order, filters mutation count at seven, identifies five components and applies seed-2026 sampling. Do not independently sort/deduplicate rows. Protocol and TypiClust attribution files are under `experiments/v9/protocols/`.

Outputs default to `outputs/experiments/v9/gate_PHASE/DATASET/`. They include per-seed errors, selection/cell records, gate values, input hashes, seed means, all contrasts and manifests. Conditions are averaged within seed before inference; each dataset/batch retains four primary paired tests and BH values. Batches remain separate. Every matched policy result is retained. This component comparison keeps actual counts in the occupancy reward of its fixed mixture and therefore answers a different question from the fixed-total uniform-prior comparison.

The five descriptive summaries can be reconstructed from both recorded batches, without training:

```bash
python experiments/v9/run.py gate-tables --gate-root data/v9/gate --check
python experiments/v9/run.py gate-tables --gate-root data/v9/gate --run
```

The input root contains `results/` and `confirmation/`, each with `rf/` and `his7/` rows and per-seed selection records. Descriptive pooling is labelled separately from each batch's four primary tests. `experiments/v9/_impl/check_native_controls.py` is a separate, optional training diagnostic; it compares the new runner against unchanged RF/HIS7 entry points and is not part of quick table reconstruction.

## Complete monitor analysis

```bash
python experiments/v9/run.py monitors --check
python experiments/v9/run.py monitors --run
```

Reads four warning tables and the environment map under `data/v5`. It retains 880 measured rows and every missing combination, reuses Gamma, reports all eight fully covered fixed methods and exact partial-method subsets, and writes CSV/JSON/LaTeX/PDF/PNG under `outputs/experiments/v9/monitors/`. No threshold or warning model is fitted.

## Protein inputs

`--raw-dir` defaults to `data/external/proteingym`. Required fields are `DMS_id`, `mutant`, `DMS_score`, `DMS_score_bin`; binary labels remain unchanged. Filenames are `proteingym_dms_avGFP.parquet`, `proteingym_dms_AAV2.parquet`, `proteingym_dms_GB1.parquet`, `proteingym_dms_cgreGFP.parquet`, and `proteingym_dms_HIS7.parquet`. Transfer needs avGFP/AAV2; counts need the first four. Fixed revision and explicit acquisition are documented in [PROTEINGYM_DATA.md](PROTEINGYM_DATA.md).

## Transfer training and cohort records

```bash
python experiments/v9/run.py protein-transfer --raw-dir /path/to/proteingym --check
python experiments/v9/run.py protein-transfer --raw-dir /path/to/proteingym --run --workers 5
```

Seeds are 31,37,41,43,47. Retained base-model/feature/readout methods are imported, with recording hooks for neural/GE predictions, model-use masks, cohort sizes, selected-functional counts, empty selections and screening responses. Each independently reconstructed response must equal the actual model endpoint.

For these five seeds, readout reconstruction runs automatically, exports predictions/denominators and verifies new RMSE values. All eleven models/references and eight comparisons per task remain included. Custom seeds run only the base/metric stage. Default output is `outputs/experiments/v9/protein-transfer/`.

The response is next-shell non-functionality among predicted-functional variants; an empty selection uses the stated next-shell classification-error branch. AAV2 current counts four/five predict next shells five/six; they do not denote 45 libraries.

### Readout-only reconstruction

```bash
python experiments/v9/run.py protein-readouts --raw-dir /path/to/proteingym \
  --cache-dir /path/to/completed-transfer-run --check
python experiments/v9/run.py protein-readouts --raw-dir /path/to/proteingym \
  --cache-dir /path/to/completed-transfer-run --run
```

The cache needs `transfer_metrics_reexecuted.csv` and ten files under `prediction_cache/` (two proteins by five seeds). It fits bounded readouts without base training, checks cache labels/counts against the assay and writes to separate `outputs/experiments/v9/protein-readouts/`.

## Four-protein denominators

```bash
python experiments/v9/run.py protein-counts --raw-dir /path/to/proteingym --check
python experiments/v9/run.py protein-counts --raw-dir /path/to/proteingym --run
```

Applies existing mutation filtering/GB1 capping and five 80:20 low-mutation splits; exports retained/train/validation/high-mutation counts and prevalences. Probability-at-least-0.80 selection counts are preserved separately from Top-20% ranking. No training/relabeling occurs.

## Platform and other routes

Reference executions use Linux, CPU PyTorch and one numerical thread per worker. Multiprocess runs need POSIX fork; use one worker elsewhere. Runtime depends on hardware/cache reuse. Readiness does not certify bit-identical learned weights on other platforms.

Use `python scripts/reproduce.py list` for retained earlier generators. [EXPERIMENTS_V6.md](EXPERIMENTS_V6.md) and [EXPERIMENTS_ORIGINAL.md](EXPERIMENTS_ORIGINAL.md) describe their inputs and scope; new gate/transfer execution does not imply every visual recipe, backbone or warning generator was rerun.

## Current record analyses and RF source-path execution

The registry entries `support_update_and_timing`, `geometry_and_censoring_analysis` and `warning_denominator_analysis` operate on supplied records and produce separate outputs. `rf_warning_source_paths` executes the original RF warning generators for denominator verification. It requires the experiment dependencies and runs only when explicitly invoked. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the input and execution scope. The exact RF fixed-192 and 20-window repair training generators, and the original calm-control-only calibration generator, are not included; their supplied results have record-analysis entries instead.

## Matched HIS7 factorial and physical-arrival root replay

The named entries `his7_gate_occupancy_factorial`, `his7_factorial_analysis` and `physical_arrival_root_audit` are listed by `python scripts/reproduce.py list`. Inspect an entry without training with `python scripts/reproduce.py experiment ENTRY_ID --help`.

```bash
python scripts/reproduce.py experiment his7_gate_occupancy_factorial --run --verify --output-dir outputs/his7_factorial
python scripts/reproduce.py experiment his7_factorial_analysis --output-dir outputs/his7_factorial_analysis
python scripts/reproduce.py experiment physical_arrival_root_audit --run --output-dir outputs/arrival_root_audit
```

The factorial training command follows the complete frozen plan: two initial totals, ten seeds, five rotations and four policies, with all outcomes retained. The result-analysis entry uses the supplied records by default; pass `--data-dir outputs/his7_factorial` to analyze a fresh run. The independent gate and occupancy manipulations support conditional component attribution under the stated design, not a new held-out assay claim. The arrival command reruns the original physical generator and then inspects every prediction curve. `--audit-cache` inspects an already complete arrival cache without training. Both model commands require `.[reproduce,experiments]`; neither is part of default quick reconstruction.
