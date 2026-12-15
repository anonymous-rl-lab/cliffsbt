# RF geometry, monitor development and measured-landscape experiments

These seven training and reanalysis entries support the v18 results listed below. `data/v5/` contains the archived numerical references. For the separate RF support and visual identity-tracking protocols see [EXPERIMENTS_ORIGINAL.md](EXPERIMENTS_ORIGINAL.md).

The machine-readable catalog is `experiment_entries_v6.json`. It records each
entry's source SHA256, packaged implementation SHA256, paper mapping, required
inputs, produced files, infrastructure changes and validation status. The
public scripts are small standard-library wrappers; their numerical bodies
are in `experiments/reproduction/_impl/`. Importing either layer does not train,
generate signals, load the DMS tables, create output directories or install
the signal compatibility namespace.

## Installation and safe commands

Use a checkout of the repository, Python 3.10 or newer, and install the experiment
extra:

```bash
python -m pip install -e '.[experiments]'
python experiments/reproduction/run_waveform_2d_phase_diagram.py --help
python experiments/reproduction/run_waveform_2d_phase_diagram.py --check
```

The core dependency floor is NumPy 2.0 and SciPy 1.13.1. The experiment extra
includes pandas 2.2.2, PyTorch 2.5, PyArrow 17 and scikit-learn 1.5 or newer.
Scikit-learn also supports original-study entries; these seven implementations
use their supplied NumPy/PyTorch implementations. No installed TorchSig,
Hugging Face client, torchvision or external model download is required by
these seven scripts. Linux or WSL is required for the entries marked `fork`
below, because their supplied workers share arrays through POSIX fork. The
wrapper makes that dependency explicit instead of relying on a Python-version
specific multiprocessing default.

All wrappers share these behaviors:

- No arguments, or `--help`, prints help and exits without numerical imports.
- `--check` performs read-only source syntax, dependency presence and input-file
  presence checks. It exits 0 when ready or 2 with explicit missing requirements.
  It does not download, train, generate signals or validate the contents of a
  ProteinGym shard. A `ready_to_run` report is not numerical validation.
- `--run` performs the full selected entry using the supplied seeds, budgets,
  training schedules and algorithms. It is the only mode that creates outputs
  or imports a training implementation for execution.
- `--data-root PATH` chooses an external-data directory; the default is
  `data/external/`. ProteinGym shards live in its `proteingym/` subdirectory.
- `--output-dir PATH` chooses a dedicated output directory. The default is
  `outputs/experiments/<entry_id>/`. Source directories and input/result data
  directories are protected from output overwrites.
- `--development-results PATH` selects the read-only development outputs used
  when the held-out entry assembles its combined summary. The default is the
  committed `data/v5/`; fresh development output can be selected explicitly.
- `--cure-cache PATH` selects the attributed CURE summary cache used by the
  development entry. The default is
  `data/cached/original/cure/reconstructed_paths.json.gz`.
- `--force-all` affects the factorial entry only: it recomputes its LN-by-k
  factorial instead of using an existing factorial CSV in that run's output
  directory. The remainder of that entry still executes. It never selects the
  committed `data/v5/` as a hidden training cache.

Before executing, the wrapper writes a run manifest with its source hashes,
selected input locations, dependency versions and configuration. It records
completion or failure separately from numerical agreement with the archive.
There is no automatic promotion of generated results into `data/v5/` and no
old manuscript consolidator is invoked.

## The seven routes

| Entry ID and public script | Paper coverage | Inputs and execution scope |
|---|---|---|
| `physical_rf_arrival` — `run_physical_rf_local_moment_arrival.py` | Fig. 2; Supplementary Note 4 | Locally generated RF signals; original five classifier seeds and six physical schedules. Finite-difference local-moment Gaussian arrival approximation. Full simulation and training. |
| `rf_acquisition` — `run_waveform_2d_phase_diagram.py` | Fig. 5c,d; Extended Data Table 4a; Supplementary Note 8 | Locally generated RF signals across 16 stations, five prior-support levels and four query budgets. Retains matched fixed-mixture and historical internal controls. Full simulation and training; `fork`. |
| `warning_development` — `run_stage2_regime_conditions_and_aligned_sota.py` | Figs. 3–4; Supplementary Notes 5–6 | Controlled and RF streams, avGFP DMS, and the bundled v5 CURE summary cache. Full classifier/monitor training plus cached-summary analysis; `fork`. |
| `warning_holdout` — `run_stage2_blind_holdout_confirmation.py` | Fig. 4; Supplementary Note 6 | cgreGFP/AAV2 DMS, locally generated RF and synthetic convolutional-vision streams, plus explicit development result files for the combined summary. Full training; `fork`. |
| `protein_ge` — `run_genetics_natural_shell_and_ge.py` | Extended Data Fig. 4; Supplementary Note 3 | avGFP, AAV2, GB1 and cgreGFP DMS. Retains the G3-1 neural recipes and global-epistasis adaptation. Full training. |
| `protein_factorial_transfer_his7` — `run_stage3_genetics_2x2_decodability_and_rotated_his7.py` | Extended Data Fig. 4; Extended Data Table 4b; Supplementary Notes 3, 6, 8 | Four-protein LN-by-k factorial and probes, the complete HIS7 library audit, rotated fixed-budget HIS7 acquisition, and bounded monitor transfer. Full training; `fork`. |
| `protein_natural_replay` — `run_genetics_natural_his7_replay.py` | Extended Data Fig. 6d; Extended Data Table 4c,d; Supplementary Note 8.5 | Natural-prior offline acquisition on **four proteins**: avGFP, HIS7, GB1 and AAV2. Full training; includes the original paired comparisons. |

All script paths in this table are relative to `experiments/reproduction/`.
For example, after reading the help and ensuring the inputs are present:

```bash
python experiments/reproduction/run_physical_rf_local_moment_arrival.py --run
python experiments/reproduction/run_genetics_natural_shell_and_ge.py --check --data-root /path/to/external
python experiments/reproduction/run_genetics_natural_shell_and_ge.py --run --data-root /path/to/external
```

A fresh held-out summary can use newly produced development results explicitly:

```bash
python experiments/reproduction/run_stage2_blind_holdout_confirmation.py --run \
  --development-results outputs/experiments/warning_development
```

Otherwise the combined summary uses the committed development results and new
held-out results, and the run manifest records that choice. The held-out raw
results are also written separately, so the two provenance layers remain visible.

## External protein data

The source bundle used the public
[ProteinGym v1 dataset](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1).
Its upstream project and data descriptions are available from
[ProteinGym](https://github.com/OATML-Markslab/ProteinGym). Obtain the required
Parquet shards from that provider under the provider's data terms. No raw
ProteinGym variants are redistributed or downloaded by these entries.

Place the unmodified Parquet contents under filenames matching:

```text
data/external/proteingym/proteingym_dms_*.parquet
```

If the provider uses different shard filenames, copying or renaming the files
into this pattern is sufficient; do not change row contents. The reader filters
all matching shards by `DMS_id`. Each relevant table must expose `DMS_id`,
`mutant`, `DMS_score` and `DMS_score_bin`. The original computation relies on the
provided assay binary labels. These entries do not infer missing binarization
thresholds, convert arbitrary raw scores into new labels, or silently substitute
another assay version.

| Protein | Exact `DMS_id` read by the code | Used by |
|---|---|---|
| avGFP | `GFP_AEQVI_Sarkisyan_2016` | Development warning, GE, factorial, bounded transfer, natural replay |
| AAV2 capsid | `CAPSD_AAV2S_Sinai_2021` | Held-out warning, GE, factorial, bounded transfer, natural replay |
| GB1 domain | `SPG1_STRSG_Wu_2016` | GE, factorial, natural replay |
| cgreGFP | `D7PM05_CLYGR_Somermeyer_2022` | Held-out warning, GE, factorial |
| HIS7 enzyme | `HIS7_YEAST_Pokusaeva_2019` | Complete-library audit, rotated acquisition, natural replay |

The complete HIS7 audit intentionally asserts 496,137 unfiltered input rows;
496,108 lie in the five major blocks and 29 in the minor segment in the supplied
analysis. A changed upstream version may not satisfy that assertion. The script
reports the mismatch rather than silently changing the library being audited.
Other comparisons retain their original mutation-order caps and fixed GB1
subsample. Shard content and assay-version identity must be checked separately
from the lightweight `--check` readiness test.

### Preparing provider-labelled per-assay CSV files

The custom shard prefix is only a local filename convention. If you obtain
per-assay CSVs rather than the supplied dataset's Parquet representation, use the
format-only helper below. It requires the provider's existing binary labels:

```bash
python experiments/reproduction/prepare_proteingym.py --check \
  --assay GFP_AEQVI_Sarkisyan_2016=/path/to/GFP_AEQVI_Sarkisyan_2016.csv
python experiments/reproduction/prepare_proteingym.py --convert \
  --assay GFP_AEQVI_Sarkisyan_2016=/path/to/GFP_AEQVI_Sarkisyan_2016.csv \
  --assay CAPSD_AAV2S_Sinai_2021=/path/to/CAPSD_AAV2S_Sinai_2021.csv
```

Repeat `--assay` for all assays needed by the chosen experiment. The helper
preserves each CSV's row order, mutation strings, supplied binary label values
and extra columns; it adds or checks `DMS_id` and stores scores/labels as numeric
columns. It never downloads, drops rows, sorts variants, infers thresholds,
creates missing labels or trains. CSVs lacking `DMS_score_bin` are rejected:
obtain the labelled provider representation instead of inventing a threshold.
`--check` uses only the standard library. `--convert` requires PyArrow, writes to
an empty shard destination and records every input/output SHA256 and row count
in `conversion_manifest.json`. The declared dataset version is recorded as
user-supplied metadata, not independently verified provenance.

**Exact retraining limitation:** the original downloaded Parquet files and their
complete version/order manifest were not included in the supplied bundle.
These entries sort shard filenames and retain rows within each shard. A CSV
conversion makes the new order explicit and reproducible, but does not establish
that it matches the historical row order. Fixed seeds do not remove this issue:
row-index splits, deterministic subsets and the first 4,000 observed mutation
edges can depend on row order. Therefore neither this converter nor successful
training alone establishes an exact match to the archived numerical results.

## Cached CURE input and shared signal runtime

The v5 CURE cache contains two sets of 150 trajectory summaries, rather than raw
images or a newly inferred identity mapping. It was converted from the supplied
`evidence/locked/cure_or_archived_paths.pkl` to typed JSON in gzip, preserving
NumPy dtype/shape and non-finite values. Its adjacent provenance record retains
the original and converted hashes. The consumer uses JSON decoding and array
restoration, not pickle execution. Original v13 caches are stored separately
under `data/cached/original/` and are not substituted for this v5 cache.

All RF routes share
`vendor/torchsig_source_runtime/torchsig_official_source_numpy_runtime.py`.
This is a narrow NumPy adaptation of selected TorchSig v2.1.1 algorithms, **not a
standard installed TorchSig distribution**. The recorded upstream commit,
source hash, upstream MIT notice and packaging changes are in that directory.
The explicit installer preserves the real PyTorch module, is idempotent for
its own namespace, and refuses to overwrite an external TorchSig import.
No signal is generated by importing the package or by running `--check`.

## Output names and interpretation

The registry lists every output file. Two historical training filenames are
mapped to the canonical v6 result names:

| Historical generator output | Output of the packaged entry |
|---|---|
| `stage3_g3_1_legal_discrete_shell_and_ge_comparison.csv` | `genetics_natural_discrete_shell_ge.csv` |
| `stage3_g3_3_offline_active_learning_replay.csv` | `genetics_his7_natural_prior_replay.csv` |
| `stage3_g3_3_paired_tests.csv` | `genetics_his7_natural_prior_replay_paired_tests.csv` |

The empirical-FDP/e-CUSUM comparator is labelled
`Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation`; its forecasting readout is labelled
`Amoukou_FDP_3Lag_Adaptation`. These replace historical labels containing
`Faithful` in newly generated files. The algorithms are unchanged, and the
archived CSV labels are not rewritten. The registry records this mapping for
comparisons. Mathematical names such as the exact McNemar test retain their
usual meaning and do not claim an exact reproduction of another implementation.

The scientific scope is unchanged by these packaging repairs:

- Protein streams and acquisition are retrospective analyses of measured DMS
  variants. The stream mixtures and gain jitter are constructed, and no new
  wet-lab experiment is performed by these scripts.
- The transfer experiment freezes the monitor readout; target-protein base
  classifiers, global-epistasis models and temperature calibration use the
  target's low-order labelled data. It is not end-to-end zero-shot prediction.
- The LayerNorm probe's evaluation set spans mixed mutation orders. The retained
  column `hidden_linear_k_R2_lowk_extrap` names a probe fitted on low-order data
  and evaluated on that mixed-order set. It is not exclusively a high-order
  holdout. Ranking at Top 250 and at 20% coverage are separate endpoints.
- HIS7's disjoint segments describe the experimental library's support.
  Acquisition benefits do not establish the absence of inter-segment epistasis.
- Natural-prior acquisition contains four proteins and retains settings where
  the adaptive rule offers limited or no gain. AAV2 warning failures and other
  scope limits remain in the output; packaging adds no causal explanation.
- The arrival predictor is the supplied local-moment Gaussian approximation,
  not a newly validated full diffusion solver or a universal arrival guarantee.

The superseded `run_stage1_theory_and_regret_audit.py` is excluded: the current
scoped theory lives in the canonical core and its tests. The GE entry omits its
obsolete G3-2/G3-3 branches, and natural replay omits the old cross-experiment
consolidator and its extra model fit. Current bounded transfer and rotated-HIS7
implementations remain in the complete stage-3 entry. No missing historical
generator has been invented; source coverage for the rest of the paper is
reported in the repository-wide reproducibility documentation.

## Recorded checks from the original integration

All seven public wrappers and implementations passed AST parsing. All seven
`--help` calls exited successfully. Read-only `--check` calls found the two pure
RF routes ready in the packaging host; the five protein-dependent routes
reported the missing external ProteinGym shards and the host's absent PyArrow.
This is an expected input/dependency block, not a claimed successful experiment.

A guarded import audit preloaded dependencies, then blocked model construction,
optimizer construction, experiment RNG creation, Parquet reads and signal
runtime installation before importing all seven implementations. All imports
completed with no files created, no signal namespace installed and all referenced
core symbols present. These checks validate the execution boundary and source
packaging. They do not validate training convergence, data contents, wall-clock
cost, or reproduction of any published numerical result. The recorded audit
summaries live in `experiments/reproduction/_preflight_validation.json` and
`_import_validation.json`; source transformation hashes live in
`_migration_provenance.json`.
