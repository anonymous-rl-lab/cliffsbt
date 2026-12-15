# Generalization Cliffs

Code and Source Data for **Generalization Cliffs**, manuscript v18. The study connects the formation of abrupt classifier failure, warning from unlabelled prediction batches, and training-support interventions. This GitHub review release is v18.1. Its Python distribution is `bt-monitor==1.6.1+v18.1`.

## Reconstruct the publication

The reference environment is Linux with Python 3.12. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[reproduce,test]" -c requirements-tested.txt
python scripts/reproduce.py quick --verify
python -m pytest
```

Windows PowerShell activation is `.venv\Scripts\Activate.ps1`. Multiprocess training entries use POSIX fork; use `--workers 1` on platforms without fork.

The quick run reconstructs six main figures, six Extended Data figures and two supplementary figures. It checks the text and rendering of each PDF, the pixels of its companion PNG, all 52 published tables, the numerical regression references and the fixed certificate cases. The companion paper package contains the current LaTeX, captions and reading order. Results are written to `outputs/reproduction/`. Quick reconstruction requires neither dataset downloads nor training.

### Use the results

| Question | First command | What to inspect |
|---|---|---|
| How soon does a known disturbance reach the error threshold, and how fast does error then rise? | `python scripts/audit_paper_decisions.py` | The capped arrival error and the 10–50% transition widths of the matched RF cohorts |
| Which unlabelled warning signal fits the drift pattern? | `python scripts/audit_paper_decisions.py` | The held-out monitor choices and their paired uncertainty interval |
| Where should the next labels go after an alarm? | `python examples/method_demo.py` | The indices selected from a candidate pool. The audit command quantifies the observed effect at a fixed alarm and label budget. |

The commands above run from the repository root. After installation, `bt-monitor spec` also works outside the checkout. To trace any figure or table to its records, use the [v18 figure and table index](docs/PAPER_RESULTS.md).

### Sources of the revised figures

- **Fig. 1.** The figure builder places the RF recipes in a,b, visual results in c, analytical transport in d, the RF factorial comparison in e,f and the matched physical cohorts in g,h. The original records and the source tables retain their descriptive filenames.
- **Supplementary Fig. 2.** Four HIS7 seed-level CSV files in `data/his7_mechanism/` supply all four panels. Panel d uses the number of negative-singleton block observations as weights when combining seed summaries. To redraw this figure alone, run `python scripts/build_his7_mechanism_figure.py --output-dir outputs/his7_figure`. To regenerate the four source tables from the archived cases, use the CPU replay below. It refits the initial and updated classifiers, repeats the first-layer weight restorations and checks every output column against the published source tables.

```bash
python -m pip install -e ".[reproduce,experiments]" -c requirements-tested.txt
python scripts/replay_his7_mechanism.py --output-dir outputs/his7_mechanism
```

## Three levels of computational reproduction

| Level | Included capability |
|---|---|
| Publication reconstruction | Deterministic aggregation and plotting from supplied records, complete local statistical families, conditional certificate calculations |
| Record and prediction-cache analysis | Fixed-total RF/HIS7 paired contrasts, budget interactions, monitor policy replay, protein readout fitting and cohort denominators |
| Model and simulation execution | Documented entries for RF, visual/protein monitoring, training-support experiments, protein transfer and fixed-total HIS7 acquisition |

Each entry declares its inputs and scope in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and the machine-readable experiment registry. The additional RF fixed-total, control-only calibration and closed-loop results include result records and reconstruction routines; the exact original RF fixed-192, control-only calibration and 20-window repair generators are not included. Their entries are explicitly result-record analyses. RF warning path regeneration is a separate executable source-generator route.

### Recompute the fixed-total statistics

```bash
python scripts/derive_v11_statistics.py --output-dir outputs/fixed_total_statistics
python scripts/derive_v12_statistics.py --output-dir outputs/budget_response_statistics
```

This reads the original seed records. RF comparisons average query budgets within seed. HIS7 comparisons average all five block rotations within each of ten seeds. The budget interaction is a post hoc paired analysis, with nominal two-sided tests and descriptive 95% intervals. Known-block local and uniform-prior selectors coincide by construction under uniform support; the clustering policy is evaluated separately.

The second command resolves the HIS7 budget interaction into each policy's absolute error change from 300 to 500 labels with two blocks empty. It also reports the RF half-empty condition's query composition and paired error differences. Query share means the fraction of acquired examples drawn from initially empty stations, not the fraction of stations visited. These are additional analyses of existing records, with nominal post hoc tests; they are not additional model runs or an isolated causal test of either gate or query share. These statistics run automatically before the final display builders in `quick --verify`. The before/after analysis below separates a better initial model from the value of its next acquired batch.

### Reanalyse update benefits, censoring and warning denominators

```bash
python scripts/derive_v13_support.py --output-dir outputs/support_update
python scripts/derive_v13_geometry_arrival.py --output-dir outputs/geometry_arrival
python scripts/derive_v13_warning.py --output-dir outputs/warning_denominators
```

The support analysis reports HIS7 initial-model and post-query errors on the same test set, the RF `B=32` query-composition sensitivity and the paired PHCM/reactive timing comparison. The geometry check retains original summary fields while excluding incompatible recipe geometry summaries from inference. Physical arrival uses a 24-window cap and separately reports the 29 observed crossings. Warning reconstruction leaves false-alarm rate and Youden's `J` missing when the control denominator is zero, while retaining estimable recall. The quick workflow performs these deterministic analyses automatically.

### Regenerate RF warning paths from the source protocols

```bash
python -m pip install -e ".[reproduce,experiments]"
python scripts/recover_rf_warning_paths.py --output-dir outputs/rf_warning_paths
```

This explicitly reruns the supplied RF warning generators for the three development regimes and two held-out regimes. It exports path-level risks, scores, thresholds, event/control counts and agreement checks against the supplied scalar results. The CPU validation run took approximately twelve minutes. This route is separate from quick reconstruction and from the fixed-192/closed-loop result-record analyses.

### Regenerate the certificate grid

```bash
python scripts/run_v10_upgrades.py --run-cert-table --data-dir outputs/certificate_grid
```

The table reports conditional **discrepancy radii** around a transport estimate. A risk-change upper bound adds the estimate to its radius. [docs/THEORY.md](docs/THEORY.md) specifies the assumptions and the distinction between structural terms and finite-sample uncertainty.

### Retrain the fixed-total HIS7 experiment

```bash
python -m pip install -e ".[reproduce,experiments]"
python scripts/run_v10_upgrades.py --run-his7-spatial --data-dir outputs/his7_fixed_total
```

This executes both initial totals (300 and 500 labels), five allocations, ten seeds, five rotations and four selectors using the included measured-variant cache. It trains the base and updated classifiers; it is distinct from the quick reconstruction. The K5 comparator clusters block-conditioned features, and its representation includes known block information. RF station-context masking applies to partition features, while the predictor keeps its stated input. Details appear in the SI and [docs/DATA.md](docs/DATA.md).

### Retrain the matched HIS7 component follow-up

```bash
python scripts/run_v14_his7_factorial.py --output-dir outputs/his7_factorial --freeze-plan
python scripts/run_v14_his7_factorial.py --output-dir outputs/his7_factorial --run --verify
python scripts/derive_v14_his7_factorial.py --data-dir outputs/his7_factorial --output-dir outputs/his7_factorial_analysis
```

The complete gate-by-occupancy factorial crosses global/local gate weights with uniform/actual occupancy priors at 300 and 500 initial labels, holding two blocks empty and the query budget at 48. It retains all 100 matched cases, 400 policy records and 19,200 queries. Five rotations are averaged within each of ten previously studied seeds. The follow-up separates components under this assay and seed design; it is not an independent confirmation. All ten primary contrasts, including uncertain and adverse outcomes, receive complete-family BH and Holm adjustments. See [the full protocol and data description](data/v14/his7_factorial/README.md). The quick workflow derives these statistics from the retained records and rebuilds Supplementary Table 47 without training.

### Replay the physical-arrival predictor and inspect its first root

```bash
python scripts/run_v14_arrival_root_audit.py --run --output-dir outputs/arrival_root_audit
```

This executes the hash-checked original five-seed, six-schedule RF generator with an observation-only recording hook. It saves the actual anchor margins, pooled drift/variance rates and all 30 prediction curves. A fixed dense grid checks threshold-root multiplicity, first-root selection and endpoint misses. The completed replay took 179.9 seconds; all 30 original solver selections were the earliest detected root. Observed arrivals and gate decisions agreed with the source, while predicted arrivals differed by at most 0.010 windows. These differences are retained; the numerical check is not a general monotonicity guarantee. [Detailed scope and results](docs/v14_arrival_root_audit.md).

### Other model and analysis entries

```bash
python scripts/reproduce.py list
python scripts/reproduce.py experiment ENTRY_ID --help
python experiments/v9/run.py protein-readouts --cache-dir data/v9/transfer --check
python experiments/v9/run.py protein-readouts --cache-dir data/v9/transfer --run
```

Training requires explicitly supplied inputs and execution flags. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) describes the supported workflows, and [docs/PROTEINGYM_DATA.md](docs/PROTEINGYM_DATA.md) gives the pinned assay source and optional download procedure. Recorded labels remain experimental assay labels.

### Run the matched physical-formation experiment

```bash
python scripts/run_v15_matched_formation.py prepare --output-dir outputs/matched_formation
python scripts/run_v15_matched_formation.py freeze --output-dir outputs/matched_formation
python scripts/run_v15_matched_formation.py evaluate --output-dir outputs/matched_formation --workers 4
```

The preparation step reconstructs five fixed RF models and uses only initial margins and local perturbation probes to define narrow and broad weighted cohorts. The freeze step records the cohort weights, model and input identities, full local predictions and the primary seed-level contrast before evaluating the subsequent physical path. Evaluation applies the original nonlinear impairment generator at 241 times on 2,048 common waveforms. The supplied frozen run is in `data/v15/matched_formation/`; use a separate output directory for a new execution. Its physical-path evaluation took about seven minutes on the reference CPU environment.

```bash
python scripts/derive_v15_matched_formation.py --data-dir data/v15/matched_formation --output-dir outputs/matched_formation_analysis
python scripts/derive_v15_component_sensitivity.py --output-dir outputs/component_sensitivity
```

The first analysis reconstructs the complete risk curves and paired five-model inference without fitting models. It reports both actual transition widths and discrepancies of the frozen local timing prediction. The second is an exact sign-flip sensitivity analysis of the existing ten HIS7 component contrasts; it adds no training experiment. These analyses feed Figure 1g,h, Supplementary Figure 1 and Tables 47c–48 through the quick workflow. See [the matched-formation protocol](data/v15/matched_formation/README.md).

## Validation

Source hashes, numerical regression comparisons, figure rendering and package tests are checked separately. See [the release validation record](reproduce/VALIDATION.md). The statistical references in `reproduce/reference/` and the earlier SI templates in `reproduce/si_notes/` preserve the baseline numerical/table regression workflow. Their headings, captions, fragment filenames and note order can differ from the edited manuscript. For the publication text use the v18 paper package. The new figure order and HIS7 source tables are included in the default figure builder. The RF fixed-192 and 20-window analyses reconstruct measurements from archived seed records; their scope is documented in [the RF protocol notes](docs/v14_rf_reproduction_scope.md).

## Repository map

| Path | Contents |
|---|---|
| `src/bt_monitor/` | Monitoring, acquisition and conditional certificate APIs |
| `data/` | Experimental records, prediction caches and derived analyses |
| `tables/` | Publication numerical references and source mappings |
| `scripts/` | Reconstruction, statistics, verification and execution entry points |
| `experiments/` | Model/simulation implementations and declared protocols |
| `reproduce/` | Expected numerical outputs, regression-layout templates and validation record |
| `tests/`, `examples/` | Implementation checks and small examples |
| `docs/`, `vendor/` | Method/input documentation and third-party attribution |

`manifest_sources.json` records input identities and SHA256 hashes; `manifest.csv` maps publication assets to source files. `FILE_MANIFEST.sha256` covers the distributed snapshot. The source paths preserve experimental provenance and are not claims of independent replication. The title and anonymous author metadata match the review manuscript. See [CITATION.cff](CITATION.cff), [LICENSE](LICENSE) and [NOTICE](NOTICE); upstream code and data retain their own terms.

## 中文说明

论文研究泛化悬崖的形成、无标签预警及局部支持如何影响下一批标签的价值。快速入口按 v18 面板顺序绘制主图 1，并从四张种子级源表重绘 HIS7 机制补图 2。审稿人也可从原始病例重新拟合 HIS7 模型，复核单标签翻转与权重回退。验收逐项比对最终论文的 14 幅图和 52 张表。RF 固定 192 标签和 20 窗口干预从留存记录复算，训练与模拟入口见各实验说明。风险证书采用本归档的修正实现，检验结果见 `reproduce/VALIDATION.md`。
