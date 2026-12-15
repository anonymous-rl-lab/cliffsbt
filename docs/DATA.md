# Data, provenance and replication units

## Included data

`data/v5/` and `data/original/` retain numerical sources for the established experiments. Protein-transfer references include the executed model predictions and their cohort records. `data/v9/` contains the gate identification and confirmation batches, complete-monitor analysis and protein records. `manifest_sources.json` records source identities and SHA256 values. Derived summaries in `tables/` are not additional experimental observations.

The original and development CURE-OR entries read a single losslessly stored path cache in `data/cached/original/cure/reconstructed_paths.json.gz`. The archive includes 150 calibration and 150 confirmation paths; each readout applies its own protocol. Rebuilding Supplementary Fig. 1 writes the risk curves and seed metrics to `outputs/tables/`. Their numerical references are the matching CSV files in `data/v15/matched_formation/`.

The source hash check is:

```bash
python scripts/reproduce.py check
```

`archive/source_numeric_excerpts.md` identifies the origins of aggregate values that were retained from source manuscript tables. Three SI tables use retained templates embedded in the builder. `tables/si_table_source_map.csv` distinguishes these from tables aggregated from CSV rows. Regenerating a formatted table does not turn aggregate values into individual predictions.

## Replication and aggregation units

| Asset | Replication and aggregation |
|---|---|
| Figure 1 / ED Figure 1 | The geometry factorial has 4 arms × 5 seeds. The training-recipe summaries have 5 recipes × 10 seeds. Recipe contrasts use their protocol evaluation-step units and paired dynamic endpoints. Recipe geometry-summary fields are excluded because 15 of 50 mean/median/CV triples fail a necessary compatibility condition; the original fields and audit are retained. |
| Figure 2 | 5 trained RF models × 6 schedules = 30 model–schedule evaluations. The 25 gate-passing evaluations reuse those five models. One PA-heavy record is right-censored at window 24; a separate sensitivity uses the 29 observed crossings. |
| Figures 3–4 | Paired training-seed results are used within an environment. The monitor panel is divided into 9 development and 8 held-out environments. Multiple paths/cells are not additional independent trained models. |
| CURE nested comparison | Identity-anchored path outcomes are nested within five classifier-head seeds. Nested, registered and summary-reconstructed analyses reuse the same benchmark and are not independent studies. |
| Figure 5, original intervention | Two paths are averaged within each of five seeds. Anchor/subsequent-risk decomposition belongs to this 21-window common-stream intervention. |
| Figure 5–6, later RF selection | 5 seeds × 5 support values × 4 budgets = 100 seed–cell rows. Each candidate pool has 2,240 examples (16 stations × 4 classes × 35), and the fixed test set has 1,920 examples (16 × 4 × 30). |
| Established HIS7 rotated selection | 10 seeds × 5 rotated regimes × 7 policies = 350 rows. Regimes are averaged within seed. |
| V9 gate batches | Each RF batch has 5 seeds × 20 conditions × 5 policies; each HIS7 batch has 10 seeds × 5 conditions × 5 policies. Identification and confirmation have different primary policies and remain separate. Conditions are averaged within seed before paired tests. |
| V9 protein transfer | Five base-model seeds, four tasks and eleven readouts/references give 220 aggregate rows. The 575 cohort-by-seed records and 5,830 task–readout–cohort predictions include reused cohorts, not independent variant replications. |
| Measured-landscape support-prior replay | 4 landscapes × 5 seeds × 5 regimes × 6 policies = 600 rows. These landscapes are avGFP, HIS7, GB1 and AAV2. The representation study instead uses avGFP, AAV2, GB1 and cgreGFP. |

The fixed-total RF/HIS7 selector outputs evaluate a fixed test set after acquisition. Their baseline columns are not deployment-window trajectories. The separate RF closed-loop records include all twenty window risks and support mission-error and threshold-crossing analyses.

ED Table 4 regret is calculated by averaging seeds within each named cell, subtracting the best mean among the displayed policy set, and then taking the maximum over those cells. It is not an average of seed-specific maxima.

## Statistical labels

Statistical tables retain complete endpoint-specific local Benjamini–Hochberg families. Gate identification and confirmation each have four declared primary contrasts per dataset; new transfer uses eight contrasts per task. Descriptive condition and four-family monitor intervals do not inherit another family's adjustment. Historical source keys such as `Faithful` or `PRACTICALLY_EQUIVALENT` are not current guarantee claims: displayed methods identify adaptations and descriptive difference bands. A nonsignificant difference is not evidence of equivalence.

## External input data

Raw ProteinGym assays and full visual datasets are not required for quick display reconstruction. Model training uses the explicit files in [EXPERIMENTS.md](EXPERIMENTS.md); [PROTEINGYM_DATA.md](PROTEINGYM_DATA.md) specifies the pinned assay revision and optional acquisition command. Earlier routes remain in [EXPERIMENTS_V6.md](EXPERIMENTS_V6.md) and [EXPERIMENTS_ORIGINAL.md](EXPERIMENTS_ORIGINAL.md). Observed labels are never replaced with interpolated or simulated labels.

Missing original caches are listed explicitly. In particular, a retained out-of-fold prediction cache is not a replacement for a per-image, per-severity logit tensor. CURE feature extraction, identity-preserving predictions and model training have different input requirements from replay of already retained paths.

## Rights and attribution

The repository retains the inherited Apache-2.0 software license and the separate notices for vendored code. Public raw datasets remain under their providers' terms. The compact computed outputs and cache records are distributed as research reproduction assets with their recorded source attribution; no blanket relicensing of upstream raw data is implied. Keep the source citations and vendor notices when redistributing this snapshot.

The accompanying manuscript and experiment documentation identify ProteinGym/original assay studies, CIFAR-10/CIFAR-10-C, mini CURE-OR and the specified TorchSig source algorithms. This package contains no newly collected wet-laboratory data.

## v7 derived analysis references

`data/v7/` contains eight derived CSV/JSON files, produced by `scripts/replay_frozen_gamma.py` from unchanged `data/v5/` records, the explicit warning-denominator evidence and the retained PA-heavy trajectory check. The per-environment rows, task-family means, operating rates, paired intervals and analysis status are preserved. These are existing-result analyses and are not additional raw measurements. The script records the original source SHA256 and keeps generated outputs separate from the committed references.

## Complete comparisons and derived summaries

`tables/raw_softmax_external_baselines.csv` contains all 119 combinations of 17 environments and seven external/adapted comparator identifiers. Its availability flag distinguishes 91 evaluated combinations from 28 missing combinations. The five evaluated seeds can include seeds with undefined false-alarm rates, so estimable seed counts are reported separately. The table reads four original warning files; it does not mix continuous-regression or CURE marginal-summary endpoints into that panel.

The `Fig6_*_support_paired_*` tables average budgets within RF seeds before computing support-level differences, and keep ten HIS7 seed pairs at each fixed-label support condition. Their intervals are descriptive paired intervals, separate from the original local BH families.

The complete v9 monitor analysis retains all 204 combinations of 17 environments and 12 fixed methods: 176 combinations have evaluated seed records, and 28 remain absent. Missing event/control denominators remain explicit and do not become zero-error outcomes. Eight methods cover all eight holdouts. Partial methods are compared with the unchanged diagnostic on their exact recorded subset. Target-label budgets are explicit, including the ONS 15% reference.

The AAV2 transfer key `All45` denotes current `k=4` and `k=5` feature shells. The outcome is in the next shell (`k+1`): the non-functional fraction among variants classified as functional, with classification error used if this set is empty. This outcome is distinct from the non-functional fraction of the entire batch. Original identifiers are retained; manuscript display names state their scientific meaning.

## Fixed totals, clustering and deployment records

`data/v10/v10_1_his7_fixed_total_spatial_support_rows.csv` has 2,000 rows: two initial totals, five allocations, ten seeds, five block rotations and four policies. Its numerical companion is a derived summary. The 13,000 measured-variant cache under `data/v9/inputs/his7/` contains 2,600 variants per block. Each seed reserves 350 test and 350 candidate variants per block. Initial labels are disjoint from both, with exactly 1:1 functional/non-functional balance at each total.

The known-block comparison uses all five rotations before averaging within each seed. It changes actual support counts in both the concave occupancy reward and the mixing gate. The K5 feature layout contains known block-conditioned mutation load, hydrophobicity and volume information, together with the trained hidden representation. Its effective support counts also require an initial observation to fall within 1.25 times the assigned candidate cluster's 95th-percentile radius. K5 is not a zero-metadata control.

`v10_iso192_spatial_support_mechanism_rows.csv` contains the five-seed RF comparison at a fixed total of 192 station labels. Four query budgets are averaged within seed. The confirmed source is used for the publication; no unsupported single-pass aggregate is substituted. RF 66-dimensional clustering includes station context. The 50-dimensional alternative removes the 16 station-context coordinates from partitioning and retains 48 waveform features plus two operating coordinates; the predictor itself retains the full stated input.

`v10_closed_loop_phcm_acquisition_rows.csv` contains five seeds and eight policies with twenty window risks. The historical field `mission_mean_err_w5_19_pct` uses zero-based array indices 5 through 19, corresponding to one-based windows **6 through 20**. The current summaries and displays use that explicit interval. Mean alarm lead and the number of individual paths crossing the event threshold are different summaries.

The five-term cohort-transition table retains its original result records. Its terms are diagnostic summaries rather than causal effect components, and comparisons between mutation-count cohorts are not longitudinal measurements of the same physical variant. These aggregate records do not independently establish the latent-pairing assumptions of a panel theorem.

## Current derived statistics

`data/v11/` is regenerated by `scripts/derive_v11_statistics.py`. It contains per-seed means, paired reductions, descriptive 95% intervals, nominal two-sided tests, complete fixed-total allocation definitions, a post hoc budget interaction, complete closed-loop policy summaries and monitoring family contrasts. `derived_summary.json` records their source hashes and aggregation rules. These derived files are not new experiments.

`data/v12/` is regenerated by `scripts/derive_v12_statistics.py` from the unchanged HIS7 fixed-total and RF fixed-192 row files in `data/v10/`. Its nine files include HIS7 two-empty-block policy means, seed-paired absolute error changes and their summary, plus RF half-empty policy means, query composition and paired contrasts. All four HIS7 policies are retained. The RF query fraction counts acquired examples from initially empty stations; it does not count visited stations. The analysis uses the same seed-level replication units as the original fixed-total summaries and is labelled post hoc with nominal tests. Its `derived_summary.json` records the original file hashes, exact filters, sign conventions and inference scope.

The original local BH families remain separate: 36 tests per protein for the representation factorial, eight per protein-transfer task, six for HIS7 acquisition and eight for RF acquisition. The later fixed-total and interaction tests are explicitly nominal. The exact zero difference at uniform known-block support is an algebraic identity of the compared objectives; it is not evidence from two independent fits.

## Geometry, warning-denominator and update-benefit records

`data/v13/` contains the current consistency and arrival analyses. `review_inputs/` retains the supplied PA-heavy source-generator check and provenance. The geometry audit tests a necessary relation for mean, median and coefficient of variation; passing it alone does not verify an unavailable distance-vector definition. Recipe geometry fields are preserved in the immutable source and audit only. Their dynamic endpoint comparisons remain usable independently.

`data/v13/warning/` separates RF source-generator path evidence from denominator-aware deterministic reanalysis. Paths, scores, thresholds and counts were regenerated for RF. For the remaining environments, realised event/control counts are recovered only where all supplied scalar rates and the unchanged protocol's path total admit a unique integer denominator. Control-only calibration reuses its supplied outcome records under the shared-confirmation-pool design specified by the source schema. Its path identities are unavailable to verify alignment independently, and its original threshold generator is not included.

`data/v13/monitor/` contains complete fixed-monitor comparisons using those estimability masks and equal environment weights. `data/v13/support/` contains 14 files from `derive_v13_support.py`: HIS7 before/after update gains, fixed-192 RF B=32 composition, and closed-loop timing differences. The two-empty-block HIS7 baseline is shared by all policies within each seed and rotation. Window-by-window equality counts in the RF replay are descriptive; paired inference still uses five seed means. Raw records are unchanged, and these analyses are not new independent support experiments.

## Matched component and arrival evidence

`data/v14/his7_factorial/` contains the complete matched four-cell gate-by-occupancy follow-up: 100 cases, 400 policy records, 19,200 selected candidates, initial/candidate/test identities and pre/post-update prediction caches. All 400 results are kept. The analysis averages five rotations within each of ten seeds; the complete ten-test primary family includes four simple effects and one interaction at each initial total, with both BH and Holm adjustments. The eight baseline-to-update comparisons form a separate secondary family. Original diagonal results and the matched follow-up are kept separate, including their numerical differences; the follow-up is conditional on the previously studied assay and seeds.

`data/v14/arrival_root_audit/` retains the actual arrays from replaying the original five model seeds and six physical schedules, every dense-grid prediction curve, source-record comparisons and scope metadata. All 30 original solver calls matched the first detected threshold root in these curves; this numerical observation is not a general monotonicity theorem. Source observation/gate records matched, while predicted arrival differed by at most 0.010 windows. The source CSV remains unchanged.

`data/v14/rf_validation/` documents byte-level provenance of the fixed-192 and 20-window RF result records. It does not contain a newly recovered original training generator; its scope remains result-level reconstruction.
