# Computational reproduction for Generalization Cliffs

The v18 manuscript provides the final prose and table layout. Reference TeX fragments and SI templates in this software archive preserve the earlier numerical/table regression workflow.

## Execution levels

| Level | Command | Result |
|---|---|---|
| Numerical reconstruction and manuscript figures | `python scripts/reproduce.py quick --verify` | Fourteen figure pairs, numerical results, regression-layout tables and fixed mathematical cases |
| Paired statistical reanalysis | `python scripts/derive_v11_statistics.py --output-dir outputs/statistics` | Fixed-total RF/HIS7 seed means, differences, intervals, budget interactions and deployment summaries |
| Absolute budget response and query composition | `python scripts/derive_v12_statistics.py --output-dir outputs/budget_response` | HIS7 policy-specific 300-to-500 error changes and RF half-empty query shares, with seed-paired intervals and nominal tests |
| Before/after support and timing analysis | `python scripts/derive_v13_support.py --output-dir outputs/support_update` | Ten-seed HIS7 net update gains, five-seed RF B=32 query composition and closed-loop timing summaries |
| Geometry consistency and censored arrival | `python scripts/derive_v13_geometry_arrival.py --output-dir outputs/geometry_arrival` | Original distance-field consistency, paired risk-shape contrasts and capped/observed-crossing arrival metrics |
| Warning denominator reanalysis | `python scripts/derive_v13_warning.py --output-dir outputs/warning` | Explicit event/control denominators and rates with undefined values retained |
| RF warning path regeneration | `python scripts/recover_rf_warning_paths.py --output-dir outputs/rf_warning_paths` | Rerun original RF warning generators, including trained models, and retain paths/scores/thresholds/counts |
| Certificate illustration | `python scripts/run_v10_upgrades.py --run-cert-table --data-dir outputs/certificates` | Conditional numerical grid regenerated from explicit parameters |
| Fixed-total HIS7 training | `python scripts/run_v10_upgrades.py --run-his7-spatial --data-dir outputs/his7` | Base fits, queries and refits at both label totals and all five rotations per seed |
| Prediction-cache analysis | `python experiments/v9/run.py protein-readouts --cache-dir data/v9/transfer --run` | Bounded protein readouts and cohort-level metrics without base-model retraining |
| Matched HIS7 component training | `python scripts/run_v14_his7_factorial.py --run --verify --output-dir outputs/his7_factorial` | All 100 matched cases and four policies; complete outcome retention |
| Matched HIS7 component analysis | `python scripts/derive_v14_his7_factorial.py --output-dir outputs/his7_factorial_analysis` | Ten primary paired contrasts, complete BH/Holm families and policy/query summaries |
| Physical-arrival source replay | `python scripts/run_v14_arrival_root_audit.py --run --output-dir outputs/arrival_root_audit` | Original model fits and schedules, actual predictor inputs and every root-audit curve |
| Matched physical formation | `python scripts/run_v15_matched_formation.py prepare / freeze / evaluate --output-dir outputs/matched_formation` | Initial-only cohort preparation and protocol freeze, followed by the nonlinear physical path; invoke the three stages separately as shown in README |
| Matched formation reanalysis | `python scripts/derive_v15_matched_formation.py --output-dir outputs/matched_formation_analysis` | Complete weighted risk curves, five-model paired inference and frozen-prediction discrepancies |
| Component inference sensitivity | `python scripts/derive_v15_component_sensitivity.py --output-dir outputs/component_sensitivity` | Exact sign-flip tests and complete ten-comparison Holm sensitivity from existing HIS7 records |
| Other model execution | `python scripts/reproduce.py list` | Named entries with their own input and execution requirements |

Quick reconstruction is deterministic relative to its supplied records. Fresh training depends on the stated numerical environment and can vary across libraries or hardware. The default output directory is separate from the publication references. Quick reconstruction makes no network requests and performs no model training.

## Final-output verification

The sequence is source verification, base display aggregation, supplementary table generation, fixed mathematical checks, all paired-statistic derivations, current figure/table construction, before/after support table extension, complete factorial derivation, current figures and Table 47, matched physical-formation reanalysis and displays, the complete component sensitivity family and Table 48, full-width table formatting, source-index finalization, cached numerical checks, then final-output verification. Later builders cannot silently overwrite already-verified displays.

`reproduce/expected_outputs.json` lists every checked numerical and LaTeX reference. CSV checks preserve row/column order and labels while allowing `rtol=1e-9` and `atol=1e-12` for floating-point values. JSON checks preserve keys, array order, booleans, integers and strings; only floating-point values receive that tolerance. The same command checks the ordered headers and cells of all 48 Supplementary Tables and four Extended Data tables against the final v18 manuscript sources (883 rows). Table captions and surrounding prose are in the paper package.

For all 14 figures, `reproduce/display_validation.json` gives fingerprints of the final manuscript PDFs. The verifier compares page dimensions, extracted label text and exact RGB pixels rendered at 72 and 144 dpi. It separately checks the dimensions and decoded RGBA pixels of the companion PNG exports; these exports were recorded after matching their sibling PDFs to the manuscript. Creation dates and PNG compression do not enter the comparison. Use the tested rendering versions, including PyMuPDF and Pillow in the reproduction environment: differences in fonts or rendering libraries can change pixels. `verification.json` identifies the differing files and properties and reports numerical output agreement separately.

The source hashes and publication mappings are independent checks. `scripts/refresh_release_metadata.py` is a maintainer command for recording an inspected release; quick reconstruction never updates references. `reproduce/VALIDATION.json` records the validation actually executed for this snapshot. Test counts are taken from that run, not inferred from module counts.

## Coverage by scientific component

| Component | Included evidence and execution scope |
|---|---|
| Matched physical-formation cohorts | Five fixed model checkpoints, initial geometry/probe records, frozen cohort weights and local predictions, all 241 physical times, seed-level inference and the complete execution entry |
| Formation geometry and training recipes | Independent factorial geometry, recipe dynamic endpoints and plotting; incompatible recipe geometry-summary fields are preserved but excluded from inference |
| Physical arrival and hysteresis | Per-seed/schedule or architecture-path records; one arrival is right-censored at the 24-window horizon; RF simulation and modelling entries |
| Paired and unindexed monitoring | Seed-level source records, complete monitor comparisons and retained intermediate-cache analyses; paired and unindexed information remain distinct |
| Control-only threshold calibration | Supplied seed/environment result records, task-family contrasts and display reconstruction; the original control-only threshold generator is not included |
| Common-stream support intervention | Original time-resolved records, endpoint/accumulation decomposition and experiment entry |
| RF support allocation | Original support-by-budget execution entries plus fixed-192 and clustering result records; the exact fixed-192 training generator is not included |
| HIS7 support allocation | Complete fixed-total training entry on the included 13,000-variant cache, plus all paired result records |
| RF alarm-triggered repair | Twenty-window policy/seed records and complete post-alarm summaries; the original training generator for these exact records is not included |
| Protein representations and transfer | Assay/split metadata, factorial/probe records, bounded-transfer training and prediction-cache readout reconstruction |
| Mathematical certificates | Conditional reference APIs, fixed numerical cases and regenerated illustrative parameter grid |

RF warning denominator recovery reruns the provided three development and two held-out source protocols and verifies the scalar rates against the supplied records. Its trajectory evidence is an input to quick reconstruction, not a training step executed by quick. The observed CPU recovery run took approximately twelve minutes; hardware and library versions affect runtime.

The cohort-transition summary underlying Supplementary Table 44 is a retrospective summary source. It is not a within-variant mutation trajectory dataset, a causal epistasis decomposition or independent verification of the latent-panel assumptions. Likewise, some recipe dynamics are supplied as seed-level endpoints rather than complete training/evaluation trajectories. These distinctions determine which reproduction level is available for each result.

## Statistical units and information budgets

RF fixed-total contrasts use five seed means after averaging four query budgets. HIS7 fixed-total contrasts use ten seed means after averaging five cyclic block rotations. The 50 seed-rotation evaluations in a condition do not become 50 independent training-seed units. The difference between the 500- and 300-label effects is a post hoc paired budget interaction. Complete nominal comparisons are provided; they do not inherit adjustments from earlier baseline families.

The additional HIS7 analysis holds the number of empty blocks at two and reports all four policies' absolute 500-minus-300 changes, paired by seed after averaging rotations. It includes the pooled-count policy as well as the uniform-prior comparator, so a policy-specific reversal is not generalized to every count-based policy. The RF query-composition analysis holds initial support at eight empty and eight 24-label stations, averages the four query budgets within each seed, and distinguishes acquired-example shares from station coverage. Its contrast intervals are descriptive post hoc intervals, not a causal mediation analysis or an equivalence test.

The four-protein factorial, transfer and original RF/HIS7 baseline studies retain their complete local BH families. Eight monitoring holdouts belong to four related task families, and the four-family intervals are descriptive. ONS with 15% queried target labels is an additional-information comparator. The frozen diagnostic chooses between two specified monitors, rather than optimizing over every baseline.

The fixed-total RF/HIS7 contrast changes local counts in both the mixing gate and the concave occupancy reward. RF context-inclusive clustering uses the station context; the masked alternative removes those coordinates from partitioning only. HIS7 K5 uses block-conditioned features and a candidate-radius support filter. These are implemented information choices, not assumptions that clustering has discovered hidden biological modules.

## Training entries and data access

The registry and [EXPERIMENTS.md](EXPERIMENTS.md) list inputs, source hashes and supported flags. Original RF/CURE/CIFAR workflows are documented in [EXPERIMENTS_ORIGINAL.md](EXPERIMENTS_ORIGINAL.md); representation, monitoring and other retained training routes are in [EXPERIMENTS_V6.md](EXPERIMENTS_V6.md). Source filenames remain stable for provenance and compatibility.

ProteinGym raw-assay reconstruction uses the explicit source revision in [PROTEINGYM_DATA.md](PROTEINGYM_DATA.md). It is an opt-in operation. No readiness check or quick reconstruction silently downloads assays. Multiprocess entries use POSIX fork; `--workers 1` avoids that requirement. The reference model environment is Linux/Python 3.12 with CPU PyTorch.

## Current numerical consistency conventions

Warning rates require explicit realised event and control denominators. A seed with no controls has undefined false-alarm rate and undefined Youden's `J`; available recall remains reported. Each environment's `J` mean uses its estimable seeds, and environment/family weights stay fixed. Rate means can have different valid seed sets, so their difference need not equal mean seed-level `J`.

The 50 recipe distance-summary records contain 15 triples that cannot simultaneously represent mean, median and coefficient of variation of one distance distribution. The underlying individual distances and generating definitions are unavailable, so these recipe geometry summaries are excluded from the scientific comparisons. Original fields and the consistency check remain supplied. Recipe dynamic endpoints and the separate factorial/visual analyses retain their own evidence scope.

Physical arrival uses `min(arrival, 24)` as its primary endpoint. The PA-heavy seed that never crosses 25% within that horizon is marked as right-censored, and the observed-crossing sensitivity uses 29 records. This is distinct from treating window 24 as an observed crossing.

Before refreshing inspected release references, `scripts/refresh_release_metadata.py` requires any changed numerical reference to match explicitly reviewed old/new hashes and an explanation. The quick workflow never modifies references or treats test success as proof of theoretical assumptions.

## Matched follow-up and source replay

The v14 HIS7 component experiment reruns all four policy cells on shared initial, candidate and test sets. Its 400 rows are analyzed together; old and new fitted outcomes are not combined into a factorial cell. All primary and secondary outcomes are retained. The original allocation-grid results remain separate. The follow-up uses previously studied algorithmic seeds and one measured landscape, so its causal component comparison is conditional on that design rather than an independent biological replication.

The physical-arrival replay preserves the original training generator under a hash guard, with only an observational callback. All 30 curves and the actual class-pooled predictor inputs are supplied. The replay agrees with observed arrivals and gate decisions, with a maximum 0.010-window predicted-arrival difference from the original rounded source. Full details are in [v14_arrival_root_audit.md](v14_arrival_root_audit.md). Fixed-192 RF and 20-window RF training scope is unchanged; [v14_rf_reproduction_scope.md](v14_rf_reproduction_scope.md) identifies the required original inputs.

## Matched physical-formation scope

The new formation experiment uses five model seeds and one fixed physical schedule. Within each model, cohort weights match class composition, mean and median distance, and projected local-velocity moments, while changing distance spread. The projected velocity is measured in the standardized 48-feature input representation; matching its moments does not hold all fine distance–velocity dependence or future curvature constant. The estimand is the paired difference in the actual 10–50% risk-rise duration between the two operating populations. The prediction and path files retain absolute arrival discrepancies as well as the width comparison. Initial matching diagnostics, effective sample size relative to the eligible panel, and the frozen protocol are supplied beside the complete paths. This experiment tests a conditional formation mechanism at a fixed trained model; it does not identify an effect of training changes.
