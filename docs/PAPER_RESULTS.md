# Finding a result from the v18 paper

Run `python scripts/reproduce.py quick --verify` from the repository root. It writes figures to `outputs/reproduction/figures/`, Extended Data tables to `outputs/reproduction/generated_tables/`, and Supplementary tables to `outputs/reproduction/si/sections/tables/`. The editable, typeset paper, its captions and the final reading order are in the companion manuscript package.

## Figures and Extended Data

The records below are entry points for inspecting a plot. The [asset manifest](../manifest.csv) gives hashes and additional input paths. Some paths identify measured or simulated records, others identify derived summaries read by the final renderer. A shared preprocessor can load several source tables for one display.

| Published item | Result to inspect | Records in this repository |
| --- | --- | --- |
| Fig. 1 | RF recipes, visual and RF geometry, analytic reference, matched physical cohorts | Panels a,b use `tables/Fig1_recipe_all_metrics.csv`, c uses `tables/Fig1_visual_joint_seed_rows.csv`, d uses `tables/Fig1_reference_transport.csv`, and e,f use `tables/Fig1_factorial_joint_seed_rows.csv`. Panel g reads the five weighted cohorts under `data/v15/matched_formation/cohorts/`; h uses `seed_metrics.csv` and `analysis_summary.json` in the parent directory. |
| Fig. 2 | Arrival of 25% error, capped at window 24 | `data/v13/physical_arrival_censoring_rows.csv` and `data/v13/physical_arrival_metrics.csv`. The five models and six schedules give 30 observations; one is right-censored. The separate same-protocol rerun is compared with the source observations in `data/v14/arrival_root_audit/source_record_comparison.csv`. |
| Fig. 3 | Which prediction changes carry warning information | `tables/Fig3_mechanism_ladder.csv`, `tables/Fig3_RF_forecasts_all_models.csv`, `tables/Fig3_RF_warning_all_monitors.csv`, and `tables/Fig3_CURE_nested_seed_results.csv`. Realised RF event and control counts are in `data/v13/warning/rf_warning_denominators.csv`. |
| Fig. 4 | Monitor selection on held-out environments and transfer of a screening-risk readout | `tables/Fig4_Blind_Holdout_diagnostics.csv` gives the eight held-out conditions. `data/v7/gamma_selection_environment_summary.csv` records the selected monitor and its outcome. Six of eight regime classifications were correct at the declared advantage threshold; the frozen rule switched monitors in four conditions. Transfer summaries are in `tables/Fig4_protein_transfer_all_models.csv`. |
| Fig. 5 | Fixed-size training-support interventions and RF selection | `tables/Fig5_original_support_seed_means.csv`, `tables/Fig5_original_gain_decomposition.csv`, `tables/Fig5_RF_hazard_minus_coverage.csv`, and `tables/Fig5_RF_allocation_seed_means.csv`. |
| Fig. 6 | RF support allocation, the next HIS7 update, confirmation and the downstream RF stream | Panel a uses `data/v11/rf_fixed192_contrasts.csv`; b uses `data/v13/support/his7_two_empty_net_gain_summary.csv`; c,d use `data/v11/rf_confirmation_summary.csv` and `rf_confirmation_contrasts.csv` in the same directory. Panel e uses `data/v11/closed_loop_trajectories.csv` and `closed_loop_summary.csv`; f uses `data/v14/his7_factorial/policy_summary.csv`. |
| Extended Data Fig. 1 | RF recipe and factorial comparisons | `tables/ED1_recipe_paired_rows.csv` and `tables/ED1_factorial_seed_rows.csv`. |
| Extended Data Fig. 2 | Visual geometry in three settings | `tables/ED2_1_summary.csv`, `tables/ED2_2_summary.csv` and `tables/ED2_3_summary.csv`. |
| Extended Data Fig. 3 | Reversal with and without thermal memory | `data/v5/foundational_modern_backbones_hysteresis.csv` and `tables/ED3_architecture_path_summary.csv`. |
| Extended Data Fig. 4 | Representation and readout experiments | `data/v5/stage3_layernorm_2x2_and_k_decodability.csv` and `tables/ED4_protein_factorial_all_metrics.csv`. |
| Extended Data Fig. 5 | Finite batches, calibration, conditional discrepancy and cohort transitions | `data/v5/waveform_finite_batch_Nw_scaling.csv`, `data/v5/waveform_label_shift_robustness.csv`, `data/v5/waveform_highK_latency_benchmark.csv`, `data/v10/v10_three_tier_certificate_tightness.csv`, `data/v11/holdout_calibration_summary.csv` and `data/v11/cohort_transition_summary.csv`. |
| Extended Data Fig. 6 | Support and partition sensitivity, components and confirmation | `data/v11/rf_fixed192_budget_contrasts.csv`, `data/v11/his7_fixed_total_summary.csv`, `data/v9/gate/results/his7/rows.csv`, the two `data/v10/v10_*_unsupervised_cells_all_rows.csv` files, and `data/v5/genetics_his7_natural_prior_replay.csv`. |
| Extended Data Table 1 | Arrival, observed crossings and censoring | `tables/ED_Table1_schedule_arrival.csv` and `tables/ED_Table1_overall_arrival.csv`. |
| Extended Data Table 2 | Paired and unindexed visual warning | `tables/ED_Table2_original_registered_seed_results.csv`, `tables/ED_Table2_original_nested_warning.csv` and `tables/ED_Table2_archived_summary_warning.csv`. |
| Extended Data Table 3 | Development and held-out conditions | `tables/ED_Table3_development_and_holdout.csv`. |
| Extended Data Table 4 | Acquisition comparisons | `tables/ED_Table4_RF_policies.csv`, `tables/ED_Table4_HIS7_policies.csv` and `tables/ED_Table4_natural_seed_means.csv`. |
| Supplementary Fig. 1 | Frozen cohort distances and subsequent physical risk | Five files `data/v15/matched_formation/cohorts/seed2401.npz` through `seed2405.npz` provide distances, velocities and sample weights. `risk_curves.csv` and `seed_metrics.csv` in `data/v15/matched_formation/` supply the measured trajectories and widths. |
| Supplementary Fig. 2 | Default confidence, label allocation and within-block prediction reversals | `data/his7_mechanism/initial_by_seed.csv`, `allocation_by_seed.csv`, `test_by_seed.csv` and `reset_by_seed_and_group.csv`. The quick workflow redraws the figure from these four files. To recalculate these summaries from the measured HIS7 data and verify them against the archive, run `python scripts/replay_his7_mechanism.py --output-dir outputs/his7_mechanism`. |

## Supplementary tables

The [48-table source map](../tables/si_table_source_map.csv) identifies each table's numerical source or protocol record and the calculation used. The [table index](../tables/si_table_index.json) records the output filename and stable LaTeX label. Some tables include retained protocol descriptions or originally reported summaries, including the CIFAR surge panel in Table 12. Table 15 describes comparator information access. Its source in the paper is `LaTeX/sections/S6_warning.tex`; the repository also retains the protocol in `reproduce/si_notes/S6_warning.tex`.

The source map’s `latex_file` and the index’s `file` identify the archived renderer fragments. Tables 1–41 have the same generated and manuscript filenames. For the remaining seven, match by table number and label. Their data and header rows correspond across the two filenames shown below.

| SI table | Renderer output under `si/sections/tables/` | v18 manuscript under `LaTeX/sections/tables/` |
| --- | --- | --- |
| 42 | `v10_tab42_cert_tightness.tex` | `table42_cert_tightness.tex` |
| 43 | `v10_tab43_zero_cliff_cal.tex` | `table43_zero_cliff_cal.tex` |
| 44 | `v10_tab44_prop_s15_five_term.tex` | `table44_prop_s15_five_term.tex` |
| 45 | `v10_tab45_iso192_unsup_closedloop.tex` | `table45_iso192_unsup_closedloop.tex` |
| 46 | `v10_tab46_his7_iso_spatial.tex` | `table46_his7_iso_spatial.tex` |
| 47 | `v14_tab47_his7_factorial.tex` | `table47_his7_factorial.tex` |
| 48 | `v15_tab48_matched_formation.tex` | `table48_matched_formation.tex` |

## Interpreting reconstruction

The fixed-192 and continuing-stream RF analyses use archived seed records and trajectories. The latter distinguish selection at a common alarm time from earlier triggering at a common selection rule. The [RF scope record](v14_rf_reproduction_scope.md) identifies the available inputs. The matched physical-cohort experiment additionally supplies frozen models, cohort weights and per-sample physical predictions. Its independent unit is the model seed. HIS7 uses ten training seeds with rotations within seed. A second run of the same data and seeds is computational reproduction; estimates of generalization to other streams depend on the evaluation population.
