#!/usr/bin/env python3
"""Complete the SI index after all current table builders have run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXTRA_TABLES = [
    (42, "v10_tab42_cert_tightness.tex", "Conditional discrepancy-radius grid",
     ["data/v10/v10_three_tier_certificate_tightness.csv", "data/v10/certificate_parameters.json"]),
    (43, "v10_tab43_zero_cliff_cal.tex", "Control-only and labelled-path calibration",
     ["data/v11/holdout_calibration_environment_means.csv",
      "data/v11/holdout_calibration_family_contrasts.csv",
      "data/v13/warning/warning_seed_denominators.csv",
      "data/v13/warning/holdout_calibration_corrected_rows.csv"]),
    (44, "v10_tab44_prop_s15_five_term.tex", "Cohort-transition diagnostic summaries",
     ["data/v11/cohort_transition_summary.csv"]),
    (45, "v10_tab45_iso192_unsup_closedloop.tex", "RF fixed totals, partition features and alarm-triggered repair",
     ["data/v11/rf_fixed192_contrasts.csv", "data/v11/rf_confirmation_summary.csv",
      "data/v11/rf_confirmation_contrasts.csv", "data/v11/closed_loop_summary.csv",
      "data/v11/closed_loop_contrasts.csv", "data/v12/rf192_half_empty_summary.csv",
      "data/v12/rf192_half_empty_contrast_summary.csv",
      "data/v13/support/rf192_b32_half_empty_contrasts.csv",
      "data/v13/support/closedloop_timing_summary.csv"]),
    (46, "v10_tab46_his7_iso_spatial.tex", "HIS7 fixed-total support allocation and budget interaction",
     ["data/v11/his7_protocol_definitions.csv", "data/v11/his7_fixed_total_summary.csv",
      "data/v11/his7_fixed_total_contrasts.csv", "data/v11/his7_budget_interactions.csv",
      "data/v12/his7_two_empty_policy_seed_means.csv",
      "data/v12/his7_two_empty_policy_summary.csv", "data/v12/his7_two_empty_change_summary.csv",
      "data/v13/support/his7_two_empty_net_gain_summary.csv",
      "data/v13/support/his7_two_empty_net_gain_contrasts.csv"]),
    (47, "v14_tab47_his7_factorial.tex", "Matched HIS7 gate-by-occupancy factorial follow-up",
     ["data/v14/his7_factorial/protocol.json",
      "data/v14/his7_factorial/factorial_rows.csv",
      "data/v14/his7_factorial/policy_summary.csv",
      "data/v14/his7_factorial/primary_component_contrasts.csv",
      "data/v14/his7_factorial/primary_component_seed_differences.csv",
      "data/v14/his7_factorial/query_records.csv",
      "data/v15/component_sensitivity/component_sensitivity.csv"]),
    (48, "v15_tab48_matched_formation.tex", "Matched initial geometry and physical risk",
     ["data/v15/matched_formation/protocol_freeze.json",
      "data/v15/matched_formation/anchor_cohort_summary.csv",
      "data/v15/matched_formation/anchor_matching_diagnostics.json",
      "data/v15/matched_formation/seed_metrics.csv",
      "data/v15/matched_formation/paired_seed_contrasts.csv",
      "data/v15/matched_formation/analysis_summary.json"]),
]


def finalize(output: Path) -> None:
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    index_path = tables / "si_table_index.json"
    if not index_path.is_file():
        index_path.write_bytes((ROOT / "tables/si_table_index.json").read_bytes())
    index = [row for row in json.loads(index_path.read_text()) if row["number"] <= 41]
    for number, filename, caption, _ in EXTRA_TABLES:
        path = output / "si/sections/tables" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Current supplementary table was not built: {path}")
        index.append({"number": number, "label": f"tab:s{number}",
                      "file": filename, "caption": caption})
    if [row["number"] for row in index] != list(range(1, 49)):
        raise ValueError("Supplementary table index must cover 1 through 48 once")
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    source_map_path = ROOT / "tables/si_table_source_map.csv"
    with source_map_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames
        rows = [row for row in reader if int(row["supplementary_table"]) <= 41]
    source_column = next(name for name in names if name.startswith("source_paths"))
    revised_sources = {
        3: (["data/v5/foundational_waveform_natural_recipes.csv",
             "data/v13/recipe_dynamic_paired_rows.csv",
             "data/v13/recipe_distance_compatibility_by_seed.csv"],
            "Recipe dynamic endpoints; geometry-summary fields excluded after the stated compatibility check"),
        7: (["data/v5/physical_rf_local_moment_arrival.csv",
             "data/v13/physical_arrival_censoring_rows.csv",
             "data/v13/physical_arrival_metrics.csv",
             "data/v13/review_inputs/review_pa.csv"],
            "Horizon-capped arrival from source-rounded predictions and observations, with explicit censoring and observed-crossing sensitivity"),
        16: (["data/v13/warning/stage2_pre_outcome_regime_master_summary.csv",
              "data/v13/warning/stage2_controlled_2x2_phcm_vs_tail.csv",
              "data/v13/warning/stage2_rf_eulerian_warning.csv",
              "data/v13/warning/stage2_avgfp_raw_softmax_regime_warning.csv",
              "data/v13/warning/stage2_blind_holdout_confirmation.csv",
              "data/v13/warning/warning_seed_denominators.csv"],
             "Corrected warning records with explicit event/control and estimable-seed denominators"),
        36: (["data/v13/monitor/monitor_all_seed_records.csv",
              "data/v13/monitor/monitor_scope_summary.csv",
              "data/v13/monitor/monitor_complete_family_contrasts.csv"],
             "Complete matched comparisons with undefined rates retained and equal environment weights"),
    }
    for row in rows:
        revision = revised_sources.get(int(row["supplementary_table"]))
        if revision:
            row[source_column] = ";".join(revision[0])
            row["generation"] = revision[1]
    for number, filename, _, sources in EXTRA_TABLES:
        rows.append({"supplementary_table": number,
                     "latex_file": f"LaTeX/sections/tables/{filename}",
                     source_column: ";".join(sources),
                     "generation": (
                         "Complete matched factorial aggregation; ten seed means and complete ten-test BH/Holm families"
                         if number == 47 else
                         "Deterministic aggregation from stated records; nominal paired statistics where applicable")})
    with (tables / "si_table_source_map.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    source_list_path = tables / "si_source_files.json"
    old = json.loads(source_list_path.read_text()) if source_list_path.is_file() else []
    source_pairs = {tuple(row) for row in old
                    if not (row[0] == "v9" and row[1].startswith("monitor/"))}
    for sources, _ in revised_sources.values():
        for relative in sources:
            path = Path(relative)
            source_pairs.add((path.parts[1], "/".join(path.parts[2:])))
    for _, _, _, sources in EXTRA_TABLES:
        for relative in sources:
            path = Path(relative)
            source_pairs.add((path.parts[1], "/".join(path.parts[2:])))
    source_list_path.write_text(json.dumps(sorted(source_pairs), indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    finalize(args.output_dir.resolve())
    print("Completed the 48-table supplementary index and source map.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
