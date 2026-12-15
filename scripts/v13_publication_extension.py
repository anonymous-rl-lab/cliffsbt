#!/usr/bin/env python3
"""Add seed-paired before/after and timing analyses to existing SI tables.

This builder consumes result records. It does not retrain any model or change
the underlying experiments. All four HIS7 acquisition policies are retained.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from derive_v13_support import derive

ROOT = Path(__file__).resolve().parents[1]
MARKER = "% v13 support update panel"


def extend(output: Path, derived: Path) -> None:
    if not (derived / "derived_summary.json").is_file():
        derive(derived)
    table_dir = output / "si/sections/tables"
    path = table_dir / "v10_tab45_iso192_unsup_closedloop.tex"
    text = path.read_text()
    if MARKER in text:
        text = text.split(MARKER)[0] + "\\end{table}\n"
    if not text.rstrip().endswith(r"\end{table}"):
        raise ValueError("Table 45 must end with a table environment")
    r = pd.read_csv(derived / "rf192_b32_half_empty_contrasts.csv").set_index("contrast")
    r = r.loc["count_minus_known_cell_error_pp"]
    timing = pd.read_csv(derived / "closedloop_timing_summary.csv").iloc[0]
    text = text.rstrip()[:-len(r"\end{table}")]
    text += MARKER + "\n"
    text += (r"\smallskip\par\raggedright At $B=32$, every policy sends 100\% of queries to initially empty stations in all five seeds. "
             + f"The known-cell policy's error reduction relative to the count policy is ${r.mean_pp:.3f}$ pp (95\\% CI $[{r.ci95_low:.3f},{r.ci95_high:.3f}]$). "
             + r"Equal regional query shares do not imply identical queried examples. "
             + f"In the timing-only deployment comparison, the PHCM and reactive trajectories have equal error in {int(timing.n_equal_windows)} of {int(timing.n_mission_seed_windows)} seed--window cells; PHCM has lower error in {int(timing.n_phcm_lower_windows)} and reactive triggering in {int(timing.n_reactive_lower_windows)}. "
             + r"The differing windows lie between the two updates' first observable departures from the unrepaired trajectory. Windows remain repeated observations within five seeds, not independent replicates. These are post hoc summaries of the same records."
             + "\n\\end{table}\n")
    path.write_text(text)

    path = table_dir / "v10_tab46_his7_iso_spatial.tex"
    text = path.read_text().split(MARKER)[0].rstrip() + "\n"
    frame = pd.read_csv(derived / "his7_two_empty_net_gain_summary.csv").set_index(["protocol", "policy"])
    labels = [("Global_Count_Blind", "Count: no partition"),
              ("Global_Count_CellUnif", "Count: block-uniform prior"),
              ("Local_Support_Oracle", "Known-block local support"),
              ("Local_Support_UnsupK5", "Block-feature clustering (K5)")]
    lines = [MARKER, r"\clearpage",
             r"\begin{table}[!htbp]\ContinuedFloat\centering\small",
             r"\caption[]{\textbf{Fixed-total support allocation in the HIS7 measured landscape (continued).} Initial-model and post-acquisition errors are evaluated on the same test set. Five rotations are averaged within each of ten seeds before pairing.}",
             r"\textbf{e. Benefit of the next 48 labels with two empty blocks}\par\smallskip",
             r"\setlength{\tabcolsep}{3.4pt}",
             r"\begin{tabular}{rlrrr}", r"\toprule",
             r"$N_0$ & Policy & \shortstack{Before query\\error (\%)} & \shortstack{After query\\error (\%)} & \shortstack{Before minus after\\{}[95\% CI], pp} \\", r"\midrule"]
    for protocol, n0 in [("Iso300", 300), ("Iso500", 500)]:
        for policy, label in labels:
            row = frame.loc[(protocol, policy)]
            lines.append(f"{n0} & {label} & {row.baseline_mean_pct:.3f} $\\pm$ {row.baseline_sd_pct:.3f} & {row.after_mean_pct:.3f} $\\pm$ {row.after_sd_pct:.3f} & ${row.net_gain_mean_pp:+.3f}\\;[{row.net_gain_ci95_low:.3f},{row.net_gain_ci95_high:.3f}]$ \\\\")
        if protocol == "Iso300":
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}",
              r"\smallskip\par\raggedright Errors are mean $\pm$ s.d. across ten seed means. Positive before-minus-after values mean that the acquired labels improve the initial model. The before-query model is shared by all four policies within each seed, allocation and rotation; its repeated table entries are not additional observations. More initial labels improve this common baseline, while the benefit of the subsequent acquired batch depends on the selection rule. These post hoc contrasts reuse the records in panels a--d; their complete nominal tests, budget changes and paired seed values are provided in Source Data.",
              r"\end{table}"]
    path.write_text(text + "\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--derived-dir", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    derived = args.derived_dir.expanduser().resolve() if args.derived_dir else output / "data/v13/support"
    extend(output, derived)
    print("Added paired support-update and deployment-timing analyses to Tables 45–46.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
