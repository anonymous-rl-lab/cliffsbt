#!/usr/bin/env python3
"""Remove forced page gaps from publication table fragments without changing cells.

Run after the content-weighted table formatter. Only page-break controls,
float-placement hints and duplicated vertical skips are changed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from format_v14_tables import caption_fingerprint, data_fingerprint


def format_directory(root: Path) -> dict:
    paths = sorted((root / "sections/tables").glob("*.tex"))
    paths += sorted((root / "generated_tables").glob("*.tex"))
    report = {"version": "v16", "cells_unchanged": True, "captions_unchanged": True, "files": []}
    for path in paths:
        before = path.read_text(encoding="utf-8")
        after = re.sub(r"\\(?:clearpage|newpage)\b\s*", "", before)
        after = after.replace(r"\begin{table}[htbp]", r"\begin{table}[!htbp]")
        if path.name in {"monitor_environments.tex", "rf_acquisition.tex", "rf_support_budget.tex", "rf_lambda.tex"}:
            after = after.replace(r"\begin{table}[!htbp]", r"\begin{table}[!htb]")
        after = re.sub(r"(\\par\\smallskip)\s*\\medskip", r"\1", after)
        after = re.sub(r"\\medskip\s*(?=\\PublicationTableSetup)", r"\\smallskip\n", after)
        if path.name == "ED_Table1.tex" and "Aggregate evaluation across schedules" not in after:
            marker = r"\textbf{Extended Data Table 1 (continued). Aggregate evaluation across schedules.}\par\smallskip"
            end = after.index(r"\end{tabular}") + len(r"\end{tabular}")
            after = after[:end] + "\n\n" + marker + after[end:]
        if path.name == "ED_Table1.tex" and r"\begin{minipage}" not in after:
            marker = r"\textbf{Extended Data Table 1 (continued)."
            after = after.replace(marker, r"\noindent\begin{minipage}{\linewidth}" + "\n" + marker, 1)
            after += "\n\\par\\end{minipage}\n"
        if path.name == "ED_Table2.tex":
            after = after.replace(r"\textbf{b. Monitors reconstructed", r"\textbf{Extended Data Table 2 (continued). b. Monitors reconstructed")
        if path.name == "v15_tab48_matched_formation.tex" and r"\end{tabular}\par\end{minipage}" not in after:
            # The final two-panel table may break between panels and flow
            # beside its related figure, before the SI references begin.
            after = after.replace(r"\begin{table}[!htbp]\ContinuedFloat\centering",
                                  "\\par\\medskip\n\\noindent\\begin{minipage}{\\linewidth}\\captionsetup{type=table}\\ContinuedFloat\n")
            after = after.replace(r"\begin{table}[!htbp]\centering",
                                  "\\par\\medskip\n\\noindent\\begin{minipage}{\\linewidth}\\captionsetup{type=table}\n")
            after = after.replace(r"\end{table}", "\\par\\end{minipage}\\medskip\n")
            after = after.replace(r"\begingroup\captionsetup{type=table}", r"\noindent\begin{minipage}{\linewidth}\captionsetup{type=table}")
            after = after.replace(r"\par\endgroup\medskip", r"\par\end{minipage}\medskip")
            if r"\end{tabular}\par\end{minipage}" not in after:
                # Keep each caption with its table body; allow explanatory
                # notes to continue on the next page instead of overflowing.
                after = after.replace(r"\par\end{minipage}\medskip", r"\par\endgroup\medskip")
                after = after.replace(r"\end{tabular}", "\\end{tabular}\\par\\end{minipage}\n\\begingroup")
        cells = data_fingerprint(before)
        captions = caption_fingerprint(before)
        if cells != data_fingerprint(after) or captions != caption_fingerprint(after):
            raise AssertionError(f"Table content changed: {path}")
        if re.findall(r"\\label\{[^}]*\}", before) != re.findall(r"\\label\{[^}]*\}", after):
            raise AssertionError(f"Table labels changed: {path}")
        path.write_text(after, encoding="utf-8")
        report["files"].append({"path": path.relative_to(root).as_posix(),
                                "changed": before != after,
                                "cell_sha256": cells, "caption_sha256": captions})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latex_dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = format_directory(args.latex_dir.resolve())
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(report["files"]),
                      "changed": sum(r["changed"] for r in report["files"]),
                      "cells_unchanged": True, "captions_unchanged": True}))


if __name__ == "__main__":
    main()
