#!/usr/bin/env python3
"""Build the complete matched HIS7 factorial table from derived seed statistics.

The layout formatter runs after this builder. No recorded means, comparisons,
policy rows or non-significant results are omitted.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "v14_tab47_his7_factorial.tex"


def build(output: Path, derived: Path) -> Path:
    policies = pd.read_csv(derived / "policy_summary.csv")
    primary = pd.read_csv(derived / "primary_component_contrasts.csv")
    if len(policies) != 8 or len(primary) != 10:
        raise ValueError("Table 47 requires all eight policy means and ten planned contrasts.")
    if not (policies.n_seeds.eq(10).all() and primary.n_seeds.eq(10).all()):
        raise ValueError("Table 47 requires ten seed-level means, after rotation averaging.")
    lines = [
        r"\begin{table}[!htbp]\centering",
        r"\caption{\textbf{Matched gate-by-occupancy factorial follow-up in the HIS7 measured landscape.} "
        r"Two initially empty blocks are retained at both $N_0=300$ and $N_0=500$, with a fixed $B=48$ query budget and class balance. "
        r"The total-count gate or actual-local-support gate is crossed with a uniform or actual occupancy prior. "
        r"All four policies share the initial model, candidate pool and test set within each seed and rotation. "
        r"Five cyclic rotations are averaged within each of ten previously studied seeds; the follow-up is conditional on this assay and seed set. "
        r"These four-arm outcomes estimate component effects; Supplementary Table 46 reports the full support-allocation grid.}\label{tab:s47}",
        r"\textbf{a. Policy outcomes and query allocation}\par\smallskip",
        r"\begin{tabular}{llrrrr}\toprule",
        r"$N_0$ & Gate; occupancy prior & Before query (\%) & After query (\%) & Update benefit [95\% CI], pp & Queries from empty blocks (\%) \\",
        r"\midrule",
    ]
    for _, r in policies.iterrows():
        label = r.policy_label.replace("; ", "; ")
        lines.append(
            f"{int(r.n_total_initial)} & {label} & "
            f"{r.baseline_mean_pct:.3f} $\\pm$ {r.baseline_sd_pct:.3f} & "
            f"{r.after_mean_pct:.3f} $\\pm$ {r.after_sd_pct:.3f} & "
            f"{r.net_gain_mean_pp:+.3f} [{r.net_gain_ci95_low:+.3f}, {r.net_gain_ci95_high:+.3f}] & "
            f"{r.empty_block_query_pct_mean:.2f} $\\pm$ {r.empty_block_query_pct_sd:.2f} " + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Errors and query fractions are mean $\pm$ seed s.d. "
        r"Update benefit is initial minus post-query error on the shared test set; intervals use ten seed-level differences. "
        r"Query fractions divide the number of acquired variants from initially empty blocks by 48, not by the number of blocks.",
        r"\end{table}\clearpage",
        r"\begin{table}[!htbp]\ContinuedFloat\centering",
        r"\caption[]{\textbf{Matched gate-by-occupancy factorial follow-up (continued).} "
        r"The complete primary family comprises four simple component effects and one interaction at each initial total. "
        r"All ten tests are retained. Two-sided paired $t$ tests use ten seed means. "
        r"Benjamini--Hochberg $q$ and Holm-adjusted $p$ values each use the complete ten-test family.}",
        r"\textbf{b. Planned component contrasts}\par\smallskip",
        r"\begin{tabular}{llrrrr}\toprule",
        r"$N_0$ & Component contrast & Error reduction [95\% CI], pp & Nominal $p$ & BH $q$ & Holm $p$ \\",
        r"\midrule",
    ])
    for _, r in primary.iterrows():
        lines.append(
            f"{int(r.n_total_initial)} & {r.contrast_label} & "
            f"{r.mean_pp:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] & "
            f"{r.nominal_two_sided_p:.3g} & {r.bh_q_10:.3g} & {r.holm_p_10:.3g} " + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Positive simple effects denote error reduction after replacing the global gate with the local gate, "
        r"or the uniform occupancy prior with the actual prior, while holding the other factor fixed. "
        r"The interaction is $(G_U-L_U)-(G_A-L_A)$: positive values mean the local-gate benefit is larger under the uniform prior. "
        r"The combined diagonal contrast, selection identities, regional errors and secondary update tests remain available in Source Data; "
        r"all summaries reuse the matched cases defined above.",
        r"\end{table}",
    ])
    path = output / "si/sections/tables" / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--derived-dir", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    derived = args.derived_dir.resolve() if args.derived_dir else output / "data/v14/his7_factorial"
    print(build(output, derived))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
