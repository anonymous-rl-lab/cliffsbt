#!/usr/bin/env python3
"""Complete-family small-sample sensitivity for the matched HIS7 factorial.

The prespecified paired-t analysis remains primary. Sign reversal of seed
differences is a sensitivity analysis under a symmetric null distribution;
this is not a treatment-randomization test or an unconditional causal test.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def holm(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    result = np.empty_like(values)
    result[order] = adjusted
    return result


def derive(output: Path) -> pd.DataFrame:
    source = ROOT / "data/v14/his7_factorial"
    differences = pd.read_csv(source / "primary_component_seed_differences.csv")
    primary = pd.read_csv(source / "primary_component_contrasts.csv")
    if len(primary) != 10 or len(differences) != 100:
        raise ValueError("The complete two-budget, ten-comparison family is required.")
    signs = np.asarray(list(product((-1., 1.), repeat=10)))
    records = []
    for _, row in primary.iterrows():
        selected = differences[(differences.n_total_initial == row.n_total_initial) &
                               (differences.contrast == row.contrast)].sort_values("seed")
        if len(selected) != 10 or selected.seed.nunique() != 10:
            raise ValueError("Each contrast requires all ten independent seed means.")
        delta = selected.difference_pp.to_numpy(dtype=float)
        observed = delta.mean()
        if not np.isclose(observed, row.mean_pp, rtol=1e-12, atol=1e-12):
            raise ValueError("Seed differences disagree with the primary estimate.")
        null_values = signs @ delta / len(delta)
        tail_count = int(np.count_nonzero(np.abs(null_values) >= abs(observed) - 1e-12))
        records.append(dict(n_total_initial=int(row.n_total_initial), contrast=row.contrast,
                            contrast_label=row.contrast_label, n_seeds=10, mean_pp=observed,
                            primary_t_holm_p=float(row.holm_p_10),
                            signflip_tail_count=tail_count, sign_patterns=len(signs),
                            signflip_two_sided_p=tail_count / len(signs)))
    frame = pd.DataFrame(records)
    frame["signflip_holm_p_10"] = holm(frame.signflip_two_sided_p.to_numpy())
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "component_sensitivity.csv", index=False, float_format="%.12g")
    metadata = dict(analysis="Sensitivity added after the primary matched factorial analysis",
                    unit="model seed; five rotations averaged before inference",
                    n_seeds=10, complete_family_size=10, sign_patterns=1024,
                    statistic="absolute mean paired difference", alternative="two-sided",
                    adjustment="Holm over all ten comparisons",
                    condition="Symmetry of independent seed differences under the null",
                    primary_analysis="Prespecified paired t tests with complete-family Holm adjustment",
                    interpretation="Sensitivity analysis; not randomized treatment assignment",
                    training_performed=False,
                    sources=["data/v14/his7_factorial/primary_component_seed_differences.csv",
                             "data/v14/his7_factorial/primary_component_contrasts.csv"])
    (output / "method.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return frame


def append_table(frame: pd.DataFrame, path: Path) -> None:
    text = path.read_text()
    marker = "% Component sensitivity section\n"
    if marker in text:
        text = text.split(marker, 1)[0]
    lines = [marker.rstrip(), r"\clearpage", r"\begin{table}[!htbp]\ContinuedFloat\centering",
             r"\caption[]{\textbf{Matched gate-by-occupancy factorial follow-up (continued).} "
             r"Sensitivity to the small-sample inference method. The paired $t$ analysis remains primary. "
             r"The sign-flip analysis enumerates all $2^{10}=1{,}024$ reversals of the ten seed-level differences "
             r"and applies Holm correction to the same complete ten-comparison family.}",
             r"\textbf{c. Complete-family inference sensitivity}\par\smallskip",
             r"\begin{tabular}{llrrr}\toprule",
             r"$N_0$ & Component contrast & Mean reduction (pp) & Paired $t$: Holm $p$ & Sign flip: Holm $p$ \\",
             r"\midrule"]
    for _, r in frame.iterrows():
        lines.append(f"{int(r.n_total_initial)} & {r.contrast_label} & {r.mean_pp:+.3f} & "
                     f"{r.primary_t_holm_p:.4g} & {r.signflip_holm_p_10:.4g} " + r"\\")
    lines.extend([r"\bottomrule\end{tabular}",
                  r"\smallskip\par\raggedright The sign-flip null assumes symmetric independent seed differences. "
                  r"The calculation measures sensitivity to this assumption and the finite permutation grid; "
                  r"it is not an unconditional treatment-randomization test. "
                  r"All comparisons use the same ten seed means as the primary analysis.", r"\end{table}"])
    path.write_text(text.rstrip() + "\n\n" + "\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--append-table", type=Path)
    args = parser.parse_args(argv)
    frame = derive(args.output_dir.resolve())
    if args.append_table:
        append_table(frame, args.append_table.resolve())
    print(f"Derived all {len(frame)} component sensitivity comparisons.")


if __name__ == "__main__":
    main()
