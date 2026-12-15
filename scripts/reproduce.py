#!/usr/bin/env python3
"""Single entry point for Generalization Cliffs reconstruction and experiments.

The quick workflow rebuilds publication outputs from supplied results and runs
fixed mathematical checks. Training is available only through named experiment
entries; each entry documents its own inputs and execution scope.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    print("Running:", script, *arguments, flush=True)
    environment = os.environ.copy()
    source_paths = [str(ROOT / "src"), str(ROOT)]
    if environment.get("PYTHONPATH"):
        source_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(source_paths)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def registry() -> list[dict]:
    result = []
    for path in sorted((ROOT / "docs").glob("experiment_entries_*.json")):
        data = json.loads(path.read_text(encoding='utf-8'))
        result.extend(data if isinstance(data, list) else data["entries"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("quick", "Rebuild all publication figures/tables and run fixed theory checks."),
        ("figures", "Rebuild publication figure pairs, ED tables and derived summaries."),
        ("tables", "Rebuild all SI tables, Notes 2–9 and complete local statistical families."),
        ("theory", "Run the fixed certificate groups and implemented acquisition-objective check."),
    ):
        item = commands.add_parser(name, help=description)
        item.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction")
        if name == "quick":
            item.add_argument("--verify", action="store_true",
                              help="Check the final generated outputs against the committed numerical and table-renderer references.")
    commands.add_parser("check", help="Verify all source hashes and publication mappings.")
    verify = commands.add_parser("verify", help="Verify an existing complete quick-run output directory.")
    verify.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction")
    listing = commands.add_parser("list", help="List available experiment entries and their scopes.")
    listing.add_argument("--json", action="store_true")
    experiment = commands.add_parser("experiment", help="Forward arguments to a named experiment entry.")
    experiment.add_argument("id", help="An identifier from the list command.")
    experiment.add_argument("arguments", nargs=argparse.REMAINDER,
                            help="Entry options; --help/--check are safe, --run explicitly executes.")
    arguments = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(arguments or ["quick"])
    started = time.monotonic()
    if args.command == "list":
        entries = registry()
        if args.json:
            print(json.dumps(entries, indent=2))
        else:
            for entry in entries:
                scope = entry.get("scope", "see entry documentation")
                print(f"{entry['id']:<35} {scope}")
            print("\nInspect an entry: python scripts/reproduce.py experiment ID --help")
        return 0
    if args.command == "experiment":
        matches = [entry for entry in registry() if entry["id"] == args.id]
        if len(matches) != 1:
            parser.error(f"Expected one entry for {args.id!r}; run the list command.")
        forwarded = args.arguments
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        run(matches[0]["script"], *matches[0].get("default_arguments", []), *(forwarded or ["--help"]))
        return 0
    if args.command == "check":
        run("scripts/verify_reproduction.py", "--sources-only")
        return 0
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "verify":
        run("scripts/verify_reproduction.py", "--output-dir", output,
            "--report", output / "verification.json")
        return 0
    if args.command == "quick":
        run("scripts/verify_reproduction.py", "--sources-only")
    if args.command in ("quick", "figures"):
        run("scripts/rebuild_figures.py", "--output-dir", output)
    if args.command == "tables":
        # Tables-only runs need the same corrected denominator and censoring
        # layer as figures. These commands analyse supplied records, not models.
        run("scripts/derive_v13_geometry_arrival.py", "--output-dir", output / "data/v13")
        run("scripts/derive_v13_warning.py", "--output-dir", output / "data/v13/warning")
        run("experiments/v9/_impl/compare_all_monitors.py", "--source-data", ROOT,
            "--output-dir", output / "data/v13/monitor")
        run("scripts/replay_frozen_gamma.py", "--output-dir", output)
    if args.command in ("quick", "tables"):
        run("scripts/rebuild_si_tables.py", "--output-dir", output)
    if args.command in ("quick", "theory"):
        run("examples/check_certificates.py", "--output", output / "theory/fixed_case_results.json")
        run("examples/check_selection_objective.py", "--output", output / "data/v13/selection_objective_check.json")
    if args.command in ("quick", "figures", "tables"):
        run("scripts/derive_v11_statistics.py", "--output-dir", output / "data/v11")
        run("scripts/derive_v12_statistics.py", "--output-dir", output / "data/v12")
        run("scripts/derive_v13_support.py", "--output-dir", output / "data/v13/support")
        run("scripts/build_v10_figures_and_tables.py", "--output-dir", output,
            "--derived-dir", output / "data/v11", "--derived-v12-dir", output / "data/v12")
        run("scripts/v13_publication_extension.py", "--output-dir", output,
            "--derived-dir", output / "data/v13/support")
        run("scripts/derive_v14_his7_factorial.py", "--output-dir", output / "data/v14/his7_factorial")
        run("scripts/build_v14_figures.py", "--output-dir", output)
        run("scripts/build_v14_table47.py", "--output-dir", output,
            "--derived-dir", output / "data/v14/his7_factorial")
        run("scripts/derive_v15_matched_formation.py", "--data-dir", ROOT / "data/v15/matched_formation",
            "--output-dir", output / "data/v15/matched_formation")
        run("scripts/build_v15_formation_displays.py", "--output-dir", output,
            "--derived-dir", output / "data/v15/matched_formation")
        run("scripts/derive_v15_component_sensitivity.py", "--output-dir", output / "data/v15/component_sensitivity",
            "--append-table", output / "si/sections/tables/v14_tab47_his7_factorial.tex")
        run("scripts/build_v16_figures.py", "--output-dir", output, "--input-dir", output)
        if args.command in ("quick", "figures"):
            run("scripts/build_his7_mechanism_figure.py", "--output-dir", output / "figures")
        # Apply presentation only after the last scientific table builder.
        # Main/ED and SI tables live under different output roots.
        run("scripts/format_v14_tables.py", output,
            "--report", output / "layout/main_table_layout.json")
        run("scripts/format_v14_tables.py", output / "si",
            "--report", output / "layout/si_table_layout.json")
        run("scripts/format_v16_flow.py", output, "--report", output / "layout/main_flow_layout.json")
        run("scripts/format_v16_flow.py", output / "si", "--report", output / "layout/si_flow_layout.json")
        run("scripts/finalize_publication_indices.py", "--output-dir", output)
    if args.command == "quick" and args.verify:
        run("scripts/run_v10_upgrades.py", "--verify-cached")
        # Verify only after every current figure, table and statistic is rebuilt.
        run("scripts/verify_reproduction.py", "--output-dir", output,
            "--report", output / "verification.json")
    print(f"Completed {args.command} in {time.monotonic()-started:.1f} s. Outputs: {output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
