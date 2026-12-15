#!/usr/bin/env python3
"""Portable v9 experiment entry points. Help/check never train or download.

Run from any working directory. Use --check to inspect input readiness, then
--run to execute the selected workflow. Outputs never replace publication data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
IMPL = Path(__file__).resolve().parent / "_impl"
DATA = REPO / "data"
DEPS = {
    "monitors": ["numpy", "pandas", "scipy", "matplotlib"],
    "gate": ["numpy", "pandas", "scipy", "sklearn", "torch", "threadpoolctl"],
    "gate-tables": ["numpy", "pandas", "scipy"],
    "protein-transfer": ["numpy", "pandas", "scipy", "sklearn", "torch", "pyarrow"],
    "protein-readouts": ["numpy", "pandas", "scipy", "sklearn", "torch", "pyarrow"],
    "protein-counts": ["numpy", "pandas", "pyarrow"],
}
IDENTIFICATION = {"rf": [301, 302, 303, 304, 305],
                  "his7": [31, 37, 41, 43, 47, 53, 59, 61, 67, 71]}
CONFIRMATION = {"rf": [331, 332, 333, 334, 335],
                "his7": [73, 79, 83, 89, 97, 101, 103, 107, 109, 113]}
PROTEIN_SEEDS = [31, 37, 41, 43, 47]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def path_arg(path):
    return str(Path(path).expanduser().resolve())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=list(DEPS), help="monitors/tables/counts reconstruct records; gate/transfer train; readouts reuses base predictions")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read-only dependency/input readiness; no training or download")
    mode.add_argument("--run", action="store_true", help="Execute the stated workflow and retain its generated results")
    p.add_argument("--output-dir", type=Path, help="Dedicated output directory; defaults under outputs/experiments/v9")
    p.add_argument("--source-data", type=Path, default=REPO, help="Root containing data/v5 for monitor aggregation")
    p.add_argument("--dataset", choices=["rf", "his7"], default="rf", help="Gate experiment dataset")
    p.add_argument("--phase", choices=["identification", "confirmation"], default="confirmation", help="Gate seed batch and declared primary policy")
    p.add_argument("--input-mode", choices=["frozen", "regenerate"], default="frozen", help="Gate: reuse supplied input arrays, or regenerate from RF generator/HIS7 assay")
    p.add_argument("--rf-cache", type=Path, default=DATA / "v9/inputs/rf/benchmark_arrays.npz")
    p.add_argument("--his7-cache", type=Path, default=DATA / "v9/inputs/his7/benchmark_arrays.npz")
    p.add_argument("--his7-input", type=Path, help="HIS7 measured parquet/CSV for regenerate mode")
    p.add_argument("--gate-root", type=Path, default=DATA / "v9/gate", help="Gate table input root containing results/ and confirmation/")
    p.add_argument("--raw-dir", type=Path, default=DATA / "external/proteingym", help="Explicit local ProteinGym parquet directory; nothing is downloaded")
    p.add_argument("--cache-dir", type=Path, help="For protein-readouts: directory with prediction_cache and transfer_metrics_reexecuted.csv")
    p.add_argument("--factorial-csv", type=Path, default=DATA / "v5/stage3_layernorm_2x2_and_k_decodability.csv")
    p.add_argument("--workers", type=int, default=1, help="Training worker count; workers>1 requires POSIX fork")
    p.add_argument("--seeds", type=str, help="Comma-separated custom training seeds; omission uses the stated published batch")
    p.add_argument("--smoke", action="store_true", help="Gate only: one-seed reduced execution, not the full published experiment")
    return p


def configuration(a):
    issues = []
    if a.workers < 1:
        issues.append("--workers must be at least one")
    if a.smoke and a.task != "gate":
        issues.append("--smoke is supported only for gate")
    seeds = None
    if a.task == "gate":
        seeds = (IDENTIFICATION if a.phase == "identification" else CONFIRMATION)[a.dataset]
    elif a.task in {"protein-transfer", "protein-readouts"}:
        seeds = PROTEIN_SEEDS
    if a.seeds:
        try:
            seeds = [int(x) for x in a.seeds.split(",")]
            if not seeds or len(seeds) != len(set(seeds)):
                raise ValueError("unique seeds required")
        except ValueError:
            issues.append("--seeds must contain unique comma-separated integers")
    if a.task == "protein-readouts" and seeds != PROTEIN_SEEDS:
        issues.append("The complete readout reconstruction uses the fixed five protein seeds")
    if a.task in {"monitors", "gate-tables", "protein-counts"} and a.seeds:
        issues.append("This reconstruction task has no adjustable training seed set")
    default = a.task + ("_" + a.phase if a.task == "gate" else "")
    output = (a.output_dir or REPO / "outputs/experiments/v9" / default).expanduser().resolve()
    for root in [DATA, REPO / "src", REPO / "experiments", REPO / "docs", REPO / "scripts", REPO / "tables", REPO / "vendor"]:
        if output == root or root in output.parents:
            issues.append("Output must be outside source/reference directories: " + str(root))
    if output == REPO or output in REPO.parents:
        issues.append("Choose a dedicated output directory, not the repository root or an ancestor")
    raw = a.raw_dir.expanduser().resolve()
    if output == raw or raw in output.parents:
        issues.append("Output must not overwrite the raw-input directory")
    return output, raw, seeds, issues


def commands_and_inputs(a, output, raw, seeds):
    scripts, inputs, commands = [], [], []
    py = sys.executable
    if a.task == "monitors":
        f = IMPL / "compare_all_monitors.py"; scripts.append(f)
        for name in ["stage2_pre_outcome_regime_master_summary.csv", "stage2_controlled_2x2_phcm_vs_tail.csv",
                     "stage2_rf_eulerian_warning.csv", "stage2_avgfp_raw_softmax_regime_warning.csv",
                     "stage2_blind_holdout_confirmation.csv"]:
            inputs.append(a.source_data.expanduser().resolve() / "data/v5" / name)
        commands.append([py, str(f), "--source-data", path_arg(a.source_data), "--output-dir", str(output)])
    elif a.task == "gate-tables":
        f = IMPL / "build_gate_tables.py"; scripts.append(f)
        gate_root = a.gate_root.expanduser().resolve()
        for stage in ["results", "confirmation"]:
            for dataset in ["rf", "his7"]:
                inputs.append(gate_root / stage / dataset / "rows.csv")
                seeds_for_table = (IDENTIFICATION if stage == "results" else CONFIRMATION)[dataset]
                inputs += [gate_root / stage / dataset / f"seed_{s}" / "selection_records.json" for s in seeds_for_table]
        commands.append([py, str(f), "--root", str(gate_root), "--out", str(output)])
    elif a.task == "gate":
        f = IMPL / "run_gate_identification.py"; scripts.append(f)
        scripts += [REPO / "experiments/reproduction/_impl" / n for n in
                    ["run_waveform_2d_phase_diagram.py", "run_stage3_genetics_2x2_decodability_and_rotated_his7.py"]]
        command = [py, str(f), "--repo", str(REPO), "--dataset", a.dataset, "--out", str(output),
                   "--workers", str(a.workers), "--seeds", ",".join(map(str, seeds)),
                   "--primary", "Full" if a.phase == "identification" else "Support_only"]
        if a.input_mode == "frozen":
            cache = (a.rf_cache if a.dataset == "rf" else a.his7_cache).expanduser().resolve()
            inputs.append(cache)
            command += ["--rf-cache" if a.dataset == "rf" else "--his7-cache", str(cache)]
            if a.dataset == "his7":
                inputs += [cache.parent / "substitutions.json", cache.parent / "run_manifest.json"]
        elif a.dataset == "his7":
            assay = (a.his7_input or raw / "proteingym_dms_HIS7.parquet").expanduser().resolve()
            inputs.append(assay); command += ["--his7-input", str(assay)]
        if a.smoke:
            command.append("--smoke")
        commands.append(command)
    elif a.task in {"protein-transfer", "protein-readouts"}:
        inputs += [raw / "proteingym_dms_avGFP.parquet", raw / "proteingym_dms_AAV2.parquet"]
        scripts.append(REPO / "experiments/reproduction/_impl/run_stage3_genetics_2x2_decodability_and_rotated_his7.py")
        f = IMPL / "reexecute_transfer_with_cohorts.py"; scripts.append(f)
        replay = IMPL / "complete_transfer_records.py"; scripts.append(replay)
        if a.task == "protein-transfer":
            commands.append([py, str(f), "--repo", str(REPO), "--raw-dir", str(raw), "--out-dir", str(output),
                             "--workers", str(a.workers), "--seeds", *map(str, seeds)])
            if seeds == PROTEIN_SEEDS:
                commands.append([py, str(replay), "--repo", str(REPO), "--raw-dir", str(raw), "--out-dir", str(output)])
        else:
            cache = (a.cache_dir or REPO / "outputs/experiments/v9/protein-transfer").expanduser().resolve()
            inputs += [cache / "transfer_metrics_reexecuted.csv"]
            for dms in ["GFP_AEQVI_Sarkisyan_2016", "CAPSD_AAV2S_Sinai_2021"]:
                inputs += [cache / "prediction_cache" / f"{dms}_seed{s}.npz" for s in PROTEIN_SEEDS]
            commands.append([py, str(replay), "--repo", str(REPO), "--raw-dir", str(raw), "--out-dir", str(output), "--cache-dir", str(cache)])
    else:
        f = IMPL / "recover_protein_counts.py"; scripts.append(f)
        inputs += [raw / f"proteingym_dms_{name}.parquet" for name in ["avGFP", "AAV2", "GB1", "cgreGFP"]]
        inputs.append(a.factorial_csv.expanduser().resolve())
        commands.append([py, str(f), "--raw-dir", str(raw), "--out-dir", str(output), "--factorial-csv", path_arg(a.factorial_csv)])
    return commands, inputs, scripts


def main(argv=None):
    p = parser(); a = p.parse_args(argv)
    if not (a.check or a.run):
        p.print_help(); return 0
    output, raw, seeds, issues = configuration(a)
    commands, inputs, scripts = commands_and_inputs(a, output, raw, seeds)
    dependencies = []
    names = list(DEPS[a.task])
    if a.task == "gate" and a.dataset == "his7" and a.input_mode == "regenerate":
        assay = a.his7_input or raw / "proteingym_dms_HIS7.parquet"
        if assay.suffix.lower() in {"parquet", ".parquet"}:
            names.append("pyarrow")
    for name in names:
        available = importlib.util.find_spec(name) is not None
        dist = "scikit-learn" if name == "sklearn" else name
        try:
            version = importlib.metadata.version(dist) if available else None
        except importlib.metadata.PackageNotFoundError:
            version = None
        dependencies.append({"module": name, "available": available, "version": version})
        if not available:
            issues.append("Missing optional dependency: " + name)
    if a.task in {"gate", "protein-transfer"} and a.workers > 1 and "fork" not in multiprocessing.get_all_start_methods():
        issues.append("workers>1 uses POSIX fork; select --workers 1 or use Linux/WSL")
    input_info = []
    for path in inputs:
        available = path.is_file() and path.stat().st_size > 0
        input_info.append({"path": str(path), "available": available, "size_bytes": path.stat().st_size if available else None})
        if not available:
            issues.append("Required input absent: " + str(path))
    import ast
    source_info = []
    for path in scripts:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            source_info.append({"path": str(path.relative_to(REPO)), "sha256": sha(path), "syntax": "ok"})
        except (OSError, SyntaxError) as exc:
            issues.append("Implementation unavailable or invalid: " + str(path) + ": " + str(exc))
    report = {"task": a.task, "status": "ready" if not issues else "not_ready",
              "check_scope": "dependency presence, source syntax and input-file presence; no model execution",
              "training_executed": False, "downloads": False, "output_dir": str(output), "seeds": seeds,
              "custom_seeds": bool(a.seeds), "dependencies": dependencies, "inputs": input_info,
              "sources": source_info, "commands": commands, "issues": issues}
    print(json.dumps(report, indent=2))
    if issues:
        return 2
    if a.check:
        return 0
    output.mkdir(parents=True, exist_ok=True)
    tag = a.task + ("_" + a.dataset if a.task == "gate" else "")
    destination = output / (tag + "_entry_manifest.json")
    record = {"entry_readiness": report, "status": "running", "python": platform.python_version(),
              "platform": platform.platform(), "started_utc": datetime.now(timezone.utc).isoformat(),
              "execution_scope": {"monitors": "existing-record aggregation",
                                  "gate-tables": "existing-record aggregation",
                                  "gate": "selection and base-model training",
                                  "protein-transfer": "base-model training and transfer-readout fitting",
                                  "protein-readouts": "transfer-readout fitting from fixed base predictions",
                                  "protein-counts": "raw-assay denominator reconstruction"}[a.task],
              "input_hashes": {str(path): sha(path) for path in inputs}, "steps_completed": 0}
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[key] = "1"
    def save():
        destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    save()
    try:
        for command in commands:
            subprocess.run(command, cwd=REPO, env=env, check=True)
            record["steps_completed"] += 1
        record["status"] = "completed"
    except BaseException as exc:
        record["status"] = "failed"; record["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat(); save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
