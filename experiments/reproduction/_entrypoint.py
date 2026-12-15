"""Safe CLI plumbing for supplied experiment generators.

This module uses only the standard library. Numerical packages and training
implementations are imported only after an explicit --run passes preflight.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys

from _common import REPO_ROOT, RunConfig


def _entry(entry_id):
    catalog = json.loads((REPO_ROOT / "docs" / "experiment_entries_v6.json").read_text(encoding="utf-8"))
    return next(item for item in catalog["entries"] if item["id"] == entry_id)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight(entry, config):
    """Check syntax, availability and paths; do not train, read data rows or write files."""
    issues, dependencies, inputs, sources = [], [], [], []
    for module_name in entry["dependencies"]:
        found = importlib.util.find_spec(module_name) is not None
        try:
            version = importlib.metadata.version(module_name) if found else None
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        dependencies.append({"module": module_name, "available": found, "version": version})
        if not found:
            issues.append("Missing dependency: " + module_name + "; install the repository experiments extra.")
    for relative in [entry["script"], *entry["static_sources"]]:
        path = REPO_ROOT / relative
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            sources.append({"path": relative, "syntax": "ok", "sha256": _sha256(path)})
        except (OSError, SyntaxError) as exc:
            issues.append("Source unavailable or invalid: " + relative + ": " + str(exc))
    if entry["requires_fork"] and "fork" not in multiprocessing.get_all_start_methods():
        issues.append("This supplied shared-array experiment requires the POSIX fork start method; use Linux/WSL.")
    if sys.version_info < (3, 10):
        issues.append("Python 3.10 or newer is required.")
    for requirement in entry["required_inputs"]:
        selector = requirement["config"]
        if selector == "data_root":
            paths = sorted(config.data_root.glob(requirement["relative_pattern"]))
            good = bool(paths) and all(path.is_file() and path.stat().st_size > 0 for path in paths)
            item = {"kind": requirement["kind"], "pattern": str(config.data_root / requirement["relative_pattern"]), "file_count": len(paths), "available": good, "content_validation": "not_read_by_check", "required_datasets": requirement["datasets"], "required_columns": requirement["required_columns"]}
            if not good:
                issues.append("Missing external ProteinGym parquet shards. See docs/EXPERIMENTS_V6.md; this entry never downloads inputs.")
        elif selector == "development_results":
            missing = [name for name in requirement["files"] if not (config.development_results / name).is_file()]
            item = {"kind": requirement["kind"], "path": str(config.development_results), "missing_files": missing, "available": not missing}
            if missing:
                issues.append("Development results missing: " + ", ".join(missing))
        elif selector == "cure_cache":
            good = config.cure_cache.is_file() and config.cure_cache.stat().st_size > 0
            item = {"kind": requirement["kind"], "path": str(config.cure_cache), "available": good, "content_validation": "not_read_by_check"}
            if not good:
                issues.append("Missing attributed CURE summary cache: " + str(config.cure_cache))
        else:
            raise ValueError("Unknown input configuration: " + selector)
        inputs.append(item)
    protected = [REPO_ROOT / "data", REPO_ROOT / "src", REPO_ROOT / "vendor", REPO_ROOT / "experiments", REPO_ROOT / "docs", config.data_root, config.development_results]
    resolved_output = config.output_dir.resolve()
    for protected_path in protected:
        protected_path = protected_path.resolve()
        if resolved_output == protected_path or protected_path in resolved_output.parents:
            issues.append("Output directory must not overwrite source or input data: " + str(protected_path))
            break
    # Also prevent using the repository root or an ancestor as the output folder.
    if resolved_output == REPO_ROOT or resolved_output in REPO_ROOT.parents:
        issues.append("Choose a dedicated experiment output directory, not the repository root or an ancestor.")
    return {"entry_id": entry["id"], "status": "ready_to_run" if not issues else "not_ready", "check_scope": "syntax_dependency_presence_and_input_file_presence_only", "training_executed": False, "numerical_reproduction": "not_rerun", "dependencies": dependencies, "inputs": inputs, "sources": sources, "output_directory": str(config.output_dir), "issues": issues}


def dispatch(entry_id, argv=None):
    entry = _entry(entry_id)
    parser = argparse.ArgumentParser(description=entry["title"] + ". Training is opt-in; --help and --check never train or download.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Print a read-only readiness report; exit 2 when dependencies/inputs are missing.")
    mode.add_argument("--run", action="store_true", help="Execute the supplied full experiment with its fixed seeds and parameters; may take substantial time.")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "external", help="External raw-input directory; ProteinGym files live in its proteingym subdirectory.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / entry["output_directory"], help="Dedicated output directory, separate from all source and input data.")
    parser.add_argument("--development-results", type=Path, default=REPO_ROOT / "data" / "v5", help="Read-only development outputs used by the held-out combined summary.")
    parser.add_argument("--cure-cache", type=Path, default=REPO_ROOT / "data" / "cached" / "original" / "cure" / "reconstructed_paths.json.gz", help="Attributed CURE summary cache for the development entry; never raw images.")
    parser.add_argument("--force-all", action="store_true", help="For the LN-by-k entry, recompute its factorial instead of using an existing CSV in the selected output directory.")
    args = parser.parse_args(argv)
    if not args.check and not args.run:
        parser.print_help()
        return 0
    config = RunConfig(args.data_root.expanduser().resolve(), args.output_dir.expanduser().resolve(), args.development_results.expanduser().resolve(), args.cure_cache.expanduser().resolve(), args.force_all)
    report = preflight(entry, config)
    if args.check or report["issues"]:
        print(json.dumps(report, indent=2))
    if report["issues"]:
        return 2
    if args.check:
        return 0
    # No numerical code is imported before this explicit execution boundary.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_threads(1)
    for path in (REPO_ROOT, REPO_ROOT / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / "run_manifest.json"
    input_sources = []
    for input_item in report["inputs"]:
        if input_item["kind"] == "external_raw":
            for path in sorted((config.data_root / "proteingym").glob("proteingym_dms_*.parquet")):
                input_sources.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
        elif "path" in input_item and Path(input_item["path"]).is_file():
            input_sources.append({"path": input_item["path"], "sha256": _sha256(Path(input_item["path"]))})
        elif input_item["kind"] == "archived_results":
            for name in next(item["files"] for item in entry["required_inputs"] if item["config"] == "development_results"):
                path = config.development_results / name
                input_sources.append({"path": str(path), "sha256": _sha256(path)})
    manifest = {"entry_id": entry_id, "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "platform": platform.platform(), "source_sha256": entry["source_sha256"], "configuration": {"data_root": str(config.data_root), "output_dir": str(config.output_dir), "development_results": str(config.development_results), "cure_cache": str(config.cure_cache), "force_all": config.force_all}, "readiness_report": report, "input_file_hashes": input_sources, "status": "running", "numerical_match_to_archive": "not_evaluated"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        implementation = importlib.import_module(entry["implementation"])
        implementation.run(config)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    else:
        manifest["status"] = "completed_execution"
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0
