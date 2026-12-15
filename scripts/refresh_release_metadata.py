#!/usr/bin/env python3
"""Refresh the repository hashes after inspecting a release.

The paper PDF fingerprints and cell signatures are external reference values.
This command reads them; the ordinary reconstruction never rewrites them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

from verify_reproduction import compare_csv, compare_json_values, table_signature, verify_displays

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
            ".mypy_cache", "build", "dist", "outputs"}


def digest(file: Path):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_json(file: Path):
    return json.loads(file.read_text(encoding="utf-8"))


def write_json(file: Path, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def packaged_files(directory):
    for file in sorted(directory.rglob("*")):
        parts = file.relative_to(ROOT).parts
        if (file.is_file() and not EXCLUDED.intersection(parts)
                and not any(p.endswith(".egg-info") for p in parts)
                and file.name != ".DS_Store" and file.suffix not in {".pyc", ".pyo"}):
            yield file


def refresh_file_manifest():
    manifest = ROOT / "FILE_MANIFEST.sha256"
    lines = (f"{digest(f)}  {f.relative_to(ROOT).as_posix()}\n" for f in packaged_files(ROOT) if f != manifest)
    manifest.write_text("".join(lines), encoding="utf-8")


def refresh_sources():
    source = ROOT / "manifest_sources.json"
    recorded = {r["published_path"]: r for r in read_json(source)}
    records = []
    for directory in ("archive", "data", "reproduce/si_notes"):
        for file in packaged_files(ROOT / directory):
            name = file.relative_to(ROOT).as_posix()
            row = recorded.get(name, {"published_path": name, "source_archive": "Included reproduction inputs",
                                      "source_path": name, "status": "Supplied input or provenance record"})
            records.append({**row, "bytes": file.stat().st_size, "sha256": digest(file)})
    mappings = ROOT / "manifest.csv"
    with mappings.open(encoding="utf-8", newline="") as handle:
        links = list(csv.DictReader(handle))
    pairs = [(row["asset"], row["source_path"]) for row in links]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate asset–source link")
    for row in links:
        row["sha256"] = digest(ROOT / row["source_path"])
    index = ROOT / "manifest.json"
    metadata = read_json(index)
    metadata["asset_source_map"] = links
    for row in metadata["derived_tables"]:
        row["sha256"] = digest(ROOT / row["path"])
        for name in row.get("inputs", []):
            if not (ROOT / name).is_file():
                raise FileNotFoundError(name)
    provenance = ROOT / "reproduce/builder_provenance.json"
    builders = read_json(provenance)
    for row in builders:
        row["repository_sha256"] = digest(ROOT / row["script"])
    write_json(provenance, builders)
    write_json(source, records)
    with mappings.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["asset", "source_path", "sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(links)
    write_json(index, metadata)


def refresh_expected(output, paper, approvals):
    # The historical table fragments preserve the renderer's full byte-level
    # contract. The current paper may use different filenames and captions.
    displays = read_json(ROOT / "reproduce/display_validation.json")
    for figure, info in displays["figures"].items():
        if digest(paper / "figures" / (figure + ".pdf")) != info["paper_pdf_sha256"]:
            raise ValueError(f"Unexpected manuscript figure: {figure}")
    for item in displays["tables"]:
        if table_signature(paper / item["paper"]) != item["signature"]:
            raise ValueError(f"Unexpected manuscript table: {item['paper']}")
    figures, tables = verify_displays(output, list(displays["figures"]))
    failures = [entry for entry in [*figures, *tables] if not entry["passed"]]
    if failures:
        raise ValueError(f"Publication displays differ from the manuscript: {failures}")
    path = ROOT / "reproduce/expected_outputs.json"
    expected = read_json(path)
    edits = []
    for entry in expected["files"]:
        name = entry["path"]
        generated, reference = output / name, ROOT / entry["reference"]
        before, after = digest(reference), digest(generated)
        if before != entry["sha256"]:
            raise ValueError(f"Changed reference: {entry['reference']}")
        if before == after:
            continue
        if generated.suffix == ".csv":
            equal, _ = compare_csv(reference, generated)
        elif generated.suffix == ".json":
            equal, _ = compare_json_values(read_json(reference), read_json(generated))
        else:
            equal = False
        if equal:
            continue
        approval = approvals.get(name, {})
        if not (approval.get("old_sha256") == before and approval.get("new_sha256") == after
                and approval.get("reason")):
            raise ValueError(f"Output changed; inspect the two files and record exact hashes and reason: {name}")
        edits.append((generated, reference))
        entry["sha256"] = after
    for generated, reference in edits:
        shutil.copy2(generated, reference)
    write_json(path, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sources-only", action="store_true")
    mode.add_argument("--file-manifest-only", action="store_true")
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--paper-latex", type=Path)
    parser.add_argument("--approved-reference-changes", type=Path)
    args = parser.parse_args()
    if not args.file_manifest_only:
        if not args.sources_only:
            if args.reference_output is None or args.paper_latex is None:
                parser.error("Full refresh requires --reference-output and --paper-latex")
            approvals = read_json(args.approved_reference_changes) if args.approved_reference_changes else {}
            refresh_expected(args.reference_output, args.paper_latex, approvals)
        refresh_sources()
    refresh_file_manifest()


if __name__ == "__main__":
    main()
