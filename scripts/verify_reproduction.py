#!/usr/bin/env python3
"""Verify supplied inputs and deterministic Generalization Cliffs reconstruction.

This checks source integrity, aggregation and numerical output agreement. It
does not retrain a model or validate the scientific assumptions of a bound.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources() -> dict:
    sources = json.loads((ROOT / "manifest_sources.json").read_text(encoding='utf-8'))
    failures = []
    for record in sources:
        path = ROOT / record["published_path"]
        if not path.is_file():
            failures.append({"file": record["published_path"], "reason": "missing"})
        elif digest(path) != record["sha256"]:
            failures.append({"file": record["published_path"], "reason": "sha256 mismatch"})
    with (ROOT / "manifest.csv").open(newline="") as handle:
        mappings = list(csv.DictReader(handle))
    for row in mappings:
        path = ROOT / row["source_path"]
        if not path.is_file() or digest(path) != row["sha256"]:
            failures.append({"asset": row["asset"], "file": row["source_path"],
                             "reason": "asset mapping mismatch"})
    seen = [record["published_path"] for record in sources]
    if len(set(seen)) != len(seen):
        failures.append({"reason": "duplicate source-manifest destination"})
    return {"passed": not failures, "source_files": len(sources),
            "asset_source_links": len(mappings), "failures": failures}


def compare_csv(reference: Path, generated: Path) -> tuple[bool, str]:
    """Keep row/column identities; allow only tiny numeric-library drift."""
    import numpy as np
    import pandas as pd

    left, right = pd.read_csv(reference), pd.read_csv(generated)
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        return False, "shape or column order differs"
    for column in left.columns:
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9,
                               atol=1e-12, equal_nan=True):
                return False, f"numeric values differ in {column}"
        elif not a.fillna("<NA>").astype(str).equals(b.fillna("<NA>").astype(str)):
            return False, f"labels or ordering differ in {column}"
    return True, "numeric agreement within rtol=1e-9, atol=1e-12"


def compare_json_values(left, right, path: str = "$") -> tuple[bool, str]:
    """Preserve structure and labels, allowing small floating-point library drift.

    Booleans and integer identities are exact. Only comparisons involving a
    floating-point value use the same tolerance as numerical CSV columns.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return (type(left) is type(right) and left == right, path)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, int) and isinstance(right, int):
            return left == right, path
        if math.isnan(left) or math.isnan(right):
            return math.isnan(left) and math.isnan(right), path
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12), path
    if type(left) is not type(right):
        return False, path + " (type)"
    if isinstance(left, dict):
        if set(left) != set(right):
            return False, path + " (keys)"
        for key in left:
            ok, where = compare_json_values(left[key], right[key], f"{path}.{key}")
            if not ok:
                return False, where
        return True, path
    if isinstance(left, list):
        if len(left) != len(right):
            return False, path + " (length)"
        for index, (a, b) in enumerate(zip(left, right)):
            ok, where = compare_json_values(a, b, f"{path}[{index}]")
            if not ok:
                return False, where
        return True, path
    return left == right, path


def figure_signature(path: Path) -> dict:
    """Identify the visible display independently of PDF dates and PNG encoding."""
    if path.suffix == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            if doc.page_count != 1:
                raise ValueError("a publication figure must have one page")
            page = doc[0]
            signature = {"page_points": list(page.rect),
                         "text_sha256": hashlib.sha256(page.get_text().encode("utf-8")).hexdigest()}
            for dpi in (72, 144):
                image = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                signature[f"rgb_{dpi}dpi_sha256"] = hashlib.sha256(image.samples_mv).hexdigest()
            return signature

    from PIL import Image

    with Image.open(path) as image:
        if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("a figure export must be a single PNG image")
        return {"size_pixels": list(image.size),
                "rgba_sha256": hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()}


def table_signature(path: Path) -> dict:
    """Identify ordered headers and cell rows, ignoring indentation and pagination."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [" ".join(line.split()) for line in lines
            if not line.startswith("%") and "&" in line and r"\\" in line]
    return {"rows": len(rows),
            "cells_sha256": hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()}


def verify_displays(output_dir: Path, figure_names: list[str]) -> tuple[list, list]:
    reference = json.loads((ROOT / "reproduce/display_validation.json").read_text(encoding="utf-8"))
    if set(reference["figures"]) != set(figure_names):
        raise ValueError("figure names differ between the numeric and paper-display manifests")
    figures = []
    for name in figure_names:
        for extension in ("pdf", "png"):
            relative = f"figures/{name}.{extension}"
            expected = reference["figures"][name][extension]
            result = {"file": relative, "passed": False}
            try:
                actual = figure_signature(output_dir / relative)
                differences = [key for key in expected if actual.get(key) != expected[key]]
                if differences:
                    result["reason"] = "v18 figure differs: " + ", ".join(differences)
                else:
                    result.update(passed=True, agreement="v18 visible figure signature")
            except (OSError, ValueError, RuntimeError) as error:
                result["reason"] = str(error)
            figures.append(result)

    tables = []
    for record in reference["tables"]:
        result = {"file": record["generated"], "paper": record["paper"], "passed": False}
        path = output_dir / record["generated"]
        if path.is_file() and table_signature(path) == record["signature"]:
            result.update(passed=True, rows=record["signature"]["rows"])
        else:
            result["reason"] = "v18 table is missing or ordered headers or cell rows differ"
        tables.append(result)
    return figures, tables


def verify_outputs(output_dir: Path) -> dict:
    manifest = json.loads((ROOT / "reproduce/expected_outputs.json").read_text(encoding='utf-8'))
    results, failures = [], []
    for record in manifest["files"]:
        relative = record["path"]
        path = output_dir / relative
        result = {"file": relative, "passed": False}
        reference = ROOT / record["reference"] if record.get("reference") else None
        if reference is not None and (not reference.is_file() or digest(reference) != record["sha256"]):
            result["reason"] = "committed reference is missing or differs from its recorded hash"
        elif not path.is_file():
            result["reason"] = "missing"
        elif digest(path) == record["sha256"]:
            result.update(passed=True, agreement="byte-identical")
        elif record.get("reference") and path.suffix == ".csv":
            ok, reason = compare_csv(ROOT / record["reference"], path)
            result.update(passed=ok, agreement=reason)
        elif record.get("reference") and path.suffix == ".json":
            ok, where = compare_json_values(
                json.loads(reference.read_text(encoding='utf-8')),
                json.loads(path.read_text(encoding='utf-8')),
            )
            result.update(passed=ok, agreement="structured JSON, rtol=1e-9, atol=1e-12")
            if not ok:
                result["reason"] = "JSON mismatch at " + where
        else:
            result["reason"] = "content differs from the committed reference"
        results.append(result)
        if not result["passed"]:
            failures.append(result)
    figures, paper_tables = verify_displays(output_dir, manifest["figures"])
    failures.extend(item for item in (*figures, *paper_tables) if not item["passed"])
    certificate_file = output_dir / "theory/fixed_case_results.json"
    certificates = {"passed": False, "reason": "missing fixed-case result"}
    if certificate_file.is_file():
        data = json.loads(certificate_file.read_text(encoding='utf-8'))
        n = data.get("number_of_case_groups", 0)
        passed = data.get("passed_case_groups", 0)
        cases = data.get("cases", [])
        certificates = {"passed": n == passed == len(cases) == 12
                        and all(case.get("passed") is True for case in cases)
                        and data.get("training_executed") is False, "case_groups": n,
                        "passed_case_groups": passed,
                        "training_executed": data.get("training_executed")}
    if not certificates["passed"]:
        failures.append({"file": "theory/fixed_case_results.json", **certificates})
    return {"passed": not failures, "reference_files": len(results),
            "byte_identical_files": sum(x.get("agreement") == "byte-identical" for x in results),
            "figure_pairs": len(manifest["figures"]), "files": results,
            "figures": figures, "paper_tables": paper_tables,
            "paper_table_rows": sum(entry.get("rows", 0) for entry in paper_tables),
            "numeric_outputs_passed": all(entry["passed"] for entry in results),
            "rendering_note": "Exact pixels use the tested rendering stack. A font or renderer "
                              "difference can change the display checks independently of the numeric checks.",
            "certificates": certificates, "failures": failures}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction")
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = {"source_integrity": verify_sources(), "training_executed": False}
    if not args.sources_only:
        report["reconstruction"] = verify_outputs(args.output_dir.expanduser().resolve())
    report["passed"] = all(value["passed"] for value in report.values()
                           if isinstance(value, dict) and "passed" in value)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding='utf-8', newline='\n')
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
