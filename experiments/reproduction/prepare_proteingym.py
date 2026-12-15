#!/usr/bin/env python3
"""Convert labelled per-assay CSVs to local ProteinGym Parquet shards; no download."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_assay(spec):
    dms_id, separator, filename = spec.partition("=")
    if not separator or not re.fullmatch(r"[A-Za-z0-9_.-]+", dms_id):
        raise ValueError("Use --assay DMS_ID=/path/to/labelled.csv; DMS_ID must be a plain identifier.")
    path = Path(filename).expanduser().resolve()
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = set(("mutant", "DMS_score", "DMS_score_bin")) - set(fields)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}. Supply provider-labelled data; labels are never inferred from scores.")
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line_number}: malformed CSV row.")
            if "DMS_id" in row and row["DMS_id"] != dms_id:
                raise ValueError(f"{path}:{line_number}: existing DMS_id differs from {dms_id}.")
            if not row["mutant"]:
                raise ValueError(f"{path}:{line_number}: missing mutant identifier.")
            try:
                score, label = float(row["DMS_score"]), float(row["DMS_score_bin"])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: score/label must be numeric; missing labels are not imputed.") from exc
            if not math.isfinite(score) or label not in (0.0, 1.0):
                raise ValueError(f"{path}:{line_number}: require a finite assay score and supplied binary label 0 or 1.")
            # Preserve row order, mutant strings, label values and all extra fields.
            row["DMS_id"] = dms_id
            row["DMS_score"] = score
            row["DMS_score_bin"] = int(label)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty assay table.")
    return dms_id, path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read and validate CSVs without writing or requiring PyArrow.")
    mode.add_argument("--convert", action="store_true", help="Write labelled Parquet shards and provenance; requires PyArrow.")
    parser.add_argument("--assay", action="append", default=[], metavar="DMS_ID=CSV", help="Repeat in the desired shard order; each CSV must already contain DMS_score_bin.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data/external/proteingym")
    parser.add_argument("--dataset-version", default="ProteinGym_v1", help="User-declared provider version, recorded but not independently verified.")
    args = parser.parse_args(argv)
    if not args.check and not args.convert:
        parser.print_help()
        return 0
    if not args.assay:
        parser.error("Provide at least one --assay DMS_ID=CSV.")
    try:
        assays = [read_assay(spec) for spec in args.assay]
        ids = [item[0] for item in assays]
        if len(set(ids)) != len(ids):
            raise ValueError("Each assay ID must appear once; combine its source rows explicitly before conversion.")
        output = args.output_dir.expanduser().resolve()
        if list(output.glob("proteingym_dms_*.parquet")):
            raise ValueError("Output already contains matching shards. Choose a clean directory to avoid duplicate assay rows.")
        report = {"operation": "check" if args.check else "convert", "user_declared_dataset_version": args.dataset_version, "row_order": "Input order preserved within each assay; argument order defines shard order.", "original_training_shard_order_recovered": False, "labels_inferred": False, "inputs": [{"DMS_id": dms_id, "path": str(path), "sha256": digest(path), "rows": len(rows)} for dms_id, path, rows in assays], "pyarrow_available": importlib.util.find_spec("pyarrow") is not None}
        if args.check:
            print(json.dumps(report, indent=2))
            return 0
        if not report["pyarrow_available"]:
            raise ValueError("PyArrow is absent. Install the repository experiments extra before --convert.")
        import pyarrow as pa
        import pyarrow.parquet as pq
        output.mkdir(parents=True, exist_ok=True)
        report["outputs"] = []
        report["pyarrow_version"] = pa.__version__
        for index, (dms_id, path, rows) in enumerate(assays):
            destination = output / f"proteingym_dms_{index:03d}_{dms_id}.parquet"
            pq.write_table(pa.Table.from_pylist(rows), destination, compression="snappy")
            report["outputs"].append({"path": destination.name, "rows": len(rows), "sha256": digest(destination)})
        (output / "conversion_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print("Input preparation failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
