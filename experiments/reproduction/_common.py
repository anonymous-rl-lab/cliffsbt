"""Infrastructure shared by experiment entries; no training or data reads at import."""
from __future__ import annotations
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@dataclass(frozen=True)
class RunConfig:
    data_root: Path
    output_dir: Path
    development_results: Path
    cure_cache: Path
    force_all: bool = False


def load_array_json_gz(path: Path):
    """Read the attributed JSON cache, restoring typed arrays without executing pickle."""
    import numpy as np
    def decode(value):
        if isinstance(value, dict):
            if "__ndarray__" in value:
                return np.asarray(decode(value["__ndarray__"]), dtype=value["dtype"]).reshape(value["shape"])
            if "__float__" in value:
                return float(value["__float__"])
            return {key: decode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item) for item in value]
        return value
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return decode(json.load(stream))
