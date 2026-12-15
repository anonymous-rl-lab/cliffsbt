"""Publication reconstruction checks and portability of current entry points."""
from __future__ import annotations

from pathlib import Path
import importlib.util
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_publication_scripts_have_no_hardcoded_container_paths():
    bad_tokens = ["/" + "working_dir/", "/" + "tmp/v", "sbt" + "-monitor", "sbt" + "_monitor"]
    for rel in [
        "scripts/run_v10_upgrades.py",
        "scripts/build_v10_figures_and_tables.py",
        "scripts/derive_v11_statistics.py",
        "scripts/derive_v12_statistics.py",
        "scripts/reproduce.py",
    ]:
        p = ROOT / rel
        assert p.is_file(), f"Missing script {rel}"
        txt = p.read_text(encoding="utf-8").lower()
        for tok in bad_tokens:
            assert tok not in txt, f"Forbidden token in {rel}"


def test_cached_numeric_verification_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_v10_upgrades.py"), "--verify-cached"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_json_verification_allows_only_roundoff_and_preserves_structure():
    spec = importlib.util.spec_from_file_location(
        "verify_reproduction", ROOT / "scripts/verify_reproduction.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compare = module.compare_json_values
    original = {"effect": [0.123456789, 3], "passed": True, "policy": "local"}
    rounded = {"effect": [0.1234567890001, 3], "passed": True, "policy": "local"}
    assert compare(original, rounded)[0]
    assert not compare(original, {**rounded, "effect": [0.124, 3]})[0]
    assert not compare(original, {**rounded, "effect": [0.123456789, 4]})[0]
    assert not compare(original, {**rounded, "policy": "global"})[0]
    assert not compare(original, {**rounded, "passed": 1})[0]
    assert not compare(original, {**rounded, "extra": 0})[0]
