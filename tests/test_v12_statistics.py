"""Guard the scientific units and signs of the additional paired analyses."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_budget_response_preserves_seed_units_and_complete_policy_scope(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "derive_v12_statistics", ROOT / "scripts/derive_v12_statistics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in module.SOURCE_FILES.values()}
    metadata = module.derive(tmp_path)
    his = pd.read_csv(tmp_path / "his7_two_empty_change_summary.csv").set_index("contrast")
    paired = pd.read_csv(tmp_path / "his7_two_empty_paired_changes.csv")
    rf = pd.read_csv(tmp_path / "rf192_half_empty_contrast_summary.csv")
    # Rotations and query budgets must not become independent inferential units.
    assert (his.n_seeds == 10).all()
    assert (rf.n_seeds == 5).all()
    assert len(paired) == 10 and paired.seed.is_unique
    absolute = his.loc[his.index.str.contains("error_change_500_minus_300")]
    assert len(absolute) == 4
    # The reversal is specific to the uniform-prior comparator: retain the
    # pooled-count improvement as well as the local-support improvement.
    assert his.loc["uniform_prior_error_change_500_minus_300_pp", "mean_pp"] > 0
    assert his.loc["pooled_count_error_change_500_minus_300_pp", "mean_pp"] < 0
    assert his.loc["local_support_error_change_500_minus_300_pp", "mean_pp"] < 0
    np.testing.assert_allclose(
        paired.gain_interaction_500_minus_300_pp,
        paired.uniform_prior_error_change_500_minus_300_pp
        - paired.local_support_error_change_500_minus_300_pp,
        rtol=1e-12, atol=1e-12)
    assert metadata["source_sha256"] == original_hashes
    assert metadata["model_training_executed"] is False
    assert {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative in module.SOURCE_FILES.values()} == original_hashes
