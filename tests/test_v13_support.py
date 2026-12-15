"""Preserve paired units, baseline arithmetic and recorded repair-time semantics."""
from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def _derive_fixture():
    spec = importlib.util.spec_from_file_location(
        "derive_v13_support", ROOT / "scripts/derive_v13_support.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
              for relative in module.SOURCE_FILES.values()}
    temporary = tempfile.TemporaryDirectory(prefix="v13_support_")
    output = Path(temporary.name)
    metadata = module.derive(output)
    assert metadata["source_sha256"] == before
    assert metadata["model_training_executed"] is False
    assert before == {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                      for relative in module.SOURCE_FILES.values()}
    for name, digest in metadata["output_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    return module, output, metadata, temporary


class TestV13Support(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module, output, metadata, temporary = _derive_fixture()
        cls.derived = (module, output, metadata)
        cls.temporary = temporary

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_his7_net_gain_preserves_baseline_pairs_and_ten_seed_units(self):
        module, output, _ = self.derived
        raw = pd.read_csv(ROOT / module.SOURCE_FILES["his7"])
        raw = raw[raw.n_empty_blocks == 2]
        actual = pd.read_csv(output / "his7_two_empty_net_gain_seed_means.csv")
        summary = pd.read_csv(output / "his7_two_empty_net_gain_summary.csv")
        paired = pd.read_csv(output / "his7_two_empty_net_gain_paired_changes.csv")
        contrasts = pd.read_csv(output / "his7_two_empty_net_gain_contrasts.csv").set_index("contrast")
        # Rotations describe each seed; they must not become 50 inference units.
        assert len(actual) == 2 * 10 * 4
        assert (actual.n_rotations == 5).all() and (summary.n_seeds == 10).all()
        assert len(paired) == 10 and paired.seed.is_unique
        keys = ["protocol", "seed", "policy"]
        independent = raw.assign(delta=raw.base_err_pct - raw.test_err_pct).groupby(keys).delta.mean()
        np.testing.assert_allclose(actual.set_index(keys).net_gain_pp.sort_index(), independent.sort_index())
        np.testing.assert_allclose(actual.net_gain_pp, actual.base_err_pct - actual.test_err_pct)
        np.testing.assert_allclose(
            paired.local_minus_uniform_net_gain_interaction_500_minus_300_pp,
            paired.local_support_net_gain_change_500_minus_300_pp
            - paired.uniform_prior_net_gain_change_500_minus_300_pp)
        # Keep the baseline improvement distinct from the worsening of one updated policy.
        assert (summary[summary.protocol == "Iso500"].baseline_mean_pct
                < summary[summary.protocol == "Iso300"].baseline_mean_pct.to_numpy()).all()
        by_policy = summary.set_index(["protocol", "policy"])
        assert by_policy.loc[("Iso300", "Global_Count_CellUnif"), "net_gain_mean_pp"] > 0
        assert by_policy.loc[("Iso500", "Global_Count_CellUnif"), "net_gain_mean_pp"] < 0
        assert by_policy.loc[("Iso500", "Local_Support_Oracle"), "net_gain_mean_pp"] > 0
        interaction = contrasts.loc["local_minus_uniform_net_gain_interaction_500_minus_300_pp"]
        assert interaction.n_seeds == 10
        np.testing.assert_allclose(interaction.mean_pp, 4.618285714285712, atol=1e-12)
        values = paired.local_minus_uniform_net_gain_interaction_500_minus_300_pp.to_numpy()
        expected_radius = stats.t.ppf(.975, 9) * values.std(ddof=1) / np.sqrt(10)
        np.testing.assert_allclose(interaction.ci95_high - interaction.mean_pp, expected_radius)


    def test_his7_rejects_incomplete_rotations_or_different_policy_baselines(self):
        module, tmp_path, _ = self.derived
        raw = pd.read_csv(ROOT / module.SOURCE_FILES["his7"])
        selected_index = raw.index[raw.n_empty_blocks == 2][0]
        with self.assertRaisesRegex(ValueError, "all five rotations"):
            module.derive_his7(raw.drop(index=selected_index), tmp_path)
        altered = raw.copy()
        altered.loc[selected_index, "base_err_pct"] += 0.5
        with self.assertRaisesRegex(ValueError, "share.*baseline"):
            module.derive_his7(altered, tmp_path)


    def test_rf_b32_compares_five_seeds_with_identical_empty_station_query_shares(self):
        _, output, _ = self.derived
        rows = pd.read_csv(output / "rf192_b32_half_empty_policy_seed_rows.csv")
        paired = pd.read_csv(output / "rf192_b32_half_empty_paired_changes.csv")
        contrasts = pd.read_csv(output / "rf192_b32_half_empty_contrasts.csv").set_index("contrast")
        assert len(rows) == 15 and set(rows.budget) == {32}
        assert set(rows.n_low) == {0} and set(rows.n_high) == {24}
        assert len(paired) == 5 and paired.seed.is_unique
        assert (rows.low_station_query_share_pct == 100).all()
        np.testing.assert_allclose(paired.count_minus_known_cell_error_pp,
                                   paired.count_after_pct - paired.known_cell_after_pct)
        np.testing.assert_allclose(paired.known_cell_minus_count_empty_station_query_share_pp, 0, atol=0)
        contrast = contrasts.loc["count_minus_known_cell_error_pp"]
        assert contrast.n_seeds == 5
        np.testing.assert_allclose(contrast.mean_pp, 7.052083333333333, atol=1e-12)
        assert contrast.positive_seeds == 5


    def test_closedloop_uses_recorded_clock_and_five_scalar_pairs_not_75_replicates(self):
        _, output, metadata = self.derived
        pairs = pd.read_csv(output / "closedloop_timing_seed_pairs.csv").sort_values("seed")
        windows = pd.read_csv(output / "closedloop_mission_window_differences.csv")
        summary = pd.read_csv(output / "closedloop_timing_summary.csv").iloc[0]
        assert len(pairs) == 5 and pairs.seed.is_unique
        assert len(windows) == 75 and not windows.duplicated(["seed", "window_index0"]).any()
        assert set(windows.window1) == set(range(6, 21))
        np.testing.assert_array_equal(pairs.reference_cliff_minus_phcm_trigger_windows, [1, -1, 2, 3, 2])
        np.testing.assert_array_equal(pairs.reference_cliff_minus_phcm_trigger_windows,
                                      pairs.reference_cliff_index0 - pairs.phcm_trigger_index0)
        # These are observed first departures, kept separate from the stored trigger.
        np.testing.assert_array_equal(pairs.phcm_first_departure_from_no_repair_index0,
                                      pairs.phcm_trigger_index0 + 1)
        np.testing.assert_array_equal(pairs.reactive_first_departure_from_no_repair_index0,
                                      pairs.reference_cliff_index0 + 1)
        assert windows.relation.value_counts().to_dict() == {"equal": 66, "phcm_lower": 8, "reactive_lower": 1}
        after_both = windows[windows.timing_phase == "after_both_first_departures"]
        assert len(after_both) == 44 and (after_both.relation == "equal").all()
        assert summary.n_seeds == 5 and summary.n_mission_seed_windows == 75
        np.testing.assert_allclose(summary.mean_pp, pairs.reactive_minus_phcm_mission_mean_pp.mean())
        np.testing.assert_allclose(summary.mean_pp, 1.1041666666666665, atol=1e-12)
        assert "no separate reactive-trigger timestamp" in metadata["closedloop_recorded_timing"]


if __name__ == "__main__":
    unittest.main()
