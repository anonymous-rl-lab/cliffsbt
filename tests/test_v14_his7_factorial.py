"""Check matched experiment records and seed-level factorial inference."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v14/his7_factorial"


class TestV14HIS7Factorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv(DATA / "factorial_rows.csv")
        cls.plan = json.loads((DATA / "protocol.json").read_text())
        spec = importlib.util.spec_from_file_location("v14_his7_deriver", ROOT / "scripts/derive_v14_his7_factorial.py")
        cls.deriver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.deriver)

    def test_all_four_matched_policies_share_baseline_and_full_rotations(self):
        rows = self.rows
        self.assertEqual(len(rows), 400)
        self.assertFalse(rows.duplicated(["n_total_initial", "seed", "rotation", "policy"]).any())
        self.assertEqual(set(rows.policy), {"G_U", "L_U", "G_A", "L_A"})
        counts = rows.groupby(["n_total_initial", "seed", "policy"]).rotation.nunique()
        self.assertTrue((counts == 5).all())
        self.assertTrue((rows.groupby(["n_total_initial", "seed", "rotation"]).base_err_pct.nunique() == 1).all())
        np.testing.assert_allclose(rows.update_gain_pp, rows.base_err_pct - rows.test_err_pct, rtol=0, atol=1e-12)
        self.assertTrue((rows[rows.gate_mode == "local"].g_shear == 0).all())
        self.assertTrue((rows.groupby(["n_total_initial", "seed", "rotation", "gate_mode"]).g_shear.nunique() == 1).all())

    def test_indices_are_disjoint_and_budget_comparisons_use_nested_initial_sets(self):
        with np.load(ROOT / self.plan["input"], allow_pickle=False) as x:
            labels = x["y_bin"]
        for seed in self.plan["seeds"]:
            for rotation in self.plan["rotations"]:
                old_initial = None
                old_test = old_candidates = None
                for total in self.plan["initial_totals"]:
                    with np.load(DATA / "cases" / f"N{total}_seed{seed}_rot{rotation}.npz", allow_pickle=False) as z:
                        initial, candidates, test = (z[name] for name in ["initial_indices", "candidate_indices", "test_indices"])
                        self.assertEqual(len(initial), total)
                        self.assertEqual(int(labels[initial].sum()), total // 2)
                        self.assertEqual(len(test), 1750)
                        self.assertEqual(len(candidates), 1750)
                        self.assertEqual(len(np.intersect1d(initial, candidates)), 0)
                        self.assertEqual(len(np.intersect1d(initial, test)), 0)
                        self.assertEqual(len(np.intersect1d(candidates, test)), 0)
                        if old_initial is not None:
                            self.assertTrue(set(old_initial).issubset(set(initial)))
                            np.testing.assert_array_equal(test, old_test)
                            np.testing.assert_array_equal(candidates, old_candidates)
                        old_initial, old_test, old_candidates = initial.copy(), test.copy(), candidates.copy()
                        for policy in self.deriver.POLICY_ORDER:
                            selected = z[f"{policy}_selected_candidate_positions"]
                            self.assertEqual(len(np.unique(selected)), 48)
                            predicted = z[f"{policy}_test_probabilities"].argmax(1)
                            error = np.mean(predicted != labels[test]) * 100
                            recorded = self.rows[(self.rows.n_total_initial == total) & (self.rows.seed == seed) & (self.rows.rotation == rotation) & (self.rows.policy == policy)].iloc[0]
                            self.assertAlmostEqual(error, recorded.test_err_pct, places=10)

    def test_component_intervals_use_ten_seed_means_and_retain_the_complete_family(self):
        means = self.rows.groupby(["n_total_initial", "seed", "policy"]).test_err_pct.mean().unstack("policy")
        output = pd.read_csv(DATA / "primary_component_contrasts.csv")
        self.assertEqual(len(output), 10)
        self.assertTrue((output.n_seeds == 10).all())
        for _, row in output.iterrows():
            z = means.loc[row.n_total_initial]
            if row.contrast == "gate_at_uniform":
                differences = z.G_U - z.L_U
            elif row.contrast == "gate_at_actual":
                differences = z.G_A - z.L_A
            elif row.contrast == "prior_at_global_gate":
                differences = z.G_U - z.G_A
            elif row.contrast == "prior_at_local_gate":
                differences = z.L_U - z.L_A
            else:
                differences = z.G_U - z.L_U - z.G_A + z.L_A
            radius = stats.t.ppf(.975, 9) * differences.std(ddof=1) / np.sqrt(10)
            self.assertAlmostEqual(row.mean_pp, differences.mean(), places=10)
            self.assertAlmostEqual(row.ci95_high - row.mean_pp, radius, places=10)
            self.assertAlmostEqual(row.nominal_two_sided_p, stats.ttest_1samp(differences, 0).pvalue, places=10)
        # Holm's simultaneous adjustment is never smaller than its nominal p.
        self.assertTrue((output.holm_p_10 >= output.nominal_two_sided_p - 1e-12).all())
        self.assertEqual(set(output.contrast), set(self.deriver.CONTRASTS))

    def test_incomplete_cases_and_different_baselines_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            (target / "protocol.json").write_bytes((DATA / "protocol.json").read_bytes())
            self.rows.iloc[:-1].to_csv(target / "factorial_rows.csv", index=False)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.deriver.derive(target, target / "analysis")
            changed = self.rows.copy()
            changed.loc[0, "base_err_pct"] += 1
            changed.to_csv(target / "factorial_rows.csv", index=False)
            with self.assertRaisesRegex(ValueError, "baseline"):
                self.deriver.derive(target, target / "analysis")


if __name__ == "__main__":
    unittest.main()
