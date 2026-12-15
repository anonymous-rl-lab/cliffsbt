"""Guard the information boundary and endpoint definitions of the RF control."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
DATA=REPO/"data/v15/matched_formation"


def module(name,filename):
    spec=importlib.util.spec_from_file_location(name,REPO/"scripts"/filename)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj


class MatchedFormationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner=module("v15_formation_test_analysis","derive_v15_matched_formation.py").runner

    def test_frozen_information_and_matching_constraints(self):
        protocol=self.runner.verify_frozen(DATA)
        self.assertEqual(protocol["future_path_outcome_files_present"],0)
        self.assertEqual(protocol["seeds"],[2401,2402,2403,2404,2405])
        for seed in protocol["seeds"]:
            with np.load(DATA/"cohorts"/f"seed{seed}.npz") as z:
                self.assertTrue(np.all(z["margin"]>0))
                self.assertTrue(np.all(z["inward_velocity"]>0))
                for arm in ["narrow","broad"]:
                    w=z[arm]
                    np.testing.assert_allclose(z["constraint_matrix"]@w,z["constraint_target"],atol=1e-7,rtol=0)
                    self.assertTrue(np.all(w<=4*z["baseline"]+1e-12))
                    np.testing.assert_allclose([w[z["labels"]==c].sum() for c in range(4)],[.25]*4,atol=1e-10)

    def test_threshold_censoring_and_recovery(self):
        # Instantaneous error can recover; an ever-wrong ledger would incorrectly
        # keep the third time point above the threshold.
        times=np.array([0.,1.,2.,3.]);risk=np.array([0.,.2,.05,.4])
        crossing,censored=self.runner.first_upcrossing(times,risk,.1)
        self.assertFalse(censored);self.assertAlmostEqual(crossing,.5)
        missing,censored=self.runner.first_upcrossing(times,risk,.5)
        self.assertTrue(censored);self.assertTrue(np.isnan(missing))
        self.assertNotEqual(risk[2],np.maximum.accumulate(risk)[2])

    def test_readonly_reanalysis_preserves_inputs_and_matches_records(self):
        derivation=module("v15_formation_test_derive","derive_v15_matched_formation.py")
        protocol=json.loads((DATA/"protocol_freeze.json").read_text())
        protected=list(protocol["hashes"])+["protocol_freeze.json","physical_paths.npz"]
        before={name:self.runner.sha256(DATA/name) for name in protected}
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            result=derivation.derive(DATA,out)
            self.assertEqual(result["model_seed_count"],5)
            for name in ["risk_curves.csv","seed_metrics.csv","paired_seed_contrasts.csv"]:
                expected=pd.read_csv(DATA/name);actual=pd.read_csv(out/name)
                pd.testing.assert_frame_equal(expected,actual,check_exact=False,rtol=1e-10,atol=1e-10)
            expected=json.loads((DATA/"analysis_summary.json").read_text())
            self.assertEqual(expected,result)
        after={name:self.runner.sha256(DATA/name) for name in protected}
        self.assertEqual(before,after)


if __name__=="__main__":unittest.main()
