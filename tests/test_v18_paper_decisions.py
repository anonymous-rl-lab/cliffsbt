"""The reviewer command must preserve the denominators and contrasts in v18."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_review_command_uses_separate_comparisons_and_preserves_pairing(tmp_path):
    command = Path(__file__).resolve().parents[1] / "scripts/audit_paper_decisions.py"
    result = subprocess.run([sys.executable, str(command)], cwd=tmp_path, check=True,
                            capture_output=True, text=True)
    report = json.loads(result.stdout)
    assert list(tmp_path.iterdir()) == []
    formation = report["formation_Figs_1_2"]
    assert formation["measured_10_to_50_width_windows"]["narrow"] == pytest.approx(7.23232, abs=.00001)
    assert formation["25pct_arrival_capped_at_24"]["n_right_censored"] == 1
    warning = report["warning_Fig_4b"]
    assert warning["environments"] == 8
    assert warning["correct_on_stratified_advantage_above_0.05_J"] == 6
    assert warning["switched_to_stratified"] == warning["improved_among_switched"] == 4
    his = report["HIS7_Fig_6b_f_and_Supp_Fig_2"]["two_empty_blocks_at_500_labels"]
    assert (his["singleton_block_observations"], his["negative_singletons"]) == (81, 20)
    assert (his["positive_to_negative_test_predictions"], his["test_predictions_in_negative_singletons"]) == (6961, 7000)
    rf = report["RF_Fig_6e"]
    assert rf["fixed_alarm_and_96_label_budget_gain_pp"]["mean"] == pytest.approx(4.625)
    assert rf["same_selection_earlier_trigger_gain_pp"]["ci95_low"] < 0
