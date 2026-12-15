"""Regression tests for missing warning denominators and route field identity."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_event_only_seed_keeps_recall_and_has_undefined_fpr():
    from bt_monitor.experimental.pathwise_outcomes import eval_outcomes
    p=[dict(id='a',event=2),dict(id='b',event=3)]
    s={'a':np.array([0.,.8,.9,.9]),'b':np.array([0.,0.,0.,.9])}
    result=eval_outcomes(p,s,.5)
    assert result['n_cliffs']==2 and result['n_controls']==0
    assert result['timely_rate']==.5
    assert np.isnan(result['false_alarm_rate']) and not result['J_estimable']


def test_control_only_seed_has_undefined_recall():
    from bt_monitor.experimental.pathwise_outcomes import eval_outcomes
    p=[dict(id='a',event=None),dict(id='b',event=None)]
    s={'a':np.array([0.,.8,.9]),'b':np.array([0.,0.,0.])}
    result=eval_outcomes(p,s,.5)
    assert np.isnan(result['timely_rate']) and result['false_alarm_rate']==.5
    assert not result['J_estimable']


def test_recovered_h5_paths_establish_actual_control_counts():
    p=pd.read_csv(ROOT/'data/v13/warning/rf_warning_path_results.csv')
    p=p[p.split.eq('confirmation') & p.environment.eq('RF_Holdout_Pure_AWGN_FloorRise')]
    p=p.drop_duplicates(['seed','path_id'])
    assert p.groupby('seed').size().tolist()==[20]*5
    assert p.groupby('seed').is_event.apply(lambda x:int((~x).sum())).tolist()==[0,3,9,10,0]
    from derive_v13_warning import corrected_source
    d=corrected_source('stage2_blind_holdout_confirmation.csv',ROOT)
    h=d[d.environment.eq('RF_Holdout_Pure_AWGN_FloorRise')]
    empty=h[h.seed.isin([2301,2305])]
    assert empty.timely_rate.notna().all()
    assert empty.fa_rate.isna().all() and empty.youden_J.isna().all()
    assert h.groupby('monitor').youden_J.count().eq(3).all()
    ph=h[h.monitor.eq('1Scalar_Stratified_OT_PHCM')]
    assert np.isclose(ph.youden_J.mean(),-.3607843137254902)


def test_cgre_control_route_uses_schema_monitor_identity():
    d=pd.read_csv(ROOT/'data/v10/v10_holdout8_zero_cliff_and_supervised_cal_rows.csv')
    g=d[d.environment.eq('cgreGFP_Holdout_PocketSelective_Plus_AssayGainJitter')]
    assert g.gamma_comp_ctrl_only.ge(1).all()
    v=g.groupby('monitor').cnf_J_zero_cliff.mean()
    assert np.isclose(v['1Scalar_Stratified_OT_PHCM'],.0600000000000000)
    assert np.isclose(v['1Scalar_Unstratified_OT_PHCM'],.1360818713450292)


def test_equal_environment_weight_survives_unequal_valid_seed_counts():
    from derive_v13_warning import bootstrap_fixed_missingness
    frame=pd.DataFrame(dict(task_family=['F']*10,environment=['A']*5+['B']*5,
        seed=[1,2,3,4,5]*2,value=[np.nan,1.,1.,1.,np.nan]+[0.]*5))
    boot=bootstrap_fixed_missingness(frame,['value'],np.random.default_rng(3),draws=100)
    # Environment A has three valid values, B has five; both keep weight 1/2.
    assert np.allclose(boot,.5)
