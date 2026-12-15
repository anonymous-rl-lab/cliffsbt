"""NumPy-only evaluation of frozen pathwise warning thresholds.

Shared by training entry points and lightweight result validation.
"""
from __future__ import annotations
import numpy as np


def eval_outcomes(paths: list[dict], scores: dict[str, np.ndarray], thr: float) -> dict:
    """Score fixed thresholds; an absent event/control class has an undefined rate.

    Nominally designated controls can satisfy the realised event definition.
    Their absence is not evidence of a zero false-alarm rate. Keep recall when
    events exist, but require both denominators to estimate Youden's J.
    """
    mat = np.array([scores[p["id"]][1:] for p in paths])
    ev = np.array([p["event"] if p["event"] is not None else -1 for p in paths])
    cl = ev >= 0
    ct = ~cl
    tr = mat >= thr
    al = np.where(tr.any(axis=1), tr.argmax(axis=1) + 1, 999)
    tm = cl & (al < ev)
    fa = ct & (al < 999)
    leads = (ev - al)[tm]
    return {
        "n_cliffs": int(cl.sum()),
        "n_controls": int(ct.sum()),
        "timely_hits": int(tm.sum()),
        "timely_rate": float(tm.sum() / cl.sum()) if cl.any() else float("nan"),
        "false_alarms": int(fa.sum()),
        "false_alarm_rate": float(fa.sum() / ct.sum()) if ct.any() else float("nan"),
        "J_estimable": bool(cl.any() and ct.any()),
        "median_lead": float(np.median(leads)) if len(leads) else 0.0,
        "mean_lead": float(np.mean(leads)) if len(leads) else 0.0,
        "alarms": al,
        "events": ev,
        "timely_vec": tm[cl],
        "fa_vec": fa[ct],
    }
