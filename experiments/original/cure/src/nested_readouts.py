"""Readout routines extracted from the archived builder; no import-time execution."""
from __future__ import annotations
from typing import Dict,List,Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import hybrid_temporal
WINDOWS=13
HORIZON=6
FALSE_BUDGET=0.075
RNG_SEED=20260818

def first_alarm(scores: np.ndarray, threshold: float) -> int | None:
    for t in range(1, len(scores)):
        if float(scores[t]) >= threshold:
            return t
    return None

def eval_paths(paths: List[dict], scores_by_id: Dict[str, np.ndarray], threshold: float) -> dict:
    cliffs = controls = timely = false = 0
    leads: list[int] = []
    rows: list[dict] = []
    for p in paths:
        scores = np.asarray(scores_by_id[p["id"]], dtype=float)
        alarm = first_alarm(scores, threshold)
        event = p["event"]
        is_timely = event is not None and alarm is not None and alarm < event
        is_false = event is None and alarm is not None
        cliffs += int(event is not None)
        controls += int(event is None)
        timely += int(is_timely)
        false += int(is_false)
        if is_timely:
            leads.append(int(event - alarm))
        rows.append(
            {
                "id": p["id"],
                "seed": p["seed"],
                "schedule_id": p["schedule_id"],
                "family": p["family"],
                "event": event,
                "alarm": alarm,
                "timely": is_timely,
                "false_alarm": is_false,
                "lead": (event - alarm) if is_timely else np.nan,
            }
        )
    return {
        "cliffs": cliffs,
        "controls": controls,
        "timely": timely,
        "false": false,
        "timely_rate": timely / cliffs if cliffs else np.nan,
        "false_rate": false / controls if controls else np.nan,
        "median_lead": float(np.median(leads)) if leads else np.nan,
        "rows": rows,
    }

def choose_threshold(paths: List[dict], scores: Dict[str, np.ndarray]) -> Tuple[float, dict]:
    vals = np.concatenate([np.asarray(v, dtype=float)[1:] for v in scores.values()])
    grid = np.unique(np.quantile(vals, np.linspace(0, 1, 1001)))
    grid = np.concatenate([grid, [np.nextafter(np.max(vals), np.inf)]])
    best = None
    for thr in grid:
        m = eval_paths(paths, scores, float(thr))
        if m["false_rate"] <= FALSE_BUDGET + 1e-12:
            key = (
                m["timely_rate"],
                m["median_lead"] if not np.isnan(m["median_lead"]) else -1,
                -m["false_rate"],
                -float(thr),
            )
            if best is None or key > best[0]:
                best = (key, float(thr), m)
    if best is None:
        raise RuntimeError("No threshold satisfied the calibration false-alarm budget")
    return best[1], best[2]

def temporal_slope(values: np.ndarray, t: int, width: int = 2) -> float:
    start = max(0, t - width)
    if start == t:
        return 0.0
    return float((values[t] - values[start]) / (t - start))

def path_feature(p: dict, t: int, kind: str) -> np.ndarray:
    if kind == "time":
        return np.asarray([t / 12.0])
    if kind == "current_state":
        return p["hybrid25"][t, :11]
    if kind == "static_state":
        return p["hybrid25"][t, [0, 1, 2, 3, 4, 5, 6, 9, 10]]
    if kind == "static_plus_net":
        return p["hybrid25"][t, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]]
    if kind == "static_plus_persistence":
        return p["hybrid25"][t, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]]
    if kind == "entropy_margin":
        m = p["moments25"]
        vals = m[:, [20, 22]]
        return np.asarray(
            [
                vals[t, 0],
                vals[t, 1],
                vals[t, 0] - vals[t - 1, 0],
                vals[t, 1] - vals[t - 1, 1],
                temporal_slope(vals[:, 0], t, 2),
                temporal_slope(vals[:, 1], t, 2),
            ]
        )
    if kind == "unsigned_shift":
        m, f = p["moments25"], p["flux25"]
        vals = np.asarray(
            [
                [
                    np.linalg.norm(m[q, :10] - m[0, :10]),
                    np.linalg.norm(m[q, 10:20] - m[0, 10:20]),
                    abs(m[q, 24] - m[0, 24]),
                    np.sum(f[q, :10]),
                ]
                for q in range(WINDOWS)
            ]
        )
        return np.concatenate([vals[t], vals[t] - vals[t - 1]])
    if kind == "full34":
        return hybrid_temporal(p["hybrid25"], t)
    raise KeyError(kind)

def samples_from_paths(paths: list[dict], kind: str):
    X, y, groups, index = [], [], [], []
    for p in paths:
        event = p["event"]
        for t in range(1, WINDOWS):
            if event is not None and t >= event:
                continue
            X.append(path_feature(p, t, kind))
            y.append(int(event is not None and 0 < event - t <= HORIZON))
            groups.append(p["family"])
            index.append((p["id"], t))
    return np.asarray(X, float), np.asarray(y, int), np.asarray(groups, int), index

def scores_from_index(paths: list[dict], index: list[tuple[str, int]], values: np.ndarray):
    scores = {p["id"]: np.zeros(WINDOWS, dtype=float) for p in paths}
    for (pid, t), value in zip(index, values):
        scores[pid][t] = value
    return scores

def fit_refit_logistic(cal_paths: list[dict], kind: str, Cs=(0.03, 0.1, 0.3, 1.0, 3.0)):
    X, y, groups, index = samples_from_paths(cal_paths, kind)
    families = sorted(set(groups.tolist()))
    selection_rows = []
    best = None
    for C in Cs:
        prediction = np.zeros(len(y), dtype=float)
        for family in families:
            train = groups != family
            test = groups == family
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=5000,
                    solver="liblinear",
                    random_state=RNG_SEED,
                ),
            )
            model.fit(X[train], y[train])
            prediction[test] = model.predict_proba(X[test])[:, 1]
        oof_scores = scores_from_index(cal_paths, index, prediction)
        threshold, metric = choose_threshold(cal_paths, oof_scores)
        key = (
            metric["timely_rate"],
            metric["median_lead"] if not np.isnan(metric["median_lead"]) else -1,
            -metric["false_rate"],
        )
        selection_rows.append(
            {
                "C": C,
                "threshold": threshold,
                **{k: metric[k] for k in ("timely_rate", "false_rate", "median_lead", "timely", "false", "cliffs", "controls")},
            }
        )
        if best is None or key > best[0]:
            best = (key, C)

    chosen_C = best[1]
    final = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=chosen_C,
            class_weight="balanced",
            max_iter=5000,
            solver="liblinear",
            random_state=RNG_SEED,
        ),
    )
    final.fit(X, y)
    # Threshold is calibrated on the fully fitted calibration model, exactly as reported.
    full_values = final.predict_proba(X)[:, 1]
    full_scores = scores_from_index(cal_paths, index, full_values)
    threshold, cal_metric = choose_threshold(cal_paths, full_scores)
    return final, threshold, cal_metric, pd.DataFrame(selection_rows)

def score_logistic(paths: list[dict], kind: str, model) -> dict[str, np.ndarray]:
    scores = {}
    for p in paths:
        matrix = np.asarray([path_feature(p, t, kind) for t in range(1, WINDOWS)], dtype=float)
        values = model.predict_proba(matrix)[:, 1]
        arr = np.zeros(WINDOWS, dtype=float)
        arr[1:] = values
        scores[p["id"]] = arr
    return scores
