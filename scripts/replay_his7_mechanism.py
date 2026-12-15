#!/usr/bin/env python3
"""Rebuild the four Supplementary Figure 2 tables from fixed HIS7 cases.

The initial model and the G/U update at 500 labels are refitted to recover
weight-level observables. Other policies use their stored test predictions
and selected sample indices. No new query decisions are made.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARMS = ("G_U", "L_U", "G_A", "L_A")
EPOCHS = (0, 4, 7, 10, 14, 21, 28)
KEYS = {"initial_by_seed": ["n", "seed"], "test_by_seed": ["n", "arm", "seed", "empty"],
        "allocation_by_seed": ["n", "pol", "seed"], "reset_by_seed_and_group": ["seed", "group"]}


def fit_model(features, labels, indices, seed, observe=None):
    import torch
    from experiments.reproduction._impl.run_stage3_genetics_2x2_decodability_and_rotated_his7 import FastProteinALMLP

    torch.manual_seed(seed)
    net = FastProteinALMLP(features.shape[1])
    initial = deepcopy(net.state_dict())
    optimizer = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.0004)
    for epoch in range(29):
        if observe is not None and epoch in EPOCHS:
            with torch.no_grad():
                observe(net, epoch)
        if epoch < 28:
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(net(features[indices]), labels[indices]).backward()
            optimizer.step()
    return net.eval(), initial


def check_predictions(actual, expected):
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def initial_probe(features, labels, groups, a, seed):
    import torch

    tr, te, ca, prior = (a[k] for k in ("initial_indices", "test_indices", "candidate_indices", "actual_prior_counts"))
    empty = prior[groups[te]] == 0
    empty_inputs = features[te[empty]]
    zero = torch.zeros_like(empty_inputs[:1])
    empty_cols = (features[prior[groups] == 0] != 0).any(0)
    if torch.count_nonzero(features[tr][:, empty_cols]):
        raise ValueError("Initially unsupported coordinates have active training inputs.")
    row = {}

    def positive(logits):
        return float(logits.softmax(1)[:, 1].mean())

    def observe(net, epoch):
        row[f"empty_{epoch}_p1"] = positive(net(empty_inputs))
        row[f"origin_{epoch}_p1"] = positive(net(zero))

    net, initial = fit_model(features, labels, tr, seed, observe)
    with torch.no_grad():
        check_predictions(net(features[te]).softmax(1).numpy(), a["baseline_test_probabilities"])
        check_predictions(net(features[ca]).softmax(1).numpy(), a["candidate_probabilities"])
        zero_logits, empty_logits = net(zero), net(empty_inputs)
        origin = zero_logits.diff(dim=1).item()
        residual = empty_logits.diff(dim=1) - origin
        row["relative_residual"] = float(residual.abs().mean() / abs(origin))
        row["origin_same_sign"] = float((empty_logits.diff(dim=1) * origin > 0).float().mean())
        row["remove_origin_p1"] = positive(empty_logits - zero_logits)
        fitted = deepcopy(net.state_dict())
        for name, params in {"b1": ["l1.bias"], "b2": ["l2.bias"], "bh": ["hd.bias"],
                             "b_all": [k for k in initial if k.endswith(".bias")],
                             "common_w": ["l2.weight", "hd.weight"]}.items():
            net.load_state_dict({k: initial[k] if k in params else v for k, v in fitted.items()})
            row[f"reset_{name}_p1"] = positive(net(empty_inputs))
            if name == "b_all":
                pred = net(features[te[~empty]]).argmax(1)
                row["supported_acc_reset_b_all"] = float((pred == labels[te[~empty]]).float().mean())
        net.load_state_dict(fitted)
        net.l1.weight[:, empty_cols] = 0
        row["clamp_p1"] = positive(net(empty_inputs))

    pool = a["candidate_probabilities"].astype(float)
    mask = prior[groups[ca]] == 0
    logits = np.log(pool[:, 1]) - np.log(pool[:, 0])
    for key, gap in {"boundary_mass_pool": abs(pool[:, 1] - pool[:, 0]),
                     "origin_only_empty": abs(np.tanh(.5*np.where(mask, origin, logits))),
                     "subtract_all": abs(np.tanh(.5*(logits-origin))),
                     "halve_all": abs(np.tanh(.25*logits))}.items():
        weights = np.exp(-8*gap)
        row[key] = weights[mask].sum() / weights.sum()
    return row


def test_metrics(prediction, truth):
    confidence = prediction.max(1)
    predicted = prediction.argmax(1)
    correct = predicted == truth
    positives = int(truth.sum())
    auc = (rankdata(prediction[:, 1])[truth == 1].sum() - positives*(positives+1)/2) / (positives*(len(truth)-positives))
    return dict(pred_pos=predicted.mean(), conf=confidence.mean(), acc=correct.mean(),
                calibration_gap=(confidence-correct).mean(), AUC=auc,
                err95=((confidence >= .95) & ~correct).mean())


def updated_probe(features, labels, groups, a, seed, extra, block_columns):
    import torch

    te = a["test_indices"]
    net, initial = fit_model(features, labels, np.r_[a["initial_indices"], extra], seed)
    reset_weights = initial["l1.weight"] * ((1 - .005*.0004)**28)
    rows = []
    with torch.no_grad():
        learned = net.l1.weight.detach().clone()
        full_logits = net(features[te])
        probs = full_logits.softmax(1).numpy()
        check_predictions(probs, a["G_U_test_probabilities"])
        for block in np.flatnonzero(a["actual_prior_counts"] == 0):
            test_mask = groups[te] == block
            b = extra[groups[extra] == block]
            truth = labels[te[test_mask]].numpy()
            kind = ("only_" + str(int(labels[b[0]]))) if len(b) == 1 else "two_plus"
            pred = probs[test_mask].argmax(1)
            base = a["baseline_test_probabilities"][test_mask].argmax(1)
            fix = ((base != truth) & (pred == truth)).sum()
            loss = ((base == truth) & (pred != truth)).sum()
            row = dict(group=kind, pre=truth.mean(), pos=pred.mean(), acc=(pred == truth).mean(),
                       conf=probs[test_mask].max(1).mean(), fix=fix, loss=loss, net_error=loss-fix,
                       worse=int(loss>fix), better=int(fix>loss))
            columns = block_columns[block]
            indicator = np.arange(features.shape[1]) < features.shape[1] - 15
            subsets = {"": columns}
            if len(b) == 1:
                subsets.update(_indicators=columns & indicator, _summary=columns & ~indicator)
            for suffix, cols in subsets.items():
                net.l1.weight[:, cols] = reset_weights[:, cols]
                patched = net(features[te])
                torch.testing.assert_close(patched[~test_mask], full_logits[~test_mask], rtol=0, atol=0)
                current = patched[test_mask].argmax(1).numpy()
                row["pos_after"+suffix] = current.mean()
                row["acc_after"+suffix] = (current == truth).mean()
                if suffix:
                    overlap = features[te[test_mask]][:,cols] @ features[b[0],cols]
                    row["shares"+suffix] = float((overlap>0).double().mean())
                net.l1.weight.copy_(learned)
            rows.append(row)
    return rows


def replay():
    import torch

    torch.set_num_threads(1)
    with np.load(DATA/"v9/inputs/his7/benchmark_arrays.npz", allow_pickle=False) as arrays:
        features = torch.from_numpy(arrays["X_in"])
        labels = torch.from_numpy(arrays["y_bin"])
        groups = arrays["cells_all"]
    columns = {b: (features[groups == b] != 0).any(0).numpy() for b in np.unique(groups)}
    cases = DATA/"v14/his7_factorial"
    initial, tests, allocation, resets = [], [], [], []
    for path in sorted((cases/"cases").glob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        n, seed = meta["n_total_initial"], meta["seed"]
        with np.load(path, allow_pickle=False) as a:
            initial.append(dict(n=n, seed=seed, **initial_probe(features, labels, groups, a, seed)))
            te, ca = a["test_indices"], a["candidate_indices"]
            counts = a["actual_prior_counts"]
            empty_test = counts[groups[te]] == 0
            truth = labels[te].numpy()
            base = a["baseline_test_probabilities"].argmax(1)
            for arm in ("baseline", *ARMS):
                prob = a[arm+"_test_probabilities"].astype(float)
                for empty in (False, True):
                    mask = empty_test == empty
                    tests.append(dict(n=n, seed=seed, arm=arm, empty=empty, **test_metrics(prob[mask], truth[mask])))
                if arm == "baseline":
                    continue
                extra = ca[a[arm+"_selected_candidate_positions"]]
                pred = prob.argmax(1)
                record = next(row for row in meta["rows"] if row["policy"] == arm)
                for block in np.flatnonzero(counts == 0):
                    local = extra[groups[extra] == block]
                    mask = groups[te] == block
                    fixed = ((base[mask] != truth[mask]) & (pred[mask] == truth[mask])).sum()
                    lost = ((base[mask] == truth[mask]) & (pred[mask] != truth[mask])).sum()
                    allocation.append(dict(n=n, pol=arm, seed=seed, mean_labels=len(local),
                        one_class1=int(len(local)==1 and int(labels[local[0]])==1),
                        one_class0=int(len(local)==1 and int(labels[local[0]])==0), multi=int(len(local)>1),
                        fix=fixed, loss=lost, net_error=lost-fixed,
                        **{k:record[k] for k in ["base_err_pct","test_err_pct","g_shear","empty_block_query_pct"]}))
                if n == 500 and arm == "G_U":
                    resets.extend(dict(seed=seed, **row) for row in updated_probe(features, labels, groups, a, seed, extra, columns))
    if (len(initial), len(allocation), len(resets)) != (100,800,100):
        raise ValueError("Expected the complete ten-seed, five-rotation, two-budget factorial.")
    def grouped(rows, key, sums=()):
        frame = pd.DataFrame(rows)
        fields = {k: "sum" if k in sums else "mean" for k in frame if k not in key}
        block = frame.groupby(key, sort=True)
        result = block.agg(fields)
        if sums:
            result["blocks"] = block.size()
        return result
    return {"initial_by_seed": grouped(initial, KEYS["initial_by_seed"]),
            "test_by_seed": grouped(tests, KEYS["test_by_seed"]),
            "allocation_by_seed": grouped(allocation, KEYS["allocation_by_seed"],
                ("one_class1","one_class0","multi","fix","loss","net_error")),
            "reset_by_seed_and_group": grouped(resets, KEYS["reset_by_seed_and_group"],
                ("fix","loss","net_error","worse","better"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/his7_mechanism")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.is_relative_to(DATA.resolve()):
        parser.error("Choose an output directory outside the archived inputs.")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT/"src"))
    out.mkdir(parents=True, exist_ok=True)
    tables = replay()
    for name, table in tables.items():
        reference = pd.read_csv(DATA/"his7_mechanism"/(name+".csv")).set_index(KEYS[name]).sort_index()
        pd.testing.assert_index_equal(reference.index, table.index)
        if set(table.columns) != set(reference.columns):
            raise ValueError(f"{name}: generated columns differ from the reference")
        table = table[reference.columns]
        np.testing.assert_allclose(table, reference, rtol=0, atol=2e-6, equal_nan=True, err_msg=name)
        for col in reference.select_dtypes(include="integer"):
            np.testing.assert_array_equal(table[col], reference[col])
        table.to_csv(out/(name+".csv"))
        print(f"{name}: {len(table)} rows, maximum absolute difference {np.nanmax(abs(table-reference)):.3g}")


if __name__ == "__main__":
    main()
