import os
#!/usr/bin/env python3
"""Conditional identity re-pairing of frozen CIFAR predictions (read-only source).

Primary null preserves every seed/family/severity/class error count. The same
within-class permutation is applied to every seed/family at each severity,
preserving all contemporaneous cross-model/path identity associations. Severity
zero remains fixed. This is a null of random cross-severity identity coupling,
not a simulator of physically realizable corruptions or a test of utility.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

METRICS = ['turnover_sum', 'incident_sum', 'recovery_sum',
           'adj_error_retention', 'anchor_correct_ever_error',
           'anchor_correct_endpoint_retention', 'triplet_error_mass_sum',
           'longest_error_run_ge3']

def metrics(e):
    prev, nex = e[:, :-1], e[:, 1:]
    inc = ((~prev) & nex).mean(axis=2).sum(axis=1)
    rec = (prev & (~nex)).mean(axis=2).sum(axis=1)
    overlap = (prev & nex).sum(axis=(1, 2))
    denom = prev.sum(axis=(1, 2))
    eligible = ~e[:, 0]
    ever = eligible & e[:, 1:].any(axis=1)
    final = ever & e[:, -1]
    triple = e[:, :-2] & e[:, 1:-1] & e[:, 2:]
    return np.stack([inc + rec, inc, rec, overlap / denom,
                     ever.mean(axis=1),
                     final.sum(axis=1) / np.maximum(ever.sum(axis=1), 1),
                     triple.mean(axis=2).sum(axis=1),
                     triple.any(axis=1).mean(axis=1)], axis=-1)

def analytic_expectations(e, labels):
    cells, steps, n = e.shape
    weights, risks, pair_probs = [], [], []
    for c in np.unique(labels):
        ix = np.flatnonzero(labels == c)
        ec = e[..., ix]
        weights.append(len(ix) / n)
        risks.append(ec.mean(axis=2))
        transitions = np.zeros((cells, steps - 1, 2, 2))
        for a in (0, 1):
            mask = ec[:, :-1] == a
            denom = mask.sum(axis=2)
            for b in (0, 1):
                numer = (mask & (ec[:, 1:] == b)).sum(axis=2)
                transitions[..., a, b] = np.divide(numer, denom,
                    out=np.zeros_like(numer, dtype=float), where=denom > 0)
        pair_probs.append(transitions)
    w = np.asarray(weights)
    r = np.stack(risks, axis=1)  # cell, class, severity
    p = np.stack(pair_probs, axis=1)
    r0, r1 = r[:, :, :-1], r[:, :, 1:]
    inc = np.sum(w[None, :, None] * (1 - r0) * r1, axis=(1, 2))
    rec = np.sum(w[None, :, None] * r0 * (1 - r1), axis=(1, 2))
    overlap = np.sum(w[None, :, None] * r0 * r1, axis=(1, 2))
    denom = np.sum(w[None, :, None] * r0, axis=(1, 2))
    ever = np.sum(w[None, :] * (1 - r[:, :, 0]) *
                  (1 - np.prod(1 - r[:, :, 1:], axis=2)), axis=1)
    final = np.sum(w[None, :] * (1 - r[:, :, 0]) * r[:, :, -1], axis=1)
    triple = np.sum(w[None, :, None] * r[:, :, :-2] *
                    r[:, :, 1:-1] * r[:, :, 2:], axis=(1, 2))
    # Exact expected fraction with at least one length-three error run.
    def run_probability(markov=False):
        dp = np.zeros((cells, len(w), 4))  # current run 0/1/2, reached3
        dp[:, :, 0] = 1 - r[:, :, 0]
        dp[:, :, 1] = r[:, :, 0]
        for t in range(1, steps):
            q0 = p[:, :, t-1, 0, 1] if markov else r[:, :, t]
            q1 = p[:, :, t-1, 1, 1] if markov else r[:, :, t]
            nd = np.zeros_like(dp)
            nd[:, :, 0] = dp[:, :, 0] * (1-q0) + (dp[:, :, 1]+dp[:, :, 2])*(1-q1)
            nd[:, :, 1] = dp[:, :, 0] * q0
            nd[:, :, 2] = dp[:, :, 1] * q1
            nd[:, :, 3] = dp[:, :, 3] + dp[:, :, 2] * q1
            dp = nd
        return np.sum(w[None, :] * dp[:, :, 3], axis=1)
    expected = np.stack([inc+rec, inc, rec, overlap/denom, ever,
                         final/ever, triple, run_probability()], axis=-1)
    # First-order conditional-coupling expectation additionally preserves every
    # class-specific adjacent 2x2 table, hence all J+/J-/G and pair persistence.
    markov_triple = np.sum(w[None, :, None] * r[:, :, :-2] *
                           p[:, :, :-1, 1, 1] * p[:, :, 1:, 1, 1], axis=(1, 2))
    return expected, np.stack([markov_triple, run_probability(True)], axis=-1)

def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repetitions', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261001)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    src=args.input.resolve()
    a = np.load(src)
    predictions, labels = a['predictions'], a['labels']
    s, f, t, n = predictions.shape
    e = (predictions != labels).reshape(s*f, t, n)
    obs = metrics(e)
    expected, markov_expected = analytic_expectations(e, labels)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    original_counts = np.stack([e[..., ix].sum(axis=-1) for ix in groups], axis=-1)
    rng = np.random.default_rng(args.seed)
    null = np.zeros((args.repetitions, s*f, len(METRICS)))
    max_count_error = 0
    for b in range(args.repetitions):
        es = e.copy()
        for ti in range(1, t):
            permutation = np.arange(n)
            for ix in groups:
                permutation[ix] = rng.permutation(ix)
            es[:, ti, :] = e[:, ti, permutation]
        counts = np.stack([es[..., ix].sum(axis=-1) for ix in groups], axis=-1)
        max_count_error = max(max_count_error, int(np.max(np.abs(counts-original_counts))))
        null[b] = metrics(es)
        if b == 0:
            np.savez_compressed(out/'one_exact_risk_matched_surrogate.npz',
                original_errors=e.reshape(s,f,t,n),
                shuffled_errors=es.reshape(s,f,t,n), labels=labels,
                seeds=a['seeds'], corruptions=a['corruptions'], levels=a['levels'])
        if (b+1) % 25 == 0:
            print(f'completed {b+1}/{args.repetitions}', flush=True)
    rows = []
    for i in range(s*f):
        row = dict(seed=int(a['seeds'][i//f]), corruption=str(a['corruptions'][i%f]))
        for j, name in enumerate(METRICS):
            row[name+'_observed'] = float(obs[i,j])
            row[name+'_independent_analytic'] = float(expected[i,j])
            row[name+'_null_mean'] = float(null[:,i,j].mean())
            row[name+'_null_q025'] = float(np.quantile(null[:,i,j], .025))
            row[name+'_null_q975'] = float(np.quantile(null[:,i,j], .975))
        row['triplet_error_mass_sum_pairwise_preserved_analytic'] = float(markov_expected[i,0])
        row['longest_error_run_ge3_pairwise_preserved_analytic'] = float(markov_expected[i,1])
        rows.append(row)
    save_csv(out/'cell_results.csv', rows)
    summaries = []
    for si in range(s+1):
        ix = np.arange(si*f,(si+1)*f) if si<s else np.arange(s*f)
        for j,name in enumerate(METRICS):
            ob = obs[ix,j].mean()
            nv = null[:,ix,j].mean(axis=1)
            mu = expected[ix,j].mean()
            p = (1 + np.sum(np.abs(nv-mu) >= abs(ob-mu))) / (len(nv)+1)
            summaries.append(dict(seed=int(a['seeds'][si]) if si<s else 'all',
                 metric=name, observed=float(ob), analytic_null=float(mu),
                 simulated_null_mean=float(nv.mean()),
                 null_q025=float(np.quantile(nv,.025)), null_q975=float(np.quantile(nv,.975)),
                 observed_minus_analytic=float(ob-mu), randomization_two_sided_p=float(p)))
    save_csv(out/'seed_summary.csv', summaries)
    np.savez_compressed(out/'all_null_metrics.npz', null=null, observed=obs,
                        analytic=expected, markov_analytic=markov_expected,
                        metric_names=np.array(METRICS))
    metadata = dict(source=str(src), repetitions=args.repetitions,
        random_seed=args.seed, seeds=a['seeds'].tolist(), corruption_count=f,
        severity_count=t, identities=n, max_class_cell_risk_count_difference=max_count_error,
        predictions_vs_margin_nonpositive_disagreement=int(np.sum((predictions != labels) != (a['margins'] <= 0))),
        margin_zero_count=int(np.sum(a['margins'] == 0)),
        max_mc_vs_analytic_error_by_metric=dict(zip(METRICS, np.max(np.abs(null.mean(axis=0)-expected),axis=0).tolist())),
        note='endpoint-retention analytic is ratio of expectations, not exact expectation of ratio; all other marginal-null expectations are exact. Shared permutations preserve contemporaneous dependencies. Randomization p values refer to conditional identity-coupling null, not seed-population generalization or predictive utility.')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
    for r in summaries:
        if r['seed']=='all': print(r)

if __name__ == '__main__':
    main()
