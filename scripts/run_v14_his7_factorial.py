#!/usr/bin/env python3
"""Run the matched HIS7 gate-by-occupancy follow-up, retaining every outcome.

The two diagonal policies were evaluated in the earlier fixed-total experiment.
This conditional follow-up reruns all four cells on the same 10 seeds, 5 block
rotations, initial pools and 28-epoch training recipe. It is not a new independent
assay or a held-out confirmation after choosing a favourable mechanism.

Examples (from any working directory):
    python scripts/run_v14_his7_factorial.py --freeze-plan
    python scripts/run_v14_his7_factorial.py --run --seeds 73 --rotations 0
    python scripts/run_v14_his7_factorial.py --run
    python scripts/run_v14_his7_factorial.py --verify

Subset arguments support resumable execution of the frozen full plan. Existing
case records are checked and reused; they are never replaced based on outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _task_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_task_var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT / "src", ROOT):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bt_monitor as btm

SEEDS = [73, 79, 83, 89, 97, 101, 103, 107, 109, 113]
ROTATIONS = list(range(5))
TOTALS = [300, 500]
POLICIES = {
    "G_U": {"gate": "global", "occupancy_prior": "uniform", "label": "Global gate; uniform prior"},
    "L_U": {"gate": "local", "occupancy_prior": "uniform", "label": "Local gate; uniform prior"},
    "G_A": {"gate": "global", "occupancy_prior": "actual", "label": "Global gate; actual prior"},
    "L_A": {"gate": "local", "occupancy_prior": "actual", "label": "Local gate; actual prior"},
}
ALLOCATIONS = {
    300: [[50, 50], [50, 50], [50, 50], [0, 0], [0, 0]],
    500: [[84, 84], [83, 83], [83, 83], [0, 0], [0, 0]],
}
INPUT_REL = "data/v9/inputs/his7/benchmark_arrays.npz"
DEFAULT_OUT = ROOT / "data/v14/his7_factorial"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol() -> dict:
    """All design and analysis choices are written before new outcomes exist."""
    return {
        "study": "HIS7 conditional gate-by-occupancy follow-up",
        "version": 1,
        "scope": "Two initially empty residue blocks; all specified outcomes retained",
        "prior_knowledge": "The G_U and L_A diagonal outcomes are known from the earlier fixed-total study.",
        "inference_status": "Conditional mechanistic follow-up on the same measured assay, seeds and rotations; not independent confirmation",
        "input": INPUT_REL,
        "input_sha256": sha256(ROOT / INPUT_REL),
        "seeds": SEEDS,
        "rotations": ROTATIONS,
        "initial_totals": TOTALS,
        "class_balanced_allocations_before_rotation": ALLOCATIONS,
        "policies": POLICIES,
        "query_budget": 48,
        "test_per_block": 350,
        "candidate_per_block": 350,
        "training": {"model": "FastProteinALMLP", "epochs": 28, "optimizer": "AdamW", "learning_rate": 0.005, "weight_decay": 0.0004, "cpu_threads": 1, "initialization": "reset torch and numpy seeds before each baseline and refit"},
        "selection": {"representation": "[1.5 * block-indexed 15 input features, 0.25 * fitted hidden representation]", "margin_score": "exp(-top2_probability_margin / 0.25)", "n_star": 12.0, "lambda_crit": 5.0, "gate_power": 3.0, "alpha_void_fac": 0.55, "alpha_shear_fac": 0.65, "gamma_shear": 0.5, "gate": "0 when effective support=0; otherwise 1/(1+(5/(effective_support/12))^3)"},
        "primary_endpoint": "Post-acquisition test classification error, percentage points",
        "statistical_unit": "10 paired seed means, each averaging all five rotations",
        "primary_family": {"size": 10, "contrasts_per_initial_total": ["gate_at_uniform: E(G_U)-E(L_U)", "gate_at_actual: E(G_A)-E(L_A)", "prior_at_global_gate: E(G_U)-E(G_A)", "prior_at_local_gate: E(L_U)-E(L_A)", "interaction: E(G_U)-E(L_U)-E(G_A)+E(L_A)"], "inference": "Two-sided paired t tests; 95% t intervals; BH q and Holm adjusted p across all ten planned contrasts"},
        "secondary_family": {"size": 8, "contrasts": "Baseline error minus post-acquisition error for each policy and initial total", "inference": "Two-sided paired t tests; 95% t intervals; BH q and Holm adjusted p across all eight update-benefit contrasts"},
        "descriptive_outputs": ["Four policy means and per-seed values", "Joint G_U minus L_A contrast at each total", "Queried block counts", "Fraction queried from initially unsupported blocks", "Selected probabilities and functional labels revealed after selection", "Initial, candidate, test and query indices", "Test probabilities before and after each update", "Comparison with the earlier diagonal records"],
        "exclusions_and_stopping": "No outcome-based exclusions, seed replacement, hyperparameter adjustment or significance-based stopping. Technical failures remain recorded and must be resolved with the same design.",
    }


def freeze_plan(out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = protocol()
    path = out_dir / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(expected)):
            raise RuntimeError("Frozen protocol differs from requested design; do not overwrite it.")
    else:
        path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out_dir / "plan_freeze.json").write_text(json.dumps({"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": sha256(path), "outcome_records_present_at_freeze": len(list((out_dir / "cases").glob("*.json"))) if (out_dir / "cases").exists() else 0}, indent=2) + "\n")
    return sha256(path)


def _gate(effective_count: float) -> float:
    lam = float(effective_count) / 12.0
    return 0.0 if lam <= 0 else 1.0 / (1.0 + (5.0 / max(lam, 1e-6)) ** 3)


def _pools(seed: int, y: np.ndarray, cells: np.ndarray):
    rng = np.random.default_rng(seed)
    pp, pn, test, cand = {}, {}, [], []
    for c in range(5):
        ix = np.flatnonzero(cells == c)
        rng.shuffle(ix)
        test.append(ix[:350]); cand.append(ix[350:700])
        rem = ix[700:]
        pp[c] = rem[y[rem] == 1]; pn[c] = rem[y[rem] == 0]
    return pp, pn, np.concatenate(test), np.concatenate(cand)


def _case_name(n_total: int, seed: int, rotation: int) -> str:
    return f"N{n_total}_seed{seed}_rot{rotation}"


def run_case(n_total: int, seed: int, rotation: int, out_dir: Path, plan_hash: str) -> dict:
    import torch
    import torch.nn.functional as F
    from experiments.reproduction._impl import run_stage3_genetics_2x2_decodability_and_rotated_his7 as HIS

    torch.set_num_threads(1)
    case_dir = out_dir / "cases"
    case_dir.mkdir(exist_ok=True)
    name = _case_name(n_total, seed, rotation)
    json_path, cache_path = case_dir / (name + ".json"), case_dir / (name + ".npz")
    if json_path.exists():
        record = json.loads(json_path.read_text())
        if record["protocol_sha256"] != plan_hash or sha256(cache_path) != record["cache_sha256"]:
            raise RuntimeError(f"Existing case integrity mismatch: {name}")
        return record
    tic = time.monotonic()
    with np.load(ROOT / INPUT_REL, allow_pickle=False) as data:
        x, y, cells = data["X_in"], data["y_bin"], data["cells_all"]
    pp, pn, te, ca = _pools(seed, y, cells)
    allocation = [ALLOCATIONS[n_total][(c - rotation) % 5] for c in range(5)]
    initial_parts, counts = [], np.zeros(5, dtype=float)
    for c, (n_pos, n_neg) in enumerate(allocation):
        if n_pos: initial_parts.append(pp[c][:n_pos])
        if n_neg: initial_parts.append(pn[c][:n_neg])
        counts[c] = n_pos + n_neg
    initial = np.concatenate(initial_parts)
    assert len(initial) == n_total and np.sum(y[initial]) == n_total // 2
    assert not np.intersect1d(initial, ca).size
    assert not np.intersect1d(initial, te).size
    assert not np.intersect1d(ca, te).size
    assert len(np.unique(initial)) == n_total and np.count_nonzero(counts == 0) == 2

    def fit(indices):
        torch.manual_seed(seed); np.random.seed(seed)
        net = HIS.FastProteinALMLP(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=4e-4)
        xt, yt = torch.from_numpy(x[indices]), torch.from_numpy(y[indices])
        net.train()
        for _ in range(28):
            opt.zero_grad()
            F.cross_entropy(net(xt), yt).backward()
            opt.step()
        net.eval()
        return net

    baseline = fit(initial)
    with torch.no_grad():
        h_c = baseline.feat(torch.from_numpy(x[ca])).numpy().astype(float)
        h_b = baseline.feat(torch.from_numpy(x[initial])).numpy().astype(float)
        probabilities_c = F.softmax(baseline.hd(torch.from_numpy(h_c.astype(np.float32))), dim=-1).numpy()
        baseline_logits = baseline(torch.from_numpy(x[te]))
        baseline_prob_test = F.softmax(baseline_logits, dim=-1).numpy()
        baseline_error = float(np.mean(baseline_logits.argmax(1).numpy() != y[te]) * 100.0)
    margins = btm.top2_margin(probabilities_c)
    shear = np.exp(-margins / 0.25)
    zc = np.hstack([x[ca, -15:].astype(float) * 1.5, h_c * 0.25])
    zb = np.hstack([x[initial, -15:].astype(float) * 1.5, h_b * 0.25])
    c_ca = cells[ca]
    uniform_counts = np.full(5, float(np.mean(counts)))
    g_global, g_local = _gate(np.mean(counts)), _gate(np.min(counts))
    arrays = {"initial_indices": initial, "candidate_indices": ca, "test_indices": te, "actual_prior_counts": counts, "candidate_probabilities": probabilities_c, "baseline_test_probabilities": baseline_prob_test}
    rows = []
    for policy, definition in POLICIES.items():
        gate = g_global if definition["gate"] == "global" else g_local
        occupancy = uniform_counts if definition["occupancy_prior"] == "uniform" else counts
        selected = btm.lambda_adaptive_facility_select(zc, zb, c_ca, occupancy, shear, budget=48, n_star=12.0, lambda_crit=5.0, gamma_shear=0.5, alpha_void_fac=0.55, alpha_shear_fac=0.65, fixed_gshear=gate)[:48]
        assert len(selected) == 48 and len(np.unique(selected)) == 48
        fitted = fit(np.concatenate([initial, ca[selected]]))
        with torch.no_grad():
            probabilities_t = F.softmax(fitted(torch.from_numpy(x[te])), dim=-1).numpy()
        test_error = float(np.mean(probabilities_t.argmax(1) != y[te]) * 100.0)
        hits = int(np.sum(y[te[np.argsort(-probabilities_t[:, 1])[:80]]] == 1))
        query_counts = np.bincount(c_ca[selected], minlength=5)
        query_empty_pct = float(np.mean(counts[c_ca[selected]] == 0) * 100.0)
        row = {"n_total_initial": n_total, "seed": seed, "rotation": rotation, "policy": policy, "gate_mode": definition["gate"], "prior_mode": definition["occupancy_prior"], "g_shear": gate, "base_err_pct": baseline_error, "test_err_pct": test_error, "update_gain_pp": baseline_error - test_error, "top80_functional_hits": hits, "empty_block_query_pct": query_empty_pct, "query_mean_margin": float(np.mean(margins[selected])), "query_mean_boundary_score": float(np.mean(shear[selected])), "query_functional_count": int(np.sum(y[ca[selected]])), "query_blocks_covered": int(np.count_nonzero(query_counts)), "query_empty_blocks_covered": int(np.count_nonzero(query_counts[counts == 0]))}
        for c in range(5):
            row[f"initial_block_{c}"] = int(counts[c]); row[f"query_block_{c}"] = int(query_counts[c])
            mask = cells[te] == c
            row[f"test_block_{c}_err_pct"] = float(np.mean(probabilities_t[mask].argmax(1) != y[te[mask]]) * 100.0)
        rows.append(row)
        arrays[f"{policy}_selected_candidate_positions"] = selected
        arrays[f"{policy}_test_probabilities"] = probabilities_t
    np.savez_compressed(cache_path, **arrays)
    record = {"case": name, "n_total_initial": n_total, "seed": seed, "rotation": rotation, "protocol_sha256": plan_hash, "cache_sha256": sha256(cache_path), "rows": rows, "runtime_seconds": round(time.monotonic() - tic, 6)}
    temp = json_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(json_path)
    return record


def collect_results(out_dir: Path, require_complete: bool = False) -> pd.DataFrame:
    plan_hash = freeze_plan(out_dir)
    rows, query_rows, provenance = [], [], []
    with np.load(ROOT / INPUT_REL, allow_pickle=False) as data:
        y, cells = data["y_bin"], data["cells_all"]
    for n_total in TOTALS:
        for seed in SEEDS:
            for rot in ROTATIONS:
                name = _case_name(n_total, seed, rot)
                file = out_dir / "cases" / (name + ".json")
                if not file.exists():
                    if require_complete: raise FileNotFoundError(file)
                    continue
                record = json.loads(file.read_text())
                cache = file.with_suffix(".npz")
                assert record["protocol_sha256"] == plan_hash and record["cache_sha256"] == sha256(cache)
                rows.extend(record["rows"])
                with np.load(cache, allow_pickle=False) as z:
                    te, ca = z["test_indices"], z["candidate_indices"]
                    margins = btm.top2_margin(z["candidate_probabilities"])
                    for row in record["rows"]:
                        policy = row["policy"]
                        predicted_error = float(np.mean(z[f"{policy}_test_probabilities"].argmax(1) != y[te]) * 100)
                        assert abs(predicted_error - row["test_err_pct"]) < 1e-10
                        selected = z[f"{policy}_selected_candidate_positions"]
                        for rank, pos in enumerate(selected, start=1):
                            idx = int(ca[pos]); cell = int(cells[idx])
                            query_rows.append({"n_total_initial": n_total, "seed": seed, "rotation": rot, "policy": policy, "query_rank": rank, "candidate_position": int(pos), "assay_cache_row": idx, "block": cell, "initial_block_labels": int(z["actual_prior_counts"][cell]), "probability_margin": float(margins[pos]), "boundary_score": float(np.exp(-margins[pos] / 0.25)), "functional_label_revealed_after_selection": int(y[idx])})
                provenance.append({"case": name, "json_sha256": sha256(file), "prediction_cache_sha256": sha256(cache), "runtime_seconds": record["runtime_seconds"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "factorial_rows.csv", index=False)
    pd.DataFrame(query_rows).to_csv(out_dir / "query_records.csv", index=False)
    pd.DataFrame(provenance).to_csv(out_dir / "case_manifest.csv", index=False)
    return frame


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--rotations", type=int, nargs="+", default=ROTATIONS)
    parser.add_argument("--totals", type=int, nargs="+", default=TOTALS)
    args = parser.parse_args(argv)
    if not set(args.seeds).issubset(SEEDS) or not set(args.rotations).issubset(ROTATIONS) or not set(args.totals).issubset(TOTALS):
        parser.error("Subset selections must belong to the frozen full plan.")
    plan_hash = freeze_plan(args.output_dir)
    if args.run:
        import torch
        import scipy
        metadata = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "device": "cpu", "threads": 1, "runner_sha256": sha256(Path(__file__)), "original_fixed_total_runner_sha256": sha256(ROOT / "scripts/run_v10_upgrades.py"), "model_module_sha256": sha256(ROOT / "experiments/reproduction/_impl/run_stage3_genetics_2x2_decodability_and_rotated_his7.py"), "selector_module_sha256": sha256(ROOT / "src/bt_monitor/phase_space.py"), "protocol_sha256": plan_hash}
        env_path = args.output_dir / "execution_environment.json"
        if env_path.exists() and json.loads(env_path.read_text()) != metadata:
            raise RuntimeError("Execution environment/source changed during a resumed run.")
        env_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        count = 0
        total_cases = len(args.totals) * len(args.seeds) * len(args.rotations)
        for n_total in args.totals:
            for seed in args.seeds:
                for rot in args.rotations:
                    result = run_case(n_total, seed, rot, args.output_dir, plan_hash)
                    count += 1
                    print(json.dumps({"case": result["case"], "progress": f"{count}/{total_cases}", "seconds": result["runtime_seconds"], "errors": {r["policy"]: round(r["test_err_pct"], 6) for r in result["rows"]}}), flush=True)
                collect_results(args.output_dir)
        collect_results(args.output_dir)
    if args.verify:
        frame = collect_results(args.output_dir, require_complete=True)
        assert len(frame) == 400 and not frame.duplicated(["n_total_initial", "seed", "rotation", "policy"]).any()
        print("Verified all 100 matched cases, 400 policy rows and stored test predictions.")
    if args.freeze_plan:
        print(f"Frozen full plan SHA256: {plan_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
