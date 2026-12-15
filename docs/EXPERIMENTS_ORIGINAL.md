# RF support, visual warning and identity-tracked experiments

These workflows cover the four-arm RF support comparison, cached CURE-OR warning and repair analyses, and identity-based CIFAR-10-C measurements. The table records which inputs are archived and which runs require external data. Versioned source names in the experiment registry preserve the provenance of each implementation.

Use `--help` or `--check` to inspect input requirements. Full simulation and training require `--run`. The entries write to `outputs/experiments/original/` by default.

## Available workflows

| Entry | What runs now | What remains conditional on external inputs | Paper coverage |
|---|---|---|---|
| `run_round10.py` | Safe check of configuration and shared runtime | Explicit full waveform generation and four-arm ExtraTrees training | Fig. 5a,b; Note 7 |
| `run_round10_summary.py` | Paired anchor/terminal gain decomposition from 40 saved seed–arm–path rows | Does not recreate trajectories | Fig. 5a,b; Note 7 |
| `run_cure_warning.py` | Original registered readout applied to archived telemetry; nested thresholds and confirmation counts from cached fitted scores | Optional calibration-only logistic-readout refit; full image/backbone/base-head reconstruction is not provided | Fig. 3d; ED Table 2a; Notes 5–6 |
| `run_cure_repair_summary.py` | Mean effects across all five recorded heads, including the abstention | No per-path prediction or removed-cliff reconstruction | Note 6 |
| `run_cifar_identity.py` | Identity-history readout metrics from three saved OOF-prediction files | `--paired-outputs` refits the original diagnostic models | Note 5 |
| `run_cifar_coupling.py` | Seed summaries from the 200 stored identity-coupling null draws | `--paired-outputs` regenerates the original class-preserving permutations | Note 5 |
| `run_cifar_forecast.py` | RMSE/MAE from saved cross-validated future-risk predictions | `--paired-outputs` reconstructs features and refits the original ridge readouts | Note 5 |
| `run_temporal_order.py` | Means over 120 archived event-pair rows | `--telemetry-dir` reruns the original fixed-terminal order analysis if its three telemetry files are supplied | Note 5 |
| `run_cifar_pipeline.py` | Safe local-data/checkpoint check | Explicit local training and subsequent official CIFAR-10-C evaluation | Producer for paired CIFAR analyses in Note 5 |

The four-arm ExtraTrees study (Fig. 5a,b) uses 2,000 training examples, 240 trees, five seeds and two common 21-window paths. It replaces 5% of the training set. The 16-station neural acquisition grid (Fig. 5c,d) tests a varying acquisition budget on a fixed test set.

## Examples

Run lightweight summaries without fitting classifiers:

```bash
python experiments/original/run_round10_summary.py
python experiments/original/run_cure_warning.py
python experiments/original/run_cure_repair_summary.py
python experiments/original/run_cifar_identity.py
python experiments/original/run_cifar_coupling.py
python experiments/original/run_cifar_forecast.py
python experiments/original/run_temporal_order.py
```

Check, then explicitly run the original common-stream RF intervention:

```bash
python experiments/original/run_round10.py --check
python experiments/original/run_round10.py --run
```

The optional CURE mode refits only small supervised readouts on the provided calibration telemetry. Confirmation remains an already opened archived set:

```bash
python experiments/original/run_cure_warning.py --refit-readouts --out outputs/experiments/original/cure_readout_refit
```

For locally supplied official CIFAR-10 batches, the original three-seed small-CNN implementation can produce checkpoints. The training source defaults are 20,000 training examples and 8 epochs. Exact historical checkpoint matching was not verified in this integration:

```bash
python experiments/original/run_cifar_pipeline.py --stage train --data-root data/external/cifar --check
python experiments/original/run_cifar_pipeline.py --stage train --data-root data/external/cifar --out outputs/experiments/original/cifar_training --run
python experiments/original/run_cifar_pipeline.py --stage evaluate --data-root data/external/cifar/CIFAR-10-C --archive data/external/CIFAR-10-C.tar --checkpoint-dir outputs/experiments/original/cifar_training --out outputs/experiments/original/cifar_evaluation --check
python experiments/original/run_cifar_pipeline.py --stage evaluate --data-root data/external/cifar/CIFAR-10-C --archive data/external/CIFAR-10-C.tar --checkpoint-dir outputs/experiments/original/cifar_training --out outputs/experiments/original/cifar_evaluation --run
```

Official evaluation requires the local CIFAR-10-C archive, extracted corruption arrays and original CIFAR-10 test batches, with their prescribed identity layout. It never downloads them. Its resulting `paired_outputs.npz` can be passed to the analyses:

```bash
python experiments/original/run_cifar_identity.py --paired-outputs outputs/experiments/original/cifar_evaluation/paired_outputs.npz --out outputs/experiments/original/cifar_identity_refit
python experiments/original/run_cifar_coupling.py --paired-outputs outputs/experiments/original/cifar_evaluation/paired_outputs.npz --out outputs/experiments/original/cifar_coupling_replay
python experiments/original/run_cifar_forecast.py --paired-outputs outputs/experiments/original/cifar_evaluation/paired_outputs.npz --out outputs/experiments/original/cifar_forecast_refit
```

These commands rerun original analyses; they do not make newly generated results identical to archived results by construction.

## Cache contents and scientific scope

`data/cached/original/cure/` contains losslessly converted typed JSON/gzip copies of the v13 reconstructed path telemetry and fitted-score caches. They contain 150 calibration and 150 confirmation paths, not raw images or per-instance softmax vectors. The conversion uses explicit NumPy dtype/shape tags and does not require loading pickle at runtime. The development and identity-anchored replays use the same byte-identical path telemetry. Both default to `data/cached/original/cure/reconstructed_paths.json.gz`. Their different readouts and thresholds remain in their own entry points. The development cache conversion record is in `data/cached/v5/cure_or_archived_paths.provenance.json`.

The registered CURE warning readout is recalculated from its frozen coefficients and cached telemetry and compared with the saved score curve. The nested default reuses saved logistic predictions and recalibrates the original 1,001-quantile threshold grid under the 7.5% calibration false-alarm cap. It reproduces 62/72 versus 71/72 warnings at 3/78 false alarms. It does not revalidate the original registration or reconstruct the backbone.

CURE repair is restricted to saved head-level effects. The original full feature cache, blind per-instance prediction cache and package commitment manifest were not recovered in the supplied deposit. Consequently the package does not claim to rebuild original repaired heads, re-evaluate every calibration gate or independently regenerate the five removed model–family cliffs. Incomplete historical stage scripts are omitted; their original names and hashes are recorded in `experiments/original/omitted_sources.json`.

The three CIFAR `predictions_seed*.npz` files contain OOF readout probabilities, binary endpoint targets and split identifiers. They are not the raw severity-by-instance outputs. The coupling cache contains stored null metrics; the forecast cache contains stored features and cross-validated predictions. Full reconstruction of these analyses requires the actual paired output tensor, either supplied by the user or produced by the local evaluation pipeline.

The temporal-order default contains 120 event-level contrasts already averaged over 240 permutations. It does not execute 28,800 new sequences. A full replay requires `sealed_all_time_risk_coordinates.csv` (or `sealed_online_predictions.csv`), `trajectory_outcomes.csv`, and `pretarget_formal_early_warning_gate.json` from the original source run. Those three files were not recovered and are not replaced by fabricated inputs.

## Verification actually performed

All nine advertised script files were compiled and passed `--help` and `--check`. Seven cache/endpoint workflows were executed without any model training or download. They reproduced the shared-stream gains 0.32110/0.33310, CURE 62→71 with 3/78 false alarms, mean recorded repair gain 0.06203077 including the abstaining head, ordered/reordered slopes 0.006322/0.000924, and the stored CIFAR identity/coupling/forecast summaries. These checks concern cached values and the new interfaces. Full training, optional diagnostic refits, image feature generation, and new raw-output permutation runs were not executed.

`experiment_entries_original.json` records entry commands, inputs, scope and validation. `experiments/original/provenance.json` records source and packaged hashes for retained original modules and caches. Historical execution notes are not counted as new checks.

## Dependencies and attribution

Cached analyses use NumPy, pandas, SciPy and scikit-learn as appropriate. RF training additionally uses PyTorch, Matplotlib and the shared `vendor/torchsig_source_runtime`. Vision training/evaluation needs a compatible PyTorch/TorchVision installation. Install the repository extras described in the root README rather than copying another core package.

The retained CURE metadata attribution is in `experiments/original/cure/LICENSES.md`; CIFAR data terms are noted in `experiments/original/cifar/DATA_NOTICE.md`. The shared signal runtime keeps its upstream licence and provenance under `vendor/`. Original model images and pretrained weights are not redistributed.
