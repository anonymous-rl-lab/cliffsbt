# ProteinGym inputs for the protein experiments

The inputs come from the official OATML-Markslab ProteinGym v1 dataset:

- Dataset: https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1
- Fixed revision: `1ea2aa10a328cc085b64328e790c54755fe32b10`.
- Project: https://github.com/OATML-Markslab/ProteinGym
- Benchmark citation: Notin et al., *ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design*, NeurIPS 2023.

`download_proteingym_inputs.py` downloads the five official DMS-substitution shards (approximately 110 MB), verifies their SHA-256 hashes, and extracts only the five assays used here. It preserves the order of rows within lexicographically ordered source shards. It makes no changes to `DMS_score` or `DMS_score_bin`.

The download is an explicit opt-in operation, separate from training and readiness checks. From the repository root:

```bash
python experiments/v9/download_proteingym_inputs.py --help
python experiments/v9/download_proteingym_inputs.py --output data/external
```

This creates `data/external/proteingym/` and an optional `official_shards/` download cache. The v9 training entries never call this downloader implicitly.

| Assay | DMS identifier | Original rows |
|---|---|---:|
| HIS7 | HIS7_YEAST_Pokusaeva_2019 | 496,137 |
| avGFP | GFP_AEQVI_Sarkisyan_2016 | 51,714 |
| AAV2 | CAPSD_AAV2S_Sinai_2021 | 42,328 |
| GB1 | SPG1_STRSG_Wu_2016 | 149,360 |
| cgreGFP | D7PM05_CLYGR_Somermeyer_2022 | 24,515 |

The official ProteinGym project publishes an MIT licence. The Hugging Face dataset card at this revision does not separately specify a dataset licence field. Original assay sources and their attribution are retained; the manuscript cites Sarkisyan et al. (avGFP), Bryant et al. (AAV2), Wu et al. (GB1), Gonzalez Somermeyer et al. (cgreGFP) and Pokusaeva et al. (HIS7). The project's software licence is not represented as a new licence grant over third-party assay publications.

The five extracted parquet inputs are included in this repository snapshot (approximately 25 MB); they are tracked and covered by the source manifest. The optional downloader can independently rebuild them from the fixed official revision. The complete official shards are only download caches and need not be included in the paper package. The exact source hashes and extraction records are in the corresponding provenance manifest.

## Computational reconstruction

`recover_protein_counts.py` reconstructs retained samples, low-order train/validation splits, high-order samples and functional-label prevalence under the declared fixed seeds. It performs no model training. Probability-at-least-0.80 selection counts from the original factorial output are reported separately from fixed top-20% selection budgets.

`reexecute_transfer_with_cohorts.py` imports the published base-training and readout functions, executes the five-seed bounded-transfer protocol, and saves complete base-prediction caches plus cohort sample counts. Its cohort instrumentation checks that each recorded response exactly equals the response supplied to the readout. `complete_transfer_records.py` rebuilds every readout prediction from those caches, checks agreement with the run metrics, and reports the complete eight-contrast BH family for each of the four tasks.

The current transfer execution has 575 cohort-by-seed records and 5,830 task–readout–cohort predictions. Cohorts reused between tasks are not independent measurements. Its 220 aggregate metrics form one internally consistent execution; do not combine these metrics with different model-run caches or with older aggregate records.
