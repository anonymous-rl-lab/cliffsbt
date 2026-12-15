# Source evidence for the v13 audit

The recipe CSV in `data/v5` is retained byte for byte. Its original distance samples and statistic generator have not been recovered. The audit therefore tests compatibility of the published summaries without assigning a new meaning or a corrected value to any one column.

`review_pa.csv` and `review_pa.py` are the supplied v12 review replay and its exact generating script. They use the original five PA-heavy training seeds and random draws, rather than new independent replicates. The publication reconstruction only reads these records: it recomputes each first threshold crossing, checks agreement with the original rounded endpoint, and identifies the trajectory that remains below 25% through window 24. Running the review script would retrain these models and is unnecessary for the reconstruction.

`provenance.json` records the source hashes and audit scope. Run `python scripts/derive_v13_geometry_arrival.py --output-dir outputs/reproduction/data/v13` to regenerate the audits and paired dynamic summaries.
