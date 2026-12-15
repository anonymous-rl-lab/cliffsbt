# V9 gate-identification experiment protocol

Frozen before outcome inspection, 2026-12-14. The existing acquisition model,
training optimizer, data-generation / split seeds, candidate and evaluation sets,
label budgets and full gate are unchanged. This is a new execution of each
comparator, rather than a comparison of new methods against old table entries.

## Questions and fixed policies

1. **Full**: the existing calibrated minimum-support times cell-boundary
   heterogeneity index and cubic gate.
2. **Binary empty-cell**: the identical greedy objective with gate 0 if at least
   one cell has zero initial support, and 1 otherwise. This tests whether merely
   identifying a support hole is sufficient.
3. **Support-only continuous**: the identical objective and cubic gate, with
   index `min_c n_c / n_star`; remove only `max(cell_shear)/mean(cell_shear)`.
4. **Fixed mixture**: the identical greedy objective with gate 0.5.
5. **TypiClust, shared representation**: the published clustering / typicality
   query strategy, using exactly the same acquisition features as Full/Fixed.
   Initial-label and candidate features are clustered together; no evaluation
   features or candidate labels are used. This is a feature-controlled adaptation,
   not a rerun of the original image self-supervised representation pipeline.

All selection policies can access the same existing labels and unlabelled
candidate features. Post-selection retraining receives labels only for the
selected candidate rows. Candidate/test labels define the existing retrospective
benchmark and evaluation, and never enter selection scoring.

## RF protocol

Use the supplied 16-station waveform generator and NumPy TorchSig-component
runtime. Five training seeds 301,302,303,304,305; all five initial ambient support
levels 0,32,64,192,512; all four budgets 32,64,128,256. Source count 280,
candidate count 2240, test count 1920; same 66-input SwiGLU and 36 epochs.
The four objective-based selectors generate a 256-query sequence and use its
prefix at each budget, matching the original protocol. TypiClust is run anew
at each budget because its prescribed number of clusters depends on that budget.

## HIS7 protocol

Use the original measured DMS rows in original table order, filter k<=7, retain
the five major disjoint position components, and draw 2600 per component using
seed 2026. Use all ten seeds 31,37,41,43,47,53,59,61,67,71 and the original
five rotated support conditions, each with 300 labels (150 positive / 150
negative), 1750 candidates, 1750 test variants and 48 queries. Same feature
construction, 96/64-hidden MLP, optimizer and 28-epoch training schedule.

## TypiClust details

Source: https://github.com/avihu111/TypiClust/blob/main/deep-al/pycls/al/typiclust.py
and Hacohen et al., ICML 2022. The downloaded source and MIT license are retained.
Use min(n_initial+B,500) clusters, MiniBatchKMeans for >50 clusters, batch size
5000; explicit n_init=3, max_iter=100 and per-run random seed. The official
implementation prioritizes clusters with fewer labelled members, breaks the
priority by larger cluster size, excludes clusters of size <=5, and cycles
through this fixed ordered list. Select the unqueried member with inverse mean
squared distance to up to 20 nearest unqueried neighbours within that cluster
(at most half its remaining members), matching the official Faiss L2 convention.
CPU NumPy distances replace Faiss GPU. Deterministic index tie-breaking is used.
If a prioritized cluster has no candidates left it is skipped, preserving the
label budget. If no >5 cluster has unqueried candidates, the same priority rule
is continued on nonempty smaller clusters and the fallback is explicitly counted.
The feature extractor is task-shared, not an additional self-supervised model.

## Recorded outputs and inference

Record per-seed, condition and policy error; Top-80 functional hits for HIS7;
cell allocation; actual gate; support and heterogeneity; selected indices;
initial/candidate/test identities and input hashes; training/runtime versions.
When two policies select an identical ordered query set, reuse the deterministic
same-seed retraining and explicitly record this reuse.

Primary contrasts are Full vs each of the other four policies, paired after
averaging all conditions within each seed. Report mean difference in percentage
points, SD, 95% Student interval, nominal paired p and BH q over exactly these
four contrasts within each dataset. Condition-level differences are descriptive
and all conditions are retained. No tuning or post-outcome condition selection.
This protocol is a prospective execution specification for this revision,
not an external registration or an independent new biological cohort.
