# Numeric source excerpts for retained SI summaries
This file preserves only source numbers used by v6 supporting tables. It is a provenance record, not another manuscript or an endorsement of earlier claims. Current interpretation and corrected method names are in the v6 SI. CSV records remain primary where available.
## Source fingerprints
| Source identifier | Original file | SHA256 of complete original file |
|---|---|---|
| V13-SI | v13/supplementary.tex | bb32dcb62abe096791e7e058bae07d57611847572562276e4a86ef4aca740e41 |
| V5-SI | Cliff_NMI_v5.0_Submission_LaTeX_and_Figures/supplementary.tex | ba31492aa6132991404e9f52203a09fd6e6b01123229f0fd09076b3f3d081308 |
| V5-MACROS | Cliff_NMI_v5.0_Submission_LaTeX_and_Figures/generated_definitive_macros.tex | 37aeee0b7350f7b15df21f40c9fb1faa76c0f32f4e976ef8c78ed2b0cb96eedf |

The complete originals are identified by these fingerprints and are not included. LaTeX row syntax preserves numeric values without copying surrounding claims or mathematical arguments.

<a id="v13-s812"></a>
## Ledger forecasting at the primary landmark
Source: V13-SI, Supplementary Note 8, section S8.12; severity-3 rows.

```latex
Landmark \(t\) & Hold-out & Inputs & RMSE & MAE \\
3 & seed and family held out & risk history \(R_0\) to \(R_t\) & 0.0611 & 0.0522 \\
3 & seed and family held out & plus most recent turnover & 0.0620 & 0.0529 \\
3 & seed and family held out & plus four ledger features & 0.0627 & 0.0538 \\
3 & family held out & risk history \(R_0\) to \(R_t\) & 0.0611 & 0.0526 \\
3 & family held out & plus most recent turnover & 0.0622 & 0.0535 \\
3 & family held out & plus four ledger features & 0.0629 & 0.0545 \\
```

<a id="v13-s25"></a>
## Fixed-terminal temporal-order summaries
Source: V13-SI, Supplementary Note 2, section S2.5.

```latex
Mechanism estimand & Result \\
Integrated slope difference & 0.005398 \\
Slope bootstrap interval & [0.004982, 0.005815] \\
Integrated forecast difference & 0.030075 \\
Forecast bootstrap interval & [0.027460, 0.032763] \\
Ordered pair superiority & 0.9833 \\
Positive-slope fraction difference & 0.3703 \\
Any-window alarm difference & 0.2672 \\
Sudden-proxy pre-warning & 0.0083 \\
```

<a id="v13-s88"></a>
## Strictly nested CURE comparison
Source: V13-SI, Supplementary Note 8, section S8.8; augmented-state table.

```latex
Augmented-state feature set & Confirmation timely & Confirmation false / controls & Median lead & Timely gain versus static \\
Nine static current channels & 62/72 & 3/78 & 3 & 0 \\
Static + net prediction-state transport proxy & 71/72 & 3/78 & 3 & +9 \\
Static + persistent departure & 62/72 & 3/78 & 3 & 0 \\
Static + both proxy channels & 70/72 & 3/78 & 3 & +8 \\
```

<a id="v13-s74"></a>
## Registered CURE warning by head seed
Source: V13-SI, Supplementary Note 7, section S7.4.

```latex
Seed & Timely / Cliffs & False / controls & Median lead \\
113 & 15/15 & 0/15 & 2 \\
127 & 12/12 & 3/18 & 2 \\
139 & 15/15 & 0/15 & 3 \\
151 & 15/15 & 0/15 & 3 \\
163 & 14/15 & 0/15 & 4 \\
\textbf{Pooled} & \textbf{71/72} & \textbf{3/78} & \textbf{3} \\
```

<a id="v13-s77"></a>
## Registered CURE update and abstention
Source: V13-SI, Supplementary Note 7, section S7.7.

```latex
Seed & Repair deployed & Mean risk gain & Mean event-time gain \\
113 & yes & 0.0904615 & 2.0667 \\
127 & no; baseline retained & 0 & 0 \\
139 & yes & 0.0597949 & 1.0667 \\
151 & yes & 0.0745128 & 1.3333 \\
163 & yes & 0.0853846 & 1.2333 \\
```

<a id="v13-s27"></a>
## Four-arm support intervention, continuous contrasts and geometry
Source: V13-SI, Supplementary Note 2, section S2.7.

```latex
Training support & Start risk & End risk & Path area & Shared-boundary crossing fraction \\
Support depleted & 0.2226 & 0.3936 & 0.2938 & 1.00 \\
Baseline & 0.1758 & 0.3341 & 0.2401 & 1.00 \\
Random broad, 5\% & 0.0086 & 0.0130 & 0.00945 & 0.00 \\
Cliff-aware, 5\% & 0.0012 & 0.0010 & 0.00110 & 0.00 \\
```

```latex
Paired contrast & Estimate & Descriptive five-seed cluster-bootstrap range \\
Cliff-aware minus baseline, terminal risk & -0.33310 & [-0.36830, -0.29045] \\
Cliff-aware minus baseline, path area & -0.23899 & [-0.27026, -0.20198] \\
Cliff-aware minus random broad, terminal risk & -0.01200 & [-0.02625, -0.00350] \\
Cliff-aware minus random broad, path area & -0.00835 & [-0.01745, -0.00265] \\
```

```latex
Quantity & Baseline & Cliff-aware & Ratio \\
\(\tau\) & 0.219891 & 0.001220 & 0.00555 \\
\(\|b\|_2\) & 1.055517 & 0.005255 & 0.00498 \\
\(\|H\|_F\) & 2.420089 & 0.092255 & 0.03812 \\
\(\operatorname{tr}(Q)\) & 155.7854 & 134.7827 & 0.86518 \\
```

<a id="v5-table5"></a>
## CIFAR-10-C history-group covariance summary
Source: V5-SI, Supplementary Table 5.

```latex
Diagnostic family & Metric / manipulation & Observed value & Reference / statistical check \\
Surge anatomy ($\Delta R_{3\to 5}$) & Virgin positive-margin pool $e_{0:3}=(0,0,0,0)$ & $81.01\%$ var share & $r=+0.9208$ ($p=3.44\times 10^{-19}$) \\
Surge anatomy ($\Delta R_{3\to 5}$) & Prior-error re-entry flux & $2.91\%$ var share & $r=+0.0589$ \\
Identity re-pairing audit & 5-step cumulative turnover $G$ & $0.72$ (true IDs) & $2.04$ ($2.85\times$ within-class shuffle) \\
Individual persistence & Continuous margin history vs.\ binary & $\mathbf{0.7786}$ ROC-AUC & $0.7614$ binary ($75{,}417$ records) \\
```

<a id="v5-input-totals"></a>
## Protein source-table totals
Source: V5-SI, Supplementary Table 11 and Supplementary Note 6; HIS7 macro values are from V5-MACROS. These are pre-filter input totals, not per-arm analysis sample sizes.

| Input | Available records |
|---|---:|
| avGFP | 51,714 |
| AAV2 | 42,328 |
| GB1 | 149,360 |
| cgreGFP | 24,515 |
| HIS7 all raw records | 496,137 |
| HIS7 five major components | 496,108 |
| HIS7 minor component | 29 |

The complete HIS7 audit is also supplied as data/v5/stage3_his7_all496108_audit_summary.json and its CSV. The filename uses the five-major-component count; the all-record total includes the minor component.
