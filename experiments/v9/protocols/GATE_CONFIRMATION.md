# Fixed new-seed confirmation of support-only gate

Specified before executing these new training seeds, 2026-12-14.
The first revision experiment compared Full, Binary-empty, Support-only, Fixed
mixture and shared-feature TypiClust. Its results suggested that the boundary
heterogeneity multiplier was not necessary in these benchmarks. Support-only is
therefore frozen as the sole simplification candidate for this confirmation.
No coefficient, threshold, objective, representation, condition or training
schedule is changed. No additional candidate or tuning round will be introduced.

## Confirmatory execution

- RF: seeds **331,332,333,334,335**; all five original support levels and all
  four query budgets (20 conditions per seed), on the same generated station
  benchmark input arrays as the first revision experiment.
- HIS7: seeds **73,79,83,89,97,101,103,107,109,113**, enumerated in this order;
  rotation offsets 0,1,2,3,4,0,1,2,3,4; all five original support conditions,
  fixed initial 300 labels (150:150), fixed 48 queries, and fresh deterministic
  candidate/test splits defined by each seed on the same measured 13,000-row
  benchmark panel.
- All five policies are rerun and retrained with the same seed within each
  condition. The new batch is not pooled with the previous seed batch for the
  primary confirmation results.

## Primary inference and interpretation

Support-only vs Full, Binary-empty, Fixed mixture and shared-feature TypiClust
are the **four predeclared contrasts within each dataset**. Average all
conditions within each seed, then compute paired mean improvement (comparator
error minus Support-only error), sample SD, 95% Student interval, paired nominal
p and BH q across all four contrasts. Report every contrast and all conditions,
including negative or uncertain results. Secondary condition effects remain
descriptive. No independent-protein or new-hardware generalization claim follows
from adding training seeds on these fixed benchmarks.

The confirmation asks whether the simpler support gate retains or improves
performance and maintains incremental value over fixed allocation and the
published neighbouring selection rule. If it does not, retain the original
algorithm and report that limitation. This is a recorded execution plan, not
an external preregistration. No new outcome-dependent tuning follows it.
