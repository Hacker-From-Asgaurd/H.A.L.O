# Confirmatory Protocol v2: Pre-Registered Fresh-Seed Scheduler Evaluation

**Status**: **PRE-REGISTERED BEFORE EXECUTION** (committed prior to running `scripts/run_protocol_v2.py`)  
**Branch**: `research/ra-halo-realistic`  
**Runner Script**: `scripts/run_protocol_v2.py`

---

## 1. Fresh Disjoint Seeds (`N = 20` Paired)

- **Protocol v2 Seeds**: `2001, 2002, ..., 2020` (`list(range(2001, 2021))`, `N = 20` paired observations per cell).
- **Zero Overlap Verified**: Completely disjoint from prior seeds (`42..61`, `100`, `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`).

---

## 2. Identical Filter & Alert Pipeline (`scheduler_only_identical_pipeline = True`)

In prior runs, `freshness_only` disabled `enable_alerts` (bypassing covered-area clamping/pruning), confounding scheduler selection with alert/expiry filtering. Under Protocol v2, **all evaluated methods** (`freshness_only`, `halo_knapsack`, `ra_halo_knapsack`) execute with the **exact same pre-scheduler pipeline**:
- `enable_quality = True`
- `enable_dedup = True`
- `enable_alerts = True`
- `enable_expiry = True`
- `enable_decay = True`
- Only Stage 7 (`freshness_only` newest-first LIFO vs `halo_knapsack` vs `ra_halo_knapsack`) differs.

---

## 3. Declared Primary Variant, Secondary Variant & Optional Score-Only Variant

1. **Primary Confirmatory Variant**: `covered_area_base_score = 0.20`, `covered_area_score_only = False`
   - Satisfies the design-intent criterion (`base_covered * boost >= theta = 0.15` for both `ALT-001` [`0.60 >= 0.15`] and `ALT-002` [`0.44 >= 0.15`]) so covered frames are deprioritized rather than silently purged at capture.
2. **Secondary Variant**: `covered_area_base_score = 0.05`, `covered_area_score_only = False`
   - Matches `config.yaml` default `0.05`.
3. **Optional Variant (`score_only`)**: `covered_area_base_score = 0.05`, `covered_area_score_only = True`
   - Covered-area penalty applies to Stage 7 scheduling priority `S_i` (`covered_priority_factor`) **only**, leaving `U_i(t_next)` un-clamped for the expiry test (`pruned_covered_area = 0`).

---

## 4. Pre-Registered Primary Hypothesis Family (`m = 4`, Holm-Bonferroni `\alpha = 0.05`)

Primary outcome: **`utility_per_pass`**. All 4 tests are two-sided paired `t`-tests (with 95% `t`-CI, Cohen's `d`, and two-sided Wilcoxon reported for completeness) under `covered_area_base_score = 0.20` (`scheduler_only_identical_pipeline = True`), with **Holm-Bonferroni step-down correction across the 4 primary hypotheses**:

1. `adverse_space_weather`: `ra_halo_knapsack vs halo_knapsack`
2. `adverse_space_weather`: `ra_halo_knapsack vs freshness_only`
3. `intermittent_downlink`: `ra_halo_knapsack vs halo_knapsack`
4. `intermittent_downlink`: `ra_halo_knapsack vs freshness_only`

The exact same 4-hypothesis family is also executed and Holm-corrected separately for:
- **Secondary family**: `covered_area_base_score = 0.05` (`scheduler_only_identical_pipeline = True`)
- **Optional family**: `covered_area_base_score = 0.05`, `covered_area_score_only = True` (`scheduler_only_identical_pipeline = True`)

All results (positive, null, and negative), plus secondary metrics (`stale_fraction`, `event_recall`, `deadline_miss_rate`, `bytes_wasted_mb`, per-stage drops), will be reported without post-hoc re-selection. Where paired-difference `SD < 0.01`, only mean difference and 95% CI are reported with `d` and `p` suppressed.
