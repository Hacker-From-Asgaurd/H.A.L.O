# Confirmatory Protocol v2 Results Report (Fresh Disjoint Seeds `2001..2020`)

**Pre-Registration Commit**: `8d47aa3` (`reports/phase7/protocol_v2.md` committed before generating any Protocol v2 result CSV)  
**Runner**: `scripts/run_protocol_v2.py`  
**Seeds**: `2001..2020` (`N = 20` paired, completely disjoint from prior `42..61`, `100`, `[42, 101..909]`)  
**Pipeline Control**: `scheduler_only_identical_pipeline = True` (all methods share identical quality, dedup, alert boost, covered-area, and expiry filters)  
**Outputs**: [protocol_v2_raw.csv](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/results/processed/protocol_v2_raw.csv), [protocol_v2_summary.csv](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/results/processed/protocol_v2_summary.csv), [protocol_v2_tests.csv](file:///C:/Users/kanha/OneDrive/Documents/Desktop/HALO/results/processed/protocol_v2_tests.csv)

---

## 1. Executive Verdict

1. **Primary Confirmatory Variant (`primary_cov020`, `covered_area_base_score = 0.20`, identical upstream filter/alert/expiry pipeline)**:
   - **All 4 pre-registered hypotheses survive Holm-Bonferroni (`p_holm <= 0.0084 < 0.05`)** when `freshness_only`, `halo_knapsack`, and `ra_halo_knapsack` use the exact same alert/covered-area pipeline:
     - `adverse_space_weather` `ra_halo_knapsack vs halo_knapsack`: **`+0.4556`** (`95% CI [+0.3499, +0.5612]`, `d = 2.018`, raw `p = 2.68e-08`, **`Holm p = 1.07e-07`**)
     - `adverse_space_weather` `ra_halo_knapsack vs freshness_only`: **`+0.4460`** (`95% CI [+0.3004, +0.5917]`, `d = 1.433`, raw `p = 3.81e-06`, **`Holm p = 1.14e-05`**)
     - `intermittent_downlink` `ra_halo_knapsack vs halo_knapsack`: **`+0.1384`** (`95% CI [+0.0482, +0.2285]`, `d = 0.718`, raw `p = 4.58e-03`, **`Holm p = 8.40e-03`**)
     - `intermittent_downlink` `ra_halo_knapsack vs freshness_only`: **`+0.2611`** (`95% CI [+0.0930, +0.4292]`, `d = 0.727`, raw `p = 4.20e-03`, **`Holm p = 8.40e-03`**)
2. **Secondary Variant (`secondary_cov005`, `covered_area_base_score = 0.05`) — Mixed / Null vs `freshness_only`**:
   - `ra_halo_knapsack` significantly outperforms `halo_knapsack` in both regimes (`+0.2640`, `Holm p = 4.61e-05` in weather; `+0.0779`, `Holm p = 2.28e-02` in intermittent).
   - **Negative / Null Result vs `freshness_only`**: Under `0.05`, `ra_halo_knapsack` does **not** significantly outperform `freshness_only` (`+0.0604`, `95% CI [-0.0787, +0.1995]`, `Holm p = 0.3748` in weather; `+0.0943`, `95% CI [+0.0011, +0.1876]`, raw `p = 0.0476`, **`Holm p = 0.0952 > 0.05`** in intermittent).
3. **Optional Score-Only Variant (`optional_score_only_cov005`, penalty applied to `S_i` only, not expiry pruning) — Strong Negative Result vs `freshness_only`**:
   - While `ra_halo_knapsack` still beats `halo_knapsack` (`+0.2894`, `Holm p = 3.72e-04` in weather; `+0.0897`, `Holm p = 0.0273` in intermittent), **`ra_halo_knapsack` significantly loses to `freshness_only` in both scenarios**:
     - `adverse_space_weather`: **`-1.2675`** (`95% CI [-1.4898, -1.0453]`, `d = -2.669`, raw `p = 2.83e-10`, **`Holm p = 1.13e-09`**)
     - `intermittent_downlink`: **`-0.4154`** (`95% CI [-0.6971, -0.1337]`, `d = -0.690`, raw `p = 6.08e-03`, **`Holm p = 1.22e-02`**)
   - Reason: leaving covered frames un-pruned while down-weighting them in `S_i` leaves them decaying in `UtilityQueue` during congestion rather than transmitting them immediately under LIFO (`freshness_only`).
4. **Negative Metric Trade-off (`stale_fraction` & `bytes_wasted_mb`)**:
   - In `adverse_space_weather` (`primary_cov020`), `freshness_only` still achieves lower stale fraction (`10.22%` vs `14.72%`) and fewer wasted bytes (`42.65 MB` vs `59.28 MB`) than `ra_halo_knapsack`, even though `ra_halo_knapsack` achieves higher delivered utility (`9.560` vs `9.114`) and event recall (`79.77%` vs `63.83%`).

---

## 2. Paired Hypothesis Tests (All Variants, Disjoint Seeds `2001..2020`, `N = 20`)

All paired-difference SDs exceeded `0.01` (`diff_sd in [0.1166, 0.6019]`), so no `d` or `p` values required suppression.

| Variant | Scenario | Comparison | Mean Diff | Diff SD | 95% CI | Cohen `d` | `t` | Raw `p` | Wilcoxon `p` | Holm `p` (4-Test Family) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **primary_cov020** (`0.20`) | `adverse_space_weather` | `ra_halo_knapsack vs halo_knapsack` | **+0.4556** | 0.2257 | [+0.3499, +0.5612] | 2.018 | 9.025 | 2.6756e-08 | 1.9073e-06 | **1.0702e-07** |
| **primary_cov020** (`0.20`) | `adverse_space_weather` | `ra_halo_knapsack vs freshness_only` | **+0.4460** | 0.3112 | [+0.3004, +0.5917] | 1.433 | 6.409 | 3.8121e-06 | 5.7220e-06 | **1.1436e-05** |
| **primary_cov020** (`0.20`) | `intermittent_downlink` | `ra_halo_knapsack vs halo_knapsack` | **+0.1384** | 0.1926 | [+0.0482, +0.2285] | 0.718 | 3.213 | 4.5767e-03 | 6.2103e-03 | **8.4034e-03** |
| **primary_cov020** (`0.20`) | `intermittent_downlink` | `ra_halo_knapsack vs freshness_only` | **+0.2611** | 0.3592 | [+0.0930, +0.4292] | 0.727 | 3.251 | 4.2017e-03 | 1.6899e-03 | **8.4034e-03** |
| `secondary_cov005` (`0.05`) | `adverse_space_weather` | `ra_halo_knapsack vs halo_knapsack` | +0.2640 | 0.2007 | [+0.1701, +0.3579] | 1.316 | 5.883 | 1.1516e-05 | 1.3351e-05 | 4.6063e-05 |
| `secondary_cov005` (`0.05`) | `adverse_space_weather` | `ra_halo_knapsack vs freshness_only` | +0.0604 | 0.2972 | [-0.0787, +0.1995] | 0.203 | 0.909 | 3.7476e-01 | 2.4549e-01 | **3.7476e-01 (NS)** |
| `secondary_cov005` (`0.05`) | `intermittent_downlink` | `ra_halo_knapsack vs halo_knapsack` | +0.0779 | 0.1166 | [+0.0233, +0.1324] | 0.668 | 2.986 | 7.5917e-03 | 1.4097e-02 | 2.2775e-02 |
| `secondary_cov005` (`0.05`) | `intermittent_downlink` | `ra_halo_knapsack vs freshness_only` | +0.0943 | 0.1992 | [+0.0011, +0.1876] | 0.474 | 2.118 | 4.7588e-02 | 3.6234e-02 | **9.5177e-02 (NS)** |
| `optional_score_only_cov005` | `adverse_space_weather` | `ra_halo_knapsack vs halo_knapsack` | +0.2894 | 0.2696 | [+0.1633, +0.4156] | 1.074 | 4.801 | 1.2405e-04 | 5.8556e-04 | 3.7215e-04 |
| `optional_score_only_cov005` | `adverse_space_weather` | `ra_halo_knapsack vs freshness_only` | **-1.2675** | 0.4749 | [-1.4898, -1.0453] | -2.669 | -11.937 | 2.8330e-10 | 3.8147e-06 | **1.1332e-09 (NEG)** |
| `optional_score_only_cov005` | `intermittent_downlink` | `ra_halo_knapsack vs halo_knapsack` | +0.0897 | 0.1678 | [+0.0112, +0.1683] | 0.535 | 2.392 | 2.7260e-02 | 4.0136e-02 | 2.7260e-02 |
| `optional_score_only_cov005` | `intermittent_downlink` | `ra_halo_knapsack vs freshness_only` | **-0.4154** | 0.6019 | [-0.6971, -0.1337] | -0.690 | -3.086 | 6.0782e-03 | 8.3084e-03 | **1.2156e-02 (NEG)** |

---

## 3. Scenario-Method Performance & Per-Stage Drop Means (`N = 20`)

| Variant | Scenario | Method | `utility_per_pass` (Mean +/- SD) | `stale_fraction` | `bytes_wasted_mb` | `event_recall` | `deadline_miss_rate` | `drops_qual` | `drops_dedup` | `pruned_cov` | `pruned_exp_uncov` | `evicted` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `primary_cov020` | `adverse_space_weather` | `freshness_only` | 9.1135 +/- 1.8185 | 10.22% | 42.65 | 63.83% | 78.03% | 214.9 | 855.8 | 13.20 | 250.50 | 0.0 |
| `primary_cov020` | `adverse_space_weather` | `halo_knapsack` | 9.1040 +/- 1.6803 | 16.98% | 68.72 | 59.02% | 79.10% | 214.9 | 855.8 | 6.85 | 262.15 | 0.0 |
| `primary_cov020` | `adverse_space_weather` | `ra_halo_knapsack` | **9.5595 +/- 1.7406** | 14.72% | 59.28 | **79.77%** | 78.66% | 214.9 | 855.8 | 3.20 | 240.65 | 0.0 |
| `primary_cov020` | `intermittent_downlink` | `freshness_only` | 11.9216 +/- 1.5322 | 10.92% | 61.70 | 81.26% | 70.49% | 214.9 | 855.8 | 2.75 | 229.85 | 0.0 |
| `primary_cov020` | `intermittent_downlink` | `halo_knapsack` | 12.0443 +/- 1.4783 | 11.26% | 62.20 | 80.61% | 70.63% | 214.9 | 855.8 | 0.45 | 234.25 | 0.0 |
| `primary_cov020` | `intermittent_downlink` | `ra_halo_knapsack` | **12.1827 +/- 1.4731** | 10.83% | 60.49 | **85.28%** | 70.35% | 214.9 | 855.8 | 0.00 | 228.20 | 0.0 |
| `secondary_cov005` | `adverse_space_weather` | `freshness_only` | 7.7026 +/- 1.4943 | 11.51% | 48.05 | 39.25% | 78.42% | 214.9 | 855.8 | 40.50 | 246.80 | 0.0 |
| `secondary_cov005` | `adverse_space_weather` | `halo_knapsack` | 7.4990 +/- 1.4109 | 17.17% | 68.67 | 30.33% | 79.38% | 214.9 | 855.8 | 40.50 | 257.50 | 0.0 |
| `secondary_cov005` | `adverse_space_weather` | `ra_halo_knapsack` | 7.7630 +/- 1.4431 | 15.43% | 62.24 | 45.05% | 78.97% | 214.9 | 855.8 | 40.50 | 238.55 | 0.0 |
| `secondary_cov005` | `intermittent_downlink` | `freshness_only` | 9.7024 +/- 1.3764 | 10.76% | 57.88 | 46.40% | 72.02% | 214.9 | 855.8 | 40.25 | 228.80 | 0.0 |
| `secondary_cov005` | `intermittent_downlink` | `halo_knapsack` | 9.7189 +/- 1.3991 | 10.99% | 57.86 | 44.95% | 72.15% | 214.9 | 855.8 | 40.25 | 231.50 | 0.0 |
| `secondary_cov005` | `intermittent_downlink` | `ra_halo_knapsack` | 9.7967 +/- 1.4453 | 10.95% | 58.20 | 47.66% | 72.00% | 214.9 | 855.8 | 40.25 | 227.55 | 0.0 |
| `optional_score_only_cov005` | `adverse_space_weather` | `freshness_only` | **9.1231 +/- 1.8287** | **10.16%** | **42.27** | **64.44%** | **78.02%** | 214.9 | 855.8 | 0.00 | 250.55 | 0.0 |
| `optional_score_only_cov005` | `adverse_space_weather` | `halo_knapsack` | 7.5662 +/- 1.4487 | 17.07% | 68.44 | 31.31% | 79.30% | 214.9 | 855.8 | 0.00 | 257.50 | 0.0 |
| `optional_score_only_cov005` | `adverse_space_weather` | `ra_halo_knapsack` | 7.8556 +/- 1.5013 | 15.55% | 62.65 | 46.68% | 78.95% | 214.9 | 855.8 | 0.00 | 238.70 | 0.0 |
| `optional_score_only_cov005` | `intermittent_downlink` | `freshness_only` | **11.9395 +/- 1.5397** | 10.77% | 60.84 | **82.24%** | 70.43% | 214.9 | 855.8 | 0.00 | 229.95 | 0.0 |
| `optional_score_only_cov005` | `intermittent_downlink` | `halo_knapsack` | 11.4344 +/- 1.7993 | 10.43% | 57.68 | 73.23% | 70.37% | 214.9 | 855.8 | 0.00 | 231.45 | 0.0 |
| `optional_score_only_cov005` | `intermittent_downlink` | `ra_halo_knapsack` | 11.5242 +/- 1.7609 | 10.35% | 57.81 | 75.47% | 70.23% | 214.9 | 855.8 | 0.00 | 227.70 | 0.0 |
