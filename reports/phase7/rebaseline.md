# Phase 2 Re-Baseline Report: Post-Defect-Fix Empirical Evaluation

**Branch**: `research/ra-halo-realistic`  
**Sample Size**: $N = 20$ paired seeds (`42..61`) across 7 scenario families (`1,480` trials)  
**Baseline Snapshot**: `results/baseline_prefix/phase5_scenario_summary.csv` (and raw `b863feb:results/raw/phase5_raw_trials.csv`)  
**New Output**: `results/processed/phase5_scenario_summary.csv` and `results/processed/phase5_paired_tests.csv`

---

## 1. Executive Verdict: Does RA-HALO's Advantage Survive?

After fixing the collapsed MobileNetV3-Small classifier (which previously predicted `'highway'` with `m ≈ 0.6135` and `λ = 0.02` for all inputs):

1. **Under Adverse Space Weather (`adverse_space_weather`) — SURVIVES (Reduced Magnitude)**:
   - `ra_halo_knapsack vs halo_knapsack`: Mean difference dropped from `+0.7551` ($d = 3.471$, $p = 3.00 \times 10^{-12}$) to **`+0.3878`** ($d = 1.689$, $t = 7.552$, $p = 3.90 \times 10^{-7}$, Wilcoxon $p = 1.91 \times 10^{-6}$, Holm-Bonferroni $p = 0.00001$). Statistically significant. Event recall improves from `26.54%` to **`40.00%`**.
   - `ra_halo_greedy vs halo_greedy`: Mean difference **`+0.3253`** ($d = 1.306$, $p = 1.26 \times 10^{-5}$, Holm-Bonferroni $p = 0.00015$). Statistically significant.
2. **Under Intermittent Downlink (`intermittent_downlink`) — WEAKENED / FAILS HOLM-BONFERRONI**:
   - `ra_halo_knapsack vs halo_knapsack`: Mean difference dropped from `+0.4019` ($d = 1.049$, Holm-Bonferroni $p = 0.00158$) to **`+0.1616`** ($d = 0.602$, $t = 2.692$, unadjusted $p = 0.01444$, Wilcoxon $p = 0.00679$), with **Holm-Bonferroni adjusted $p = 0.11554 > 0.05$ (`sig_holm_bonferroni = False`)**.
   - `ra_halo_greedy vs halo_greedy`: **Advantage disappeared** (`+0.0039`, $d = 0.016$, $p = 0.9427$, Holm-Bonferroni $p = 1.00000$).
3. **Under High Workload Burst (`high_workload_burst`) — DISAPPEARED**:
   - `ra_halo_knapsack vs halo_knapsack`: Dropped from `+0.1370` ($d = 1.333$, $p = 9.79 \times 10^{-6}$) to **`+0.0033`** ($d = 0.171$, $t = 0.766$, $p = 0.45285$, Wilcoxon $p = 0.68583$, Holm-Bonferroni $p = 1.00000$).
   - `ra_halo_greedy vs halo_greedy`: Significantly **negative** (`-0.2435`, $d = -1.783$, $p = 1.76 \times 10^{-7}$, Holm-Bonferroni $p = 0.00000$).
4. **vs. `freshness_only` and `classifier_only` — RA-HALO STILL TRAILS ON RAW UTILITY**:
   - Across all 7 scenarios with `config.yaml` defaults (`θ = 0.15`, `covered_area_base_score = 0.05`), both `freshness_only` and `classifier_only` achieve higher `utility_per_pass` and `event_recall` than `ra_halo_knapsack` (`14.713` and `15.046` vs `12.113` in `nominal`; `9.296` and `9.341` vs `8.096` in `adverse_space_weather`).
5. **Deterministic Equivalence (`nominal`, `storage_pressure_high`, `storage_pressure_low`, `infrequent_contacts`)**:
   - `ra_halo_knapsack vs halo_knapsack` remains identically `0.0000` (`p = 1.0`).

---

## 2. Baseline (`baseline_prefix`) vs. Re-Baseline Comparison

Format in each cell: **`baseline_prefix` -> `new`** (`N = 20` paired seeds per scenario, `config.yaml` defaults: `θ = 0.15`, `covered_area_base_score = 0.05`).

| Scenario | Method | `utility_per_pass` | `stale_fraction` (%) | `bytes_wasted_mb` | `event_recall` (%) | `deadline_miss_rate` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `nominal` | `random` | 18.005 -> 18.005 | 35.00% -> 35.00% | 369.67 -> 369.67 | 39.11% -> 39.11% | 51.26% -> 51.26% |
| `nominal` | `classifier_only` | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| `nominal` | `freshness_only` | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| `nominal` | `halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `nominal` | `ra_halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `intermittent_downlink` | `random` | 10.901 -> 10.901 | 34.97% -> 34.97% | 231.70 -> 231.70 | 14.77% -> 14.77% | 69.03% -> 69.03% |
| `intermittent_downlink` | `classifier_only` | 12.966 -> 12.886 | 17.56% -> 20.85% | 124.48 -> 146.90 | 90.51% -> 89.35% | 65.54% -> 66.86% |
| `intermittent_downlink` | `freshness_only` | 13.559 -> 12.887 | 8.33% -> 8.01% | 59.32 -> 50.40 | 82.38% -> 77.95% | 61.64% -> 66.43% |
| `intermittent_downlink` | `halo_knapsack` | 10.980 -> 10.557 | 14.19% -> 9.03% | 97.12 -> 53.76 | 38.41% -> 37.94% | 64.59% -> 68.38% |
| `intermittent_downlink` | `ra_halo_knapsack` | 11.382 -> 10.718 | 11.85% -> 8.65% | 81.94 -> 52.92 | 50.09% -> 43.27% | 63.47% -> 68.07% |
| `adverse_space_weather` | `random` | 6.300 -> 6.300 | 35.92% -> 35.92% | 139.24 -> 139.24 | 5.28% -> 5.28% | 81.77% -> 81.77% |
| `adverse_space_weather` | `classifier_only` | 9.049 -> 9.341 | 19.43% -> 22.83% | 83.69 -> 99.45 | 85.79% -> 78.36% | 78.73% -> 79.57% |
| `adverse_space_weather` | `freshness_only` | 9.154 -> 9.296 | 6.50% -> 7.92% | 27.70 -> 33.28 | 58.60% -> 58.83% | 75.28% -> 76.50% |
| `adverse_space_weather` | `halo_knapsack` | 7.014 -> 7.708 | 21.78% -> 14.83% | 94.31 -> 61.02 | 15.19% -> 26.54% | 77.96% -> 77.70% |
| `adverse_space_weather` | `ra_halo_knapsack` | 7.769 -> 8.096 | 17.27% -> 12.71% | 73.63 -> 52.20 | 37.85% -> 40.00% | 76.27% -> 77.17% |
| `storage_pressure_high` | `random` | 18.798 -> 18.798 | 34.52% -> 34.52% | 362.10 -> 362.10 | 54.81% -> 54.81% | 50.87% -> 50.87% |
| `storage_pressure_high` | `classifier_only` | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| `storage_pressure_high` | `freshness_only` | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| `storage_pressure_high` | `halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `storage_pressure_high` | `ra_halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `storage_pressure_low` | `random` | 17.951 -> 17.951 | 35.49% -> 35.49% | 375.58 -> 375.58 | 39.49% -> 39.49% | 51.61% -> 51.61% |
| `storage_pressure_low` | `classifier_only` | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| `storage_pressure_low` | `freshness_only` | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| `storage_pressure_low` | `halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `storage_pressure_low` | `ra_halo_knapsack` | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| `infrequent_contacts` | `random` | 34.960 -> 34.960 | 33.37% -> 33.37% | 305.48 -> 305.48 | 31.35% -> 31.35% | 56.27% -> 56.27% |
| `infrequent_contacts` | `classifier_only` | 29.514 -> 29.245 | 15.22% -> 15.37% | 113.21 -> 114.06 | 75.56% -> 75.80% | 62.93% -> 62.99% |
| `infrequent_contacts` | `freshness_only` | 30.736 -> 26.978 | 6.45% -> 5.20% | 47.88 -> 30.53 | 74.77% -> 60.56% | 59.10% -> 67.09% |
| `infrequent_contacts` | `halo_knapsack` | 23.987 -> 20.682 | 6.43% -> 5.67% | 44.08 -> 30.53 | 24.30% -> 16.91% | 62.28% -> 69.83% |
| `infrequent_contacts` | `ra_halo_knapsack` | 23.987 -> 20.682 | 6.43% -> 5.67% | 44.08 -> 30.53 | 24.30% -> 16.91% | 62.28% -> 69.83% |
| `high_workload_burst` | `random` | 14.857 -> 14.857 | 44.77% -> 44.77% | 490.39 -> 490.39 | 7.31% -> 7.31% | 86.07% -> 86.07% |
| `high_workload_burst` | `classifier_only` | 24.925 -> 24.578 | 14.89% -> 18.34% | 167.96 -> 205.76 | 95.20% -> 95.12% | 81.20% -> 81.96% |
| `high_workload_burst` | `freshness_only` | 26.088 -> 24.810 | 4.27% -> 3.70% | 48.22 -> 35.49 | 90.18% -> 86.94% | 78.86% -> 81.69% |
| `high_workload_burst` | `halo_knapsack` | 18.052 -> 16.037 | 6.74% -> 4.48% | 69.68 -> 37.42 | 53.95% -> 46.32% | 80.91% -> 84.22% |
| `high_workload_burst` | `ra_halo_knapsack` | 18.189 -> 16.041 | 5.92% -> 4.46% | 62.18 -> 37.30 | 54.15% -> 46.32% | 80.74% -> 84.21% |

---

## 3. Paired Statistical Hypothesis Tests (`baseline_prefix` vs. `new`)

| Scenario | Comparison | Old Mean Diff ($d$) | New Mean Diff ($d$) | New $t$ | New $p$ ($t$-test) | New Wilcoxon $p$ | New Holm-Bonferroni $p$ | Survives ($\alpha=0.05$ Holm)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `intermittent_downlink` | `ra_halo_knapsack vs halo_knapsack` | +0.4019 ($1.049$) | **+0.1616** ($0.602$) | 2.692 | `0.01444` | `0.00679` | `0.11554` | **NO** |
| `intermittent_downlink` | `ra_halo_greedy vs halo_greedy` | +0.2479 ($0.568$) | **+0.0039** ($0.016$) | 0.073 | `0.94269` | `0.92728` | `1.00000` | **NO** |
| `intermittent_downlink` | `ra_halo_knapsack vs freshness_only` | -2.1766 ($-4.141$) | **-2.1686** ($-4.624$) | -20.681 | `1.73e-14` | `1.91e-06` | `0.00000` | Worse than Freshness-Only |
| `adverse_space_weather` | `ra_halo_knapsack vs halo_knapsack` | +0.7551 ($3.471$) | **+0.3878** ($1.689$) | 7.552 | `3.90e-07` | `1.91e-06` | `0.00001` | **YES** |
| `adverse_space_weather` | `ra_halo_greedy vs halo_greedy` | +0.6073 ($1.913$) | **+0.3253** ($1.306$) | 5.842 | `1.26e-05` | `1.91e-05` | `0.00015` | **YES** |
| `adverse_space_weather` | `ra_halo_knapsack vs freshness_only` | -1.3853 ($-2.761$) | **-1.2001** ($-2.486$) | -11.119 | `9.28e-10` | `1.91e-06` | `0.00000` | Worse than Freshness-Only |
| `high_workload_burst` | `ra_halo_knapsack vs halo_knapsack` | +0.1370 ($1.333$) | **+0.0033** ($0.171$) | 0.766 | `0.45285` | `0.68583` | `1.00000` | **NO** |
| `high_workload_burst` | `ra_halo_greedy vs halo_greedy` | -0.2845 ($-1.902$) | **-0.2435** ($-1.783$) | -7.972 | `1.76e-07` | `3.81e-06` | `0.00000` | **NO (negative)** |
| `nominal` | `ra_halo_knapsack vs halo_knapsack` | 0.0000 ($0.000$) | **0.0000** ($0.000$) | — | — | — | `1.00000` | Equivalence |

---

## 4. Covered-Area Clamp Ablation (`0.05` vs. `0.20`, $N = 20$ Paired Seeds)

Comparing Phase 1 Item 4 variants `(a) covered_area_base_score = 0.05` (current clamp) vs `(b) covered_area_base_score = 0.20` (non-expiring clamp at capture time; `results/processed/covered_area_ablation_summary.csv`):

| Scenario | Method | `utility_per_pass` (`0.05` vs `0.20`) | `stale_fraction` (`0.05` vs `0.20`) | `bytes_wasted_mb` (`0.05` vs `0.20`) | `event_recall` (`0.05` vs `0.20`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `nominal` | `halo_knapsack` | 12.1131 vs **14.7128** | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs **86.03%** |
| `nominal` | `ra_halo_knapsack` | 12.1131 vs **14.7128** | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs **86.03%** |
| `intermittent_downlink` | `halo_knapsack` | 10.5568 vs **12.8620** | 9.03% vs 9.17% | 53.76 vs 56.73 | 37.94% vs **73.97%** |
| `intermittent_downlink` | `ra_halo_knapsack` | 10.7184 vs **13.0396** | 8.65% vs 9.11% | 52.92 vs 57.86 | 43.27% vs **80.23%** |
| `adverse_space_weather` | `halo_knapsack` | 7.7081 vs **9.4166** | 14.83% vs 13.63% | 61.02 vs 56.32 | 26.54% vs **57.15%** |
| `adverse_space_weather` | `ra_halo_knapsack` | 8.0958 vs **10.0001** | 12.71% vs 12.00% | 52.20 vs 49.14 | 40.00% vs **76.26%** |
| `high_workload_burst` | `halo_knapsack` | 16.0375 vs **24.6887** | 4.48% vs 4.40% | 37.42 vs 42.71 | 46.32% vs **85.31%** |
| `high_workload_burst` | `ra_halo_knapsack` | 16.0407 vs **24.7789** | 4.46% vs 4.35% | 37.30 vs 42.25 | 46.32% vs **87.32%** |

Paired `ra_halo_knapsack vs halo_knapsack` under `covered_area_base_score = 0.20`:
- `nominal`: diff `0.0000` ($p = 1.0$)
- `intermittent_downlink`: diff `+0.1776`, Cohen's $d = 0.638$, $t = 2.853$, $p = 0.01017$ (also exceeds `freshness_only = 12.887` in mean)
- `adverse_space_weather`: diff `+0.5835`, Cohen's $d = 1.988$, $t = 8.893$, $p = 3.36 \times 10^{-8}$ (also exceeds `freshness_only = 9.296` in mean)
- `high_workload_burst`: diff `+0.0902`, Cohen's $d = 0.636$, $t = 2.846$, $p = 0.01033$

*(Toy exact solver check remained unchanged: `0.42%` mean gap, `0` constraint violations across 50 instances.)*
