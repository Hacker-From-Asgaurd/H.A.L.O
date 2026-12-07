# Phase 2 Re-Baseline Report: Post-Defect-Fix Empirical Evaluation

**Branch**: research/ra-halo-realistic  
**Protocol Status**: **Exploratory, Post-Hoc Protocol** (all 33 tests in Section 3 below)  
**Sample Size**: N = 20 paired seeds (42..61) across 7 scenario families (1,480 trials for 0.05; 320 paired trials across 4 scenarios for 0.20)  
**Baseline Snapshot**: results/baseline_prefix/phase5_scenario_summary.csv (and raw b863feb:results/raw/phase5_raw_trials.csv)  
**New Output**: results/processed/phase5_scenario_summary.csv, results/processed/phase5_paired_tests.csv, results/processed/covered_area_ablation_summary.csv, and results/processed/phase2_full_holm_family.csv

---

## 0. Audit Disclosure: Protocol Chronology & Design-Intent Criterion

From `git log --stat --format='%h %ad %s'`:

- `a584362` Sun Dec 6 16:55:48 2026 +0530 — committed the first N=20 Phase 2 result files (`results/raw/phase5_raw_trials.csv`, `results/processed/phase5_scenario_summary.csv`, `results/processed/covered_area_ablation_020.csv`) and initial `reports/phase7/rebaseline.md`.
- `3c4f490` Mon Dec 7 13:18:38 2026 +0530 — committed `reports/phase7/rebaseline_protocol.md`.

**Explicit Audit Disclosures**:
1. `reports/phase7/rebaseline_protocol.md` was **NOT** committed before the first N=20 result files were generated; it was authored and committed post-hoc after `a584362`. Accordingly, **all 33 tests in this report are labeled exploratory, post-hoc protocol**.
2. **Non-Independent Duplicate Scenarios**: `nominal`, `storage_pressure_high`, and `storage_pressure_low` produce **identical, non-independent outputs** across all smart baselines and HALO/RA-HALO methods (`classifier_only`, `freshness_only`, `utility_only`, `edf`, `halo_greedy`, `halo_knapsack`, `ra_halo_greedy`, `ra_halo_knapsack`); only `fifo` and `random` differ under `storage_pressure_high`.
3. **Sign Flip Between `covered_area` Variants**: In `adverse_space_weather`, the sign of `ra_halo_knapsack vs freshness_only` **flips** between `covered_area_base_score = 0.05` (**`-1.2001`**, `95% CI [-1.4260, -0.9742]`) and `covered_area_base_score = 0.20` (**`+0.7042`**, `95% CI [+0.5035, +0.9049]`).
4. **Survival Eviction Not Exercised**: At the benchmark default `500 MB` capacity, `evicted_storage = 0` across all HALO/RA-HALO runs, and **`ra_halo_no_risk_eviction` equals `ra_halo_greedy` in all non-timing metrics (`max abs diff = 0.0`)**. Survival-guided buffer eviction is not empirically demonstrated in these trials.
5. **Suppression Rule for Low-Variance Differences**: For tests with paired-difference `SD < 0.01`, only mean difference and 95% CI are reported; Cohen's `d` and `p` values are suppressed.

**Design-Intent Criterion** (`covered_area_base_score * alert_boost >= theta` with `theta = 0.15`):
- **Variant (a) `covered_area_base_score = 0.05`** (default):
  - `ALT-001` (`A = 3.0`): `0.05 * 3.0 = 0.15 == theta` (survives only at exact `Delta_t = 0` under `U < theta - 1e-12`; pruned for any `Delta_t > 0`).
  - `ALT-002` (`A = 2.2`): `0.05 * 2.2 = 0.11 < 0.15` (**Fails** criterion; pruned at capture).
- **Variant (b) `covered_area_base_score = 0.20`**:
  - `ALT-001` (`A = 3.0`): `0.20 * 3.0 = 0.60 >= 0.15` (**Satisfies** criterion).
  - `ALT-002` (`A = 2.2`): `0.20 * 2.2 = 0.44 >= 0.15` (**Satisfies** criterion).

---

## 1. Executive Verdict (Exploratory, Post-Hoc Protocol)

After fixing the collapsed MobileNetV3-Small classifier (which previously predicted `highway` with `m ~= 0.6135` and `lambda = 0.02` for all inputs):

1. **Under Adverse Space Weather (`adverse_space_weather`) — SURVIVES vs `halo_knapsack`; FLIPS vs `freshness_only`**:
   - Under `0.05`: `ra_halo_knapsack vs halo_knapsack` diff = **`+0.3878`** (`95% CI [+0.2803, +0.4952]`, `d = 1.689`, raw `p = 3.90e-07`, Holm-33 `p = 9.37e-06`, Filtered Holm-23 `p = 6.24e-06`).
   - Under `0.20`: `ra_halo_knapsack vs halo_knapsack` diff = **`+0.5835`** (`95% CI [+0.4461, +0.7208]`, `d = 1.988`, raw `p = 3.36e-08`, Holm-33 `p = 8.75e-07`, Filtered Holm-23 `p = 6.06e-07`).
   - **Sign Flip vs `freshness_only`**: Under `0.05`, `ra_halo_knapsack` trails `freshness_only` (**`-1.2001`**, `95% CI [-1.4260, -0.9742]`); under `0.20`, `ra_halo_knapsack` leads `freshness_only` (**`+0.7042`**, `95% CI [+0.5035, +0.9049]`, Filtered Holm-23 `p = 8.75e-06`).
2. **Under Intermittent Downlink (`intermittent_downlink`) — WEAKENED / FAILS FULL-FAMILY HOLM**:
   - Under `0.05`: `ra_halo_knapsack vs halo_knapsack` diff = **`+0.1616`** (`d = 0.602`, raw `p = 0.01444`, Holm-33 `p = 0.15886`, Filtered Holm-23 `p = 0.08150 > 0.05`).
   - Under `0.20`: `ra_halo_knapsack vs halo_knapsack` diff = **`+0.1776`** (`d = 0.638`, raw `p = 0.01017`; Filtered Within-0.20 Holm `p = 0.04528 < 0.05`, but Full Holm-33 `p = 0.14242` and Filtered Holm-23 `p = 0.08150 > 0.05`).
   - Under `0.05`, `ra_halo_greedy vs halo_greedy` disappeared (`+0.0039`, `d = 0.016`, raw `p = 0.94269`).
3. **Under High Workload Burst (`high_workload_burst`) — DISAPPEARED / FAILS FULL-FAMILY HOLM**:
   - Under `0.05`: `ra_halo_knapsack vs halo_knapsack` dropped to **`+0.0033`** (`d = 0.171`, raw `p = 0.45285`).
   - Under `0.20`: `ra_halo_knapsack vs halo_knapsack` diff = **`+0.0902`** (`d = 0.636`, raw `p = 0.01033`, Filtered Within-0.20 Holm `p = 0.04528`, Filtered Holm-23 `p = 0.08150`), while vs `freshness_only` is **`-0.0311`** (raw `p = 0.00906`, Filtered Holm-23 `p = 0.08150`).
   - `ra_halo_greedy vs halo_greedy` is negative under both `0.05` (`-0.2435`) and `0.20` (`-0.2049`).
4. **vs. `freshness_only` under `0.05` — RA-HALO TRAILS ACROSS ALL SCENARIOS**:
   - Under `0.05`, `freshness_only` achieves higher `utility_per_pass` than `ra_halo_knapsack` in every scenario (`-2.5996` in `nominal` [`SD=0.0017 < 0.01`, `d` and `p` suppressed], `-2.1686` in `intermittent_downlink`, `-1.2001` in `adverse_space_weather`, `-6.2965` in `infrequent_contacts`, `-8.7692` in `high_workload_burst`).
5. **Non-Independent Deterministic Scenarios & Suppression**:
   - `nominal`, `storage_pressure_high`, and `storage_pressure_low` produce identical, non-independent outputs for all smart baselines and HALO/RA-HALO methods. Exact-tie tests (`diff = +0.0000`, `SD = 0.0000 < 0.01`) have `d` and `p` suppressed.
6. **Survival Eviction Ablation (`ra_halo_no_risk_eviction`)**:
   - Equals `ra_halo_greedy` in **all** non-timing metrics (`max abs diff = 0.0` in both stochastic scenarios; `evicted_storage = 0`).

---

## 2. Full Baseline (`baseline_prefix`) vs. Re-Baseline Comparison (All 74 Scenario-Method Rows)

Format: `baseline_prefix -> new` (`N = 20` paired seeds per scenario, `config.yaml` defaults: `theta = 0.15`, `covered_area_base_score = 0.05`).  
Note: Rows marked `*(non-indep., ident. HALO/smart)*` produce identical deterministic outputs across `nominal`, `storage_pressure_high`, and `storage_pressure_low`.

| Scenario | Method | `utility_per_pass` | `stale_fraction` (%) | `bytes_wasted_mb` | `event_recall` (%) | `deadline_miss_rate` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| nominal | fifo | 11.812 -> 11.812 | 56.60% -> 56.60% | 646.17 -> 646.17 | 27.34% -> 27.34% | 67.51% -> 67.51% |
| nominal | random | 18.005 -> 18.005 | 35.00% -> 35.00% | 369.67 -> 369.67 | 39.11% -> 39.11% | 51.26% -> 51.26% |
| nominal *(non-indep., ident. HALO/smart)* | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| nominal *(non-indep., ident. HALO/smart)* | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| nominal *(non-indep., ident. HALO/smart)* | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| nominal *(non-indep., ident. HALO/smart)* | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| nominal *(non-indep., ident. HALO/smart)* | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| nominal *(non-indep., ident. HALO/smart)* | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| nominal *(non-indep., ident. HALO/smart)* | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| nominal *(non-indep., ident. HALO/smart)* | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| intermittent_downlink | fifo | 6.843 -> 6.843 | 56.98% -> 56.98% | 410.24 -> 410.24 | 3.27% -> 3.27% | 79.59% -> 79.59% |
| intermittent_downlink | random | 10.901 -> 10.901 | 34.97% -> 34.97% | 231.70 -> 231.70 | 14.77% -> 14.77% | 69.03% -> 69.03% |
| intermittent_downlink | classifier_only | 12.966 -> 12.886 | 17.56% -> 20.85% | 124.48 -> 146.90 | 90.51% -> 89.35% | 65.54% -> 66.86% |
| intermittent_downlink | freshness_only | 13.559 -> 12.887 | 8.33% -> 8.01% | 59.32 -> 50.40 | 82.38% -> 77.95% | 61.64% -> 66.43% |
| intermittent_downlink | utility_only | 11.785 -> 12.094 | 18.49% -> 17.92% | 130.18 -> 126.97 | 65.33% -> 67.90% | 65.10% -> 65.11% |
| intermittent_downlink | edf | 10.063 -> 9.970 | 17.76% -> 15.53% | 123.04 -> 92.62 | 16.17% -> 40.70% | 66.38% -> 70.51% |
| intermittent_downlink | halo_greedy | 10.670 -> 10.116 | 19.47% -> 15.96% | 133.88 -> 93.77 | 39.58% -> 38.46% | 66.50% -> 70.61% |
| intermittent_downlink | halo_knapsack | 10.980 -> 10.557 | 14.19% -> 9.03% | 97.12 -> 53.76 | 38.41% -> 37.94% | 64.59% -> 68.38% |
| intermittent_downlink | ra_halo_greedy | 10.918 -> 10.120 | 18.41% -> 16.77% | 125.97 -> 100.32 | 50.42% -> 43.27% | 65.94% -> 70.77% |
| intermittent_downlink | ra_halo_knapsack | 11.382 -> 10.718 | 11.85% -> 8.65% | 81.94 -> 52.92 | 50.09% -> 43.27% | 63.47% -> 68.07% |
| intermittent_downlink | ra_halo_no_risk_eviction | 10.918 -> 10.120 | 18.41% -> 16.77% | 125.97 -> 100.32 | 50.42% -> 43.27% | 65.94% -> 70.77% |
| intermittent_downlink | ra_halo_deterministic_prior | 10.918 -> 10.119 | 18.41% -> 16.76% | 125.97 -> 100.27 | 50.42% -> 43.27% | 65.94% -> 70.77% |
| adverse_space_weather | fifo | 4.029 -> 4.029 | 57.84% -> 57.84% | 247.79 -> 247.79 | 0.00% -> 0.00% | 88.12% -> 88.12% |
| adverse_space_weather | random | 6.300 -> 6.300 | 35.92% -> 35.92% | 139.24 -> 139.24 | 5.28% -> 5.28% | 81.77% -> 81.77% |
| adverse_space_weather | classifier_only | 9.049 -> 9.341 | 19.43% -> 22.83% | 83.69 -> 99.45 | 85.79% -> 78.36% | 78.73% -> 79.57% |
| adverse_space_weather | freshness_only | 9.154 -> 9.296 | 6.50% -> 7.92% | 27.70 -> 33.28 | 58.60% -> 58.83% | 75.28% -> 76.50% |
| adverse_space_weather | utility_only | 7.694 -> 8.056 | 20.81% -> 19.95% | 91.50 -> 87.70 | 36.82% -> 44.16% | 76.85% -> 77.51% |
| adverse_space_weather | edf | 6.073 -> 6.836 | 19.23% -> 16.82% | 85.48 -> 72.16 | 0.09% -> 27.85% | 78.75% -> 78.95% |
| adverse_space_weather | halo_greedy | 7.089 -> 7.538 | 23.38% -> 18.88% | 102.78 -> 79.52 | 16.59% -> 27.06% | 78.04% -> 78.49% |
| adverse_space_weather | halo_knapsack | 7.014 -> 7.708 | 21.78% -> 14.83% | 94.31 -> 61.02 | 15.19% -> 26.54% | 77.96% -> 77.70% |
| adverse_space_weather | ra_halo_greedy | 7.696 -> 7.863 | 20.05% -> 17.79% | 86.75 -> 74.63 | 37.71% -> 40.14% | 76.79% -> 78.24% |
| adverse_space_weather | ra_halo_knapsack | 7.769 -> 8.096 | 17.27% -> 12.71% | 73.63 -> 52.20 | 37.85% -> 40.00% | 76.27% -> 77.17% |
| adverse_space_weather | ra_halo_no_risk_eviction | 7.696 -> 7.863 | 20.05% -> 17.79% | 86.75 -> 74.63 | 37.71% -> 40.14% | 76.79% -> 78.24% |
| adverse_space_weather | ra_halo_deterministic_prior | 7.693 -> 7.846 | 20.08% -> 17.72% | 86.87 -> 74.34 | 37.71% -> 39.81% | 76.80% -> 78.25% |
| storage_pressure_high | fifo | 15.370 -> 15.370 | 47.74% -> 47.74% | 530.37 -> 530.37 | 54.30% -> 54.30% | 60.78% -> 60.78% |
| storage_pressure_high | random | 18.798 -> 18.798 | 34.52% -> 34.52% | 362.10 -> 362.10 | 54.81% -> 54.81% | 50.87% -> 50.87% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| storage_pressure_high *(non-indep., ident. HALO/smart)* | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_low | fifo | 11.815 -> 11.815 | 56.60% -> 56.60% | 646.12 -> 646.12 | 27.34% -> 27.34% | 67.51% -> 67.51% |
| storage_pressure_low | random | 17.951 -> 17.951 | 35.49% -> 35.49% | 375.58 -> 375.58 | 39.49% -> 39.49% | 51.61% -> 51.61% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| storage_pressure_low *(non-indep., ident. HALO/smart)* | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| infrequent_contacts | fifo | 22.309 -> 22.309 | 56.93% -> 56.93% | 568.98 -> 568.98 | 18.04% -> 18.04% | 71.78% -> 71.78% |
| infrequent_contacts | random | 34.960 -> 34.960 | 33.37% -> 33.37% | 305.48 -> 305.48 | 31.35% -> 31.35% | 56.27% -> 56.27% |
| infrequent_contacts | classifier_only | 29.514 -> 29.245 | 15.22% -> 15.37% | 113.21 -> 114.06 | 75.56% -> 75.80% | 62.93% -> 62.99% |
| infrequent_contacts | freshness_only | 30.736 -> 26.978 | 6.45% -> 5.20% | 47.88 -> 30.53 | 74.77% -> 60.56% | 59.10% -> 67.09% |
| infrequent_contacts | utility_only | 29.404 -> 29.478 | 15.74% -> 15.54% | 113.16 -> 114.05 | 76.08% -> 75.75% | 63.16% -> 63.07% |
| infrequent_contacts | edf | 22.710 -> 19.634 | 15.23% -> 14.75% | 104.50 -> 79.78 | 25.09% -> 16.91% | 65.82% -> 72.72% |
| infrequent_contacts | halo_greedy | 22.749 -> 19.659 | 15.66% -> 14.89% | 102.84 -> 78.10 | 25.56% -> 16.91% | 66.00% -> 72.78% |
| infrequent_contacts | halo_knapsack | 23.987 -> 20.682 | 6.43% -> 5.67% | 44.08 -> 30.53 | 24.30% -> 16.91% | 62.28% -> 69.83% |
| infrequent_contacts | ra_halo_greedy | 22.574 -> 19.472 | 16.67% -> 15.67% | 110.41 -> 84.59 | 25.37% -> 16.91% | 66.41% -> 73.07% |
| infrequent_contacts | ra_halo_knapsack | 23.987 -> 20.682 | 6.43% -> 5.67% | 44.08 -> 30.53 | 24.30% -> 16.91% | 62.28% -> 69.83% |
| high_workload_burst | fifo | 8.020 -> 8.020 | 73.24% -> 73.24% | 855.43 -> 855.43 | 4.30% -> 4.30% | 93.28% -> 93.28% |
| high_workload_burst | random | 14.857 -> 14.857 | 44.77% -> 44.77% | 490.39 -> 490.39 | 7.31% -> 7.31% | 86.07% -> 86.07% |
| high_workload_burst | classifier_only | 24.925 -> 24.578 | 14.89% -> 18.34% | 167.96 -> 205.76 | 95.20% -> 95.12% | 81.20% -> 81.96% |
| high_workload_burst | freshness_only | 26.088 -> 24.810 | 4.27% -> 3.70% | 48.22 -> 35.49 | 90.18% -> 86.94% | 78.86% -> 81.69% |
| high_workload_burst | utility_only | 22.691 -> 23.200 | 13.94% -> 14.18% | 159.55 -> 163.30 | 80.03% -> 82.28% | 80.91% -> 80.93% |
| high_workload_burst | edf | 17.207 -> 14.899 | 12.31% -> 13.81% | 128.48 -> 116.88 | 51.55% -> 46.32% | 82.00% -> 85.77% |
| high_workload_burst | halo_greedy | 17.352 -> 15.237 | 13.39% -> 12.05% | 140.34 -> 103.83 | 54.16% -> 46.32% | 82.21% -> 85.48% |
| high_workload_burst | halo_knapsack | 18.052 -> 16.037 | 6.74% -> 4.48% | 69.68 -> 37.42 | 53.95% -> 46.32% | 80.91% -> 84.22% |
| high_workload_burst | ra_halo_greedy | 17.068 -> 14.993 | 15.29% -> 13.89% | 162.23 -> 120.25 | 54.23% -> 46.32% | 82.60% -> 85.78% |
| high_workload_burst | ra_halo_knapsack | 18.189 -> 16.041 | 5.92% -> 4.46% | 62.18 -> 37.30 | 54.15% -> 46.32% | 80.74% -> 84.21% |

---

## 3. Exploratory, Post-Hoc Hypothesis Family (All 33 Tests & Filtered 23-Test Recompute)

**Protocol Label**: Every test below belongs to an **exploratory, post-hoc protocol** (`rebaseline_protocol.md` was committed after these `N=20` runs).  
**Suppression Rule**: Where paired-difference `SD < 0.01`, `Mean Diff` and `95% CI` are reported only; Cohen's `d`, `t`, and `p` are suppressed.  
**Dual Holm Reporting**: Both the uncollapsed 33-test Holm-Bonferroni (`Holm Within` & `Holm 33-Family`) and the recomputed Holm-Bonferroni excluding exact-tie tests (`SD == 0`) and collapsing duplicate scenarios `storage_pressure_high`/`storage_pressure_low` (`Holm Filt. Within` & `Holm Filt. 23-Test`) are reported.

### 3A. Full 33-Test Exploratory Table

| Variant | Scenario | Comparison | Label | Mean Diff | 95% CI | Diff SD | Cohen d | t | Raw p | Wilcoxon p | Holm Within | Holm 33-Family | Holm Filt. Within | Holm Filt. 23-Test |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.05 | nominal | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.05 | nominal | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.5996 | [-2.6004, -2.5989] | 0.0017 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (SD<0.01) | suppressed (SD<0.01) |
| 0.05 | nominal | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.0986 | [-0.1350, -0.0621] | 0.0779 | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 | 9.2879e-05 | 1.8576e-04 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.1616 | [+0.0359, +0.2872] | 0.2684 | 0.602 | 2.692 | 1.4442e-02 | 6.7924e-03 | 1.1554e-01 | 1.5886e-01 | 5.7769e-02 | 8.1498e-02 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.1686 | [-2.3880, -1.9491] | 0.4689 | -4.624 | -20.681 | 1.7318e-14 | 1.9073e-06 | 2.7709e-13 | 4.8490e-13 | 1.7318e-13 | 3.4636e-13 |
| 0.05 | intermittent_downlink | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.0039 | [-0.1070, +0.1148] | 0.2370 | 0.016 | 0.073 | 9.4269e-01 | 9.2728e-01 | 1.0000e+00 | 1.0000e+00 | 9.4269e-01 | 1.0000e+00 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.3878 | [+0.2803, +0.4952] | 0.2296 | 1.689 | 7.552 | 3.9027e-07 | 1.9073e-06 | 5.0735e-06 | 9.3665e-06 | 2.7319e-06 | 6.2443e-06 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -1.2001 | [-1.4260, -0.9742] | 0.4827 | -2.486 | -11.119 | 9.2846e-10 | 1.9073e-06 | 1.3927e-08 | 2.5068e-08 | 8.3561e-09 | 1.7641e-08 |
| 0.05 | adverse_space_weather | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.3253 | [+0.2087, +0.4419] | 0.2490 | 1.306 | 5.842 | 1.2589e-05 | 1.9073e-05 | 1.5107e-04 | 2.3919e-04 | 7.5535e-05 | 1.3848e-04 |
| 0.05 | storage_pressure_high | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.05 | storage_pressure_high | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.5996 | [-2.6004, -2.5989] | 0.0017 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | excluded/suppressed (SD<0.01) | excluded/suppressed (SD<0.01) |
| 0.05 | storage_pressure_high | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.0986 | [-0.1350, -0.0621] | 0.0779 | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 | excluded (dup. scenario) | excluded (dup. scenario) |
| 0.05 | storage_pressure_low | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.05 | storage_pressure_low | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.5996 | [-2.6004, -2.5989] | 0.0017 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | excluded/suppressed (SD<0.01) | excluded/suppressed (SD<0.01) |
| 0.05 | storage_pressure_low | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.0986 | [-0.1350, -0.0621] | 0.0779 | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 | excluded (dup. scenario) | excluded (dup. scenario) |
| 0.05 | infrequent_contacts | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.05 | infrequent_contacts | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -6.2965 | [-6.3086, -6.2845] | 0.0257 | -245.200 | -1096.568 | 4.4083e-47 | 1.9073e-06 | 7.9349e-46 | 1.3225e-45 | 5.2899e-46 | 9.6982e-46 |
| 0.05 | infrequent_contacts | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.1871 | [-0.3449, -0.0294] | 0.3371 | -0.555 | -2.483 | 2.2549e-02 | 3.2768e-02 | 1.5784e-01 | 2.2549e-01 | 6.7647e-02 | 9.0196e-02 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0033 | [-0.0056, +0.0121] | 0.0190 | 0.171 | 0.766 | 4.5285e-01 | 6.8583e-01 | 1.0000e+00 | 1.0000e+00 | 9.0569e-01 | 1.0000e+00 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -8.7692 | [-8.8809, -8.6575] | 0.2387 | -36.745 | -164.329 | 2.0123e-31 | 1.9073e-06 | 3.4209e-30 | 5.8357e-30 | 2.2135e-30 | 4.2258e-30 |
| 0.05 | high_workload_burst | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.2435 | [-0.3075, -0.1796] | 0.1366 | -1.783 | -7.972 | 1.7641e-07 | 3.8147e-06 | 2.4697e-06 | 4.4102e-06 | 1.4113e-06 | 2.9990e-06 |
| 0.20 | nominal | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.20 | nominal | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | +0.0000 | [+0.0000, +0.0000] | 0.0000 | suppressed (SD<0.01) | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed (exact tie) | suppressed (exact tie) |
| 0.20 | nominal | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.1032 | [-0.1398, -0.0666] | 0.0782 | -1.320 | -5.903 | 1.1047e-05 | 8.2016e-05 | 8.8373e-05 | 2.2093e-04 | 6.6279e-05 | 1.3256e-04 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.1776 | [+0.0473, +0.3079] | 0.2784 | 0.638 | 2.853 | 1.0173e-02 | 4.2875e-03 | 6.3387e-02 | 1.4242e-01 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | +0.1527 | [+0.0366, +0.2687] | 0.2480 | 0.616 | 2.753 | 1.2642e-02 | 1.2079e-02 | 6.3387e-02 | 1.5171e-01 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | intermittent_downlink | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.0456 | [-0.0809, +0.1721] | 0.2704 | 0.169 | 0.754 | 4.5983e-01 | 5.9582e-01 | 1.0000e+00 | 1.0000e+00 | 4.5983e-01 | 1.0000e+00 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.5835 | [+0.4461, +0.7208] | 0.2934 | 1.988 | 8.893 | 3.3648e-08 | 1.9073e-06 | 4.0377e-07 | 8.7484e-07 | 3.3648e-07 | 6.0566e-07 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | +0.7042 | [+0.5035, +0.9049] | 0.4288 | 1.642 | 7.344 | 5.8344e-07 | 9.5367e-06 | 6.4179e-06 | 1.3419e-05 | 5.2510e-06 | 8.7517e-06 |
| 0.20 | adverse_space_weather | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.5250 | [+0.3729, +0.6770] | 0.3250 | 1.615 | 7.224 | 7.3634e-07 | 1.9073e-06 | 7.3634e-06 | 1.6199e-05 | 5.8907e-06 | 1.0309e-05 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0902 | [+0.0239, +0.1565] | 0.1417 | 0.636 | 2.846 | 1.0326e-02 | 1.3150e-02 | 6.3387e-02 | 1.4242e-01 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -0.0311 | [-0.0534, -0.0087] | 0.0478 | -0.650 | -2.906 | 9.0553e-03 | 1.0594e-02 | 6.3387e-02 | 1.3583e-01 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | high_workload_burst | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.2049 | [-0.2663, -0.1435] | 0.1312 | -1.561 | -6.983 | 1.1865e-06 | 9.5367e-06 | 1.0678e-05 | 2.4916e-05 | 8.3054e-06 | 1.5424e-05 |

### 3B. Recomputed Filtered Holm Family (23 Non-Tie, Non-Duplicate Tests Only)

Excludes the 6 exact-tie comparisons (`nominal`, `storage_pressure_high`, `storage_pressure_low`, `infrequent_contacts` knapsacks, and `nominal` `0.20` vs `freshness_only`) and collapses duplicate `storage_pressure_high` / `storage_pressure_low` scenarios into `nominal` (`23` remaining tests: `13` in `0.05`, `10` in `0.20`). Rows with `0 < Diff SD < 0.01` still have `d` and `p` suppressed (`nominal` `0.05` `ra_halo_knapsack vs freshness_only`, `SD = 0.0017`, raw rank 1 in `0.05`).

| Variant | Scenario | Comparison | Label | Mean Diff | 95% CI | Diff SD | Cohen d | Raw p | Holm Filt. Within | Holm Filt. 23-Test |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.05 | nominal | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.5996 | [-2.6004, -2.5989] | 0.0017 | suppressed (SD<0.01) | suppressed | suppressed | suppressed |
| 0.05 | nominal | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.0986 | [-0.1350, -0.0621] | 0.0779 | -1.266 | 1.8576e-05 | 9.2879e-05 | 1.8576e-04 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.1616 | [+0.0359, +0.2872] | 0.2684 | 0.602 | 1.4442e-02 | 5.7769e-02 | 8.1498e-02 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -2.1686 | [-2.3880, -1.9491] | 0.4689 | -4.624 | 1.7318e-14 | 1.7318e-13 | 3.4636e-13 |
| 0.05 | intermittent_downlink | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.0039 | [-0.1070, +0.1148] | 0.2370 | 0.016 | 9.4269e-01 | 9.4269e-01 | 1.0000e+00 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.3878 | [+0.2803, +0.4952] | 0.2296 | 1.689 | 3.9027e-07 | 2.7319e-06 | 6.2443e-06 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -1.2001 | [-1.4260, -0.9742] | 0.4827 | -2.486 | 9.2846e-10 | 8.3561e-09 | 1.7641e-08 |
| 0.05 | adverse_space_weather | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.3253 | [+0.2087, +0.4419] | 0.2490 | 1.306 | 1.2589e-05 | 7.5535e-05 | 1.3848e-04 |
| 0.05 | infrequent_contacts | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -6.2965 | [-6.3086, -6.2845] | 0.0257 | -245.200 | 4.4083e-47 | 5.2899e-46 | 9.6982e-46 |
| 0.05 | infrequent_contacts | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.1871 | [-0.3449, -0.0294] | 0.3371 | -0.555 | 2.2549e-02 | 6.7647e-02 | 9.0196e-02 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0033 | [-0.0056, +0.0121] | 0.0190 | 0.171 | 4.5285e-01 | 9.0569e-01 | 1.0000e+00 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -8.7692 | [-8.8809, -8.6575] | 0.2387 | -36.745 | 2.0123e-31 | 2.2135e-30 | 4.2258e-30 |
| 0.05 | high_workload_burst | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.2435 | [-0.3075, -0.1796] | 0.1366 | -1.783 | 1.7641e-07 | 1.4113e-06 | 2.9990e-06 |
| 0.20 | nominal | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.1032 | [-0.1398, -0.0666] | 0.0782 | -1.320 | 1.1047e-05 | 6.6279e-05 | 1.3256e-04 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.1776 | [+0.0473, +0.3079] | 0.2784 | 0.638 | 1.0173e-02 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | +0.1527 | [+0.0366, +0.2687] | 0.2480 | 0.616 | 1.2642e-02 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | intermittent_downlink | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.0456 | [-0.0809, +0.1721] | 0.2704 | 0.169 | 4.5983e-01 | 4.5983e-01 | 1.0000e+00 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.5835 | [+0.4461, +0.7208] | 0.2934 | 1.988 | 3.3648e-08 | 3.3648e-07 | 6.0566e-07 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | +0.7042 | [+0.5035, +0.9049] | 0.4288 | 1.642 | 5.8344e-07 | 5.2510e-06 | 8.7517e-06 |
| 0.20 | adverse_space_weather | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | +0.5250 | [+0.3729, +0.6770] | 0.3250 | 1.615 | 7.3634e-07 | 5.8907e-06 | 1.0309e-05 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | exploratory, post-hoc protocol | +0.0902 | [+0.0239, +0.1565] | 0.1417 | 0.636 | 1.0326e-02 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs freshness_only | exploratory, post-hoc protocol | -0.0311 | [-0.0534, -0.0087] | 0.0478 | -0.650 | 9.0553e-03 | 4.5277e-02 | 8.1498e-02 |
| 0.20 | high_workload_burst | ra_halo_greedy vs halo_greedy | exploratory, post-hoc protocol | -0.2049 | [-0.2663, -0.1435] | 0.1312 | -1.561 | 1.1865e-06 | 8.3054e-06 | 1.5424e-05 |

---

## 4. Covered-Area Clamp Ablation Summary (`0.05` vs. `0.20`, `N = 20` Paired Seeds)

Comparing Phase 1 Item 4 variants `(a) covered_area_base_score = 0.05` vs `(b) covered_area_base_score = 0.20` (`results/processed/covered_area_ablation_summary.csv`):

| Scenario | Method | `utility_per_pass` (`0.05` vs `0.20`) | `stale_fraction` (`0.05` vs `0.20`) | `bytes_wasted_mb` (`0.05` vs `0.20`) | `event_recall` (`0.05` vs `0.20`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `nominal` | `halo_knapsack` | 12.1131 vs 14.7128 | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs 86.03% |
| `nominal` | `ra_halo_knapsack` | 12.1131 vs 14.7128 | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs 86.03% |
| `intermittent_downlink` | `halo_knapsack` | 10.5568 vs 12.8620 | 9.03% vs 9.17% | 53.76 vs 56.73 | 37.94% vs 73.97% |
| `intermittent_downlink` | `ra_halo_knapsack` | 10.7184 vs 13.0396 | 8.65% vs 9.11% | 52.92 vs 57.86 | 43.27% vs 80.23% |
| `adverse_space_weather` | `halo_knapsack` | 7.7081 vs 9.4166 | 14.83% vs 13.63% | 61.02 vs 56.32 | 26.54% vs 57.15% |
| `adverse_space_weather` | `ra_halo_knapsack` | 8.0958 vs 10.0001 | 12.71% vs 12.00% | 52.20 vs 49.14 | 40.00% vs 76.26% |
| `high_workload_burst` | `halo_knapsack` | 16.0375 vs 24.6887 | 4.48% vs 4.40% | 37.42 vs 42.71 | 46.32% vs 85.31% |
| `high_workload_burst` | `ra_halo_knapsack` | 16.0407 vs 24.7789 | 4.46% vs 4.35% | 37.30 vs 42.25 | 46.32% vs 87.32% |

*(Toy exact solver check remained unchanged: 0.42% mean gap, 0 constraint violations across 50 instances.)*
