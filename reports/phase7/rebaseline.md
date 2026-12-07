# Phase 2 Re-Baseline Report: Post-Defect-Fix Empirical Evaluation

**Branch**: research/ra-halo-realistic  
**Sample Size**: N = 20 paired seeds (42..61) across 7 scenario families (1,480 trials for 0.05; 320 paired trials across 4 scenarios for 0.20)  
**Baseline Snapshot**: results/baseline_prefix/phase5_scenario_summary.csv (and raw b863feb:results/raw/phase5_raw_trials.csv)  
**New Output**: results/processed/phase5_scenario_summary.csv, results/processed/phase5_paired_tests.csv, results/processed/covered_area_ablation_summary.csv, and results/processed/phase2_full_holm_family.csv

---

## 0. Audit Disclosure: Protocol Chronology & Design-Intent Criterion

From git log --stat --format='%h %ad %s':

- a584362 Sun Dec 6 16:55:48 2026 +0530 — committed the first N=20 Phase 2 result files (results/raw/phase5_raw_trials.csv, results/processed/phase5_scenario_summary.csv, results/processed/covered_area_ablation_020.csv) and initial reports/phase7/rebaseline.md.
- 3c4f490 Mon Dec 7 13:18:38 2026 +0530 — committed reports/phase7/rebaseline_protocol.md.

**Explicit Audit Disclosure**: reports/phase7/rebaseline_protocol.md was **NOT** committed before the first N=20 result files were generated; it was authored and committed after Phase 2 had already been executed in a584362. Both covered_area_base_score variants (0.05 and 0.20) were preserved and are reported below without post-hoc selection.

**Design-Intent Criterion** (covered frames should be deprioritized rather than deleted at capture time: covered_area_base_score * alert_boost >= theta with theta = 0.15):
- **Variant (a) covered_area_base_score = 0.05** (default):
  - ALT-001 (A = 3.0): 0.05 * 3.0 = 0.15 == theta. Fails to stay above theta for any Delta_t > 0 (survives only at exact Delta_t = 0 under strict U < theta - 1e-12).
  - ALT-002 (A = 2.2): 0.05 * 2.2 = 0.11 < 0.15. **Fails** criterion; immediately pruned at capture.
- **Variant (b) covered_area_base_score = 0.20**:
  - ALT-001 (A = 3.0): 0.20 * 3.0 = 0.60 >= 0.15. **Satisfies** criterion.
  - ALT-002 (A = 2.2): 0.20 * 2.2 = 0.44 >= 0.15. **Satisfies** criterion.

---

## 1. Executive Verdict: Does RA-HALO's Advantage Survive?

After fixing the collapsed MobileNetV3-Small classifier (which previously predicted highway with m ~= 0.6135 and lambda = 0.02 for all inputs):

1. **Under Adverse Space Weather (adverse_space_weather) — SURVIVES (Reduced Magnitude)**:
   - Under 0.05: ra_halo_knapsack vs halo_knapsack mean difference dropped from +0.7551 (d = 3.471, p = 3.00e-12) to **+0.3878** (95% CI [+0.2803, +0.4952], d = 1.689, t = 7.552, raw p = 3.90e-07, Holm-33 p = 9.37e-06). Survives Holm-Bonferroni.
   - Under 0.20: ra_halo_knapsack vs halo_knapsack diff = **+0.5835** (95% CI [+0.4461, +0.7208], d = 1.988, t = 8.893, raw p = 3.36e-08, Holm-33 p = 8.75e-07); vs freshness_only diff = **+0.7042** (d = 1.642, raw p = 5.83e-07, Holm-33 p = 1.34e-05). Survives Holm-Bonferroni.
2. **Under Intermittent Downlink (intermittent_downlink) — WEAKENED / FAILS HOLM-BONFERRONI**:
   - Under 0.05: ra_halo_knapsack vs halo_knapsack diff = **+0.1616** (d = 0.602, raw p = 0.01444, within-variant Holm p = 0.11554, Holm-33 p = 0.15886 > 0.05).
   - Under 0.20: ra_halo_knapsack vs halo_knapsack diff = **+0.1776** (d = 0.638, raw p = 0.01017, within-variant Holm p = 0.06339, Holm-33 p = 0.14242 > 0.05).
   - Under 0.05, ra_halo_greedy vs halo_greedy advantage disappeared (+0.0039, d = 0.016, raw p = 0.94269).
3. **Under High Workload Burst (high_workload_burst) — DISAPPEARED / FAILS HOLM-BONFERRONI**:
   - Under 0.05: ra_halo_knapsack vs halo_knapsack dropped from +0.1370 to **+0.0033** (d = 0.171, raw p = 0.45285, Holm-33 p = 1.0).
   - Under 0.20: ra_halo_knapsack vs halo_knapsack raw diff = **+0.0902** (d = 0.636, raw p = 0.01033, within-variant Holm p = 0.06339, Holm-33 p = 0.14242 > 0.05), while vs freshness_only is -0.0311 (raw p = 0.00906, Holm-33 p = 0.13583).
   - ra_halo_greedy vs halo_greedy is significantly negative under both 0.05 (-0.2435, Holm-33 p = 4.41e-06) and 0.20 (-0.2049, Holm-33 p = 2.49e-05).
4. **vs. freshness_only under 0.05 — RA-HALO TRAILS ON RAW UTILITY**:
   - Across all 7 scenarios under 0.05, freshness_only achieves significantly higher utility_per_pass than ra_halo_knapsack (e.g., -2.5996 in nominal, -2.1686 in intermittent_downlink, -1.2001 in adverse_space_weather, -6.2965 in infrequent_contacts, -8.7692 in high_workload_burst; all Holm-33 p <= 2.51e-08).
5. **Deterministic Equivalence (nominal, storage_pressure_high, storage_pressure_low, infrequent_contacts)**:
   - ra_halo_knapsack vs halo_knapsack remains identically 0.0000 (p = 1.0).

---

## 2. Full Baseline (baseline_prefix) vs. Re-Baseline Comparison (All 74 Scenario-Method Rows)

Format: baseline_prefix -> new (N = 20 paired seeds per scenario, config.yaml defaults: theta = 0.15, covered_area_base_score = 0.05).

| Scenario | Method | utility_per_pass | stale_fraction (%) | bytes_wasted_mb | event_recall (%) | deadline_miss_rate (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| nominal | fifo | 11.812 -> 11.812 | 56.60% -> 56.60% | 646.17 -> 646.17 | 27.34% -> 27.34% | 67.51% -> 67.51% |
| nominal | random | 18.005 -> 18.005 | 35.00% -> 35.00% | 369.67 -> 369.67 | 39.11% -> 39.11% | 51.26% -> 51.26% |
| nominal | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| nominal | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| nominal | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| nominal | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| nominal | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| nominal | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| nominal | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| nominal | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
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
| storage_pressure_high | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| storage_pressure_high | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| storage_pressure_high | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| storage_pressure_high | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| storage_pressure_high | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| storage_pressure_high | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_high | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| storage_pressure_high | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_low | fifo | 11.815 -> 11.815 | 56.60% -> 56.60% | 646.12 -> 646.12 | 27.34% -> 27.34% | 67.51% -> 67.51% |
| storage_pressure_low | random | 17.951 -> 17.951 | 35.49% -> 35.49% | 375.58 -> 375.58 | 39.49% -> 39.49% | 51.61% -> 51.61% |
| storage_pressure_low | classifier_only | 15.428 -> 15.046 | 12.63% -> 15.75% | 104.98 -> 130.76 | 95.52% -> 95.52% | 57.36% -> 58.88% |
| storage_pressure_low | freshness_only | 16.496 -> 14.713 | 2.52% -> 2.59% | 20.89 -> 17.20 | 95.33% -> 86.03% | 52.43% -> 61.29% |
| storage_pressure_low | utility_only | 15.325 -> 15.303 | 13.60% -> 13.81% | 113.32 -> 115.85 | 95.56% -> 95.56% | 57.83% -> 57.94% |
| storage_pressure_low | edf | 12.739 -> 11.073 | 13.01% -> 13.79% | 102.88 -> 88.00 | 58.88% -> 49.58% | 59.54% -> 67.74% |
| storage_pressure_low | halo_greedy | 12.809 -> 11.195 | 13.47% -> 13.21% | 106.85 -> 84.82 | 59.21% -> 49.58% | 59.76% -> 67.53% |
| storage_pressure_low | halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
| storage_pressure_low | ra_halo_greedy | 12.725 -> 11.097 | 14.31% -> 14.20% | 113.67 -> 91.52 | 59.11% -> 49.58% | 60.15% -> 67.90% |
| storage_pressure_low | ra_halo_knapsack | 13.897 -> 12.113 | 2.64% -> 2.75% | 20.89 -> 17.20 | 58.88% -> 49.58% | 54.72% -> 63.59% |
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

## 3. Full Holm-Bonferroni Hypothesis Family (33 Tests: Variants 0.05 and 0.20)

Columns report both the within-variant Holm-Bonferroni adjusted p (21 tests for 0.05; 12 tests for 0.20) and the full 33-test family Holm-Bonferroni adjusted p (results/processed/phase2_full_holm_family.csv).

| Variant | Scenario | Comparison | Mean Diff | 95% CI | Cohen d | t | Raw p | Wilcoxon p | Holm p (Within) | Holm p (33-Family) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.05 | nominal | ra_halo_knapsack vs halo_knapsack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | nominal | ra_halo_knapsack vs freshness_only | -2.5996 | [-2.6004, -2.5989] | -1558.486 | -6969.763 | 2.4203e-62 | 8.8324e-05 | 5.0826e-61 | 7.9870e-61 |
| 0.05 | nominal | ra_halo_greedy vs halo_greedy | -0.0986 | [-0.1350, -0.0621] | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | +0.1616 | [+0.0359, +0.2872] | 0.602 | 2.692 | 1.4442e-02 | 6.7924e-03 | 1.1554e-01 | 1.5886e-01 |
| 0.05 | intermittent_downlink | ra_halo_knapsack vs freshness_only | -2.1686 | [-2.3880, -1.9491] | -4.624 | -20.681 | 1.7318e-14 | 1.9073e-06 | 2.7709e-13 | 4.8490e-13 |
| 0.05 | intermittent_downlink | ra_halo_greedy vs halo_greedy | +0.0039 | [-0.1070, +0.1148] | 0.016 | 0.073 | 9.4269e-01 | 9.2728e-01 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | +0.3878 | [+0.2803, +0.4952] | 1.689 | 7.552 | 3.9027e-07 | 1.9073e-06 | 5.0735e-06 | 9.3665e-06 |
| 0.05 | adverse_space_weather | ra_halo_knapsack vs freshness_only | -1.2001 | [-1.4260, -0.9742] | -2.486 | -11.119 | 9.2846e-10 | 1.9073e-06 | 1.3927e-08 | 2.5068e-08 |
| 0.05 | adverse_space_weather | ra_halo_greedy vs halo_greedy | +0.3253 | [+0.2087, +0.4419] | 1.306 | 5.842 | 1.2589e-05 | 1.9073e-05 | 1.5107e-04 | 2.3919e-04 |
| 0.05 | storage_pressure_high | ra_halo_knapsack vs halo_knapsack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | storage_pressure_high | ra_halo_knapsack vs freshness_only | -2.5996 | [-2.6004, -2.5989] | -1558.486 | -6969.763 | 2.4203e-62 | 8.8324e-05 | 5.0826e-61 | 7.9870e-61 |
| 0.05 | storage_pressure_high | ra_halo_greedy vs halo_greedy | -0.0986 | [-0.1350, -0.0621] | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 |
| 0.05 | storage_pressure_low | ra_halo_knapsack vs halo_knapsack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | storage_pressure_low | ra_halo_knapsack vs freshness_only | -2.5996 | [-2.6004, -2.5989] | -1558.486 | -6969.763 | 2.4203e-62 | 8.8324e-05 | 5.0826e-61 | 7.9870e-61 |
| 0.05 | storage_pressure_low | ra_halo_greedy vs halo_greedy | -0.0986 | [-0.1350, -0.0621] | -1.266 | -5.661 | 1.8576e-05 | 1.0490e-04 | 2.0433e-04 | 3.3436e-04 |
| 0.05 | infrequent_contacts | ra_halo_knapsack vs halo_knapsack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | infrequent_contacts | ra_halo_knapsack vs freshness_only | -6.2965 | [-6.3086, -6.2845] | -245.200 | -1096.568 | 4.4083e-47 | 1.9073e-06 | 7.9349e-46 | 1.3225e-45 |
| 0.05 | infrequent_contacts | ra_halo_greedy vs halo_greedy | -0.1871 | [-0.3449, -0.0294] | -0.555 | -2.483 | 2.2549e-02 | 3.2768e-02 | 1.5784e-01 | 2.2549e-01 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | +0.0033 | [-0.0056, +0.0121] | 0.171 | 0.766 | 4.5285e-01 | 6.8583e-01 | 1.0000e+00 | 1.0000e+00 |
| 0.05 | high_workload_burst | ra_halo_knapsack vs freshness_only | -8.7692 | [-8.8809, -8.6575] | -36.745 | -164.329 | 2.0123e-31 | 1.9073e-06 | 3.4209e-30 | 5.8357e-30 |
| 0.05 | high_workload_burst | ra_halo_greedy vs halo_greedy | -0.2435 | [-0.3075, -0.1796] | -1.783 | -7.972 | 1.7641e-07 | 3.8147e-06 | 2.4697e-06 | 4.4102e-06 |
| 0.20 | nominal | ra_halo_knapsack vs halo_knapsack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.20 | nominal | ra_halo_knapsack vs freshness_only | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 |
| 0.20 | nominal | ra_halo_greedy vs halo_greedy | -0.1032 | [-0.1398, -0.0666] | -1.320 | -5.903 | 1.1047e-05 | 8.2016e-05 | 8.8373e-05 | 2.2093e-04 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs halo_knapsack | +0.1776 | [+0.0473, +0.3079] | 0.638 | 2.853 | 1.0173e-02 | 4.2875e-03 | 6.3387e-02 | 1.4242e-01 |
| 0.20 | intermittent_downlink | ra_halo_knapsack vs freshness_only | +0.1527 | [+0.0366, +0.2687] | 0.616 | 2.753 | 1.2642e-02 | 1.2079e-02 | 6.3387e-02 | 1.5171e-01 |
| 0.20 | intermittent_downlink | ra_halo_greedy vs halo_greedy | +0.0456 | [-0.0809, +0.1721] | 0.169 | 0.754 | 4.5983e-01 | 5.9582e-01 | 1.0000e+00 | 1.0000e+00 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs halo_knapsack | +0.5835 | [+0.4461, +0.7208] | 1.988 | 8.893 | 3.3648e-08 | 1.9073e-06 | 4.0377e-07 | 8.7484e-07 |
| 0.20 | adverse_space_weather | ra_halo_knapsack vs freshness_only | +0.7042 | [+0.5035, +0.9049] | 1.642 | 7.344 | 5.8344e-07 | 9.5367e-06 | 6.4179e-06 | 1.3419e-05 |
| 0.20 | adverse_space_weather | ra_halo_greedy vs halo_greedy | +0.5250 | [+0.3729, +0.6770] | 1.615 | 7.224 | 7.3634e-07 | 1.9073e-06 | 7.3634e-06 | 1.6199e-05 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs halo_knapsack | +0.0902 | [+0.0239, +0.1565] | 0.636 | 2.846 | 1.0326e-02 | 1.3150e-02 | 6.3387e-02 | 1.4242e-01 |
| 0.20 | high_workload_burst | ra_halo_knapsack vs freshness_only | -0.0311 | [-0.0534, -0.0087] | -0.650 | -2.906 | 9.0553e-03 | 1.0594e-02 | 6.3387e-02 | 1.3583e-01 |
| 0.20 | high_workload_burst | ra_halo_greedy vs halo_greedy | -0.2049 | [-0.2663, -0.1435] | -1.561 | -6.983 | 1.1865e-06 | 9.5367e-06 | 1.0678e-05 | 2.4916e-05 |

---

## 4. Covered-Area Clamp Ablation Summary (0.05 vs. 0.20, N = 20 Paired Seeds)

Comparing Phase 1 Item 4 variants (a) covered_area_base_score = 0.05 vs (b) covered_area_base_score = 0.20 (results/processed/covered_area_ablation_summary.csv):

| Scenario | Method | utility_per_pass (0.05 vs 0.20) | stale_fraction (0.05 vs 0.20) | bytes_wasted_mb (0.05 vs 0.20) | event_recall (0.05 vs 0.20) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| nominal | halo_knapsack | 12.1131 vs 14.7128 | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs 86.03% |
| nominal | ra_halo_knapsack | 12.1131 vs 14.7128 | 2.76% vs 2.59% | 17.20 vs 17.20 | 49.58% vs 86.03% |
| intermittent_downlink | halo_knapsack | 10.5568 vs 12.8620 | 9.03% vs 9.17% | 53.76 vs 56.73 | 37.94% vs 73.97% |
| intermittent_downlink | ra_halo_knapsack | 10.7184 vs 13.0396 | 8.65% vs 9.11% | 52.92 vs 57.86 | 43.27% vs 80.23% |
| adverse_space_weather | halo_knapsack | 7.7081 vs 9.4166 | 14.83% vs 13.63% | 61.02 vs 56.32 | 26.54% vs 57.15% |
| adverse_space_weather | ra_halo_knapsack | 8.0958 vs 10.0001 | 12.71% vs 12.00% | 52.20 vs 49.14 | 40.00% vs 76.26% |
| high_workload_burst | halo_knapsack | 16.0375 vs 24.6887 | 4.48% vs 4.40% | 37.42 vs 42.71 | 46.32% vs 85.31% |
| high_workload_burst | ra_halo_knapsack | 16.0407 vs 24.7789 | 4.46% vs 4.35% | 37.30 vs 42.25 | 46.32% vs 87.32% |

*(Toy exact solver check remained unchanged: 0.42% mean gap, 0 constraint violations across 50 instances.)*
