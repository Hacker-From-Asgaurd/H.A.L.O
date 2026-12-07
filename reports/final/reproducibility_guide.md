# Reproducibility Guide: HALO & RA-HALO Research Package

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/final/reproducibility_guide.md`  

---

## 1. System Requirements & Environment Setup

### 1.1 Prerequisites
- Operating System: Windows 10/11, Ubuntu 22.04 LTS, or macOS 13+
- Python: Version 3.10 to 3.13
- Git

### 1.2 Installation Steps
```bash
# 1. Clone repository and navigate to root
git clone <repo-url> HALO
cd HALO

# 2. Checkout the audited research branch
git checkout research/ra-halo

# 3. Create and activate a clean virtual environment
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
pip install pytest scipy matplotlib pandas
```

---

## 2. Automated Test Suite Execution (Gate 1 Validation)

Run the complete automated correctness and regression test suite:
```bash
python -m pytest tests/ -v
```

**Expected Outcome**:
- `tests/test_scorer.py`: 8 passed (model loading, INT8 quantization, input dimensions).
- `tests/test_phase1_correctness.py`: 15 passed (utility calculation, expiry pruning, knapsack reference solver, storage limits).
- `tests/test_baselines_metrics.py`: 12 passed (9 baselines, 7 ablations, 20 metrics).
- `tests/test_ra_halo.py`: 7 passed (contact model, marginal opportunity value, risk-aware eviction).
- **Total**: **42 passed, 0 failed in ~30 seconds**.

---

## 3. Real Dataset & Classifier Evaluation (Phase 4)

To evaluate the standalone EuroSAT Sentinel-2 image classifier independently from scheduling:
```bash
# Print official provenance, DOI, and download instructions
python src/dataset_eurosat.py --info

# Run independent classification performance evaluation on held-out test split
python src/dataset_eurosat.py --eval
```

---

## 4. Phase 5 Full Experimental Evaluation Suite

To reproduce all 1,480 experimental trials across 7 scenarios, toy exact solver benchmarks, scaling profiles, and publication figures:

```bash
# Full execution across 20 paired seeds (requires ~15-20 minutes):
python scripts/run_phase5_experiments.py --seeds 20

# Fast re-generation of figures, tables, and statistical tests from cached raw trials:
python scripts/run_phase5_experiments.py --skip-sim
```

**Generated Artifacts**:
- Raw Trials: `results/raw/phase5_raw_trials.csv`
- Statistical Summaries: `results/processed/phase5_scenario_summary.csv`
- Paired Hypothesis Tests: `results/processed/phase5_paired_tests.csv`
- Exact Knapsack Gap: `results/processed/toy_solver_comparison.csv`
- Runtime Scaling Profile: `results/processed/runtime_scaling.csv`
- Figures:
  - `results/figures/fig1_scenario_utility_comparison.png`
  - `results/figures/fig2_stale_data_tradeoff.png`
  - `results/figures/fig3_runtime_scaling.png`
  - `results/figures/fig4_toy_optimality_gap.png`
  - `results/figures/fig5_stochastic_intermittent_boxplots.png`
- Tables:
  - `results/tables/phase5_main_results.md`
  - `results/tables/phase5_main_table.tex`

---

## 5. Standalone Quick Demos

To launch the real-time browser dashboard visualizing satellite orbits, queue dynamics, and downlinked frames:
```bash
python demo.py
```
Open `dashboard.html` in any modern web browser to view real-time mission telemetry.
