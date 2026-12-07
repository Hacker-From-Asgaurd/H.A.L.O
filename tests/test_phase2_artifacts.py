"""Verify Phase 2 re-baseline artifacts and covered-area ablation outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def test_rebaseline_and_ablation_outputs_exist_and_valid():
    root = Path(__file__).resolve().parent.parent
    raw_df = pd.read_csv(root / "results/raw/phase5_raw_trials.csv")
    sum_df = pd.read_csv(root / "results/processed/phase5_scenario_summary.csv")
    pair_df = pd.read_csv(root / "results/processed/phase5_paired_tests.csv")
    base_df = pd.read_csv(root / "results/baseline_prefix/phase5_scenario_summary.csv")
    cov_df = pd.read_csv(root / "results/processed/covered_area_ablation_summary.csv")

    assert len(raw_df) == 1480
    assert len(sum_df) == len(base_df)
    assert len(pair_df) == 21
    assert set(cov_df["covered_area_base_score"].unique()) == {0.05, 0.20}
    assert (root / "reports/phase7/rebaseline.md").exists()
