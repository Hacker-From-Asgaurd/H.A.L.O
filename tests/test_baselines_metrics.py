"""Unit tests for Task 9: Running all methods, CSV output, and scheduler invariants."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
import pytest
from src.baselines import SimulationRunner
from src.config import load_config
from experiments.run_experiments import run_benchmark_experiments


def _test_config_with_explicit_half_lives():
    """Create a test-only config copy with explicit half_life_hours (leaves config.yaml untouched)."""
    cfg = copy.deepcopy(load_config())
    half_lives = {
        "fire_or_smoke": 0.6931,
        "ship_or_vehicle": 1.3863,
        "flood": 13.8629,
        "highway": 34.6574,
        "industrial": 34.6574,
        "residential": 34.6574,
        "forest": 138.6294,
        "annual_crop": 138.6294,
        "sea_lake": 138.6294,
        "cloudy_or_blank": 0.6931,
    }
    for item in cfg.scenario_registry.scenarios:
        item.half_life_hours = half_lives[item.name]
    return cfg


def test_one_command_runs_all_methods_and_writes_csv(tmp_path):
    """Verify one command runs all methods and enforces physical/freshness invariants (no utility ordering assertion)."""
    config = _test_config_with_explicit_half_lives()
    assert config.utility_model.covered_area_base_score == 0.05
    seeds = [42, 101]

    raw_df, summary_df = run_benchmark_experiments(
        config=config,
        seeds=seeds,
        results_dir=tmp_path,
    )

    # 1. Output files exist
    assert (tmp_path / "halo_benchmark_results.csv").exists()
    assert (tmp_path / "halo_benchmark_summary.csv").exists()

    # 2. Contains all 6 benchmark policies
    expected_methods = {
        "fifo",
        "random",
        "classifier_only",
        "priority_aging_no_expiry",
        "halo_greedy",
        "halo_knapsack",
    }
    assert expected_methods.issubset(set(raw_df["method"].unique()))

    # 3. Finite, non-negative utility across all methods (do NOT assert utility ordering)
    for val in raw_df["utility_per_pass"]:
        assert math.isfinite(float(val)) and float(val) >= 0.0

    # 4. Stale fraction invariant: HALO reduces stale data vs FIFO
    fifo_stale = summary_df.loc[summary_df["method"] == "fifo", "stale_fraction_mean"].values[0]
    halo_g_stale = summary_df.loc[summary_df["method"] == "halo_greedy", "stale_fraction_mean"].values[0]
    halo_k_stale = summary_df.loc[summary_df["method"] == "halo_knapsack", "stale_fraction_mean"].values[0]
    assert halo_g_stale < fifo_stale
    assert halo_k_stale < fifo_stale

    # 5. Per-pass bytes <= budget and same-seed determinism invariants
    runner = SimulationRunner(config)
    budget = config.ground_pass.downlink_budget_bytes
    for method in ("fifo", "halo_greedy", "halo_knapsack"):
        m1, dl1, _ = runner.run(method, seed=42)
        m2, dl2, _ = runner.run(method, seed=42)
        assert m1.utility_delivered_per_pass == m2.utility_delivered_per_pass
        assert [r.image.image_id for r in dl1] == [r.image.image_id for r in dl2]

        bytes_per_pass = defaultdict(int)
        for rec in dl1:
            bytes_per_pass[rec.pass_index] += rec.image.size_bytes
        for pass_idx, b_used in bytes_per_pass.items():
            assert b_used <= budget, f"{method} pass {pass_idx} exceeded budget: {b_used} > {budget}"
