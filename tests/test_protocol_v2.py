"""Tests for Protocol v2 scheduler-only pipeline, score-only covered area, and disjoint seeds."""

from __future__ import annotations

from scripts.run_protocol_v2 import PROTOCOL_V2_SEEDS
from src.baselines import SimulationRunner
from src.scenarios import build_scenario_config
from src.stream import generate_image_stream


def test_protocol_v2_seeds_disjoint_from_prior_runs():
    """Confirm Protocol v2 seeds (2001..2020) have zero overlap with prior seeds."""
    prior_seeds = set(range(42, 62)) | {42, 100, 101, 202, 303, 404, 505, 606, 707, 808, 909}
    assert len(PROTOCOL_V2_SEEDS) == 20
    assert prior_seeds.isdisjoint(set(PROTOCOL_V2_SEEDS))


def test_scheduler_only_identical_pipeline_and_score_only_variant():
    """Verify identical upstream drop counts across methods and score-only covered-area pruning."""
    cfg = build_scenario_config("intermittent_downlink")
    cfg.utility_model.covered_area_base_score = 0.05
    stream = generate_image_stream(cfg, seed=2001)
    runner = SimulationRunner(cfg)

    m_fresh, _, _ = runner.run("freshness_only", seed=2001, stream=stream, scheduler_only_identical_pipeline=True)
    m_halo, _, _ = runner.run("halo_knapsack", seed=2001, stream=stream, scheduler_only_identical_pipeline=True)
    m_ra, _, _ = runner.run("ra_halo_knapsack", seed=2001, stream=stream, scheduler_only_identical_pipeline=True)

    assert m_fresh.images_dropped_quality == m_halo.images_dropped_quality == m_ra.images_dropped_quality
    assert m_fresh.images_dropped_dedup == m_halo.images_dropped_dedup == m_ra.images_dropped_dedup
    assert m_fresh.images_pruned_covered_area == m_halo.images_pruned_covered_area == m_ra.images_pruned_covered_area
    assert m_fresh.images_pruned_covered_area > 0

    m_score_only, _, _ = runner.run(
        "ra_halo_knapsack",
        seed=2001,
        stream=stream,
        scheduler_only_identical_pipeline=True,
        covered_area_score_only=True,
    )
    assert m_score_only.images_pruned_covered_area == 0
