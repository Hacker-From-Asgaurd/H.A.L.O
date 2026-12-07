"""Tests for Part B diagnostics: per-stage drop counters and eviction-forcing scenario."""

from __future__ import annotations

from src.baselines import SimulationRunner
from src.scenarios import SCENARIO_FAMILIES, build_scenario_config
from src.stream import generate_image_stream


def test_per_stage_drop_counters_populated():
    """Verify quality, dedup, covered-area prune, uncovered expiry prune, and eviction counters."""
    cfg = build_scenario_config("nominal")
    cfg.utility_model.covered_area_base_score = 0.05
    stream = generate_image_stream(cfg, seed=42)
    runner = SimulationRunner(cfg)

    met, _, _ = runner.run("ra_halo_knapsack", seed=42, stream=stream)
    d = met.to_dict()
    assert d["drops_quality"] > 0
    assert d["drops_dedup"] > 0
    assert d["pruned_covered_area"] > 0
    assert d["pruned_expiry_uncovered"] > 0
    assert d["pruned_expiry"] == d["pruned_covered_area"] + d["pruned_expiry_uncovered"]
    assert d["evicted_storage"] == 0


def test_storage_eviction_stress_scenario_forces_ra_halo_eviction():
    """Verify storage_eviction_stress scenario forces non-zero evictions for RA-HALO."""
    assert "storage_eviction_stress" in SCENARIO_FAMILIES
    cfg = build_scenario_config("storage_eviction_stress")
    assert cfg.satellite.storage_capacity_mb == 30.0

    stream = generate_image_stream(cfg, seed=42)
    runner = SimulationRunner(cfg)
    m_rk, _, _ = runner.run("ra_halo_knapsack", seed=42, stream=stream)
    m_rg, _, _ = runner.run("ra_halo_greedy", seed=42, stream=stream)
    m_nre, _, _ = runner.run("ra_halo_no_risk_eviction", seed=42, stream=stream)

    assert m_rk.images_evicted_storage > 0
    assert m_rg.images_evicted_storage > 0
    assert m_nre.images_evicted_storage > 0
