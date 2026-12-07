"""Unit tests for Phase 3 ScenarioRegistry, multi-label lambda selection, and null-config guard."""

from __future__ import annotations

import copy
import math
import pytest

from src.baselines import SimulationRunner
from src.config import ScenarioRegistryItemConfig, load_config
from src.scenarios_registry import ScenarioRegistry, ScenarioRegistryConfigError, ScenarioSpec


def _make_explicit_test_registry() -> ScenarioRegistry:
    specs = [
        ScenarioSpec("fire_or_smoke", "optical", "detection", 1.00, half_life_hours=0.70),
        ScenarioSpec("flood", "optical", "segmentation", 0.90, half_life_hours=14.0),
        ScenarioSpec("ship_or_vehicle", "optical", "detection", 0.85, half_life_hours=1.40),
        ScenarioSpec("highway", "optical", "classification", 0.70, half_life_hours=24.0),
        ScenarioSpec("industrial", "optical", "classification", 0.65, half_life_hours=48.0),
        ScenarioSpec("residential", "optical", "classification", 0.50, half_life_hours=72.0),
        ScenarioSpec("forest", "multispectral", "classification", 0.45, half_life_hours=140.0),
        ScenarioSpec("annual_crop", "multispectral", "classification", 0.35, half_life_hours=140.0),
        ScenarioSpec("sea_lake", "multispectral", "classification", 0.35, half_life_hours=140.0),
        ScenarioSpec("cloudy_or_blank", "optical", "classification", 0.05, half_life_hours=0.50),
    ]
    return ScenarioRegistry(specs, prob_threshold=0.50)


def test_registry_loader_raises_when_half_life_is_null():
    """Registry loader and SimulationRunner must raise ScenarioRegistryConfigError when half_life_hours is null."""
    cfg = copy.deepcopy(load_config())
    cfg.scenario_registry.scenarios[0].half_life_hours = None
    with pytest.raises(ScenarioRegistryConfigError) as exc:
        ScenarioRegistry.from_config(cfg)
    assert "Data not available" in str(exc.value)
    assert "half_life_hours" in str(exc.value)

    with pytest.raises(ScenarioRegistryConfigError):
        SimulationRunner(cfg)


def test_default_config_legacy_equivalent_half_lives_load_cleanly():
    """Default config legacy-equivalent half-lives load and match legacy decay_rates.get_decay_rate."""
    cfg = load_config()
    reg = ScenarioRegistry.from_config(cfg)
    for item in cfg.scenario_registry.scenarios:
        spec = reg.get_scenario(item.name)
        expected_lambda = cfg.decay_rates.get_decay_rate(item.name)
        assert math.isclose(spec.decay_lambda, expected_lambda, rel_tol=1e-6)


def test_scenario_spec_computes_exact_lambda_from_half_life():
    """Verify lambda = ln(2) / T_1/2 and non-positive T_1/2 is rejected."""
    spec = ScenarioSpec("fire_or_smoke", "optical", "detection", 1.0, half_life_hours=2.0)
    assert abs(spec.decay_lambda - (math.log(2.0) / 2.0)) < 1e-12

    with pytest.raises(ScenarioRegistryConfigError):
        ScenarioSpec("bad", "optical", "detection", 1.0, half_life_hours=0.0)
    with pytest.raises(ScenarioRegistryConfigError):
        ScenarioSpec("bad_neg", "optical", "detection", 1.0, half_life_hours=-1.5)


def test_multilabel_usefulness_and_highest_weighted_lambda_selection():
    """Verify m_i = max_k(p_k * w_k) and lambda_i selects highest-weighted active scenario."""
    reg = _make_explicit_test_registry()
    # Both fire_or_smoke (w=1.0, T_1/2=0.70) and flood (w=0.90, T_1/2=14.0) exceed threshold 0.50:
    # fire_or_smoke has higher w_k (1.0 > 0.90) even though flood has higher p_k (0.95 > 0.60).
    probs = {
        "fire_or_smoke": 0.60,
        "flood": 0.95,
        "annual_crop": 0.10,
    }
    m_i, lambda_i, chosen = reg.compute_multilabel_utility_and_lambda(probs)
    expected_m = max(0.60 * 1.00, 0.95 * 0.90, 0.10 * 0.35)  # 0.855
    assert abs(m_i - expected_m) < 1e-9
    assert chosen == "fire_or_smoke"
    assert abs(lambda_i - math.log(2.0) / 0.70) < 1e-12

    # If threshold raised to 0.70, fire_or_smoke (0.60) is below threshold, so flood (0.95) supplies lambda
    m_i_hi, lambda_i_hi, chosen_hi = reg.compute_multilabel_utility_and_lambda(probs, prob_threshold=0.70)
    assert abs(m_i_hi - expected_m) < 1e-9
    assert chosen_hi == "flood"
    assert abs(lambda_i_hi - math.log(2.0) / 14.0) < 1e-12


def test_ground_truth_uses_identical_registry_mapping():
    """Evaluation ground-truth mapping must match compute_multilabel_utility_and_lambda."""
    reg = _make_explicit_test_registry()
    m_gt, lam_gt, chosen_gt = reg.evaluate_ground_truth("annual_crop", event_type="fire_or_smoke")
    assert chosen_gt == "fire_or_smoke"
    assert abs(m_gt - 1.00) < 1e-9
    assert abs(lam_gt - math.log(2.0) / 0.70) < 1e-12


def test_config_with_explicit_half_lives_loads_registry():
    """Supplying explicit half_life_hours in HaloConfig validates cleanly."""
    cfg = copy.deepcopy(load_config())
    for item in cfg.scenario_registry.scenarios:
        item.half_life_hours = 10.0
    reg = ScenarioRegistry.from_config(cfg)
    assert len(reg.scenarios) == len(cfg.scenario_registry.scenarios)
    assert abs(reg.get_scenario("fire_or_smoke").decay_lambda - (math.log(2.0) / 10.0)) < 1e-12
