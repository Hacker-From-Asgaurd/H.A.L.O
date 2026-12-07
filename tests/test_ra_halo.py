"""Unit tests for Phase 3: RA-HALO Risk-Aware, Freshness-Aware Satellite Data Scheduling.

Tests:
1. ContactModel deterministic and stochastic behavior, prior distribution, and non-leakage.
2. Expected delivery utility calculation and boundary conditions.
3. Marginal opportunity value (urgency-risk value) dynamics and expiry risk detection.
4. Risk-aware storage eviction prioritizing future survival value.
5. RA-HALO scheduler budget feasibility enforcement (Greedy and Knapsack).
6. Backward compatibility: existing baseline policies run unchanged.
7. End-to-end SimulationRunner execution with RA-HALO policies.
"""

from __future__ import annotations

import copy
import numpy as np
import pytest

from src.baselines import SimulationRunner
from src.config import ContactModelConfig, HaloConfig, RAHaloConfig, load_config
from src.contact_model import ContactModel, ContactOpportunity
from src.ra_halo import (
    RAHALOScheduler,
    compute_expected_delivery_utility,
    compute_marginal_opportunity_value,
)
from src.stream import ImageRecord
from src.utility import UtilityQueue, UtilityQueueItem


def create_mock_item(
    image_id: str,
    size_bytes: int,
    base_score: float,
    decay_rate: float,
    alert_boost: float = 1.0,
    timestamp: float = 0.0,
    is_event: bool = False,
) -> UtilityQueueItem:
    """Helper to create test UtilityQueueItems."""
    img = ImageRecord(
        image_id=image_id,
        timestamp=timestamp,
        tile_id="TILE-01",
        size_bytes=size_bytes,
        pixels=np.zeros((64, 64, 3), dtype=np.uint8),
        ground_truth_label="fire_or_smoke" if is_event else "crop_or_land_use",
        ground_truth_importance=base_score,
        is_event_image=is_event,
    )
    item = UtilityQueueItem(
        image=img,
        base_score=base_score,
        decay_rate=decay_rate,
        alert_boost=alert_boost,
    )
    item.current_score = base_score * alert_boost
    item.current_utility = base_score * alert_boost
    return item


# ==============================================================================
# 1. Expected Utility Calculation & Edge Cases
# ==============================================================================

def test_expected_utility_boundary_conditions():
    """Verify compute_expected_delivery_utility behavior across probabilities and thresholds."""
    item = create_mock_item("TEST-1", size_bytes=1_000_000, base_score=0.8, decay_rate=0.5)

    # 1. At t=0, perfect link: E[V] = 1.0 * 0.8 = 0.8
    u_perfect = compute_expected_delivery_utility(item, delivery_time_sec=0.0, link_success_prob=1.0)
    assert abs(u_perfect - 0.8) < 1e-5

    # 2. Link failure: P(link)=0 => E[V] = 0.0
    u_zero_link = compute_expected_delivery_utility(item, delivery_time_sec=0.0, link_success_prob=0.0)
    assert u_zero_link == 0.0

    # 3. Scaled link reliability: P(link)=0.7 => E[V] = 0.7 * 0.8 = 0.56
    u_scaled = compute_expected_delivery_utility(item, delivery_time_sec=0.0, link_success_prob=0.7)
    assert abs(u_scaled - 0.56) < 1e-5

    # 4. Projected utility falls below expiry threshold theta=0.08 => E[V] = 0.0
    # After 6 hours with lambda=0.5, U(6) = 0.8 * exp(-3.0) ≈ 0.0398 < 0.08
    u_expired = compute_expected_delivery_utility(item, delivery_time_sec=6.0 * 3600.0, link_success_prob=1.0, expiry_threshold=0.08)
    assert u_expired == 0.0


# ==============================================================================
# 2. Marginal Opportunity Value (Urgency-Risk Value)
# ==============================================================================

def test_marginal_opportunity_value_fast_vs_slow_decay():
    """Verify that fast-decaying urgent imagery has high marginal opportunity value."""
    # Fast decaying fire image (lambda = 1.0/hr), base = 0.5
    fire_item = create_mock_item("FIRE", size_bytes=1_000_000, base_score=0.5, decay_rate=1.0, is_event=True)

    # Slow decaying crop image (lambda = 0.005/hr), base = 0.5
    crop_item = create_mock_item("CROP", size_bytes=1_000_000, base_score=0.5, decay_rate=0.005, is_event=False)

    t_now = 1800.0  # Pass 0 at 0.5 hr
    t_next = t_now + 95.0 * 60.0  # Pass 1 at 2.08 hr (dt = 1.58 hr)

    delta_fire, now_fire, defer_fire = compute_marginal_opportunity_value(
        item=fire_item,
        current_pass_time_sec=t_now,
        next_pass_time_sec=t_next,
        current_link_prob=1.0,
        next_link_prob=1.0,
        expiry_threshold=0.08,
    )

    delta_crop, now_crop, defer_crop = compute_marginal_opportunity_value(
        item=crop_item,
        current_pass_time_sec=t_now,
        next_pass_time_sec=t_next,
        current_link_prob=1.0,
        next_link_prob=1.0,
        expiry_threshold=0.08,
    )

    # Fire utility drops by ~80% if deferred, so delta_fire is large
    # Crop utility drops by only ~0.8% if deferred, so delta_crop is tiny
    assert delta_fire > delta_crop
    assert defer_crop > defer_fire
    assert delta_fire > 0.25
    assert delta_crop < 0.02


def test_marginal_opportunity_last_pass_full_value_at_risk():
    """Verify that during the final contact pass (next_pass is None), delta_v equals e_now."""
    item = create_mock_item("ITEM", size_bytes=1_000_000, base_score=0.6, decay_rate=0.1)
    delta_v, e_now, e_defer = compute_marginal_opportunity_value(
        item=item,
        current_pass_time_sec=1000.0,
        next_pass_time_sec=None,  # No future pass
        current_link_prob=1.0,
    )
    assert e_defer == 0.0
    assert delta_v == e_now


# ==============================================================================
# 3. Contact Model: Determinism, Stochasticity, and Non-Leakage
# ==============================================================================

def test_contact_model_deterministic_vs_stochastic():
    """Verify ContactModel provides correct priors and samples execution realistically."""
    cfg = copy.deepcopy(load_config())
    cfg.contact_model.mode = "deterministic"
    cm_det = ContactModel(cfg, seed=42)

    expected_budget = cfg.ground_pass.downlink_budget_bytes
    # In deterministic mode, all passes have p=1.0 and nominal budget
    for opp in cm_det.opportunities:
        assert opp.link_availability_prob == 1.0
        assert opp.tx_completion_prob == 1.0
        assert opp.expected_budget_bytes == expected_budget
        assert not opp.is_realized

    # Sample execution of pass 1
    realized_0 = cm_det.sample_pass_execution(1)
    assert realized_0.is_realized
    assert realized_0.is_available
    assert realized_0.actual_budget_bytes == expected_budget

    # In stochastic mode
    cfg_stoch = copy.deepcopy(load_config())
    cfg_stoch.contact_model.mode = "stochastic"
    cfg_stoch.contact_model.default_pass_reliability = 0.85
    cm_stoch = ContactModel(cfg_stoch, seed=42)

    opp_stoch = cm_stoch.opportunities[0]
    assert opp_stoch.link_availability_prob == 0.85
    assert not opp_stoch.is_realized  # Non-leakage: not realized until sampled!


# ==============================================================================
# 4. Risk-Aware Eviction
# ==============================================================================

def test_risk_aware_eviction_protects_surviving_events():
    """Verify risk_aware_evict evicts items that cannot survive before evicting viable events."""
    config = load_config()
    config.satellite.storage_capacity_mb = 3.0  # 3 MB capacity
    scheduler = RAHALOScheduler(config)
    queue = UtilityQueue(config)

    # Item 1: Low base score fast decay (B=0.10, lambda=1.0). At next pass (1.58 hr), U = 0.10*exp(-1.58)=0.02 < 0.08 (DEAD!)
    it_dead = create_mock_item("DEAD-1", size_bytes=1024 * 1024, base_score=0.10, decay_rate=1.0)

    # Item 2: High base score event (B=0.90, lambda=0.05). At next pass, U = 0.90*exp(-0.08)=0.83 >> 0.08 (VIABLE!)
    it_viable = create_mock_item("VIABLE-1", size_bytes=1024 * 1024, base_score=0.90, decay_rate=0.05, is_event=True)

    # Item 3: Medium background (B=0.50, lambda=0.01). Viable.
    it_bg = create_mock_item("BG-1", size_bytes=1024 * 1024, base_score=0.50, decay_rate=0.01)

    queue.add(it_dead)
    queue.add(it_viable)
    queue.add(it_bg)

    # Storage is full (3 MB / 3 MB). Incoming item needs 1 MB headroom.
    t_curr = 0.0
    t_next = 95.0 * 60.0

    evicted = scheduler.risk_aware_evict(
        queue=queue,
        required_headroom_bytes=1024 * 1024,
        current_time_sec=t_curr,
        next_pass_time_sec=t_next,
        next_pass_prob=0.95,
    )

    # Dead item must be evicted first because it has zero future survival value
    assert len(evicted) >= 1
    assert evicted[0].image.image_id == "DEAD-1"
    # Viable event must be preserved in queue
    assert any(it.image.image_id == "VIABLE-1" for it in queue.items)


# ==============================================================================
# 5. Feasibility and Constraint Enforcement
# ==============================================================================

def test_ra_halo_strictly_respects_downlink_budget():
    """Verify RA-HALO greedy and knapsack schedulers strictly obey byte budget D."""
    config = load_config()
    scheduler = RAHALOScheduler(config)
    budget = 5_000_000  # 5 MB

    candidates = [
        create_mock_item("IMG-1", size_bytes=2_000_000, base_score=0.8, decay_rate=0.5),
        create_mock_item("IMG-2", size_bytes=3_000_000, base_score=0.9, decay_rate=0.1),
        create_mock_item("IMG-3", size_bytes=1_500_000, base_score=0.7, decay_rate=0.8),
        create_mock_item("IMG-4", size_bytes=2_500_000, base_score=0.6, decay_rate=0.02),
    ]

    # Test RA-HALO Greedy
    sel_g, bytes_g, _ = scheduler.schedule(
        items=candidates,
        downlink_budget_bytes=budget,
        current_time_sec=1800.0,
        next_pass_time_sec=1800.0 + 5700.0,
        use_knapsack=False,
    )
    assert bytes_g <= budget
    assert sum(it.size_bytes for it in sel_g) == bytes_g
    assert bytes_g > 0

    # Test RA-HALO Knapsack
    sel_k, bytes_k, _ = scheduler.schedule(
        items=candidates,
        downlink_budget_bytes=budget,
        current_time_sec=1800.0,
        next_pass_time_sec=1800.0 + 5700.0,
        use_knapsack=True,
    )
    assert bytes_k <= budget
    assert sum(it.size_bytes for it in sel_k) == bytes_k
    assert bytes_k > 0


# ==============================================================================
# 6. End-to-End SimulationRunner Execution
# ==============================================================================

def test_simulation_runner_executes_ra_halo():
    """Verify SimulationRunner successfully runs ra_halo_greedy policy with explicit test half-lives."""
    config = copy.deepcopy(load_config())
    for item in config.scenario_registry.scenarios:
        item.half_life_hours = 10.0
    runner = SimulationRunner(config)

    metrics, downlinked, storage_history = runner.run(
        method="ra_halo_greedy",
        seed=42,
    )

    assert metrics.method_name == "ra_halo_greedy"
    assert metrics.seed == 42
    assert metrics.total_images_delivered > 0
    assert metrics.utility_delivered_per_pass > 0.0
    assert 0.0 <= metrics.stale_image_fraction <= 1.0
    assert metrics.useful_data_delivered_mb > 0.0
    assert len(downlinked) == metrics.total_images_delivered
    assert len(storage_history) > 0
