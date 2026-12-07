"""RA-HALO: Risk-Aware, Freshness-Aware Satellite Data Scheduling.

Implements Phase 3 requirements:
- Expected delivery utility formulation accounting for contact availability, channel quality, and expiry.
- Marginal Opportunity Value (Urgency-Risk Value): Delta V_i = E[V_i | send now] - E[V_i | defer].
- Risk-aware storage eviction prioritizing future survival value.
- Incremental online rescheduling on state change triggers.
- Strictly guards against future information leakage.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.config import HaloConfig, RAHaloConfig, load_config
from src.contact_model import ContactModel, ContactOpportunity
from src.scheduler import greedy_schedule, knapsack_schedule
from src.utility import UtilityQueue, UtilityQueueItem


def compute_expected_delivery_utility(
    item: UtilityQueueItem,
    delivery_time_sec: float,
    link_success_prob: float = 1.0,
    expiry_threshold: float = 0.08,
) -> float:
    """Compute expected utility of an image if scheduled for delivery at delivery_time_sec.

    Formula: E[V_i(t)] = P(link success) * U_i(t) * 1[U_i(t) >= theta].

    Args:
        item: UtilityQueueItem candidate.
        delivery_time_sec: Projected delivery timestamp in seconds.
        link_success_prob: Prior probability of successful transmission link.
        expiry_threshold: Minimum utility threshold theta.

    Returns:
        Expected delivery utility value (>= 0.0).
    """
    age_hours = max(0.0, (delivery_time_sec - item.image.timestamp) / 3600.0)
    decay_factor = float(np.exp(-item.decay_rate * age_hours))
    projected_u = float(item.base_score * item.alert_boost * decay_factor)

    if projected_u < expiry_threshold:
        return 0.0

    return float(np.clip(link_success_prob, 0.0, 1.0) * projected_u)


def compute_marginal_opportunity_value(
    item: UtilityQueueItem,
    current_pass_time_sec: float,
    next_pass_time_sec: Optional[float],
    current_link_prob: float = 1.0,
    next_link_prob: float = 1.0,
    expiry_threshold: float = 0.08,
    opportunity_cost_weight: float = 1.0,
) -> Tuple[float, float, float]:
    """Compute Marginal Opportunity Value (Urgency-Risk Value).

    Delta V_i = E[V_i | send now] - opportunity_cost_weight * E[V_i | defer to next pass].

    If next_pass_time_sec is None (last pass), deferral value is zero.
    If the image expires before next_pass_time_sec, deferral value is zero (100% value at risk).

    Args:
        item: UtilityQueueItem candidate.
        current_pass_time_sec: Timestamp of current pass.
        next_pass_time_sec: Timestamp of subsequent pass or None.
        current_link_prob: Prior probability of current pass success.
        next_link_prob: Prior probability of next pass success.
        expiry_threshold: Minimum utility threshold theta.
        opportunity_cost_weight: Weight gamma on deferral cost.

    Returns:
        Tuple of (delta_v, e_now, e_defer).
    """
    e_now = compute_expected_delivery_utility(
        item=item,
        delivery_time_sec=current_pass_time_sec,
        link_success_prob=current_link_prob,
        expiry_threshold=expiry_threshold,
    )

    if next_pass_time_sec is None:
        e_defer = 0.0
    else:
        e_defer = compute_expected_delivery_utility(
            item=item,
            delivery_time_sec=next_pass_time_sec,
            link_success_prob=next_link_prob,
            expiry_threshold=expiry_threshold,
        )

    delta_v = max(0.0, e_now - opportunity_cost_weight * e_defer)
    return float(delta_v), float(e_now), float(e_defer)


class RAHALOScheduler:
    """Risk-Aware, Freshness-Aware Satellite Data Scheduler (RA-HALO)."""

    def __init__(self, config: Optional[HaloConfig] = None, contact_model: Optional[ContactModel] = None):
        """Initialize RA-HALO Scheduler.

        Args:
            config: HaloConfig instance.
            contact_model: Optional ContactModel instance for contact priors.
        """
        self.config = config or load_config()
        self.ra_cfg: RAHaloConfig = getattr(self.config, "ra_halo", RAHaloConfig())
        self.contact_model = contact_model or ContactModel(self.config)
        self.theta = self.config.utility_model.expiry_threshold

    def calculate_priorities(
        self,
        queue: UtilityQueue,
        current_time_sec: float,
        next_pass_time_sec: Optional[float] = None,
        current_pass_prob: float = 1.0,
        next_pass_prob: float = 1.0,
    ) -> List[Tuple[UtilityQueueItem, float, float]]:
        """Calculate RA-HALO composite risk-freshness priority density for all queue items.

        Returns:
            List of tuples: (item, composite_priority_density, delta_v).
        """
        capacity_bytes = self.config.satellite.storage_capacity_bytes
        current_queue_bytes = queue.total_bytes
        storage_ratio = float(current_queue_bytes / max(1, capacity_bytes))

        # Storage pressure risk multiplier
        thresh = self.ra_cfg.storage_pressure_threshold
        if storage_ratio > thresh:
            pressure_excess = (storage_ratio - thresh) / max(0.01, 1.0 - thresh)
            storage_risk_factor = 1.0 + (pressure_excess ** self.ra_cfg.storage_risk_gamma) * 0.5
        else:
            storage_risk_factor = 1.0

        priorities = []
        for item in queue.items:
            delta_v, e_now, e_defer = compute_marginal_opportunity_value(
                item=item,
                current_pass_time_sec=current_time_sec,
                next_pass_time_sec=next_pass_time_sec,
                current_link_prob=current_pass_prob,
                next_link_prob=next_pass_prob,
                expiry_threshold=self.theta,
                opportunity_cost_weight=self.ra_cfg.opportunity_cost_weight,
            )

            # Combined risk-freshness value:
            # 70% urgency difference (risk of loss) + 30% immediate expected ground utility
            composite_val = (0.70 * delta_v + 0.30 * e_now) * storage_risk_factor * item.covered_priority_factor

            # Priority density (value per byte)
            density = composite_val / max(1, item.size_bytes)
            priorities.append((item, density, delta_v))

        return priorities

    def schedule(
        self,
        items: List[UtilityQueueItem],
        downlink_budget_bytes: int,
        current_time_sec: float,
        next_pass_time_sec: Optional[float] = None,
        current_pass_prob: float = 1.0,
        next_pass_prob: float = 1.0,
        use_knapsack: bool = False,
    ) -> Tuple[List[UtilityQueueItem], int, float]:
        """Execute RA-HALO scheduling selection for the opening contact window.

        Args:
            items: Candidate items in queue.
            downlink_budget_bytes: Byte budget D for the pass.
            current_time_sec: Contact pass opening timestamp.
            next_pass_time_sec: Start timestamp of subsequent contact pass.
            current_pass_prob: Prior reliability of current pass.
            next_pass_prob: Prior reliability of subsequent pass.
            use_knapsack: If True, uses discrete 0/1 knapsack on composite scores.

        Returns:
            Tuple of (selected_items, total_bytes_selected, total_composite_score).
        """
        if not items or downlink_budget_bytes <= 0:
            return [], 0, 0.0

        # Create temporary queue to score items
        temp_queue = UtilityQueue(self.config)
        temp_queue.items = list(items)

        scored = self.calculate_priorities(
            queue=temp_queue,
            current_time_sec=current_time_sec,
            next_pass_time_sec=next_pass_time_sec,
            current_pass_prob=current_pass_prob,
            next_pass_prob=next_pass_prob,
        )

        # Assign composite scores for knapsack / greedy
        for item, density, delta_v in scored:
            item.current_score = density * item.size_bytes  # Total composite priority score

        if use_knapsack:
            return knapsack_schedule(
                [it for it, _, _ in scored],
                downlink_budget_bytes,
                discretization_kb=self.config.scheduler.knapsack_discretization_kb,
            )
        else:
            # Sort descending by priority density
            scored.sort(key=lambda x: (x[1], x[0].image.timestamp), reverse=True)
            selected: List[UtilityQueueItem] = []
            bytes_used = 0
            score_achieved = 0.0

            for item, density, _ in scored:
                if bytes_used + item.size_bytes <= downlink_budget_bytes:
                    selected.append(item)
                    bytes_used += item.size_bytes
                    score_achieved += density * item.size_bytes

            return selected, bytes_used, score_achieved

    def risk_aware_evict(
        self,
        queue: UtilityQueue,
        required_headroom_bytes: int,
        current_time_sec: float,
        next_pass_time_sec: Optional[float] = None,
        next_pass_prob: float = 1.0,
    ) -> List[UtilityQueueItem]:
        """Risk-aware storage eviction policy.

        Prioritizes evicting:
        1. Already-acknowledged images.
        2. Images with ZERO future survival value (will expire before next pass: E[V_defer] = 0).
        3. Images with lowest expected future survival value per byte.

        Preserves high-priority event imagery that can survive until next pass.

        Args:
            queue: Onboard UtilityQueue.
            required_headroom_bytes: Bytes needed for incoming capture.
            current_time_sec: Current timestamp.
            next_pass_time_sec: Next pass timestamp.
            next_pass_prob: Next pass probability.

        Returns:
            List of evicted UtilityQueueItem objects.
        """
        capacity = self.config.satellite.storage_capacity_bytes
        if queue.total_bytes + required_headroom_bytes <= capacity:
            return []

        evicted: List[UtilityQueueItem] = []
        current_bytes = queue.total_bytes

        # Calculate future survival value for unacknowledged candidates
        def future_survival_value(it: UtilityQueueItem) -> Tuple[float, float]:
            if next_pass_time_sec is None:
                return (0.0, 0.0)
            e_future = compute_expected_delivery_utility(
                item=it,
                delivery_time_sec=next_pass_time_sec,
                link_success_prob=next_pass_prob,
                expiry_threshold=self.theta,
            )
            density = e_future / max(1, it.size_bytes)
            return (e_future, density)

        # Sort ascending by future survival value density (lowest future value evicted first)
        candidates = sorted(
            queue.items,
            key=lambda it: (
                0 if it.is_expired else 1,
                future_survival_value(it)[1],
                -it.size_bytes,  # Break ties by larger size to free more space
            ),
        )

        for it in candidates:
            queue.remove(it)
            evicted.append(it)
            current_bytes -= it.size_bytes
            if current_bytes + required_headroom_bytes <= capacity:
                break

        return evicted
