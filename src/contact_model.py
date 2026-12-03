"""Contact opportunity and delivery uncertainty model for satellite downlink scheduling.

Implements Phase 3 Section 1 requirements:
- Represents contact opportunities with usable duration, data rate, and channel reliability.
- Supports both deterministic and stochastic operational modes.
- Avoids future information leakage: schedulers query prior expected delivery probabilities,
  while actual stochastic channel events (fades, dropouts) are sampled by the simulator at contact time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.config import ContactModelConfig, HaloConfig, load_config
from src.simulator import GroundPass


@dataclass
class ContactOpportunity:
    """Represents a scheduled ground station contact window."""
    pass_index: int
    start_time: float
    nominal_duration_sec: float
    nominal_rate_mbps: float
    # Channel reliability priors known to scheduler at decision time
    link_availability_prob: float = 1.0    # Prior P(station acquires tracking)
    tx_completion_prob: float = 1.0        # Prior P(transmission completes without drop)
    channel_attenuation_expected: float = 1.0 # Prior E[effective rate / nominal rate]
    # Realized outcome (sampled by simulator at pass execution time only)
    is_realized: bool = False
    is_available: bool = True
    actual_duration_sec: float = 400.0
    actual_rate_mbps: float = 20.0
    actual_budget_bytes: int = 100_000_000

    @property
    def expected_budget_bytes(self) -> int:
        """Expected transmission capacity in bytes based on prior knowledge."""
        nominal_bytes = (self.nominal_duration_sec * self.nominal_rate_mbps * 1_000_000) / 8.0
        expected = nominal_bytes * self.link_availability_prob * self.channel_attenuation_expected * self.tx_completion_prob
        return int(expected)


class ContactModel:
    """Manages satellite-ground contact schedule and delivery uncertainty dynamics."""

    def __init__(self, config: Optional[HaloConfig] = None, seed: int = 42):
        """Initialize ContactModel.

        Args:
            config: HaloConfig instance.
            seed: Random seed for stochastic pass realization.
        """
        self.config = config or load_config()
        self.cm_cfg = getattr(self.config, "contact_model", ContactModelConfig())
        self.rng = np.random.RandomState(seed)
        self.opportunities: List[ContactOpportunity] = []
        self._build_schedule()

    def _build_schedule(self) -> None:
        """Construct contact schedule using build_ground_pass_schedule from simulator."""
        from src.simulator import build_ground_pass_schedule
        passes = build_ground_pass_schedule(self.config)
        self.opportunities = []

        for p in passes:
            if self.cm_cfg.mode == "deterministic":
                p_avail = 1.0
                p_tx = 1.0
                att_exp = 1.0
            else:
                p_avail = float(self.cm_cfg.default_pass_reliability)
                p_tx = float(self.cm_cfg.default_tx_success_rate)
                att_min, att_max = self.cm_cfg.rain_fade_attenuation_range
                att_exp = float((att_min + att_max) / 2.0)

            dur_sec = max(1.0, p.duration_sec)
            nom_rate = (p.budget_bytes * 8.0) / (dur_sec * 1_000_000.0)

            opp = ContactOpportunity(
                pass_index=p.pass_index,
                start_time=p.start_time,
                nominal_duration_sec=dur_sec,
                nominal_rate_mbps=nom_rate,
                link_availability_prob=p_avail,
                tx_completion_prob=p_tx,
                channel_attenuation_expected=att_exp,
                actual_budget_bytes=p.budget_bytes,
            )
            self.opportunities.append(opp)

    def get_opportunity(self, pass_index: int) -> Optional[ContactOpportunity]:
        """Lookup contact opportunity by pass_index or list index."""
        for opp in self.opportunities:
            if opp.pass_index == pass_index:
                return opp
        if 0 <= pass_index < len(self.opportunities):
            return self.opportunities[pass_index]
        return None

    def get_upcoming_contacts(self, current_time_sec: float) -> List[ContactOpportunity]:
        """Return list of contact opportunities occurring at or after current_time_sec."""
        return [opp for opp in self.opportunities if opp.start_time >= current_time_sec - 1.0]

    def get_next_contact(self, current_time_sec: float) -> Optional[ContactOpportunity]:
        """Return the immediately next scheduled contact opportunity."""
        upcoming = self.get_upcoming_contacts(current_time_sec)
        return upcoming[0] if upcoming else None

    def sample_pass_execution(self, pass_index: int) -> ContactOpportunity:
        """Sample actual channel outcome at pass execution time.

        Strictly called ONLY when pass_start event fires in simulation.
        Never exposed to the scheduler prior to pass execution.

        Args:
            pass_index: Index of the pass opening now.

        Returns:
            Realized ContactOpportunity with actual usable capacity.
        """
        opp = None
        for o in self.opportunities:
            if o.pass_index == pass_index:
                opp = o
                break
        if opp is None and 0 <= pass_index < len(self.opportunities):
            opp = self.opportunities[pass_index]
        if opp is None:
            raise IndexError(f"Pass index {pass_index} not found in contact schedule")

        if opp.is_realized:
            return opp

        if self.cm_cfg.mode == "deterministic":
            opp.is_available = True
            opp.actual_duration_sec = opp.nominal_duration_sec
            opp.actual_rate_mbps = opp.nominal_rate_mbps
        else:
            # Stochastic realization
            # 1. Pass availability (station acquisition)
            u_avail = self.rng.uniform(0.0, 1.0)
            opp.is_available = (u_avail <= opp.link_availability_prob)

            if not opp.is_available:
                opp.actual_duration_sec = 0.0
                opp.actual_rate_mbps = 0.0
            else:
                # 2. Atmospheric / rain fade rate attenuation
                att_min, att_max = self.cm_cfg.rain_fade_attenuation_range
                attenuation = float(self.rng.uniform(att_min, att_max))
                opp.actual_rate_mbps = opp.nominal_rate_mbps * attenuation

                # 3. Usable duration (potential early lock-loss)
                u_loss = self.rng.uniform(0.0, 1.0)
                if u_loss < self.cm_cfg.interruption_probability:
                    fraction = float(self.rng.uniform(0.3, 0.8))
                    opp.actual_duration_sec = max(
                        self.cm_cfg.min_pass_duration_sec,
                        opp.nominal_duration_sec * fraction,
                    )
                else:
                    opp.actual_duration_sec = opp.nominal_duration_sec

        actual_bytes = int((opp.actual_duration_sec * opp.actual_rate_mbps * 1_000_000) / 8.0)
        opp.actual_budget_bytes = max(0, actual_bytes)
        opp.is_realized = True
        return opp

    def get_delivery_success_probability(
        self,
        target_pass_index: int,
        item_size_bytes: int,
        estimated_cumulative_bytes_ahead: int = 0,
    ) -> float:
        """Estimate prior probability of successful transmission by end of target_pass_index.

        P(success) = P(pass available) * P(packet tx success) * P(capacity >= cumulative_bytes).

        Args:
            target_pass_index: Scheduled pass index.
            item_size_bytes: Size of frame to transmit.
            estimated_cumulative_bytes_ahead: Volume of higher-priority frames.

        Returns:
            Probability value in [0.0, 1.0].
        """
        opp = None
        for o in self.opportunities:
            if o.pass_index == target_pass_index:
                opp = o
                break
        if opp is None and 0 <= target_pass_index < len(self.opportunities):
            opp = self.opportunities[target_pass_index]
        if opp is None:
            return 0.0
        p_channel = opp.link_availability_prob * opp.tx_completion_prob

        # Capacity sufficiency check against expected budget
        required_bytes = estimated_cumulative_bytes_ahead + item_size_bytes
        exp_budget = opp.expected_budget_bytes

        if exp_budget <= 0:
            return 0.0

        if required_bytes <= exp_budget:
            # Within expected budget
            p_capacity = 1.0 - 0.2 * max(0.0, (required_bytes / max(1, exp_budget)) - 0.8) / 0.2
            p_capacity = float(np.clip(p_capacity, 0.1, 1.0))
        else:
            # Over expected budget: probability diminishes
            overflow_ratio = (required_bytes - exp_budget) / max(1, exp_budget)
            p_capacity = float(max(0.0, 1.0 - overflow_ratio))

        return float(np.clip(p_channel * p_capacity, 0.0, 1.0))
