"""Configurable scenario families for simulation realism and sensitivity evaluation.

Implements Phase 4 Section 2 requirements:
- Defines standardized operational conditions across storage pressure, contact dynamics,
  bandwidth variations, workload intensities, and stochastic space weather.
- Prevents artificial advantages by evaluating all schedulers under identical paired parameters.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from src.config import HaloConfig, load_config


@dataclass
class ScenarioDefinition:
    """Formal declaration of an experimental simulation scenario."""
    scenario_id: str
    name: str
    description: str
    config_overrides: Dict[str, Any]


SCENARIO_FAMILIES: Dict[str, ScenarioDefinition] = {
    "nominal": ScenarioDefinition(
        scenario_id="nominal",
        name="Nominal Baseline",
        description="Standard 500 MB CubeSat storage, 20 Mbps downlink, 95-min orbit, 45s capture, deterministic link.",
        config_overrides={},
    ),
    "storage_pressure_high": ScenarioDefinition(
        scenario_id="storage_pressure_high",
        name="High Storage Pressure",
        description="Severely constrained onboard storage (100 MB vs 500 MB nominal). Tests eviction and congestion handling.",
        config_overrides={
            "satellite.storage_capacity_mb": 100.0,
        },
    ),
    "storage_pressure_low": ScenarioDefinition(
        scenario_id="storage_pressure_low",
        name="Abundant Storage",
        description="Large onboard storage buffer (2000 MB). Tests behavior when buffer overflow drops are eliminated.",
        config_overrides={
            "satellite.storage_capacity_mb": 2000.0,
        },
    ),
    "intermittent_downlink": ScenarioDefinition(
        scenario_id="intermittent_downlink",
        name="Intermittent Stochastic Downlink",
        description="Variable contact link: 75% pass acquisition probability, 85% packet completion, 15% early lock-loss.",
        config_overrides={
            "contact_model.mode": "stochastic",
            "contact_model.default_pass_reliability": 0.75,
            "contact_model.default_tx_success_rate": 0.85,
            "contact_model.interruption_probability": 0.15,
            "ra_halo.risk_mode": "stochastic",
        },
    ),
    "high_workload_burst": ScenarioDefinition(
        scenario_id="high_workload_burst",
        name="High Workload Burst",
        description="Triple capture rate (15-second image interval vs 45s) creating high queue congestion.",
        config_overrides={
            "satellite.capture_interval_sec": 15.0,
        },
    ),
    "infrequent_contacts": ScenarioDefinition(
        scenario_id="infrequent_contacts",
        name="Infrequent Ground Contacts",
        description="180-minute orbit revisit interval (sparse ground station network). Tests long-term aging and expiry.",
        config_overrides={
            "ground_pass.pass_interval_min": 180.0,
            "ground_pass.downlink_budget_mb_per_pass": 150.0,
        },
    ),
    "adverse_space_weather": ScenarioDefinition(
        scenario_id="adverse_space_weather",
        name="Adverse Space Weather",
        description="Severe atmospheric attenuation (rain fade attenuation 0.40 - 0.75) and 70% pass availability.",
        config_overrides={
            "contact_model.mode": "stochastic",
            "contact_model.default_pass_reliability": 0.70,
            "contact_model.rain_fade_attenuation_range": [0.40, 0.75],
            "contact_model.interruption_probability": 0.20,
            "ra_halo.risk_mode": "stochastic",
        },
    ),
    "storage_eviction_stress": ScenarioDefinition(
        scenario_id="storage_eviction_stress",
        name="Storage Eviction Stress (30 MB + Intermittent Link)",
        description="Constrained 30 MB buffer (< 59.7 MB nominal min peak) with intermittent downlink to force buffer eviction across RA-HALO and baselines.",
        config_overrides={
            "satellite.storage_capacity_mb": 30.0,
            "contact_model.mode": "stochastic",
            "contact_model.default_pass_reliability": 0.75,
            "contact_model.default_tx_success_rate": 0.85,
            "contact_model.interruption_probability": 0.15,
            "ra_halo.risk_mode": "stochastic",
        },
    ),
}


def build_scenario_config(scenario_id: str, base_config: Optional[HaloConfig] = None) -> HaloConfig:
    """Construct a deeply cloned HaloConfig instance customized for the target scenario."""
    if scenario_id not in SCENARIO_FAMILIES:
        raise ValueError(f"Unknown scenario '{scenario_id}'. Available: {list(SCENARIO_FAMILIES.keys())}")

    cfg = copy.deepcopy(base_config or load_config())
    defn = SCENARIO_FAMILIES[scenario_id]

    for key_path, val in defn.config_overrides.items():
        parts = key_path.split(".")
        target = cfg
        for p in parts[:-1]:
            target = getattr(target, p)
        setattr(target, parts[-1], val)

    return cfg
