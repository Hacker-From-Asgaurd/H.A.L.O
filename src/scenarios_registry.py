"""Modular scenario registry for multi-label utility and mission-defined decay rates.

Implements Phase 3 requirements:
- Defines scenarios with explicit `name`, `modality`, `task`, `weight_w_k`, and `half_life_hours` (T_1/2).
- Computes `lambda = ln(2) / T_1/2` strictly from user-supplied mission requirements.
- Refuses to validate or run any scenario whose `half_life_hours` is null/missing or non-positive.
- Provides unified multi-label usefulness m_i = max_k(p_k * w_k) and decay rate lambda_i selection
  used identically by onboard scoring and ground-truth evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from src.config import HaloConfig, ScenarioRegistryConfig, ScenarioRegistryItemConfig, load_config

VALID_MODALITIES = ("optical", "multispectral", "sar")
VALID_TASKS = ("classification", "detection", "segmentation", "change")


class ScenarioRegistryConfigError(ValueError):
    """Raised when scenario registry configuration is missing required mission parameters."""


@dataclass(frozen=True)
class ScenarioSpec:
    """Validated scenario definition with explicit mission half-life and decay constant."""

    name: str
    modality: Literal["optical", "multispectral", "sar"]
    task: Literal["classification", "detection", "segmentation", "change"]
    weight_w_k: float
    half_life_hours: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ScenarioRegistryConfigError("Scenario name must be non-empty.")
        if self.modality not in VALID_MODALITIES:
            raise ScenarioRegistryConfigError(
                f"Scenario '{self.name}' has invalid modality '{self.modality}'. "
                f"Expected one of {VALID_MODALITIES}."
            )
        if self.task not in VALID_TASKS:
            raise ScenarioRegistryConfigError(
                f"Scenario '{self.name}' has invalid task '{self.task}'. "
                f"Expected one of {VALID_TASKS}."
            )
        if not (0.0 <= self.weight_w_k <= 1.0):
            raise ScenarioRegistryConfigError(
                f"Scenario '{self.name}' weight_w_k={self.weight_w_k} must be in [0.0, 1.0]."
            )
        if self.half_life_hours is None or self.half_life_hours <= 0.0:
            raise ScenarioRegistryConfigError(
                f"Data not available: scenario '{self.name}' has half_life_hours={self.half_life_hours}. "
                "half_life_hours (T_1/2) and lambda = ln(2)/T_1/2 are mission requirements and must be "
                "explicitly supplied (> 0) in config.yaml before running."
            )

    @property
    def decay_lambda(self) -> float:
        """Exponential decay constant lambda = ln(2) / half_life_hours (1/hour)."""
        return math.log(2.0) / float(self.half_life_hours)


class ScenarioRegistry:
    """Registry of validated mission scenarios driving multi-label usefulness and decay selection."""

    def __init__(self, scenarios: List[ScenarioSpec], prob_threshold: float = 0.50):
        if not scenarios:
            raise ScenarioRegistryConfigError(
                "Data not available: scenario_registry.scenarios is empty. "
                "At least one validated scenario with explicit half_life_hours is required."
            )
        if not (0.0 <= prob_threshold <= 1.0):
            raise ScenarioRegistryConfigError(
                f"prob_threshold={prob_threshold} must be in [0.0, 1.0]."
            )
        self.prob_threshold = float(prob_threshold)
        self.scenarios: Dict[str, ScenarioSpec] = {}
        for spec in scenarios:
            if spec.name in self.scenarios:
                raise ScenarioRegistryConfigError(f"Duplicate scenario name '{spec.name}'.")
            self.scenarios[spec.name] = spec

    @classmethod
    def from_config(cls, config: Optional[HaloConfig] = None) -> "ScenarioRegistry":
        """Build and validate a ScenarioRegistry from HaloConfig.

        Raises:
            ScenarioRegistryConfigError: If any scenario has null/missing/non-positive half_life_hours.
        """
        cfg = config or load_config()
        sr_cfg: ScenarioRegistryConfig = cfg.scenario_registry
        if not sr_cfg.scenarios:
            raise ScenarioRegistryConfigError(
                "Data not available: config.scenario_registry.scenarios is empty."
            )

        specs: List[ScenarioSpec] = []
        for item in sr_cfg.scenarios:
            if item.half_life_hours is None:
                raise ScenarioRegistryConfigError(
                    f"Data not available: scenario '{item.name}' has half_life_hours=null in config. "
                    "half_life_hours (T_1/2) and lambda = ln(2)/T_1/2 are mission requirements; "
                    "no scenario may run without an explicit positive half_life_hours in config."
                )
            specs.append(
                ScenarioSpec(
                    name=item.name,
                    modality=item.modality,  # type: ignore[arg-type]
                    task=item.task,  # type: ignore[arg-type]
                    weight_w_k=float(item.weight_w_k),
                    half_life_hours=float(item.half_life_hours),
                )
            )
        return cls(scenarios=specs, prob_threshold=float(sr_cfg.prob_threshold))

    def get_scenario(self, name: str) -> ScenarioSpec:
        """Retrieve a validated ScenarioSpec by exact or normalized alias match."""
        if name in self.scenarios:
            return self.scenarios[name]
        norm = name.lower().replace(" ", "_").replace("-", "_")
        for key, spec in self.scenarios.items():
            if key == norm or key in norm or norm in key:
                return spec
        # Common alias mappings for synthetic stream / EuroSAT labels
        alias_map = {
            "cloudy": "cloudy_or_blank",
            "blank": "cloudy_or_blank",
            "river": "flood",
            "crop_or_land_use": "annual_crop",
            "permanent_crop": "annual_crop",
            "herbaceous_vegetation": "annual_crop",
            "pasture": "annual_crop",
            "highway_infrastructure": "highway",
        }
        if norm in alias_map and alias_map[norm] in self.scenarios:
            return self.scenarios[alias_map[norm]]
        raise KeyError(f"Scenario '{name}' is not registered in ScenarioRegistry.")

    def compute_multilabel_utility_and_lambda(
        self,
        probs_by_scenario: Dict[str, float],
        prob_threshold: Optional[float] = None,
    ) -> Tuple[float, float, str]:
        """Compute m_i = max_k(p_k * w_k) and lambda_i of highest-weighted scenario with p_k > threshold.

        If no scenario exceeds `prob_threshold`, selects the scenario with the highest
        weighted probability `p_k * w_k` so that lambda_i always originates from an explicit
        registry entry (never a hardcoded constant).

        Returns:
            Tuple of (usefulness_m_i, lambda_i, selected_scenario_name).
        """
        if not probs_by_scenario:
            raise ScenarioRegistryConfigError("probs_by_scenario must not be empty.")

        thresh = self.prob_threshold if prob_threshold is None else float(prob_threshold)
        weighted_scores: List[Tuple[float, float, ScenarioSpec]] = []
        above_thresh: List[Tuple[float, float, ScenarioSpec]] = []

        for scen_name, prob in probs_by_scenario.items():
            spec = self.get_scenario(scen_name)
            p_k = float(min(1.0, max(0.0, prob)))
            contrib = p_k * spec.weight_w_k
            weighted_scores.append((contrib, spec.weight_w_k, spec))
            if p_k > thresh:
                above_thresh.append((spec.weight_w_k, contrib, spec))

        best_m = max(item[0] for item in weighted_scores)

        if above_thresh:
            # Highest-weighted scenario with p_k > threshold (tie-break: higher p_k*w_k, then name)
            above_thresh.sort(key=lambda t: (t[0], t[1], t[2].name), reverse=True)
            chosen_spec = above_thresh[0][2]
        else:
            # Fallback within validated registry: highest p_k * w_k contributor
            weighted_scores.sort(key=lambda t: (t[0], t[1], t[2].name), reverse=True)
            chosen_spec = weighted_scores[0][2]

        return float(best_m), float(chosen_spec.decay_lambda), chosen_spec.name

    def evaluate_ground_truth(
        self,
        ground_truth_label: str,
        event_type: Optional[str] = None,
    ) -> Tuple[float, float, str]:
        """Map ground-truth label/event using the exact same multi-label registry mapping."""
        probs: Dict[str, float] = {name: 0.0 for name in self.scenarios}
        matched_main = self.get_scenario(ground_truth_label)
        probs[matched_main.name] = 1.0
        if event_type:
            matched_evt = self.get_scenario(event_type)
            probs[matched_evt.name] = 1.0
        return self.compute_multilabel_utility_and_lambda(probs)
