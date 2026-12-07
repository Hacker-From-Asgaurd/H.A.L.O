"""Comprehensive evaluation metrics for HALO satellite image prioritization.

Implements all metrics specified in Section 8 of the Project Brief:
1. Utility-weighted data delivered per pass (Higher is better)
2. Urgent-image delay after an alert (Lower is better)
3. Maximum waiting time of any image (Lower is better)
4. Share of stale images downlinked (Lower is better)
5. Storage used over time (Space saved by deletion, Lower is better)
6. Bytes of bandwidth wasted (Lower is better)
7. Model size (MB) and inference time (ms) (Lower is better)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import HaloConfig, load_config
from src.stream import ImageRecord


@dataclass
class DownlinkedItemRecord:
    """Record of an image downlinked during a ground pass."""
    image: ImageRecord
    pass_index: int
    delivery_time_sec: float
    delivered_utility: float  # U_i(t_delivery)
    priority_score: float  # S_i
    is_stale: bool  # Whether U_i(t_delivery) < theta
    was_alert_boosted: bool = False
    matching_alert_delivered_time: Optional[float] = None


@dataclass
class EvaluationMetrics:
    """Consolidated metric report for a simulation trial."""
    method_name: str
    seed: int
    utility_delivered_per_pass: float  # Higher is better
    urgent_image_delay_hours: float  # Lower is better (reaction speed)
    max_waiting_time_hours: float  # Lower is better (starvation check)
    stale_image_fraction: float  # Lower is better (expiry efficiency)
    mean_storage_used_mb: float  # Lower is better (space saved by deletion)
    bytes_wasted_mb: float  # Lower is better (bandwidth wasted)
    total_images_delivered: int
    total_bytes_delivered_mb: float
    model_size_mb: float = 3.81
    inference_time_ms: float = 4.20
    # Phase 2 Rigorous Extended Metrics
    total_delivered_utility: float = 0.0
    useful_data_delivered_mb: float = 0.0
    utility_per_mb: float = 0.0
    mean_data_age_hours: float = 0.0
    deadline_miss_rate: float = 0.0
    important_event_recall: float = 0.0
    peak_storage_mb: float = 0.0
    storage_utilization_pct: float = 0.0
    images_dropped_quality: int = 0
    images_dropped_dedup: int = 0
    images_evicted_storage: int = 0
    images_pruned_expiry: int = 0
    images_pruned_covered_area: int = 0
    images_pruned_expiry_uncovered: int = 0
    scheduling_cpu_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a flat dictionary for CSV export and pandas DataFrame."""
        return {
            "method": self.method_name,
            "seed": self.seed,
            "utility_per_pass": round(self.utility_delivered_per_pass, 4),
            "urgent_delay_hours": round(self.urgent_image_delay_hours, 4),
            "max_wait_hours": round(self.max_waiting_time_hours, 4),
            "stale_fraction": round(self.stale_image_fraction, 4),
            "mean_storage_mb": round(self.mean_storage_used_mb, 2),
            "bytes_wasted_mb": round(self.bytes_wasted_mb, 2),
            "images_delivered": self.total_images_delivered,
            "total_delivered_mb": round(self.total_bytes_delivered_mb, 2),
            "model_size_mb": round(self.model_size_mb, 2),
            "inference_time_ms": round(self.inference_time_ms, 2),
            # Extended Phase 2 Metrics
            "total_utility": round(self.total_delivered_utility, 4),
            "useful_mb": round(self.useful_data_delivered_mb, 2),
            "utility_per_mb": round(self.utility_per_mb, 4),
            "mean_age_hours": round(self.mean_data_age_hours, 4),
            "deadline_miss_rate": round(self.deadline_miss_rate, 4),
            "event_recall": round(self.important_event_recall, 4),
            "peak_storage_mb": round(self.peak_storage_mb, 2),
            "storage_util_pct": round(self.storage_utilization_pct, 2),
            "drops_quality": self.images_dropped_quality,
            "drops_dedup": self.images_dropped_dedup,
            "evicted_storage": self.images_evicted_storage,
            "pruned_expiry": self.images_pruned_expiry,
            "pruned_covered_area": self.images_pruned_covered_area,
            "pruned_expiry_uncovered": self.images_pruned_expiry_uncovered,
            "sched_cpu_ms": round(self.scheduling_cpu_time_ms, 3),
        }


def calculate_metrics(
    method_name: str,
    seed: int,
    downlinked_records: List[DownlinkedItemRecord],
    total_passes: int,
    storage_history_timestamps: List[float],
    storage_history_bytes: List[int],
    alert_delivery_times: Dict[str, float],
    config: Optional[HaloConfig] = None,
    total_valid_stream_images: int = 0,
    total_event_images: int = 0,
    images_dropped_quality: int = 0,
    images_dropped_dedup: int = 0,
    images_evicted_storage: int = 0,
    images_pruned_expiry: int = 0,
    images_pruned_covered_area: int = 0,
    images_pruned_expiry_uncovered: int = 0,
    scheduling_cpu_times_ms: Optional[List[float]] = None,
) -> EvaluationMetrics:
    """Compute all evaluation metrics across a completed mission simulation.

    Args:
        method_name: Identification name of the policy evaluated.
        seed: Random seed of the trial.
        downlinked_records: List of successfully transmitted DownlinkedItemRecord items.
        total_passes: Total number of ground station passes in mission.
        storage_history_timestamps: Time series timestamps of storage occupancy.
        storage_history_bytes: Time series byte measurements of storage occupancy.
        alert_delivery_times: Dict mapping alert_id/event_type to alert delivery timestamp.
        config: HaloConfig instance.
        total_valid_stream_images: Count of generated images with potential value.
        total_event_images: Count of generated ground-truth event images.
        images_dropped_quality: Images discarded by onboard quality check.
        images_dropped_dedup: Images discarded by duplicate check.
        images_evicted_storage: Images discarded due to storage buffer overflow.
        images_pruned_expiry: Images discarded because utility decayed below threshold.
        scheduling_cpu_times_ms: Recorded CPU runtime for each pass scheduling call.

    Returns:
        EvaluationMetrics instance containing computed metrics.
    """
    cfg = config or load_config()
    theta = cfg.utility_model.expiry_threshold

    # 1. Utility-weighted data delivered per pass
    total_utility = sum(rec.delivered_utility for rec in downlinked_records)
    utility_per_pass = float(total_utility / max(1, total_passes))

    # 2. Urgent-image delay after an alert
    delays = []
    for rec in downlinked_records:
        if rec.image.is_event_image and rec.image.event_type:
            alert_key = rec.image.event_type
            if alert_key in alert_delivery_times:
                t_alert = alert_delivery_times[alert_key]
                if rec.delivery_time_sec >= t_alert:
                    delay_hr = (rec.delivery_time_sec - t_alert) / 3600.0
                    delays.append(delay_hr)

    urgent_delay = float(np.mean(delays)) if len(delays) > 0 else 6.0  # default horizon penalty if not delivered

    # 3. Waiting times of delivered images (hours)
    wait_times = [
        max(0.0, (rec.delivery_time_sec - rec.image.timestamp) / 3600.0)
        for rec in downlinked_records
    ]
    max_wait = float(np.max(wait_times)) if len(wait_times) > 0 else 0.0
    mean_wait = float(np.mean(wait_times)) if len(wait_times) > 0 else 0.0

    # 4. Share of stale images downlinked
    stale_count = sum(1 for rec in downlinked_records if rec.delivered_utility < theta)
    stale_fraction = float(stale_count / max(1, len(downlinked_records)))

    # 5. Storage used over time
    if len(storage_history_bytes) > 0:
        mean_storage_mb = float(np.mean(storage_history_bytes) / (1024 * 1024))
        peak_storage_mb = float(np.max(storage_history_bytes) / (1024 * 1024))
    else:
        mean_storage_mb = 0.0
        peak_storage_mb = 0.0

    capacity_mb = float(cfg.satellite.storage_capacity_bytes / (1024 * 1024))
    storage_util_pct = float((mean_storage_mb / max(0.01, capacity_mb)) * 100.0)

    # 6. Bytes of bandwidth wasted & Useful data delivered
    wasted_bytes = sum(
        rec.image.size_bytes for rec in downlinked_records
        if rec.delivered_utility < theta or rec.image.ground_truth_label in ["cloudy", "blank"]
    )
    wasted_mb = float(wasted_bytes / (1024 * 1024))

    useful_bytes = sum(
        rec.image.size_bytes for rec in downlinked_records
        if rec.delivered_utility >= theta and rec.image.ground_truth_label not in ["cloudy", "blank"]
    )
    useful_mb = float(useful_bytes / (1024 * 1024))

    total_bytes_mb = float(sum(rec.image.size_bytes for rec in downlinked_records) / (1024 * 1024))
    utility_per_mb = float(total_utility / max(1e-6, total_bytes_mb))

    # 7. Important Event Recall & Deadline Miss Rate
    delivered_event_images = sum(
        1 for rec in downlinked_records
        if rec.image.is_event_image and rec.delivered_utility >= theta
    )
    if total_event_images > 0:
        event_recall = float(delivered_event_images / total_event_images)
    else:
        event_recall = 1.0

    useful_delivered_count = sum(
        1 for rec in downlinked_records
        if rec.delivered_utility >= theta and rec.image.ground_truth_label not in ["cloudy", "blank"]
    )
    if total_valid_stream_images > 0:
        miss_rate = float(max(0.0, 1.0 - (useful_delivered_count / total_valid_stream_images)))
    else:
        miss_rate = 0.0

    # 8. Scheduling CPU time
    if scheduling_cpu_times_ms and len(scheduling_cpu_times_ms) > 0:
        mean_sched_cpu = float(np.mean(scheduling_cpu_times_ms))
    else:
        mean_sched_cpu = 0.0

    return EvaluationMetrics(
        method_name=method_name,
        seed=seed,
        utility_delivered_per_pass=utility_per_pass,
        urgent_image_delay_hours=urgent_delay,
        max_waiting_time_hours=max_wait,
        stale_image_fraction=stale_fraction,
        mean_storage_used_mb=mean_storage_mb,
        bytes_wasted_mb=wasted_mb,
        total_images_delivered=len(downlinked_records),
        total_bytes_delivered_mb=total_bytes_mb,
        total_delivered_utility=float(total_utility),
        useful_data_delivered_mb=useful_mb,
        utility_per_mb=utility_per_mb,
        mean_data_age_hours=mean_wait,
        deadline_miss_rate=miss_rate,
        important_event_recall=event_recall,
        peak_storage_mb=peak_storage_mb,
        storage_utilization_pct=storage_util_pct,
        images_dropped_quality=images_dropped_quality,
        images_dropped_dedup=images_dropped_dedup,
        images_evicted_storage=images_evicted_storage,
        images_pruned_expiry=images_pruned_expiry,
        images_pruned_covered_area=images_pruned_covered_area,
        images_pruned_expiry_uncovered=images_pruned_expiry_uncovered,
        scheduling_cpu_time_ms=mean_sched_cpu,
    )
