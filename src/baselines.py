"""Simulation runners for baseline policies, ablations, and full HALO method.

Implements all methods compared in Section 6 & 9:
- FIFO
- Random
- Classifier-only priority
- Priority plus alerts plus aging, without expiry
- HALO (Greedy)
- HALO (Knapsack)
- Ablation configurations (no alerts, no aging, no expiry, no duplicate filter)
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.alerts import AlertManager, GroundAlert
from src.config import HaloConfig, load_config
from src.dedup import DuplicateFilter
from src.metrics import DownlinkedItemRecord, EvaluationMetrics, calculate_metrics
from src.contact_model import ContactModel
from src.quality import QualityFilter
from src.ra_halo import RAHALOScheduler
from src.scenarios_registry import ScenarioRegistry
from src.scheduler import greedy_schedule, knapsack_schedule
from src.scorer import HALOScorer, compute_base_score
from src.simulator import GroundPass, build_ground_pass_schedule, get_next_pass_start_time
from src.storage import StorageManager
from src.stream import ImageRecord, generate_image_stream
from src.utility import UtilityModel, UtilityQueue, UtilityQueueItem


class GroundStationEvaluator:
    """Evaluates the true ground utility delivered by any satellite transmission policy.

    Guarantees objective, symmetric evaluation across all tested methods:
    U_delivered = q_ground * m_ground * c_ground * A_ground * e^(-lambda * age)
    """

    def __init__(self, config: HaloConfig, scenario_registry: Optional[ScenarioRegistry] = None):
        self.config = config
        self.scenario_registry = scenario_registry or ScenarioRegistry.from_config(config)
        self.quality_filter = QualityFilter(config.quality_filter)
        self.last_received_pixels: Dict[str, np.ndarray] = {}

    def evaluate_delivery(
        self,
        img: ImageRecord,
        delivery_time_sec: float,
        active_alerts: List[GroundAlert],
    ) -> Tuple[float, bool]:
        """Compute objective useful information delivered to the ground station."""
        import cv2

        # 1. Image Quality factor
        q_res = self.quality_filter.check_quality(img.pixels)
        if q_res.passes:
            quality_q = q_res.quality_score
        else:
            quality_q = 0.02 if q_res.reason == "blank_image" else 0.05

        # 2. Scene usefulness & 5. Decay factor via unified multi-label ScenarioRegistry mapping
        gt_m, decay_rate, _ = self.scenario_registry.evaluate_ground_truth(
            img.ground_truth_label, img.event_type
        )
        usefulness_m = gt_m

        # 3. Novelty / Change versus what ground already received for this tile
        tile = img.tile_id
        if tile not in self.last_received_pixels:
            change_c = 1.0
            self.last_received_pixels[tile] = img.pixels.copy()
        else:
            prev_pixels = self.last_received_pixels[tile]
            gray_curr = cv2.cvtColor(img.pixels, cv2.COLOR_RGB2GRAY)
            gray_prev = cv2.cvtColor(prev_pixels, cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(gray_curr, gray_prev)
            mae = float(np.mean(diff)) / 255.0
            raw_change = float(np.clip(mae * 4.0, 0.0, 1.0))
            if raw_change < self.config.duplicate_filter.min_change_threshold:
                # Ground already has this scene: duplicates bring near-zero new information
                change_c = max(0.02, raw_change * 0.2)
            else:
                change_c = float(np.clip(0.40 + 0.60 * raw_change, 0.40, 1.0))
                self.last_received_pixels[tile] = img.pixels.copy()

        # 4. Alert boost at delivery time
        alert_boost = 1.0
        for alert in active_alerts:
            if alert.region_tile == tile and alert.event_type in img.ground_truth_label:
                alert_boost = alert.boost_factor
                break

        # 5. Exponential decay factor using registry lambda
        age_hr = max(0.0, (delivery_time_sec - img.timestamp) / 3600.0)
        decay_factor = float(np.exp(-decay_rate * age_hr))

        u_delivered = float(quality_q * usefulness_m * change_c * alert_boost * decay_factor)
        is_stale = (u_delivered < self.config.utility_model.expiry_threshold)
        return u_delivered, is_stale


class SimulationRunner:
    """Executes mission simulations for any designated policy or ablation."""

    def __init__(self, config: Optional[HaloConfig] = None, scenario_registry: Optional[ScenarioRegistry] = None):
        """Initialize runner with config, validated scenario registry, and onboard pipeline components.

        Args:
            config: HaloConfig instance.
            scenario_registry: Optional validated ScenarioRegistry. If None, loaded from config
                (raising ScenarioRegistryConfigError if any half_life_hours is null/missing).
        """
        self.config = config or load_config()
        self.scenario_registry = scenario_registry or ScenarioRegistry.from_config(self.config)
        self.quality_filter = QualityFilter(self.config.quality_filter)
        self.duplicate_filter = DuplicateFilter(self.config.duplicate_filter)
        self.scorer = HALOScorer(self.config)
        self.utility_model = UtilityModel(self.config)
        self.contact_model = ContactModel(self.config)
        self.ra_halo_scheduler = RAHALOScheduler(self.config, self.contact_model)

    def run(
        self,
        method: str,
        seed: int = 42,
        stream: Optional[List[ImageRecord]] = None,
        scheduler_only_identical_pipeline: bool = False,
        covered_area_score_only: bool = False,
    ) -> Tuple[EvaluationMetrics, List[DownlinkedItemRecord], List[Tuple[float, int]]]:
        """Execute simulation run for the specified method.

        Args:
            method: Name of method.
            seed: Seed for reproducibility.
            stream: Pre-generated stream or None.
            scheduler_only_identical_pipeline: If True, forces identical upstream
                quality, dedup, alerts, covered-area, and expiry filters across
                all evaluated methods so only the Stage 7 scheduler differs.
            covered_area_score_only: If True, applies the covered-area penalty to
                scheduling score S_i only, leaving expiry evaluation U_i(t_next) un-clamped.

        Returns:
            Tuple of (EvaluationMetrics, downlinked_records, storage_timeseries).
        """
        rng = np.random.RandomState(seed)
        random.seed(seed)

        if stream is None:
            stream = generate_image_stream(self.config, seed=seed)

        # Reset onboard state and ground station evaluator
        self.duplicate_filter.reset()
        ground_evaluator = GroundStationEvaluator(self.config, scenario_registry=self.scenario_registry)
        alert_mgr = AlertManager(self.config)
        storage_mgr = StorageManager(self.config)
        queue = UtilityQueue(self.config)
        self.contact_model = ContactModel(self.config, seed=seed)
        self.ra_halo_scheduler = RAHALOScheduler(self.config, self.contact_model)

        passes = build_ground_pass_schedule(self.config)

        # Ablation and behavior toggles
        is_fifo = (method == "fifo")
        is_random = (method == "random")
        is_classifier_only = (method == "classifier_only")
        is_freshness_only = (method == "freshness_only")
        is_utility_only = (method == "utility_only")
        is_edf = (method == "edf")
        is_ra_halo = (method in [
            "ra_halo",
            "ra_halo_greedy",
            "ra_halo_knapsack",
            "ra_halo_no_risk_eviction",
            "ra_halo_deterministic_prior",
        ])
        use_knapsack = (method in ["halo_knapsack", "ra_halo_knapsack"])

        is_ablation_no_alerts = (method == "ablation_no_alerts")
        is_ablation_no_aging = (method == "ablation_no_aging")
        is_ablation_no_expiry = (method in ["ablation_no_expiry", "priority_aging_no_expiry"])
        is_ablation_no_dedup = (method == "ablation_no_dedup")
        is_ablation_no_quality = (method == "ablation_no_quality")
        is_ablation_no_decay = (method == "ablation_no_decay")

        if scheduler_only_identical_pipeline:
            enable_quality = True
            enable_dedup = True
            enable_alerts = True
            enable_expiry = True
            enable_decay = True
            enable_aging = not (is_fifo or is_random or is_classifier_only or is_freshness_only or is_utility_only or is_edf or is_ablation_no_aging)
        else:
            enable_quality = not (is_fifo or is_random or is_ablation_no_quality)
            enable_dedup = not (is_fifo or is_random or is_ablation_no_dedup)
            enable_alerts = not (is_fifo or is_random or is_classifier_only or is_freshness_only or is_ablation_no_alerts)
            enable_aging = not (is_fifo or is_random or is_classifier_only or is_freshness_only or is_utility_only or is_edf or is_ablation_no_aging)
            enable_expiry = not (is_fifo or is_random or is_classifier_only or is_utility_only or is_ablation_no_expiry)
            enable_decay = not (is_utility_only or is_ablation_no_decay)

        # Storage and metric trackers
        downlinked_records: List[DownlinkedItemRecord] = []
        storage_ts: List[float] = []
        storage_bytes: List[int] = []
        alert_delivery_times: Dict[str, float] = {}

        # Drop and diagnostic accounting
        drops_quality = 0
        drops_dedup = 0
        evicted_storage = 0
        pruned_expiry = 0
        pruned_covered_area = 0
        pruned_expiry_uncovered = 0
        sched_cpu_times: List[float] = []

        total_valid_stream_images = sum(
            1 for img in stream if img.ground_truth_label not in ["cloudy", "blank"]
        )
        total_event_images = sum(1 for img in stream if img.is_event_image)

        # Build chronological discrete-event timeline
        events: List[Tuple[float, str, Any]] = []
        for img in stream:
            events.append((img.timestamp, "capture", img))
        for p in passes:
            events.append((p.start_time, "pass_start", p))

        events.sort(key=lambda x: x[0])

        for event_time, event_type, event_obj in events:
            # 1. Update utility decay and aging for waiting images up to event_time
            if not is_fifo and not is_random and not is_classifier_only:
                queue.update_scores(event_time)
                if not enable_aging:
                    for it in queue.items:
                        it.current_score = it.current_utility
                if not enable_decay:
                    for it in queue.items:
                        it.current_utility = it.base_score * it.alert_boost
                        it.current_score = it.current_utility
            elif is_classifier_only:
                for it in queue.items:
                    it.current_score = it.base_score
                    it.current_utility = it.base_score

            storage_ts.append(event_time)
            storage_bytes.append(queue.total_bytes)

            # -------------------------------------------------------------
            # Capture Event: Ingest image through onboard pipeline
            # -------------------------------------------------------------
            if event_type == "capture":
                img_record: ImageRecord = event_obj

                # FIFO and Random buffer raw incoming frames up to storage capacity
                if is_fifo or is_random:
                    gt_m, gt_lambda, _ = self.scenario_registry.evaluate_ground_truth(
                        img_record.ground_truth_label, img_record.event_type
                    )
                    queue_item = UtilityQueueItem(
                        image=img_record,
                        base_score=gt_m,
                        decay_rate=gt_lambda,
                    )
                    queue_item.current_score = 1.0
                    queue_item.current_utility = queue_item.base_score
                    if queue.total_bytes + img_record.size_bytes <= storage_mgr.capacity_bytes:
                        queue.add(queue_item)
                    else:
                        evicted_storage += 1
                    continue

                # Stage 2: Quality filter
                q_res = self.quality_filter.check_quality(img_record.pixels)
                if enable_quality and not q_res.passes:
                    drops_quality += 1
                    continue  # Dropped bad image (cloud/blur/blank)

                # Stage 3: Duplicate check
                if enable_dedup:
                    dup_res = self.duplicate_filter.check_duplicate(img_record.tile_id, img_record.pixels)
                    if dup_res.is_duplicate:
                        drops_dedup += 1
                        continue  # Dropped near-duplicate
                    change_c = dup_res.change_score
                    self.duplicate_filter.record_kept(img_record.tile_id, img_record.pixels)
                else:
                    change_c = 1.0

                # Stage 4: Onboard Scorer (INT8 MobileNet with stream memoization & multi-label registry)
                if "scorer_probs" in img_record.metadata:
                    probs_by_cls = img_record.metadata["scorer_probs"]
                else:
                    probs_by_cls = self.scorer.score_class_probabilities(img_record.pixels)
                    img_record.metadata["scorer_probs"] = probs_by_cls

                usefulness_m, registry_lambda, _ = self.scenario_registry.compute_multilabel_utility_and_lambda(
                    probs_by_cls
                )
                base_b = compute_base_score(q_res.quality_score, usefulness_m, change_c)
                decay_rate = 0.0 if not enable_decay else registry_lambda

                queue_item = UtilityQueueItem(
                    image=img_record,
                    base_score=base_b,
                    decay_rate=decay_rate,
                )
                queue_item.current_utility = base_b
                queue_item.current_score = base_b

                # Enforce storage limits via StorageManager or RA-HALO risk-aware eviction
                if is_ra_halo and method != "ra_halo_no_risk_eviction":
                    t_next_evict = get_next_pass_start_time(event_time, passes)
                    evicted = self.ra_halo_scheduler.risk_aware_evict(
                        queue=queue,
                        required_headroom_bytes=queue_item.size_bytes,
                        current_time_sec=event_time,
                        next_pass_time_sec=t_next_evict,
                    )
                else:
                    evicted = storage_mgr.enforce_storage_limit(queue, incoming_item=queue_item)

                evicted_storage += len(evicted)
                if queue_item not in evicted:
                    queue.add(queue_item)

            # -------------------------------------------------------------
            # Ground Pass Event: Downlink window opens
            # -------------------------------------------------------------
            elif event_type == "pass_start":
                ground_pass: GroundPass = event_obj

                # Uplink alert messages delivered during this pass
                new_alerts = alert_mgr.on_pass_occurred(ground_pass.pass_index, event_time)
                for a in new_alerts:
                    alert_delivery_times[a.event_type] = event_time

                # Apply active alert boosts & covered area rule
                alert_mgr.apply_to_queue(
                    queue,
                    event_time,
                    enable_alerts=enable_alerts,
                    score_only_covered_area=covered_area_score_only,
                )
                if not is_fifo and not is_random:
                    queue.update_scores(event_time)
                    if not enable_aging:
                        for it in queue.items:
                            it.current_score = it.current_utility
                    if not enable_decay:
                        for it in queue.items:
                            it.current_utility = it.base_score * it.alert_boost
                            it.current_score = it.current_utility

                # Stage 6a: Prune images that are ALREADY stale at current pass start
                if enable_expiry:
                    pruned_now = queue.prune_expired(event_time, next_pass_time_sec=event_time, enable_expiry=True)
                    pruned_expiry += len(pruned_now)
                    pruned_covered_area += sum(1 for it in pruned_now if it.is_covered)
                    pruned_expiry_uncovered += sum(1 for it in pruned_now if not it.is_covered)

                # Stage 7: Scheduler selection
                if self.contact_model.cm_cfg.mode == "stochastic":
                    opp = self.contact_model.sample_pass_execution(ground_pass.pass_index)
                    budget_d = opp.actual_budget_bytes
                else:
                    budget_d = ground_pass.budget_bytes

                t_sched_start = time.perf_counter()

                if is_fifo:
                    candidates = sorted(queue.items, key=lambda it: it.image.timestamp)
                    selected_items: List[UtilityQueueItem] = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_random:
                    candidates = list(queue.items)
                    rng.shuffle(candidates)
                    selected_items = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_classifier_only:
                    candidates = sorted(queue.items, key=lambda it: it.base_score, reverse=True)
                    selected_items = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_freshness_only:
                    candidates = sorted(queue.items, key=lambda it: it.image.timestamp, reverse=True)
                    selected_items = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_utility_only:
                    candidates = sorted(
                        queue.items,
                        key=lambda it: (it.base_score * it.alert_boost) / max(1, it.size_bytes),
                        reverse=True,
                    )
                    selected_items = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_edf:
                    theta = self.config.utility_model.expiry_threshold

                    def get_deadline(it: UtilityQueueItem) -> float:
                        eff_b = it.base_score * it.alert_boost
                        if it.decay_rate > 0 and eff_b > theta:
                            return it.image.timestamp + (float(np.log(eff_b / theta)) / it.decay_rate) * 3600.0
                        return it.image.timestamp

                    valid_candidates = [it for it in queue.items if it.current_utility >= theta]
                    candidates = sorted(valid_candidates, key=get_deadline)
                    selected_items = []
                    curr_b = 0
                    for it in candidates:
                        if curr_b + it.size_bytes <= budget_d:
                            selected_items.append(it)
                            curr_b += it.size_bytes
                elif is_ra_halo:
                    t_next = get_next_pass_start_time(event_time + 60.0, passes)
                    if method == "ra_halo_deterministic_prior":
                        p_curr = 1.0
                        p_next = 1.0 if t_next is not None else 0.0
                    else:
                        opp_curr = self.contact_model.get_opportunity(ground_pass.pass_index)
                        p_curr = (opp_curr.link_availability_prob * opp_curr.tx_completion_prob) if opp_curr else 1.0
                        opp_next = self.contact_model.get_opportunity(ground_pass.pass_index + 1)
                        p_next = (opp_next.link_availability_prob * opp_next.tx_completion_prob) if (opp_next and t_next is not None) else 0.0

                    selected_items, _, _ = self.ra_halo_scheduler.schedule(
                        items=queue.items,
                        downlink_budget_bytes=budget_d,
                        current_time_sec=event_time,
                        next_pass_time_sec=t_next,
                        current_pass_prob=p_curr,
                        next_pass_prob=p_next,
                        use_knapsack=use_knapsack,
                    )
                elif use_knapsack:
                    selected_items, _, _ = knapsack_schedule(
                        queue.items,
                        budget_d,
                        discretization_kb=self.config.scheduler.knapsack_discretization_kb,
                    )
                else:
                    selected_items, _, _ = greedy_schedule(queue.items, budget_d)

                t_sched_end = time.perf_counter()
                sched_cpu_times.append((t_sched_end - t_sched_start) * 1000.0)

                # Downlink selected items and acknowledge
                active_ground_alerts = alert_mgr.get_active_alerts(event_time)
                for it in selected_items:
                    ground_pass.bytes_downlinked += it.size_bytes
                    ground_pass.images_downlinked.append(it.image)
                    storage_mgr.record_downlinked(it.image.image_id)
                    queue.remove(it)

                    # Compute objective delivered utility on ground
                    u_delivered, is_stale = ground_evaluator.evaluate_delivery(
                        img=it.image,
                        delivery_time_sec=event_time,
                        active_alerts=active_ground_alerts,
                    )

                    downlinked_records.append(
                        DownlinkedItemRecord(
                            image=it.image,
                            pass_index=ground_pass.pass_index,
                            delivery_time_sec=event_time,
                            delivered_utility=u_delivered,
                            priority_score=it.current_score,
                            is_stale=is_stale,
                            was_alert_boosted=(it.alert_boost > 1.0),
                        )
                    )

                # Stage 6b: Prune remaining unselected items that will not survive until next pass
                t_next = get_next_pass_start_time(event_time + 60.0, passes)
                if enable_expiry:
                    pruned_later = queue.prune_expired(event_time, t_next, enable_expiry=True)
                    pruned_expiry += len(pruned_later)
                    pruned_covered_area += sum(1 for it in pruned_later if it.is_covered)
                    pruned_expiry_uncovered += sum(1 for it in pruned_later if not it.is_covered)

            storage_ts.append(event_time)
            storage_bytes.append(queue.total_bytes)

        # Compute all evaluation metrics for this run
        metrics = calculate_metrics(
            method_name=method,
            seed=seed,
            downlinked_records=downlinked_records,
            total_passes=len(passes),
            storage_history_timestamps=storage_ts,
            storage_history_bytes=storage_bytes,
            alert_delivery_times=alert_delivery_times,
            config=self.config,
            total_valid_stream_images=total_valid_stream_images,
            total_event_images=total_event_images,
            images_dropped_quality=drops_quality,
            images_dropped_dedup=drops_dedup,
            images_evicted_storage=evicted_storage,
            images_pruned_expiry=pruned_expiry,
            images_pruned_covered_area=pruned_covered_area,
            images_pruned_expiry_uncovered=pruned_expiry_uncovered,
            scheduling_cpu_times_ms=sched_cpu_times,
        )

        storage_history = list(zip(storage_ts, storage_bytes))
        return metrics, downlinked_records, storage_history
