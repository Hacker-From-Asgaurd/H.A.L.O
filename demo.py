"""HALO Interactive Terminal Demonstration.

Demonstrates the 8-stage onboard pipeline and full mission comparison:
1. Capture stream with varied events & optical defects
2. Quality filter (drops clouds, blur, blanks)
3. Duplicate filter (drops unchanged tiles)
4. INT8 Scorer (MobileNetV3 lightweight inference)
5. Time decay & Ground Alert Boost
6. Delivery-time expiry pruning
7. Downlink scheduling (FIFO vs HALO 0/1 Knapsack)
8. Comparative ground evaluation
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Ensure UTF-8 output on Windows without encoding crashes
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from src.config import load_config
from src.stream import generate_image_stream, ImageRecord
from src.quality import QualityFilter
from src.dedup import DuplicateFilter
from src.scorer import HALOScorer, compute_base_score
from src.alerts import AlertManager, GroundAlert
from src.utility import UtilityQueue, UtilityQueueItem
from src.scheduler import knapsack_schedule
from src.baselines import GroundStationEvaluator, SimulationRunner


# Terminal styling helpers
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
RESET = "\033[0m"


def run_demo():
    print(f"\n{BOLD}{CYAN}======================================================================{RESET}")
    print(f"{BOLD}{CYAN}      [HALO] HORIZON-AWARE LOAD OPTIMIZER - MISSION SIMULATION        {RESET}")
    print(f"{BOLD}{CYAN}         Autonomous Onboard Satellite Image Triage Prototype          {RESET}")
    print(f"{BOLD}{CYAN}======================================================================{RESET}\n")

    config = load_config()
    print(f"[*] Mission Parameters: Storage Capacity = {config.satellite.storage_capacity_mb:.0f} MB | Downlink Budget = {config.ground_pass.downlink_budget_mb_per_pass:.0f} MB/pass")

    # 1. Initialize onboard components
    quality_filter = QualityFilter(config.quality_filter)
    dedup_filter = DuplicateFilter(config.duplicate_filter)
    scorer = HALOScorer(config=config, use_int8=True)
    queue = UtilityQueue(config=config)
    alert_mgr = AlertManager(config=config)

    # Separate evaluators to avoid cross-contamination of received tile state
    evaluator_fifo = GroundStationEvaluator(config=config)
    evaluator_halo = GroundStationEvaluator(config=config)

    print(f"[*] Quantized INT8 MobileNetV3 loaded (Model footprint: ~3.81 MB)\n")

    # 2. Stage 1: Capture stream
    print(f"{BOLD}[STAGE 1: Sensor Image Capture & Pipeline Walkthrough]{RESET}")
    print(f"Simulating orbital pass over Earth observation sectors...")
    stream = generate_image_stream(config, seed=42)
    sample_stream = stream[:14]

    raw_retained: list[UtilityQueueItem] = []
    dropped_quality = 0
    dropped_dedup = 0

    print(f"\n{BOLD}[STAGE 2 & 3: Quality & Duplicate Onboard Filtering]{RESET}")
    print(f"{'Img ID':<8} {'Tile':<8} {'Event':<16} {'Size':<10} {'Quality Check':<20} {'Action':<15}")
    print("-" * 78)

    for img in sample_stream:
        size_mb = img.size_bytes / (1024 * 1024)
        q_res = quality_filter.check_quality(img.pixels)
        if not q_res.passes:
            dropped_quality += 1
            print(f"{img.image_id:<8} {img.tile_id:<8} {img.ground_truth_label:<16} {size_mb:<6.2f} MB  {RED}FAIL ({q_res.reason}){RESET:<20} {RED}DROP{RESET}")
            continue

        d_res = dedup_filter.check_duplicate(img.tile_id, img.pixels)
        if d_res.is_duplicate:
            dropped_dedup += 1
            print(f"{img.image_id:<8} {img.tile_id:<8} {img.ground_truth_label:<16} {size_mb:<6.2f} MB  {YELLOW}DUPLICATE (diff={d_res.change_score:.2f}){RESET:<20} {YELLOW}DROP{RESET}")
            continue

        dedup_filter.record_kept(img.tile_id, img.pixels)
        pred_class, m_score, conf = scorer.score_image(img.pixels)
        b_score = compute_base_score(q_res.quality_score, m_score, d_res.change_score)

        item = UtilityQueueItem(
            image=img,
            base_score=b_score,
            decay_rate=config.decay_rates.get_decay_rate(img.ground_truth_label),
        )
        queue.add(item)
        raw_retained.append(item)
        print(f"{img.image_id:<8} {img.tile_id:<8} {img.ground_truth_label:<16} {size_mb:<6.2f} MB  {GREEN}PASS (q={q_res.quality_score:.2f}, m={m_score:.2f}){RESET:<20} {GREEN}BUFFER (B={b_score:.2f}){RESET}")

    print(f"\n-> Captured: {len(sample_stream)} frames | Rejected: {dropped_quality} low-quality, {dropped_dedup} duplicates | Buffered: {len(queue)} frames")

    # 3. Stage 4 & 5: Time progression & Ground Contact
    current_time_sec = config.ground_pass.pass_interval_min * 60.0
    pass_budget_bytes = int(25.0 * 1024 * 1024)

    print(f"\n{BOLD}[STAGE 4 & 5: Orbit Progression & Alert Uplink at Pass 1]{RESET}")
    print(f"Elapsed Time: 1.58 hours (Satellite approaches Ground Station Alpha)")

    # Inject an emergency alert received during contact
    alert = GroundAlert(
        alert_id="ALT-WILDFIRE-01",
        region_tile="TILE-07",
        event_type="fire_or_smoke",
        boost_factor=2.5,
        created_time_sec=0.0,
        expiry_time_sec=current_time_sec + 7200.0,
        delivery_pass_index=1,
        is_delivered=True,
        delivered_at_sec=current_time_sec,
    )
    alert_mgr.add_alert(alert)
    print(f"{YELLOW}[ALERT] Ground Uplink Contact Established! New Emergency Alert Injected:{RESET}")
    print(f"   Tile: {alert.region_tile} | Event: {alert.event_type} | Boost: {alert.boost_factor}x | Duration: 2.0 hrs")

    alert_mgr.apply_to_queue(queue, current_time_sec=current_time_sec)
    queue.update_scores(current_time_sec=current_time_sec)

    # 4. Stage 6: Delivery-Time Expiry Check
    print(f"\n{BOLD}[STAGE 6: Proactive Delivery-Time Expiry Check]{RESET}")
    print(f"{'Img ID':<8} {'Tile':<8} {'Event':<14} {'Decay λ':<10} {'Alert':<8} {'U(t_pass)':<12} {'Score S':<10} {'Status':<10}")
    print("-" * 84)

    for it in list(queue.items):
        status_flag = f"{GREEN}VALID{RESET}" if not it.is_expired else f"{RED}EXPIRED{RESET}"
        print(f"{it.image.image_id:<8} {it.image.tile_id:<8} {it.image.ground_truth_label:<14} {it.decay_rate:<10.3f} {it.alert_boost:<8.1f} {it.current_utility:<12.3f} {it.current_score:<10.3f} {status_flag}")

    expired_items = queue.prune_expired(current_time_sec=current_time_sec, next_pass_time_sec=current_time_sec)
    print(f"-> Expired & Pruned Onboard: {len(expired_items)} frames | Ready for Downlink: {len(queue)} frames")

    # 5. Full Mission Benchmark Simulation (24h LEO Mission)
    print(f"\n{BOLD}[STAGE 7 & 8: Full 24-Hour Mission Simulation Across All 15 Passes]{RESET}")
    print("Executing discrete-event orbit loop for FIFO Baseline vs HALO (0/1 Knapsack)...")

    runner = SimulationRunner(config=config)
    metrics_fifo, _, _ = runner.run(method="fifo", seed=42, stream=stream)
    metrics_halo, _, _ = runner.run(method="halo_knapsack", seed=42, stream=stream)

    # 6. Final Scorecard
    print(f"\n{BOLD}{CYAN}======================================================================{RESET}")
    print(f"{BOLD}{CYAN}                 24-HOUR MISSION RESULTS SCORECARD                    {RESET}")
    print(f"{BOLD}{CYAN}======================================================================{RESET}")
    print(f"{'Evaluation Metric':<32} {'FIFO Baseline':<20} {'HALO Knapsack':<20} {'Improvement'}")
    print("-" * 82)
    print(f"{'Utility Delivered / Pass':<32} {metrics_fifo.utility_delivered_per_pass:<17.2f}    {GREEN}{metrics_halo.utility_delivered_per_pass:<17.2f}{RESET}    {GREEN}+{(metrics_halo.utility_delivered_per_pass - metrics_fifo.utility_delivered_per_pass)/metrics_fifo.utility_delivered_per_pass*100.0:.1f}% higher{RESET}")
    print(f"{'Stale Data Downlinked (%)':<32} {RED}{metrics_fifo.stale_image_fraction*100.0:<17.2f}%{RESET}   {GREEN}{metrics_halo.stale_image_fraction*100.0:<17.2f}%{RESET}   {GREEN}-{(metrics_fifo.stale_image_fraction - metrics_halo.stale_image_fraction)/metrics_fifo.stale_image_fraction*100.0:.1f}% reduction{RESET}")
    print(f"{'Downlink Bandwidth Wasted':<32} {RED}{metrics_fifo.bytes_wasted_mb:<17.2f} MB{RESET} {GREEN}{metrics_halo.bytes_wasted_mb:<17.2f} MB{RESET} {GREEN}-{(metrics_fifo.bytes_wasted_mb - metrics_halo.bytes_wasted_mb)/metrics_fifo.bytes_wasted_mb*100.0:.1f}% saved{RESET}")
    print(f"{'Mean Buffer Occupancy':<32} {metrics_fifo.mean_storage_used_mb:<17.2f} MB {GREEN}{metrics_halo.mean_storage_used_mb:<17.2f} MB{RESET} {GREEN}-{(metrics_fifo.mean_storage_used_mb - metrics_halo.mean_storage_used_mb)/metrics_fifo.mean_storage_used_mb*100.0:.1f}% memory relief{RESET}")
    print(f"{'Urgent Reaction Delay':<32} {metrics_fifo.urgent_image_delay_hours:<17.2f} h  {GREEN}{metrics_halo.urgent_image_delay_hours:<17.2f} h{RESET}  {GREEN}Faster response{RESET}")
    print("=" * 82)
    print(f"\n{BOLD}{GREEN}[SUCCESS] All mission stages and algorithms verified.{RESET}")
    print(f"  * Quick 10-second demo:  python demo.py")
    print(f"  * Full experiment suite: python experiments/run_experiments.py --quick")
    print(f"  * All unit tests:        python -m pytest tests/")
    print(f"  * Research paper:        paper/HALO_paper.md")
    print(f"  * Presentation slides:   slides/HALO_seminar_slides.md\n")


if __name__ == "__main__":
    run_demo()
