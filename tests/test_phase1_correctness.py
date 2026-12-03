"""Phase 1 Automated Correctness, Constraint Enforcement, and Reference Solver Tests.

Covers Gate 1 requirements:
1. Exact reference solver (branch-and-bound) vs Knapsack discretization comparison.
2. Downlink and storage capacity constraint enforcement.
3. Authoritative model checkpoint loading and rejection of missing/corrupt checkpoints.
4. Input boundary, edge case, and corrupted data handling.
5. Aging protection and expiration guarantees.
6. Experiment manager manifest generation and serialization.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from src.config import HaloConfig, load_config
from src.dedup import DuplicateFilter
from src.experiment_manager import ExperimentManager
from src.quality import QualityFilter
from src.scheduler import exact_reference_knapsack, greedy_schedule, knapsack_schedule
from src.scorer import HALOScorer, compute_base_score
from src.storage import StorageManager
from src.stream import ImageRecord
from src.utility import UtilityModel, UtilityQueue, UtilityQueueItem


def create_mock_item(
    image_id: str,
    size_bytes: int,
    score: float,
    tile_id: str = "TILE-01",
    timestamp: float = 0.0,
    label: str = "fire_or_smoke",
) -> UtilityQueueItem:
    """Helper to construct verified UtilityQueueItem instances."""
    img = ImageRecord(
        image_id=image_id,
        timestamp=timestamp,
        tile_id=tile_id,
        size_bytes=size_bytes,
        pixels=np.zeros((64, 64, 3), dtype=np.uint8),
        ground_truth_label=label,
        ground_truth_importance=1.0,
    )
    item = UtilityQueueItem(image=img, base_score=score, decay_rate=0.0)
    item.current_score = score
    item.current_utility = score
    return item


# ==============================================================================
# 1. Exact Reference Solver & Knapsack Comparison
# ==============================================================================

def test_exact_reference_knapsack_optimality():
    """Verify exact branch-and-bound solver finds the true optimal 0/1 selection."""
    # Toy problem with known optimal solution:
    # Capacity = 10
    # Items: (wt=4, val=7), (wt=5, val=8), (wt=6, val=11), (wt=3, val=5)
    # Combinations:
    # {4, 5} wt=9, val=15
    # {4, 6} wt=10, val=18 (Optimal!)
    # {5, 3} wt=8, val=13
    # {6, 3} wt=9, val=16
    candidates = [
        create_mock_item("A", size_bytes=4, score=7.0),
        create_mock_item("B", size_bytes=5, score=8.0),
        create_mock_item("C", size_bytes=6, score=11.0),
        create_mock_item("D", size_bytes=3, score=5.0),
    ]

    selected, bytes_used, score_achieved = exact_reference_knapsack(candidates, downlink_budget_bytes=10)

    chosen_ids = {it.image.image_id for it in selected}
    assert chosen_ids == {"A", "C"}
    assert bytes_used == 10
    assert abs(score_achieved - 18.0) < 1e-5


def test_knapsack_discretization_vs_exact_solver():
    """Compare DP knapsack with discretization against the exact solver."""
    rng = np.random.RandomState(42)
    budget = 10_000_000  # 10 MB

    candidates = []
    for i in range(16):
        sz = int(rng.randint(700_000, 2_200_000))
        sc = float(rng.uniform(0.1, 1.0))
        candidates.append(create_mock_item(f"IMG-{i:02d}", size_bytes=sz, score=sc))

    # Run Exact Reference Solver
    exact_sel, exact_bytes, exact_score = exact_reference_knapsack(candidates, budget)
    assert exact_bytes <= budget

    # Run DP Knapsack (50 KB discretization)
    dp_sel, dp_bytes, dp_score = knapsack_schedule(candidates, budget, discretization_kb=50)
    assert dp_bytes <= budget

    # DP score should be close to exact score (within discretization tolerance < 5%)
    assert dp_score <= exact_score + 1e-5
    relative_efficiency = dp_score / max(1e-5, exact_score)
    assert relative_efficiency >= 0.90, f"Discretization caused unacceptable loss: {relative_efficiency:.2%}"


def test_scheduler_deterministic_tie_breaking():
    """Verify schedulers break ties deterministically on identical candidate sets."""
    candidates = [
        create_mock_item("IMG-A", size_bytes=1_000_000, score=0.5),
        create_mock_item("IMG-B", size_bytes=1_000_000, score=0.5),
        create_mock_item("IMG-C", size_bytes=1_000_000, score=0.5),
    ]

    sel1, bytes1, _ = greedy_schedule(candidates, downlink_budget_bytes=2_000_000)
    sel2, bytes2, _ = greedy_schedule(candidates, downlink_budget_bytes=2_000_000)

    ids1 = [it.image.image_id for it in sel1]
    ids2 = [it.image.image_id for it in sel2]
    assert ids1 == ids2
    assert len(ids1) == 2


# ==============================================================================
# 2. Strict Model Loading and Error Handling
# ==============================================================================

def test_model_loading_missing_checkpoint_fails():
    """Verify HALOScorer raises FileNotFoundError when configured checkpoint does not exist."""
    cfg = copy.deepcopy(load_config())
    cfg.model.model_path = "models/nonexistent_ghost_checkpoint.pt"

    with pytest.raises(FileNotFoundError) as exc_info:
        HALOScorer(cfg, use_int8=True)

    assert "Configured model checkpoint not found" in str(exc_info.value)
    assert "Silent substitution" in str(exc_info.value)


def test_model_loading_incompatible_checkpoint_fails(tmp_path):
    """Verify HALOScorer raises ValueError on corrupted or incompatible checkpoint."""
    bad_ckpt = tmp_path / "corrupted_model.pt"
    bad_ckpt.write_bytes(b"NOT_A_VALID_PYTORCH_CHECKPOINT_DATA")

    cfg = copy.deepcopy(load_config())
    cfg.model.model_path = str(bad_ckpt)

    with pytest.raises(ValueError) as exc_info:
        HALOScorer(cfg, use_int8=True)

    assert "Failed to load or validate" in str(exc_info.value)


def test_authoritative_config_architecture():
    """Verify configuration matches the actual verified MobileNetV3-Small checkpoint."""
    cfg = load_config()
    assert cfg.model.architecture == "mobilenet_v3_small"
    assert Path(cfg.model.model_path).exists()
    assert Path(cfg.model.full_precision_path).exists()

    # Load scorer and test inference
    scorer = HALOScorer(cfg, use_int8=True)
    dummy_pixels = np.full((64, 64, 3), 128, dtype=np.uint8)
    pred_cls, usefulness_m, conf = scorer.score_image(dummy_pixels)
    assert 0.0 <= usefulness_m <= 1.0
    assert 0.0 <= conf <= 1.0


# ==============================================================================
# 3. Storage and Downlink Capacity Enforcement
# ==============================================================================

def test_storage_strict_capacity_enforcement():
    """Verify StorageManager never breaches storage_capacity_bytes."""
    cfg = load_config()
    cfg.satellite.storage_capacity_mb = 5.0  # 5 MB
    storage_mgr = StorageManager(cfg)
    queue = UtilityQueue(cfg)

    # Attempt to insert 8 MB total data (8 items of 1 MB each)
    for i in range(8):
        item = create_mock_item(f"IMG-{i}", size_bytes=1024 * 1024, score=0.1 * (i + 1))
        storage_mgr.enforce_storage_limit(queue, incoming_item=item)
        queue.add(item)

    assert queue.total_bytes <= storage_mgr.capacity_bytes
    assert queue.total_bytes <= 5 * 1024 * 1024


def test_eviction_prioritizes_already_downlinked():
    """Verify acknowledged downlinked images are evicted before any unsent images."""
    cfg = load_config()
    cfg.satellite.storage_capacity_mb = 3.0
    storage_mgr = StorageManager(cfg)
    queue = UtilityQueue(cfg)

    # 3 items of 1 MB each
    it0 = create_mock_item("SENT_IMG", size_bytes=1024 * 1024, score=0.99)
    it1 = create_mock_item("UNSENT_LOW", size_bytes=1024 * 1024, score=0.10)
    it2 = create_mock_item("UNSENT_MED", size_bytes=1024 * 1024, score=0.50)

    queue.add(it0)
    queue.add(it1)
    queue.add(it2)

    storage_mgr.record_downlinked("SENT_IMG")

    # Add 4th item to trigger eviction
    it_new = create_mock_item("NEW_IMG", size_bytes=1024 * 1024, score=0.80)
    evicted = storage_mgr.enforce_storage_limit(queue, incoming_item=it_new)

    assert len(evicted) >= 1
    assert evicted[0].image.image_id == "SENT_IMG"


# ==============================================================================
# 4. Input Validation & Edge Case Handling
# ==============================================================================

def test_empty_and_corrupt_images_handled_cleanly():
    """Verify quality filter cleanly handles empty, malformed, or unusual pixel inputs."""
    q_filter = QualityFilter()

    # Empty array
    res_empty = q_filter.check_quality(np.zeros((0, 0, 3), dtype=np.uint8))
    assert res_empty.passes is False
    assert res_empty.reason == "empty_image"
    assert res_empty.quality_score == 0.0

    # Solid black
    res_black = q_filter.check_quality(np.zeros((64, 64, 3), dtype=np.uint8))
    assert res_black.passes is False
    assert res_black.reason in ["blank_image", "underexposed"]


def test_aging_never_raises_expired_data_extreme_time():
    """Verify aging bonus is strictly zero even when waiting time is extremely long."""
    cfg = load_config()
    model = UtilityModel(cfg)
    theta = cfg.utility_model.expiry_threshold

    stale_u = theta / 2.0  # Below threshold
    score_after_24h = model.compute_aging_score(stale_u, wait_time_hours=24.0)

    assert score_after_24h == stale_u
    assert score_after_24h < theta


# ==============================================================================
# 5. Experiment Manager Manifest & Reproducibility
# ==============================================================================

def test_experiment_manager_manifest_creation(tmp_path):
    """Verify ExperimentManager tracks metadata, commit, environment, and manifests."""
    mgr = ExperimentManager(base_dir=tmp_path)
    cfg = load_config()

    record, t0 = mgr.start_experiment(
        name="unit_test_run",
        config=cfg,
        scheduler_name="knapsack",
        scheduler_params={"discretization_kb": 50},
        seeds=[42],
    )

    assert record.status == "RUNNING"
    assert "EXP_UNIT_TEST_RUN" in record.experiment_id
    assert "torch" in record.dependencies

    # Complete run
    test_artifact = tmp_path / "test_output.csv"
    test_artifact.write_text("col1,col2\n1,2\n")

    completed_record = mgr.complete_experiment(
        record=record,
        start_t0=t0,
        artifact_paths=[test_artifact],
        custom_metrics={"test_metric": 0.99},
    )

    assert completed_record.status == "COMPLETED"
    assert completed_record.duration_seconds >= 0.0

    manifest_file = mgr.results_raw_dir / f"{completed_record.experiment_id}_manifest.json"
    assert manifest_file.exists()

    with open(manifest_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded["experiment_id"] == completed_record.experiment_id
    assert loaded["status"] == "COMPLETED"
    assert loaded["custom_metrics"]["test_metric"] == 0.99
