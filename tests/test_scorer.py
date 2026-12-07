"""Unit tests for MobileNet scorer, INT8 quantization, and inference latency."""

import pytest
import numpy as np
from pathlib import Path
from src.scorer import (
    HALOScorerNet,
    HALOScorer,
    train_and_quantize_scorer,
    compute_base_score,
    CLASSES,
)


def test_scorer_quantization_benchmarks(capsys, tmp_path):
    """Verify accuracy, file size (MB), and inference time are printed before/after quantization."""
    results = train_and_quantize_scorer(models_dir=str(tmp_path), epochs=10, seed=42)

    # Check benchmark dictionary structure
    assert "fp32" in results
    assert "int8" in results

    fp32_res = results["fp32"]
    int8_res = results["int8"]

    # Verify metrics exist and are positive
    assert fp32_res["accuracy_percent"] >= 0.0
    assert int8_res["accuracy_percent"] >= 0.0
    assert fp32_res["macro_f1"] > 0.5
    assert int8_res["macro_f1"] > 0.5
    assert len(fp32_res["confusion_matrix"]) == len(CLASSES)
    assert fp32_res["size_mb"] > 0.0
    assert int8_res["size_mb"] > 0.0
    assert fp32_res["inference_time_ms"] > 0.0
    assert int8_res["inference_time_ms"] > 0.0

    # Constraint check: Quantized model size under 5 MB per Project Brief constraints
    assert int8_res["size_mb"] < 5.0

    # Check stdout captured output contains the printed report
    captured = capsys.readouterr()
    assert "Accuracy:" in captured.out
    assert "Size:" in captured.out
    assert "Latency:" in captured.out


def test_shipped_checkpoints_not_collapsed():
    """Verify shipped INT8/FP32 checkpoints produce non-constant class predictions."""
    from src.stream import create_synthetic_patch

    rng = np.random.RandomState(42)
    for use_int8 in (False, True):
        scorer = HALOScorer(use_int8=use_int8)
        preds = [scorer.score_image(create_synthetic_patch(c, rng=rng))[0] for c in CLASSES]
        assert len(set(preds)) > 1, f"Classifier collapsed to constant prediction: {preds}"


def test_halo_scorer_inference():
    """Verify HALOScorer generates valid class predictions and usefulness m."""
    scorer = HALOScorer()
    dummy_pixels = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_pixels[:, :, 0] = 220  # Red hue mimicking fire
    pred_cls, usefulness_m, conf = scorer.score_image(dummy_pixels)

    assert pred_cls in CLASSES
    assert 0.0 <= usefulness_m <= 1.0
    assert 0.0 <= conf <= 1.0


def test_base_score_formula():
    """Verify B_i = q_i * m_i * c_i exact calculation."""
    q = 0.9
    m = 0.8
    c = 0.7
    expected = 0.9 * 0.8 * 0.7  # 0.504
    actual = compute_base_score(q, m, c)
    assert abs(actual - expected) < 1e-5


def test_modality_router_shared_quantized_backbone_and_sar_stub():
    """Verify optical & 13-band multispectral share quantized backbone, SAR raises NotImplementedError, and per-head metrics report."""
    from src.scorer import ModalityRouterScorer

    router = ModalityRouterScorer(use_int8=True)

    # Optical (3-ch RGB)
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    probs_opt = router.route(rgb, modality="optical")
    assert len(probs_opt) == len(CLASSES)
    assert abs(sum(probs_opt.values()) - 1.0) < 1e-4

    # Multispectral (13-band EuroSAT-MS)
    ms = np.full((64, 64, 13), 1500.0, dtype=np.float32)
    probs_ms = router.route(ms, modality="multispectral")
    assert len(probs_ms) == 10
    assert abs(sum(probs_ms.values()) - 1.0) < 1e-4

    # Shared backbone across heads
    assert hasattr(router.model, "backbone")
    assert hasattr(router.model, "optical_head")
    assert hasattr(router.model, "multispectral_head")

    # SAR stub must raise NotImplementedError (never fake SAR data)
    with pytest.raises(NotImplementedError):
        router.route(np.zeros((64, 64, 2), dtype=np.float32), modality="sar")

    # Benchmark per-head size and latency reporting
    bench = router.benchmark_heads()
    assert bench["shared_model_mb"] > 0.0
    assert bench["heads"]["optical"]["median_latency_ms"] > 0.0
    assert bench["heads"]["multispectral"]["median_latency_ms"] > 0.0
    assert bench["heads"]["sar"]["implemented"] is False
