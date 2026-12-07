"""Unit tests for EuroSAT RGB and 13-band MS dataset loaders (without fabricating real downloads)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from PIL import Image

from src.dataset_eurosat import EUROSAT_CLASSES, EuroSATDatasetManager


def test_real_eurosat_rgb_and_ms_loaders_and_missing_error(tmp_path):
    """Verify RGB and 13-band MS directory loaders work and missing data raises FileNotFoundError."""
    # 1. Missing real data must raise when require_real=True or load_real_dataset is called
    empty_mgr = EuroSATDatasetManager(data_root=tmp_path / "missing")
    assert empty_mgr.is_dataset_available("rgb") is False
    assert empty_mgr.is_dataset_available("multispectral") is False
    with pytest.raises(FileNotFoundError, match="Data not available"):
        empty_mgr.load_dataset_or_mock(require_real=True)
    with pytest.raises(FileNotFoundError, match="Data not available"):
        empty_mgr.load_real_dataset(modality="multispectral")

    # 2. Populate minimal synthetic directory structure in tmp_path purely to verify I/O parsing
    rgb_root = tmp_path / "rgb"
    ms_root = tmp_path / "ms"
    for cls_name in EUROSAT_CLASSES:
        (rgb_root / cls_name).mkdir(parents=True)
        (ms_root / cls_name).mkdir(parents=True)
        Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(rgb_root / cls_name / "sample.png")
        tifffile.imwrite(
            ms_root / cls_name / "sample.tif",
            np.full((64, 64, 13), 2500, dtype=np.uint16),
        )

    mgr = EuroSATDatasetManager(data_root=rgb_root, ms_root=ms_root)
    assert mgr.is_dataset_available("rgb") is True
    assert mgr.is_dataset_available("multispectral") is True

    rgb_train = mgr.load_real_dataset(modality="rgb", split="train", seed=42)
    rgb_test = mgr.load_real_dataset(modality="rgb", split="test", seed=42)
    assert len(rgb_train) == 8 and len(rgb_test) == 2
    x_rgb, _ = rgb_test[0]
    assert tuple(x_rgb.shape) == (3, 64, 64)

    ms_train = mgr.load_real_dataset(modality="multispectral", split="train", seed=42)
    ms_test = mgr.load_real_dataset(modality="multispectral", split="test", seed=42)
    assert len(ms_train) == 8 and len(ms_test) == 2
    x_ms, _ = ms_test[0]
    assert tuple(x_ms.shape) == (13, 64, 64)
    assert float(x_ms.max()) <= 1.0
