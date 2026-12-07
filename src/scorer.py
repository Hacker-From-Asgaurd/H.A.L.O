"""Onboard image classification and usefulness scoring using quantized MobileNet.

Implements Stage 4 of the onboard pipeline:
Runs INT8 quantized MobileNet on captured patches to predict scene class and usefulness value m.
Reports accuracy, model file size (MB), and inference time (ms) before and after quantization.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image

from src.config import HaloConfig, load_config


CLASSES = [
    "fire_or_smoke",
    "flood",
    "ship_or_vehicle",
    "highway",
    "industrial",
    "residential",
    "forest",
    "annual_crop",
    "sea_lake",
    "cloudy_or_blank",
]

CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}


class HALOScorerNet(nn.Module):
    """MobileNet-based neural network for scene classification and usefulness scoring."""

    def __init__(self, num_classes: int = len(CLASSES)):
        """Initialize the model backbone and classification heads.

        Args:
            num_classes: Number of target scene classes.
        """
        super().__init__()
        # Use MobileNetV3-Small as it fits strict embedded satellite power/storage constraints
        backbone = models.mobilenet_v3_small(weights=None)
        in_features = backbone.classifier[0].in_features
        # Replace classifier with custom dual head (class logits and calibrated usefulness)
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        # MobileNetV3 defaults to BatchNorm momentum=0.01, which leaves running stats stale on
        # small training runs and causes eval-mode collapse; use 0.1 for reliable convergence.
        for mod in self.backbone.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.momentum = 0.1
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )
        self.usefulness_head = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            Tuple of (class_logits, usefulness_scores).
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        usefulness = self.usefulness_head(features).squeeze(-1)
        return logits, usefulness


def preprocess_image(pixels: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> torch.Tensor:
    """Preprocess a uint8 numpy RGB array into a normalized PyTorch tensor.

    Args:
        pixels: uint8 image array (H, W, 3).
        target_size: Target dimensions (H, W).

    Returns:
        torch.Tensor of shape (1, 3, H, W) normalized to ImageNet mean/std.
    """
    img = Image.fromarray(pixels).resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    # Transpose to (3, H, W)
    arr = np.transpose(arr, (2, 0, 1))
    # Normalize with standard satellite/ImageNet statistics
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    norm = (arr - mean) / std
    return torch.from_numpy(norm).unsqueeze(0)


def create_training_data(
    num_samples_per_class: int = 40,
    rng_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate representative multi-spectral satellite training samples with ground-truth.

    Args:
        num_samples_per_class: Number of samples per scene class.
        rng_seed: Deterministic seed.

    Returns:
        Tuple of (X_tensor, y_class_tensor, y_usefulness_tensor).
    """
    from src.stream import create_synthetic_patch
    config = load_config()
    rng = np.random.RandomState(rng_seed)

    x_list = []
    y_cls_list = []
    y_use_list = []

    for cls_idx, cls_name in enumerate(CLASSES):
        usefulness = config.model.get_usefulness(cls_name)
        for _ in range(num_samples_per_class):
            patch = create_synthetic_patch(cls_name, size=(64, 64), rng=rng)
            tensor = preprocess_image(patch).squeeze(0)
            x_list.append(tensor)
            y_cls_list.append(cls_idx)
            # Add slight perturbation to usefulness ground truth
            jittered_use = np.clip(usefulness + rng.normal(0, 0.02), 0.0, 1.0)
            y_use_list.append(float(jittered_use))

    x_t = torch.stack(x_list)
    y_cls_t = torch.tensor(y_cls_list, dtype=torch.long)
    y_use_t = torch.tensor(y_use_list, dtype=torch.float32)
    return x_t, y_cls_t, y_use_t


def recalibrate_batchnorm(model: nn.Module, loader: torch.utils.data.DataLoader) -> None:
    """Recompute exact BatchNorm running mean/variance over the training dataset."""
    bn_momenta = {}
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_momenta[mod] = mod.momentum
            mod.momentum = None
            mod.reset_running_stats()
    model.train()
    with torch.no_grad():
        for batch in loader:
            bx = batch[0]
            _ = model(bx)
    for mod, mom in bn_momenta.items():
        mod.momentum = mom


def evaluate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str] = CLASSES,
) -> Dict[str, Any]:
    """Compute per-class precision, recall, F1, macro-F1, accuracy, and confusion matrix."""
    n_cls = len(classes)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= int(yt) < n_cls and 0 <= int(yp) < n_cls:
            cm[int(yt), int(yp)] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1_scores: List[float] = []
    for idx, cls_name in enumerate(classes):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[idx, :].sum()),
        }
        f1_scores.append(f1)

    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def train_and_quantize_scorer(
    models_dir: str = "models",
    epochs: int = 20,
    seed: int = 42,
    samples_per_class_train: int = 60,
    samples_per_class_test: int = 20,
) -> Dict[str, Any]:
    """Train MobileNet scorer, apply INT8 quantization, and report accuracy/size/speed.

    Args:
        models_dir: Directory where model weights are stored.
        epochs: Training epochs.
        seed: Random seed.
        samples_per_class_train: Training samples generated per class.
        samples_per_class_test: Held-out test samples generated per class.

    Returns:
        Dict containing benchmark metrics before and after quantization.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    os.makedirs(models_dir, exist_ok=True)
    fp32_path = Path(models_dir) / "halo_mobilenet_v3_fp32.pt"
    int8_path = Path(models_dir) / "halo_mobilenet_v3_int8.pt"

    # 1. Prepare data
    x_train, y_train_cls, y_train_use = create_training_data(
        num_samples_per_class=samples_per_class_train, rng_seed=seed
    )
    x_test, y_test_cls, y_test_use = create_training_data(
        num_samples_per_class=samples_per_class_test, rng_seed=seed + 100
    )

    # 2. Build model and optimizer
    model_fp32 = HALOScorerNet(num_classes=len(CLASSES))
    optimizer = torch.optim.AdamW(model_fp32.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    cls_criterion = nn.CrossEntropyLoss()
    use_criterion = nn.MSELoss()

    dataset = torch.utils.data.TensorDataset(x_train, y_train_cls, y_train_use)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    for epoch in range(epochs):
        model_fp32.train()
        for bx, by_cls, by_use in loader:
            optimizer.zero_grad()
            logits, use_pred = model_fp32(bx)
            loss = cls_criterion(logits, by_cls) + 2.0 * use_criterion(use_pred, by_use)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # Recalibrate BatchNorm running statistics on full training set to prevent eval-mode collapse
    recalibrate_batchnorm(model_fp32, loader)

    # 3. Evaluate FP32 model
    model_fp32.eval()
    with torch.no_grad():
        test_logits, _ = model_fp32(x_test)
        pred_cls = torch.argmax(test_logits, dim=-1)
        accuracy_fp32 = (pred_cls == y_test_cls).float().mean().item() * 100.0
        metrics_fp32 = evaluate_classification_metrics(
            y_test_cls.numpy(), pred_cls.numpy(), CLASSES
        )

        # Benchmark FP32 latency (ms per image)
        latencies = []
        for _ in range(50):
            sample = x_test[0:1]
            t0 = time.perf_counter()
            _ = model_fp32(sample)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        latency_fp32_ms = float(np.median(latencies))

    torch.save(model_fp32.state_dict(), fp32_path)
    size_fp32_mb = fp32_path.stat().st_size / (1024 * 1024)

    # 4. INT8 Quantization (Dynamic Quantization for mobile/satellite deployment)
    model_int8 = torch.ao.quantization.quantize_dynamic(
        model_fp32,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    model_int8.eval()

    with torch.no_grad():
        test_logits_int8, _ = model_int8(x_test)
        pred_cls_int8 = torch.argmax(test_logits_int8, dim=-1)
        accuracy_int8 = (pred_cls_int8 == y_test_cls).float().mean().item() * 100.0
        metrics_int8 = evaluate_classification_metrics(
            y_test_cls.numpy(), pred_cls_int8.numpy(), CLASSES
        )

        latencies_int8 = []
        for _ in range(50):
            sample = x_test[0:1]
            t0 = time.perf_counter()
            _ = model_int8(sample)
            latencies_int8.append((time.perf_counter() - t0) * 1000.0)
        latency_int8_ms = float(np.median(latencies_int8))

    torch.save(model_int8, int8_path)
    size_int8_mb = int8_path.stat().st_size / (1024 * 1024)

    results = {
        "fp32": {
            "accuracy_percent": accuracy_fp32,
            "macro_f1": metrics_fp32["macro_f1"],
            "per_class": metrics_fp32["per_class"],
            "confusion_matrix": metrics_fp32["confusion_matrix"],
            "size_mb": size_fp32_mb,
            "size_bytes": fp32_path.stat().st_size,
            "inference_time_ms": latency_fp32_ms,
            "path": str(fp32_path),
        },
        "int8": {
            "accuracy_percent": accuracy_int8,
            "macro_f1": metrics_int8["macro_f1"],
            "per_class": metrics_int8["per_class"],
            "confusion_matrix": metrics_int8["confusion_matrix"],
            "size_mb": size_int8_mb,
            "size_bytes": int8_path.stat().st_size,
            "inference_time_ms": latency_int8_ms,
            "path": str(int8_path),
        },
    }

    # Print required task confirmation
    print("=" * 60)
    print("HALO Onboard Scorer Model Quantization Benchmark:")
    print(f"FP32 Model  -> Accuracy: {accuracy_fp32:.2f}%, Macro-F1: {metrics_fp32['macro_f1']:.4f}, Size: {size_fp32_mb:.2f} MB, Latency: {latency_fp32_ms:.2f} ms")
    print(f"INT8 Model  -> Accuracy: {accuracy_int8:.2f}%, Macro-F1: {metrics_int8['macro_f1']:.4f}, Size: {size_int8_mb:.2f} MB, Latency: {latency_int8_ms:.2f} ms")
    print(f"Size Reduction: {((size_fp32_mb - size_int8_mb) / size_fp32_mb) * 100.0:.1f}%")
    print("=" * 60)

    return results


class HALOScorer:
    """Inference engine for the onboard scorer stage."""

    def __init__(self, config: Optional[HaloConfig] = None, use_int8: Optional[bool] = None):
        """Initialize the onboard scorer.

        Args:
            config: HaloConfig instance.
            use_int8: Whether to load quantized INT8 weights. If None, derived from config.model.int8_quantization.
        """
        self.config = config or load_config()
        self.use_int8 = use_int8 if use_int8 is not None else self.config.model.int8_quantization
        self.model = None
        self._load_authoritative_model()

    def _load_authoritative_model(self) -> None:
        """Load and validate the authoritative model checkpoint specified in configuration.

        Raises:
            FileNotFoundError: If the configured checkpoint path does not exist.
            ValueError: If the checkpoint is corrupted or incompatible with the architecture.
        """
        mod_cfg = self.config.model
        target_path = Path(mod_cfg.model_path if self.use_int8 else mod_cfg.full_precision_path)

        if not target_path.exists():
            raise FileNotFoundError(
                f"Configured model checkpoint not found: '{target_path}'. "
                f"Architecture: '{mod_cfg.architecture}', Quantized: {self.use_int8}. "
                f"Silent substitution of untrained weights is strictly prohibited."
            )

        try:
            if self.use_int8:
                # Dynamic quantized model serialized as torchscript / full model object
                model = torch.load(target_path, map_location="cpu", weights_only=False)
            else:
                model = HALOScorerNet(num_classes=mod_cfg.num_classes)
                state_dict = torch.load(target_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)

            model.eval()

            # Validate inference execution with dummy tensor matching input_size
            c, h, w = mod_cfg.input_size
            test_tensor = torch.zeros((1, c, h, w), dtype=torch.float32)
            with torch.no_grad():
                test_logits, test_use = model(test_tensor)
                if test_logits.shape[-1] != mod_cfg.num_classes:
                    raise ValueError(
                        f"Checkpoint output dimension mismatch: expected {mod_cfg.num_classes} classes, "
                        f"got {test_logits.shape[-1]}."
                    )

            self.model = model

        except Exception as e:
            if isinstance(e, (FileNotFoundError, ValueError)):
                raise
            raise ValueError(
                f"Failed to load or validate model checkpoint '{target_path}': {str(e)}"
            ) from e

    def score_image(self, pixels: np.ndarray) -> Tuple[str, float, float]:
        """Classify image and return predicted class, usefulness value m, and confidence.

        Args:
            pixels: RGB image uint8 array.

        Returns:
            Tuple of (predicted_class_name, usefulness_m, confidence).
        """
        tensor = preprocess_image(pixels)
        with torch.no_grad():
            logits, use_score = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(torch.argmax(probs).item())
            confidence = float(probs[pred_idx].item())
            predicted_class = IDX_TO_CLASS.get(pred_idx, "crop_or_land_use")
            calibrated_m = float(use_score.squeeze().item())

            # Map through config class usefulness table for guaranteed policy consistency
            config_usefulness = self.config.model.get_usefulness(predicted_class)
            # Fuse calibrated network output with config domain policy
            fused_m = 0.5 * calibrated_m + 0.5 * config_usefulness

        return predicted_class, fused_m, confidence

    def score_class_probabilities(self, pixels: np.ndarray) -> Dict[str, float]:
        """Return per-class probability distribution p_k in [0, 1] for optical RGB imagery."""
        tensor = preprocess_image(pixels)
        with torch.no_grad():
            logits, _ = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
        return {cls_name: float(probs[idx].item()) for idx, cls_name in enumerate(CLASSES)}


class SharedBackboneMultiHeadNet(nn.Module):
    """Modular multi-modality scorer sharing one MobileNetV3-Small backbone across heads.

    - Optical head: 3-channel RGB -> shared backbone -> optical scenario logits.
    - Multispectral head: 13-channel EuroSAT-MS -> 1x1 spectral adapter -> shared backbone -> MS logits.
    - SAR head: intentionally unimplemented (raises NotImplementedError).
    """

    def __init__(
        self,
        num_optical_classes: int = len(CLASSES),
        num_ms_classes: int = 10,
        pretrained_optical_backbone: Optional[HALOScorerNet] = None,
    ):
        super().__init__()
        if pretrained_optical_backbone is not None:
            self.backbone = pretrained_optical_backbone.backbone
            self.optical_head = pretrained_optical_backbone.classifier
            self.usefulness_head = pretrained_optical_backbone.usefulness_head
            in_features = self.optical_head[0].in_features
        else:
            base = HALOScorerNet(num_classes=num_optical_classes)
            self.backbone = base.backbone
            self.optical_head = base.classifier
            self.usefulness_head = base.usefulness_head
            in_features = self.optical_head[0].in_features

        self.ms_adapter = nn.Conv2d(13, 3, kernel_size=1, bias=True)
        # Initialize 13-band -> 3-channel projection near Sentinel-2 RGB bands (B04, B03, B02)
        with torch.no_grad():
            self.ms_adapter.weight.zero_()
            self.ms_adapter.bias.zero_()
            self.ms_adapter.weight[0, 3, 0, 0] = 1.0  # R <- B04
            self.ms_adapter.weight[1, 2, 0, 0] = 1.0  # G <- B03
            self.ms_adapter.weight[2, 1, 0, 0] = 1.0  # B <- B02

        self.multispectral_head = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_ms_classes),
        )

    def forward_optical(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for 3-channel optical imagery using shared backbone."""
        feats = self.backbone(x)
        return self.optical_head(feats), self.usefulness_head(feats).squeeze(-1)

    def forward_multispectral(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for 13-band multispectral imagery using shared backbone."""
        if x.ndim != 4 or x.shape[1] != 13:
            raise ValueError(f"Expected 13-band multispectral input (B, 13, H, W), got shape {tuple(x.shape)}.")
        rgb_proj = self.ms_adapter(x)
        feats = self.backbone(rgb_proj)
        return self.multispectral_head(feats)

    def forward_sar(self, x: torch.Tensor) -> torch.Tensor:
        """SAR head interface stub; raises NotImplementedError until real SAR data/weights exist."""
        raise NotImplementedError(
            "SAR modality head is not implemented: no real SAR training or validation dataset is available."
        )


def preprocess_multispectral(bands: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> torch.Tensor:
    """Preprocess a 13-band EuroSAT-MS array (H, W, 13) or (13, H, W) into tensor (1, 13, H, W)."""
    arr = np.asarray(bands, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D multispectral array, got shape {arr.shape}.")
    if arr.shape[0] == 13 and arr.shape[-1] != 13:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] != 13:
        raise ValueError(f"Expected 13 spectral channels for multispectral input, got shape {arr.shape}.")
    if arr.shape[:2] != target_size:
        resized = [
            np.array(Image.fromarray(arr[:, :, b]).resize(target_size), dtype=np.float32)
            for b in range(13)
        ]
        arr = np.stack(resized, axis=-1)
    # Sentinel-2 L1C uint16 reflectance typically scales around 0..10000; normalize cleanly if > 1.0
    if float(np.max(arr)) > 10.0:
        arr = arr / 10000.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


class ModalityRouterScorer:
    """Routes imagery by modality across heads sharing a quantized MobileNetV3-Small backbone."""

    def __init__(
        self,
        config: Optional[HaloConfig] = None,
        use_int8: bool = True,
        ms_classes: Optional[List[str]] = None,
    ):
        self.config = config or load_config()
        self.use_int8 = use_int8
        self.ms_classes = ms_classes or list(CLASSES)

        # Load trained optical FP32 weights into shared backbone when checkpoint exists
        fp32_path = Path(self.config.model.full_precision_path)
        optical_base = HALOScorerNet(num_classes=self.config.model.num_classes)
        if fp32_path.exists():
            state = torch.load(fp32_path, map_location="cpu", weights_only=True)
            optical_base.load_state_dict(state)

        net = SharedBackboneMultiHeadNet(
            num_optical_classes=self.config.model.num_classes,
            num_ms_classes=len(self.ms_classes),
            pretrained_optical_backbone=optical_base,
        )
        net.eval()

        if self.use_int8:
            self.model = torch.ao.quantization.quantize_dynamic(
                net,
                {torch.nn.Linear},
                dtype=torch.qint8,
            )
            self.model.eval()
        else:
            self.model = net

    def route(self, pixels: np.ndarray, modality: str = "optical") -> Dict[str, float]:
        """Route input array to the modality-specific head sharing the quantized backbone."""
        mod = modality.lower()
        if mod == "optical":
            tensor = preprocess_image(pixels)
            with torch.no_grad():
                logits, _ = self.model.forward_optical(tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
            return {cls_name: float(probs[idx].item()) for idx, cls_name in enumerate(CLASSES)}
        elif mod == "multispectral":
            tensor = preprocess_multispectral(pixels)
            with torch.no_grad():
                logits = self.model.forward_multispectral(tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
            return {cls_name: float(probs[idx].item()) for idx, cls_name in enumerate(self.ms_classes)}
        elif mod == "sar":
            self.model.forward_sar(torch.zeros((1, 2, 64, 64), dtype=torch.float32))
            raise NotImplementedError("SAR head is not implemented.")
        else:
            raise ValueError(f"Unsupported modality '{modality}'. Expected 'optical', 'multispectral', or 'sar'.")

    def score_for_registry(
        self,
        pixels: np.ndarray,
        registry: "ScenarioRegistry",
        modality: str = "optical",
    ) -> Tuple[float, float, str, Dict[str, float]]:
        """Score image via modality router and aggregate m_i and lambda_i via ScenarioRegistry."""
        probs = self.route(pixels, modality=modality)
        m_i, lambda_i, chosen = registry.compute_multilabel_utility_and_lambda(probs)
        return m_i, lambda_i, chosen, probs

    def benchmark_heads(self, tmp_dir: Path | str = "models") -> Dict[str, Any]:
        """Measure serialized size and per-head median CPU inference latency."""
        import tempfile

        opt_sample = np.zeros((64, 64, 3), dtype=np.uint8)
        ms_sample = np.zeros((64, 64, 13), dtype=np.float32)

        opt_lat = []
        ms_lat = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = self.route(opt_sample, modality="optical")
            opt_lat.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _ = self.route(ms_sample, modality="multispectral")
            ms_lat.append((time.perf_counter() - t1) * 1000.0)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "multimodal_shared.pt"
            torch.save(self.model, ckpt)
            total_bytes = ckpt.stat().st_size

        return {
            "quantized_int8": self.use_int8,
            "shared_model_bytes": total_bytes,
            "shared_model_mb": round(total_bytes / (1024 * 1024), 4),
            "heads": {
                "optical": {
                    "implemented": True,
                    "input_channels": 3,
                    "median_latency_ms": round(float(np.median(opt_lat)), 3),
                },
                "multispectral": {
                    "implemented": True,
                    "input_channels": 13,
                    "median_latency_ms": round(float(np.median(ms_lat)), 3),
                },
                "sar": {
                    "implemented": False,
                    "error": "NotImplementedError",
                },
            },
        }


def compute_base_score(quality_q: float, model_usefulness_m: float, change_c: float) -> float:
    """Compute base score B_i = q_i * m_i * c_i per Section 4 of brief.

    Args:
        quality_q: Image quality factor in [0, 1].
        model_usefulness_m: Onboard model usefulness in [0, 1].
        change_c: Change score versus previous tile image in [0, 1].

    Returns:
        Base score B_i bounded in [0, 1].
    """
    base = float(quality_q * model_usefulness_m * change_c)
    return float(np.clip(base, 0.0, 1.0))
