"""Phase 4: Train, quantize, and evaluate SharedBackboneMultiHeadNet on real EuroSAT RGB & MS.

- Uses official Zenodo EuroSAT_RGB + EuroSAT_MS (record 7711810).
- Uses a fixed seeded stratified 70/15/15 split saved to disk; selects best checkpoint on val only.
- Evaluates once on the held-out test split (no test-set tuning).
- Reports land-cover classification metrics separately from scheduling simulations.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataset_eurosat import EUROSAT_CLASSES, EuroSATDatasetManager
from src.scorer import HALOScorerNet, SharedBackboneMultiHeadNet, recalibrate_batchnorm


def _compute_classification_metrics(
    y_true: List[int], y_pred: List[int], classes: List[str]
) -> Dict[str, Any]:
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class = []
    precisions, recalls, f1s = [], [], []
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        per_class.append({
            "class": cname,
            "support": sup,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    acc = float(np.trace(cm) / max(1, int(cm.sum())))
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _eval_optical(model: SharedBackboneMultiHeadNet, loader: DataLoader) -> Dict[str, Any]:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for bx, by in loader:
            logits, _ = model.forward_optical(bx)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(by.tolist())
            y_pred.extend(preds.tolist())
    return _compute_classification_metrics(y_true, y_pred, EUROSAT_CLASSES)


def _eval_ms(model: SharedBackboneMultiHeadNet, loader: DataLoader) -> Dict[str, Any]:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for bx, by in loader:
            logits = model.forward_multispectral(bx)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(by.tolist())
            y_pred.extend(preds.tolist())
    return _compute_classification_metrics(y_true, y_pred, EUROSAT_CLASSES)


def _preload_subset_tensors(subset, name: str) -> TensorDataset:
    print(f"Preloading {name} ({len(subset)} samples) into memory...", flush=True)
    loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=0)
    xs, ys = [], []
    for bx, by in loader:
        xs.append(bx)
        ys.append(by)
    X = torch.cat(xs, dim=0)
    Y = torch.cat(ys, dim=0)
    print(f"  Loaded {name}: shape={tuple(X.shape)}, dtype={X.dtype}", flush=True)
    return TensorDataset(X, Y)


def _measure_head_latency(model: SharedBackboneMultiHeadNet, modality: str, trials: int = 100) -> Dict[str, float]:
    model.eval()
    x = torch.randn((1, 3, 64, 64)) if modality == "optical" else torch.randn((1, 13, 64, 64))
    fn = model.forward_optical if modality == "optical" else model.forward_multispectral
    with torch.no_grad():
        for _ in range(10):
            _ = fn(x)
        lats = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _ = fn(x)
            lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(lats)), 3),
        "median_ms": round(float(np.median(lats)), 3),
        "p95_ms": round(float(np.percentile(lats, 95)), 3),
    }


def _run_rgb_stage(
    mgr: EuroSATDatasetManager, split_path: Path, ckpt_dir: Path
) -> Tuple[SharedBackboneMultiHeadNet, Dict[str, Any], Dict[str, Any], float]:
    rgb_tr_raw, rgb_va_raw, rgb_te_raw, split_manifest = mgr.stratified_splits(
        modality="rgb", seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, split_file=split_path
    )
    rgb_tr = _preload_subset_tensors(rgb_tr_raw, "EuroSAT-RGB train")
    rgb_va = _preload_subset_tensors(rgb_va_raw, "EuroSAT-RGB val")
    rgb_te = _preload_subset_tensors(rgb_te_raw, "EuroSAT-RGB test")

    rgb_tr_loader = DataLoader(rgb_tr, batch_size=128, shuffle=True)
    rgb_va_loader = DataLoader(rgb_va, batch_size=256, shuffle=False)
    rgb_te_loader = DataLoader(rgb_te, batch_size=256, shuffle=False)

    base_opt = HALOScorerNet(num_classes=10)
    for m in base_opt.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    net = SharedBackboneMultiHeadNet(
        num_optical_classes=10,
        num_ms_classes=10,
        pretrained_optical_backbone=base_opt,
    )

    criterion = nn.CrossEntropyLoss()
    opt_epochs = 12
    opt_params = list(net.backbone.parameters()) + list(net.optical_head.parameters())
    optimizer = torch.optim.AdamW(opt_params, lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_epochs)

    best_opt_val_f1 = -1.0
    best_opt_state = None
    print("\n--- Training Optical (RGB) head + shared backbone ---", flush=True)
    for epoch in range(1, opt_epochs + 1):
        t0 = time.perf_counter()
        net.train()
        total_loss = 0.0
        for bx, by in rgb_tr_loader:
            optimizer.zero_grad()
            logits, _ = net.forward_optical(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()
        val_res = _eval_optical(net, rgb_va_loader)
        print(
            f"  [RGB] Epoch {epoch:02d}/{opt_epochs} | loss={total_loss/len(rgb_tr_loader):.4f} "
            f"| val_acc={val_res['accuracy']:.4f} | val_macro_f1={val_res['macro_f1']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if val_res["macro_f1"] > best_opt_val_f1:
            best_opt_val_f1 = val_res["macro_f1"]
            best_opt_state = copy.deepcopy(net.state_dict())

    assert best_opt_state is not None
    net.load_state_dict(best_opt_state)

    net.train()
    with torch.no_grad():
        for idx, (bx, _) in enumerate(rgb_tr_loader):
            net.forward_optical(bx)
            if idx >= 40:
                break
    net.eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rgb_ckpt = ckpt_dir / "shared_eurosat_rgb_stage_fp32.pt"
    torch.save(net.state_dict(), rgb_ckpt)

    net_int8_tmp = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(net), {torch.nn.Linear}, dtype=torch.qint8
    )
    net_int8_tmp.eval()

    rgb_fp32_test = _eval_optical(net, rgb_te_loader)
    rgb_int8_test = _eval_optical(net_int8_tmp, rgb_te_loader)
    lat_rgb_fp32 = _measure_head_latency(net, "optical")
    lat_rgb_int8 = _measure_head_latency(net_int8_tmp, "optical")

    rgb_summary = {
        "fp32": rgb_fp32_test,
        "int8": rgb_int8_test,
        "accuracy_delta_int8_minus_fp32": round(rgb_int8_test["accuracy"] - rgb_fp32_test["accuracy"], 4),
        "macro_f1_delta_int8_minus_fp32": round(rgb_int8_test["macro_f1"] - rgb_fp32_test["macro_f1"], 4),
        "latency_fp32": lat_rgb_fp32,
        "latency_int8": lat_rgb_int8,
    }
    Path("results/processed/phase4_eurosat_rgb_only.json").write_text(
        json.dumps({"rgb": rgb_summary, "val_macro_f1": best_opt_val_f1}, indent=2), encoding="utf-8"
    )
    print(f"RGB Test Acc FP32={rgb_fp32_test['accuracy']} INT8={rgb_int8_test['accuracy']}", flush=True)
    return net, split_manifest, rgb_summary, best_opt_val_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 EuroSAT RGB + MS training & evaluation")
    parser.add_argument("--stage", choices=["rgb", "ms", "all"], default="all")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    mgr = EuroSATDatasetManager(data_root="data/eurosat")
    split_path = Path("results/processed/eurosat_stratified_split_seed42.json")
    ckpt_dir = Path("models/eurosat_phase4")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rgb_stage_ckpt = ckpt_dir / "shared_eurosat_rgb_stage_fp32.pt"

    if args.stage in ("rgb", "all"):
        if not mgr.is_dataset_available("rgb"):
            raise FileNotFoundError("Data not available: real EuroSAT RGB not found under 'data/eurosat'.")
        net, split_manifest, rgb_summary, best_opt_val_f1 = _run_rgb_stage(mgr, split_path, ckpt_dir)
        if args.stage == "rgb":
            return
    else:
        if not rgb_stage_ckpt.exists():
            raise FileNotFoundError(f"RGB stage checkpoint missing: {rgb_stage_ckpt}")
        net = SharedBackboneMultiHeadNet(num_optical_classes=10, num_ms_classes=10)
        net.load_state_dict(torch.load(rgb_stage_ckpt, map_location="cpu", weights_only=True))
        rgb_meta = json.loads(Path("results/processed/phase4_eurosat_rgb_only.json").read_text(encoding="utf-8"))
        rgb_summary = rgb_meta["rgb"]
        best_opt_val_f1 = rgb_meta["val_macro_f1"]
        _, _, _, split_manifest = mgr.stratified_splits(
            modality="rgb", seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, split_file=split_path
        )

    if not mgr.is_dataset_available("multispectral"):
        raise FileNotFoundError("Data not available: real EuroSAT MS not found under 'data/eurosat'.")

    ms_tr_raw, ms_va_raw, ms_te_raw, _ = mgr.stratified_splits(
        modality="multispectral", seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, split_file=split_path
    )
    ms_tr = _preload_subset_tensors(ms_tr_raw, "EuroSAT-MS train")
    ms_va = _preload_subset_tensors(ms_va_raw, "EuroSAT-MS val")

    ms_tr_loader = DataLoader(ms_tr, batch_size=128, shuffle=True)
    ms_va_loader = DataLoader(ms_va, batch_size=256, shuffle=False)

    # Phase B: Freeze shared backbone + optical head; train 13->3 ms_adapter + multispectral_head on EuroSAT-MS
    for p in net.backbone.parameters():
        p.requires_grad = False
    for p in net.optical_head.parameters():
        p.requires_grad = False

    with torch.no_grad():
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        net.ms_adapter.weight.zero_()
        net.ms_adapter.bias.zero_()
        net.ms_adapter.weight[0, 3, 0, 0] = 1.0 / std[0]
        net.ms_adapter.weight[1, 2, 0, 0] = 1.0 / std[1]
        net.ms_adapter.weight[2, 1, 0, 0] = 1.0 / std[2]
        for c in range(3):
            net.ms_adapter.bias[c] = -mean[c] / std[c]

    criterion = nn.CrossEntropyLoss()
    ms_epochs = 12
    ms_params = list(net.ms_adapter.parameters()) + list(net.multispectral_head.parameters())
    ms_opt = torch.optim.AdamW(ms_params, lr=2.0e-3, weight_decay=1e-4)
    ms_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ms_opt, T_max=ms_epochs)

    best_ms_val_f1 = -1.0
    best_ms_state = None
    print("\n--- Training Multispectral (13-band MS) adapter + head on shared frozen backbone ---", flush=True)
    for epoch in range(1, ms_epochs + 1):
        t0 = time.perf_counter()
        net.ms_adapter.train()
        net.multispectral_head.train()
        net.backbone.eval()
        total_loss = 0.0
        for bx, by in ms_tr_loader:
            ms_opt.zero_grad()
            logits = net.forward_multispectral(bx)
            loss = criterion(logits, by)
            loss.backward()
            ms_opt.step()
            total_loss += float(loss.item())
        ms_sched.step()
        val_res = _eval_ms(net, ms_va_loader)
        print(
            f"  [MS]  Epoch {epoch:02d}/{ms_epochs} | loss={total_loss/len(ms_tr_loader):.4f} "
            f"| val_acc={val_res['accuracy']:.4f} | val_macro_f1={val_res['macro_f1']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if val_res["macro_f1"] > best_ms_val_f1:
            best_ms_val_f1 = val_res["macro_f1"]
            best_ms_state = copy.deepcopy(net.state_dict())

    assert best_ms_state is not None
    net.load_state_dict(best_ms_state)
    net.eval()

    del ms_tr, ms_va, ms_tr_loader, ms_va_loader

    # Dynamic INT8 quantization of shared backbone + both heads
    net_int8 = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(net),
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    net_int8.eval()

    fp32_ckpt = ckpt_dir / "shared_eurosat_fp32.pt"
    int8_ckpt = ckpt_dir / "shared_eurosat_int8.pt"
    torch.save(net.state_dict(), fp32_ckpt)
    torch.save(net_int8, int8_ckpt)

    fp32_bytes = fp32_ckpt.stat().st_size
    int8_bytes = int8_ckpt.stat().st_size

    ms_te_loader = DataLoader(_preload_subset_tensors(ms_te_raw, "EuroSAT-MS test"), batch_size=256, shuffle=False)

    # Held-out TEST evaluation on unified shared model (re-verify optical & MS)
    rgb_te_raw = mgr.stratified_splits(
        modality="rgb", seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, split_file=split_path
    )[2]
    rgb_te_loader = DataLoader(_preload_subset_tensors(rgb_te_raw, "EuroSAT-RGB test"), batch_size=256, shuffle=False)
    rgb_fp32_test = _eval_optical(net, rgb_te_loader)
    rgb_int8_test = _eval_optical(net_int8, rgb_te_loader)
    ms_fp32_test = _eval_ms(net, ms_te_loader)
    ms_int8_test = _eval_ms(net_int8, ms_te_loader)

    sar_stub_verified = False
    try:
        net_int8.forward_sar(torch.zeros((1, 2, 64, 64)))
    except NotImplementedError:
        sar_stub_verified = True

    lat_rgb_fp32 = _measure_head_latency(net, "optical")
    lat_rgb_int8 = _measure_head_latency(net_int8, "optical")
    lat_ms_fp32 = _measure_head_latency(net, "multispectral")
    lat_ms_int8 = _measure_head_latency(net_int8, "multispectral")

    prov = json.loads(Path("results/processed/eurosat_provenance.json").read_text(encoding="utf-8"))
    report = {
        "provenance": prov,
        "split_file": str(split_path),
        "split_summary": {
            "seed": split_manifest["seed"],
            "ratios": split_manifest["ratios"],
            "total_samples": split_manifest["total_samples"],
            "train_count": len(split_manifest["train_ids"]),
            "val_count": len(split_manifest["val_ids"]),
            "test_count": len(split_manifest["test_ids"]),
            "class_counts": split_manifest["class_counts"],
        },
        "scope_note": "EuroSAT provides 10 land-cover (LULC) classes only and zero event-detection labels.",
        "shared_model_sizes": {
            "fp32_bytes": fp32_bytes,
            "fp32_mib": round(fp32_bytes / (1024 * 1024), 4),
            "int8_bytes": int8_bytes,
            "int8_mib": round(int8_bytes / (1024 * 1024), 4),
        },
        "val_selection_best": {
            "rgb_val_macro_f1": round(best_opt_val_f1, 4),
            "ms_val_macro_f1": round(best_ms_val_f1, 4),
        },
        "optical_rgb_test": {
            "fp32": rgb_fp32_test,
            "int8": rgb_int8_test,
            "accuracy_delta_int8_minus_fp32": round(rgb_int8_test["accuracy"] - rgb_fp32_test["accuracy"], 4),
            "macro_f1_delta_int8_minus_fp32": round(rgb_int8_test["macro_f1"] - rgb_fp32_test["macro_f1"], 4),
            "latency_fp32": lat_rgb_fp32,
            "latency_int8": lat_rgb_int8,
        },
        "multispectral_ms_test": {
            "fp32": ms_fp32_test,
            "int8": ms_int8_test,
            "accuracy_delta_int8_minus_fp32": round(ms_int8_test["accuracy"] - ms_fp32_test["accuracy"], 4),
            "macro_f1_delta_int8_minus_fp32": round(ms_int8_test["macro_f1"] - ms_fp32_test["macro_f1"], 4),
            "latency_fp32": lat_ms_fp32,
            "latency_int8": lat_ms_int8,
        },
        "sar_stub_raises_not_implemented": sar_stub_verified,
    }
    Path("results/processed/phase4_eurosat_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"RGB Test Acc FP32={rgb_fp32_test['accuracy']} INT8={rgb_int8_test['accuracy']} | MS Test Acc FP32={ms_fp32_test['accuracy']} INT8={ms_int8_test['accuracy']}", flush=True)
    print("Saved results/processed/phase4_eurosat_results.json", flush=True)


if __name__ == "__main__":
    main()
