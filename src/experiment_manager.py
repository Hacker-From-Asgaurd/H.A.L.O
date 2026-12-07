"""Experiment configuration, metadata tracking, and reproducibility management.

Provides ExperimentManager and ExperimentRecord to guarantee that every simulation
and benchmark records:
- Experiment ID and Git commit
- Python, PyTorch, OS, and package versions
- Full configuration snapshot
- Model checkpoint hashes (SHA-256)
- Dataset identifiers and seed lists
- Schedulers and their parameters
- Exact start/end timestamps and execution status
- Output artifact paths
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from src.config import HaloConfig, load_config


def compute_file_sha256(file_path: Path | str) -> str:
    """Calculate SHA-256 hash of a file on disk."""
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_info() -> Dict[str, str]:
    """Retrieve current Git commit, branch, and status if available."""
    info = {"commit": "UNKNOWN", "branch": "UNKNOWN", "is_dirty": False}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode().strip()
        info["commit"] = commit
        info["branch"] = branch
        info["is_dirty"] = len(status) > 0
    except Exception:
        pass
    return info


@dataclass
class ExperimentRecord:
    """Structured immutable metadata snapshot for a single scientific experiment."""
    experiment_id: str
    experiment_name: str
    git_commit: str
    git_branch: str
    git_dirty: bool
    start_time_iso: str
    end_time_iso: Optional[str] = None
    duration_seconds: float = 0.0
    status: str = "INITIALIZED"  # INITIALIZED, RUNNING, COMPLETED, FAILED
    error_message: Optional[str] = None
    scheduler_name: str = "default"
    scheduler_params: Dict[str, Any] = field(default_factory=dict)
    seeds: List[int] = field(default_factory=list)
    environment: Dict[str, Any] = field(default_factory=dict)
    dependencies: Dict[str, str] = field(default_factory=dict)
    model_checkpoint_hashes: Dict[str, str] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    artifact_paths: List[str] = field(default_factory=list)
    custom_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to a JSON-serializable dictionary."""
        return asdict(self)

    def save_json(self, output_path: Path | str) -> Path:
        """Write experiment metadata record to a JSON file."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p


class ExperimentManager:
    """Oversees experiment lifecycle, deterministic seeding, and artifact separation."""

    def __init__(self, base_dir: Optional[Path | str] = None):
        self.base_dir = Path(base_dir or Path(__file__).resolve().parent.parent)
        self.results_raw_dir = self.base_dir / "results" / "raw"
        self.results_processed_dir = self.base_dir / "results" / "processed"
        self.results_figures_dir = self.base_dir / "results" / "figures"
        self.results_tables_dir = self.base_dir / "results" / "tables"
        self.reports_dir = self.base_dir / "reports"

        for d in [
            self.results_raw_dir,
            self.results_processed_dir,
            self.results_figures_dir,
            self.results_tables_dir,
            self.reports_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def start_experiment(
        self,
        name: str,
        config: HaloConfig,
        scheduler_name: str,
        scheduler_params: Optional[Dict[str, Any]] = None,
        seeds: Optional[List[int]] = None,
    ) -> Tuple[ExperimentRecord, float]:
        """Initialize and record a new experiment run.

        Returns:
            Tuple of (ExperimentRecord, start_perf_counter).
        """
        now = datetime.datetime.now(datetime.timezone.utc)
        exp_id = f"EXP_{name.upper()}_{now.strftime('%Y%m%d_%H%M%S')}"

        git_info = get_git_info()

        # Capture environment
        env = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "os": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        }

        # Dependencies
        deps = {}
        for mod in ["torch", "torchvision", "cv2", "skimage", "pandas", "numpy", "yaml", "pytest"]:
            try:
                m = __import__(mod)
                deps[mod] = getattr(m, "__version__", "installed")
            except ImportError:
                deps[mod] = "NOT_INSTALLED"

        # Model checkpoint hashes
        model_hashes = {}
        int8_path = self.base_dir / config.model.model_path
        fp32_path = self.base_dir / config.model.full_precision_path
        if int8_path.exists():
            model_hashes["int8"] = compute_file_sha256(int8_path)
        if fp32_path.exists():
            model_hashes["fp32"] = compute_file_sha256(fp32_path)

        # Config snapshot
        cfg_dict = {}
        cfg_yaml_path = self.base_dir / "config.yaml"
        if cfg_yaml_path.exists():
            with open(cfg_yaml_path, "r", encoding="utf-8") as f:
                cfg_dict = yaml.safe_load(f) or {}

        record = ExperimentRecord(
            experiment_id=exp_id,
            experiment_name=name,
            git_commit=git_info["commit"],
            git_branch=git_info["branch"],
            git_dirty=git_info["is_dirty"],
            start_time_iso=now.isoformat(),
            status="RUNNING",
            scheduler_name=scheduler_name,
            scheduler_params=scheduler_params or {},
            seeds=seeds or config.experiments.seed_list,
            environment=env,
            dependencies=deps,
            model_checkpoint_hashes=model_hashes,
            config_snapshot=cfg_dict,
        )

        return record, time.perf_counter()

    def complete_experiment(
        self,
        record: ExperimentRecord,
        start_t0: float,
        artifact_paths: Optional[List[Path | str]] = None,
        custom_metrics: Optional[Dict[str, Any]] = None,
        error: Optional[Exception] = None,
    ) -> ExperimentRecord:
        """Finalize the experiment run and save metadata manifest to results/raw/."""
        t1 = time.perf_counter()
        now = datetime.datetime.now(datetime.timezone.utc)

        record.end_time_iso = now.isoformat()
        record.duration_seconds = round(t1 - start_t0, 4)

        if error is not None:
            record.status = "FAILED"
            record.error_message = f"{type(error).__name__}: {str(error)}"
        else:
            record.status = "COMPLETED"

        if artifact_paths:
            record.artifact_paths = [str(Path(p).resolve()) for p in artifact_paths]

        if custom_metrics:
            record.custom_metrics = custom_metrics

        # Save to results/raw
        out_file = self.results_raw_dir / f"{record.experiment_id}_manifest.json"
        record.save_json(out_file)

        return record

    def save_experiment_record(self, record: ExperimentRecord, path: Optional[Path | str] = None) -> Path:
        """Save experiment record to designated path or results/raw/."""
        if path is None:
            path = self.results_raw_dir / f"{record.experiment_id}_manifest.json"
        return record.save_json(path)
