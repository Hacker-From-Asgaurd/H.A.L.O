"""Pytest configuration and checkpoint integrity tracking."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

import pytest


def _hash_models_dir() -> Dict[str, str]:
    models_dir = Path(__file__).resolve().parent.parent / "models"
    hashes: Dict[str, str] = {}
    if not models_dir.exists():
        return hashes
    for pt_file in sorted(models_dir.glob("*.pt")):
        h = hashlib.sha256()
        with open(pt_file, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        hashes[pt_file.name] = h.hexdigest()
    return hashes


INITIAL_MODEL_HASHES: Dict[str, str] = _hash_models_dir()


@pytest.fixture(scope="session")
def initial_model_hashes() -> Dict[str, str]:
    """Return SHA-256 hashes of models/*.pt recorded at test session startup."""
    return dict(INITIAL_MODEL_HASHES)
