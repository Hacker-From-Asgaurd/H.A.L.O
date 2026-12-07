"""Verify shipped model checkpoints are never mutated by the test suite."""

from __future__ import annotations

from tests.conftest import _hash_models_dir


def test_shipped_model_checkpoints_unchanged_after_tests(initial_model_hashes):
    """Assert models/*.pt SHA-256 hashes match the pre-pytest snapshot."""
    assert len(initial_model_hashes) > 0, "Expected shipped checkpoints in models/*.pt"
    current_hashes = _hash_models_dir()
    assert current_hashes == initial_model_hashes, (
        f"models/*.pt modified during pytest! Before={initial_model_hashes}, After={current_hashes}"
    )
