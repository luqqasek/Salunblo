import pytest
import torch

from salunblo.training.base import export_population
from salunblo.training.io import digest


def test_resume_preserves_original_serialization(tmp_path):
    path = tmp_path / "population.pt"
    state = {"weight": torch.arange(4).float()}
    torch.save(state, path)  # Original filename-based serialization.
    before = digest(path)
    export_population(path, state)
    assert digest(path) == before


def test_export_rejects_different_weights_without_overwriting(tmp_path):
    path = tmp_path / "population.pt"
    export_population(path, {"weight": torch.ones(4)})
    before = digest(path)
    with pytest.raises(ValueError, match="Stale population export"):
        export_population(path, {"weight": torch.zeros(4)})
    assert digest(path) == before
