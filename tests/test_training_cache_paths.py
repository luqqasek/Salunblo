import pytest
import torch
from PIL import Image

from salunblo._provider import Provider
from salunblo.training.artifacts import DiskProvider


@pytest.mark.parametrize("kind", ["scales", "asset"])
def test_disk_cache_roundtrip_with_long_windows_path(tmp_path, monkeypatch, kind):
    # The directory itself fits MAX_PATH; adding hashes/temp suffix exceeds it.
    root = tmp_path.resolve()
    disk = root / ("d" * max(1, 185 - len(str(root)) - 1))
    monkeypatch.setattr(Provider, "__init__", lambda self: None)
    provider = DiskProvider(cache_dir=disk.parent, signature=disk.name)
    provider.images = {"one": Image.new("RGB", (8, 8))}
    value = torch.arange(6).reshape(2, 3).float()
    expected = value if kind == "scales" else {"x": value}
    provider.cached(kind, "one", lambda: expected)

    def fail():
        raise AssertionError("Cache should be read without recomputing")

    actual = provider.cached(kind, "one", fail)
    if kind == "asset":
        actual = actual["x"]
    assert torch.equal(actual, value)


def test_long_profile_cache_roundtrip(tmp_path, monkeypatch):
    import numpy as np

    root = tmp_path.resolve()
    disk = root / ("d" * max(1, 185 - len(str(root)) - 1))
    monkeypatch.setattr(Provider, "__init__", lambda self: None)
    provider = DiskProvider(cache_dir=disk.parent, signature=disk.name)
    provider.points = {"one": np.array([[0.2, 0.3]])}
    provider.images = {"one": Image.new("RGB", (8, 8))}
    provider.config = {}
    provider.initializers = []
    provider.locals = {}
    expected = {"weights": torch.arange(3)}
    monkeypatch.setattr(Provider, "fit_local", lambda self, keys: expected)
    provider.fit_local(["one"])
    monkeypatch.setattr(Provider, "fit_local", lambda *args: pytest.fail("Cache miss"))
    assert torch.equal(provider.fit_local(["one"])["weights"], expected["weights"])
