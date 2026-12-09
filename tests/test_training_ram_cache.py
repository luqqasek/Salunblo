import numpy as np
import torch
from PIL import Image

from salunblo._provider import Provider
from salunblo.training.artifacts import DiskProvider


def make_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(Provider, "__init__", lambda self: None)
    p = DiskProvider(cache_dir=tmp_path, signature="test")
    p.images = {str(i): Image.new("RGB", (8, 8), (i, 0, 0)) for i in range(3)}
    return p


def test_ram_cache_survives_profile_clear_without_disk_read(tmp_path, monkeypatch):
    p = make_provider(tmp_path, monkeypatch)
    p.set_ram_cache(1)
    expected = {"x": torch.arange(24).reshape(2, 3, 4).float()}
    p.cached("asset", "0", lambda: expected)
    image = p.images["0"]
    p.clear()
    p.images["other_person"] = image

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected disk read/recomputation")

    monkeypatch.setattr(np, "load", fail)
    actual = p.cached("asset", "other_person", fail)
    assert torch.equal(actual["x"], expected["x"])


def test_lru_eviction_and_zero_cache_keep_disk_results(tmp_path, monkeypatch):
    p = make_provider(tmp_path, monkeypatch)
    p.set_ram_cache(1)
    value = torch.arange(131072).float()  # 512 KiB; capacity two entries.
    for i in ("0", "1"):
        p.cached("scales", i, lambda: value)
    p.cached("scales", "0", lambda: None)  # Most recently used.
    p.cached("scales", "2", lambda: value)
    assert p.ram_bytes == 1024**2 and len(p.ram_cache) == 2
    reads = []
    original = np.load

    def counted(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "load", counted)
    assert torch.equal(p.cached("scales", "0", lambda: None), value)
    assert not reads
    assert torch.equal(p.cached("scales", "1", lambda: None), value)
    assert len(reads) == 1
    p.set_ram_cache(0)
    assert not p.ram_cache and p.ram_bytes == 0
    assert torch.equal(p.cached("scales", "1", lambda: None), value)
    assert len(reads) == 2 and not p.ram_cache


def test_oversize_entries_bypass_ram(tmp_path, monkeypatch):
    p = make_provider(tmp_path, monkeypatch)
    p.set_ram_cache(1)
    value = torch.zeros(300000)
    p.cached("scales", "0", lambda: value)
    assert p.ram_bytes == 0
    assert torch.equal(p.cached("scales", "0", lambda: None), value)
