from types import SimpleNamespace

import torch
from PIL import Image

from salunblo._provider import Provider
from salunblo.training.artifacts import DiskProvider


def test_head_inputs_match_full_assets_without_deepgaze():
    p = Provider.__new__(Provider)
    p.device = "cpu"
    p.images = {"a": Image.new("RGB", (20, 12))}
    p.assets = {}
    rng = torch.Generator().manual_seed(7)
    tokens = torch.randn(1, 784, 768, generator=rng)
    p.dino = SimpleNamespace(forward_features=lambda x: {"x_norm_patchtokens": tokens})
    p.pca = {"mean": torch.zeros(768), "projection": torch.eye(768)[:, :256]}
    p.logits = lambda *args: torch.zeros(1, 96, 96)

    def fail(key):
        raise AssertionError("Head preparation must not run DeepGaze")

    p.deep_native = fail
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        semantic = p.semantic_asset("a")
        p.deep_native = lambda key: torch.zeros(12, 20)
        full = p.asset("a")
    finally:
        torch.set_num_threads(threads)
    assert set(full) == {"features", "x", "base", "deep", "detail"}
    for key in semantic:
        assert torch.equal(semantic[key], full[key])


def test_disk_semantics_reused_for_full_asset_and_existing_full_cache(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Provider, "__init__", lambda self: None)
    p = DiskProvider(cache_dir=tmp_path, signature="run")
    p.device = "cpu"
    p.images = {"a": Image.new("RGB", (20, 12))}
    p.assets = {}
    p.deep_native = lambda key: torch.zeros(12, 20)
    expected = dict(
        features=torch.ones(256, 24, 24),
        x=torch.ones(89, 24, 24),
        base=torch.zeros(96, 96),
    )
    monkeypatch.setattr(Provider, "semantic_asset", lambda self, key: expected.copy())
    p.semantic_asset("a")

    def fail(*args):
        raise AssertionError("Cached DINO features must not be recomputed")

    monkeypatch.setattr(Provider, "semantic_asset", fail)
    full = p.asset("a")  # Reuses semantic cache when adding DeepGaze/detail.
    for path in p.disk.glob("semantic-*.npz"):
        path.unlink()
    p.deep_native = fail
    semantic = p.semantic_asset("a")  # Old full caches also remain usable.
    for key in expected:
        assert torch.equal(semantic[key], full[key])
