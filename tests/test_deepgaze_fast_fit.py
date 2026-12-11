"""Differential checks against the pinned multiscale feature implementation."""

from importlib import import_module
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]


class CountingBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.gain = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)

    def forward(self, image):
        self.calls += 1
        return [image[:, :2] * self.gain, image[:, 2:] + 1]


def features():
    from salunblo._deepgaze import _package, archive_path

    try:
        archive = archive_path(offline=True)
    except FileNotFoundError:
        pytest.skip("Pinned upstream archive is not cached")
    module = import_module(_package(archive) + ".deepgazemsdb")
    value = module._MultiScaleBackbone(CountingBackbone(), 2, 1, [35.0], [8])
    value.eval()
    return value


def test_repeated_support_does_not_repeat_frozen_backbone():
    module = features()
    image = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8)
    try:
        from deepgaze_fast_fit import FeatureCache
    except ModuleNotFoundError:
        FeatureCache = None
    if FeatureCache is not None:
        FeatureCache(module, max_bytes=1024**2)
    first = module(image, torch.tensor([0]), [35.0])
    calls = module.backbone.calls
    second = module(image.clone(), torch.tensor([0]), [35.0])
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert module.backbone.calls == calls, (
        "Repeated support images rerun the frozen backbone"
    )


def test_cache_preserves_outputs_gradients_and_optimizer_updates():
    from deepgaze_fast_fit import FeatureCache

    original, cached = features(), features()
    cached.load_state_dict(original.state_dict())
    cache = FeatureCache(cached, 1024**2)
    image = torch.arange(192, dtype=torch.float32).reshape(1, 3, 8, 8) / 192
    optimizers = [torch.optim.Adam(m.parameters(), lr=0.01) for m in (original, cached)]
    for step in range(3):
        outputs = []
        for module, optimizer in zip((original, cached), optimizers):
            optimizer.zero_grad()
            output = module(image, torch.tensor([0]), [35.0])
            output.square().sum().backward()
            outputs.append(output)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        for a, b in zip(original.parameters(), cached.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        for optimizer in optimizers:
            optimizer.step()
        for a, b in zip(original.parameters(), cached.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert (
        cache.hits == 4 and original.backbone.calls == 6 and cached.backbone.calls == 2
    )


def test_cache_separates_pixels_and_geometry_and_obeys_ram_budget():
    from deepgaze_fast_fit import FeatureCache

    module = features()
    cache = FeatureCache(module, 2 * 3 * 8 * 8 * 4)
    image = torch.zeros(1, 3, 8, 8)
    a = module(image, torch.tensor([0]), [35.0])
    assert cache.bytes <= cache.max_bytes
    b = module(image + 1, torch.tensor([0]), [35.0])
    assert not torch.equal(a, b)
    count = module.backbone.calls
    module(image, torch.tensor([0]), [35.0])
    assert (
        module.backbone.calls == count
    )  # Admission is stable rather than cyclic eviction.
    module(image, torch.tensor([0]), [17.5])
    assert module.backbone.calls > count
    assert cache.bytes <= cache.max_bytes and cache.bypasses > 0
    cache.clear()
    assert cache.bytes == 0
    count = module.backbone.calls
    module(image, torch.tensor([0]), [35.0])
    assert module.backbone.calls == count + 2


def test_cache_rejects_trainable_backbones():
    from deepgaze_fast_fit import FeatureCache

    module = features()
    module.backbone.gain.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        FeatureCache(module, 1024)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Module()
        self.features.backbone = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 1)

    def head_state_dict(self):
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith("features.backbone.")
        }


class TinyWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


def test_compact_checkpoint_loads_old_full_state_and_new_head_state():
    from deepgaze_fast_fit import compact_wrapper

    model, target = TinyModel(), TinyModel()
    wrapper = compact_wrapper(TinyWrapper)(target)
    wrapper.load_state_dict(model.state_dict())
    for a, b in zip(model.parameters(), target.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    state = wrapper.state_dict()
    assert set(state) == {"head.weight", "head.bias"}
    fresh = TinyModel()
    backbone = fresh.features.backbone.weight.clone()
    compact_wrapper(TinyWrapper)(fresh).load_state_dict(state)
    torch.testing.assert_close(backbone, fresh.features.backbone.weight, rtol=0, atol=0)
    torch.testing.assert_close(model.head.weight, fresh.head.weight, rtol=0, atol=0)
    with pytest.raises(ValueError):
        wrapper.load_state_dict({"head.bias": state["head.bias"]})
