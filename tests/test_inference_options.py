"""Prediction equivalence, minimal feature extraction, and viewing-geometry settings."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from salunblo import Salunblo, UserProfile
from salunblo._math import BiasParameters
from salunblo._networks import Population, deep_density
from salunblo._provider import Provider
from salunblo.training.artifacts import DiskProvider


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, None, "invalid", True])
def test_invalid_geometry_rejected_without_loading_weights(value):
    with pytest.raises(ValueError, match="pixel_per_dva"):
        Salunblo(weights_path="missing", pixel_per_dva=value)


@pytest.mark.parametrize("size", [(80, 64), (2048, 1024)])
@pytest.mark.parametrize("value", [35.0, 21.75])
def test_geometry_is_passed_unchanged_after_resizing(size, value):
    calls = []

    def network(image, center, *, pixel_per_dva, dataset):
        calls.append(pixel_per_dva)
        assert max(image.shape[-2:]) <= 1024
        return center

    result = deep_density(
        network, Image.new("RGB", size), np.zeros((8, 8)), "cpu", pixel_per_dva=value
    )
    assert calls == [value]
    assert result.shape == size[::-1] and torch.isfinite(result).all()


def test_provider_passes_geometry_to_deepgaze(monkeypatch):
    calls = []

    def density(*args, pixel_per_dva):
        calls.append(pixel_per_dva)
        return torch.zeros(8, 8)

    monkeypatch.setattr("salunblo._provider.deep_density", density)
    p = Provider(
        (None, None, None), {}, [], None, {"scales": [384]}, "cpu", pixel_per_dva=21.75
    )
    p.add("screen", Image.new("RGB", (8, 8)))
    p.deep_native("screen")
    assert calls == [21.75]


def test_profile_records_geometry_and_preserves_legacy_default(tmp_path):
    model = Salunblo(pixel_per_dva=21.75)
    model._load = lambda: None
    model.model_fingerprint = "bundle"
    model._provider = SimpleNamespace(
        clear=lambda: None,
        add=lambda *args: None,
        asset=lambda key: None,
        fit_local=lambda keys: {},
    )
    model._composition = SimpleNamespace(
        centers={"pooled": []},
        calibrate=lambda *args: dict(profile={}, memory={}, extra={}),
        predict=lambda *args, **kwargs: torch.full((8, 8), -np.log(64)),
    )
    images = [Image.new("RGB", (8, 8), (i, 0, 0)) for i in range(8)]
    profile = model.create_profile(images, [[[1, 1]]] * 8, progress=False)
    path = tmp_path / "person.npz"
    profile.save(path)
    restored = UserProfile.load(path)
    assert restored.state["pixel_per_dva"] == 21.75
    query = Image.new("RGB", (8, 8), (99, 0, 0))
    assert np.isclose(model.predict(query, restored).sum(), 1)
    default = Salunblo(weights_path="missing")
    with pytest.raises(ValueError, match="pixel_per_dva"):
        default.predict(query, restored)
    assert default._provider is None
    legacy = UserProfile(dict(profile=None, memory=None, extra=None), "bundle")
    with pytest.raises(ValueError, match="pixel_per_dva"):
        model.predict(query, legacy)
    default._load = lambda: None
    default.model_fingerprint = "bundle"
    default._provider, default._composition = model._provider, model._composition
    assert np.isclose(default.predict(query, legacy).sum(), 1)
    with pytest.raises(AttributeError):
        model.pixel_per_dva = 35


def test_reference_only_prediction_matches_all_scales_and_preserves_personal_path():
    torch.manual_seed(121)
    torch.set_num_threads(2)
    population = Population().eval().requires_grad_(False)
    scales = [128, 384, 512]
    p = Provider((population, None, None), {}, [], None, {"scales": scales}, "cpu")
    im = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, (47, 83, 3), dtype=np.uint8)
    )
    p.add("query", im)
    inputs = []
    handle = population.backbone.conv1.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].shape[-1])
    )
    try:
        with torch.no_grad():
            full = population.features(im, scales, "cpu")[None]
            expected = population.logits(full, [p.boxes["query"]], 1, None, 96)
            inputs.clear()
            actual = p.logits(["query"], None, 96)
            assert inputs == [384]
            assert torch.equal(actual, expected)
            assert torch.equal(p.logits(["query"], None, 96), expected)
            assert inputs == [384]  # Reference-only cache hit.
            params = BiasParameters("D", len(scales), 1)
            personal_expected = population.logits(
                full, [p.boxes["query"]], 1, params, 96
            )
            inputs.clear()
            assert torch.equal(p.logits(["query"], params, 96), personal_expected)
            assert inputs == scales
            inputs.clear()
            assert torch.equal(p.logits(["query"], None, 96), expected)
            assert not inputs  # Reuse an already-computed full tensor.
    finally:
        handle.remove()


def test_disk_reference_cache_reuses_full_scales_and_tracks_image_content(
    tmp_path, monkeypatch
):
    calls = []

    def features(image, scales, device):
        calls.append(scales)
        return torch.tensor(scales, dtype=torch.float32)[:, None]

    p = DiskProvider(
        (SimpleNamespace(features=features), None, None),
        {},
        [],
        None,
        {"scales": [128, 384]},
        "cpu",
        cache_dir=tmp_path,
        signature="run",
    )
    im = Image.new("RGB", (8, 8))
    p.add("one", im)
    assert p.reference_features("one").item() == 384
    p.clear()
    p.add("two", im)
    assert p.reference_features("two").item() == 384 and calls == [[384]]
    p.add("full", Image.new("RGB", (8, 8), (10, 0, 0)))
    p.scale_features("full")
    assert p.reference_features("full").item() == 384
    assert calls == [[384], [128, 384]]
    p.config = {}
    monkeypatch.setattr(
        Provider, "fit_local", lambda *args: {"weights": torch.tensor([len(calls)])}
    )
    p.add("one", im)
    p.points["one"] = np.array([[0.2, 0.3]])
    p.fit_local(["one"])
    p.images["one"] = Image.new("RGB", (8, 8), (20, 0, 0))
    p.fit_local(["one"])
    assert len(list(p.disk.glob("profile-*.pt"))) == 2
