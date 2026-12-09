import json
import numpy as np
import pytest
from PIL import Image, ImageFilter
from salunblo import Salunblo, UserProfile, blur, visible_mask


def test_exact_area_and_stable_ties():
    heat = np.ones((10, 10))
    mask = visible_mask(heat, 20)
    assert mask.sum() == 20
    assert mask.ravel()[:20].all()
    assert not mask.ravel()[20:].any()
    assert not visible_mask(heat, 0).any()
    assert visible_mask(heat, 100).all()


def test_blur_preserves_selected_pixels():
    pixels = np.random.default_rng(3).integers(0, 256, (10, 10, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    heat = np.arange(100).reshape(10, 10)
    mask = visible_mask(heat, 20)
    result = np.asarray(blur(image, heat, 20, radius=3))
    assert np.array_equal(result[mask], pixels[mask])
    assert np.array_equal(
        result[~mask], np.asarray(image.filter(ImageFilter.GaussianBlur(3)))[~mask]
    )


@pytest.mark.parametrize("percent", [-1, 101, np.nan, np.inf])
def test_bad_percent(percent):
    with pytest.raises(ValueError):
        visible_mask(np.ones((2, 3)), percent)


def test_bad_heatmap_shape():
    with pytest.raises(ValueError, match="shape"):
        blur(Image.new("RGB", (10, 20)), np.ones((10, 20)))


def test_profile_pickle_free_roundtrip(tmp_path):
    import torch

    original = UserProfile(
        {
            "memory": {"keys": torch.randn(3, 64), "dim": 64},
            "local": {"priors": {"96": np.ones((96, 96), dtype=np.float32)}},
        },
        "abc",
        ["imagehash"],
    )
    path = tmp_path / "person.npz"
    original.save(path)
    loaded = UserProfile.load(path)
    assert loaded.model_id == "abc" and loaded.image_hashes == ("imagehash",)
    assert torch.equal(
        loaded.to_device("cpu")["memory"]["keys"], original.state["memory"]["keys"]
    )
    with np.load(path, allow_pickle=False) as archive:
        assert all(not archive[key].dtype.hasobject for key in archive.files)


def test_no_weights_needed_for_input_errors():
    model = Salunblo(weights_path="does-not-exist")
    with pytest.raises(ValueError, match="at least 8"):
        model.create_profile([Image.new("RGB", (32, 32))], [[[1, 2]]])
    images = [Image.new("RGB", (32, 32), color=(i, 0, 0)) for i in range(8)]
    with pytest.raises(ValueError, match="inside"):
        model.create_profile(images, [[[32, 0]]] * 8)
    with pytest.raises(ValueError, match="duplicate"):
        model.create_profile([images[0]] * 8, [[[1, 2]]] * 8)
    assert model._provider is None


def test_wrong_profile_version(tmp_path):
    path = tmp_path / "future.npz"
    np.savez(path, metadata=np.array(json.dumps({"version": 2})))
    with pytest.raises(ValueError, match="version"):
        UserProfile.load(path)


@pytest.mark.parametrize(
    "metadata",
    [
        [],
        None,
        {"version": 1},
        {"version": 1, "state": [], "model_id": "abc", "image_hashes": []},
    ],
)
def test_malformed_profile_has_actionable_error(tmp_path, metadata):
    path = tmp_path / "broken.npz"
    np.savez(path, metadata=np.array(json.dumps(metadata)))
    with pytest.raises(ValueError, match="profile|Profile"):
        UserProfile.load(path)


def test_empty_image_rejected_before_weights():
    model = Salunblo(weights_path="does-not-exist")
    with pytest.raises(ValueError, match="image|Image"):
        model.predict(Image.new("RGB", (0, 10)))
    assert model._provider is None


@pytest.mark.parametrize(
    "arrays",
    [
        {},
        {"metadata": np.array("not JSON")},
        {
            "metadata": np.array(
                json.dumps(
                    dict(
                        version=1,
                        model_id="abc",
                        image_hashes=[],
                        state={"values": {"__array__": "missing"}},
                    )
                )
            )
        },
    ],
)
def test_corrupt_profile_archive_has_actionable_error(tmp_path, arrays):
    path = tmp_path / "broken.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="profile|Profile"):
        UserProfile.load(path)


def test_real_composition_core_cpu():
    import torch
    from salunblo._composition import Composition
    from salunblo._math import make_residual_model

    class Provider:
        device = torch.device("cpu")

        def local(self, key, full, excluded, native):
            return torch.zeros(13, 17)

        def deep_native(self, key):
            return torch.zeros(13, 17)

    core = Composition(
        Provider(), make_residual_model().state_dict(), {"pooled": [0.0] * 9}
    )
    p = core.predict("image", None, None, []).exp()
    assert p.shape == (13, 17)
    assert torch.allclose(p.sum(), torch.tensor(1.0))


def test_d100_profile_affects_new_image():
    import torch
    from salunblo._provider import Provider
    from salunblo._math import BiasParameters

    provider = object.__new__(Provider)
    provider.device = torch.device("cpu")
    provider.scales = [128, 384]
    provider.reference = 1
    provider.images = {"new": Image.new("RGB", (23, 31))}
    z = torch.arange(96 * 96, dtype=torch.float32).reshape(1, 96, 96) / (96 * 96)
    provider.logits = lambda keys, params, side: z.clone()
    provider.fixed_local = None
    baseline = provider.local("new", [], native=False)
    params = BiasParameters("D", 2, 1)
    with torch.no_grad():
        params.values[0] = 1.0
    provider.fixed_local = dict(
        weights=params.state_dict(), priors={"96": torch.ones(96, 96)}
    )
    personal = provider.local("new", [], native=False)
    assert not torch.allclose(personal, baseline)


@pytest.mark.parametrize("size", [(1360, 768), (4096, 1)])
def test_deep_density_resizes_large_images_and_restores_native_shape(size):
    import torch
    from salunblo._networks import deep_density

    def model(image, center_bias, **kwargs):
        assert max(image.shape[-2:]) == 1024
        assert image.shape[-2:] == center_bias.shape[-2:]
        return center_bias

    density = deep_density(model, Image.new("RGB", size), np.zeros((8, 8)), "cpu")
    assert density.shape == size[::-1]
    assert torch.isfinite(density).all()
