"""Exercise the actual calibration dependency path, without loading image networks."""

import builtins
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from salunblo._provider import Provider


def test_bandwidth_matches_reference_for_mixed_aspect_ratios():
    from salunblo._bandwidth import fixation_bandwidth

    sizes = [(120, 60), (70, 100), (80, 80), (40, 90)]
    counts = [5, 19, 11, 4]
    rng = np.random.default_rng(42)
    points = np.concatenate(
        [
            rng.uniform(0.1, 0.9, (count, 2)) * [width, height]
            for (height, width), count in zip(sizes, counts)
        ]
    )
    fixations = SimpleNamespace(
        x=points[:, 0], y=points[:, 1], n=np.repeat(np.arange(len(sizes)), counts)
    )
    bandwidth = fixation_bandwidth(SimpleNamespace(sizes=sizes), fixations)
    # Measured with the original helper on the same pixel coordinates.
    assert bandwidth == pytest.approx(0.15454170259802746, rel=1e-6)


@pytest.mark.parametrize("warning_category", [DeprecationWarning, UserWarning])
def test_pkg_resources_warning_categories_are_scoped(monkeypatch, warning_category):
    original_import = builtins.__import__

    class ImportFinished(Exception):
        pass

    def import_with_deprecation(name, *args, **kwargs):
        if name == "pysaliency":
            # Older setuptools emits DeprecationWarning; newer versions emit
            # UserWarning. Exercise both even if pysaliency is already imported.
            for message in (
                "pkg_resources is deprecated as an API. See setuptools docs.",
                "unrelated import warning",
            ):
                warnings.warn_explicit(
                    message,
                    warning_category,
                    "matlab_models.py",
                    5,
                    module="pysaliency.external_models.matlab_models",
                )
            # Stop before importing dependencies; the real import is exercised
            # separately below, without a hook changing warnings' stack levels.
            raise ImportFinished
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_deprecation)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ImportFinished):
            object.__new__(Provider)._priors([])
        assert [str(w.message) for w in caught] == ["unrelated import warning"]
        warnings.warn("pkg_resources is deprecated as an API.", warning_category)
        assert len(caught) == 2  # Filtering must not leak beyond the import.


def test_support_only_priors_work_in_fresh_install():
    provider = object.__new__(Provider)
    keys = ["a", "b", "c", "d"]
    provider.images = {
        key: Image.new("RGB", (80, 64), color=(i * 40, 0, 0))
        for i, key in enumerate(keys)
    }
    provider.points = {
        key: np.array(
            [[0.1 + i * 0.18, 0.2], [0.2 + i * 0.15, 0.4], [0.25 + i * 0.12, 0.6]]
        )
        for i, key in enumerate(keys)
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        leave_one_out, priors = provider._priors(keys)
        warnings.warn("unrelated calibration warning", UserWarning)
    assert not any(
        "pkg_resources is deprecated as an API" in str(w.message) for w in caught
    )
    assert any("unrelated calibration warning" in str(w.message) for w in caught)
    assert len(leave_one_out) == 4
    for density in leave_one_out + list(priors.values()):
        assert np.isfinite(density).all()
        assert (density > 0).all()
        np.testing.assert_allclose(density.sum(dtype=np.float64), 1.0, atol=1e-6)
    assert priors["96"].shape == (96, 96)
    assert priors["192"].shape == (192, 192)
    assert not np.allclose(leave_one_out[0], priors["96"])
