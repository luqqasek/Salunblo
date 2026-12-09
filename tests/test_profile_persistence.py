import json

import numpy as np
import pytest

from salunblo import UserProfile


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_failed_save_preserves_previous_profile(tmp_path, monkeypatch, failure):
    path = tmp_path / "person.npz"
    UserProfile({"values": np.array([1.0])}, "old").save(path)
    original = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(
        "numpy.savez_compressed" if failure == "write" else "os.replace", fail
    )
    with pytest.raises(OSError, match="storage failure"):
        UserProfile({"values": np.array([2.0])}, "new").save(path)
    assert path.read_bytes() == original
    assert UserProfile.load(path).model_id == "old"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "values",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array(["text"]),
        np.array([object()], dtype=object),
    ],
)
def test_invalid_arrays_rejected_before_overwrite(tmp_path, values):
    path = tmp_path / "person.npz"
    UserProfile({}, "old").save(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="numerical arrays"):
        UserProfile({"nested": [{"values": values}]}, "new").save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("state,hashes", [([], []), ({}, [123])])
def test_save_and_load_share_metadata_rules(tmp_path, state, hashes):
    path = tmp_path / "person.npz"
    with pytest.raises(ValueError, match="metadata"):
        UserProfile(state, "model", hashes).save(path)
    assert not path.exists()


def test_successful_save_replaces_profile(tmp_path):
    path = tmp_path / "person.npz"
    UserProfile({}, "old").save(path)
    UserProfile({"values": np.array([3.0])}, "new").save(path)
    restored = UserProfile.load(path)
    assert restored.model_id == "new"
    np.testing.assert_array_equal(restored.state["values"], [3.0])
    assert list(tmp_path.iterdir()) == [path]


def test_nonfinite_json_scalar_is_rejected(tmp_path):
    path = tmp_path / "person.npz"
    meta = dict(version=1, model_id="model", image_hashes=[], state={"x": float("nan")})
    np.savez(path, metadata=np.array(json.dumps(meta)))
    with pytest.raises(ValueError, match="metadata"):
        UserProfile.load(path)
