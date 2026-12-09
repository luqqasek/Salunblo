import hashlib
import json
import pytest
from salunblo._weights import resolve


@pytest.mark.parametrize(
    "explicit,environment,expected",
    [
        (None, None, "luqqasek/Salunblo"),
        (None, "team/alternate", "team/alternate"),
        ("team/pinned", "team/alternate", "team/pinned"),
    ],
)
def test_repository_selection_reaches_hub(
    tmp_path, monkeypatch, explicit, environment, expected
):
    import huggingface_hub as hub

    root = tmp_path / "snapshots" / ("c" * 40)
    bundle(root)
    if environment is None:
        monkeypatch.delenv("SALUNBLO_MODEL_ID", raising=False)
    else:
        monkeypatch.setenv("SALUNBLO_MODEL_ID", environment)

    def download(repo, filename, **kwargs):
        from salunblo._weights import DEFAULT_MODEL_ID, DEFAULT_REVISION

        assert kwargs["revision"] == (
            DEFAULT_REVISION if repo == DEFAULT_MODEL_ID else None
        )
        assert repo == expected
        assert filename == "manifest.json"
        return str(root / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert resolve(model_id=explicit)[0] == root


def bundle(path):
    path.mkdir(parents=True)
    names = [
        "population.pt",
        "head.pt",
        "pca.pt",
        "initializers.pt",
        "centers.json",
        "dino.pt",
        "clip_visual.pt",
        "deepgaze.pt",
        "centerbias.npy",
    ]
    files = {}
    for name in names:
        data = name.encode()
        (path / name).write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
    (path / "manifest.json").write_text(
        json.dumps(dict(format_version=1, architecture="composition156", files=files))
    )


def test_local_bundle_integrity(tmp_path):
    root = tmp_path / "weights"
    bundle(root)
    resolved, metadata, identity = resolve(weights_path=root)
    assert resolved == root and len(identity) == 64
    (root / "head.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        resolve(weights_path=root)


def test_hub_manifest_and_weights_use_same_commit(tmp_path, monkeypatch):
    import huggingface_hub as hub

    root = tmp_path / "snapshots" / ("a" * 40)
    bundle(root)
    head = (root / "head.pt").read_bytes()
    (root / "head.pt").unlink()
    calls = []

    def download(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        return str(root / filename)

    def snapshot(repo, **kwargs):
        assert kwargs["revision"] == "a" * 40
        assert kwargs["local_files_only"] is True
        assert "head.pt" in kwargs["allow_patterns"]
        calls.append((repo, "snapshot", kwargs))
        (root / "head.pt").write_bytes(head)
        return str(root)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    resolved, _, _ = resolve(
        model_id="owner/model", revision="main", local_files_only=True
    )
    assert resolved == root and calls[0][2]["revision"] == "main"
    assert len(calls) == 2


def test_complete_cache_skips_download_bars_but_checks_integrity(
    tmp_path, monkeypatch, capsys
):
    import huggingface_hub as hub

    root = tmp_path / "snapshots" / ("b" * 40)
    bundle(root)
    monkeypatch.setattr(
        hub, "hf_hub_download", lambda *args, **kwargs: str(root / "manifest.json")
    )

    def snapshot(*args, **kwargs):
        pytest.fail("Complete cache must not start snapshot download progress")

    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    resolved, _, _ = resolve(model_id="owner/model")
    assert resolved == root
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    (root / "head.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        resolve(model_id="owner/model")


def test_missing_offline_cache_has_actionable_error(monkeypatch):
    import huggingface_hub as hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(*args, **kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(hub, "hf_hub_download", missing)
    with pytest.raises(FileNotFoundError, match="local_files_only=False"):
        resolve(local_files_only=True)


def test_external_weight_verified_before_offline_reuse(tmp_path):
    from salunblo._weights import fetch_verified

    upstream = tmp_path / "source"
    upstream.write_bytes(b"author weights")
    digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    args = (upstream.as_uri(), digest, "weights.pt", tmp_path / "cache")
    path = fetch_verified(*args, offline=False)
    upstream.unlink()
    assert fetch_verified(*args, offline=True) == path
    path.write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError, match="offline"):
        fetch_verified(*args, offline=True)


def test_wrong_upstream_bytes_are_never_committed(tmp_path):
    from salunblo._weights import fetch_verified

    upstream = tmp_path / "source"
    upstream.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        fetch_verified(
            upstream.as_uri(), "0" * 64, "weights.pt", tmp_path / "cache", False
        )
    assert not list((tmp_path / "cache").rglob("weights.pt"))


@pytest.mark.parametrize(
    "metadata",
    [
        [],
        None,
        {"format_version": 1, "architecture": "composition156"},
        {"format_version": 1, "architecture": "composition156", "files": []},
    ],
)
def test_malformed_manifest_has_actionable_error(tmp_path, metadata):
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="bundle|manifest|artifact"):
        resolve(weights_path=tmp_path, local_files_only=True)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_hub_access_error_explains_authentication(monkeypatch, status):
    import huggingface_hub as hub
    from huggingface_hub.errors import HfHubHTTPError
    from types import SimpleNamespace

    def denied(*args, **kwargs):
        response = SimpleNamespace(status_code=status, headers={}, request=None)
        error = HfHubHTTPError("Access denied", response=response)
        raise error

    monkeypatch.setattr(hub, "hf_hub_download", denied)
    with pytest.raises(PermissionError, match="token with read access"):
        resolve()
