"""Versioned local/Hugging Face artifact resolution, without executing Hub code."""

import hashlib
import json
import os
from pathlib import Path

from ._download import fetch_verified as fetch_verified, sha256 as sha256

# Default Hugging Face repository; weights are resolved lazily on first use.
DEFAULT_MODEL_ID = "luqqasek/Salunblo"
DEFAULT_REVISION = "d7015d34c01fad835ce109c7875f89831f99f4b9"


# Original author-hosted artifacts for composition156. CLIP is a TorchScript
# archive containing both encoders; Salunblo uses only the visual trunk.
_EXTERNAL = {
    "deepgaze.pt": (
        "https://github.com/matthias-k/DeepGaze/releases/download/v1.2.0/deepgazemsdb.pth",
        "52b47112035744ed0da95593fc82564676e3da536310face074ed25de6eee6c7",
    ),
    "centerbias.npy": (
        "https://github.com/matthias-k/DeepGaze/releases/download/v1.0.0/centerbias_mit1003.npy",
        "051645b7da47884c138e81f28a4afbadd99b6c3262eaf086434a9626e3578be9",
    ),
    "dino.pt": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    ),
    "clip_visual.pt": (
        "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c/RN50x64.pt",
        "be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c",
    ),
}
_CLIP_EXPORT_HASHES = {
    "baef1a5488ceda092f581143a453c486dfc0277118c854fd4b7a427902f450da",
    "e0dde20b4f9480aab4cf7ea4a8af2c18a87aefc988b0ef43780da2a8232821db",
}


def _hub_call(function, *args, **kwargs):
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    try:
        return function(*args, **kwargs)
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            "Model files are unavailable in the local cache. Authenticate with "
            "Hugging Face and download once with local_files_only=False."
        ) from error
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", None)
        if status in (401, 403, 404):
            raise PermissionError(
                "Cannot access the model repository or file. Check model_id and "
                "revision, and authenticate with a Hugging Face token with read access."
            ) from error
        raise


def _resolve_external(root, manifest, cache_dir, local_files_only):
    external = {}
    for name, (url, digest) in _EXTERNAL.items():
        export_hashes = _CLIP_EXPORT_HASHES if name == "clip_visual.pt" else {digest}
        if manifest["files"].get(name) in export_hashes and not (root / name).is_file():
            filename = "RN50x64.pt" if name == "clip_visual.pt" else name
            external[name] = fetch_verified(
                url, digest, filename, cache_dir, local_files_only
            )
    return external


def _read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format_version") != 1
        or manifest.get("architecture") != "composition156"
    ):
        raise ValueError("Unsupported Salunblo model bundle")
    required = {
        "population.pt",
        "head.pt",
        "pca.pt",
        "initializers.pt",
        "centers.json",
        "dino.pt",
        "clip_visual.pt",
        "deepgaze.pt",
        "centerbias.npy",
    }
    if (
        not isinstance(manifest.get("files"), dict)
        or set(manifest["files"]) != required
    ):
        raise ValueError("Weight bundle has an incomplete or unexpected artifact list")
    return manifest


def resolve(
    weights_path=None,
    model_id=None,
    revision=None,
    cache_dir=None,
    local_files_only=False,
):
    external = {}
    if weights_path is not None:
        root = Path(weights_path)
    else:
        model_id = model_id or os.environ.get("SALUNBLO_MODEL_ID") or DEFAULT_MODEL_ID
        if model_id == DEFAULT_MODEL_ID and revision is None:
            revision = DEFAULT_REVISION
        from huggingface_hub import hf_hub_download, snapshot_download

        manifest_path = Path(
            _hub_call(
                hf_hub_download,
                model_id,
                "manifest.json",
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
        # Resolve main once, so manifest and weights cannot come from different commits.
        commit = manifest_path.parent.name
        if len(commit) != 40:
            commit = revision
        manifest = _read_manifest(manifest_path)
        # Reuse a complete snapshot without starting a download.
        # Cached files still pass checksum verification below.
        root = manifest_path.parent
        external = _resolve_external(root, manifest, cache_dir, local_files_only)
        bundled = set(manifest["files"]) - external.keys()
        if not all((root / name).is_file() for name in bundled):
            root = Path(
                _hub_call(
                    snapshot_download,
                    model_id,
                    revision=commit,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    allow_patterns=["manifest.json", *bundled],
                )
            )
    if weights_path is not None:
        manifest = _read_manifest(root / "manifest.json")
        external = _resolve_external(root, manifest, cache_dir, local_files_only)
    for name, digest in manifest["files"].items():
        if name not in external and sha256(root / name) != digest:
            raise ValueError("Weight checksum mismatch: " + name)
    fingerprint = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    if external:
        manifest = dict(manifest, resolved_external=external)
    return root, manifest, fingerprint
