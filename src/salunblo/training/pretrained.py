"""Download and verify pretrained components from their authors."""

from pathlib import Path
import torch
from .io import digest, save, read
from .engine import atomic_torch

SOURCES = {
    "dino.pt": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "deepgaze.pt": "https://github.com/matthias-k/DeepGaze/releases/download/v1.2.0/deepgazemsdb.pth",
    "centerbias.npy": "https://github.com/matthias-k/DeepGaze/releases/download/v1.0.0/centerbias_mit1003.npy",
    "clip_raw.pt": "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c/RN50x64.pt",
}


def prepare(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    metadata = (
        read(folder / "sources.json") if (folder / "sources.json").exists() else {}
    )
    for name, url in SOURCES.items():
        path = folder / name
        if (
            name == "clip_raw.pt"
            and (folder / "clip_visual.pt").exists()
            and "clip_visual.pt" in metadata
        ):
            if (
                digest(folder / "clip_visual.pt")
                != metadata["clip_visual.pt"]["sha256"]
            ):
                raise ValueError("Changed CLIP weights")
            continue
        if path.exists():
            if name not in metadata or digest(path) != metadata[name]["sha256"]:
                raise ValueError("Unverified existing upstream file: " + name)
        else:
            tmp = path.with_suffix(".part")
            torch.hub.download_url_to_file(url, str(tmp), progress=True)
            if name == "clip_raw.pt" and digest(tmp) != url.split("/")[-2]:
                raise ValueError("Official CLIP checksum failed")
            tmp.replace(path)
            metadata[name] = dict(url=url, sha256=digest(path))
            save(folder / "sources.json", metadata)
        if name == "clip_raw.pt":
            model = torch.jit.load(str(path), map_location="cpu")
            state = model.state_dict()
            visual = {
                k[len("visual.") :]: v.float()
                for k, v in state.items()
                if k.startswith("visual.") and not k.startswith("visual.attnpool.")
            }
            atomic_torch(folder / "clip_visual.pt", visual)
            metadata["clip_visual.pt"] = dict(
                url=url,
                source_sha256=digest(path),
                sha256=digest(folder / "clip_visual.pt"),
            )
            save(folder / "sources.json", metadata)
            del model, state, visual
            path.unlink()  # This temporary upstream archive is reconstructible from its pinned URL/hash.
    return metadata


def dino_model(folder, device):
    from .._vendor.dinov2.models.vision_transformer import vit_base

    model = vit_base(
        img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0
    )
    model.load_state_dict(
        torch.load(Path(folder) / "dino.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    return model.float().to(device).eval().requires_grad_(False)
