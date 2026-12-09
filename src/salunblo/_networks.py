"""Frozen networks, restored exclusively from the selected weight bundle."""

from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from scipy.ndimage import zoom
from scipy.special import logsumexp
from ._math import letterbox


def _pool_features(x):
    # Supported older PyTorch MPS releases cannot adaptively pool non-divisible
    # sizes (e.g. 32 -> 48). Use the exact CPU operation, then return to the GPU.
    source = x.cpu() if x.device.type == "mps" else x
    return F.adaptive_avg_pool2d(source, (48, 48)).to(x.device)


class Population(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.grid = 48
        self.head = nn.Module()
        self.head.query_encoder = nn.Sequential(
            nn.Conv2d(3586, 64, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.head.refine = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU()
        )
        self.head.population = nn.Conv2d(64, 1, 1)

    @torch.no_grad()
    def features(self, image, scales, device):
        b = self.backbone
        values = []
        for size in scales:
            tensor, _ = letterbox(image, size)
            x = tensor[None].to(device)
            x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
            x = b.layer2(b.layer1(x))
            f2 = _pool_features(x)
            x = b.layer3(x)
            f3 = F.interpolate(x, (48, 48), mode="bilinear", align_corners=False)
            x = b.layer4(x)
            f4 = F.interpolate(x, (48, 48), mode="bilinear", align_corners=False)
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, 48, device=device),
                torch.linspace(-1, 1, 48, device=device),
                indexing="ij",
            )
            x = torch.cat([f2, f3, f4, torch.stack([xx, yy])[None]], 1)
            values.append(self.head.query_encoder[0](x)[0].cpu())
        return torch.stack(values)

    def logits(self, features, boxes, reference, params=None, side=96):
        x = (
            (features * params.weights()[None, :, None, None, None]).sum(1)
            if params is not None
            else features[:, reference]
        )
        x = self.head.query_encoder[1:](x)
        x = self.head.refine(
            F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        )
        z = F.interpolate(
            self.head.population(x),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        values = []
        for i, (left, top, width, height) in enumerate(boxes):
            canvas = F.interpolate(
                z[i : i + 1, None], (384, 384), mode="bilinear", align_corners=False
            )
            crop = canvas[:, :, top : top + height, left : left + width]
            values.append(
                F.interpolate(crop, (side, side), mode="bilinear", align_corners=False)[
                    0, 0
                ]
            )
        return torch.stack(values)


def load_networks(bundle, device, external=None, archive=None):
    external = external or {}
    from ._vendor.clip_resnet import ModifiedResNet
    from ._vendor.dinov2.models.vision_transformer import vit_base
    from ._deepgaze import archive_path, build

    def load(name):
        return torch.load(
            external.get(name, bundle / name), map_location="cpu", weights_only=True
        )

    population = Population()
    population.load_state_dict(load("population.pt"), strict=True)
    dino = vit_base(
        img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0
    )
    dino.load_state_dict(load("dino.pt"), strict=True)
    # OpenAI CLIP RN50x64 visual trunk; attention pooling is not used by MSDB.
    clip = ModifiedResNet(
        layers=(3, 15, 36, 10),
        output_dim=1024,
        heads=128,
        input_resolution=448,
        width=128,
    )
    clip.attnpool = nn.Sequential()
    if "clip_visual.pt" in external:
        clip_archive = torch.jit.load(
            str(external["clip_visual.pt"]), map_location="cpu"
        )
        visual = {
            key: value
            for key, value in clip_archive.visual.state_dict().items()
            if not key.startswith("attnpool.")
        }
        clip.load_state_dict(visual, strict=True)
        del clip_archive, visual
    else:
        clip.load_state_dict(load("clip_visual.pt"), strict=True)
    deep = build(archive or archive_path(), clip, dino)
    missing, unexpected = deep.load_state_dict(load("deepgaze.pt"), strict=False)
    if unexpected or any(not key.startswith("features.backbone.") for key in missing):
        raise ValueError("DeepGaze checkpoint does not match its architecture")
    for model in (population, dino, deep):
        model.float().to(device).eval().requires_grad_(False)
    return population, dino, deep


@torch.no_grad()
def deep_density(model, image, template, device, *, pixel_per_dva=35.0):
    """pixel_per_dva describes the resized model input, as in the release recipe."""
    if not np.isfinite(pixel_per_dva) or pixel_per_dva <= 0:
        raise ValueError("pixel_per_dva must be finite and positive")
    native = (image.height, image.width)
    if max(image.size) > 1024:
        scale = 1024 / max(image.size)
        image = image.resize(
            tuple(max(1, round(length * scale)) for length in image.size),
            Image.Resampling.LANCZOS,
        )
    array = np.asarray(image)
    h, w = array.shape[:2]
    center = zoom(
        template,
        (h / template.shape[0], w / template.shape[1]),
        order=0,
        mode="nearest",
    )
    center -= logsumexp(center)
    x = torch.from_numpy(array.transpose(2, 0, 1).copy())[None].float().to(device)
    cb = torch.from_numpy(center.copy())[None].float().to(device)
    density = model(x, cb, pixel_per_dva=pixel_per_dva, dataset=None).exp()
    if density.shape[-2:] != native:
        density = F.interpolate(
            density[:, None], native, mode="bilinear", align_corners=False
        )[:, 0]
    return density[0].clamp_min(1e-30).log()
