"""Spatial transforms, fixation densities and calibration parameters."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import cv2


def warp(z, w, family="affine", bound=1.0):
    v = w.tanh()
    n, h, k = z.shape
    theta = torch.zeros((n, 2, 3), device=z.device)
    theta[:, 0, 0] = 1 + 0.15 * bound * v[2]
    theta[:, 1, 1] = 1 + 0.15 * bound * v[3]
    theta[:, 0, 2] = 0.2 * bound * v[0]
    theta[:, 1, 2] = 0.2 * bound * v[1]
    if family == "full":
        theta[:, 0, 1] = 0.1 * v[4]
        theta[:, 1, 0] = 0.1 * v[5]
    grid = F.affine_grid(theta, (n, 1, h, k), align_corners=False)
    if family == "flow":
        flow = F.interpolate(
            v[4:].reshape(1, 2, 3, 3), (h, k), mode="bilinear", align_corners=False
        )
        grid = grid + 0.1 * flow.permute(0, 2, 3, 1)
    return F.grid_sample(z[:, None], grid, padding_mode="border", align_corners=False)[
        :, 0
    ]


def calibrated(z, w, prior):
    v = w.tanh()
    z = warp(z, w[:6], "full")
    z = z * (0.75 * v[6]).exp()
    p = (z - z.flatten(1).max(1).values[:, None, None]).exp()[:, None]
    sigma = 0.3 + 2.7 * torch.sigmoid(w[7] - 3)
    axis = torch.arange(-8, 9, device=z.device)
    kernel = (-0.5 * (axis / sigma).square()).exp()
    kernel = kernel / kernel.sum()
    p = F.conv2d(F.pad(p, (8, 8, 0, 0), mode="replicate"), kernel.reshape(1, 1, 1, -1))
    p = F.conv2d(F.pad(p, (0, 0, 8, 8), mode="replicate"), kernel.reshape(1, 1, -1, 1))[
        :, 0
    ]
    value = p.clamp_min(1e-30).log() + 2 * v[8] * prior
    return value - value.flatten(1).logsumexp(1)[:, None, None]


def calibrated_native(z, w, prior):
    """Same normalized-coordinate blur as 96-grid training, on native pixels."""
    v = w.tanh()
    z = warp(z, w[:6], "full")
    z = z * (0.75 * v[6]).exp()
    p = (z - z.flatten(1).max(1).values[:, None, None]).exp()[:, None]
    base_sigma = 0.3 + 2.7 * torch.sigmoid(w[7] - 3)
    h, k = z.shape[-2:]
    for horizontal, scale in [(True, k / 96), (False, h / 96)]:
        radius = int(np.ceil(8 * scale))
        axis = torch.arange(-radius, radius + 1, device=z.device)
        kernel = (-0.5 * (axis / (base_sigma * scale)).square()).exp()
        kernel = kernel / kernel.sum()
        pad = (radius, radius, 0, 0) if horizontal else (0, 0, radius, radius)
        kernel = (
            kernel.reshape(1, 1, 1, -1) if horizontal else kernel.reshape(1, 1, -1, 1)
        )
        p = F.conv2d(F.pad(p, pad, mode="replicate"), kernel)
    prior = F.interpolate(
        prior[None, None], (h, k), mode="bilinear", align_corners=False
    )[0, 0]
    value = p[:, 0].clamp_min(1e-30).log() + 2 * v[8] * prior
    return value - value.flatten(1).logsumexp(1)[:, None, None]


def make_residual_model(state=None, linear=False, context=False):
    input_dim = 153 if context else 89
    hidden = 128 if context else 64
    if state is not None:
        linear = "2.weight" not in state
        hidden, input_dim = state["0.weight"].shape
    model = (
        nn.Sequential(nn.Linear(input_dim, 89))
        if linear
        else nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, 89)
        )
    )
    if state is not None:
        model.load_state_dict(state)
    return model


def target(xy, side):
    p = np.zeros((side, side), np.float32)
    xy = np.minimum((np.asarray(xy) * side).astype(int), side - 1).clip(0, side - 1)
    np.add.at(p, (xy[:, 1], xy[:, 0]), 1 / len(xy))
    return p


def letterbox(im, size=384):
    w, h = im.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    out = Image.new("RGB", (size, size), (124, 116, 104))
    out.paste(im.resize((nw, nh), Image.BILINEAR), (left, top))
    tensor = (
        torch.from_numpy(np.asarray(out, dtype=np.float32).copy()).permute(2, 0, 1)
        / 255
    )
    tensor = (
        tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return tensor, (left, top, nw, nh)


class BiasParameters(nn.Module):
    def __init__(self, variant, nscales, reference):
        super().__init__()
        self.variant = variant
        self.reference = reference
        self.register_buffer("initial_values", torch.tensor([0.0, -3.0, 0.0]))
        self.values = nn.Parameter(self.initial_values.clone())
        initial = torch.full((nscales,), -6.0)
        initial[reference] = 0
        self.register_buffer("initial_scales", initial)
        self.scales = nn.Parameter(initial.clone(), requires_grad=variant == "D")

    def weights(self):
        return self.scales.softmax(0)

    def initialize_from_datasets(self, models):
        """Equal-dataset average in the same parameter spaces as MSDB add_dataset."""
        if not models:
            raise ValueError("No fitted source datasets")
        with torch.no_grad():
            values = torch.stack([m.values for m in models])
            self.values.copy_(values.mean(0))
            sigma = F.softplus(values[:, 1]).mean()
            self.values[1].copy_(sigma + torch.log(-torch.expm1(-sigma)))
            scales = torch.stack([m.scales for m in models])
            self.scales.copy_(scales.logsumexp(0) - math.log(len(models)))
            self.initial_values.copy_(self.values)
            self.initial_scales.copy_(self.scales)

    def forward(self, logits, prior):
        # Positive blur, near-identity initialization; A remains the exact fallback.
        alpha = torch.exp(self.values[0])
        pixel_scale = logits.shape[-1] / 96.0
        sigma = (0.25 + F.softplus(self.values[1])) * pixel_scale
        beta = self.values[2]
        # Fixed support for the Gaussian: differentiable sigma, no integer kernel jumps.
        radius = int(math.ceil(12 * pixel_scale))
        axis = torch.arange(
            -radius, radius + 1, device=logits.device, dtype=logits.dtype
        )
        kernel = torch.exp(-0.5 * (axis / sigma).square())
        kernel = kernel / kernel.sum()
        x = logits[:, None]
        x = F.conv2d(
            F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1)
        )
        x = F.conv2d(
            F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1)
        )[:, 0]
        return alpha * x + beta * prior.clamp_min(1e-12).log()

    def penalty(self):
        value = (self.values - self.initial_values).square().mean()
        if self.variant == "D":
            value = value + 0.1 * (self.scales - self.initial_scales).square().mean()
        return value


def descriptors(path):
    cv2.setNumThreads(1)
    rgb = np.asarray(path.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    if max(h, w) > 1280:
        rgb = cv2.resize(
            rgb,
            (round(w * 1280 / max(h, w)), round(h * 1280 / max(h, w))),
            interpolation=cv2.INTER_AREA,
        )
    f = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    maps = [gray, hsv[:, :, 1], f[:, :, 0] - f[:, :, 1], f[:, :, 2] - f[:, :, 1]]
    for size in [3, 9, 21]:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (size, max(1, size // 3)))
        maps += [
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k),
            cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k),
        ]
    edge = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    )
    for sigma in [1.0, 4.0, 12.0]:
        maps.append(cv2.GaussianBlur(edge, (0, 0), sigma))
        mu = cv2.GaussianBlur(gray, (0, 0), sigma)
        maps.append((cv2.GaussianBlur(gray**2, (0, 0), sigma) - mu**2).clip(0) ** 0.5)
    x = np.stack([cv2.resize(v, (96, 96), interpolation=cv2.INTER_AREA) for v in maps])
    x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 0.05)
    return np.clip(x, -3, 3).astype(np.float32)


def spatial_descriptors(x):
    """Smooth feature/location interactions, not target fixation information."""
    yy, xx = np.meshgrid(
        np.linspace(-1, 1, x.shape[1]), np.linspace(-1, 1, x.shape[2]), indexing="ij"
    )
    return np.concatenate([x, x * xx, x * yy, x * xx * yy], axis=0).astype(np.float32)
