"""Image input and deterministic area-based selective blur."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def open_image(image):
    if isinstance(image, Image.Image):
        if image.width == 0 or image.height == 0:
            raise ValueError("Image must have nonzero width and height")
        return image.convert("RGB").copy()
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB").copy()
    raise TypeError("image must be a path or PIL.Image.Image")


def visible_mask(heatmap, visible_percent=20):
    """Round area to the nearest pixel (half up); break attention ties in row-major order."""
    heat = np.asarray(heatmap)
    if heat.ndim != 2 or not heat.size or not np.isfinite(heat).all():
        raise ValueError("heatmap must be a nonempty finite (H, W) array")
    if not np.isfinite(visible_percent) or not 0 <= visible_percent <= 100:
        raise ValueError("visible_percent must be between 0 and 100")
    count = int(np.floor(heat.size * float(visible_percent) / 100 + 0.5))
    mask = np.zeros(heat.size, dtype=bool)
    mask[np.argsort(-heat.astype(np.float64).ravel(), kind="stable")[:count]] = True
    return mask.reshape(heat.shape)


def blur(image, heatmap, visible_percent=20, radius=20):
    """Return an RGB PIL image: highest-attention area sharp, remainder blurred.

    radius is the Gaussian blur radius in original-image pixels. Selection has
    a hard boundary so the visible percentage has an exact pixel interpretation.
    """
    image = open_image(image)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    mask = visible_mask(heatmap, visible_percent)
    if mask.shape != (image.height, image.width):
        raise ValueError("heatmap shape must match the original image (H, W)")
    return Image.composite(
        image,
        image.filter(ImageFilter.GaussianBlur(radius)),
        Image.fromarray(mask.astype(np.uint8) * 255),
    )
