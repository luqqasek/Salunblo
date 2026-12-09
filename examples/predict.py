"""Predict attention for one image; optionally use a saved user profile."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from salunblo import Salunblo, UserProfile, visible_mask


def save_prediction(image, heatmap, output, visible_percent=40):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "attention.npy", heatmap)
    relative = np.clip(heatmap / heatmap.max(), 0, 1)
    colors = cv2.cvtColor(
        cv2.applyColorMap(
            np.round(np.sqrt(relative) * 255).astype("uint8"), cv2.COLORMAP_JET
        ),
        cv2.COLOR_BGR2RGB,
    )
    alpha = np.round(
        0.8 * np.sqrt(np.clip((relative - 0.01) / 0.99, 0, 1)) * 255
    ).astype("uint8")
    layer = Image.fromarray(np.dstack([colors, alpha]))
    Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB").save(
        output / "heatmap.png"
    )
    mask = Image.fromarray(visible_mask(heatmap, visible_percent).astype("uint8") * 255)
    mask.save(output / "mask.png")
    gray = ImageOps.grayscale(image.filter(ImageFilter.GaussianBlur(20))).convert("RGB")
    gray = Image.blend(gray, Image.new("RGB", image.size, (160, 160, 160)), 0.30)
    Image.composite(image, gray, mask.filter(ImageFilter.GaussianBlur(12))).save(
        output / "blurred.png"
    )
    print(
        f"Saved attention.npy, heatmap.png, mask.png and blurred.png to {output.resolve()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets/example.png",
    )
    parser.add_argument(
        "--profile", type=Path, help="Profile saved by UserProfile.save()."
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        help="Local bundle; otherwise download from Hugging Face.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pixel-per-dva",
        type=float,
        default=35.0,
        help="Pixels per visual degree after internal image resizing (default: 35).",
    )
    parser.add_argument("--output", type=Path, default=Path("output/prediction"))
    parser.add_argument("--visible-percent", type=float, default=40)
    args = parser.parse_args()
    if not 0 <= args.visible_percent <= 100:
        parser.error("--visible-percent must be between 0 and 100")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    profile = UserProfile.load(args.profile) if args.profile else None
    model = Salunblo(
        weights_path=args.weights_path,
        device=args.device,
        pixel_per_dva=args.pixel_per_dva,
    )
    save_prediction(
        image, model.predict(image, profile), args.output, args.visible_percent
    )


if __name__ == "__main__":
    main()
