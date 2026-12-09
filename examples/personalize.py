"""Fit and save one person's profile from a JSON file of images and fixations."""

import argparse
import json
from pathlib import Path

from salunblo import Salunblo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        required=True,
        help="JSON list of {image, fixations} entries; at least 8 distinct images.",
    )
    parser.add_argument("--output", type=Path, default=Path("output/profile.npz"))
    parser.add_argument(
        "--source", choices=["pooled", "ueyes", "mobile_ui"], default="pooled"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pixel-per-dva",
        type=float,
        default=35.0,
        help="Pixels per visual degree after internal image resizing (default: 35).",
    )
    parser.add_argument("--weights-path", type=Path)
    args = parser.parse_args()
    records = json.loads(args.history.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) < 8:
        parser.error("History must contain at least eight distinct images.")
    images = [args.history.resolve().parent / row["image"] for row in records]
    fixations = [row["fixations"] for row in records]
    model = Salunblo(
        weights_path=args.weights_path,
        device=args.device,
        pixel_per_dva=args.pixel_per_dva,
    )
    profile = model.create_profile(images, fixations, source=args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile.save(args.output)
    print(f"Saved profile: {args.output.resolve()}")


if __name__ == "__main__":
    main()
