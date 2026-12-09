"""Exercise prediction and profile serialization with a real weight bundle."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from salunblo import Salunblo, UserProfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--weights-path")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("profiles"))
    parser.add_argument(
        "--report", type=Path, help="Write a machine-readable success receipt"
    )
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument(
        "--reuse-profile",
        action="store_true",
        help="Fresh-process offline replay of a previous --profile run",
    )
    parser.add_argument(
        "--require-installed",
        action="store_true",
        help="Reject imports from this checkout's src directory",
    )
    args = parser.parse_args()
    if args.reuse_profile and not args.profile:
        parser.error("--reuse-profile requires --profile")
    import salunblo
    from _measurement import environment, measure
    from salunblo._device import resolve_device

    if args.require_installed and Path(salunblo.__file__).resolve().is_relative_to(
        Path(__file__).resolve().parents[1] / "src"
    ):
        raise RuntimeError(
            "Release checks must import the installed wheel, not checkout sources"
        )
    if args.report:
        # A failed rerun must never leave an old success receipt behind.
        args.report.unlink(missing_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    device = resolve_device(args.device)
    model = Salunblo(
        model_id=args.model_id,
        revision=args.revision,
        weights_path=args.weights_path,
        device=device,
        local_files_only=not args.allow_download,
        cache_dir=args.cache_dir,
    )
    image = Image.fromarray(
        np.random.default_rng(10).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    )
    density, cold = measure(lambda: model.predict(image), device)
    assert (
        density.shape == (64, 80) and np.isfinite(density).all() and density.min() >= 0
    )
    assert abs(density.sum() - 1.0) < 1e-6
    receipt = dict(
        complete=False,
        environment=environment(device, 4),
        model_fingerprint=model.model_fingerprint,
        model_metadata=model.model_metadata,
        package_version=salunblo.__version__,
        package_api_sha256=hashlib.sha256(
            Path(salunblo.__file__).with_name("api.py").read_bytes()
        ).hexdigest(),
        offline=not args.allow_download,
        reused_profile=args.reuse_profile,
        population=cold,
        checks=["finite normalized population density at native size"],
    )
    print(json.dumps(dict(stage="population", **cold)), flush=True)
    if args.profile:
        images = [
            Image.fromarray(
                np.random.default_rng(i).integers(0, 256, (64, 80, 3), dtype=np.uint8)
            )
            for i in range(8)
        ]
        xy = [
            np.random.default_rng(i).uniform([0, 0], [80, 64], (12, 2))
            for i in range(8)
        ]
        path = args.output / "smoke.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.reuse_profile:
            profile = UserProfile.load(path)
            receipt["calibration"] = None
        else:
            profile, receipt["calibration"] = measure(
                lambda: model.create_profile(images, xy, progress=False), device
            )
            profile.save(path)
        first, receipt["personalized_prediction"] = measure(
            lambda: model.predict(image, profile), device
        )
        second = model.predict(image, UserProfile.load(path))
        assert np.isfinite(first).all() and abs(first.sum() - 1.0) < 1e-6
        np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-8)
        assert not np.allclose(first, density)
        if args.reuse_profile:
            np.testing.assert_allclose(
                first,
                np.load(args.output / "personal.npy", allow_pickle=False),
                rtol=1e-5,
                atol=1e-8,
            )
            receipt["checks"].append(
                "fresh-process offline prediction agrees with saved reference"
            )
        else:
            np.save(args.output / "personal.npy", first, allow_pickle=False)
        try:
            model.predict(images[0], profile)
        except ValueError as error:
            assert "used to fit" in str(error)
        else:
            raise AssertionError("Calibration-image leakage guard failed")
        model.blur(image, profile, visible_percent=20).save(
            args.output / "smoke-blur.png"
        )
        receipt.update(
            profile_bytes=path.stat().st_size,
            max_population_difference=float(np.abs(first - density).max()),
        )
        receipt["checks"].extend(
            [
                "profile fit or load",
                "pickle-free profile roundtrip",
                "normalized personalized density differs from population",
                "calibration-image leakage guard",
                "selective blur",
            ]
        )
        print(
            json.dumps(
                dict(stage="profile_roundtrip", profile_bytes=path.stat().st_size)
            ),
            flush=True,
        )
    receipt["complete"] = True
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
