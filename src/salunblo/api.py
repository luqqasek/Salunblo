"""Public prediction and personalization API."""

import hashlib
import random
import numpy as np
from .imaging import open_image, blur as apply_blur
from .profile import UserProfile
from ._progress import bar, progress_scope


def image_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


class Salunblo:
    """Load once, create profiles, predict on new images.

    Weights are lazy. Use weights_path for a local export, or model_id for a
    Hugging Face repo. Instances are sequential; use separate instances for
    concurrent inference. Supports CPU, NVIDIA CUDA and Apple MPS; auto prefers
    CUDA, then MPS, then CPU. Global network weights never change during profile
    creation.
    """

    def __init__(
        self,
        model_id=None,
        *,
        weights_path=None,
        device="auto",
        revision=None,
        cache_dir=None,
        local_files_only=False,
        pixel_per_dva=35.0,
    ):
        try:
            value = float(pixel_per_dva)
        except (TypeError, ValueError):
            raise ValueError("pixel_per_dva must be finite and positive") from None
        if (
            isinstance(pixel_per_dva, (bool, np.bool_))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("pixel_per_dva must be finite and positive")
        self._pixel_per_dva = value
        self._options = dict(
            model_id=model_id,
            weights_path=weights_path,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.device = device
        self._provider = None

    @property
    def pixel_per_dva(self):
        """Pixels per visual degree in DeepGaze's resized input; fixed per instance."""
        return self._pixel_per_dva

    def _load(self):
        if self._provider is not None:
            return
        import json
        import torch
        from ._weights import resolve
        from ._networks import load_networks
        from ._provider import Provider
        from ._composition import Composition
        from ._device import resolve_device

        device = resolve_device(self.device)
        root, manifest, fingerprint = resolve(**self._options)
        external = manifest.pop("resolved_external", {})

        def load(name):
            return torch.load(root / name, map_location="cpu", weights_only=True)

        from ._deepgaze import archive_path

        archive = archive_path(
            self._options["cache_dir"], self._options["local_files_only"]
        )
        provider = Provider(
            load_networks(root, device, external, archive),
            load("pca.pt"),
            load("initializers.pt"),
            np.load(
                external.get("centerbias.npy", root / "centerbias.npy"),
                allow_pickle=False,
            ),
            manifest["calibration"],
            device,
            pixel_per_dva=self.pixel_per_dva,
        )
        composition = Composition(
            provider, load("head.pt"), json.loads((root / "centers.json").read_text())
        )
        self._provider, self._composition = provider, composition
        self.device, self.model_fingerprint = device, fingerprint
        self.model_metadata = manifest

    def create_profile(self, images, fixations, *, source="pooled", progress=True):
        """Fit one person's profile from >=8 distinct images and pixel (x,y) arrays.

        Each entry in fixations is an (N,2) array for the corresponding image.
        Coordinates satisfy 0<=x<width and 0<=y<height. Repeated images are rejected.
        The first 20/80 images in a deterministic shuffled order form the short
        and extended histories; local adaptation uses all examples. source may be pooled,
        ueyes or mobile_ui; use pooled for an unknown application domain.

        Progress covers model loading, images, calibration iterations and local
        fitting epochs. Set progress=False to hide these bars. Download progress
        is managed separately by the Hub.
        """
        with progress_scope(progress):
            return self._create_profile(images, fixations, source=source)

    def _create_profile(self, images, fixations, *, source="pooled"):
        images, fixations = list(images), list(fixations)
        if len(images) != len(fixations) or len(images) < 8:
            raise ValueError(
                "Profile creation requires matching lists with at least 8 distinct images"
            )
        images = [open_image(image) for image in images]
        hashes = [image_hash(image) for image in images]
        if len(set(hashes)) != len(hashes):
            raise ValueError(
                "Calibration images must be distinct; duplicate RGB pixels were found"
            )
        points = []
        for image, value in zip(images, fixations):
            xy = np.asarray(value, dtype=np.float64)
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or not len(xy)
                or not np.isfinite(xy).all()
            ):
                raise ValueError(
                    "Each fixation array must be nonempty, finite, and shaped (N, 2)"
                )
            if (xy < 0).any() or (xy >= np.array(image.size)).any():
                raise ValueError(
                    "Fixation coordinates must lie inside their original image"
                )
            points.append(xy)
        with bar(total=1, desc="Loading model", unit="stage") as loading:
            self._load()
            loading.update()
        if source not in self._composition.centers:
            raise ValueError(
                "Unknown source; choose one of " + ", ".join(self._composition.centers)
            )
        provider = self._provider
        provider.clear()
        try:
            for key, image, xy in zip(hashes, images, points):
                provider.add(key, image, xy)
            keys = sorted(hashes)
            random.Random(52).shuffle(keys)
            import torch

            # Cache frozen image features before fitting, with per-image progress.
            with bar(
                keys[:80], desc="Extracting image features", unit="image"
            ) as image_progress:
                for key in image_progress:
                    provider.asset(key)
            with torch.enable_grad():
                state = self._composition.calibrate(keys[:20], keys[:80], keys, source)
                state["local"] = provider.fit_local(keys)
            # Audit image identifiers and fitting folds are not necessary for inference.
            state = {k: state[k] for k in ("profile", "memory", "extra", "local")}
            state["profile"].pop("audit", None)
            state["pixel_per_dva"] = self.pixel_per_dva
            return UserProfile(state, self.model_fingerprint, hashes)
        finally:
            provider.clear()

    def predict(self, image, profile=None):
        """Return a normalized float32 density (H,W) at the input image size."""
        image = open_image(image)
        key = image_hash(image)
        if profile is not None and not isinstance(profile, UserProfile):
            raise TypeError("profile must be a UserProfile or None")
        if (
            profile is not None
            and profile.state.get("pixel_per_dva", 35.0) != self.pixel_per_dva
        ):
            raise ValueError(
                "Profile uses a different pixel_per_dva; use the same setting or recreate it"
            )
        if profile is not None and key in profile.image_hashes:
            raise ValueError(
                "Use a new image: this image was used to fit the supplied profile"
            )
        self._load()
        if profile is not None and profile.model_id != self.model_fingerprint:
            raise ValueError(
                "Profile belongs to a different weight bundle; recreate it for this model"
            )
        provider = self._provider
        provider.clear()
        try:
            provider.add(key, image)
            state = (
                profile.to_device(self.device)
                if profile is not None
                else dict(profile=None, memory=None, extra=None)
            )
            provider.fixed_local = state.get("local")
            z = self._composition.predict(
                key, state["profile"], state["memory"], [], extra=state["extra"]
            )
            density = z.exp().cpu().numpy().astype(np.float32)
            density /= density.sum(dtype=np.float64)
            return density
        finally:
            provider.clear()

    def blur(self, image, profile=None, *, visible_percent=20, radius=20):
        """Predict and selectively blur in one call; return a PIL image."""
        image = open_image(image)
        return apply_blur(image, self.predict(image, profile), visible_percent, radius)
