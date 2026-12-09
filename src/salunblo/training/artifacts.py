"""Train-only DINO projections and disk-backed composition assets."""

from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
from .._math import letterbox
from .._provider import Provider
from .engine import atomic_torch, load
from .io import token, save, read, digest, filesystem_path
from .pretrained import dino_model


@torch.no_grad()
def raw_dino(model, image, device):
    x, _ = letterbox(image)
    x = F.interpolate(
        x[None].to(device), (392, 392), mode="bilinear", align_corners=False
    )
    raw = (
        model.forward_features(x)["x_norm_patchtokens"]
        .transpose(1, 2)
        .reshape(1, 768, 28, 28)
    )
    return (
        F.interpolate(raw, (24, 24), mode="bilinear", align_corners=False)[0]
        .half()
        .float()
    )


def fit_pca(corpus, assets, work, device):
    path = Path(work) / "pca.pt"
    meta = path.with_suffix(".json")
    train_ids = sorted(
        {corpus.records[i]["image_id"] for i in corpus.by_split["train"]}
    )
    signature = dict(
        fingerprint=corpus.fingerprint,
        train_images=train_ids,
        dino_sha256=digest(Path(assets) / "dino.pt"),
        seed=56,
    )
    if path.exists():
        if not meta.exists() or read(meta) != signature:
            raise ValueError("Stale PCA")
        return path
    model = dino_model(assets, device)
    samples = []
    rng = np.random.default_rng(56)
    sample_path = Path(work) / "dino_train_samples.pt"
    if sample_path.exists():
        sample = load(sample_path)
        if sample["signature"] != signature:
            raise ValueError("Stale PCA samples")
        x = sample["samples"].to(device)
    else:
        lookup = {r["image_id"]: r for r in corpus.records if r["split"] == "train"}
        for image_id in tqdm(train_ids, desc="Train-only DINO PCA samples"):
            raw = raw_dino(model, corpus.open(lookup[image_id]), device)
            samples.append(
                raw.flatten(1)[:, rng.choice(576, 32, replace=False)].T.cpu()
            )
        x = torch.cat(samples).to(device)
        atomic_torch(sample_path, dict(signature=signature, samples=x.cpu()))
    del model
    torch.manual_seed(56)
    mean = x.mean(0)
    x = x - mean
    _, _, first = torch.pca_lowrank(x, q=64, center=False, niter=3)
    # Preserve first64 semantic channels; fit additional dimensions to orthogonal residuals.
    residual = x - (x @ first) @ first.T
    torch.manual_seed(153)
    _, _, extra = torch.pca_lowrank(residual, q=192, center=False, niter=3)
    extra = extra - first @ (first.T @ extra)
    extra = torch.linalg.qr(extra, mode="reduced").Q
    projection = torch.cat([first, extra], 1)
    if (projection.T @ projection - torch.eye(256, device=device)).abs().max() > 1e-4:
        raise ValueError("PCA projection is not orthogonal")
    atomic_torch(path, dict(mean=mean.cpu(), projection=projection.cpu()))
    save(meta, signature)
    sample_path.unlink()
    return path


class DiskProvider(Provider):
    """Bounded RAM; image-only caches include all model/preparation fingerprints."""

    def __init__(self, *args, cache_dir, signature, **kwargs):
        self.disk = Path(cache_dir) / signature
        filesystem_path(self.disk).mkdir(parents=True, exist_ok=True)
        self.ram_cache = OrderedDict()
        self.ram_bytes = 0
        self.ram_limit = 0
        super().__init__(*args, **kwargs)

    def set_ram_cache(self, megabytes):
        """Bounded, read-only CPU feature cache, reusable across profile clears."""
        if megabytes < 0:
            raise ValueError("RAM cache size must be nonnegative")
        self.ram_limit = int(megabytes * 1024**2)
        self.ram_cache.clear()
        self.ram_bytes = 0

    def remember(self, key, value):
        size = (
            sum(v.numel() * v.element_size() for v in value.values())
            if isinstance(value, dict)
            else value.numel() * value.element_size()
        )
        if size > self.ram_limit or not self.ram_limit:
            return value
        if key in self.ram_cache:
            _, old_size = self.ram_cache.pop(key)
            self.ram_bytes -= old_size
        while self.ram_bytes + size > self.ram_limit:
            _, (_, old_size) = self.ram_cache.popitem(last=False)
            self.ram_bytes -= old_size
        self.ram_cache[key] = (value, size)
        self.ram_bytes += size
        return value

    def cached(self, kind, key, compute):
        # key is an observation ID; frozen computations depend only on image pixels.
        from ..api import image_hash

        image_key = image_hash(self.images[key])
        memory_key = (kind, image_key)
        if memory_key in self.ram_cache:
            value, _ = self.ram_cache[memory_key]
            self.ram_cache.move_to_end(memory_key)
            return value
        path = filesystem_path(self.disk / (kind + "-" + image_key + ".npz"))
        if path.exists():
            with np.load(path) as f:
                value = (
                    torch.from_numpy(f["tensor"])
                    if "tensor" in f.files
                    else {k: torch.from_numpy(f[k]) for k in f.files}
                )
            return self.remember(memory_key, value)
        value = compute()
        if isinstance(value, dict):
            value = {k: v.detach().cpu() for k, v in value.items()}
        else:
            value = value.detach().cpu()
        arrays = (
            {k: v.numpy() for k, v in value.items()}
            if isinstance(value, dict)
            else dict(tensor=value.numpy())
        )
        import uuid

        tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arrays)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return self.remember(memory_key, value)

    def scale_features(self, key):
        return self.cached(
            "scales",
            key,
            lambda: self.population.features(
                self.images[key], self.scales, self.device
            ),
        )

    def deep_native(self, key):
        value = self.cached(
            "deep", key, lambda: super(DiskProvider, self).deep_native(key)
        )
        self.deep_cache.clear()
        return value.to(self.device)

    def reference_features(self, key):
        from ..api import image_hash

        image_key = image_hash(self.images[key])
        full = filesystem_path(self.disk / ("scales-" + image_key + ".npz"))
        if ("scales", image_key) in self.ram_cache or full.exists():
            return self.scale_features(key)[self.reference]
        return self.cached(
            "reference",
            key,
            lambda: self.population.features(
                self.images[key], [self.scales[self.reference]], self.device
            )[0],
        )

    def asset(self, key):
        value = self.cached("asset", key, lambda: super(DiskProvider, self).asset(key))
        self.assets.clear()
        return {k: v.to(self.device) for k, v in value.items()}

    def semantic_asset(self, key):
        from ..api import image_hash

        full = filesystem_path(
            self.disk / ("asset-" + image_hash(self.images[key]) + ".npz")
        )
        if full.exists():
            with np.load(full) as arrays:
                return {
                    k: torch.from_numpy(arrays[k]).to(self.device)
                    for k in ("features", "x", "base")
                }
        value = self.cached(
            "semantic", key, lambda: super(DiskProvider, self).semantic_asset(key)
        )
        return {k: v.to(self.device) for k, v in value.items()}

    def fit_local(self, keys):
        # Label-dependent cache must include labels, unlike frozen image assets.
        from ..api import image_hash

        signature = token(
            dict(
                history=[
                    (k, image_hash(self.images[k]), self.points[k].tolist())
                    for k in keys
                ],
                config=self.config,
                initializers=[
                    {k: v.tolist() for k, v in state.items()}
                    for state in self.initializers
                ],
            )
        )
        path = filesystem_path(self.disk / ("profile-" + signature + ".pt"))
        if path.exists():
            return load(path)
        result = super().fit_local(keys)
        atomic_torch(path, result)
        self.locals.clear()
        return result


def add_observations(provider, corpus, indices):
    """Use observation IDs, not image IDs: two users' labels must never alias."""
    for i in indices:
        r = corpus.records[int(i)]
        provider.add(str(i), corpus.open(r), np.asarray(r["xy"], np.float64))
