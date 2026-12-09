"""Training batches, GPU selection, mixed precision and experiment logging."""

from collections import defaultdict
from contextlib import nullcontext
import math
from pathlib import Path
import random
import time
import uuid

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights
from scipy.ndimage import gaussian_filter

from .._math import letterbox, target as native_target
from .conditional import ConditionalSaliency
from .io import read, rows, digest, save, token, filesystem_path


def atomic_torch(path, value):
    path = filesystem_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as stream:
            torch.save(value, stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path, device="cpu"):
    return torch.load(filesystem_path(path), map_location=device, weights_only=True)


def autocast(device):
    return (
        torch.autocast("cuda", dtype=torch.float16)
        if str(device).startswith("cuda")
        else nullcontext()
    )


def fixation_targets(row, im, box, grid):
    left, top, w, h = box
    yy, xx = np.mgrid[:grid, :grid]
    stride = 384 / grid
    valid = (
        ((xx + 0.5) * stride >= left)
        & ((xx + 0.5) * stride < left + w)
        & ((yy + 0.5) * stride >= top)
        & ((yy + 0.5) * stride < top + h)
    )
    ys, xs = np.where(valid)
    xy = np.asarray(row["xy"], np.float32)
    x = np.clip(
        ((xy[:, 0] / im["width"] * w + left) / stride).astype(int), xs.min(), xs.max()
    )
    y = np.clip(
        ((xy[:, 1] / im["height"] * h + top) / stride).astype(int), ys.min(), ys.max()
    )
    points = np.zeros((grid, grid), np.float32)
    np.add.at(points, (y, x), 1 / len(xy))
    target = gaussian_filter(points, max(0.7, min(w, h) / stride * 0.025)) * valid
    target /= target.sum()
    return points, target, valid


def backbone_features(b, x, grid=24):
    x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
    x = b.layer2(b.layer1(x))
    f2 = F.adaptive_avg_pool2d(x, (grid, grid))
    x = b.layer3(x)
    f3 = F.interpolate(x, (grid, grid), mode="bilinear", align_corners=False)
    x = b.layer4(x)
    f4 = F.interpolate(x, (grid, grid), mode="bilinear", align_corners=False)
    return torch.cat([f2, f3, f4], 1)


def descriptor(feature, points, valid):
    weights = F.adaptive_avg_pool2d(points[:, None], (24, 24)).flatten(1)
    weights /= weights.sum(1, keepdim=True).clamp_min(1e-8)
    visible = F.adaptive_avg_pool2d(valid[:, None].float(), (24, 24)).flatten(1)
    visible /= visible.sum(1, keepdim=True).clamp_min(1e-8)
    global_feature = (feature.flatten(2) * visible[:, None]).sum(2)
    attended = (feature.flatten(2) * weights[:, None]).sum(2)
    spatial = F.adaptive_avg_pool2d(points[:, None], (8, 8)).flatten(1)
    spatial /= spatial.sum(1, keepdim=True).clamp_min(1e-8)
    return torch.cat([attended - global_feature, global_feature, spatial], 1)


class TrainingCorpus:
    def __init__(self, root, work):
        self.root = Path(root)
        self.work = Path(work)
        audit = read(self.root / "audit.json")
        if audit["errors"]:
            raise ValueError("Prepared audit failed")
        for name, sha in audit["files"].items():
            if digest(self.root / name) != sha:
                raise ValueError("Changed prepared manifest: " + name)
        self.fingerprint = token(audit)
        self.images = rows(self.root / "images.jsonl")
        self.records = rows(self.root / "observations.jsonl")
        self.image_index = {im["id"]: i for i, im in enumerate(self.images)}
        self.histories = read(self.root / "histories.json")
        self.by_subject = defaultdict(list)
        self.by_split = defaultdict(list)
        self.subjects = {}
        self.excluded_rows = set()
        seen = set()
        for i, r in enumerate(self.records):
            self.image(r)
            # Identical unverified web paths must not be counted twice as independent viewers.
            identity = (r["image_id"], tuple(map(tuple, r["xy"])))
            if not r["identity_verified"] and identity in seen:
                self.excluded_rows.add(i)
                continue
            seen.add(identity)
            self.by_split[r["split"]].append(i)
            if r["identity_verified"]:
                self.by_subject[r["subject"]].append(i)
                if r["split"] == "train":
                    self.subjects[r["subject"]] = "train"
        self.cache = self.work / "resnet_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.descriptors = None
        self.verified = set()

    def image(self, row):
        return self.images[self.image_index[row["image_id"]]]

    def open(self, row):
        im = self.image(row)
        path = self.root / im["path"]
        self.verify(im)
        with Image.open(path) as source:
            return source.convert("RGB")

    def verify(self, im):
        if im["id"] not in self.verified:
            if digest(self.root / im["path"]) != im["file_sha256"]:
                raise ValueError("Image bytes changed: " + im["path"])
            self.verified.add(im["id"])

    def feature_path(self, im):
        return self.cache / (token([self.fingerprint, im["id"]]) + ".npz")

    def support(self, i, count=5, seed=7):
        r = self.records[i]
        im = self.image(r)
        if not r["identity_verified"]:
            return []
        groups = {}
        for j in self.by_subject[r["subject"]]:
            s = self.records[j]
            si = self.image(s)
            if s["split"] != "train" or si["split_group"] == im["split_group"]:
                continue
            if im["source"] == "ueyes" and si["category"] != im["category"]:
                continue
            groups.setdefault(si["split_group"], j)
        return random.Random(seed).sample(
            list(groups.values()), min(count, len(groups))
        )

    def batch(self, indices, device, grid=96, images=False, seed=7, training=False):
        values = defaultdict(list)
        for k, i in enumerate(indices):
            r = self.records[i]
            im = self.image(r)
            with np.load(self.feature_path(im)) as cached:
                box = cached["box"].tolist()
                if not images:
                    values["query"].append(
                        torch.from_numpy(cached["feature"].astype(np.float32))
                    )
            if images:
                values["image"].append(letterbox(self.open(r))[0])
            points, target, valid = fixation_targets(r, im, box, grid)
            values["box"].append(torch.tensor(box))
            values["native_points"].append(
                torch.from_numpy(
                    native_target(np.asarray(r["xy"]) / [im["width"], im["height"]], 96)
                )
            )
            for name, value in [
                ("points", points),
                ("target", target),
                ("valid", valid),
            ]:
                values[name].append(torch.from_numpy(value))
            n = random.Random(seed + k).randint(1, 5) if training else 5
            ids = self.support(i, n, seed + k)
            s = np.zeros((5, 7232), np.float32)
            mask = np.zeros(5, bool)
            if ids:
                s[: len(ids)] = self.descriptors[ids]
                mask[: len(ids)] = True
            values["support"].append(torch.from_numpy(s))
            values["mask"].append(torch.from_numpy(mask))
        return {k: torch.stack(v).to(device) for k, v in values.items()}

    def sample(self, n, seed):
        pools = defaultdict(lambda: defaultdict(list))
        for i in self.by_split["train"]:
            r = self.records[i]
            im = self.image(r)
            pools[im["source"]][
                r["subject"] if r["identity_verified"] else r["image_id"]
            ].append(i)
        rng = random.Random(seed)
        result = []
        for _ in range(n):
            people = pools[rng.choice(sorted(pools))]
            result.append(rng.choice(people[rng.choice(sorted(people))]))
        return result


class JointModel(nn.Module):
    def __init__(self, head=None, finetune=False, pretrained=True):
        super().__init__()
        self.head = head or ConditionalSaliency(3584)
        self.backbone = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.finetune = finetune
        if finetune:
            self.backbone.layer4.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, b):
        if "query" in b:
            f = b["query"]
        else:
            net = self.backbone
            with torch.no_grad():
                x = net.maxpool(net.relu(net.bn1(net.conv1(b["image"]))))
                x = net.layer2(net.layer1(x))
                f2 = F.adaptive_avg_pool2d(x, (48, 48))
                x = net.layer3(x)
                f3 = F.interpolate(x, (48, 48), mode="bilinear", align_corners=False)
            x = net.layer4(x)
            f4 = F.interpolate(x, (48, 48), mode="bilinear", align_corners=False)
            f = torch.cat([f2, f3, f4], 1)
        return self.head(f, b["support"], b["mask"])


def fit_batch_size(operation, maximum, device):
    """Probe real forward/backward work; do not infer throughput from VRAM alone."""
    if not str(device).startswith("cuda"):
        return 1, []
    results = []
    for batch in [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= maximum]:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            operation(batch)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            operation(batch)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            results.append(
                dict(
                    batch=batch,
                    seconds=elapsed,
                    items_per_second=batch / elapsed,
                    peak_bytes=torch.cuda.max_memory_allocated(device),
                )
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    if not results:
        raise RuntimeError("Cannot fit a batch of one")
    return max(results, key=lambda r: r["items_per_second"])["batch"], results


def native_logits(logits, boxes):
    values = []
    for z, box in zip(logits, boxes):
        left, top, width, height = [int(v) for v in box.tolist()]
        canvas = F.interpolate(
            z[None, None].float(), (384, 384), mode="bilinear", align_corners=False
        )
        values.append(
            F.interpolate(
                canvas[:, :, top : top + height, left : left + width],
                (96, 96),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        )
    return torch.stack(values)


def validate_joint(
    model, corpus, device, grid, images, batch, population=False, limit=0
):
    from tqdm import tqdm

    model.eval()
    groups = defaultdict(lambda: defaultdict(list))
    indices = corpus.by_split["validation"]
    indices = indices[:limit] if limit else indices
    with torch.no_grad():
        bar = tqdm(
            range(0, len(indices), batch),
            desc="Validation",
            unit="batch",
            dynamic_ncols=True,
        )
        total_gain = 0.0
        count = 0
        for start in bar:
            ids = indices[start : start + batch]
            b = corpus.batch(ids, device, grid, images)
            with autocast(device):
                out = model(b)
            if population:
                logits = native_logits(out["population_logits"], b["box"])
                nll = -(
                    logits.flatten(1).log_softmax(1) * b["native_points"].flatten(1)
                ).sum(1)
                gain = math.log(96 * 96) - nll
            else:
                logits = out["logits"]
                nll = -(
                    logits.float()
                    .masked_fill(~b["valid"], -1e4)
                    .flatten(1)
                    .log_softmax(1)
                    * b["points"].flatten(1)
                ).sum(1)
                gain = b["valid"].sum((1, 2)).float().log() - nll
            scores = gain.cpu().tolist()
            total_gain += sum(scores)
            count += len(scores)
            bar.set_postfix(gain=f"{total_gain / count:.4f}", refresh=False)
            for i, score in zip(ids, scores):
                r = corpus.records[i]
                im = corpus.image(r)
                groups[im["source"]][
                    r["subject"] if r["identity_verified"] else r["image_id"]
                ].append(score)
    per = {
        s: float(np.mean([np.mean(v) for v in users.values()]))
        for s, users in groups.items()
    }
    if not per:
        raise ValueError("Empty validation")
    return float(np.mean(list(per.values()))), per


class RunLog:
    def __init__(self, folder, config, mode):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.wb = None
        self.path = self.folder / "config.json"
        if self.path.exists() and read(self.path) != config:
            raise ValueError("Changed configuration; use a new run directory")
        save(self.path, config)
        if mode != "disabled":
            import wandb

            # Entity is resolved by W&B login or WANDB_ENTITY, never a baked-in account.
            self.wb = wandb.init(
                project="ui-freeview-se-net",
                name=self.folder.name,
                mode=mode,
                config=config,
                id=token([str(self.folder.resolve()), config])[:12],
                resume="allow",
            )

    def log(self, value):
        import json
        from tqdm import tqdm

        with (self.folder / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(value, allow_nan=False) + "\n")

        def format_value(v):
            if isinstance(v, dict):
                return (
                    "{"
                    + ", ".join(f"{k}: {format_value(x)}" for k, x in v.items())
                    + "}"
                )
            return f"{v:.5g}" if isinstance(v, float) else str(v)

        tqdm.write(
            "["
            + self.folder.name
            + "] "
            + " | ".join(f"{k}={format_value(v)}" for k, v in value.items())
        )
        if self.wb:
            self.wb.log(value)

    def close(self):
        if self.wb:
            self.wb.finish()
