"""Independent GPU workers extract frozen features with dynamic load balancing."""

import multiprocessing as mp
from queue import Empty
import time
import numpy as np
import torch
from torchvision.models import resnet50, ResNet50_Weights
from .._math import letterbox
from .engine import (
    TrainingCorpus,
    backbone_features,
    descriptor,
    fixation_targets,
    fit_batch_size,
)
from .io import save


def worker(root, work, device, jobs):
    torch.set_num_threads(2)
    corpus = TrainingCorpus(root, work)
    net = (
        resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    by_image = {}
    for i, r in enumerate(corpus.records):
        if r["split"] in ("train", "validation"):
            by_image.setdefault(r["image_id"], []).append(i)
    first = next(iter(by_image))
    example = letterbox(corpus.open(corpus.records[by_image[first][0]]))[0]

    @torch.no_grad()
    def probe(n):
        return backbone_features(net, example[None].repeat(n, 1, 1, 1).to(device))

    batch, timings = fit_batch_size(probe, 16, device)
    save(
        corpus.cache / ("device_" + device.replace(":", "_") + ".json"),
        dict(device=device, batch=batch, timings=timings),
    )
    while True:
        ids = []
        for _ in range(batch):
            try:
                ids.append(jobs.get_nowait())
            except Empty:
                break
        if not ids:
            break
        tensors = []
        boxes = []
        for key in ids:
            x, box = letterbox(corpus.open(corpus.records[by_image[key][0]]))
            tensors.append(x)
            boxes.append(box)
        with torch.no_grad():
            features = (
                backbone_features(net, torch.stack(tensors).to(device)).half().float()
            )
        for k, key in enumerate(ids):
            indices = by_image[key]
            im = corpus.image(corpus.records[indices[0]])
            points = []
            valid = []
            for i in indices:
                p, _, v = fixation_targets(corpus.records[i], im, boxes[k], 96)
                points.append(p)
                valid.append(v)
            with torch.no_grad():
                desc = (
                    descriptor(
                        features[k : k + 1].expand(len(indices), -1, -1, -1),
                        torch.tensor(np.stack(points), device=device),
                        torch.tensor(np.stack(valid), device=device),
                    )
                    .cpu()
                    .numpy()
                )
            path = corpus.feature_path(im)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    feature=features[k].cpu().numpy().astype(np.float16),
                    box=np.array(boxes[k]),
                    indices=np.array(indices),
                    descriptors=desc,
                )
            tmp.replace(path)


def build_cache(corpus, devices):
    # Download once before starting processes; torchvision then uses its checked cache.
    resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    wanted = {
        corpus.records[i]["image_id"]
        for split in ("train", "validation")
        for i in corpus.by_split[split]
    }
    pending = []
    for key in sorted(wanted):
        im = corpus.images[corpus.image_index[key]]
        path = corpus.feature_path(im)
        corpus.verify(im)
        if path.exists():
            with np.load(path) as f:
                if (
                    f["feature"].shape != (3584, 24, 24)
                    or not np.isfinite(f["descriptors"]).all()
                ):
                    raise ValueError("Broken feature cache")
        else:
            pending.append(key)
    if pending:
        context = mp.get_context("spawn")
        jobs = context.Queue()
        for key in pending:
            jobs.put(key)
        # Queue feeder must have populated the pipe before child get_nowait calls.
        workers = [
            context.Process(
                target=worker, args=(str(corpus.root), str(corpus.work), device, jobs)
            )
            for device in devices
        ]
        for process in workers:
            process.start()
        from tqdm import tqdm

        with tqdm(
            total=len(pending), desc="Frozen ResNet features", unit="screen"
        ) as bar:
            while any(p.is_alive() for p in workers):
                complete = sum(
                    corpus.feature_path(corpus.images[corpus.image_index[k]]).exists()
                    for k in pending
                )
                bar.update(complete - bar.n)
                failed = [p for p in workers if p.exitcode not in (None, 0)]
                if failed:
                    for p in workers:
                        if p.is_alive():
                            p.terminate()
                    break
                time.sleep(1)
        for p in workers:
            p.join()
        if any(p.exitcode for p in workers):
            raise RuntimeError("Feature worker failed; completed caches can be resumed")
    descriptors = np.zeros((len(corpus.records), 7232), np.float32)
    for key in sorted(wanted):
        with np.load(corpus.feature_path(corpus.images[corpus.image_index[key]])) as f:
            descriptors[f["indices"]] = f["descriptors"]
    corpus.descriptors = descriptors
    save(
        corpus.cache / "complete.json",
        dict(fingerprint=corpus.fingerprint, images=len(wanted), devices=devices),
    )
