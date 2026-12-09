"""Real Windows spawn/two-GPU cache test on six synthetic screenshots."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from salunblo.training.engine import TrainingCorpus
from salunblo.training.cache import build_cache
from salunblo.training.io import save, digest, write_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--devices", default="0,1")
    a = p.parse_args()
    root = a.work / "prepared"
    root.mkdir(parents=True, exist_ok=True)
    images = []
    records = []
    rng = np.random.default_rng(7)
    for i in range(6):
        file = root / f"{i}.png"
        if not file.exists():
            Image.fromarray(rng.integers(0, 255, (80, 112, 3), dtype=np.uint8)).save(
                file
            )
        images.append(
            dict(
                id=f"ueyes/{i}",
                source="ueyes",
                category="desktop",
                width=112,
                height=80,
                path=file.name,
                file_sha256=digest(file),
                split_group=str(i),
                split="train" if i < 3 else "validation",
            )
        )
        for user in range(2):
            records.append(
                dict(
                    id=str(len(records)),
                    image_id=f"ueyes/{i}",
                    subject=f"ueyes:{user}",
                    identity_verified=True,
                    split=images[-1]["split"],
                    xy=[[10 + user * 30, 20], [50, 60]],
                )
            )
    write_rows(root / "images.jsonl", images)
    write_rows(root / "observations.jsonl", records)
    save(root / "histories.json", {})
    save(
        root / "audit.json",
        dict(
            errors=[],
            files={
                n: digest(root / n)
                for n in ("images.jsonl", "observations.jsonl", "histories.json")
            },
        ),
    )
    corpus = TrainingCorpus(root, a.work)
    build_cache(corpus, ["cuda:" + d for d in a.devices.split(",")])
    assert (
        corpus.descriptors.shape == (12, 7232) and np.isfinite(corpus.descriptors).all()
    )
    assert not np.allclose(corpus.descriptors[0], corpus.descriptors[1])
    before = {str(p): p.stat().st_mtime_ns for p in corpus.cache.glob("*.npz")}
    build_cache(corpus, ["cuda:" + d for d in a.devices.split(",")])
    assert before == {str(p): p.stat().st_mtime_ns for p in corpus.cache.glob("*.npz")}
    save(
        a.work / "smoke_complete.json",
        dict(synthetic=True, images=6, descriptors=12, resume=True),
    )


if __name__ == "__main__":
    main()
