"""Exercise optimizer/checkpoint/resume paths on synthetic descriptors and images.

Uses public ImageNet weights; never uses a research dataset or exports benchmark results.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from salunblo.training.base import train_base
from salunblo.training.io import save


class Fixture:
    fingerprint = "synthetic-native-stage-smoke-v1"

    def __init__(self):
        self.records = []
        self.images = []
        self.image_index = {}
        self.by_subject = defaultdict(list)
        self.subjects = {}
        self.by_split = defaultdict(list)
        self.excluded_rows = set()
        for source in ("ueyes", "mobile_ui"):
            for j in range(80):
                image = f"{source}/{j}"
                self.image_index[image] = len(self.images)
                self.images.append(dict(id=image, source=source, split_group=image))
                for person in range(2):
                    name = f"{source}:{person}"
                    index = len(self.records)
                    self.records.append(
                        dict(
                            image_id=image,
                            subject=name,
                            identity_verified=True,
                            split="train" if j < 76 else "validation",
                        )
                    )
                    self.by_subject[name].append(index)
                    self.subjects[name] = "train"
                    self.by_split[self.records[-1]["split"]].append(index)
        self.descriptors = (
            np.random.default_rng(7)
            .normal(size=(len(self.records), 7232))
            .astype(np.float32)
        )

    def sample(self, n, seed):
        return np.random.default_rng(seed).choice(self.by_split["train"], n).tolist()

    def image(self, row):
        return self.images[self.image_index[row["image_id"]]]

    def batch(self, indices, device, grid=96, images=False, seed=7, training=False):
        generator = torch.Generator().manual_seed(seed)
        n = len(indices)
        points = torch.zeros(n, grid, grid)
        points[:, grid // 2, grid // 2] = 1
        native = torch.zeros(n, 96, 96)
        native[:, 48, 48] = 1
        b = dict(
            support=torch.randn(n, 5, 7232, generator=generator),
            mask=torch.ones(n, 5, dtype=torch.bool),
            points=points,
            target=points,
            valid=torch.ones_like(points, dtype=torch.bool),
            box=torch.tensor([[0, 0, 384, 384]] * n),
            native_points=native,
        )
        b["image" if images else "query"] = torch.randn(
            (n, 3, 384, 384) if images else (n, 3584, 24, 24), generator=generator
        )
        return {k: v.to(device) for k, v in b.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    args = SimpleNamespace(seed=7, wandb="disabled", technical_smoke=True)
    fixture = Fixture()
    result = train_base(fixture, a.work, a.device, args)
    assert result.exists()
    # Second invocation must reuse all completed stages without running epochs.
    again = train_base(fixture, a.work, a.device, args)
    assert again == result
    save(
        a.work / "smoke_complete.json",
        dict(
            synthetic=True,
            stages=["identity", "joint", "resolution", "population"],
            resume=True,
        ),
    )


if __name__ == "__main__":
    main()
