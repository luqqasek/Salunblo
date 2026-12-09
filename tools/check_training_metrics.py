"""Check saliency metric calculations on synthetic images."""

import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.special import logsumexp
from salunblo.training.metrics import evaluate_upstream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    records = []
    paths = []
    rng = np.random.default_rng(7)
    for i in range(3):
        im = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
        Image.fromarray(im).save(a.work / f"{i}.png")
        yy, xx = np.mgrid[:48, :64]
        z = -((xx - (15 + 10 * i)) ** 2 + (yy - 24) ** 2) / 80.0
        z -= logsumexp(z)
        np.savez_compressed(a.work / f"{i}.npz", log_density=z)
        records.append(dict(path=f"{i}.png", xy=[[15 + 10 * i, 24], [16 + 10 * i, 25]]))
        paths.append(a.work / f"{i}.npz")
    result = evaluate_upstream(a.work, records, paths, a.work / "upstream")
    assert all(v is None or np.isfinite(v) for v in result["metrics"].values())
    assert result["metrics"]["AUC"] > 0.9
    (a.work / "smoke_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
