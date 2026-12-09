"""Check model loading with upstream weights and a synthetic prediction head."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from PIL import Image
import torch
from salunblo.training.composition import prepare_bundle, finish_bundle
from salunblo.training.engine import atomic_torch
from salunblo._math import BiasParameters, make_residual_model
from salunblo import Salunblo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if not (a.work / "population.pt").exists():
        raise ValueError("Run check_training_stages.py in this work directory first")
    torch.manual_seed(7)
    atomic_torch(
        a.work / "pca.pt",
        dict(
            mean=torch.zeros(768), projection=torch.linalg.qr(torch.randn(768, 256)).Q
        ),
    )
    bundle = prepare_bundle(a.work, a.assets)
    atomic_torch(bundle / "head.pt", make_residual_model().state_dict())
    atomic_torch(bundle / "initializers.pt", [BiasParameters("D", 10, 4).state_dict()])
    (bundle / "centers.json").write_text(
        json.dumps({"ueyes": [0.0] * 9, "mobile_ui": [0.0] * 9, "pooled": [0.0] * 9})
    )
    finish_bundle(
        SimpleNamespace(fingerprint="SYNTHETIC-TECHNICAL-CHECK"),
        bundle,
        a.work,
        SimpleNamespace(seed=7),
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["training"]["synthetic_technical_check"] = True
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    model = Salunblo(weights_path=bundle, device=a.device)
    image = Image.fromarray(
        np.random.default_rng(7).integers(0, 255, (384, 512, 3), dtype=np.uint8)
    )
    density = model.predict(image)
    assert (
        density.shape == (384, 512)
        and np.isfinite(density).all()
        and (density >= 0).all()
    )
    assert abs(float(density.sum()) - 1) < 1e-5
    print(
        json.dumps(
            dict(
                device=a.device,
                shape=list(density.shape),
                sum=float(density.sum()),
                public_weight_load="pass",
                synthetic=True,
            )
        )
    )


if __name__ == "__main__":
    main()
