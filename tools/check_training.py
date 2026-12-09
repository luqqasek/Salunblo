"""Technical gradient/export checks only; no dataset training or pretrained downloads."""

import argparse
import json
import torch
from salunblo.training.engine import JointModel, autocast, backbone_features
from salunblo.training.conditional import conditional_loss
from salunblo._networks import Population


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", default="cpu")
    a = p.parse_args()
    devices = (
        ["cpu"] if a.devices == "cpu" else ["cuda:" + s for s in a.devices.split(",")]
    )
    torch.set_num_threads(2)
    results = []
    for device in devices:
        torch.manual_seed(7)
        model = JointModel(finetune=True, pretrained=False).to(device).train()
        model.head.support_encoder.requires_grad_(False)
        b = dict(
            image=torch.randn(1, 3, 384, 384, device=device),
            support=torch.randn(1, 5, 7232, device=device),
            mask=torch.ones(1, 5, dtype=torch.bool, device=device),
        )
        with autocast(device):
            out = model(b)
            points = torch.zeros_like(out["logits"])
            points[:, 80, 80] = 1
            loss, _ = conditional_loss(
                out, points, points, torch.ones_like(points, dtype=torch.bool)
            )
        loss.backward()
        assert torch.isfinite(loss)
        assert model.backbone.layer4[0].conv1.weight.grad is not None
        assert model.backbone.layer3[0].conv1.weight.grad is None
        assert all(p.grad is None for p in model.head.support_encoder.parameters())
        assert out["logits"].shape == (1, 192, 192)
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if k.startswith("backbone.")
            or k.startswith(("head.query_encoder.", "head.refine.", "head.population."))
        }
        exported = Population()
        exported.load_state_dict(state, strict=True)
        with torch.no_grad():
            model.eval()
            feature = backbone_features(model.backbone, b["image"], 48)
            coords = torch.stack(
                torch.meshgrid(
                    torch.linspace(-1, 1, 48, device=device),
                    torch.linspace(-1, 1, 48, device=device),
                    indexing="ij",
                )[::-1]
            )[None]
            projected = model.head.query_encoder[0](torch.cat([feature, coords], 1))
            z = exported.logits(
                projected.cpu()[:, None], [(0, 0, 384, 384)], 0, side=192
            )
            output = model(b)["population_logits"].cpu()[:, None]
            # Deployment returns to the 384 letterbox canvas before cropping.
            output = torch.nn.functional.interpolate(
                output, (384, 384), mode="bilinear", align_corners=False
            )
            output = torch.nn.functional.interpolate(
                output, (192, 192), mode="bilinear", align_corners=False
            )[:, 0]
            assert torch.allclose(z, output, rtol=1e-4, atol=1e-4), float(
                (z - output).abs().max()
            )
        results.append(
            dict(
                device=device,
                loss=float(loss.detach()),
                gradients="pass",
                population_export="pass",
            )
        )
        del model, exported
        if device != "cpu":
            torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
