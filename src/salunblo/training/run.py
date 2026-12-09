"""Standalone native-Windows recipe; a dry-run is the default."""

import argparse
import gc
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time

import torch
from .engine import TrainingCorpus, JointModel, fit_batch_size, atomic_torch
from .io import save, read, digest


def pca_worker(root, work, assets, device):
    from .artifacts import fit_pca

    torch.set_num_threads(2)
    fit_pca(TrainingCorpus(root, work), assets, work, device)


def select_device(corpus, devices, work):
    """Benchmark the actual trainable layer4 path on each GPU, without optimizer updates."""
    if len(devices) == 1:
        return devices[0]
    from .conditional import conditional_loss
    from .engine import autocast

    measurements = []
    ids = corpus.sample(16, 7)
    for device in devices:
        model = JointModel(finetune=True).to(device).train()
        model.head.support_encoder.requires_grad_(False)

        def operation(n, model=model):
            model.zero_grad(set_to_none=True)
            b = corpus.batch(ids[:n], device, 192, True)
            with autocast(device):
                output = model(b)
                loss = conditional_loss(output, b["points"], b["target"], b["valid"])[0]
            loss.backward()
            model.zero_grad(set_to_none=True)

        batch, timings = fit_batch_size(operation, 16, device)
        measurements.append(
            dict(
                device=device,
                batch=batch,
                timings=timings,
                throughput=max(r["items_per_second"] for r in timings),
            )
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save(Path(work) / "gpu_training_benchmark.json", measurements)
    return max(measurements, key=lambda r: r["throughput"])["device"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--devices",
        default="0,1",
        help="Comma-separated physical CUDA indices, or cpu for technical checks",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--wandb", choices=["online", "offline", "disabled"], default="disabled"
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["base", "composition", "evaluate"],
        default=["base", "composition", "evaluate"],
    )
    parser.add_argument("--metric-workers", type=int, default=0)
    parser.add_argument("--eval-threads", type=int, default=2)
    parser.add_argument("--eval-cache-mb", type=int, default=2048)
    parser.add_argument("--compute", action="store_true")
    args = parser.parse_args()
    args.prepared = args.prepared.resolve()
    args.output = args.output.resolve()
    if args.eval_threads < 1 or args.eval_cache_mb < 0:
        parser.error("eval-threads must be positive and eval-cache-mb nonnegative")
    devices = (
        ["cpu"]
        if args.devices == "cpu"
        else ["cuda:" + str(int(v.strip())) for v in args.devices.split(",")]
    )
    if len(set(devices)) != len(devices):
        parser.error("Duplicate device")
    audit = read(args.prepared / "audit.json")
    for name, sha in audit["files"].items():
        if digest(args.prepared / name) != sha:
            raise ValueError("Changed prepared file: " + name)
    if audit["errors"]:
        raise ValueError("Dataset audit failed")
    plan = dict(
        prepared=str(args.prepared),
        output=str(args.output),
        devices=devices,
        stages=args.stages,
        seed=args.seed,
        wandb=args.wandb,
        free_GiB=round(
            shutil.disk_usage(
                args.output.parent if args.output.parent.exists() else Path.cwd()
            ).free
            / 1024**3,
            1,
        ),
        pipeline=[
            "ImageNet frozen feature cache (dynamic two-GPU jobs)",
            "identity pretraining",
            "joint conditional head",
            "ResNet layer4 refinement",
            "population-only candidate including epoch0",
            "train-only PCA, dataset initializers, personal head, DeepGaze centers",
            "portable bundle",
            "validation/test/external evaluation; own/population/matched-own/wrong",
        ],
        no_test_selection=True,
        compute=args.compute,
    )
    print(json.dumps(plan, indent=2), flush=True)
    if not args.compute:
        return
    for device in devices:
        if device != "cpu":
            index = int(device.split(":")[1])
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise ValueError("Unavailable GPU " + device)
    args.output.mkdir(parents=True, exist_ok=True)
    contract = dict(
        prepared_sha256=digest(args.prepared / "audit.json"),
        seed=args.seed,
        version="salunblo-retrain-v1",
    )
    path = args.output / "recipe.json"
    if path.exists() and read(path) != contract:
        raise ValueError("Run directory belongs to another recipe")
    save(path, contract)
    torch.set_num_threads(4)
    corpus = TrainingCorpus(args.prepared, args.output)
    assets = args.output / "public-pretrained"
    from .pretrained import prepare

    if "base" in args.stages or "composition" in args.stages:
        prepare(assets)
    background = None
    try:
        if "base" in args.stages:
            from .cache import build_cache
            from .base import train_base

            build_cache(corpus, devices)
            device = select_device(corpus, devices, args.output)
            # DINO/PCA is independent of base training. Use the other GPU concurrently.
            if len(devices) > 1 and not (args.output / "pca.pt").exists():
                other = next(d for d in devices if d != device)
                background = mp.get_context("spawn").Process(
                    target=pca_worker,
                    args=(str(args.prepared), str(args.output), str(assets), other),
                )
                background.start()
            train_base(corpus, args.output, device, args)
            if background:
                while background.is_alive():
                    print(
                        "Population complete; waiting for train-only DINO PCA worker",
                        flush=True,
                    )
                    background.join(30)
                if background.exitcode:
                    raise RuntimeError("PCA worker failed; resume composition stage")
        if "composition" in args.stages:
            from .artifacts import fit_pca
            from .composition import (
                prepare_bundle,
                provider_for,
                fit_initializers_parallel,
                train_head,
                fit_centers,
                finish_bundle,
            )

            device = devices[0]
            fit_pca(corpus, assets, args.output, device)
            bundle = prepare_bundle(args.output, assets)
            fit_initializers_parallel(corpus, bundle, args.output, devices)
            p = provider_for(bundle, args.output, device)
            head = train_head(corpus, p, args.output, args)
            atomic_torch(bundle / "head.pt", head)
            fit_centers(corpus, p, head, bundle, args.output)
            finish_bundle(corpus, bundle, args.output, args)
            del p
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
        if "evaluate" in args.stages:
            from .evaluate import evaluate
            from .._weights import resolve

            bundle = args.output / "bundle"
            resolve(weights_path=bundle)
            evaluate(
                corpus,
                args.output,
                bundle,
                devices,
                args.metric_workers,
                args.eval_threads,
                args.eval_cache_mb,
            )
            if args.wandb != "disabled":
                import wandb

                wb = wandb.init(
                    project="ui-freeview-se-net",
                    name=args.output.name + "-evaluation",
                    mode=args.wandb,
                    config=contract,
                )
                try:
                    result = read(args.output / "results.json")
                    for row in result["summary"]:
                        prefix = "/".join(
                            [row["dataset"], row["split"], row["control"]]
                        )
                        wb.summary[prefix + "/area_retention_auc"] = row[
                            "area_retention_auc"
                        ]
                        for metric, value in row["metrics"].items():
                            if value is not None:
                                wb.summary[prefix + "/" + metric] = value
                    artifact = wandb.Artifact(
                        args.output.name + "-results", type="evaluation"
                    )
                    artifact.add_file(str(args.output / "results.json"))
                    artifact.add_file(str(bundle / "manifest.json"))
                    wb.log_artifact(artifact)
                finally:
                    wb.finish()
        save(
            args.output / "requested_stages_complete.json",
            dict(stages=args.stages, finished=time.time()),
        )
    finally:
        if background and background.is_alive():
            background.terminate()
            background.join()


if __name__ == "__main__":
    mp.freeze_support()
    main()
