"""Identity -> conditional head -> layer4 -> population-only candidate selection."""

from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from .engine import (
    JointModel,
    RunLog,
    atomic_torch,
    load,
    autocast,
    fit_batch_size,
    validate_joint,
    native_logits,
)
from .conditional import ConditionalSaliency, conditional_loss
from .identity import IdentityBags, identity_loss, retrieval
from .io import save, digest


def train_identity(corpus, out, device, args):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return load(out / "best.pt")["support_encoder"]
    torch.manual_seed(args.seed)
    bags = IdentityBags(corpus)
    encoder = ConditionalSaliency(3584).support_encoder.to(device)
    classifier = nn.Linear(128, len(bags.people)).to(device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=3e-4,
        weight_decay=1e-4,
    )
    epochs, steps = (1, 2) if getattr(args, "technical_smoke", False) else (40, 128)
    log = RunLog(
        out,
        dict(
            fingerprint=corpus.fingerprint,
            seed=args.seed,
            stage="identity",
            epochs=epochs,
            steps=steps,
        ),
        args.wandb,
    )
    best = -1.0
    stale = 0
    epoch0 = 0
    if (out / "last.pt").exists():
        ck = load(out / "last.pt", device)
        encoder.load_state_dict(ck["support_encoder"])
        classifier.load_state_dict(ck["classifier"])
        opt.load_state_dict(ck["optimizer"])
        best = ck["best"]
        stale = ck["stale"]
        epoch0 = ck["epoch"]
    save(out / "people.json", dict(included=bags.people, excluded=bags.excluded))
    try:
        for epoch in range(epoch0, epochs):
            encoder.train()
            losses = []
            bar = tqdm(
                range(steps),
                desc=f"Identity epoch {epoch + 1}",
                unit="batch",
                dynamic_ncols=True,
            )
            for step in bar:
                source = sorted(bags.by_source)[step % len(bags.by_source)]
                x, y = bags.batch(args.seed + epoch * 100003 + step, source)
                opt.zero_grad(set_to_none=True)
                loss, _ = identity_loss(encoder, classifier, x.to(device), y.to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Identity loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(classifier.parameters()), 1.0
                )
                opt.step()
                losses.append(float(loss.detach()))
                bar.set_postfix(
                    loss=f"{np.mean(losses):.4f}",
                    lr=f"{opt.param_groups[0]['lr']:.2g}",
                    refresh=False,
                )
            result = retrieval(encoder, bags)
            score = float(np.mean([r["mrr"] for r in result]))
            improved = score > best
            best = max(best, score)
            stale = 0 if improved else stale + 1
            ck = dict(
                support_encoder=encoder.state_dict(),
                classifier=classifier.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                best=best,
                stale=stale,
            )
            atomic_torch(out / "last.pt", ck)
            if improved:
                atomic_torch(out / "best.pt", ck)
            log.log(
                dict(
                    epoch=epoch + 1,
                    loss=float(np.mean(losses)),
                    mrr=score,
                    best_mrr=best,
                    new_best=improved,
                )
            )
            if stale >= 6:
                break
        save(
            out / "complete.json",
            dict(best_mrr=best, checkpoint_sha256=digest(out / "best.pt")),
        )
    finally:
        log.close()
    return load(out / "best.pt")["support_encoder"]


def train_joint(corpus, out, device, args, stage, initial):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image_mode = stage != "joint"
    population = stage == "population"
    grid = 192 if image_mode else 96
    torch.manual_seed(args.seed)
    model = JointModel(finetune=image_mode).to(device)
    if stage == "joint":
        model.head.support_encoder.load_state_dict(initial)
    elif stage == "resolution":
        model.head.load_state_dict(
            initial["model"]["head"]
            if "head" in initial["model"]
            else {
                k[5:]: v for k, v in initial["model"].items() if k.startswith("head.")
            }
        )
    else:
        model.load_state_dict(initial["model"])
    model.head.support_encoder.requires_grad_(False)
    if population:
        model.head.requires_grad_(False)
        for layer in (
            model.head.query_encoder,
            model.head.refine,
            model.head.population,
        ):
            layer.requires_grad_(True)
    head_lr = 1e-4 if population else 3e-4
    params = [
        dict(params=[p for p in model.head.parameters() if p.requires_grad], lr=head_lr)
    ]
    if image_mode:
        params.append(
            dict(
                params=[p for p in model.backbone.parameters() if p.requires_grad],
                lr=head_lr / 30,
            )
        )
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=str(device).startswith("cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=2, factor=0.5
    )
    epochs = 10 if population else 40 if image_mode else 30
    episodes = 4096 if population or not image_mode else 1024
    if getattr(args, "technical_smoke", False):
        epochs = 1
        episodes = 16
    config = dict(
        stage=stage,
        fingerprint=corpus.fingerprint,
        seed=args.seed,
        epochs=epochs,
        episodes=episodes,
        effective_batch=8 if population else 16,
        selection="macro dataset/person validation gain over uniform",
    )
    log = RunLog(out, config, args.wandb)
    if (out / "complete.json").exists():
        log.close()
        return load(out / "best.pt")
    # Probe without updating weights or optimizer; gradient accumulation preserves the effective batch.
    indices = corpus.sample(64, args.seed)
    model.train()

    def objective(b):
        output = model(b)
        if population:
            z = native_logits(output["population_logits"], b["box"])
            return (
                -(z.flatten(1).log_softmax(1) * b["native_points"].flatten(1))
                .sum(1)
                .mean()
            )
        return conditional_loss(output, b["points"], b["target"], b["valid"])[0]

    def probe(n):
        opt.zero_grad(set_to_none=True)
        b = corpus.batch(indices[:n], device, grid, image_mode, training=True)
        with autocast(device):
            loss = objective(b)
        scaler.scale(loss).backward()
        opt.zero_grad(set_to_none=True)

    batch, timings = fit_batch_size(
        probe,
        1 if getattr(args, "technical_smoke", False) else config["effective_batch"],
        device,
    )
    save(out / "throughput.json", dict(device=device, microbatch=batch, probes=timings))
    best = -float("inf")
    stale = 0
    epoch0 = 0
    step = 0
    if (out / "last.pt").exists():
        ck = load(out / "last.pt", device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        best = ck["best"]
        stale = ck["stale"]
        epoch0 = ck["epoch"]
        step = ck["step"]

    def checkpoint(epoch):
        return dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            best=best,
            stale=stale,
            epoch=epoch,
            step=step,
            config=config,
        )

    try:
        if not (out / "best.pt").exists():
            best, per = validate_joint(
                model, corpus, device, grid, image_mode, batch, population
            )
            atomic_torch(out / "best.pt", checkpoint(0))
            log.log(dict(epoch=0, validation_gain=best, per_dataset=per))
        for epoch in range(epoch0, epochs):
            ids = corpus.sample(episodes, args.seed + epoch * 10000019)
            model.train()
            started = time.monotonic()
            losses = []
            effective = config["effective_batch"]
            bar = tqdm(
                range(0, len(ids), effective),
                desc=f"{stage} epoch {epoch + 1}",
                unit="batch",
                dynamic_ncols=True,
            )
            for offset in bar:
                current = ids[offset : offset + effective]
                opt.zero_grad(set_to_none=True)
                for pos in range(0, len(current), batch):
                    part = current[pos : pos + batch]
                    b = corpus.batch(
                        part,
                        device,
                        grid,
                        image_mode,
                        args.seed + epoch * 10000019 + offset + pos,
                        True,
                    )
                    with autocast(device):
                        loss = objective(b)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Training loss")
                    scaler.scale(loss * len(part) / len(current)).backward()
                    losses.append(float(loss.detach()))
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(opt)
                scaler.update()
                step += 1
                bar.set_postfix(
                    loss=f"{np.mean(losses):.4f}",
                    lr=f"{opt.param_groups[0]['lr']:.2g}",
                    microbatch=batch,
                    refresh=False,
                )
            score, per = validate_joint(
                model, corpus, device, grid, image_mode, batch, population
            )
            improved = score > best
            best = max(best, score)
            stale = 0 if improved else stale + 1
            scheduler.step(score)
            ck = checkpoint(epoch + 1)
            atomic_torch(out / "last.pt", ck)
            if improved:
                atomic_torch(out / "best.pt", ck)
            log.log(
                dict(
                    epoch=epoch + 1,
                    step=step,
                    loss=float(np.mean(losses)),
                    validation_gain=score,
                    per_dataset=per,
                    seconds=time.monotonic() - started,
                    microbatch=batch,
                    best_gain=best,
                    new_best=improved,
                )
            )
            if stale >= 6:
                break
        save(
            out / "complete.json",
            dict(
                best_gain=best,
                best_epoch=load(out / "best.pt")["epoch"],
                checkpoint_sha256=digest(out / "best.pt"),
            ),
        )
    finally:
        log.close()
    return load(out / "best.pt")


def export_population(path, state):
    """Resume without changing byte fingerprints of an identical model export."""
    path = Path(path)
    if path.exists():
        existing = load(path)
        if existing.keys() != state.keys() or any(
            existing[k].dtype != v.dtype
            or existing[k].shape != v.shape
            or not torch.equal(existing[k], v.detach().cpu())
            for k, v in state.items()
        ):
            raise ValueError("Stale population export: " + str(path))
        return path
    atomic_torch(path, state)
    return path


def train_base(corpus, work, device, args):
    identity = train_identity(corpus, work / "identity", device, args)
    joint = train_joint(corpus, work / "joint", device, args, "joint", identity)
    resolution = train_joint(
        corpus, work / "resolution", device, args, "resolution", joint
    )
    population = train_joint(
        corpus, work / "population", device, args, "population", resolution
    )
    # Export the image-only path; conditioning on personal history is used during training.
    state = {
        k: v
        for k, v in population["model"].items()
        if k.startswith("backbone.")
        or k.startswith(("head.query_encoder.", "head.refine.", "head.population."))
    }
    from .._networks import Population

    test = Population()
    test.load_state_dict(state, strict=True)
    return export_population(work / "population.pt", state)
