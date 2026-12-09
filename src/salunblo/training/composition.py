"""Fit composition artifacts from the prepared training split."""

from collections import defaultdict
from contextlib import ExitStack
import copy
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .._composition import Composition, resize
from .._math import BiasParameters, make_residual_model, calibrated
from .._networks import load_networks
from .._progress import progress_scope, report_progress, bar as progress_bar
from .artifacts import DiskProvider, add_observations
from .engine import atomic_torch, load, RunLog
from .io import save, token, digest, implementation_fingerprint, numerical_environment

CALIBRATION = dict(
    scales=[128, 192, 256, 320, 384, 448, 512, 640, 768, 1024],
    adapt_epochs=28,
    adapt_lr=0.01,
    profile_batch=8,
    reg=0.0,
    seed=7,
)


def link_file(source, dest):
    if dest.exists():
        if digest(source) != digest(dest):
            raise ValueError("Stale bundle file: " + str(dest))
        return
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def prepare_bundle(work, assets):
    bundle = Path(work) / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("dino.pt", "clip_visual.pt", "deepgaze.pt", "centerbias.npy"):
        link_file(Path(assets) / name, bundle / name)
    for name in ("population.pt", "pca.pt"):
        link_file(Path(work) / name, bundle / name)
    return bundle


def provider_for(bundle, work, device):
    bundle = Path(bundle)
    initial = (
        load(bundle / "initializers.pt")
        if (bundle / "initializers.pt").exists()
        else [BiasParameters("D", 10, 4).state_dict()]
    )
    signature = token(
        {
            n: digest(bundle / n)
            for n in (
                "population.pt",
                "pca.pt",
                "dino.pt",
                "clip_visual.pt",
                "deepgaze.pt",
                "centerbias.npy",
            )
        }
        | {
            "calibration": CALIBRATION,
            "implementation": implementation_fingerprint(),
            "environment": numerical_environment(),
            "device": str(device),
        }
    )
    return DiskProvider(
        load_networks(bundle, device),
        load(bundle / "pca.pt"),
        initial,
        np.load(bundle / "centerbias.npy"),
        CALIBRATION,
        device,
        cache_dir=Path(work) / "composition_cache",
        signature=signature,
    )


def build_moments(corpus, p, work):
    """Own/wrong history matched by screenshot, with coverage explicitly recorded."""
    path = Path(work) / "head_data.pt"
    signature = token([corpus.fingerprint, str(p.disk)])
    if path.exists():
        state = load(path)
        if state["signature"] != signature:
            raise ValueError("Stale personal-head inputs")
        return state["train"], state["validation"], state["audit"]
    by_image = defaultdict(dict)
    for r in corpus.records:
        if r["split"] == "train" and r["identity_verified"]:
            by_image[r["image_id"]][r["subject"]] = r["id"]
    train = []
    validation = []
    audit = []
    image_assets = {}

    def compact_asset(i):
        image_id = corpus.records[int(i)]["image_id"]
        if image_id not in image_assets:
            a = p.semantic_asset(i)
            image_assets[image_id] = dict(
                x=a["x"].cpu(), base=resize(a["base"], 24).cpu()
            )
        return image_assets[image_id]

    for key, h in tqdm(corpus.histories.items(), desc="Personal-head histories"):
        if not h["owner"].startswith(("ueyes:", "mobile_ui:")):
            continue
        source = h["owner"].split(":")[0]
        support = h["short"]
        query = [
            str(i)
            for i in corpus.by_split["validation"]
            if corpus.records[i]["history_key"] == key
        ]
        tq = h["train_queries"]
        if not support or not tq:
            continue
        coverage = defaultdict(list)
        for i in support:
            r = corpus.records[int(i)]
            for donor, j in by_image[r["image_id"]].items():
                if donor != h["owner"]:
                    coverage[donor].append((i, j))
        donor = (
            max(sorted(coverage), key=lambda u: len(coverage[u])) if coverage else None
        )
        pairs = coverage[donor] if donor else []
        p.clear()
        add_observations(
            p, corpus, list(dict.fromkeys(support + [j for _, j in pairs]))
        )

        def moment(i):
            a = compact_asset(i)
            base = a["base"].flatten().softmax(0).reshape(24, 24)
            return (a["x"] * (p.target(i, 24).cpu() - base)[None]).sum((1, 2))

        with torch.no_grad():
            own = torch.stack([moment(i) for i in support]).mean(0)
            # Use the same images for both observers to isolate personal fixation differences.
            matched = (
                torch.stack([moment(i) for i, _ in pairs]).mean(0) if pairs else own
            )
            wrong = torch.stack([moment(j) for _, j in pairs]).mean(0) if pairs else own
        audit.append(
            dict(
                history_key=key,
                owner=h["owner"],
                support=len(support),
                donor=donor,
                matched_screens=len(pairs),
            )
        )
        for split, indices, dest in [
            ("train", tq, train),
            ("validation", query, validation),
        ]:
            for i in indices:
                r = corpus.records[int(i)]
                if r["split"] != split:
                    raise ValueError("Head split violation")
                p.clear()
                add_observations(p, corpus, [i])
                with torch.no_grad():
                    a = compact_asset(i)
                    dest.append(
                        dict(
                            id=i,
                            owner=h["owner"],
                            source=source,
                            own=own,
                            matched=matched,
                            wrong=wrong,
                            paired=bool(pairs),
                            x=a["x"],
                            base=a["base"],
                            target=p.target(i, 24).cpu(),
                        )
                    )
    if not train or not validation:
        raise ValueError("Insufficient personalized head data")
    atomic_torch(
        path, dict(signature=signature, train=train, validation=validation, audit=audit)
    )
    p.clear()
    return train, validation, audit


def train_head(corpus, p, work, args):
    out = Path(work) / "head"
    out.mkdir(exist_ok=True)
    if (out / "complete.json").exists():
        return load(out / "best.pt")["model"]
    train, valid, audit = build_moments(corpus, p, work)
    save(out / "history_audit.json", audit)
    torch.manual_seed(54)
    device = p.device
    model = make_residual_model().to(device)
    torch.nn.init.zeros_(model[-1].weight)
    torch.nn.init.zeros_(model[-1].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    log = RunLog(
        out,
        dict(
            fingerprint=corpus.fingerprint,
            seed=54,
            steps=2500,
            batch=64,
            contrast=0.5,
            selection="UEyes/Mobile UI validation NLL, equal datasets",
            history="same-category20, matched-screen contrast",
        ),
        args.wandb,
    )

    def calc(items, key):
        x = torch.stack([r["x"] for r in items]).to(device)
        base = torch.stack([r["base"] for r in items]).to(device)
        w = 0.5 * model(torch.stack([r[key] for r in items]).to(device)).tanh()
        delta = torch.einsum("bc,bchw->bhw", w, x)
        gt = torch.stack([r["target"] for r in items]).to(device)
        nll = -((base + delta).flatten(1).log_softmax(1) * gt.flatten(1)).sum(1)
        return nll, delta

    @torch.no_grad()
    def validation():
        per = {}
        for source in ("ueyes", "mobile_ui"):
            part = [r for r in valid if r["source"] == source]
            values = []
            for start in range(0, len(part), 32):
                values += calc(part[start : start + 32], "own")[0].cpu().tolist()
            if not values:
                raise ValueError("Missing validation dataset " + source)
            per[source] = float(np.mean(values))
        return float(np.mean(list(per.values()))), per

    pools = defaultdict(lambda: defaultdict(list))
    for r in train:
        pools[r["source"]][r["owner"]].append(r)
    best, _ = validation()
    beststate = copy.deepcopy(model.state_dict())
    stale = 0
    startstep = 0
    beststep = 0
    if (out / "last.pt").exists():
        ck = load(out / "last.pt", device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        best, stale, startstep, beststep = (
            ck["best"],
            ck["stale"],
            ck["step"],
            ck["beststep"],
        )
        beststate = load(out / "best.pt")["model"]
    else:
        atomic_torch(out / "best.pt", dict(model=beststate, step=0))
    try:
        bar = tqdm(
            range(startstep, 2500),
            desc="Personal head",
            unit="step",
            dynamic_ncols=True,
        )
        for step in bar:
            rng = random.Random(54 + step)
            batch = []
            for _ in range(64):
                people = pools[rng.choice(sorted(pools))]
                batch.append(rng.choice(people[rng.choice(sorted(people))]))
            nll, delta = calc(batch, "own")
            loss = nll.mean() + 0.01 * delta.square().mean()
            paired = [r for r in batch if r["paired"]]
            if paired:
                own, _ = calc(paired, "matched")
                wrong, _ = calc(paired, "wrong")
                loss += 0.5 * F.softplus((own - wrong) * 5).mean() / 5
            if not torch.isfinite(loss):
                raise FloatingPointError("Personal head loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bar.set_postfix(
                loss=f"{float(loss.detach()):.4f}",
                best_val=f"{best:.4f}",
                refresh=False,
            )
            if (step + 1) % 250 == 0:
                score, per = validation()
                if score < best:
                    best, stale, beststep = score, 0, step + 1
                    beststate = copy.deepcopy(model.state_dict())
                    atomic_torch(out / "best.pt", dict(model=beststate, step=beststep))
                else:
                    stale += 1
                atomic_torch(
                    out / "last.pt",
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        best=best,
                        stale=stale,
                        step=step + 1,
                        beststep=beststep,
                    ),
                )
                log.log(
                    dict(
                        step=step + 1,
                        loss=float(loss.detach()),
                        validation_nll=score,
                        per_dataset=per,
                        best_validation_nll=best,
                        best_step=beststep,
                    )
                )
                if stale >= 4:
                    break
        save(out / "complete.json", dict(best_validation_nll=best, best_step=beststep))
    finally:
        log.close()
    return beststate


def fit_initializers(corpus, p, bundle, work, sources=None):
    path = bundle / "initializers.pt"
    if path.exists() and sources is None:
        return
    states = []
    audit = []
    for source in sources or ("ueyes", "mobile_ui", "websaliency"):
        p.clear()
        grouped = defaultdict(list)
        for i in corpus.by_split["train"]:
            r = corpus.records[i]
            if corpus.image(r)["source"] == source:
                grouped[r["image_id"]].append(i)
        # Every screen contributes once; multiple observers supply its population labels.
        keys = []
        for image_id, indices in progress_bar(
            sorted(grouped.items()),
            desc=f"{source}: loading training screens",
            unit="image",
        ):
            key = "population:" + image_id
            keys.append(key)
            xy = np.concatenate([np.asarray(corpus.records[i]["xy"]) for i in indices])
            p.add(key, corpus.open(corpus.records[indices[0]]), xy)
        if len(keys) < 2:
            raise ValueError("Insufficient source initializer data: " + source)
        with torch.enable_grad(), progress_scope(True):
            state = p.fit_local(keys)
        states.append(state["weights"])
        audit.append(dict(source=source, train_images=sorted(grouped)))
    if sources is not None:
        p.clear()
        return states, audit
    atomic_torch(path, states)
    save(Path(work) / "initializer_audit.json", audit)
    p.clear()


def initializer_worker(root, work, bundle, device, queue, events):
    from queue import Empty
    from .engine import TrainingCorpus

    torch.set_num_threads(2)
    corpus = TrainingCorpus(root, work)
    bundle = Path(bundle)
    events.put(
        dict(
            device=device,
            source="setup",
            desc="Loading models",
            n=0,
            total=None,
            unit="stage",
        )
    )
    p = provider_for(bundle, work, device)
    while True:
        try:
            source = queue.get(timeout=2)
        except Empty:
            break
        path = Path(work) / "source_initializers" / (source + ".pt")
        signature = token([corpus.fingerprint, str(p.disk), source])
        if path.exists():
            if load(path)["signature"] != signature:
                raise ValueError("Stale source initializer")
            continue

        def report(event):
            events.put(dict(event, device=device, source=source))

        with report_progress(report):
            states, audit = fit_initializers(corpus, p, bundle, work, [source])
        atomic_torch(
            path, dict(signature=signature, states=states, audit=audit, device=device)
        )
        report(dict(desc="Saved initializer", n=1, total=1, unit="stage"))


def fit_initializers_parallel(corpus, bundle, work, devices):
    import multiprocessing as mp
    from queue import Empty

    if (bundle / "initializers.pt").exists():
        return
    folder = Path(work) / "source_initializers"
    folder.mkdir(exist_ok=True)
    sources = ["ueyes", "mobile_ui", "websaliency"]
    context = mp.get_context("spawn")
    queue = context.Queue()
    events = context.Queue()
    for source in sources:
        queue.put(source)
    processes = [
        context.Process(
            target=initializer_worker,
            args=(str(corpus.root), str(work), str(bundle), device, queue, events),
        )
        for device in devices
    ]
    for process in processes:
        process.start()
    with ExitStack() as stack:
        bar = stack.enter_context(
            tqdm(
                total=len(sources),
                desc="Training dataset initializers",
                position=0,
                dynamic_ncols=True,
            )
        )
        workers = {
            device: stack.enter_context(
                tqdm(
                    total=None,
                    desc=f"{device}: starting worker",
                    position=i + 1,
                    dynamic_ncols=True,
                )
            )
            for i, device in enumerate(devices)
        }
        labels = {}
        last_update = {d: time.monotonic() for d in devices}
        while any(p.is_alive() for p in processes):
            latest = {}
            while True:
                try:
                    event = events.get_nowait()
                except Empty:
                    break
                latest[event["device"]] = event
            for device, event in latest.items():
                worker = workers[device]
                label = f"{device} / {event['source']}: {event['desc']}"
                if labels.get(device) != label or event["n"] < worker.n:
                    worker.reset(total=event["total"])
                    worker.unit = event["unit"]
                    worker.set_description(label)
                    labels[device] = label
                worker.total = event["total"]
                worker.update(event["n"] - worker.n)
                last_update[device] = time.monotonic()
            for device, worker in workers.items():
                worker.set_postfix_str(
                    f"last progress {time.monotonic() - last_update[device]:.0f}s ago"
                )
            done = sum((folder / (source + ".pt")).exists() for source in sources)
            bar.update(done - bar.n)
            if any(p.exitcode not in (None, 0) for p in processes):
                for p in processes:
                    if p.is_alive():
                        p.terminate()
                break
            time.sleep(1)
        done = sum((folder / (source + ".pt")).exists() for source in sources)
        bar.update(done - bar.n)
    for process in processes:
        process.join()
    queue.close()
    events.close()
    if any(p.exitcode for p in processes):
        raise RuntimeError("Dataset initializer worker failed; rerun to resume")
    states = []
    audit = []
    for source in sources:
        value = load(folder / (source + ".pt"))
        states += value["states"]
        audit += value["audit"]
    atomic_torch(bundle / "initializers.pt", states)
    save(Path(work) / "initializer_audit.json", audit)


def fit_centers(corpus, p, head, bundle, work):
    path = bundle / "centers.json"
    if path.exists():
        return
    composition = Composition(p, head, {"pooled": [0.0] * 9})
    sources = defaultdict(list)
    audit = []
    for key, h in tqdm(corpus.histories.items(), desc="Training-only DeepGaze centers"):
        if not h["owner"].startswith(("ueyes:", "mobile_ui:")) or len(h["short"]) < 2:
            continue
        ids = h["short"]
        if any(corpus.records[int(i)]["split"] != "train" for i in ids):
            raise ValueError("Center calibration split violation")
        p.clear()
        add_observations(p, corpus, ids)
        _, z, _, t = composition.tensors(ids)
        pr = composition.prior(ids, ids)
        w = torch.zeros(9, device=p.device, requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.025)
        for _ in range(100):
            prediction = calibrated(z, w, pr)
            loss = (
                -(prediction.flatten(1).log_softmax(1) * t.flatten(1)).sum(1).mean()
                + 0.1 * w.tanh().square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sources[h["owner"].split(":")[0]].append((h["owner"], w.detach().tanh().cpu()))
        audit.append(dict(owner=h["owner"], category=h["category"], support=ids))
    centers = {}
    for source, values in sources.items():
        # Same-category profiles are first averaged per person, then across people.
        people = defaultdict(list)
        for owner, v in values:
            people[owner].append(v)
        v = torch.stack([torch.stack(v).mean(0) for v in people.values()]).mean(0)
        centers[source] = torch.atanh(v.clamp(-0.999, 0.999)).tolist()
    centers["pooled"] = torch.atanh(
        torch.stack([torch.tensor(v).tanh() for v in centers.values()])
        .mean(0)
        .clamp(-0.999, 0.999)
    ).tolist()
    save(path, centers)
    save(Path(work) / "center_audit.json", audit)
    p.clear()


def finish_bundle(corpus, bundle, work, args):
    required = [
        "population.pt",
        "head.pt",
        "pca.pt",
        "initializers.pt",
        "centers.json",
        "dino.pt",
        "clip_visual.pt",
        "deepgaze.pt",
        "centerbias.npy",
    ]
    manifest = dict(
        format_version=1,
        architecture="composition156",
        calibration=CALIBRATION,
        files={n: digest(bundle / n) for n in required},
        training=dict(
            protocol="salunblo-retrain-v1",
            seed=args.seed,
            prepared_fingerprint=corpus.fingerprint,
            history="20/80/all; UEyes same category",
            external_query_labels_used=False,
            official_tests_preserved=True,
            deviations=[
                "New screen splits and same-category histories; public pretrained encoders retained.",
                "PCA fitted on all new training images, not the historical capped research cohort.",
                "Identity people are shared across image splits, as requested.",
                "Source calibration pools raw fixations per image; observers with more fixations have more prior mass.",
            ],
        ),
    )
    save(bundle / "manifest.json", manifest)
    from .._weights import resolve

    resolve(weights_path=bundle)
    save(
        Path(work) / "training_complete.json",
        dict(
            bundle=str(bundle.resolve()),
            manifest_sha256=digest(bundle / "manifest.json"),
        ),
    )
