"""Held-out inference on five sources, profiles fitted only from declared support."""

from collections import defaultdict
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import time
import uuid
import numpy as np
import torch
from filelock import FileLock
from scipy.special import logsumexp
from .._composition import Composition
from .._progress import progress_scope
from .artifacts import add_observations
from .composition import provider_for
from .engine import TrainingCorpus, load, atomic_torch
from .io import (
    save,
    read,
    token,
    digest,
    implementation_fingerprint,
    numerical_environment,
)
from .metrics import retention, evaluate_upstream, upstream, COMMIT as METRICS_COMMIT


def evaluation_context(corpus, bundle, devices, threads):
    bundle = Path(bundle)
    manifest = read(bundle / "manifest.json")
    for name, expected in manifest["files"].items():
        if digest(bundle / name) != expected:
            raise ValueError("Changed evaluation weight: " + name)
    return dict(
        version=2,
        bundle_sha256=digest(bundle / "manifest.json"),
        prepared=corpus.fingerprint,
        implementation=implementation_fingerprint(),
        environment=numerical_environment(),
        devices=list(devices),
        threads=threads,
    )


def prepare_evaluation(work, context):
    """Keep old/unsigned runs for inspection; never mix them with a new run."""
    work = Path(work)
    out = work / "evaluation"
    marker = out / "run.json"
    if marker.exists() and read(marker) == context:
        return out
    result = work / "results.json"
    if out.exists() or result.exists():
        archive = work / "evaluation-archive" / uuid.uuid4().hex
        archive.mkdir(parents=True)
        if out.exists():
            out.rename(archive / "evaluation")
        if result.exists():
            result.rename(archive / "results.json")
    out.mkdir(parents=True)
    save(marker, context)
    return out


def job_signature(job, context):
    return token(dict(job=job, context=context))


def jobs_for(corpus):
    jobs = []
    for key, h in corpus.histories.items():
        queries = [
            str(i)
            for split in ("validation", "test", "external_validation")
            for i in corpus.by_split[split]
            if corpus.records[i]["history_key"] == key
        ]
        if not queries:
            continue
        source = corpus.image(corpus.records[int(queries[0])])["source"]
        # Population means no fixation history at all, including no dataset-history adaptation.
        controls = [
            ("population", [], [], []),
            ("own", h["short"], h["extended"], h["full"]),
        ]
        if not h["owner"].startswith("dataset:"):
            candidates = defaultdict(dict)
            allowed = {corpus.records[int(i)]["image_id"]: i for i in h["full"]}
            for r in corpus.records:
                if (
                    r["split"] not in ("train", "external_support")
                    or r["subject"] == h["owner"]
                ):
                    continue
                if r["image_id"] in allowed:
                    candidates[r["subject"]][r["image_id"]] = r["id"]
            if candidates:
                donor = max(sorted(candidates), key=lambda u: len(candidates[u]))
                other = candidates[donor]
                own = [
                    i for i in h["full"] if corpus.records[int(i)]["image_id"] in other
                ]
                wrong = [other[corpus.records[int(i)]["image_id"]] for i in own]
                controls.extend(
                    [
                        ("own_matched", own[:20], own[:80], own),
                        ("wrong", wrong[:20], wrong[:80], wrong),
                    ]
                )
        for control, short, extended, full in controls:
            qgroups = {
                corpus.image(corpus.records[int(i)])["split_group"] for i in queries
            }
            if qgroups & {
                corpus.image(corpus.records[int(i)])["split_group"] for i in full
            }:
                raise ValueError("Evaluation target leaked into history")
            jobs.append(
                dict(
                    id=token([key, control])[:20],
                    owner=h["owner"],
                    category=h["category"],
                    source=source,
                    control=control,
                    queries=queries,
                    short=short,
                    extended=extended,
                    full=full,
                )
            )
    return jobs


def inference_worker(
    root, work, bundle, device, queue, threads=2, cache_mb=2048, context=None
):
    torch.set_num_threads(threads)
    corpus = TrainingCorpus(root, work)
    if context is None:
        context = evaluation_context(corpus, bundle, [device], threads)
    p = provider_for(bundle, work, device)
    p.set_ram_cache(cache_mb)
    composition = Composition(
        p, load(Path(bundle) / "head.pt"), read(Path(bundle) / "centers.json")
    )
    out = Path(work) / "evaluation"
    out.mkdir(exist_ok=True)
    while True:
        try:
            job = queue.get(timeout=2)
        except Empty:
            break
        folder = out / job["id"]
        folder.mkdir(exist_ok=True)
        signature = job_signature(job, context)
        if (folder / "complete.json").exists():
            complete = read(folder / "complete.json")
            if complete.get("signature") != signature:
                raise ValueError("Stale evaluation")
            if {r["id"] for r in complete["rows"]} == set(job["queries"]) and all(
                (folder / (r["id"] + ".npz")).is_file()
                and r.get("prediction_sha256") == digest(folder / (r["id"] + ".npz"))
                for r in complete["rows"]
            ):
                continue
        config = folder / "job.json"
        if config.exists() and read(config) != job:
            raise ValueError("Changed evaluation job")
        save(config, job)
        # Also bind partial predictions to code/data even when profile.pt is absent.
        marker = folder / "run.json"
        if marker.exists() and read(marker).get("signature") != signature:
            raise ValueError("Stale partial evaluation; start a new evaluation run")
        if not marker.exists() and any(folder.glob("*.npz")):
            raise ValueError("Unsigned partial predictions; start a new evaluation run")
        save(marker, dict(signature=signature))
        p.clear()
        add_observations(p, corpus, job["full"])
        profile_file = folder / "profile.pt"
        started = time.monotonic()
        if profile_file.exists():
            checkpoint = load(profile_file, device)
            if checkpoint["signature"] != signature:
                raise ValueError("Stale profile")
            profile = checkpoint["state"]
        else:
            with progress_scope(False), torch.enable_grad():
                profile = composition.calibrate(
                    job["short"], job["extended"], job["full"], job["source"]
                )
                profile["local"] = (
                    p.fit_local(job["full"]) if len(job["full"]) >= 2 else None
                )
            atomic_torch(profile_file, dict(signature=signature, state=profile))
        profile_seconds = time.monotonic() - started
        # Release raw history images; state and frozen caches are sufficient for new targets.
        p.clear()
        p.fixed_local = profile["local"]
        records = []
        for n, i in enumerate(job["queries"]):
            r = corpus.records[int(i)]
            im = corpus.image(r)
            dest = folder / (i + ".npz")
            info = folder / (i + ".json")
            if dest.exists() and info.exists():
                cached = read(info)
                if cached.get("signature") == signature and cached.get(
                    "prediction_sha256"
                ) == digest(dest):
                    records.append(cached)
                    continue
            p.images.clear()
            p.points.clear()
            p.boxes.clear()
            add_observations(p, corpus, [i])
            start = time.monotonic()
            pred = (
                composition.predict(
                    i, profile["profile"], profile["memory"], [], extra=profile["extra"]
                )
                .cpu()
                .numpy()
            )
            pred = pred.astype(np.float64)
            pred -= logsumexp(pred)
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, log_density=pred.astype(np.float32))
            tmp.replace(dest)
            result = dict(
                id=i,
                image_id=im["id"],
                dataset=im["source"],
                split=r["split"],
                subject=r["subject"],
                path=im["path"],
                xy=r["xy"],
                control=job["control"],
                prediction=str(dest.resolve()),
                signature=signature,
                prediction_sha256=digest(dest),
                inference_seconds=time.monotonic() - start,
                **retention(pred, r["xy"]),
            )
            save(info, result)
            records.append(result)
            save(
                folder / "status.json",
                dict(
                    done=n + 1,
                    total=len(job["queries"]),
                    profile_seconds=profile_seconds,
                    elapsed_seconds=time.monotonic() - started,
                ),
            )
        save(
            folder / "complete.json",
            dict(
                signature=signature,
                rows=records,
                profile_seconds=profile_seconds,
                history=dict(
                    short=len(job["short"]),
                    extended=len(job["extended"]),
                    full=len(job["full"]),
                ),
                fallback=profile.get("fallback"),
            ),
        )


def metric_signature(root, records, checkout):
    """Include actual file bytes: paths alone cannot identify predictions/data."""
    images = {r["path"] for r in records}
    predictions = {r["prediction"] for r in records}
    return token(
        dict(
            records=records,
            images={name: digest(Path(root) / name) for name in sorted(images)},
            predictions={name: digest(name) for name in sorted(predictions)},
            implementation=implementation_fingerprint(),
            environment=numerical_environment(),
            upstream_commit=METRICS_COMMIT,
            upstream_code=implementation_fingerprint(
                Path(checkout) / ("saliency-benchmarking-" + METRICS_COMMIT)
            ),
        )
    )


def metric_job(task):
    root, records, checkout, path = task
    signature = metric_signature(root, records, checkout)
    if Path(path).exists():
        cached = read(path)
        if cached.get("cache_signature") == signature:
            return cached
    # Same screen can have multiple unverified Web observers: pool their fixations for standard image metrics.
    merged = {}
    for r in records:
        key = r["image_id"]
        if key not in merged:
            merged[key] = dict(r, xy=list(r["xy"]))
        else:
            merged[key]["xy"].extend(r["xy"])
    rs = list(merged.values())
    result = evaluate_upstream(root, rs, [r["prediction"] for r in rs], checkout)
    result.update(
        # evaluate_upstream may have installed the pinned evaluator on first use.
        cache_signature=metric_signature(root, records, checkout),
        dataset=records[0]["dataset"],
        split=records[0]["split"],
        control=records[0]["control"],
        subject=records[0]["subject"],
        area_retention_auc=float(np.mean([r["area_retention_auc"] for r in records])),
        retention=np.mean([r["retention"] for r in records], 0).tolist(),
    )
    save(path, result)
    return result


def evaluation_queue(context):
    queue = context.Queue()
    # Pending jobs are reconstructed from manifests on resume. If consumers die,
    # joining the feeder thread at interpreter shutdown would block forever.
    queue.cancel_join_thread()
    return queue


def evaluate(
    corpus, work, bundle, devices, metric_workers=0, eval_threads=2, eval_cache_mb=2048
):
    # One writer owns the fixed evaluation paths, including archival and resumes.
    with FileLock(str(Path(work) / "evaluation.lock"), timeout=0):
        run = evaluation_context(corpus, bundle, devices, eval_threads)
        jobs = jobs_for(corpus)
        # Completed jobs must not bypass verification of the immutable image data.
        corpus.verified.clear()
        for i in {i for job in jobs for i in job["full"] + job["queries"]}:
            corpus.verify(corpus.image(corpus.records[int(i)]))
        prepare_evaluation(work, run)
        return _evaluate(
            corpus,
            work,
            bundle,
            devices,
            metric_workers,
            eval_threads,
            eval_cache_mb,
            run,
            jobs,
        )


def _evaluate(
    corpus,
    work,
    bundle,
    devices,
    metric_workers,
    eval_threads,
    eval_cache_mb,
    run,
    jobs,
):
    context = mp.get_context("spawn")
    queue = evaluation_queue(context)
    out = Path(work) / "evaluation"
    out.mkdir(exist_ok=True)
    for job in jobs:
        queue.put(job)
    processes = [
        context.Process(
            target=inference_worker,
            args=(
                str(corpus.root),
                str(work),
                str(bundle),
                device,
                queue,
                eval_threads,
                eval_cache_mb,
                run,
            ),
        )
        for device in devices
    ]
    for p in processes:
        p.start()
    from tqdm import tqdm

    print(
        f"Evaluation: {len(devices)} worker(s), {eval_threads} CPU threads and {eval_cache_mb} MiB RAM feature cache per worker",
        flush=True,
    )
    try:
        with tqdm(total=len(jobs), desc="Held-out profile/control jobs") as bar:
            while any(p.is_alive() for p in processes):
                done = sum((out / j["id"] / "complete.json").exists() for j in jobs)
                bar.update(done - bar.n)
                if any(p.exitcode not in (None, 0) for p in processes):
                    for p in processes:
                        if p.is_alive():
                            p.terminate()
                    break
                time.sleep(1)
    except BaseException:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join()
        raise
    finally:
        queue.close()
    for p in processes:
        p.join()
    if any(p.exitcode for p in processes):
        raise RuntimeError(
            "Evaluation worker failed; rerun resumes completed profiles/maps"
        )
    checkout = Path(work) / "upstream"
    upstream(checkout)  # install once before CPU workers
    tasks = []
    for job in jobs:
        folder = out / job["id"]
        rs = read(folder / "complete.json")["rows"]
        splits = defaultdict(list)
        for r in rs:
            splits[r["split"]].append(r)
        for split, part in splits.items():
            tasks.append(
                (
                    str(corpus.root),
                    part,
                    str(checkout),
                    str(folder / (split + "_metrics.json")),
                )
            )
    if not metric_workers:
        import os
        import psutil

        metric_workers = max(
            1,
            min(
                8,
                (os.cpu_count() or 2) // 2,
                int(psutil.virtual_memory().available / (3 * 1024**3)),
            ),
        )
    results = []
    with context.Pool(metric_workers) as pool:
        with tqdm(
            total=len(tasks), desc="Upstream metrics", unit="cohort", dynamic_ncols=True
        ) as bar:
            for result in pool.imap_unordered(metric_job, tasks):
                results.append(result)
                values = {
                    k: f"{v:.4f}" for k, v in result["metrics"].items() if v is not None
                }
                bar.set_postfix(
                    dataset=result["dataset"],
                    split=result["split"],
                    control=result["control"],
                    **values,
                    refresh=False,
                )
                bar.update()
    results.sort(
        key=lambda r: (r["dataset"], r["split"], r["control"], str(r["subject"]))
    )
    groups = defaultdict(list)
    for r in results:
        groups[(r["dataset"], r["split"], r["control"])].append(r)
    summary = []
    for (source, split, control), rs in groups.items():
        people = defaultdict(list)
        for r in rs:
            people[r["subject"] or "dataset"].append(r)
        metrics = {}
        for key in ("AUC", "sAUC", "NSS", "CC", "KLDiv", "NLL_nats_per_fixation"):
            values = [
                float(
                    np.mean(
                        [
                            r["metrics"][key]
                            for r in ps
                            if r["metrics"].get(key) is not None
                        ]
                    )
                )
                for ps in people.values()
                if any(r["metrics"].get(key) is not None for r in ps)
            ]
            metrics[key] = float(np.mean(values)) if values else None
        summary.append(
            dict(
                dataset=source,
                split=split,
                control=control,
                metrics=metrics,
                area_retention_auc=float(
                    np.mean(
                        [
                            np.mean([r["area_retention_auc"] for r in ps])
                            for ps in people.values()
                        ]
                    )
                ),
                retention=np.mean(
                    [
                        np.mean([r["retention"] for r in ps], axis=0)
                        for ps in people.values()
                    ],
                    axis=0,
                ).tolist(),
                aggregation="equal users; equal category cohorts within user; upstream image/point means within cohort",
            )
        )
    save(
        Path(work) / "results.json",
        dict(
            complete=True,
            evaluation_context=run,
            model="salunblo-retrain-v1",
            prepared=corpus.fingerprint,
            bundle_sha256=digest(Path(bundle) / "manifest.json"),
            summary=summary,
            cohorts=results,
        ),
    )
    names = ("AUC", "sAUC", "NSS", "CC", "KLDiv", "NLL_nats_per_fixation")
    tqdm.write("\nFinal results (custom area AUC is separate from benchmark AUC):")
    tqdm.write(
        f"{'Dataset':<14} {'Split':<20} {'History':<12} "
        + "".join(
            f"{k:>12}" for k in ("AUC", "sAUC", "NSS", "CC", "KLDiv", "NLL", "Area AUC")
        )
    )
    for row in sorted(summary, key=lambda r: (r["dataset"], r["split"], r["control"])):
        values = [row["metrics"].get(k) for k in names] + [row["area_retention_auc"]]
        tqdm.write(
            f"{row['dataset']:<14} {row['split']:<20} {row['control']:<12} "
            + "".join(f"{v:12.4f}" if v is not None else f"{'N/A':>12}" for v in values)
        )
    tqdm.write("Saved: " + str(Path(work) / "results.json"))
