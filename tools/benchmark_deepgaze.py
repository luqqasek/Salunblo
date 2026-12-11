"""DeepGaze API adaptation on the exact Salunblo release histories and queries.

Default: audit only. --compute fits profiles and writes six matched metrics,
paired observer intervals and a Markdown comparison. Works on Windows and Linux.
"""

import argparse
from collections import defaultdict
import csv
import gc
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import deepgaze_metrics as metrics  # noqa: E402 - checkout source path is configured above
import deepgaze_cohort as source  # noqa: E402 - checkout source path is configured above
import deepgaze_progress as progress_tools  # noqa: E402 - checkout source path is configured above
from salunblo.training.io import digest, read, save, token  # noqa: E402 - checkout source path is configured above

MODEL = "deepgaze_adapted"
RECIPE = dict(
    seed=7,
    lr=0.01,
    milestones=[6, 20, 24, 25, 27],
    minimum_learning_rate=5e-5,
    batch_size=1,
    pixel_per_dva=35.0,
    max_side=1024,
    prior="support-only KDE; leave-one-image-out during fitting",
    weights="final epoch; no query-based model selection",
    geometry="Salunblo DeepGaze adapter, including minimum 32px backbone sides",
)
LABELS = {
    "deepgaze_msdb": "DeepGaze population",
    MODEL: "DeepGaze adapted",
    "salunblo": "Salunblo own",
}


def validate_points(row, image):
    xy = np.asarray(row["xy"], dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not len(xy)
        or not np.isfinite(xy).all()
        or (xy < 0).any()
        or (xy[:, 0] >= image["width"]).any()
        or (xy[:, 1] >= image["height"]).any()
    ):
        raise ValueError("Invalid native fixations: " + str(row["id"]))


def build_plan(cohort, prepared, source_run):
    """Use saved own jobs, checking them against the prepared full-history lists."""
    records = {
        str(r["id"]): r for r in source.json_rows(prepared / "observations.jsonl")
    }
    images = {im["id"]: im for im in source.json_rows(prepared / "images.jsonl")}
    histories = read(prepared / "histories.json")
    queries = defaultdict(list)
    for identifier, row in cohort["observations"].items():
        if row["split"] != metrics.PROTOCOL["splits"][row["dataset"]]:
            raise ValueError("Unexpected release query split")
        validate_points(row, images[row["image_id"]])
        queries[row["history_key"]].append(identifier)
    jobs = []
    for key, ids in sorted(queries.items()):
        history = histories[key]
        job_id = token([key, "own"])[:20]
        job = read(source_run / "evaluation" / job_id / "job.json")
        if (
            job["id"] != job_id
            or job["control"] != "own"
            or job["owner"] != history["owner"]
            or job["category"] != history["category"]
            or any(job[name] != history[name] for name in ("short", "extended", "full"))
            or not set(ids).issubset(job["queries"])
        ):
            raise ValueError(
                "Saved Salunblo history differs from prepared history: " + key
            )
        support = [str(i) for i in job["full"]]
        if len(set(support)) != len(support):
            raise ValueError("Duplicate support record: " + key)
        dataset = cohort["observations"][ids[0]]["dataset"]
        pooled = history["owner"].startswith("dataset:")
        if pooled and dataset != "websaliency":
            raise ValueError("Unverified profile outside WebSaliency")
        # All held-out queries of this saved job, including validation, stay excluded.
        heldout = [images[records[str(i)]["image_id"]] for i in job["queries"]]
        forbidden = {
            field: {im[field] for im in heldout}
            for field in ("id", "rgb_sha256", "split_group", "path")
        }
        for identifier in support:
            row = records[identifier]
            im = images[row["image_id"]]
            if (
                row["split"] not in ("train", "external_support")
                or im["source"] != dataset
                or (
                    not pooled
                    and (
                        not row.get("identity_verified")
                        or row["subject"] != history["owner"]
                    )
                )
                or (
                    pooled
                    and (row.get("identity_verified") or row["subject"] is not None)
                )
            ):
                raise ValueError(
                    "Invalid support identity/dataset/split: " + identifier
                )
            if any(im[field] in forbidden[field] for field in forbidden):
                raise ValueError("Support overlaps held-out query: " + identifier)
            validate_points(row, im)
        for identifier in ids:
            row = cohort["observations"][identifier]
            if row["dataset"] != dataset or (
                not pooled
                and (
                    not row.get("identity_verified")
                    or row["subject"] != history["owner"]
                )
            ):
                raise ValueError("Invalid query identity: " + identifier)
        if len({images[records[i]["image_id"]]["rgb_sha256"] for i in support}) < 2:
            raise ValueError(
                "KDE leave-one-image-out needs two distinct support images: " + key
            )
        jobs.append(
            dict(
                id=job_id,
                history_key=key,
                owner=history["owner"],
                category=history["category"],
                dataset=dataset,
                pooled=pooled,
                support=support,
                queries=ids,
            )
        )
    return jobs, records, images


def validate_score(row, observation):
    if (
        row["id"] != str(observation["id"])
        or row["pairs"] != 1
        or row["fixations"] != len(observation["xy"])
        or set(row["sums"]) != set(metrics.METRICS)
        or not all(np.isfinite(v) for v in row["sums"].values())
    ):
        raise ValueError("Invalid/incomplete per-query score")


REFERENCE_SHA256 = "6b32dc370e7bdd37c5e12c5cc0f81c5b5c7eac6aba0c0e1610966e8e8a7bd72f"


def load_reference(reference, release):
    """Verify portable baseline statistics against the published release."""
    import gzip
    import json

    if digest(reference) != REFERENCE_SHA256:
        raise ValueError("Reference statistics checksum mismatch")
    with gzip.open(reference, "rt", encoding="utf-8") as stream:
        value = json.load(stream)
    published = read(release)
    if (
        value.get("version") != 1
        or value["release_token"] != token(published)
        or not published.get("complete")
        or token(value["protocol"]) != token(metrics.PROTOCOL)
        or value["cohort_sha256"] != published["contract"]["cohort_sha256"]
        or set(value["models"]) != {"salunblo", "deepgaze_msdb"}
    ):
        raise ValueError("Reference does not describe the published release")
    for model, rows in value["models"].items():
        if set(rows) != set(value["queries"]):
            raise ValueError("Reference query membership changed")
        groups = defaultdict(list)
        for identifier, row in rows.items():
            if (
                row["id"] != identifier
                or row["pairs"] != 1
                or row["fixations"] < 1
                or set(row["sums"]) != set(metrics.METRICS)
                or not all(np.isfinite(v) for v in row["sums"].values())
            ):
                raise ValueError("Invalid reference statistics")
            groups[value["queries"][identifier]["dataset"]].append(row)
        reduced = metrics.reduce_results(
            [dict(dataset=d, rows=r) for d, r in groups.items()]
        )
        if set(reduced) != set(published["scores"][model]):
            raise ValueError("Reference dataset membership changed")
        for dataset, scores in reduced.items():
            for metric, score in scores.items():
                if not np.isclose(
                    score,
                    published["scores"][model][dataset][metric],
                    rtol=0,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "Reference rows do not reproduce the published scores"
                    )
    return value


def reference_scores(cohort, reference, release):
    value = load_reference(reference, release)
    if value["cohort_sha256"] != token(cohort) or set(value["queries"]) != set(
        cohort["observations"]
    ):
        raise ValueError("Reference query membership differs from the audited cohort")
    for identifier, observation in cohort["observations"].items():
        if value["queries"][identifier] != dict(
            dataset=observation["dataset"], image_id=observation["image_id"]
        ):
            raise ValueError("Reference query metadata differs from the audited cohort")
        for rows in value["models"].values():
            validate_score(rows[identifier], observation)
    return value["models"], dict(reference_statistics_sha256=digest(reference))


def select_jobs(jobs, profile_limit=0, query_limit=0):
    return [
        dict(j, queries=j["queries"][:query_limit] if query_limit else j["queries"])
        for j in (jobs[:profile_limit] if profile_limit else jobs)
    ]


def resized_image(path):
    with Image.open(path) as source_image:
        image = source_image.convert("RGB")
    if max(image.size) > RECIPE["max_side"]:
        scale = RECIPE["max_side"] / max(image.size)
        image = image.resize(
            tuple(max(1, round(d * scale)) for d in image.size),
            Image.Resampling.LANCZOS,
        )
    return np.asarray(image)


def support_data(job, records, images, prepared, folder):
    import pysaliency

    stimuli_by_hash = {}
    xs, ys, ns = [], [], []
    for identifier in job["support"]:
        row = records[identifier]
        im = images[row["image_id"]]
        key = im["rgb_sha256"]
        if key not in stimuli_by_hash:
            array = resized_image(prepared / im["path"])
            filename = folder / "stimuli" / (key + ".png")
            filename.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(filename)
            stimuli_by_hash[key] = (len(stimuli_by_hash), filename, array.shape[:2])
        index, _, (h, w) = stimuli_by_hash[key]
        xy = np.asarray(row["xy"], dtype=float)
        xs.extend(np.clip(xy[:, 0] * w / im["width"], 0, w - 1e-6))
        ys.extend(np.clip(xy[:, 1] * h / im["height"], 0, h - 1e-6))
        ns.extend([index] * len(xy))
    stimuli = pysaliency.FileStimuli([str(v[1]) for v in stimuli_by_hash.values()])
    fixations = pysaliency.Fixations.create_without_history(
        x=np.asarray(xs), y=np.asarray(ys), n=np.asarray(ns)
    )
    return stimuli, fixations


def adaptation_api(archive):
    # Use the same checksum-pinned upstream archive as Salunblo, not an installed fork.
    from salunblo._deepgaze import _package

    package = _package(archive)
    # The upstream adaptation function contains absolute deepgaze_pytorch imports.
    # Bind those names to the pinned modules too; never mix in an installed checkout.
    aliases = {"deepgaze_pytorch": sys.modules[package]}
    for name in ("data", "training", "msdb_adaptation", "custom_data"):
        aliases["deepgaze_pytorch." + name] = import_module(package + "." + name)
    for name, module in aliases.items():
        if name in sys.modules and sys.modules[name] is not module:
            raise RuntimeError(
                "Another DeepGaze package is already imported; run in a fresh Python process"
            )
    sys.modules.update(aliases)
    data = aliases["deepgaze_pytorch.data"]
    if not getattr(data.FixationMaskTransform, "_int64_indices", False):

        class Int64FixationMaskTransform(data.FixationMaskTransform):
            """NumPy 1.x uses int32 on Windows; sparse Torch indices require int64."""

            _int64_indices = True

            def __call__(self, item):
                item["x"] = np.asarray(item["x"], dtype=np.int64)
                item["y"] = np.asarray(item["y"], dtype=np.int64)
                return super().__call__(item)

        data.FixationMaskTransform = Int64FixationMaskTransform
    return (
        aliases["deepgaze_pytorch.msdb_adaptation"].adapt_dataset_parameters,
        aliases["deepgaze_pytorch.custom_data"].fit_centerbias,
    )


def calibrate(job, records, images, args, folder, archive, progress=None):
    import torch
    from pysaliency.baseline_utils import BaselineModel
    from salunblo._networks import load_networks

    adapt, fit_centerbias = adaptation_api(archive)
    random.seed(RECIPE["seed"])
    np.random.seed(RECIPE["seed"])
    torch.manual_seed(RECIPE["seed"])
    print("  Loading frozen DeepGaze bundle...", flush=True)
    population, dino, model = load_networks(
        args.source_run / "bundle", args.device, archive=archive
    )
    del population, dino
    cache = None
    if getattr(args, "fast", False):
        from deepgaze_fast_fit import FeatureCache, enable_compact_checkpoints

        enable_compact_checkpoints(adapt)
        cache = FeatureCache(model.features, int(args.cache_gb * 1024**3))
        print(
            f"  Native FP32 feature cache: up to {args.cache_gb:g} GiB RAM; compact checkpoints.",
            flush=True,
        )
    if progress is not None:
        progress.set_stage("spatial prior")
    print("  Preparing support and fitting the spatial prior...", flush=True)
    stimuli, fixations = support_data(job, records, images, args.prepared, folder)
    prior_path = folder / "prior.json"
    bandwidth = read(prior_path)["bandwidth"] if prior_path.exists() else None
    prior = fit_centerbias(stimuli, fixations, bandwidth=bandwidth, crossvalidated=True)
    save(prior_path, dict(bandwidth=float(prior.bandwidth)))
    query_prior = BaselineModel(stimuli, fixations, bandwidth=prior.bandwidth, eps=1e-3)
    # Only support is passed to the optimizer. Upstream validation defaults to support.
    if progress is not None:
        progress.set_stage("parameter fitting")
    print("  Fitting/resuming the 13 dataset parameters...", flush=True)
    model, slot = adapt(
        model,
        stimuli,
        fixations,
        prior,
        pixel_per_dva=RECIPE["pixel_per_dva"],
        train_directory=str(folder / "adaptation"),
        lr=RECIPE["lr"],
        milestones=RECIPE["milestones"],
        minimum_learning_rate=RECIPE["minimum_learning_rate"],
        batch_size=RECIPE["batch_size"],
        device=args.device,
    )
    if cache is not None:
        save(folder / "feature-cache.json", cache.stats())
        print(
            f"  Feature cache: {cache.hits} hits, {cache.misses} misses, "
            f"{cache.bytes / 1024**3:.2f} GiB, {cache.bypasses} uncached calls.",
            flush=True,
        )
        cache.clear()
    return model.eval(), slot, query_prior


def predict(model, slot, prior, image, prepared, device):
    """Deliberately accepts image metadata only, never query fixations."""
    import torch

    array = resized_image(prepared / image["path"])
    center = prior.log_density(array)
    with torch.no_grad():
        density = model(
            torch.from_numpy(array.transpose(2, 0, 1).copy())[None].float().to(device),
            torch.from_numpy(center.copy())[None].float().to(device),
            pixel_per_dva=RECIPE["pixel_per_dva"],
            dataset=slot,
        ).exp()
        if density.shape[-2:] != (image["height"], image["width"]):
            density = torch.nn.functional.interpolate(
                density[:, None],
                size=(image["height"], image["width"]),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
    return density[0].clamp_min(1e-30).log().cpu().numpy()


def summarize(per_model, observations):
    output = {}
    for model, rows in per_model.items():
        groups = defaultdict(list)
        if set(rows) != set(observations):
            raise ValueError("Incomplete matched query membership: " + model)
        for identifier, row in rows.items():
            validate_score(row, observations[identifier])
            groups[observations[identifier]["dataset"]].append(row)
        output[model] = metrics.reduce_results(
            [dict(dataset=d, rows=r) for d, r in groups.items()]
        )
    return output


def paired_intervals(per_model, observations, draws=10000):
    """Cluster bootstrap observers, preserving the release's ratio-of-sums estimator."""
    output = {}
    for dataset in sorted({r["dataset"] for r in observations.values()}):
        ids = [i for i, r in observations.items() if r["dataset"] == dataset]
        if any(not observations[i].get("identity_verified") for i in ids):
            output[dataset] = dict(
                available=False, reason="Pooled dataset; no verified observer clusters"
            )
            continue
        people = sorted({observations[i]["subject"] for i in ids})
        if len(people) < 2:
            output[dataset] = dict(available=False, reason="Fewer than two observers")
            continue
        index = {person: n for n, person in enumerate(people)}
        denominator = np.zeros((len(people), len(metrics.METRICS)))
        values = {m: np.zeros_like(denominator) for m in per_model}
        for identifier in ids:
            n = index[observations[identifier]["subject"]]
            for k, metric in enumerate(metrics.METRICS):
                row = per_model[MODEL][identifier]
                denominator[n, k] += (
                    row["fixations"]
                    if metric in metrics.PROTOCOL["point_mean"]
                    else row["pairs"]
                )
                for model in values:
                    values[model][n, k] += per_model[model][identifier]["sums"][metric]
        rng = np.random.default_rng(493)
        counts = rng.multinomial(
            len(people), np.full(len(people), 1 / len(people)), size=draws
        )
        bootstrap_denominator = counts @ denominator
        comparisons = {}
        for baseline in ("salunblo", "deepgaze_msdb"):
            difference = values[MODEL] - values[baseline]
            samples = (counts @ difference) / bootstrap_denominator
            point = difference.sum(axis=0) / denominator.sum(axis=0)
            comparisons[baseline] = {
                m: dict(
                    delta=float(point[k]),
                    ci95=np.quantile(samples[:, k], [0.025, 0.975]).tolist(),
                )
                for k, m in enumerate(metrics.METRICS)
            }
        output[dataset] = dict(
            available=True, observers=len(people), comparisons=comparisons
        )
    return output


def write_report(output, result):
    lines = [
        "# DeepGaze adaptation versus Salunblo: matched release protocol",
        "",
        "**SMOKE TEST — not a full benchmark.**"
        if result["smoke"]
        else "Both methods received the same saved full histories and were scored on the same held-out observations.",
        "",
        "DeepGaze adapts 13 dataset parameters and a support-derived KDE prior. Shared backbones remain frozen. "
        "Salunblo and population DeepGaze statistics are reused from the verified release evaluation. "
        "This controls calibration/query data and scoring, not the systems’ earlier training exposure.",
        "",
        "AUC/sAUC/NSS/NLL are fixation-weighted; CC/KLD average person-image records. "
        "NLL/KLD use natural logarithms. WebSaliency is pooled dataset adaptation, not individual personalization.",
        "",
        "| Dataset | System | AUC ↑ | sAUC ↑ | NSS ↑ | CC ↑ | KLD ↓ | NLL ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "model", *metrics.METRICS])
        for dataset in sorted(result["scores"][MODEL]):
            for model, label in LABELS.items():
                values = [result["scores"][model][dataset][m] for m in metrics.METRICS]
                writer.writerow([dataset, model, *values])
                lines.append(
                    "| "
                    + dataset
                    + " | "
                    + label
                    + " | "
                    + " | ".join(f"{v:.6f}" for v in values)
                    + " |"
                )
    lines += [
        "",
        "## Paired differences",
        "",
        "Delta = adapted DeepGaze minus the comparison system; negative favors DeepGaze for KLD/NLL. "
        "95% percentile intervals use 10,000 paired observer bootstrap draws (seed 493), "
        "with all categories of a person in one cluster. The release weighting is preserved in each draw. "
        "Intervals condition on the fixed query images, history selection and trained systems.",
        "",
        "| Dataset | Comparison | Metric | Delta | 95% CI |",
        "|---|---|---|---:|---|",
    ]
    for dataset, entry in result["paired"].items():
        if not entry["available"]:
            lines.append(f"| {dataset} | — | — | — | {entry['reason']} |")
            continue
        for baseline, values in entry["comparisons"].items():
            for metric, value in values.items():
                lo, hi = value["ci95"]
                lines.append(
                    f"| {dataset} | {LABELS[baseline]} | {metric} | {value['delta']:.6f} | [{lo:.6f}, {hi:.6f}] |"
                )
    lines += [
        "",
        "Exact histories, query IDs, source checksums and runtime environment are saved in plan.json and contract.json. "
        "Per-query sufficient statistics are in profiles/*/scores/*.json. No test labels enter adaptation or prediction.",
        "",
    ]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    print("Auditing the exact Salunblo release cohort and histories...", flush=True)
    save(
        args.output / "status.json",
        dict(complete=False, stage="audit: source cohort", eta_seconds=None),
    )
    cohort = source.exact_cohort(args.prepared, args.source_run)
    save(
        args.output / "status.json",
        dict(
            complete=False,
            stage="audit: histories and reference scores",
            eta_seconds=None,
        ),
    )
    jobs, records, images = build_plan(cohort, args.prepared, args.source_run)
    reference, reference_hashes = reference_scores(cohort, args.reference, args.release)
    jobs = select_jobs(jobs, args.profile_limit, args.query_limit)
    observations = {i: cohort["observations"][i] for j in jobs for i in j["queries"]}
    used = {records[i]["image_id"] for j in jobs for i in j["support"] + j["queries"]}
    save(
        args.output / "status.json",
        dict(complete=False, stage="audit: image hashes", eta_seconds=None),
    )
    source.verify_images(
        dict(images={i: images[i] for i in sorted(used)}), args.prepared
    )
    save(
        args.output / "status.json",
        dict(complete=False, stage="audit: weights and contract", eta_seconds=None),
    )
    from salunblo._deepgaze import archive_path, DIGEST

    archive = args.archive or archive_path(offline=True)
    if digest(archive) != DIGEST:
        raise ValueError("DeepGaze archive differs from the Salunblo pinned source")
    bundle = args.source_run / "bundle"
    weights = read(bundle / "manifest.json")["files"]
    for name in (
        "population.pt",
        "deepgaze.pt",
        "clip_visual.pt",
        "dino.pt",
        "centerbias.npy",
    ):
        if digest(bundle / name) != weights[name]:
            raise ValueError("Changed bundle weights: " + name)
    if version("pysaliency") != "0.2.22":
        raise RuntimeError("Release metrics require pysaliency==0.2.22")
    files = [
        Path(__file__),
        Path(metrics.__file__),
        Path(source.__file__),
        Path(progress_tools.__file__),
    ]
    if args.fast:
        files += [ROOT / "tools/deepgaze_fast_fit.py"]
    files += sorted((ROOT / "src/salunblo").rglob("*.py"))
    smoke = bool(args.profile_limit or args.query_limit)
    contract = dict(
        version=1,
        cohort_sha256=token(cohort),
        plan_sha256=token(jobs),
        recipe=RECIPE,
        protocol=metrics.PROTOCOL,
        smoke=smoke,
        source_archive_sha256=DIGEST,
        reference_sha256=digest(args.release),
        reference_rows=reference_hashes,
        bundle_sha256=cohort["source_bundle_sha256"],
        device=args.device,
        threads=args.threads,
        code={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        environment={
            n: version(n)
            for n in (
                "torch",
                "torchvision",
                "numpy",
                "scipy",
                "pysaliency",
                "Pillow",
                "scikit-learn",
            )
        },
    )
    if args.fast:
        contract["optimization"] = "native-fp32-cache-and-compact-checkpoints-v1"
    contract["signature"] = token(contract)
    path = args.output / "contract.json"
    if path.exists() and token(read(path)) != token(contract):
        # An audit alone has no fitted state to invalidate; recomputing it is safe.
        if (args.output / "profiles").exists() or (
            args.output / "results.json"
        ).exists():
            raise ValueError(
                "Changed data/code/recipe/environment; use a new --output directory"
            )
    save(path, contract)
    save(args.output / "plan.json", jobs)
    save(
        args.output / "execution.json",
        dict(
            fast=args.fast,
            cache_gb=args.cache_gb,
            stop_after_profiles=args.stop_after_profiles,
            device=args.device,
        ),
    )
    audit = dict(
        smoke=smoke,
        profiles=len(jobs),
        observations=len(observations),
        images=len({r["image_id"] for r in observations.values()}),
        datasets={},
    )
    for dataset in sorted({j["dataset"] for j in jobs}):
        selected = [j for j in jobs if j["dataset"] == dataset]
        sizes = [len({records[i]["image_id"] for i in j["support"]}) for j in selected]
        audit["datasets"][dataset] = dict(
            profiles=len(selected),
            verified_observers=len({j["owner"] for j in selected if not j["pooled"]}),
            queries=sum(len(j["queries"]) for j in selected),
            history_images_min=min(sizes),
            history_images_max=max(sizes),
            pooled_dataset=all(j["pooled"] for j in selected),
        )
    save(args.output / "audit.json", audit)
    print(audit, flush=True)
    if not args.compute:
        save(
            args.output / "status.json",
            dict(
                complete=False,
                audit_complete=True,
                stage="audit complete; compute not requested",
                eta_seconds=None,
            ),
        )
        print("Audit complete; add --compute to fit and evaluate.", flush=True)
        return
    save(
        args.output / "status.json",
        dict(complete=False, stage="checking training dependencies", eta_seconds=None),
    )
    import torch

    adaptation_api(archive)  # Check lazy dependencies before loading large weights.
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a working environment/device")
    per_model = {m: {i: rows[i] for i in observations} for m, rows in reference.items()}
    per_model[MODEL] = {}
    negatives = {}
    missing_by_job = {}
    # Validate all saved scores first so resume counters include the entire run.
    for job in jobs:
        folder = args.output / "profiles" / job["id"]
        missing = []
        for identifier in job["queries"]:
            path = folder / "scores" / (identifier + ".json")
            if path.exists():
                value = read(path)
                if value["signature"] != contract["signature"]:
                    raise ValueError("Stale query score")
                validate_score(value["row"], observations[identifier])
                per_model[MODEL][identifier] = value["row"]
            else:
                missing.append(identifier)
        missing_by_job[job["id"]] = missing
    support_images = {
        j["id"]: len(
            {images[records[i]["image_id"]]["rgb_sha256"] for i in j["support"]}
        )
        for j in jobs
    }
    with progress_tools.RunProgress(
        args.output,
        jobs,
        missing_by_job,
        support_images,
        progress_tools.training_epochs(RECIPE),
        save,
    ) as progress:
        completed_this_run = 0
        for n, job in enumerate(jobs, 1):
            missing = missing_by_job[job["id"]]
            if not missing:
                continue
            folder = args.output / "profiles" / job["id"]
            progress.begin(job)
            print(
                f"[{n}/{len(jobs)}] {job['owner']} / {job['category']}: {len(job['support'])} support records",
                flush=True,
            )
            started = time.monotonic()
            model, slot, prior = calibrate(
                job, records, images, args, folder, archive, progress=progress
            )
            progress.set_stage("query scoring")
            for k, identifier in enumerate(missing, 1):
                row = observations[identifier]
                im = images[row["image_id"]]
                if im["id"] not in negatives:
                    # Full release negatives, even when a smoke run selects fewer queries.
                    negatives[im["id"]] = metrics.negative_coordinates(cohort, im["id"])
                logp = predict(model, slot, prior, im, args.prepared, args.device)
                score = dict(
                    id=identifier,
                    **metrics.score_pair(logp, row["xy"], negatives[im["id"]], True),
                )
                save(
                    folder / "scores" / (identifier + ".json"),
                    dict(signature=contract["signature"], row=score),
                )
                per_model[MODEL][identifier] = score
                progress.scored()
                print(f"  query {k}/{len(missing)} scored", flush=True)
            save(
                folder / "complete.json",
                dict(
                    signature=contract["signature"],
                    queries=job["queries"],
                    last_session_seconds=time.monotonic() - started,
                ),
            )
            progress.end_profile()
            del model, prior
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            completed_this_run += 1
            if (
                args.stop_after_profiles
                and completed_this_run >= args.stop_after_profiles
            ):
                progress.set_stage(
                    "stopped after requested number of profiles; resumable"
                )
                print(
                    "Profile limit reached. Repeat without --stop-after-profiles to continue.",
                    flush=True,
                )
                return
        progress.set_stage("aggregation and paired confidence intervals")
        result = dict(
            complete=True,
            smoke=smoke,
            contract_sha256=token(contract),
            scores=summarize(per_model, observations),
            paired=paired_intervals(per_model, observations),
        )
        progress.set_stage("writing comparison report")
        write_report(args.output, result)
        save(args.output / "results.json", result)
        progress.finish()
    print("Saved comparison: " + str(args.output / "comparison.md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "datasets/prepared/native-v1"
    )
    parser.add_argument(
        "--source-run", type=Path, default=ROOT / "training-runs/retrain-s7"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "benchmarks/deepgaze-release-reference.json.gz",
    )
    parser.add_argument(
        "--release", type=Path, default=ROOT / "benchmarks/results.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output/deepgaze-matched")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Existing checksum-pinned DeepGaze source.zip; default: local cache",
    )
    parser.add_argument("--compute", action="store_true")
    parser.add_argument(
        "--fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache native FP32 features and save small head checkpoints",
    )
    parser.add_argument(
        "--cache-gb",
        type=float,
        default=16,
        help="RAM budget for native features; can change on resume",
    )
    parser.add_argument(
        "--stop-after-profiles",
        type=int,
        default=0,
        help="Finish N pending profiles then stop; retains the full experiment plan",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--profile-limit",
        type=int,
        default=0,
        help="Smoke: first N profiles; keep full histories",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=0,
        help="Smoke: N queries per profile; keep full sAUC negatives",
    )
    parser.add_argument(
        "--verify-reference",
        action="store_true",
        help="Verify bundled baseline statistics without datasets or a GPU",
    )
    args = parser.parse_args()
    if args.verify_reference:
        load_reference(args.reference, args.release)
        print("Verified both release baselines on all 3,544 query observations.")
        return
    if (
        min(args.profile_limit, args.query_limit, args.stop_after_profiles) < 0
        or args.threads < 1
    ):
        parser.error("Limits must be nonnegative and threads positive")
    if not np.isfinite(args.cache_gb) or args.cache_gb < 0:
        parser.error("Cache budget must be finite and nonnegative")
    for name in ("prepared", "source_run", "reference", "release", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.profile_limit or args.query_limit) and args.output == (
        ROOT / "output/deepgaze-matched"
    ).resolve():
        parser.error("Smoke tests require a separate --output directory")
    protected = [
        args.prepared,
        args.source_run,
        args.reference.parent,
        args.release.parent,
    ]
    if any(args.output == p or p in args.output.parents for p in protected):
        parser.error(
            "Output must be separate from source data, source run and published benchmarks"
        )
    with source.output_lock(args.output):
        run(args)


if __name__ == "__main__":
    main()
