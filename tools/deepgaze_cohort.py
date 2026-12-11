"""Exact release-cohort membership, image verification and output locking."""

from contextlib import contextmanager
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from PIL import Image
from salunblo.training.io import digest, read, token

SPLITS = ("test", "external_validation")


def json_rows(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def exact_cohort(prepared, source):
    from tqdm import tqdm

    audit = read(prepared / "audit.json")
    if audit["errors"]:
        raise ValueError("Prepared data audit failed")
    for name, sha in audit["files"].items():
        if digest(prepared / name) != sha:
            raise ValueError("Changed prepared manifest: " + name)
    result = read(source / "results.json")
    manifest_sha = digest(source / "bundle/manifest.json")
    if (
        not result.get("complete")
        or result["prepared"] != token(audit)
        or result["bundle_sha256"] != manifest_sha
    ):
        raise ValueError(
            "Source evaluation is incomplete or belongs to different data/bundle"
        )
    images = {im["id"]: im for im in json_rows(prepared / "images.jsonl")}
    observations = {str(r["id"]): r for r in json_rows(prepared / "observations.jsonl")}
    cohorts, selected, used_images = [], {}, {}
    # Source jobs, not a reconstructed split or an older benchmark, define membership.
    for path in tqdm(
        sorted((source / "evaluation").glob("*/job.json")),
        desc="Verify source evaluation",
        unit="job",
    ):
        job = read(path)
        if job["control"] != "own":
            continue
        complete = read(path.parent / "complete.json")
        if complete["signature"] != token([job, manifest_sha, result["prepared"]]):
            raise ValueError("Changed source job: " + str(path))
        completed = {str(r["id"]): r for r in complete["rows"]}
        if len(completed) != len(complete["rows"]) or set(completed) != set(
            job["queries"]
        ):
            raise ValueError("Missing/duplicate source predictions: " + str(path))
        by_split = defaultdict(list)
        for identifier in job["queries"]:
            r, scored = observations[identifier], completed[identifier]
            if r["split"] not in SPLITS:
                continue
            im = images[r["image_id"]]
            for name in ("image_id", "subject", "split", "xy"):
                if r[name] != scored[name]:
                    raise ValueError(
                        "Source annotation mismatch: " + identifier + "/" + name
                    )
            if scored["dataset"] != im["source"] or im["source"] != job["source"]:
                raise ValueError("Source dataset mismatch")
            if identifier in selected:
                raise ValueError("Duplicate test observation: " + identifier)
            selected[identifier] = dict(r, dataset=im["source"])
            used_images[im["id"]] = im
            by_split[r["split"]].append(identifier)
        for split, ids in sorted(by_split.items()):
            cohorts.append(
                dict(
                    id=job["id"] + "-" + split,
                    dataset=job["source"],
                    split=split,
                    subject=selected[ids[0]]["subject"],
                    category=job["category"],
                    observations=ids,
                )
            )
    if not selected:
        raise ValueError("No completed test observations")
    expected = Counter(
        (r["dataset"], r["split"], r["subject"], r["images"], r["fixations"])
        for r in result["cohorts"]
        if r["control"] == "own" and r["split"] in SPLITS
    )
    actual = Counter(
        (
            c["dataset"],
            c["split"],
            c["subject"],
            len({selected[i]["image_id"] for i in c["observations"]}),
            sum(len(selected[i]["xy"]) for i in c["observations"]),
        )
        for c in cohorts
    )
    if actual != expected:
        raise ValueError(
            "Extracted cohorts do not exactly reproduce final Salunblo results"
        )
    # All controls of the original evaluation must describe the same test population.
    for path in (source / "evaluation").glob("*/job.json"):
        job = read(path)
        for identifier in job["queries"]:
            if (
                observations[identifier]["split"] in SPLITS
                and identifier not in selected
            ):
                raise ValueError(
                    "Another source control contains an unrepresented test observation"
                )
    return dict(
        version=1,
        prepared_fingerprint=result["prepared"],
        source_results_sha256=digest(source / "results.json"),
        source_bundle_sha256=manifest_sha,
        splits=list(SPLITS),
        cohorts=cohorts,
        observations=selected,
        images=used_images,
    )


def verify_images(cohort, prepared):
    from tqdm import tqdm

    for im in tqdm(
        cohort["images"].values(), desc="Verify exact test images", unit="image"
    ):
        path = prepared / im["path"]
        if digest(path) != im["file_sha256"]:
            raise ValueError("Changed test image: " + str(path))
        with Image.open(path) as source:
            image = source.convert("RGB")
            if (
                image.size != (im["width"], im["height"])
                or rgb_hash(image) != im["rgb_sha256"]
            ):
                raise ValueError("Changed image geometry/pixels: " + str(path))


def rgb_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+b") as stream:
        stream.seek(0)
        stream.write(b"0")
        stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(
                "Another evaluation is using this output directory"
            ) from error
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
