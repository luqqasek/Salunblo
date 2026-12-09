"""Prepare canonical observations, grouped splits and personal calibration histories."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image
from .io import digest, save, token, write_rows


class Corpus:
    def __init__(self, output):
        self.output = Path(output)
        self.images, self.records, self.audit = {}, [], Counter()

    def image(
        self, source, path, category, official=None, crop=None, group=None, size=None
    ):
        key = source + "/" + path.name
        if key in self.images:
            return key
        with Image.open(path) as opened:
            im = opened.convert("RGB")
        if crop:
            im = im.crop(crop)
        if size and im.size != size:
            im = im.resize(size, Image.Resampling.BILINEAR)
        dest = self.output / "images" / source / (path.stem + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            with Image.open(dest) as existing:
                previous = existing.convert("RGB")
                if previous.size != im.size or previous.tobytes() != im.tobytes():
                    raise ValueError("Changed source/prepared pixels: " + str(dest))
        else:
            im.save(dest, compress_level=1)
        small = np.asarray(im.resize((9, 8)).convert("L"))
        self.images[key] = dict(
            id=key,
            source=source,
            category=category,
            path=dest.relative_to(self.output).as_posix(),
            width=im.width,
            height=im.height,
            rgb_sha256=hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest(),
            file_sha256=digest(dest),
            dhash=int.from_bytes(
                np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big"
            ),
            official_split=official,
            group=group or key,
            manufacturer=path.stem.split("_")[0] if source == "mobile_ui" else None,
            source_file_sha256=digest(path),
        )
        return key

    def add(self, image, subject, xy, durations=None, starts=None, identity=True):
        im = self.images[image]
        clean = []
        for j, (x, y) in enumerate(xy):
            d = durations[j] if durations is not None else None
            t = starts[j] if starts is not None else None
            if (
                not np.isfinite([x, y]).all()
                or not 0 <= x < im["width"]
                or not 0 <= y < im["height"]
            ):
                self.audit["outside_fixations"] += 1
                continue
            if d is not None and (not np.isfinite(d) or d <= 0):
                self.audit["invalid_duration"] += 1
                continue
            clean.append(
                [
                    float(x),
                    float(y),
                    None if d is None else float(d),
                    None if t is None else float(t),
                ]
            )
        if not clean:
            self.audit["empty_observations"] += 1
            return
        self.records.append(
            dict(
                image_id=image,
                subject=im["source"] + ":" + str(subject) if identity else None,
                identity_verified=identity,
                xy=[v[:2] for v in clean],
                duration_s=[v[2] for v in clean],
                start_s=[v[3] for v in clean],
            )
        )


def locate(root, name):
    found = [p for p in root.rglob(name) if "__MACOSX" not in str(p)]
    if len(found) != 1:
        raise ValueError(f"Expected one {name} under {root}, found {len(found)}")
    return found[0]


def ueyes(c, raw):
    metadata = list(raw.rglob("image_types.csv")) or list(raw.rglob("info.csv"))
    if len(metadata) != 1:
        raise ValueError("UEyes metadata missing or ambiguous")
    root = metadata[0].parent
    names = {}
    for r in csv.DictReader(metadata[0].open(encoding="utf-8-sig"), delimiter=";"):
        name, category, split = (
            r["Image Name"],
            r["Category"].lower(),
            r["Train/Test"].lower(),
        )
        if split not in ("train", "test", "validation", "val"):
            raise ValueError("Unknown official UEyes split: " + split)
        names[name] = c.image(
            "ueyes",
            root / "images" / name,
            {"web": "webpage"}.get(category, category),
            "validation" if split == "val" else split,
        )
    # Reconstruct fixation coordinates on the displayed canvas.
    from tqdm import tqdm

    for path in tqdm(
        sorted((root / "eyetracker_logs").glob("*.csv")), desc="UEyes logs"
    ):
        subject = path.stem.split("_")[1].lower()
        groups = defaultdict(list)
        with path.open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("MEDIA_NAME") not in names:
                    continue
                try:
                    if float(r["BPOGV"]) == 1:
                        groups[r["MEDIA_NAME"]].append(
                            (
                                float(r["BPOGX"]),
                                float(r["BPOGY"]),
                                float(r["FPOGD"]),
                                float(r[reader.fieldnames[3]]),
                                r["FPOGID"],
                            )
                        )
                except (ValueError, KeyError, TypeError):
                    c.audit["ueyes_invalid_rows"] += 1
        for name, points in groups.items():
            key = names[name]
            w, h = c.images[key]["width"], c.images[key]["height"]
            sx, sy = max(w, h * 1920 / 1200), max(h, w * 1200 / 1920)
            unique = {
                idx: (x * sx - (sx - w) / 2, y * sy - (sy - h) / 2, d, max(0, t - d))
                for x, y, d, t, idx in points
                if t <= 7 and d > 0
            }
            seq = sorted(unique.values(), key=lambda a: a[3])
            c.add(
                key,
                subject,
                [a[:2] for a in seq],
                [a[2] for a in seq],
                [a[3] for a in seq],
            )


def mobile(c, raw):
    import io

    def events(path):
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        start = next(
            i for i, line in enumerate(lines) if line.startswith("Event Type,")
        )
        return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))

    root = locate(raw, "stimuli.csv").parent
    crops = {
        "apple": (743, 154, 1177, 926),
        "hw": (771, 130, 1149, 949),
        "oppo": (771, 162, 1149, 918),
        "vivo": (771, 162, 1149, 918),
    }
    metadata = {
        r["index"]: r["name"] for r in csv.DictReader((root / "stimuli.csv").open())
    }
    names = {}
    for path in sorted((root / "ui_screenshots").glob("*.png")):
        vendor = path.stem.split("_")[0]
        original = metadata.get(path.stem, "")
        app = original.split("com.", 1)[-1] if "com." in original else path.stem
        names[path.stem] = c.image(
            "mobile_ui",
            path,
            "mobile",
            crop=crops[vendor],
            group="mobile_ui/app/" + app,
        )
    for path in sorted((root / "fixation_events").glob("*.txt")):
        subject = re.search(r"_U(\d+)_", path.name).group(1)
        starts = []
        ordernames = []
        for e in events(root / "user_events" / path.name):
            match = re.search(r"([\w]+)\.jpg", e["Description"])
            if match and match[1] in names:
                starts.append(float(e["Start"]))
                ordernames.append(match[1])
        order = np.argsort(starts)
        starts = np.asarray(starts)[order]
        ordernames = [ordernames[i] for i in order]
        groups = defaultdict(list)
        for r in events(path):
            if r["Event Type"] != "Fixation L":
                continue
            t = float(r["Start"])
            j = int(np.searchsorted(starts, t, side="right")) - 1
            if j < 0:
                continue
            elapsed = (t - starts[j]) / 1e6
            if elapsed >= 3.5:
                continue
            name = ordernames[j]
            crop = crops[name.split("_")[0]]
            groups[name].append(
                (
                    float(r["Location X"]) - crop[0],
                    float(r["Location Y"]) - crop[1],
                    min(float(r["Duration"]) / 1e6, 3.5 - elapsed),
                    elapsed,
                )
            )
        for name, seq in groups.items():
            c.add(
                names[name],
                subject,
                [a[:2] for a in seq],
                [a[2] for a in seq],
                [a[3] for a in seq],
            )


def websaliency(c, raw):
    images = {
        p.name: p
        for p in raw.rglob("*.png")
        if "fixation_maps" not in str(p) and "eyemaps" not in str(p)
    }
    # The older local screenshot mirror appended an extra .png; original JSON did not.
    for name, path in list(images.items()):
        if name.endswith(".png.png"):
            images.setdefault(name[:-4], path)
    for split in ("train", "test"):
        path = raw / (split + ".json")
        if not path.exists():
            path = raw / "original" / (split + ".download")
        for r in json.loads(path.read_text()):
            key = c.image("websaliency", images[r["name"]], "webpage", split)
            c.add(
                key,
                None,
                [(x - 1, y - 1) for x, y in zip(r["X"], r["Y"])],
                identity=False,
            )


def fiwi(c, raw):
    from scipy.io import loadmat

    root = locate(raw, "fixations.mat").parent
    for entry in loadmat(root / "fixations.mat", simplify_cells=True)["fixations"]:
        name = entry["img"]
        key = c.image(
            "fiwi",
            root / "stimuli" / name,
            "webpage",
            group="fiwi/" + Path(name).stem.split("(")[0].lower(),
            size=(1360, 768),
        )
        reconstructed = np.zeros((768, 1360), bool)
        for j, sub in enumerate(entry["subjects"]):
            if not isinstance(sub, dict):
                continue
            x = (
                np.floor(np.atleast_1d(sub["fix_x"]).astype(float) + 0.5).astype(int)
                - 1
            )
            y = (
                np.floor(np.atleast_1d(sub["fix_y"]).astype(float) + 0.5).astype(int)
                - 1
            )
            if not ((x >= 0) & (x < 1360) & (y >= 0) & (y < 768)).all():
                raise ValueError("FiWi coordinates out of bounds")
            d = np.atleast_1d(sub["fix_duration"]).astype(float) / 1000
            end = np.atleast_1d(sub["fix_time"]).astype(float) / 1000
            reconstructed[y, x] = True
            c.add(key, j, list(zip(x, y)), d, end - d)
        supplied = np.asarray(Image.open(root / "eyeMaps/all5" / name)) > 0
        if not np.array_equal(supplied, reconstructed):
            raise ValueError("FiWi author-map mismatch: " + name)
        c.audit["fiwi_author_maps_verified"] += 1


def adserp(c, raw):
    images = {p.stem: p for p in raw.rglob("*.png") if "__MACOSX" not in str(p)}
    metadata = {p.stem: p for p in raw.rglob("*.xml") if "__MACOSX" not in str(p)}
    for path in sorted(raw.rglob("*.csv")):
        if path.parent.name != "fixation-data":
            continue
        url = ET.parse(metadata[path.stem]).getroot().findtext("url")
        task = parse_qs(urlparse(url).query).get("q")
        if not task:
            raise ValueError("Missing AdSERP task: " + path.stem)
        key = c.image(
            "adserp", images[path.stem], "webpage", group="adserp/task/" + task[0]
        )
        rs = list(csv.DictReader(path.open()))
        start = min((float(r["timestamp"]) for r in rs), default=0)
        rs = [r for r in rs if float(r["timestamp"]) - start <= 3000]
        c.add(
            key,
            path.stem.split("-")[0],
            [(float(r["FPOGX"]), float(r["FPOGY"])) for r in rs],
            [float(r["FPOGD"]) / 1000 for r in rs],
            [(float(r["timestamp"]) - start) / 1000 for r in rs],
        )


def make_groups(images):
    """Union semantic groups, exact pixels and conservative near-duplicate candidates."""
    parent = list(range(len(images)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(images):
        for j, b in enumerate(images[:i]):
            similar = (
                abs(a["width"] / a["height"] - b["width"] / b["height"]) < 0.05
                and bin(a["dhash"] ^ b["dhash"]).count("1") <= 4
            )
            if (
                a["group"] == b["group"]
                or a["rgb_sha256"] == b["rgb_sha256"]
                or similar
            ):
                parent[find(i)] = find(j)
    members = defaultdict(list)
    for i, im in enumerate(images):
        members[find(i)].append(im)
    for items in members.values():
        key = token(sorted(im["id"] for im in items))[:20]
        for im in items:
            im["split_group"] = key


def choose_groups(images, observations, fractions, seed):
    """Deterministic search balancing screen counts, manufacturers and user/category coverage.

    Allocation unit is the entire duplicate/app group, never a person-row.
    Return best of 256 seeded assignments; report deviations rather than claim exact fractions.
    """
    groups = sorted({im["split_group"] for im in images})
    image_map = {im["id"]: im for im in images}
    features = defaultdict(Counter)
    for im in images:
        f = features[im["split_group"]]
        f["images"] += 1
        f["category:" + im["category"]] += 1
        if im.get("manufacturer"):
            f["vendor:" + im["manufacturer"]] += 1
    for r in observations:
        if r["image_id"] not in image_map or not r["identity_verified"]:
            continue
        im = image_map[r["image_id"]]
        features[im["split_group"]][
            "person:" + r["subject"] + "/" + im["category"]
        ] += 1
    total = sum(features.values(), Counter())
    names = list(fractions)
    best = None
    for attempt in range(256):
        rng = random.Random(seed + attempt)
        order = groups.copy()
        rng.shuffle(order)
        # Cumulative image counts approximate requested fractions when groups vary in size.
        cut = np.cumsum([fractions[n] for n in names])
        counts = {s: Counter() for s in names}
        assignment = {}
        n = 0
        for g in order:
            middle = (n + features[g]["images"] / 2) / max(1, total["images"])
            split = names[min(len(names) - 1, int(np.searchsorted(cut, middle)))]
            n += features[g]["images"]
            assignment[g] = split
            counts[split].update(features[g])
        score = 0.0
        for s in names:
            for key, amount in total.items():
                expected = amount * fractions[s]
                score += (counts[s][key] - expected) ** 2 / max(1, expected)
                if counts[s][key] == 0:
                    score += 1000 if key.startswith("person:") else 100
        if best is None or score < best[0]:
            best = (score, assignment)
    return best[1]


def split_corpus(images, records, seed=7):
    make_groups(images)
    by_group = defaultdict(list)
    for im in images:
        by_group[im["split_group"]].append(im)
    for im in images:
        im["split"] = None
    # Preserve official test membership; quarantine related training screens.
    for group in by_group.values():
        protected = {
            im["official_split"]
            for im in group
            if im["official_split"] in ("test", "validation")
        }
        external = any(im["source"] in ("fiwi", "adserp") for im in group)
        cross_source = len({im["source"] for im in group}) > 1
        for im in group:
            if im["official_split"] in ("test", "validation"):
                im["split"] = im["official_split"]
            elif im["source"] not in ("fiwi", "adserp") and (
                protected or external or cross_source
            ):
                im["split"] = "excluded_overlap"
    for source in ("ueyes", "mobile_ui", "websaliency"):
        part = [im for im in images if im["source"] == source and im["split"] is None]
        if not part:
            continue
        official_val = any(
            im["source"] == source and im["official_split"] == "validation"
            for im in images
        )
        fractions = (
            {"train": 1.0} if official_val else {"train": 0.9, "validation": 0.1}
        )
        if source == "mobile_ui":
            fractions = (
                {"train": 0.7, "validation": 0.1, "test": 0.2}
                if not official_val
                else {"train": 0.8, "test": 0.2}
            )
        assignment = choose_groups(part, records, fractions, seed)
        for im in part:
            im["split"] = assignment[im["split_group"]]
    lookup = {im["id"]: im for im in images}
    for index, r in enumerate(records):
        r["id"] = str(index)
        r["split"] = lookup[r["image_id"]]["split"]
    # External histories selected per person; whole related groups removed from query.
    for source, cap in [("fiwi", 10), ("adserp", 20)]:
        people = defaultdict(list)
        for r in records:
            if lookup[r["image_id"]]["source"] == source:
                people[r["subject"]].append(r)
        for person, rs in people.items():
            groups = defaultdict(list)
            for r in rs:
                groups[lookup[r["image_id"]]["split_group"]].append(r)
            order = sorted(groups, key=lambda g: token([seed, person, g]))
            # One representative per group; remaining group variants are excluded, never query.
            limit = min(cap, max(0, len(order) - 1))
            chosen = set(order[:limit])
            for g in order:
                candidates = sorted(groups[g], key=lambda r: r["image_id"])
                for j, r in enumerate(candidates):
                    r["split"] = (
                        "external_support"
                        if g in chosen and j == 0
                        else (
                            "excluded_support_group"
                            if g in chosen
                            else "external_validation"
                        )
                    )
        for im in images:
            if im["source"] == source:
                im["split"] = "external"
    return lookup


def build_histories(images, records, seed=52):
    by_image = {im["id"]: im for im in images}
    rows_by_person = defaultdict(list)
    for r in records:
        im = by_image[r["image_id"]]
        owner = r["subject"] if r["identity_verified"] else "dataset:" + im["source"]
        category = im["category"] if im["source"] == "ueyes" else "*"
        rows_by_person[(owner, category)].append(r)
    histories = {}
    audit = []
    for (owner, category), rs in sorted(rows_by_person.items()):
        pool = [r for r in rs if r["split"] in ("train", "external_support")]
        unique = {}
        for r in sorted(pool, key=lambda r: r["image_id"]):
            unique.setdefault(by_image[r["image_id"]]["split_group"], r)
        ordered = sorted(unique, key=lambda g: token([seed, owner, category, g]))
        full = [unique[g]["id"] for g in ordered]
        external = owner.startswith(("fiwi:", "adserp:"))
        short = full[: 10 if owner.startswith("fiwi:") else 20]
        if not external and len(short) == len(full):
            # Reserve at least one query image for personal-head training.
            short = short[: max(0, len(short) - 1)]
        key = token([owner, category])[:20]
        histories[key] = dict(
            owner=owner,
            category=category,
            short=short,
            extended=full[:80],
            full=full,
            train_queries=[
                r["id"]
                for r in rs
                if r["split"] == "train"
                and by_image[r["image_id"]]["split_group"]
                not in {
                    by_image[records[int(i)]["image_id"]]["split_group"] for i in short
                }
            ],
        )
        for r in rs:
            r["history_key"] = key
        audit.append(
            dict(
                owner=owner,
                category=category,
                short=len(short),
                extended=min(80, len(full)),
                full=len(full),
                short_fallback=len(short) < 8,
                split_counts=dict(Counter(r["split"] for r in rs)),
            )
        )
    return histories, audit


def audit_corpus(images, records, histories):
    lookup = {im["id"]: im for im in images}
    errors = []
    for im in images:
        if (
            im["official_split"] in ("test", "validation")
            and im["split"] != im["official_split"]
        ):
            errors.append("Official membership changed: " + im["id"])
    train_groups = {im["split_group"] for im in images if im["split"] == "train"}
    eval_groups = {
        im["split_group"]
        for im in images
        if im["split"] in ("validation", "test", "external")
    }
    if train_groups & eval_groups:
        errors.append("Train/evaluation screen-group overlap")
    val_groups = {im["split_group"] for im in images if im["split"] == "validation"}
    test_groups = {im["split_group"] for im in images if im["split"] == "test"}
    if val_groups & test_groups:
        errors.append("Validation/test screen-group overlap")
    for r in records:
        if r["split"] not in ("validation", "test", "external_validation"):
            continue
        q = lookup[r["image_id"]]
        h = histories[r["history_key"]]
        for index in h["full"]:
            support = records[int(index)]
            im = lookup[support["image_id"]]
            if im["split_group"] == q["split_group"]:
                errors.append("Query in history: " + r["id"])
            if r["identity_verified"] and r["subject"] != support["subject"]:
                errors.append("Wrong owner")
            if q["source"] == "ueyes" and im["category"] != q["category"]:
                errors.append("Wrong UEyes category")
            if support["split"] not in ("train", "external_support"):
                errors.append("Invalid history split")
    coverage = []
    people = defaultdict(set)
    for r in records:
        if r["identity_verified"]:
            people[(lookup[r["image_id"]]["source"], r["subject"])].add(r["split"])
    for (source, person), splits in people.items():
        if source == "mobile_ui":
            missing = sorted({"train", "validation", "test"} - splits)
            if missing:
                coverage.append(dict(subject=person, missing=missing))
    if coverage:
        errors.append("Mobile UI user coverage incomplete; inspect coverage_gaps")
    report = dict(
        errors=sorted(set(errors)),
        coverage_gaps=coverage,
        images=dict(Counter(im["source"] + "/" + str(im["split"]) for im in images)),
        observations=dict(
            Counter(
                lookup[r["image_id"]]["source"] + "/" + str(r["split"]) for r in records
            )
        ),
        official_test_images={
            s: sorted(
                im["id"]
                for im in images
                if im["source"] == s and im["official_split"] == "test"
            )
            for s in sorted({im["source"] for im in images})
        },
    )
    if errors:
        raise ValueError(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--source-path",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Reuse an existing raw release without copying its archive",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted preparation with the same source paths and seed",
    )
    a = p.parse_args()
    overrides = {k: Path(v) for k, v in (item.split("=", 1) for item in a.source_path)}
    if set(overrides) - {"ueyes", "mobile_ui", "websaliency", "fiwi", "adserp"}:
        p.error("Unknown source-path name")
    recipe = dict(
        raw=str(a.raw.resolve()),
        sources={k: str(v.resolve()) for k, v in overrides.items()},
        seed=a.seed,
        version=1,
    )
    marker = a.output / "preparation.json"
    if (a.output / "audit.json").exists():
        raise FileExistsError(
            "Completed prepared data is immutable; choose another output"
        )
    if a.output.exists() and any(a.output.iterdir()):
        from .io import read

        if not a.resume or not marker.exists() or read(marker) != recipe:
            raise FileExistsError(
                "Use a new versioned directory or --resume with identical preparation settings"
            )
    a.output.mkdir(parents=True, exist_ok=True)
    c = Corpus(a.output)
    save(marker, recipe)
    for name, func in [
        ("ueyes", ueyes),
        ("mobile_ui", mobile),
        ("websaliency", websaliency),
        ("fiwi", fiwi),
        ("adserp", adserp),
    ]:
        print("Preparing", name, flush=True)
        func(c, overrides.get(name, a.raw / name))
    # Without persistent identities there is one population target per screenshot.
    # Do not choose an arbitrary observer's fixation path as the dataset's history.
    pooled = {}
    verified = []
    for r in c.records:
        if r["identity_verified"]:
            verified.append(r)
            continue
        if r["image_id"] not in pooled:
            pooled[r["image_id"]] = dict(
                r, xy=[], duration_s=[], start_s=[], pooled_observations=0
            )
        target = pooled[r["image_id"]]
        for field in ("xy", "duration_s", "start_s"):
            target[field].extend(r[field])
        target["pooled_observations"] += 1
    c.records = verified + list(pooled.values())
    images = list(c.images.values())
    split_corpus(images, c.records, a.seed)
    histories, history_audit = build_histories(images, c.records)
    audit = audit_corpus(images, c.records, histories)
    write_rows(a.output / "images.jsonl", images)
    write_rows(a.output / "observations.jsonl", c.records)
    save(a.output / "histories.json", histories)
    save(a.output / "history_audit.json", history_audit)
    audit.update(
        seed=a.seed,
        history_seed=52,
        preprocessing=dict(c.audit),
        format_version=1,
        files={
            n: digest(a.output / n)
            for n in ("images.jsonl", "observations.jsonl", "histories.json")
        },
        protocol="salunblo-retrain-v1; same-category UEyes; Mobile70/10/20; external calibration excluded",
    )
    save(a.output / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
