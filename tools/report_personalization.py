"""Export audited control evidence, then reproduce paired observer statistics offline."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("NSS", "AUC", "CC", "NLL_nats_per_fixation")
SPLITS = {
    "ueyes": "test",
    "mobile_ui": "test",
    "fiwi": "external_validation",
    "adserp": "external_validation",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def token(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def paired_statistics(left, right, seed=493, draws=10000, higher=True):
    """Resample paired observers, never individual fixations or categories."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.ndim != 1 or left.shape != right.shape or not len(left):
        raise ValueError("Expected nonempty paired observer vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite paired scores")
    delta = left - right
    indices = np.random.default_rng(seed).integers(len(left), size=(draws, len(left)))
    gain = delta if higher else -delta
    return dict(
        observers=len(left),
        left_mean=float(left.mean()),
        right_mean=float(right.mean()),
        delta=float(delta.mean()),
        delta_ci95=(
            np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist()
            if len(left) > 1
            else None
        ),
        improved=int((gain > 1e-12).sum()),
        tied=int((np.abs(gain) <= 1e-12).sum()),
        worse=int((gain < -1e-12).sum()),
        delta_quantiles=np.quantile(delta, [0, 0.25, 0.5, 0.75, 1]).tolist(),
    )


def collect_evidence(work, prepared):
    result = read(work / "results.json")
    audit = read(prepared / "audit.json")
    if (
        not result.get("complete")
        or audit["errors"]
        or token(audit) != result["prepared"]
    ):
        raise ValueError("Incomplete results or mismatched prepared corpus")
    for name, expected in audit["files"].items():
        if digest(prepared / name) != expected:
            raise ValueError("Changed prepared file: " + name)
    if digest(work / "bundle/manifest.json") != result["bundle_sha256"]:
        raise ValueError("Bundle manifest differs from evaluated bundle")
    records = {
        r["id"]: r
        for r in map(
            json.loads,
            (prepared / "observations.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    images = {
        r["id"]: r
        for r in map(
            json.loads,
            (prepared / "images.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    expected = Counter(
        token(r) for r in result["cohorts"] if SPLITS.get(r["dataset"]) == r["split"]
    )
    found, rows = Counter(), []
    for path in sorted((work / "evaluation").glob("*/job.json")):
        job = read(path)
        split = SPLITS.get(job["source"])
        metric_path = path.with_name(str(split) + "_metrics.json")
        if split is None or not metric_path.exists():
            continue
        metric = read(metric_path)
        found[token(metric)] += 1
        complete = read(path.with_name("complete.json"))
        # Legacy evidence remains inspectable; v2 runs also bind code/runtime.
        expected_signature = (
            token(dict(job=job, context=result["evaluation_context"]))
            if "evaluation_context" in result
            else token([job, result["bundle_sha256"], result["prepared"]])
        )
        if complete["signature"] != expected_signature:
            raise ValueError("Stale completed control: " + job["id"])
        queries = [r for r in complete["rows"] if r["split"] == split]
        if not queries or any(
            not records[r["id"]]["identity_verified"] for r in queries
        ):
            raise ValueError("Missing or unverified control observations")
        if {r["id"] for r in complete["rows"]} != set(job["queries"]):
            raise ValueError("Incomplete queries")
        for r in queries:
            original = records[r["id"]]
            if (r["image_id"], r["subject"], r["xy"]) != (
                original["image_id"],
                original["subject"],
                original["xy"],
            ):
                raise ValueError("Query provenance mismatch")
        support = [records[i] for i in job["full"]]
        if job["control"] == "population" and support:
            raise ValueError("Population control contains history")
        if any(
            (r["subject"] == job["owner"]) == (job["control"] == "wrong")
            for r in support
        ):
            raise ValueError("Control has incorrect history owner")
        if any(not r["identity_verified"] for r in support):
            raise ValueError("Unverified support owner")
        for field in ("id", "rgb_sha256", "split_group"):
            q = {images[r["image_id"]][field] for r in queries}
            h = {images[r["image_id"]][field] for r in support}
            if q & h:
                raise ValueError("Support/query content overlap")
        if metric["images"] != len({r["image_id"] for r in queries}) or metric[
            "fixations"
        ] != sum(len(r["xy"]) for r in queries):
            raise ValueError("Metric denominators do not match queries")
        rows.append(
            dict(
                dataset=job["source"],
                split=split,
                observer=job["owner"],
                category=job["category"],
                control=job["control"],
                query_sha256=token(
                    sorted((r["id"], r["image_id"], r["xy"]) for r in queries)
                ),
                history_sha256=token(
                    [
                        [records[i]["image_id"] for i in job[k]]
                        for k in ("short", "extended", "full")
                    ]
                ),
                history=complete["history"],
                fallback=complete.get("fallback"),
                queries=len(queries),
                images=metric["images"],
                fixations=metric["fixations"],
                metrics={k: metric["metrics"][k] for k in METRICS},
            )
        )
    if found != expected:
        raise ValueError("Control files do not reproduce the final result cohorts")
    return dict(
        protocol="personalization-controls-v1",
        source_sha256=digest(work / "results.json"),
        bundle_sha256=result["bundle_sha256"],
        prepared_fingerprint=result["prepared"],
        script_sha256=digest(Path(__file__)),
        rows=rows,
        excluded="WebSaliency has no verified individual observers.",
        metric_contract="Training evaluator: upstream smoothed NSS/AUC/CC; native NLL. Equal category cohorts within observer, then equal observers. Not the seven-model table reduction.",
    )


def summarize(evidence):
    indexed = {}
    for row in evidence["rows"]:
        key = tuple(
            row[k] for k in ("dataset", "split", "observer", "category", "control")
        )
        if key in indexed:
            raise ValueError("Duplicate observer/category/control")
        indexed[key] = row
    comparisons, observers = [], []
    for dataset in sorted({r["dataset"] for r in evidence["rows"]}):
        for left, right in (("own", "population"), ("own_matched", "wrong")):
            groups = defaultdict(list)
            left_keys = {k[:-1] for k in indexed if k[0] == dataset and k[-1] == left}
            right_keys = {k[:-1] for k in indexed if k[0] == dataset and k[-1] == right}
            if left_keys != right_keys:
                raise ValueError("Unpaired observer/category cohorts")
            for key, row in indexed.items():
                if key[0] != dataset or key[-1] != left:
                    continue
                other = indexed.get(key[:-1] + (right,))
                if other is None or row["query_sha256"] != other["query_sha256"]:
                    raise ValueError("Unpaired query cohorts")
                if (
                    left == "own_matched"
                    and row["history_sha256"] != other["history_sha256"]
                ):
                    raise ValueError("Own/wrong histories are not screen matched")
                groups[row["observer"]].append((row, other))
            if not groups:
                continue
            fallback = sum(
                bool(a["fallback"]) or (right == "wrong" and bool(b["fallback"]))
                for pairs in groups.values()
                for a, b in pairs
            )
            summary = dict(
                dataset=dataset,
                left=left,
                right=right,
                observers=len(groups),
                category_cohorts=sum(map(len, groups.values())),
                fallback_cohorts=fallback,
                interpretation=(
                    "includes limited-history fallback; not a full-personalization control"
                    if fallback
                    else "full personalization"
                ),
                metrics={},
            )
            for metric in METRICS:
                a, b = [], []
                for observer, pairs in sorted(groups.items()):
                    av = float(np.mean([x["metrics"][metric] for x, _ in pairs]))
                    bv = float(np.mean([y["metrics"][metric] for _, y in pairs]))
                    a.append(av)
                    b.append(bv)
                    observers.append(
                        dict(
                            dataset=dataset,
                            observer=observer,
                            left=left,
                            right=right,
                            metric=metric,
                            left_score=av,
                            right_score=bv,
                            delta=av - bv,
                            category_cohorts=len(pairs),
                        )
                    )
                summary["metrics"][metric] = paired_statistics(
                    a, b, higher=metric != "NLL_nats_per_fixation"
                )
            comparisons.append(summary)
    return dict(
        protocol=evidence["protocol"],
        evidence_sha256=token(evidence),
        bundle_sha256=evidence["bundle_sha256"],
        bootstrap=dict(
            draws=10000,
            seed=493,
            unit="observer",
            interval="paired percentile 95%; conditional on fixed queries, support, donors and trained bundle; no correction for multiple comparisons",
        ),
        comparisons=comparisons,
        per_observer=observers,
    )


def render(result):
    lines = [
        "# Personalization controls",
        "",
        "Generated by `tools/report_personalization.py` from audited, held-out control cohorts.",
        "",
        "NSS: higher is better. Intervals describe paired differences, not separate score intervals.",
        "",
        "| Dataset | Comparison | Observers | Left NSS | Right NSS | Difference [95% CI] | Improved / tied / worse | Fallback cohorts |",
        "|---|---|---:|---:|---:|---|---|---:|",
    ]
    for row in result["comparisons"]:
        m = row["metrics"]["NSS"]
        ci = m["delta_ci95"]
        interval = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "not estimated"
        lines.append(
            f"| {row['dataset']} | {row['left']} − {row['right']} | {row['observers']} | {m['left_mean']:.3f} | {m['right_mean']:.3f} | {m['delta']:+.3f} {interval} | {m['improved']} / {m['tied']} / {m['worse']} | {row['fallback_cohorts']} / {row['category_cohorts']} |"
        )
    lines += [
        "",
        "`own − population` measures the benefit of available personal history. `own_matched − wrong` holds calibration images fixed and changes their observer's fixations. History length and fallback status must be read with the scores.",
        "",
        "All 11 FiWi matched controls have only 1–3 common support images and use the evaluator's fallback. They do **not** test the public full-profile API. Use the separate [unseen-observer experiment](unseen-observers.md) for a full-profile, screen-matched FiWi control.",
        "",
        "UEyes and Mobile UI contain people shared with training; they test new screens. FiWi and AdSERP are outside Salunblo shared-weight training, with supervised calibration in related webpage domains. AdSERP has no screen-matched donor control. WebSaliency is excluded because individual identities are unverified.",
        "",
        "Reduction: average category cohorts within each observer, then give observers equal weight. The 10,000-draw paired observer bootstrap (seed 493) conditions on the trained bundle, images, support selection and donor assignments. Donors and screens can be shared. These intervals do not capture training-seed, donor-selection or new-image uncertainty and are not simultaneous significance tests.",
        "",
        "JSON includes AUC, CC and native NLL, quartiles and paired observer scores; the CSV exposes the observer-level gain distribution. No original images, fixations or profiles are exported. These smoothed training-evaluator metrics differ from the seven-model comparison and the native-density history-length experiment.",
        "",
        "Reproduce the published statistics without model/data downloads:",
        "",
        "```sh",
        "python tools/report_personalization.py",
        "```",
        "",
        "Re-extract and audit evidence after running the training evaluator:",
        "",
        "```sh",
        "python tools/report_personalization.py --extract --work training-runs/retrain-s7 --prepared datasets/prepared/native-v1",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--work", type=Path, default=ROOT / "training-runs/retrain-s7")
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "datasets/prepared/native-v1"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks")
    args = parser.parse_args()
    evidence_path = args.output / "personalization-evidence.json"
    evidence = (
        collect_evidence(args.work, args.prepared)
        if args.extract
        else read(evidence_path)
    )
    result = summarize(evidence)
    if args.extract:
        write(evidence_path, evidence)
    write(args.output / "personalization-controls.json", result)
    (args.output / "personalization-controls.md").write_text(
        render(result), encoding="utf-8"
    )
    with (args.output / "personalization-observers.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["per_observer"][0]))
        writer.writeheader()
        writer.writerows(result["per_observer"])
    print(f"Exported {len(result['comparisons'])} paired comparisons to {args.output}")


if __name__ == "__main__":
    main()
