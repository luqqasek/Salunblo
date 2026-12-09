"""Full-profile own/wrong controls on FiWi observers outside shared-weight training."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys

from benchmark_history import score, METRICS
from report_personalization import paired_statistics, read, write, digest, token

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def cohort(corpus):
    people = defaultdict(dict)
    for row in corpus.records:
        im = corpus.image(row)
        if im["source"] != "fiwi":
            continue
        if row["split"] in ("train", "validation", "test"):
            raise ValueError("FiWi must be outside shared-weight training")
        if row["identity_verified"] and row["xy"]:
            people[row["subject"]].setdefault(im["split_group"], row["id"])
    if len(people) < 2:
        raise ValueError("Need at least two verified FiWi observers")
    common = sorted(set.intersection(*(set(rows) for rows in people.values())))
    random.Random(20261209).shuffle(common)
    if len(common) < 81:
        raise ValueError("Need 80 reserved support groups and held-out queries")
    # Match the history-length experiment's global query partition, but give
    # EVERY observer the same 20 support screens in the same order.
    support, queries = common[:20], common[80:]
    users = sorted(people)
    jobs = [
        dict(
            observer=user,
            donor=users[(n + 1) % len(users)],
            support=[people[user][g] for g in support],
            queries=[people[user][g] for g in queries],
        )
        for n, user in enumerate(users)
    ]
    for field in ("id", "rgb_sha256", "split_group"):
        h = {
            corpus.image(corpus.records[int(i)])[field]
            for j in jobs
            for i in j["support"]
        }
        q = {
            corpus.image(corpus.records[int(i)])[field]
            for j in jobs
            for i in j["queries"]
        }
        if h & q or len(h) != 20:
            raise ValueError("Duplicate support or support/query overlap")
    return jobs


@contextmanager
def lock_work(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "run.lock").open("a+b") as stream:
        stream.write(b"0")
        stream.flush()
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def summarize(evidence):
    rows = evidence["observers"]
    if not rows or len({r["observer"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate observers")
    result = dict(
        protocol="fiwi-unseen-matched20-v1",
        evidence_sha256=token(evidence),
        bundle_sha256=evidence["plan"]["bundle_sha256"],
        observers=len(rows),
        comparisons=[],
    )
    for left, right in (("own", "population"), ("own", "wrong")):
        result["comparisons"].append(
            dict(
                left=left,
                right=right,
                metrics={
                    k: paired_statistics(
                        [r[left][k] for r in rows], [r[right][k] for r in rows]
                    )
                    for k in METRICS
                },
            )
        )
    return result


def publish(evidence, output):
    result = summarize(evidence)
    write(output / "unseen-observers-evidence.json", evidence)
    write(output / "unseen-observers.json", result)
    lines = [
        "# Unseen observers: matched FiWi histories",
        "",
        "FiWi is outside this bundle's shared-weight training. This is supervised calibration on related webpage images, not zero-shot inference or an in-domain held-out-person split.",
        "",
        f"{result['observers']} verified observers; 20 identical support screens per profile; {evidence['observers'][0]['queries']} fixed query screens per observer. Every profile uses full personalization, with no small-history fallback.",
        "",
        "| Comparison | NSS left | NSS right | Paired difference [95% CI] | Improved / tied / worse |",
        "|---|---:|---:|---|---|",
    ]
    for row in result["comparisons"]:
        m = row["metrics"]["NSS"]
        lo, hi = m["delta_ci95"]
        lines.append(
            f"| {row['left']} − {row['right']} | {m['left_mean']:.3f} | {m['right_mean']:.3f} | {m['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {m['improved']} / {m['tied']} / {m['worse']} |"
        )
    lines += [
        "",
        "Support screens are selected by a seeded shuffle of common screen groups (seed 20261209), before examining scores. The first 80 groups are reserved globally, matching the history-length experiment; the first 20 form every profile and queries use the remaining groups. RGB hashes, IDs and screen groups must be disjoint. The donor is the next observer in sorted cyclic order, chosen without query labels. The donor and own profiles use the same screens and history length; fixation counts can differ.",
        "",
        "Query labels are used only for scoring. Frozen image caches are reused; this experiment does not measure runtime. Metrics use native unsmoothed densities: NSS, full-pixel AUC with half-credit ties, top-40% area retention, and information gain against uniform in bits/fixation. Do not compare scalar values to the smoothed historical control tables.",
        "",
        "Equal query images within each observer, then equal observers. Intervals use 10,000 paired observer bootstrap draws, seed 493. They condition on this bundle, these screens, fixed support and donor assignments; donor reuse and shared images are not resampled. They do not measure training-seed or new-image uncertainty and are not simultaneous tests. Per-observer scores and exact selected record IDs are in the evidence JSON.",
        "",
        "Reproduce the fixed experiment (omit `--compute` to audit; rerun to resume):",
        "",
        "```sh",
        "python tools/benchmark_unseen.py --compute --device cuda:0",
        "python tools/benchmark_unseen.py --summarize",
        "```",
        "",
        "Changing the inputs or implementation requires a new `--work` directory. Full in-domain generalization to unseen UEyes/Mobile UI people still requires separate subject-disjoint training and is not claimed here.",
        "",
    ]
    (output / "unseen-observers.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "datasets/prepared/native-v1"
    )
    parser.add_argument(
        "--bundle", type=Path, default=ROOT / "training-runs/retrain-s7/bundle"
    )
    parser.add_argument(
        "--work", type=Path, default=ROOT / "training-runs/unseen-controls"
    )
    parser.add_argument(
        "--cache-work", type=Path, default=ROOT / "training-runs/retrain-s7"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        publish(read(args.output / "unseen-observers-evidence.json"), args.output)
        return
    import numpy as np
    import torch
    from salunblo._composition import Composition
    from salunblo._progress import progress_scope
    from salunblo._weights import resolve
    from salunblo._deepgaze import archive_path
    from salunblo.training.composition import provider_for, CALIBRATION
    from salunblo.training.engine import TrainingCorpus, load, atomic_torch
    from salunblo.training.artifacts import add_observations

    torch.set_num_threads(args.threads)
    torch.manual_seed(7)
    with lock_work(args.work):
        corpus = TrainingCorpus(args.prepared, args.work)
        jobs = cohort(corpus)
        _, manifest, _ = resolve(weights_path=args.bundle, local_files_only=True)
        archive_path(offline=True)
        if (
            manifest["training"]["prepared_fingerprint"] != corpus.fingerprint
            or manifest["calibration"] != CALIBRATION
        ):
            raise ValueError("Bundle/corpus/calibration mismatch")
        plan = dict(
            protocol="fiwi-unseen-matched20-v1",
            prepared=corpus.fingerprint,
            bundle_sha256=digest(args.bundle / "manifest.json"),
            jobs=jobs,
            code={
                p.relative_to(ROOT).as_posix(): digest(p)
                for p in sorted((ROOT / "src/salunblo").rglob("*.py"))
            },
            script_sha256=digest(Path(__file__)),
            scoring_sha256=digest(ROOT / "tools/benchmark_history.py"),
            device=args.device,
            threads=args.threads,
            torch=torch.__version__,
            numpy=np.__version__,
        )
        plan_path = args.work / "plan.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Experiment changed; use a new --work directory")
        write(plan_path, plan)
        print(
            f"Audited {len(jobs)} observers, 20 matched support screens and {len(jobs[0]['queries'])} queries each",
            flush=True,
        )
        if not args.compute:
            return
        signature = token(plan)
        provider = provider_for(args.bundle, args.cache_work, args.device)
        provider.set_ram_cache(1024)
        composition = Composition(
            provider, load(args.bundle / "head.pt"), read(args.bundle / "centers.json")
        )
        paths = {
            j["observer"]: args.work / (token(j["observer"])[:16] + ".pt") for j in jobs
        }
        for n, job in enumerate(jobs):
            path = paths[job["observer"]]
            if path.exists():
                if load(path)["signature"] != signature:
                    raise ValueError("Stale profile")
                continue
            print(f"Calibrating {n + 1}/{len(jobs)}: {job['observer']}", flush=True)
            write(
                args.work / "status.json",
                dict(stage="calibrating", done=n, total=len(jobs)),
            )
            provider.clear()
            add_observations(provider, corpus, job["support"])
            with progress_scope(False), torch.enable_grad():
                state = composition.calibrate(
                    job["support"], job["support"], job["support"], "fiwi"
                )
                state["local"] = provider.fit_local(job["support"])
            if state.get("fallback"):
                raise ValueError("Full-profile experiment fell back")
            atomic_torch(path, dict(signature=signature, state=state))
        completed = []
        for n, job in enumerate(jobs):
            dest = args.work / (token(job["observer"])[:16] + ".json")
            if dest.exists():
                record = read(dest)
                if record["signature"] != signature:
                    raise ValueError("Stale scores")
                completed.append(record)
                continue
            record = dict(
                observer=job["observer"],
                donor=job["donor"],
                queries=len(job["queries"]),
                signature=signature,
            )
            for control, owner in (
                ("population", None),
                ("own", job["observer"]),
                ("wrong", job["donor"]),
            ):
                print(
                    f"Scoring {n + 1}/{len(jobs)} {job['observer']} {control}",
                    flush=True,
                )
                write(
                    args.work / "status.json",
                    dict(stage="scoring", done=n, total=len(jobs), control=control),
                )
                state = (
                    load(paths[owner], args.device)["state"]
                    if owner
                    else dict(profile=None, memory=None, extra=None, local=None)
                )
                provider.clear()
                provider.fixed_local = state["local"]
                scores = []
                for i in job["queries"]:
                    row = corpus.records[int(i)]
                    provider.images.clear()
                    provider.boxes.clear()
                    provider.add(i, corpus.open(row))
                    pred = composition.predict(
                        i, state["profile"], state["memory"], [], extra=state["extra"]
                    )
                    scores.append(score(pred.cpu().numpy(), row["xy"]))
                record[control] = {
                    k: float(np.mean([r[k] for r in scores])) for k in METRICS
                }
            write(dest, record)
            completed.append(record)
        publish(dict(plan=plan, observers=completed), args.output)
        write(
            args.work / "status.json",
            dict(stage="complete", done=len(jobs), total=len(jobs)),
        )


if __name__ == "__main__":
    main()
