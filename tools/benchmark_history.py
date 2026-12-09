"""Paired history-length ablation of a frozen Salunblo training bundle.

Run from the checkout: python tools/benchmark_history.py --compute
Audit is the default. Completed jobs resume automatically; --plot-only redraws
published results without loading data or networks. See benchmarks/README.md.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import random
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
COUNTS = [0, 1, 5, 10, 20, 40, 80]
METRICS = ("NSS", "AUC", "retention40", "IG_uniform_bits")


def cohort(corpus, seeds, query_limit=0, user_limit=0):
    """Freeze queries first; use unique, nested own-observer support screens."""
    by_user = defaultdict(list)
    for r in corpus.records:
        im = corpus.image(r)
        if im["source"] in ("mobile_ui", "fiwi") and r["identity_verified"]:
            by_user[r["subject"]].append(r)
    fiwi = {
        u: {corpus.image(r)["split_group"] for r in rs}
        for u, rs in by_user.items()
        if u.startswith("fiwi:")
    }
    common = sorted(set.intersection(*fiwi.values()))
    random.Random(20261209).shuffle(common)
    if len(common) < 81:
        raise ValueError("FiWi needs >=81 screens shared by verified observers")
    fiwi_support = set(common[:80])
    selected, excluded = [], []
    for user, rows in sorted(by_user.items()):
        source = corpus.image(rows[0])["source"]
        support, queries = {}, {}
        # A screen group is the sampling unit, never an individual fixation.
        for r in rows:
            im = corpus.image(r)
            group = im["split_group"]
            if source == "mobile_ui":
                allowed_support = r["split"] == "train"
                allowed_query = r["split"] == "test"
            else:
                if r["split"] not in (
                    "external_support",
                    "external_validation",
                    "excluded_support_group",
                ):
                    raise ValueError("Unexpected FiWi split")
                allowed_support, allowed_query = (
                    group in fiwi_support,
                    group not in fiwi_support,
                )
            if allowed_support:
                support.setdefault(group, r["id"])
            if allowed_query:
                queries.setdefault(group, r["id"])
        if len(support) < 80 or not queries:
            excluded.append(
                dict(subject=user, support=len(support), queries=len(queries))
            )
            continue
        q = sorted(queries.values())
        random.Random("queries:" + user).shuffle(q)
        if query_limit:
            q = q[:query_limit]
        selected.append(
            dict(
                subject=user,
                dataset=source,
                queries=q,
                support=sorted(support.values()),
                available_support=len(support),
            )
        )
    if user_limit:
        selected = [
            r
            for source in ("mobile_ui", "fiwi")
            for r in [v for v in selected if v["dataset"] == source][:user_limit]
        ]
    if {r["dataset"] for r in selected} != {"mobile_ui", "fiwi"}:
        raise ValueError("Both domains need eligible observers")
    jobs = []
    for person in selected:
        for seed in seeds:
            ids = person["support"].copy()
            random.Random(f"{seed}:{person['subject']}").shuffle(ids)
            for count in COUNTS:
                jobs.append(
                    dict(
                        subject=person["subject"],
                        dataset=person["dataset"],
                        seed=seed,
                        count=count,
                        support=ids[:count],
                        queries=person["queries"],
                    )
                )
    # Check globally per source, including content duplicates across different IDs.
    for source in ("mobile_ui", "fiwi"):
        part = [j for j in jobs if j["dataset"] == source]
        for field in ("id", "rgb_sha256", "split_group"):
            support = {
                corpus.image(corpus.records[int(i)])[field]
                for j in part
                for i in j["support"]
            }
            queries = {
                corpus.image(corpus.records[int(i)])[field]
                for j in part
                for i in j["queries"]
            }
            if support & queries:
                raise ValueError(f"Support/query overlap: {source}/{field}")
        for job in part:
            for i in job["support"] + job["queries"]:
                r = corpus.records[int(i)]
                if r["subject"] != job["subject"] or not r["xy"]:
                    raise ValueError("Invalid support owner or empty fixations")
            for field in ("rgb_sha256", "split_group"):
                if (
                    len(
                        {
                            corpus.image(corpus.records[int(i)])[field]
                            for i in job["support"]
                        }
                    )
                    != job["count"]
                ):
                    raise ValueError("Support images must be distinct")
    return jobs, excluded


def score(log_density, xy):
    """Native unsmoothed densities; exact full-pixel AUC with half-credit ties."""
    import numpy as np
    from scipy.special import logsumexp

    z = np.asarray(log_density, dtype=np.float64)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Invalid predicted density")
    z = z - logsumexp(z)
    points = np.asarray(xy, dtype=float)
    if (
        not np.isfinite(points).all()
        or (points < 0).any()
        or (points >= [z.shape[1], z.shape[0]]).any()
    ):
        raise ValueError("Invalid fixation coordinates")
    x, y = points.astype(int).T
    p = np.exp(z)
    at = p[y, x]
    order = np.argsort(-p.ravel(), kind="stable")
    ordered = p.ravel()[order[::-1]]
    left = np.searchsorted(ordered, at, side="left")
    right = np.searchsorted(ordered, at, side="right")
    ranks = np.empty(p.size, dtype=np.int64)
    ranks[order] = np.arange(p.size)
    return dict(
        NSS=float(((at - p.mean()) / p.std()).mean()) if np.ptp(p) > 0 else 0.0,
        AUC=float(((left + right) / (2 * p.size)).mean()),
        retention40=float((ranks[y * p.shape[1] + x] < int(0.4 * p.size)).mean()),
        IG_uniform_bits=float((z[y, x].mean() + np.log(p.size)) / np.log(2)),
        fixations=len(points),
    )


class Progress:
    """Heartbeat covers long CPU/GPU operations as well as model sub-stages."""

    def __init__(self, path, total, completed):
        self.path, self.total, self.done = path, total, completed
        self.initial = completed
        self.start = time.monotonic()
        self.stage, self.detail, self.job = "loading", {}, {}
        self.times = defaultdict(list)
        self.pending = []
        self.stop = threading.Event()
        self.write_lock = threading.Lock()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def snapshot(self):
        with self.write_lock:
            self._snapshot()

    def _snapshot(self):
        from salunblo.training.io import save

        elapsed = time.monotonic() - self.start
        eta = None
        if self.times and all(self.times[n] for n in self.pending):
            # Fit cost depends on history size. Use observed per-size means,
            # falling back to overall mean until each size has been measured.
            all_times = [t for ts in self.times.values() for t in ts]
            mean = (
                sum(all_times) / len(all_times)
                if all_times
                else elapsed / (self.done - self.initial)
            )
            eta = sum(
                sum(self.times[n]) / len(self.times[n]) if self.times[n] else mean
                for n in self.pending
            )
        state = dict(
            stage=self.stage,
            job=self.job,
            detail=self.detail,
            done=self.done,
            total=self.total,
            elapsed_seconds=elapsed,
            eta_seconds=eta,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        save(self.path, state)

        def duration(seconds):
            return time.strftime("%H:%M:%S", time.gmtime(seconds))

        print(
            f"[{state['updated_utc']}] {self.done}/{self.total} jobs | {self.stage} | "
            f"{self.job} | {self.detail} | elapsed {duration(elapsed)} | "
            f"ETA {duration(eta) if eta is not None else 'estimating'}",
            flush=True,
        )

    def loop(self):
        while not self.stop.wait(15):
            self.snapshot()

    def report(self, event):
        self.detail = event


def summarize(plan, completed):
    import numpy as np

    people = defaultdict(list)
    for r in completed:
        people[r["dataset"], r["subject"], r["count"]].append(r)
    per_user = []
    for (dataset, user, count), repeats in sorted(people.items()):
        per_user.append(
            dict(
                dataset=dataset,
                subject=user,
                count=count,
                queries=len(repeats[0]["rows"]),
                seeds=len(repeats),
                **{
                    m: float(
                        np.mean(
                            [np.mean([r[m] for r in rep["rows"]]) for rep in repeats]
                        )
                    )
                    for m in METRICS
                },
            )
        )
    summary = []
    for dataset in ("mobile_ui", "fiwi"):
        baseline = {
            r["subject"]: r
            for r in per_user
            if r["dataset"] == dataset and r["count"] == 0
        }
        for count in COUNTS:
            rows = [
                r for r in per_user if r["dataset"] == dataset and r["count"] == count
            ]
            if not rows:
                continue
            rng = np.random.default_rng(493)
            draws = rng.integers(0, len(rows), (10000, len(rows)))
            item = dict(
                dataset=dataset,
                count=count,
                users=len(rows),
                queries=sum(r["queries"] for r in rows),
            )
            for metric in METRICS:
                values = np.array([r[metric] for r in rows])
                delta = values - np.array(
                    [baseline[r["subject"]][metric] for r in rows]
                )
                item[metric] = dict(
                    mean=float(values.mean()),
                    ci95=np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
                    delta_vs_zero=float(delta.mean()),
                    delta_ci95=np.quantile(
                        delta[draws].mean(1), [0.025, 0.975]
                    ).tolist(),
                )
            summary.append(item)
    return dict(
        complete=len(completed) == len(plan["jobs"]),
        plan=plan,
        summary=summary,
        per_user=per_user,
    )


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter, PercentFormatter

    if not result["complete"]:
        raise ValueError("Do not publish an incomplete curve")
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    titles = (
        "NSS (higher is better)",
        "AUC (higher is better)",
        "Fixations retained in top 40% of pixels",
        "Information gain vs uniform (bits/fixation)",
    )
    styles = [
        ("mobile_ui", "Mobile UI / in-domain", "#2166ac", "o", "-"),
        ("fiwi", "FiWi / out-of-domain", "#b35806", "s", "--"),
    ]
    for ax, metric, title in zip(axes.flat, METRICS, titles):
        for source, label, color, marker, line in styles:
            rows = sorted(
                [r for r in result["summary"] if r["dataset"] == source],
                key=lambda r: r["count"],
            )
            x = [r["count"] for r in rows]
            ax.plot(
                x,
                [r[metric]["mean"] for r in rows],
                color=color,
                marker=marker,
                linestyle=line,
                label=f"{label} (n={rows[0]['users']})",
            )
            ax.fill_between(
                x,
                [r[metric]["ci95"][0] for r in rows],
                [r[metric]["ci95"][1] for r in rows],
                color=color,
                alpha=0.12,
            )
        ax.set_xscale("symlog", linthresh=5, linscale=0.65, base=2)
        ax.xaxis.set_major_locator(FixedLocator(COUNTS))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("History: distinct images (linear to 5; log2 above)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.axvline(8, color="#777777", linestyle=":", linewidth=1)
        if metric == "retention40":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        frameon=False,
    )
    fig.suptitle("Salunblo: effect of personal history length", fontsize=17, y=0.98)
    fig.text(
        0.06,
        0.035,
        "Same held-out queries at every length; equal-weight observers; shaded 95% observer-bootstrap intervals.\n"
        "0/1: population; 5: local adaptation only; >=8: full profile (dotted threshold). One frozen model; no retraining.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0.09, 0.99, 0.88))
    fig.savefig(output / "history-length.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "datasets/prepared/native-v1"
    )
    parser.add_argument(
        "--bundle", type=Path, default=ROOT / "training-runs/retrain-s7/bundle"
    )
    parser.add_argument(
        "--work", type=Path, default=ROOT / "training-runs/history-length"
    )
    parser.add_argument(
        "--cache-work", type=Path, default=ROOT / "training-runs/retrain-s7"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--query-limit",
        type=int,
        default=0,
        help="Technical check only: queries per person",
    )
    parser.add_argument(
        "--user-limit",
        type=int,
        default=0,
        help="Technical check only: users per dataset",
    )
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(json.loads((args.output / "history-length.json").read_text()), args.output)
        return
    if (
        args.threads < 1
        or min(args.query_limit, args.user_limit) < 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Invalid limits, threads or duplicate seeds")
    if (args.query_limit or args.user_limit) and args.output.resolve() == (
        ROOT / "benchmarks"
    ).resolve():
        parser.error("Technical checks require a separate --output and --work")
    import numpy as np
    import torch
    from salunblo._composition import Composition
    from salunblo._progress import report_progress
    from salunblo.training.artifacts import add_observations
    from salunblo.training.composition import provider_for, CALIBRATION
    from salunblo.training.engine import TrainingCorpus, load, atomic_torch
    from salunblo.training.io import read, save, digest, token

    class BenchmarkComposition(Composition):
        # profile() depends only on the short support and source, not on full
        # history. At 20/40/80 these fits are identical. Reuse them within one
        # observer; recalibrate the full-history-dependent OOF/local state.
        def profile(self, short, source):
            key = (tuple(short), source)
            if key not in self.short_profiles:
                self.short_profiles[key] = super().profile(short, source)
            return self.short_profiles[key]

    args.work.mkdir(parents=True, exist_ok=True)
    # OS lock is released even after a crash; its file is safe to retain on resume.
    run_lock = (args.work / "run.lock").open("a+b")
    run_lock.write(b"0")
    run_lock.flush()
    run_lock.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(run_lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    corpus = TrainingCorpus(args.prepared, args.work)
    jobs, excluded = cohort(corpus, args.seeds, args.query_limit, args.user_limit)
    manifest = read(args.bundle / "manifest.json")
    if manifest["training"]["prepared_fingerprint"] != corpus.fingerprint:
        raise ValueError("Bundle was trained against another prepared corpus")
    if manifest["calibration"] != CALIBRATION:
        raise ValueError("Evaluator calibration differs from the bundle")
    print("Auditing bundle hashes...", flush=True)
    for name, expected in manifest["files"].items():
        if digest(args.bundle / name) != expected:
            raise ValueError("Changed bundle file: " + name)
    implementation = [
        "_composition.py",
        "_provider.py",
        "_bandwidth.py",
        "_kde.py",
        "_math.py",
        "_networks.py",
        "training/artifacts.py",
        "training/composition.py",
    ]
    plan = dict(
        protocol="history-length-v1",
        counts=COUNTS,
        seeds=args.seeds,
        prepared_fingerprint=corpus.fingerprint,
        bundle_sha256=digest(args.bundle / "manifest.json"),
        code={name: digest(ROOT / "src/salunblo" / name) for name in implementation},
        script_sha256=digest(Path(__file__)),
        calibration=CALIBRATION,
        device=args.device,
        threads=args.threads,
        torch_version=torch.__version__,
        numpy_version=np.__version__,
        jobs=jobs,
        excluded_observers=excluded,
        technical_check=bool(args.query_limit or args.user_limit),
        sampling="Mobile UI: train support/test queries; FiWi: 80 common screens reserved globally with seed 20261209; remaining screens are queries. Nested own-user support prefixes; short=min(n,20), extended=min(n,80), full=n.",
        small_history="Existing training evaluator semantics: n<2 population; n=5 local D100 only; n>=8 full composition. Public create_profile rejects n<8.",
        metrics="Native unsmoothed density, integer-floor fixation coordinates; AUC full-pixel negatives with half-credit ties; NSS population SD; retention40 stable raster ties; IG relative to uniform, not center bias.",
        aggregation="Equal images within observer, then equal seeds, then equal observers. 10000 paired observer bootstrap draws, seed 493; conditional on fixed queries/support/model; no training-seed or image-population uncertainty.",
        cache="Frozen image features and label-keyed local fits on disk; identical short-profile fits reused within observer. Full-history-dependent calibration rerun. Not a timing benchmark.",
    )
    plan_path = args.work / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Changed experiment inputs; use a new --work directory")
    save(plan_path, plan)
    print(
        json.dumps(
            dict(
                jobs=len(jobs),
                cohorts={
                    s: dict(
                        users=len({j["subject"] for j in jobs if j["dataset"] == s}),
                        queries=len(
                            {i for j in jobs if j["dataset"] == s for i in j["queries"]}
                        ),
                    )
                    for s in ("mobile_ui", "fiwi")
                },
                excluded=len(excluded),
                work=str(args.work),
            ),
            indent=2,
        ),
        flush=True,
    )
    if not args.compute:
        print(
            "Audit passed. Add --compute to run; repeat the same command to resume.",
            flush=True,
        )
        return
    import matplotlib  # noqa: F401 - Check the plotting extra before expensive work.

    torch.set_num_threads(args.threads)
    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    signature = token(plan)
    completed, pending = [], []
    for job in jobs:
        path = args.work / "jobs" / (token(job)[:20] + ".json")
        if path.exists():
            value = read(path)
            if value["signature"] != signature:
                raise ValueError("Stale job")
            completed.append(value)
        else:
            pending.append((job, path))
    progress = Progress(args.work / "status.json", len(jobs), len(completed))
    for value in completed:
        progress.times[value["count"]].append(value["seconds"])
    progress.pending = [j["count"] for j, _ in pending]
    progress.thread.start()
    try:
        provider = (
            provider_for(args.bundle, args.cache_work, args.device) if pending else None
        )
        if provider:
            provider.set_ram_cache(1024)
            composition = BenchmarkComposition(
                provider,
                load(args.bundle / "head.pt"),
                read(args.bundle / "centers.json"),
            )
        previous_subject = None
        for job, path in pending:
            if job["subject"] != previous_subject:
                composition.short_profiles = {}
                previous_subject = job["subject"]
            start = time.monotonic()
            progress.job = {k: job[k] for k in ("dataset", "subject", "seed", "count")}
            progress.stage, progress.detail = "fitting", {}
            progress.snapshot()
            provider.clear()
            profile_path = path.with_suffix(".pt")
            if profile_path.exists():
                ck = load(profile_path, args.device)
                if ck["signature"] != signature:
                    raise ValueError("Stale profile")
                state = ck["state"]
            else:
                ids = job["support"]
                # The single-image point has no fitting stage in the existing evaluator.
                if len(ids) >= 2:
                    add_observations(provider, corpus, ids)
                with report_progress(progress.report), torch.enable_grad():
                    state = composition.calibrate(
                        ids[:20], ids[:80], ids, job["dataset"]
                    )
                    state["local"] = provider.fit_local(ids) if len(ids) >= 2 else None
                atomic_torch(profile_path, dict(signature=signature, state=state))
            provider.clear()
            provider.fixed_local = state["local"]
            progress.stage = "predicting + scoring"
            rows = []
            # Query fixations are used only by score(), never passed to the provider.
            for n, i in enumerate(job["queries"]):
                progress.detail = dict(query=n + 1, total=len(job["queries"]))
                r = corpus.records[int(i)]
                provider.images.clear()
                provider.boxes.clear()
                provider.add(i, corpus.open(r))
                pred = composition.predict(
                    i, state["profile"], state["memory"], [], extra=state["extra"]
                )
                rows.append(dict(id=i, **score(pred.cpu().numpy(), r["xy"])))
            seconds = time.monotonic() - start
            value = dict(
                signature=signature,
                **job,
                rows=rows,
                seconds=seconds,
                fallback=state.get("fallback"),
            )
            save(path, value)
            completed.append(value)
            progress.times[job["count"]].append(seconds)
            progress.done += 1
            progress.pending = progress.pending[1:]
        progress.stage, progress.detail = "exporting", {}
        result = summarize(plan, completed)
        result["created_utc"] = datetime.now(timezone.utc).isoformat()
        result["compute_seconds"] = sum(r["seconds"] for r in completed)
        result["hardware"] = (
            torch.cuda.get_device_name(args.device)
            if args.device.startswith("cuda")
            else args.device
        )
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "history-length.json", result)
        flat = []
        for row in result["summary"]:
            for m in METRICS:
                v = row[m]
                flat.append(
                    dict(
                        dataset=row["dataset"],
                        history=row["count"],
                        users=row["users"],
                        queries=row["queries"],
                        metric=m,
                        mean=v["mean"],
                        ci95_low=v["ci95"][0],
                        ci95_high=v["ci95"][1],
                        delta_vs_zero=v["delta_vs_zero"],
                        delta_ci95_low=v["delta_ci95"][0],
                        delta_ci95_high=v["delta_ci95"][1],
                    )
                )
        with (args.output / "history-length.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        plot(result, args.output)
        progress.stage = "complete"
    except BaseException as error:
        progress.stage, progress.detail = "interrupted", dict(error=str(error))
        raise
    finally:
        progress.stop.set()
        progress.thread.join()
        progress.snapshot()


if __name__ == "__main__":
    main()
