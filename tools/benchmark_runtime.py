"""Measure public-API calibration and prediction in a fresh process per history size."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import subprocess
import sys

from report_personalization import read, write, digest, token

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def fixture(corpus, maximum):
    people = {}
    for r in corpus.records:
        if (
            corpus.image(r)["source"] == "mobile_ui"
            and r["identity_verified"]
            and r["xy"]
        ):
            people.setdefault(r["subject"], []).append(r)
    for user, rows in sorted(people.items()):
        support, queries = {}, {}
        for r in rows:
            group = corpus.image(r)["split_group"]
            if r["split"] == "train":
                support.setdefault(group, r["id"])
            elif r["split"] == "test":
                queries.setdefault(group, r["id"])
        if len(support) >= maximum and len(queries) >= 5:
            support = [support[k] for k in sorted(support)]
            random.Random(37).shuffle(support)
            return dict(
                observer=user,
                support=support[:maximum],
                queries=[queries[k] for k in sorted(queries)[:5]],
            )
    raise ValueError(
        "No Mobile UI observer with enough distinct train screens and five test screens"
    )


def check_density(density, image):
    import numpy as np

    if (
        density.shape != (image.height, image.width)
        or density.dtype != np.float32
        or not np.isfinite(density).all()
        or density.min() < 0
        or abs(float(density.sum(dtype=np.float64)) - 1) > 1e-5
    ):
        raise ValueError("Invalid model density")


def worker(args):
    import numpy as np
    import torch
    from salunblo import Salunblo, UserProfile
    from salunblo.training.engine import TrainingCorpus
    from _measurement import environment, measure

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    corpus = TrainingCorpus(args.prepared, args.work)
    plan = read(args.work / "plan.json")
    if token(plan) != args.signature or plan["prepared"] != corpus.fingerprint:
        raise ValueError("Changed runtime plan or prepared data")
    ids = plan["fixture"]["support"][: args.worker]
    support = [corpus.records[int(i)] for i in ids]
    images = [corpus.open(r) for r in support]
    queries = [corpus.open(corpus.records[int(i)]) for i in plan["fixture"]["queries"]]
    model = Salunblo(
        weights_path=args.bundle, device=args.device, local_files_only=True
    )
    density, cold = measure(lambda: model.predict(queries[0]), args.device)
    check_density(density, queries[0])
    print(f"Calibrating {args.worker} images through public API", flush=True)
    profile, calibration = measure(
        lambda: model.create_profile(
            images, [r["xy"] for r in support], source="pooled", progress=False
        ),
        args.device,
    )
    path = args.work / f"profile-{args.worker}.npz"
    profile.save(path)
    loaded = UserProfile.load(path)
    np.testing.assert_allclose(
        model.predict(queries[0], profile),
        model.predict(queries[0], loaded),
        rtol=1e-5,
        atol=1e-8,
    )
    timings = []
    for _ in range(args.repeats):
        for query in queries:
            density, measurement = measure(
                lambda: model.predict(query, loaded), args.device
            )
            check_density(density, query)
            timings.append(measurement)
    seconds = [r["seconds"] for r in timings]
    record = dict(
        history_images=args.worker,
        signature=args.signature,
        created_utc=datetime.now(timezone.utc).isoformat(),
        environment=environment(args.device, args.threads),
        model_fingerprint=model.model_fingerprint,
        cold_prediction=cold,
        calibration=calibration,
        profile_bytes=path.stat().st_size,
        predictions=timings,
        prediction_seconds=dict(
            median=float(np.median(seconds)),
            p95=float(np.quantile(seconds, 0.95)),
            samples=len(seconds),
        ),
        query_dimensions=[list(q.size) for q in queries],
        support_dimensions=[list(im.size) for im in images],
        support_fixations=sum(len(r["xy"]) for r in support),
    )
    write(args.work / f"runtime-{args.worker}.json", record)


def publish(result, output):
    write(output / "runtime.json", result)
    lines = [
        "# Public API runtime and memory",
        "",
        "Measured on real Mobile UI images with local weights and the public `Salunblo` API. Each history size runs in a fresh subprocess. These are engineering measurements for one observer and one machine, not universal hardware requirements.",
        "",
        "| History images | Calibration (s) | Warm prediction median / p95 (s) | Peak process RAM (GiB) | Peak CUDA allocated / reserved (GiB) | Profile (MiB) |",
        "|---:|---:|---|---:|---|---:|",
    ]
    for r in result["measurements"]:
        phases = [r["cold_prediction"], r["calibration"], *r["predictions"]]
        ram = max(p["rss_peak_bytes"] for p in phases) / 1024**3
        gpu = "not applicable"
        if r["environment"]["device"].startswith("cuda"):
            gpu = " / ".join(
                f"{max(p[k] for p in phases) / 1024**3:.2f}"
                for k in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")
            )
        lines.append(
            f"| {r['history_images']} | {r['calibration']['seconds']:.2f} | {r['prediction_seconds']['median']:.3f} / {r['prediction_seconds']['p95']:.3f} | {ram:.2f} | {gpu} | {r['profile_bytes'] / 1024**2:.2f} |"
        )
    e = result["measurements"][0]["environment"]
    lines += [
        "",
        f"Hardware: **{e['device_name']}**, {e['processor']}, {e['physical_ram_bytes'] / 1024**3:.1f} GiB system RAM. {e['platform']}; Python {e['python']}; PyTorch {e['torch']}; torchvision {e['torchvision']}; {e['threads']} CPU threads.",
        "",
        "The JSON records every trial, native image dimensions, fixation counts, package versions, bundle fingerprint and input/code hashes. Five fixed query screens are repeated three times by default; p95 is descriptive for this small sample. The history prefixes contain 8, 20 and 80 distinct training screens from one verified observer. The source setting is the public default `pooled`.",
        "",
        "Calibration includes extraction of image features and all profile fitting; images are decoded before timing. No disk feature cache or previously fitted profile is used. Warm prediction keeps the networks loaded but recomputes image features. Profile serialization is outside calibration timing. Cold-prediction timing includes loading and verifying local weights, but excludes downloads and Python imports. Operating-system file caches are not flushed.",
        "",
        "RAM is process RSS sampled every 10 ms and can miss short spikes. CUDA numbers are this process's PyTorch allocator peaks, synchronized at phase boundaries; reserved memory includes allocator caching. They exclude driver/context and other processes and are not an exact minimum VRAM requirement. CPU and MPS performance are not inferred from these GPU measurements.",
        "",
        "Run on your machine (audit first; measurements overwrite only this tool's results):",
        "",
        "```sh",
        "python tools/benchmark_runtime.py",
        "python tools/benchmark_runtime.py --compute --device cuda:0 --counts 8 20 80",
        "```",
        "",
        "Install `.[benchmark]` for psutil. Use `--device cpu`, `--device mps`, `--threads`, `--repeats`, `--prepared`, `--bundle`, `--work` and `--output` as needed. CPU calibration may take much longer. Timing runs should be made with the selected device otherwise idle; the script does not claim to control system-wide contention.",
        "",
    ]
    (output / "runtime.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "datasets/prepared/native-v1"
    )
    parser.add_argument(
        "--bundle", type=Path, default=ROOT / "training-runs/retrain-s7/bundle"
    )
    parser.add_argument("--work", type=Path, default=ROOT / "output/runtime")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--counts", type=int, nargs="+", default=[8, 20, 80])
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--signature", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        args.repeats < 1
        or args.threads < 1
        or min(args.counts) < 8
        or len(set(args.counts)) != len(args.counts)
    ):
        parser.error("Require positive repeats/threads and distinct history sizes >=8")
    if args.worker is not None:
        worker(args)
        return
    from salunblo.training.engine import TrainingCorpus
    from salunblo._weights import resolve
    from benchmark_unseen import lock_work

    with lock_work(args.work):
        corpus = TrainingCorpus(args.prepared, args.work)
        selected = fixture(corpus, max(args.counts))
        _, manifest, fingerprint = resolve(
            weights_path=args.bundle, local_files_only=True
        )
        if manifest["training"]["prepared_fingerprint"] != corpus.fingerprint:
            raise ValueError("Bundle and corpus differ")
        for field in ("id", "rgb_sha256", "split_group"):
            h = {
                corpus.image(corpus.records[int(i)])[field] for i in selected["support"]
            }
            q = {
                corpus.image(corpus.records[int(i)])[field] for i in selected["queries"]
            }
            if h & q or len(h) != max(args.counts):
                raise ValueError("Duplicate support or query overlap")
        plan = dict(
            fixture=selected,
            prepared=corpus.fingerprint,
            bundle_fingerprint=fingerprint,
            bundle_sha256=digest(args.bundle / "manifest.json"),
            counts=args.counts,
            repeats=args.repeats,
            device=args.device,
            threads=args.threads,
            script_sha256=digest(Path(__file__)),
            measurement_sha256=digest(ROOT / "tools/_measurement.py"),
            code={
                p.relative_to(ROOT).as_posix(): digest(p)
                for p in sorted((ROOT / "src/salunblo").rglob("*.py"))
            },
        )
        write(args.work / "plan.json", plan)
        print(
            f"Audited runtime fixture: {selected['observer']}, histories {args.counts}, five queries",
            flush=True,
        )
        if not args.compute:
            return
        measurements = []
        for count in args.counts:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(count),
                "--signature",
                token(plan),
                "--prepared",
                str(args.prepared.resolve()),
                "--bundle",
                str(args.bundle.resolve()),
                "--work",
                str(args.work.resolve()),
                "--device",
                args.device,
                "--threads",
                str(args.threads),
                "--repeats",
                str(args.repeats),
            ]
            subprocess.run(command, check=True)
            row = read(args.work / f"runtime-{count}.json")
            if (
                row["signature"] != token(plan)
                or row["model_fingerprint"] != fingerprint
            ):
                raise ValueError("Runtime result provenance mismatch")
            measurements.append(row)
            print(
                f"Finished history={count}: calibration {row['calibration']['seconds']:.2f}s",
                flush=True,
            )
        publish(
            dict(
                protocol="public-api-runtime-v1", plan=plan, measurements=measurements
            ),
            args.output,
        )


if __name__ == "__main__":
    main()
