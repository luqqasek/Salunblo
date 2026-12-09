"""Image-area retention and saliency metrics from the pinned Tuebingen evaluator."""

from pathlib import Path
import sys
import zipfile
import requests
import numpy as np
from scipy.integrate import trapezoid
from .io import save, read, digest

COMMIT = "6d80c2dff827788a09ba289141e04708b4b52ea3"


def upstream(folder):
    folder = Path(folder)
    root = folder / ("saliency-benchmarking-" + COMMIT)
    marker = root / "installed_files.json"
    if not marker.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://github.com/matthias-k/saliency-benchmarking/archive/{COMMIT}.zip"
        )
        path = folder / "upstream.zip"
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with path.open("wb") as f:
                for block in response.iter_content(1024**2):
                    f.write(block)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                target = (folder / name).resolve()
                if not target.is_relative_to(folder.resolve()):
                    raise ValueError("Unsafe upstream ZIP")
            archive.extractall(folder)
        save(marker, {str(p.relative_to(root)): digest(p) for p in root.rglob("*.py")})
        path.unlink()
    for name, sha in read(marker).items():
        # Training may have created this manifest on Windows, evaluation may run in WSL.
        if digest(root / Path(name.replace("\\", "/"))) != sha:
            raise ValueError("Changed upstream evaluation code")
    sys.path.insert(0, str(root))
    from saliency_benchmarking.evaluation import Benchmark
    from saliency_benchmarking.saliency_map_provider import SaliencyMapProvider

    return Benchmark, SaliencyMapProvider


def retention(log_density, xy):
    """Integrate fixation retention over 101 area budgets, breaking ties in raster order."""
    a = np.asarray(log_density)
    points = np.asarray(xy).astype(int)
    order = np.argsort(-a.ravel(), kind="stable")
    ranks = np.empty(a.size, np.int64)
    ranks[order] = np.arange(1, a.size + 1)
    at = np.sort(ranks[points[:, 1] * a.shape[1] + points[:, 0]])
    budgets = np.floor(np.arange(101) * a.size / 100).astype(np.int64)
    areas = budgets / a.size
    hits = np.searchsorted(at, budgets, side="right") / len(at)
    return dict(
        area_retention_auc=float(trapezoid(hits, areas)),
        areas=areas.tolist(),
        retention=hits.tolist(),
    )


def evaluate_upstream(
    root, records, predictions, checkout, metrics=("AUC", "sAUC", "NSS", "CC", "KLDiv")
):
    import pysaliency
    from pysaliency.datasets import get_image_hash

    Benchmark, Provider = upstream(checkout)
    stimuli = pysaliency.FileStimuli([str(Path(root) / r["path"]) for r in records])
    if len(set(stimuli.stimulus_ids)) != len(stimuli):
        raise ValueError("Duplicate images within metric cohort")
    lookup = dict(zip(stimuli.stimulus_ids, predictions))

    class Predictions(pysaliency.Model):
        def _log_density(self, stimulus):
            with np.load(lookup[get_image_hash(stimulus)]) as f:
                return f["log_density"].astype(np.float64)

    class CohortProvider(Provider):
        def baseline_model_for_sAUC(self, model):
            return pysaliency.models.ShuffledBaselineModel(
                model, stimuli, memory_cache_size=2
            )

    xs = []
    ys = []
    ns = []
    for i, r in enumerate(records):
        xy = np.asarray(r["xy"])
        xs.extend(xy[:, 0])
        ys.extend(xy[:, 1])
        ns.extend([i] * len(xy))
    fix = pysaliency.Fixations.create_without_history(xs, ys, ns)
    model = Predictions(memory_cache_size=2)
    benchmark = Benchmark(
        stimuli,
        fix,
        CohortProvider(fixations_per_image=None, kernel_size=24.0),
        empirical_kernel_size=23.99,
        cache_empirical_maps=False,
    )
    names = metrics
    metrics = {}
    unavailable = {}
    for name in names:
        if name == "sAUC" and len(records) < 2:
            unavailable[name] = "Requires at least two images"
            continue
        average, _ = benchmark.evaluate_metric(name, model)
        metrics[name] = (
            float(average) if average is not None and np.isfinite(average) else None
        )
    metrics["NLL_nats_per_fixation"] = float(
        -np.mean(model.log_likelihoods(stimuli, fix))
    )
    return dict(
        metrics=metrics,
        unavailable=unavailable,
        upstream_commit=COMMIT,
        images=len(records),
        fixations=len(xs),
        prediction_kernel_px=24.0,
        empirical_kernel_px=23.99,
        protocol="probabilistic upstream-code-on-new-cohort; not an official server submission",
    )
