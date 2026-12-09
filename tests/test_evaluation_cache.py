"""Resumes must bind actual code, labels and artifact bytes, including partial runs."""

import copy
from pathlib import Path
from queue import Empty
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from salunblo.training import evaluate as ev
from salunblo.training.io import implementation_fingerprint, read, save


def test_source_fingerprint_tracks_dirty_and_nested_code(tmp_path):
    code = tmp_path / "nested" / "model.py"
    code.parent.mkdir()
    code.write_text("value = 1\n")
    first = implementation_fingerprint(tmp_path)
    (tmp_path / "README.md").write_text("documentation")
    assert implementation_fingerprint(tmp_path) == first
    code.write_text("value = 2\n")
    assert implementation_fingerprint(tmp_path) != first


def test_legacy_and_changed_runs_are_archived_without_deleting_evidence(tmp_path):
    old = tmp_path / "evaluation/job"
    old.mkdir(parents=True)
    (old / "partial.npz").write_bytes(b"old prediction")
    save(tmp_path / "results.json", {"complete": True})
    context = {"implementation": "a", "prepared": "data"}
    out = ev.prepare_evaluation(tmp_path, context)
    assert not (out / "job").exists()
    assert not (tmp_path / "results.json").exists()
    archives = list((tmp_path / "evaluation-archive").iterdir())
    assert len(archives) == 1
    assert (
        archives[0] / "evaluation/job/partial.npz"
    ).read_bytes() == b"old prediction"
    assert read(archives[0] / "results.json")["complete"]
    save(out / "checkpoint.json", {"keep": True})
    ev.prepare_evaluation(tmp_path, context)
    assert (out / "checkpoint.json").exists()
    ev.prepare_evaluation(tmp_path, dict(context, implementation="b"))
    assert not (out / "checkpoint.json").exists()
    assert len(list((tmp_path / "evaluation-archive").iterdir())) == 2


@pytest.mark.parametrize(
    "change",
    ["code", "environment", "prediction", "image", "labels", "upstream", "legacy"],
)
def test_metrics_reuse_only_identical_inputs(tmp_path, monkeypatch, change):
    source = tmp_path / "screen.png"
    source.write_bytes(b"image v1")
    prediction = tmp_path / "prediction.npz"
    prediction.write_bytes(b"prediction v1")
    checkout = tmp_path / "upstream"
    upstream = checkout / ("saliency-benchmarking-" + ev.METRICS_COMMIT)
    upstream.mkdir(parents=True)
    script = upstream / "metric.py"
    script.write_text("value = 1")
    # Keep upstream fingerprinting real; control only the installed package hash.
    fingerprint = ev.implementation_fingerprint
    revision = ["v1"]
    monkeypatch.setattr(
        ev,
        "implementation_fingerprint",
        lambda root=None: revision[0] if root is None else fingerprint(root),
    )
    environment = {"torch": "a"}
    monkeypatch.setattr(ev, "numerical_environment", lambda: environment.copy())
    calls = []

    def score(*args):
        calls.append(True)
        return {"metrics": {"NSS": float(len(calls))}}

    monkeypatch.setattr(ev, "evaluate_upstream", score)
    rows = [
        dict(
            image_id="screen",
            path=source.name,
            prediction=str(prediction),
            xy=[[0, 0]],
            dataset="fiwi",
            split="test",
            control="own",
            subject="a",
            area_retention_auc=0.5,
            retention=[0, 1],
        )
    ]
    path = tmp_path / "metrics.json"
    task = (str(tmp_path), rows, str(checkout), str(path))
    first = ev.metric_job(task)
    assert ev.metric_job(task) == first and len(calls) == 1
    if change == "code":
        revision[0] = "v2"
    elif change == "environment":
        environment["torch"] = "b"
    elif change == "prediction":
        prediction.write_bytes(b"prediction v2")
    elif change == "image":
        source.write_bytes(b"image v2")
    elif change == "labels":
        rows[0]["xy"] = [[1, 0]]
    elif change == "upstream":
        script.write_text("value = 2")
    else:
        save(path, {"metrics": {"NSS": -100}})
    updated = ev.metric_job(task)
    assert len(calls) == 2 and updated["metrics"]["NSS"] == 2
    assert ev.metric_job(task) == updated and len(calls) == 2
    prediction.unlink()
    with pytest.raises(FileNotFoundError):
        ev.metric_job(task)


def test_prediction_resume_recomputes_missing_or_changed_artifacts(
    tmp_path, monkeypatch
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    save(bundle / "centers.json", {})
    row = dict(
        id="0",
        image_id="screen",
        path="screen.png",
        split="test",
        subject="a",
        xy=[[1, 0]],
    )
    corpus = SimpleNamespace(
        records=[row],
        image=lambda r: dict(id="screen", source="fiwi", path="screen.png"),
    )
    monkeypatch.setattr(ev, "TrainingCorpus", lambda *args: corpus)

    class Provider:
        def clear(self):
            self.images, self.points, self.boxes = {}, {}, {}

        def set_ram_cache(self, *args):
            pass

    calls = []

    class Composition:
        def __init__(self, *args):
            pass

        def calibrate(self, *args):
            return dict(profile=None, memory=None, extra=None)

        def predict(self, *args, **kwargs):
            calls.append(True)
            return torch.arange(6.0).log_softmax(0).reshape(2, 3)

    monkeypatch.setattr(ev, "provider_for", lambda *args: Provider())
    monkeypatch.setattr(ev, "Composition", Composition)
    original_load = ev.load
    monkeypatch.setattr(
        ev,
        "load",
        lambda path, *args: {}
        if Path(path).name == "head.pt"
        else original_load(path, *args),
    )
    monkeypatch.setattr(ev, "add_observations", lambda *args: None)
    job = dict(
        id="job",
        source="fiwi",
        control="population",
        short=[],
        extended=[],
        full=[],
        queries=["0"],
    )
    context = {"implementation": "a"}
    ev.prepare_evaluation(tmp_path, context)

    def run():
        pending = [copy.deepcopy(job)]

        def get(**kwargs):
            if pending:
                return pending.pop()
            raise Empty

        ev.inference_worker(
            "unused", tmp_path, bundle, "cpu", SimpleNamespace(get=get), context=context
        )

    run()
    run()
    assert len(calls) == 1
    folder = tmp_path / "evaluation/job"
    prediction = folder / "0.npz"
    prediction.unlink()
    run()
    assert len(calls) == 2 and prediction.exists()
    with prediction.open("wb") as stream:
        np.savez(stream, log_density=np.zeros((2, 3)))
    run()
    assert len(calls) == 3
    # Resume a partial job: the row's provenance must agree too.
    (folder / "complete.json").unlink()
    info = read(folder / "0.json")
    info["signature"] = "old code"
    save(folder / "0.json", info)
    run()
    assert len(calls) == 4
    context["implementation"] = "b"
    ev.prepare_evaluation(tmp_path, context)
    run()
    assert len(calls) == 5
