"""Protect matched histories, leakage checks and the paired release estimator."""

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_deepgaze as runner  # noqa: E402


def fixture(tmp_path, pooled=False):
    prepared = tmp_path / "prepared"
    source = tmp_path / "source"
    dataset = "websaliency" if pooled else "mobile_ui"
    owner = "dataset:websaliency" if pooled else "alice"
    subject = None if pooled else owner
    images = [
        dict(
            id=str(n),
            source=dataset,
            width=8,
            height=8,
            path=f"{n}.png",
            rgb_sha256=f"rgb{n}",
            split_group=f"group{n}",
        )
        for n in range(4)
    ]
    rows = [
        dict(
            id=str(n),
            image_id=str(n),
            subject=subject,
            identity_verified=not pooled,
            history_key="h",
            xy=[[1, 2]],
            split="train" if n < 2 else "test",
        )
        for n in range(4)
    ]
    history = dict(
        owner=owner,
        category="*",
        short=["1", "0"],
        extended=["1", "0"],
        full=["1", "0"],
    )
    job = dict(
        id=runner.token(["h", "own"])[:20],
        control="own",
        queries=["2", "3"],
        source=dataset,
        **history,
    )
    prepared.mkdir()
    for name, values in [("images.jsonl", images), ("observations.jsonl", rows)]:
        (prepared / name).write_text(
            "\n".join(json.dumps(r) for r in values), encoding="utf-8"
        )
    runner.save(prepared / "histories.json", {"h": history})
    runner.save(source / "evaluation" / job["id"] / "job.json", job)
    cohort = dict(
        observations={r["id"]: dict(r, dataset=dataset) for r in rows[2:]},
        images={im["id"]: im for im in images[2:]},
    )
    return prepared, source, cohort, rows, images, job


def test_exact_ordered_full_history_and_smoke_queries(tmp_path):
    prepared, source, cohort, *_ = fixture(tmp_path)
    jobs, _, _ = runner.build_plan(cohort, prepared, source)
    assert jobs[0]["support"] == ["1", "0"]
    assert jobs[0]["queries"] == ["2", "3"]
    limited = runner.select_jobs(jobs, profile_limit=1, query_limit=1)
    assert limited[0]["support"] == ["1", "0"]
    assert limited[0]["queries"] == ["2"]
    assert jobs[0]["queries"] == ["2", "3"]


@pytest.mark.parametrize(
    "mutation", ["subject", "identity", "split", "rgb", "group", "path", "history"]
)
def test_rejects_leakage_wrong_owner_and_changed_saved_history(tmp_path, mutation):
    prepared, source, cohort, rows, images, job = fixture(tmp_path)
    if mutation == "subject":
        rows[0]["subject"] = "bob"
    if mutation == "identity":
        rows[0]["identity_verified"] = False
    if mutation == "split":
        rows[0]["split"] = "test"
    if mutation == "rgb":
        images[0]["rgb_sha256"] = images[3]["rgb_sha256"]
    if mutation == "group":
        images[0]["split_group"] = images[3]["split_group"]
    if mutation == "path":
        images[0]["path"] = images[3]["path"]
    if mutation == "history":
        job["full"] = ["0", "1"]
        runner.save(source / "evaluation" / job["id"] / "job.json", job)
    for name, values in [("images.jsonl", images), ("observations.jsonl", rows)]:
        (prepared / name).write_text(
            "\n".join(json.dumps(r) for r in values), encoding="utf-8"
        )
    with pytest.raises(ValueError):
        runner.build_plan(cohort, prepared, source)


def test_websaliency_uses_actual_pooled_history(tmp_path):
    prepared, source, cohort, *_ = fixture(tmp_path, pooled=True)
    jobs, _, _ = runner.build_plan(cohort, prepared, source)
    assert jobs[0]["pooled"] and jobs[0]["support"] == ["1", "0"]


def scores_fixture():
    observations = {}
    per_model = {m: {} for m in runner.LABELS}
    # Two categories of alice must form one cluster, not two independent people.
    for i, (subject, count, value) in enumerate(
        [("alice", 10, 2), ("alice", 1, 4), ("bob", 1, 8)]
    ):
        identifier = str(i)
        observations[identifier] = dict(
            id=identifier,
            dataset="ueyes",
            subject=subject,
            identity_verified=True,
            xy=[[1, 1]] * count,
        )
        for model in per_model:
            v = value if model == runner.MODEL else 1
            sums = {
                m: v * (count if m in runner.metrics.PROTOCOL["point_mean"] else 1)
                for m in runner.metrics.METRICS
            }
            per_model[model][identifier] = dict(
                id=identifier, fixations=count, pairs=1, sums=sums
            )
    return per_model, observations


def test_paired_estimator_preserves_fixation_weighting_and_person_clusters():
    values, observations = scores_fixture()
    scores = runner.summarize(values, observations)
    paired = runner.paired_intervals(values, observations, draws=3000)["ueyes"]
    assert paired["observers"] == 2
    assert scores[runner.MODEL]["ueyes"]["NSS"] == pytest.approx(32 / 12)
    assert paired["comparisons"]["salunblo"]["NSS"]["delta"] == pytest.approx(
        32 / 12 - 1
    )
    assert paired["comparisons"]["salunblo"]["CC"]["delta"] == pytest.approx(14 / 3 - 1)
    assert paired["comparisons"]["salunblo"]["NSS"]["ci95"] == pytest.approx(
        [24 / 11 - 1, 7]
    )
    swapped = copy.deepcopy(values)
    swapped[runner.MODEL], swapped["salunblo"] = (
        swapped["salunblo"],
        swapped[runner.MODEL],
    )
    reverse = runner.paired_intervals(swapped, observations, draws=3000)["ueyes"]
    lo, hi = paired["comparisons"]["salunblo"]["NSS"]["ci95"]
    assert reverse["comparisons"]["salunblo"]["NSS"]["ci95"] == pytest.approx(
        [-hi, -lo]
    )


def test_no_observer_ci_for_pooled_data_and_no_missing_scores():
    values, observations = scores_fixture()
    for row in observations.values():
        row["identity_verified"] = False
    assert not runner.paired_intervals(values, observations)["ueyes"]["available"]
    del values[runner.MODEL]["0"]
    with pytest.raises(ValueError, match="Incomplete"):
        runner.summarize(values, observations)


def test_resizing_preserves_native_aspect_ratio(tmp_path):
    path = tmp_path / "image.png"
    runner.Image.new("RGB", (500, 2000)).save(path)
    assert runner.resized_image(path).shape == (1024, 256, 3)


def test_query_score_requires_every_metric_and_correct_fixation_count():
    values, observations = scores_fixture()
    row = copy.deepcopy(values[runner.MODEL]["0"])
    row["sums"]["NSS"] = np.nan
    with pytest.raises(ValueError):
        runner.validate_score(row, observations["0"])


def test_bundled_reference_reproduces_published_release(tmp_path):
    reference = runner.ROOT / "benchmarks/deepgaze-release-reference.json.gz"
    release = runner.ROOT / "benchmarks/results.json"
    value = runner.load_reference(reference, release)
    assert len(value["queries"]) == 3544
    assert all(len(rows) == 3544 for rows in value["models"].values())
    # JSON whitespace/checkout line endings do not change the release identity.
    rewritten = tmp_path / "release.json"
    rewritten.write_text(json.dumps(runner.read(release)), encoding="utf-8")
    assert runner.load_reference(reference, rewritten) == value
    damaged = tmp_path / "damaged.gz"
    damaged.write_bytes(reference.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        runner.load_reference(damaged, release)
    with pytest.raises(ValueError, match="membership"):
        runner.reference_scores({"observations": {}}, reference, release)


def test_smoke_report_is_labelled_and_contains_all_three_methods(tmp_path):
    values, observations = scores_fixture()
    result = dict(
        smoke=True,
        scores=runner.summarize(values, observations),
        paired=runner.paired_intervals(values, observations, draws=100),
    )
    runner.write_report(tmp_path, result)
    report = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "SMOKE TEST" in report
    assert all(label in report for label in runner.LABELS.values())
    assert (
        len((tmp_path / "metrics.csv").read_text(encoding="utf-8-sig").splitlines())
        == 4
    )


def test_windows_fixation_mask_preserves_duplicate_counts():
    pytest.importorskip("IPython")
    pytest.importorskip("lmdb")
    pytest.importorskip("tensorboard")
    import torch
    from salunblo._deepgaze import archive_path

    try:
        archive = archive_path(offline=True)
    except FileNotFoundError:
        pytest.skip("Pinned upstream archive is not cached")
    runner.adaptation_api(archive)
    from deepgaze_pytorch.data import FixationMaskTransform

    item = dict(
        image=torch.zeros((3, 8, 8)),
        x=np.array([1, 1, 3], dtype=np.int32),
        y=np.array([2, 2, 4], dtype=np.int32),
    )
    mask = FixationMaskTransform(sparse=False)(item)["fixation_mask"]
    assert mask.shape == (8, 8)
    assert mask.sum().item() == 3 and mask[2, 1].item() == 2 and mask[4, 3].item() == 1
    runner.adaptation_api(
        archive
    )  # Repeated profiles must reuse the same pinned modules.
