"""Statistical units and leakage boundaries of the published release evidence."""

import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return importlib.import_module("report_personalization")


def test_paired_bootstrap_resamples_differences_and_respects_metric_direction(report):
    result = report.paired_statistics([1, 21, 101], [0, 20, 100])
    assert result["delta_ci95"] == [1, 1]
    assert result["improved"] == 3
    lower = report.paired_statistics([1, 5, 3], [2, 4, 3], higher=False)
    assert (lower["improved"], lower["tied"], lower["worse"]) == (1, 1, 1)
    assert report.paired_statistics([2], [1])["delta_ci95"] is None
    with pytest.raises(ValueError, match="Nonfinite"):
        report.paired_statistics([np.nan], [1])


def evidence(report):
    rows = []
    # Observer A has two categories and many more query observations than B.
    # Neither the category count nor the fixation count may inflate A's weight.
    for user, category, own, queries in [
        ("a", "desktop", 1.0, 100),
        ("a", "web", 3.0, 100),
        ("b", "web", 6.0, 1),
    ]:
        for control, value in [("own", own), ("population", 0.0)]:
            rows.append(
                dict(
                    dataset="ueyes",
                    split="test",
                    observer=user,
                    category=category,
                    control=control,
                    query_sha256=user + category,
                    history_sha256="h",
                    fallback=None,
                    queries=queries,
                    metrics=dict.fromkeys(report.METRICS, value),
                )
            )
    return dict(protocol="test", bundle_sha256="bundle", rows=rows)


def test_control_summary_weights_people_equally_after_categories(report):
    result = report.summarize(evidence(report))
    row = result["comparisons"][0]
    assert row["observers"] == 2 and row["category_cohorts"] == 3
    assert row["metrics"]["NSS"]["left_mean"] == 4
    assert row["metrics"]["NSS"]["delta"] == 4


def test_control_summary_rejects_missing_left_cohort(report):
    data = evidence(report)
    data["rows"].pop(0)
    with pytest.raises(ValueError, match="Unpaired"):
        report.summarize(data)


def test_control_summary_rejects_unpaired_queries_and_duplicate_cohorts(report):
    data = evidence(report)
    data["rows"][1]["query_sha256"] = "different query set"
    with pytest.raises(ValueError, match="Unpaired"):
        report.summarize(data)
    data = evidence(report)
    data["rows"].append(copy.deepcopy(data["rows"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        report.summarize(data)


def test_matched_controls_reject_different_support_images_and_count_fallbacks(report):
    data = evidence(report)
    for row in data["rows"]:
        row["control"] = "own_matched" if row["control"] == "own" else "wrong"
    data["rows"][1]["history_sha256"] = "other images"
    with pytest.raises(ValueError, match="screen matched"):
        report.summarize(data)
    data["rows"][1]["history_sha256"] = "h"
    data["rows"][1]["fallback"] = "short history"
    assert report.summarize(data)["comparisons"][0]["fallback_cohorts"] == 1


def fiwi():
    records, images = [], {}
    for user in range(3):
        for screen in range(90):
            key = str(screen)
            images[key] = dict(id=key, source="fiwi", split_group=key, rgb_sha256=key)
            records.append(
                dict(
                    id=str(len(records)),
                    subject=f"fiwi:{user}",
                    image_id=key,
                    identity_verified=True,
                    xy=[[1.0, 2.0]],
                    split="external_validation",
                )
            )
    return SimpleNamespace(
        records=records, image=lambda r: images[r["image_id"]]
    ), images


def test_unseen_controls_use_identical_screens_and_label_independent_donors(report):
    module = importlib.import_module("benchmark_unseen")
    corpus, images = fiwi()
    jobs = module.cohort(corpus)
    supports = [
        [corpus.records[int(i)]["image_id"] for i in j["support"]] for j in jobs
    ]
    queries = [[corpus.records[int(i)]["image_id"] for i in j["queries"]] for j in jobs]
    assert supports[0] == supports[1] == supports[2] and len(supports[0]) == 20
    assert queries[0] == queries[1] == queries[2] and len(queries[0]) == 10
    assert not set(supports[0]) & set(queries[0])
    assert all(j["observer"] != j["donor"] for j in jobs)
    for row in corpus.records:
        row["xy"] = [[999.0, 999.0]]
    assert module.cohort(corpus) == jobs
    images[queries[0][0]]["rgb_sha256"] = images[supports[0][0]]["rgb_sha256"]
    with pytest.raises(ValueError, match="overlap"):
        module.cohort(corpus)


def test_unseen_controls_reject_training_exposure(report):
    module = importlib.import_module("benchmark_unseen")
    corpus, _ = fiwi()
    corpus.records[0]["split"] = "train"
    with pytest.raises(ValueError, match="outside shared-weight"):
        module.cohort(corpus)


def test_unseen_statistics_reproduce_and_every_planned_observer_is_present(report):
    module = importlib.import_module("benchmark_unseen")
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    data = report.read(root / "unseen-observers-evidence.json")
    assert module.summarize(data) == report.read(root / "unseen-observers.json")
    jobs = {j["observer"]: j for j in data["plan"]["jobs"]}
    assert {r["observer"] for r in data["observers"]} == set(jobs)
    for row in data["observers"]:
        assert row["signature"] == report.token(data["plan"])
        assert row["donor"] == jobs[row["observer"]]["donor"]
        assert row["queries"] == len(jobs[row["observer"]]["queries"])


def test_published_statistics_reproduce_from_exported_evidence(report):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    stored = report.read(root / "personalization-controls.json")
    assert (
        report.summarize(report.read(root / "personalization-evidence.json")) == stored
    )
