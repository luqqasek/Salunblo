import numpy as np
from salunblo.training.metrics import retention


def history_benchmark():
    import runpy
    from pathlib import Path

    return runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tools/benchmark_history.py")
    )


def test_history_metrics_ties_and_information_gain():
    score = history_benchmark()["score"]
    uniform = score(np.zeros((2, 5)), [[0, 0], [4, 1]])
    assert uniform["AUC"] == 0.5
    assert uniform["NSS"] == 0
    assert abs(uniform["IG_uniform_bits"]) < 1e-12
    # Two equal maxima among four pixels: (2 lower + 2/2 ties) / 4.
    result = score(np.log([[0.1, 0.1], [0.4, 0.4]]), [[0, 1]])
    assert result["AUC"] == 0.75
    assert np.isclose(result["NSS"], 1.0)


def test_history_cohort_nested_fixed_queries_and_no_leakage():
    from types import SimpleNamespace

    choose = history_benchmark()["cohort"]
    images, records = {}, []
    for source in ("fiwi", "mobile_ui"):
        for user in range(2):
            for screen in range(90):
                image_id = f"{source}/{screen}"
                images[image_id] = dict(
                    id=image_id,
                    source=source,
                    split_group=image_id,
                    rgb_sha256=image_id,
                )
                split = (
                    "external_validation"
                    if source == "fiwi"
                    else "train"
                    if screen < 80
                    else "test"
                )
                records.append(
                    dict(
                        id=str(len(records)),
                        image_id=image_id,
                        subject=f"{source}:{user}",
                        identity_verified=True,
                        xy=[[0, 0]],
                        split=split,
                    )
                )
    corpus = SimpleNamespace(records=records, image=lambda r: images[r["image_id"]])
    jobs, excluded = choose(corpus, [7, 17])
    assert not excluded and len(jobs) == 56
    for user in {j["subject"] for j in jobs}:
        part = [j for j in jobs if j["subject"] == user]
        assert len({tuple(j["queries"]) for j in part}) == 1
        for seed in (7, 17):
            sequence = [j for j in part if j["seed"] == seed]
            full = sequence[-1]["support"]
            for j in sequence:
                assert j["support"] == full[: j["count"]]
                assert not set(j["support"]) & set(j["queries"])
    import pytest

    images["mobile_ui/89"]["rgb_sha256"] = images["mobile_ui/0"]["rgb_sha256"]
    with pytest.raises(ValueError, match="Support/query overlap"):
        choose(corpus, [7])


def test_history_summary_uses_paired_observers_not_query_counts():
    module = history_benchmark()
    completed = []
    for count in module["COUNTS"]:
        for user, value, queries in [("a", 1.0, 1), ("b", 3.0, 9)]:
            completed.append(
                dict(
                    dataset="mobile_ui",
                    subject=user,
                    count=count,
                    rows=[dict.fromkeys(module["METRICS"], value + count)] * queries,
                )
            )
    result = module["summarize"]({"jobs": completed}, completed)
    for row in result["summary"]:
        assert row["NSS"]["mean"] == 2 + row["count"]
        assert row["NSS"]["delta_vs_zero"] == row["count"]
        assert row["NSS"]["delta_ci95"] == [row["count"], row["count"]]


def test_abandoned_evaluation_queue_does_not_block_process_exit():
    import subprocess
    import sys

    code = """
import multiprocessing as mp
from salunblo.training.evaluate import evaluation_queue
q=evaluation_queue(mp.get_context('spawn'))
for _ in range(100):q.put(b'x'*65536)
q.close()
print('EXIT READY',flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr
    assert "EXIT READY" in result.stdout


def test_evaluation_queue_still_delivers_jobs():
    import multiprocessing as mp
    from salunblo.training.evaluate import evaluation_queue

    q = evaluation_queue(mp.get_context("spawn"))
    try:
        for i in range(10):
            q.put({"id": i})
        assert [q.get(timeout=5) for _ in range(10)] == [{"id": i} for i in range(10)]
    finally:
        q.close()


def test_retention_reproduces_historical_protocol():
    a = np.arange(100, dtype=float).reshape(10, 10)
    r = retention(a, [[9, 9]])
    assert r["retention"][0] == 0 and r["retention"][1] == 1
    assert np.isclose(r["area_retention_auc"], 0.995)
    assert np.isclose(retention(a, [[0, 0]])["area_retention_auc"], 0.005)


def test_wrong_control_has_same_screens_and_excludes_target(tmp_path):
    from salunblo.training.engine import TrainingCorpus
    from salunblo.training.evaluate import jobs_for
    from salunblo.training.prepare import split_corpus, build_histories, audit_corpus
    from salunblo.training.io import save, write_rows, digest
    from test_training_protocol import corpus

    ims, rs = corpus()
    split_corpus(ims, rs)
    hs, _ = build_histories(ims, rs)
    audit = audit_corpus(ims, rs, hs)
    write_rows(tmp_path / "images.jsonl", ims)
    write_rows(tmp_path / "observations.jsonl", rs)
    save(tmp_path / "histories.json", hs)
    audit["files"] = {
        n: digest(tmp_path / n)
        for n in ("images.jsonl", "observations.jsonl", "histories.json")
    }
    save(tmp_path / "audit.json", audit)
    c = TrainingCorpus(tmp_path, tmp_path / "work")
    jobs = jobs_for(c)
    for j in jobs:
        if j["control"] != "wrong":
            continue
        own = next(
            o
            for o in jobs
            if o["owner"] == j["owner"]
            and o["category"] == j["category"]
            and o["control"] == "own_matched"
        )
        assert [rs[int(i)]["image_id"] for i in own["full"]] == [
            rs[int(i)]["image_id"] for i in j["full"]
        ]
        assert all(rs[int(i)]["subject"] != j["owner"] for i in j["full"])
        assert own["queries"] == j["queries"]
