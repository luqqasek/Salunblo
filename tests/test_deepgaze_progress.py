"""Resume-aware counters and work-weighted ETA without running a model."""

from pathlib import Path
import sys
import threading
import os

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from deepgaze_progress import RunProgress, training_epochs  # noqa: E402


@pytest.mark.skipif(os.name != "nt", reason="Windows file-sharing regression")
def test_progress_reader_allows_upstream_atomic_log_replacement(tmp_path, monkeypatch):
    import deepgaze_progress as progress_module
    from boltons.fileutils import atomic_save

    folder = tmp_path / "adaptation"
    folder.mkdir()
    path = folder / "log.csv"
    path.write_text("epoch,loss\n0,0\n", encoding="utf-8")
    reader = progress_module.csv.DictReader

    def replace_while_reading(stream):
        # Reproduce the training writer exactly while the heartbeat holds its reader.
        with atomic_save(str(path), overwrite=True) as target:
            target.write(b"epoch,loss\n0,0\n1,0\n")
        return reader(stream)

    monkeypatch.setattr(progress_module.csv, "DictReader", replace_while_reading)
    progress_module.logged_epoch(tmp_path)
    assert "1,0" in path.read_text(), (
        "Heartbeat reader prevented publishing the training log"
    )


def make_progress(tmp_path, missing=None, interval=15, clock=None):
    jobs = [
        dict(id="a", owner="alice", dataset="fiwi", category="*", queries=["0", "1"]),
        dict(id="b", owner="bob", dataset="fiwi", category="*", queries=["2"]),
    ]
    saved = []
    options = dict(interval=interval)
    if clock is not None:
        options["clock"] = clock
    progress = RunProgress(
        tmp_path,
        jobs,
        missing or {"a": ["0", "1"], "b": ["2"]},
        {"a": 10, "b": 20},
        24,
        lambda path, value: saved.append(value),
        **options,
    )
    return progress, jobs, saved


def test_stopping_epoch_matches_learning_rate_recipe():
    recipe = dict(
        lr=0.01, milestones=[6, 20, 24, 25, 27], minimum_learning_rate=0.00005
    )
    assert training_epochs(recipe) == 24
    assert (
        training_epochs(dict(recipe, milestones=[1], minimum_learning_rate=0.005)) == 1
    )
    with pytest.raises(ValueError):
        training_epochs(dict(recipe, milestones=[]))


def test_eta_accounts_for_different_history_lengths(tmp_path):
    now = [0.0]
    progress, jobs, _ = make_progress(tmp_path, clock=lambda: now[0])
    assert progress.snapshot()["eta_seconds"] is None
    progress.begin(jobs[0])
    now[0] = 100
    progress.set_stage("query scoring")
    progress.scored()
    progress.scored()
    progress.end_profile()
    value = progress.snapshot()
    assert (
        value["profiles_done"],
        value["queries_done"],
        value["queries_remaining"],
    ) == (1, 2, 1)
    # 10-image calibration + 2 queries took 100s; remaining history has 20 images.
    assert value["eta_seconds"] == pytest.approx(
        100 * (1 + 20 * 49 + 1) / (1 + 10 * 49 + 2)
    )
    assert value["eta_profiles_measured"] == 1


def test_resume_counts_complete_queries_and_fitted_profiles(tmp_path):
    folder = tmp_path / "profiles/b/adaptation"
    folder.mkdir(parents=True)
    (folder / "final.pth").touch()
    progress, jobs, _ = make_progress(tmp_path, missing={"a": [], "b": ["2"]})
    value = progress.snapshot()
    assert value["profiles_done"] == 1 and value["queries_done"] == 2
    assert progress.work("a") == 0 and progress.work("b") == 2
    progress.begin(jobs[1])
    progress.set_stage("query scoring")
    progress.scored()
    progress.end_profile()
    progress.set_stage("writing comparison report")
    assert progress.snapshot()["eta_seconds"] is None
    assert not progress.snapshot()["complete"]
    progress.finish()
    value = progress.snapshot()
    assert value["complete"] and value["eta_seconds"] == 0
    assert value["queries_remaining"] == 0 and value["query_percent"] == 100


def test_epoch_updates_are_monotonic_and_reduce_remaining_work(tmp_path):
    folder = tmp_path / "profiles/a/adaptation"
    folder.mkdir(parents=True)
    log = folder / "log.csv"
    log.write_text("epoch,loss\n0,0\n6,1\n", encoding="utf-8")
    progress, jobs, _ = make_progress(tmp_path)
    progress.begin(jobs[0])
    progress.set_stage("parameter fitting")
    before = progress.work("a")
    log.write_text("epoch,loss\n0,0\n6,1\n7,1\n", encoding="utf-8")
    assert progress.snapshot()["epoch_completed"] == 7
    assert progress.work("a") == before - 20
    log.unlink()  # A transient unavailable log must not undo already observed progress.
    assert progress.snapshot()["epoch_completed"] == 7


def test_heartbeat_updates_status_without_epoch_or_query_callbacks(tmp_path):
    progress, _, _ = make_progress(tmp_path, interval=0.01)
    heartbeat = threading.Event()
    caller = threading.current_thread()

    def save(path, value):
        if threading.current_thread() is not caller:
            heartbeat.set()

    progress.save = save
    with progress:
        assert heartbeat.wait(timeout=2)
    assert not progress.thread.is_alive()


def test_failure_stops_monitor_and_records_error(tmp_path):
    progress, jobs, saved = make_progress(tmp_path)
    with pytest.raises(RuntimeError, match="example failure"):
        with progress:
            progress.begin(jobs[0])
            raise RuntimeError("example failure")
    assert saved[-1]["stage"] == "failed" and saved[-1]["error"] == "example failure"
    assert not saved[-1]["complete"] and not progress.thread.is_alive()
