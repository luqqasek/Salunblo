"""Read-only training progress and approximate ETA; no optimizer callbacks."""

import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time


def training_epochs(recipe):
    lr = recipe["lr"]
    if lr < recipe["minimum_learning_rate"]:
        return 0
    for epoch in sorted(set(recipe["milestones"])):
        lr *= 0.1 ** recipe["milestones"].count(epoch)
        if lr < recipe["minimum_learning_rate"]:
            return epoch
    raise ValueError("Learning-rate schedule has no stopping epoch")


@contextmanager
def open_progress_log(path):
    """Allow the training writer to atomically replace an open log on Windows."""
    if os.name != "nt":
        with Path(path).open(newline="", encoding="utf-8") as stream:
            yield stream
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    # GENERIC_READ, FILE_SHARE_READ | WRITE | DELETE, OPEN_EXISTING.
    handle = create(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise
    try:
        stream = os.fdopen(descriptor, "r", newline="", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise
    with stream:
        yield stream


def logged_epoch(folder):
    try:
        with open_progress_log(Path(folder) / "adaptation/log.csv") as stream:
            return max((int(row["epoch"]) for row in csv.DictReader(stream)), default=0)
    except (OSError, ValueError, KeyError):
        # Upstream publishes logs atomically; tolerate a transient Windows file lock.
        return 0


def duration(seconds):
    if seconds is None:
        return "estimating after the first completed profile"
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s"


class RunProgress:
    def __init__(
        self,
        output,
        jobs,
        missing,
        support_images,
        epochs,
        save,
        interval=15,
        clock=time.monotonic,
    ):
        self.output, self.save, self.clock = Path(output), save, clock
        self.jobs, self.epochs, self.interval = jobs, epochs, interval
        self.started = clock()
        self.current = None
        self.stage, self.complete, self.error = "starting", False, None
        self.timings = []
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.thread = None
        self.last_emit = float("-inf")
        self.states = {}
        for job in jobs:
            folder = self.output / "profiles" / job["id"]
            remaining = len(missing[job["id"]])
            self.states[job["id"]] = dict(
                remaining=remaining,
                support=support_images[job["id"]],
                epoch=min(epochs, logged_epoch(folder)),
                fitted=(folder / "adaptation/final.pth").exists() or remaining == 0,
            )

    def work(self, key):
        state = self.states[key]
        if not state["remaining"]:
            return 0
        fitting = (
            0
            if state["fitted"]
            else state["support"] * (1 + 2 * (self.epochs - state["epoch"]))
        )
        return 1 + fitting + state["remaining"]

    def snapshot(self):
        with self.lock:
            active = next((j for j in self.jobs if j["id"] == self.current), None)
            if active and self.stage == "parameter fitting":
                state = self.states[self.current]
                state["epoch"] = max(
                    state["epoch"],
                    min(
                        self.epochs,
                        logged_epoch(self.output / "profiles" / self.current),
                    ),
                )
            total = sum(len(j["queries"]) for j in self.jobs)
            remaining = sum(s["remaining"] for s in self.states.values())
            done = sum(s["remaining"] == 0 for s in self.states.values())
            eta = None
            if self.timings and remaining:
                seconds = sum(t[0] for t in self.timings)
                units = sum(t[1] for t in self.timings)
                eta = seconds / units * sum(self.work(key) for key in self.states)
            if self.complete:
                eta = 0.0
            return dict(
                updated_at=datetime.now(timezone.utc).isoformat(),
                complete=self.complete,
                stage=self.stage,
                error=self.error,
                elapsed_seconds=self.clock() - self.started,
                profiles_total=len(self.jobs),
                profiles_done=done,
                profiles_remaining=len(self.jobs) - done,
                queries_total=total,
                queries_done=total - remaining,
                queries_remaining=remaining,
                query_percent=100 * (total - remaining) / total if total else 100.0,
                current_profile=self.current,
                owner=active["owner"] if active else None,
                dataset=active["dataset"] if active else None,
                category=active["category"] if active else None,
                epoch_completed=self.states[self.current]["epoch"] if active else None,
                epochs_total=self.epochs,
                eta_seconds=eta,
                eta_approximate=True,
                eta_scope="remaining fitting and query scoring; final report excluded",
                eta_profiles_measured=len(self.timings),
            )

    def emit(self, force=False):
        with self.lock:
            if not force and self.clock() - self.last_emit < self.interval:
                return
            value = self.snapshot()
            self.save(self.output / "status.json", value)
            epoch = (
                f" | epochs {value['epoch_completed']}/{self.epochs} completed"
                if self.stage == "parameter fitting"
                else ""
            )
            eta = (
                duration(value["eta_seconds"])
                if value["queries_remaining"] or self.complete
                else "final report pending"
            )
            print(
                f"[progress] {self.stage} | profiles {value['profiles_done']}/{len(self.jobs)} done"
                f" | queries {value['queries_done']}/{value['queries_total']} ({value['query_percent']:.1f}%)"
                f" | remaining {value['profiles_remaining']} profiles, {value['queries_remaining']} queries"
                f"{epoch} | elapsed {duration(value['elapsed_seconds'])} | ETA ~ {eta}",
                flush=True,
            )
            self.last_emit = self.clock()

    def begin(self, job):
        with self.lock:
            self.current = job["id"]
            self.profile_started, self.profile_units = (
                self.clock(),
                self.work(self.current),
            )
            self.set_stage("loading model")

    def set_stage(self, stage):
        with self.lock:
            self.stage = stage
            if stage == "query scoring" and self.current:
                self.states[self.current].update(fitted=True, epoch=self.epochs)
            self.emit(force=True)

    def scored(self):
        with self.lock:
            self.states[self.current]["remaining"] -= 1
            self.emit()

    def end_profile(self):
        with self.lock:
            self.timings.append(
                (self.clock() - self.profile_started, self.profile_units)
            )
            self.current = None
            self.emit(force=True)

    def finish(self):
        with self.lock:
            self.complete, self.stage, self.current = True, "complete", None
            self.emit(force=True)

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.emit()

    def __enter__(self):
        self.emit(force=True)
        self.thread = threading.Thread(
            target=self._heartbeat, name="benchmark-progress", daemon=True
        )
        self.thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        self.thread.join()
        if error is not None:
            self.stage, self.error = "failed", str(error)
            self.emit(force=True)
