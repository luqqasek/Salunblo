"""Progress scoped to one profile call; prediction remains silent."""

from contextlib import contextmanager
from contextvars import ContextVar
from tqdm.auto import tqdm

_enabled = ContextVar("salunblo_progress", default=False)
_reporter = ContextVar("salunblo_progress_reporter", default=None)


@contextmanager
def report_progress(callback):
    """Route throttled progress snapshots to the parent process, without terminal I/O."""
    token = _reporter.set(callback)
    try:
        with progress_scope(True):
            yield
    finally:
        _reporter.reset(token)


class ReportedBar(tqdm):
    def display(self, msg=None, pos=None):
        callback = _reporter.get()
        if callback is not None:
            callback(dict(desc=self.desc, n=self.n, total=self.total, unit=self.unit))

    def close(self):
        if not self.disable:
            self.display()
        super().close()


@contextmanager
def progress_scope(enabled):
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


def bar(iterable=None, **kwargs):
    factory = ReportedBar if _reporter.get() is not None else tqdm
    kwargs.setdefault("mininterval", 1.0)
    return factory(
        iterable, disable=not _enabled.get(), dynamic_ncols=True, leave=False, **kwargs
    )
