"""Progress must preserve fitted values and restore state after failures."""

from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from salunblo import Salunblo
from salunblo._composition import Composition
from salunblo._progress import progress_scope, _enabled


def test_worker_progress_reports_counts_without_writing_terminal():
    from salunblo._progress import bar, report_progress

    events = []
    output = StringIO()
    with redirect_stderr(output), report_progress(events.append):
        with progress_scope(True):
            for _ in bar(range(3), desc="ueyes: calibration", unit="batch"):
                pass
    assert output.getvalue() == ""
    assert events[0] == dict(desc="ueyes: calibration", n=0, total=3, unit="batch")
    assert events[-1] == dict(desc="ueyes: calibration", n=3, total=3, unit="batch")
    assert not _enabled.get()


def test_worker_progress_restores_reporter_after_failure():
    from salunblo._progress import bar, report_progress, _reporter

    events = []
    with pytest.raises(RuntimeError, match="KDE failed"):
        with report_progress(events.append):
            with bar(desc="KDE bandwidth search", unit="evaluation") as progress:
                progress.update()
                raise RuntimeError("KDE failed")
    assert events[-1]["n"] == 1
    assert events[-1]["total"] is None
    assert _reporter.get() is None
    assert not _enabled.get()


@pytest.mark.parametrize("kind", ["geometry", "deep", "detail"])
def test_real_cv_fit_is_identical_with_progress(kind):
    core = object.__new__(Composition)
    core.device = torch.device("cpu")
    generator = torch.Generator().manual_seed(4)
    a = torch.randn(4, 8, 8, generator=generator)
    z = torch.randn(4, 8, 8, generator=generator).log_softmax(-1)
    x = torch.randn(4, 64, 8, 8, generator=generator)
    t = torch.rand(4, 8, 8, generator=generator)
    t /= t.sum((1, 2), keepdim=True)
    core.tensors = lambda ids: (a[ids], z[ids], x[ids], t[ids])
    core.prior = lambda ids, queries=None: torch.zeros(8, 8)
    center = torch.zeros(9)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        outputs = []
        for enabled in (False, True):
            output = StringIO()
            with redirect_stderr(output), progress_scope(enabled):
                outputs.append(core.fit_cv(list(range(4)), kind, center))
            if enabled:
                assert f"Fitting {kind}" in output.getvalue()
                assert "iteration" in output.getvalue()
            else:
                assert output.getvalue() == ""
        assert torch.equal(outputs[0][0], outputs[1][0])
        assert outputs[0][1] == outputs[1][1]
    finally:
        torch.set_num_threads(threads)
    assert not _enabled.get()


@pytest.mark.parametrize("enabled", [True, False])
def test_profile_progress_and_cleanup_after_feature_failure(enabled):
    model = Salunblo()
    cleared = []

    def fail(key):
        assert _enabled.get() is enabled
        raise RuntimeError("feature failure")

    model._load = lambda: None
    model._provider = SimpleNamespace(
        clear=lambda: cleared.append(True), add=lambda *args: None, asset=fail
    )
    model._composition = SimpleNamespace(centers={"pooled": []})
    images = [Image.new("RGB", (8, 8), (i, 0, 0)) for i in range(8)]
    output = StringIO()
    with redirect_stderr(output), pytest.raises(RuntimeError, match="feature failure"):
        model.create_profile(images, [[[1, 1]]] * 8, progress=enabled)
    assert len(cleared) == 2
    assert not _enabled.get()
    assert ("Extracting image features" in output.getvalue()) is enabled


def test_dino_optional_acceleration_is_not_a_warning():
    # Fresh imports exercise all three optional-xFormers probes.
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    from salunblo._vendor.dinov2.layers import attention, block, swiglu_ffn
    warnings.warn("unrelated warning", UserWarning)
assert not any("xFormers" in str(w.message) for w in caught)
assert any("unrelated warning" in str(w.message) for w in caught)
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
