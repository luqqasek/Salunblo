import numpy as np
from PIL import Image
import torch
from salunblo._provider import Provider


def test_official_kde_fits_on_native_windows_without_model_weights():
    from salunblo._progress import report_progress

    p = Provider.__new__(Provider)
    p.images = {
        str(i): Image.new("RGB", (64, 48), color=(i * 60, 10, 20)) for i in range(3)
    }
    p.points = {
        str(i): np.array([[0.2 + i * 0.1, 0.3], [0.4 + i * 0.1, 0.5], [0.7, 0.8]])
        for i in range(3)
    }
    loo, priors = p._priors(list(p.images))
    events = []
    with report_progress(events.append):
        reported_loo, reported_priors = p._priors(list(p.images))
    for expected, actual in zip(loo, reported_loo):
        np.testing.assert_array_equal(expected, actual)
    for key in priors:
        np.testing.assert_array_equal(priors[key], reported_priors[key])
    assert any(e["desc"].startswith("KDE bandwidth=") and e["n"] > 0 for e in events)
    assert any(
        e["desc"] == "Leave-one-image-out KDE maps (CPU)" and e["n"] == 3
        for e in events
    )
    assert len(loo) == 3
    for array in [*loo, *priors.values()]:
        assert np.isfinite(array).all() and (array > 0).all()
        assert abs(array.sum() - 1) < 1e-4


def test_native_population_crop_removes_padding_and_preserves_gradients():
    from salunblo.training.engine import native_logits

    canvas = torch.zeros(1, 192, 192, requires_grad=True)
    box = torch.tensor([[0, 96, 384, 192]])
    z = native_logits(canvas, box)
    assert z.shape == (1, 96, 96)
    z.mean().backward()
    assert canvas.grad[:, :40].abs().sum() == 0
    assert canvas.grad[:, 70:120].abs().sum() > 0
