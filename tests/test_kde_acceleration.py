import numpy as np
import pytest
import torch
from sklearn.neighbors import KernelDensity
from salunblo._kde import ImageLeaveOutKDE


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("bandwidth", [0.005, 0.02389, 0.3])
def test_kde_matches_image_leave_out_with_unequal_groups(device, bandwidth):
    rng = np.random.default_rng(7)
    xy = rng.random((39, 2))
    xy[1] = xy[0]  # Duplicate fixations must retain their original weight.
    ids = np.repeat([0, 4, 8], [3, 11, 25])
    uniform = np.log(np.linspace(1, 3, len(xy)))
    score = 0
    for image in np.unique(ids):
        mask = ids == image
        ll = KernelDensity(bandwidth=bandwidth).fit(xy[~mask]).score_samples(xy[mask])
        score += np.logaddexp(np.log(0.999) + ll, np.log(0.001) + uniform[mask]).sum()
    expected = score / len(xy) / np.log(2)
    actual = ImageLeaveOutKDE(
        xy, ids, device, uniform, query_batch=7, reference_batch=9
    ).score(np.log10(bandwidth), -3)
    assert actual == pytest.approx(expected, abs=2e-6)


def test_kde_rejects_single_image():
    with pytest.raises(ValueError, match="at least two images"):
        ImageLeaveOutKDE(np.zeros((3, 2)), [0, 0, 0], "cpu", np.zeros(3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_full_prior_fit_gpu_matches_original_cpu():
    from PIL import Image
    from salunblo._provider import Provider
    from salunblo._progress import report_progress

    p = Provider.__new__(Provider)
    p.images = {str(i): Image.new("RGB", (64 + i * 8, 48)) for i in range(4)}
    rng = np.random.default_rng(17)
    p.points = {str(i): rng.uniform(0.05, 0.95, (5 + i * 3, 2)) for i in range(4)}
    p.device = "cpu"
    expected = p._priors(list(p.images))
    p.device = "cuda:0"
    events = []
    with report_progress(events.append):
        actual = p._priors(list(p.images))
    for a, b in zip(expected[0], actual[0]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8)
    for key in expected[1]:
        np.testing.assert_allclose(
            expected[1][key], actual[1][key], rtol=1e-5, atol=1e-8
        )
    assert any(
        e["unit"] == "block" and e["n"] == e["total"] and e["n"] > 0 for e in events
    )
