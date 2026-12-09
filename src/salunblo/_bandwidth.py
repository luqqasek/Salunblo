"""Bandwidth selection for the personal fixation prior."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.neighbors import KernelDensity

from ._progress import bar


UNIFORM_WEIGHT = 0.001


def fixation_bandwidth(stimuli, fixations, device=None):
    """Choose a Gaussian kernel width by scoring fixations on held-out images."""
    sizes = np.asarray(stimuli.sizes, dtype=float)
    long_side = sizes.max(axis=1)
    groups = fixations.n
    points = np.column_stack((fixations.x, fixations.y)) / long_side[groups, None]

    # In long-side units, a rectangular image occupies less than one unit of area.
    area = sizes.prod(axis=1) / long_side**2
    uniform_log_density = np.log(UNIFORM_WEIGHT / area)
    images = np.unique(groups)
    log_kde_weight = np.log1p(-UNIFORM_WEIGHT)

    def cpu_loss(log_width):
        model = KernelDensity(bandwidth=10**log_width)
        total = 0.0
        for image in images:
            held_out = groups == image
            model.fit(points[~held_out])
            log_kde = model.score_samples(points[held_out])
            total -= np.logaddexp(
                log_kde_weight + log_kde, uniform_log_density[image]
            ).sum()
        return total / len(points)

    loss = cpu_loss
    if str(device).startswith("cuda"):
        from ._kde import ImageLeaveOutKDE

        scorer = ImageLeaveOutKDE(points, groups, device, -np.log(area[groups]))

        def gpu_loss(log_width):
            return -scorer.score(log_width, np.log10(UNIFORM_WEIGHT))

        loss = gpu_loss

    with bar(desc="Selecting fixation bandwidth", unit="evaluation") as progress:

        def evaluate(log_width):
            progress.set_description(f"KDE bandwidth={10**log_width:.5f}")
            value = loss(log_width)
            progress.update()
            return value

        optimum = minimize_scalar(
            evaluate,
            method="bounded",
            bounds=np.log10([0.005, 0.3]),
            options={"xatol": 0.02},
        )
    return 10**optimum.x
