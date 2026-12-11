"""The release six-metric estimator, without external-model runner dependencies."""

from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

METRICS = ("AUC", "sAUC", "NSS", "CC", "KLD", "NLL")


PROTOCOL = dict(
    version=1,
    metrics=METRICS,
    point_mean=["AUC", "sAUC", "NSS", "NLL"],
    pair_mean=["CC", "KLD"],
    auc="pysaliency full-pixel negatives, half credit for ties",
    sauc="same dataset/split evaluated fixations on all OTHER image contents; rescale coordinates; no model-dependent center-bias correction",
    cc_kld="empirical Gaussian sigma=23.99 reflect; probability predictions Gaussian sigma=24 constant; classical maps unchanged",
    kld="KL(empirical || prediction), natural log, MIT regularizers 2.2204e-16",
    nll="nats per fixation; native log-density normalized; classical nonnegative scores normalized with fixed 1e-12 uniform mixture",
    exclusions="support excluded per person-image, identically for all seven models",
    websaliency_exception="Existing prepared records pool observers per image (no verified identities); retain these exact records for all models; Salunblo uses its saved dataset profile, not a claimed individual profile",
    splits={
        "ueyes": "test",
        "mobile_ui": "test",
        "websaliency": "test",
        "fiwi": "external_validation",
        "adserp": "external_validation",
    },
)


def probability(array, probabilistic):
    a = np.asarray(array, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Invalid prediction")
    if probabilistic:
        logp = a - logsumexp(a)
        return np.exp(logp), logp
    if a.min() < 0 or a.sum() <= 0:
        raise ValueError("Classical map must have nonnegative, nonzero scores for NLL")
    p = a / a.sum()
    p = (1 - 1e-12) * p + 1e-12 / a.size
    return p, np.log(p)


def score_pair(array, xy, negatives, probabilistic):
    from pysaliency.saliency_map_models import general_rocs_per_positive, NSS, CC

    density, logp = probability(array, probabilistic)
    score = density if probabilistic else np.asarray(array, dtype=np.float64)
    points = np.asarray(xy, dtype=float)
    h, w = score.shape
    if (
        not len(points)
        or not np.isfinite(points).all()
        or (points < 0).any()
        or (points[:, 0] >= w).any()
        or (points[:, 1] >= h).any()
    ):
        raise ValueError("Invalid native fixations")
    x, y = points.astype(int).T
    nx, ny = negatives
    if not len(nx):
        raise ValueError("No other test image available for sAUC")
    auc = general_rocs_per_positive(score[y, x], score.ravel())
    sauc = general_rocs_per_positive(score[y, x], score[ny, nx])
    nss = NSS(score, x, y)
    empirical = np.zeros(score.shape, dtype=np.float64)
    np.add.at(empirical, (y, x), 1.0)
    empirical = gaussian_filter(empirical, 23.99, mode="reflect")
    predicted = (
        gaussian_filter(density, 24.0, mode="constant") if probabilistic else score
    )
    cc = float(CC(predicted, empirical))
    p = predicted / predicted.sum()
    q = empirical / empirical.sum()
    epsilon = 2.2204e-16
    kld = float(np.sum(q * np.log(epsilon + q / (p + epsilon))))
    result = dict(
        AUC=float(auc.sum()),
        sAUC=float(sauc.sum()),
        NSS=float(nss.sum()),
        NLL=float(-logp[y, x].sum()),
        CC=cc,
        KLD=kld,
    )
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Undefined metric; no silent exclusions")
    return dict(sums=result, fixations=len(points), pairs=1)


def negative_coordinates(cohort, image_id):
    target = cohort["images"][image_id]
    xs = []
    ys = []
    # Same fixed negatives for all models and users of the target image.
    for row in cohort["observations"].values():
        im = cohort["images"][row["image_id"]]
        if (
            row["dataset"] != target["source"]
            or im["rgb_sha256"] == target["rgb_sha256"]
        ):
            continue
        points = np.asarray(row["xy"], dtype=float)
        xs.extend((points[:, 0] * target["width"] / im["width"]).astype(int))
        ys.extend((points[:, 1] * target["height"] / im["height"]).astype(int))
    return np.asarray(xs, dtype=int), np.asarray(ys, dtype=int)


def reduce_results(results):
    groups = defaultdict(list)
    for result in results:
        groups[result["dataset"]].extend(result["rows"])
    return {
        dataset: {
            metric: sum(r["sums"][metric] for r in rows)
            / sum(
                r["fixations"] if metric in PROTOCOL["point_mean"] else r["pairs"]
                for r in rows
            )
            for metric in METRICS
        }
        for dataset, rows in groups.items()
    }
