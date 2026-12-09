"""Dataset/split reductions without category or observer macro weighting."""

from collections import defaultdict
import math


def weighted_metrics(rows, names):
    """Cohort image means reduce exactly with image counts; NLL uses fixation counts.

    Each image-observer pair remains a separate evaluation unit; observer maps
    and fixation targets are not pooled.
    """
    metrics, counts = {}, {}
    for name in names:
        weight = "fixations" if name == "NLL_nats_per_fixation" else "images"
        valid = [
            (r["metrics"].get(name), r[weight])
            for r in rows
            if r["metrics"].get(name) is not None and math.isfinite(r["metrics"][name])
        ]
        total = sum(n for _, n in valid)
        metrics[name] = sum(value * n for value, n in valid) / total if total else None
        counts[name] = total
    return metrics, counts


def pair_summary(rows, names, controls=False):
    groups = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["split"]) + ((row["control"],) if controls else ())
        groups[key].append(row)
    output = []
    for key, group in sorted(groups.items()):
        metrics, counts = weighted_metrics(group, names)
        result = dict(
            dataset=key[0],
            split=key[1],
            metrics=metrics,
            evaluated_image_observer_units=sum(r["images"] for r in group),
            fixations=sum(r["fixations"] for r in group),
            valid_units=counts,
            users=len({r["subject"] for r in group}),
            aggregation="dataset/split mean over evaluated image-observer units; NLL over fixations",
            protocol="personalized_pairs",
        )
        if controls:
            result["control"] = key[2]
        output.append(result)
    return output


def image_cohorts(manifest):
    """Pool only previously evaluated observations, never support/history rows."""
    groups = defaultdict(list)
    for identifier, row in manifest["observations"].items():
        groups[(row["dataset"], row["split"], row["image_id"])].append(identifier)
    from .io import token

    return [
        dict(
            id="image-" + token(key)[:24],
            dataset=key[0],
            split=key[1],
            image_id=key[2],
            subject=None,
            category=None,
            observations=ids,
        )
        for key, ids in sorted(groups.items())
    ]


def image_summary(rows):
    """One score per unique image, equally weighted within each dataset/split."""
    result = pair_summary(rows, ("AUC", "NSS", "CC"))
    for row in result:
        row["images"] = row.pop("evaluated_image_observer_units")
        row.pop("users")
        row["aggregation"] = (
            "equal unique images within dataset/split; evaluated fixations pooled per image"
        )
        row["protocol"] = "pooled_images"
    return result
