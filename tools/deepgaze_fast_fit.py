"""Lossless frozen-feature reuse and head-only checkpoints for pinned MSDB."""

import hashlib
from types import MethodType


class FeatureCache:
    """Per-model RAM cache of native CLIP/DINO outputs, before any learned mixing.

    Stable admission avoids thrashing when a history is larger than the budget.
    Excess images/scales are computed normally. No quantization or disk cache.
    """

    def __init__(self, features, max_bytes):
        if any(p.requires_grad for p in features.backbone.parameters()):
            raise ValueError("Feature caching requires a frozen backbone")
        if max_bytes < 0:
            raise ValueError("Negative cache budget")
        self.max_bytes, self.bytes = int(max_bytes), 0
        self.entries = {}
        self.hits = self.misses = self.bypasses = 0
        self.active = None
        self.index = 0
        self.enabled = True
        original_features = features.forward
        original_backbone = features.backbone.forward
        cache = self

        def feature_forward(module, x, dataset_index, pixel_per_dva):
            if not cache.enabled or not cache.max_bytes:
                return original_features(x, dataset_index, pixel_per_dva)
            if x.requires_grad or module.backbone.training:
                raise ValueError(
                    "Cached backbone must be in eval mode with image gradients disabled"
                )
            array = x.detach().contiguous().cpu().numpy()
            fingerprint = hashlib.sha256(array.tobytes()).hexdigest()
            cache.active = (
                fingerprint,
                tuple(x.shape),
                str(x.dtype),
                tuple(float(v) for v in pixel_per_dva),
            )
            cache.index = 0
            try:
                return original_features(x, dataset_index, pixel_per_dva)
            finally:
                cache.active = None

        def backbone_forward(module, x):
            if cache.active is None:
                return original_backbone(x)
            key = (cache.active, cache.index, tuple(x.shape), str(x.dtype))
            cache.index += 1
            if key in cache.entries:
                cache.hits += 1
                return [value.to(device=x.device) for value in cache.entries[key]]
            cache.misses += 1
            values = original_backbone(x)
            size = sum(value.numel() * value.element_size() for value in values)
            if cache.bytes + size <= cache.max_bytes:
                cache.entries[key] = [
                    value.detach().to(device="cpu", copy=True) for value in values
                ]
                cache.bytes += size
            else:
                cache.bypasses += 1
            return values

        features.forward = MethodType(feature_forward, features)
        features.backbone.forward = MethodType(backbone_forward, features.backbone)

    def clear(self):
        self.enabled = False
        self.entries.clear()
        self.bytes = 0

    def stats(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            bypasses=self.bypasses,
            bytes=self.bytes,
            max_bytes=self.max_bytes,
            entries=len(self.entries),
        )


def compact_wrapper(base):
    """Keep the upstream optimizer/scheduler/RNG persistence; omit frozen weights."""

    class CompactGeometry(base):
        def state_dict(self, *args, **kwargs):
            return self.model.head_state_dict()

        def load_state_dict(self, state, *args, **kwargs):
            # Old interrupted experiments contain the complete backbone too.
            if any(name.startswith("features.backbone.") for name in state):
                return self.model.load_state_dict(state, strict=True)
            result = self.model.load_state_dict(state, strict=False)
            if result.unexpected_keys or any(
                not name.startswith("features.backbone.")
                for name in result.missing_keys
            ):
                raise ValueError("Incomplete or incompatible adapted head checkpoint")
            return result

    return CompactGeometry


def enable_compact_checkpoints(adapt):
    namespace = adapt.__globals__
    wrapper = namespace["FixedGeometryMSDB"]
    if not getattr(wrapper, "_compact_checkpoint", False):
        replacement = compact_wrapper(wrapper)
        replacement._compact_checkpoint = True
        namespace["FixedGeometryMSDB"] = replacement
