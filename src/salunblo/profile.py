"""Versioned, pickle-free portable user profiles."""

import json
import os
import tempfile
from pathlib import Path
import numpy as np


def _validate_array(array):
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("Profile contains invalid numerical arrays")


def _validate_metadata(meta):
    if not isinstance(meta, dict) or meta.get("version") != 1:
        raise ValueError("Unsupported profile format version")
    if (
        not isinstance(meta.get("state"), dict)
        or not isinstance(meta.get("model_id"), str)
        or not isinstance(meta.get("image_hashes"), list)
        or not all(isinstance(item, str) for item in meta["image_hashes"])
    ):
        raise ValueError(
            "Invalid profile metadata: expected state, model_id and image_hashes"
        )


def _reject_constant(value):
    raise ValueError("Invalid profile metadata: nonfinite scalar " + value)


class UserProfile:
    """Calibrated state, containing no original images or fixation coordinates."""

    def __init__(self, state, model_id, image_hashes=()):
        self.state = state
        self.model_id = str(model_id)
        self.image_hashes = tuple(image_hashes)

    def save(self, path):
        arrays = {}

        def encode(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                _validate_array(value)
                key = "array_" + str(len(arrays))
                arrays[key] = value
                return {"__array__": key}
            if isinstance(value, dict):
                return {k: encode(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(v) for v in value]
            if isinstance(value, np.generic):
                return value.item()
            return value

        meta = dict(
            version=1,
            model_id=self.model_id,
            image_hashes=list(self.image_hashes),
            state=encode(self.state),
        )
        _validate_metadata(meta)
        arrays["metadata"] = np.array(json.dumps(meta, allow_nan=False))
        path = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            try:
                meta = json.loads(
                    str(archive["metadata"]), parse_constant=_reject_constant
                )
            except (KeyError, ValueError) as error:
                raise ValueError("Invalid profile metadata") from error
            _validate_metadata(meta)

            def decode(value):
                if isinstance(value, dict):
                    if set(value) == {"__array__"}:
                        if (
                            not isinstance(value["__array__"], str)
                            or value["__array__"] not in archive
                        ):
                            raise ValueError(
                                "Profile references a missing numerical array"
                            )
                        array = archive[value["__array__"]].copy()
                        _validate_array(array)
                        return array
                    return {k: decode(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [decode(v) for v in value]
                return value

            return cls(decode(meta["state"]), meta["model_id"], meta["image_hashes"])

    def to_device(self, device):
        import torch

        def move(value):
            if isinstance(value, np.ndarray):
                return torch.from_numpy(value).to(device)
            if isinstance(value, torch.Tensor):
                return value.to(device)
            if isinstance(value, dict):
                return {k: move(v) for k, v in value.items()}
            if isinstance(value, list):
                return [move(v) for v in value]
            return value

        return move(self.state)
