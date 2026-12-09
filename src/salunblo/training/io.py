"""Small, atomic artifacts and reproducible identifiers."""

import hashlib
import json
import os
from pathlib import Path
import uuid
from importlib.metadata import version


def filesystem_path(path):
    """Use Windows extended paths for I/O without changing artifact identifiers."""
    path = Path(path)
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def token(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def implementation_fingerprint(root=None):
    """Hash installed Python sources, including dirty edits and vendored code."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return token(
        {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*.py"))}
    )


def numerical_environment():
    """Dependency versions that can change features, fitting or metric results."""
    return {
        name: version(name)
        for name in (
            "torch",
            "torchvision",
            "numpy",
            "scipy",
            "scikit-learn",
            "pysaliency",
            "Pillow",
            "opencv-python-headless",
            "einops",
        )
    }


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for value in values:
            f.write(json.dumps(value, allow_nan=False) + "\n")
    tmp.replace(path)
