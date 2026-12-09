"""Inspect release artifacts and test the wheel outside the checkout."""

import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def check_contents(names):
    forbidden = {
        ".venv",
        ".venv-training",
        "training-runs",
        "raw",
        "prepared",
        "profiles",
        ".local-archive",
        "__pycache__",
        ".pytest_cache",
        "FiWi_Examples",
    }
    for name in names:
        path = Path(name)
        if "_vendor/deepgaze/" in name or name.endswith("_vendor/centerbias.py"):
            raise ValueError(f"Unexpected upstream code in release: {name}")
        assert not forbidden.intersection(path.parts), name
        assert path.suffix not in {
            ".pt",
            ".pth",
            ".safetensors",
            ".npy",
            ".npz",
            ".pyc",
        }, name
        assert path.name not in {".env", ".DS_Store"}, name
    assert any(name.endswith("CLIP-LICENSE.txt") for name in names)
    assert any(name.endswith("dinov2/LICENSE") for name in names)
    assert any(
        name.endswith("/LICENSE") and "_vendor/" not in name for name in names
    ), "Project license is missing from the distribution"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dist-dir", type=Path, help="Directory containing one wheel and sdist"
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Resolve dependencies in a fresh virtual environment (requires network).",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    distribution = (args.dist_dir or root / "dist").resolve()
    wheels = list(distribution.glob("*.whl"))
    sdists = list(distribution.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"Expected exactly one wheel and one sdist in {distribution}")
    with zipfile.ZipFile(wheels[0]) as archive:
        check_contents(archive.namelist())
    with tarfile.open(sdists[0]) as archive:
        check_contents(archive.getnames())
    with tempfile.TemporaryDirectory(prefix="salunblo-wheel-") as temporary:
        env = Path(temporary) / "env"
        if args.fresh:
            subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
            python = env / (
                "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            )
            install = [str(python), "-m", "pip", "install", str(wheels[0])]
        else:
            python = Path(sys.executable)
            install = [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--target",
                str(env),
                str(wheels[0]),
            ]
        subprocess.run(install, check=True, cwd=temporary)
        script = """
from pathlib import Path
import sys
sys.path.insert(0, ENV)
import salunblo
from salunblo._provider import Provider
from salunblo._weights import DEFAULT_MODEL_ID
assert DEFAULT_MODEL_ID == 'luqqasek/Salunblo'
from PIL import Image
import numpy as np
assert Path(salunblo.__file__).is_relative_to(Path(ENV))
assert salunblo.visible_mask(np.ones((10, 10)), 20).sum() == 20
assert salunblo.blur(Image.new('RGB', (10,10)), np.ones((10,10))).size == (10,10)
print('Installed wheel imports and image API OK:', salunblo.__file__)
""".replace("ENV", repr(str(env)))
        subprocess.run([str(python), "-I", "-c", script], check=True, cwd=temporary)
        subprocess.run([str(python), "-m", "pip", "check"], check=True, cwd=temporary)
    print("Wheel and sdist contents OK")


if __name__ == "__main__":
    main()
