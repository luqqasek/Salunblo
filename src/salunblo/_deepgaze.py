"""Load a checksum-pinned author archive into a private import namespace."""

from importlib import import_module
from pathlib import Path
import sys
from threading import RLock
from types import ModuleType
from zipfile import ZipFile

from ._weights import fetch_verified

COMMIT = "c7db17e2d1d7ea6468ffdee2cfaddf141095dcff"
DIGEST = "164854f2170cc5bcd4349e0dba514d70cdd136e469829120c47deeb62031e1ff"
PREFIX = f"DeepGaze-{COMMIT}/deepgaze_pytorch"
PACKAGE = "_salunblo_msdb_" + COMMIT
_LOCK = RLock()


def archive_path(cache_dir=None, offline=False):
    return fetch_verified(
        f"https://codeload.github.com/matthias-k/DeepGaze/zip/{COMMIT}",
        DIGEST,
        "source.zip",
        cache_dir,
        offline,
    )


def _package(archive):
    # Skip upstream's top-level imports of unrelated models. Submodules and
    # their relative imports are read by Python's zip importer.
    with _LOCK:
        if PACKAGE not in sys.modules:
            package = ModuleType(PACKAGE)
            package.__path__ = [str(Path(archive).resolve()) + "/" + PREFIX]
            sys.modules[PACKAGE] = package
            adapter = ModuleType(PACKAGE + ".features.clip_resnet")
            adapter.CLIPResNet50x64 = None  # supplied per model below
            sys.modules[adapter.__name__] = adapter
    return PACKAGE


def build(archive, clip, dino):
    from torch import nn
    from torch.nn import functional

    package = _package(archive)
    normalizers = import_module(package + ".features.normalizer")

    class Resize:
        def __getattr__(self, name):
            return getattr(functional, name)

        def interpolate(self, input, size=None, **options):
            # The CLIP trunk requires at least 32 pixels at each input scale.
            if options.get("mode") == "bicubic":
                size = [max(32, dimension) for dimension in size]
            return functional.interpolate(input, size=size, **options)

    # Instance-local globals allow sharing the two already-loaded backbones
    # without patching torch, torch.hub, or another running model.
    namespace = {"__package__": package, "__name__": package + ".deepgazemsdb"}
    with ZipFile(archive) as source:
        filename = PREFIX + "/deepgazemsdb.py"
        exec(compile(source.read(filename), filename, "exec"), namespace)
    namespace.update(
        CLIPResNet50x64=lambda: nn.Sequential(normalizers.CLIP_Normalizer(), clip),
        DINOv2_ViTB14=lambda: nn.Sequential(normalizers.Normalizer(), dino),
        F=Resize(),
    )
    return namespace["DeepGazeMSDB"](pretrained=False)
