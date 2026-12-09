"""Download source releases; default is an inventory, --download performs I/O.

Run from any directory with the Salunblo training environment. Existing files
are checksum verified. UEyes uses HTTP ZIP ranges to avoid downloading overlays.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import requests
from salunblo.training.io import digest, read, save

ROOT = Path(__file__).resolve().parent
WEB = {
    "train.json": (
        "1bpkjc_UyWBfTRQ7CB9746gAymY11Lm82",
        "57d0835949189dff55f3f51b9ec647cbb4219b35d448673b9a6ea562b7ff174d",
    ),
    "test.json": (
        "1AwRKOI48sspqxnuChE8nGKRa7rGSXlzu",
        "8f174390e96ac727b516c8bf0c4797de01e91e87b1745e1b480211d9673ae719",
    ),
    "readme.txt": (
        "1n3DboThClE-6-KhcoAB_s8hyn9YVnitx",
        "780496fecab05ba8f3abaad8932a11ff2e8e2ef2564b8e3d404f811a9e7f019e",
    ),
    "fixation_maps.zip": (
        "1cQM_1Dmjd7oJeYqZ7EnPfbtC9YJbiKfd",
        "8f503dd6c0f0f43e1531f5dc65b0681b2da9824d34ac108f190c8a0e998fffdf",
    ),
    "stimuli.zip": ("1pb4Vrvj1HmG9gbnGNK6yTwVNEY9hHE9-", None),
}
FIWI = "https://www.dropbox.com/scl/fi/8o4lstiw8q63fcxwnmuq0/webpage_dataset.zip?rlkey=aavje7f7f0hb16o10tm7vvo6m&dl=1"


def checksum(path, expected):
    if not expected:
        return True
    algorithm, value = (
        expected.split(":", 1) if ":" in expected else ("sha256", expected)
    )
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest() == value


def download(url, path, expected=None, drive_id=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(path.suffix + ".source.json")
    if path.exists() and (expected or meta.exists()):
        previous = read(meta) if meta.exists() else {}
        if checksum(path, expected) and (
            not previous or digest(path) == previous["sha256"]
        ):
            return
        raise ValueError("Existing download changed: " + str(path))
    part = path.with_suffix(path.suffix + ".part")
    if drive_id:
        import gdown

        if not gdown.download(id=drive_id, output=str(part), quiet=False):
            raise RuntimeError("Google Drive download failed: " + drive_id)
    else:
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            length = int(response.headers.get("Content-Length", 0))
            if length and length + 1024**3 > shutil.disk_usage(path.parent).free:
                raise OSError("Insufficient space for download: " + str(path))
            from tqdm import tqdm

            with (
                part.open("wb") as f,
                tqdm(
                    total=length or None, unit="B", unit_scale=True, desc=path.name
                ) as bar,
            ):
                for block in response.iter_content(1024**2):
                    f.write(block)
                    bar.update(len(block))
    if not checksum(part, expected):
        raise ValueError("Source checksum mismatch: " + str(path))
    part.replace(path)
    save(meta, dict(url=url, sha256=digest(path), expected=expected))


def safe_path(root, name):
    if "\\" in name or ":" in name:
        raise ValueError("Unsafe archive member: " + name)
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("Unsafe archive member: " + name)
    return target


def extract(archive, root, select=lambda name: True):
    from tqdm import tqdm

    for info in tqdm(archive.infolist(), desc="Extracting source files"):
        if info.is_dir() or not select(info.filename) or "__MACOSX" in info.filename:
            continue
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError("Archive symlink rejected")
        target = safe_path(root, info.filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            import zlib

            crc = 0
            with target.open("rb") as stream:
                for b in iter(lambda: stream.read(1024**2), b""):
                    crc = zlib.crc32(b, crc)
            if target.stat().st_size == info.file_size and crc == info.CRC:
                continue
            raise ValueError("Existing extracted source changed: " + str(target))
        if info.file_size + 1024**3 > shutil.disk_usage(root).free:
            raise OSError("Insufficient space to extract " + info.filename)
        tmp = target.with_suffix(target.suffix + ".part")
        with archive.open(info) as source, tmp.open("wb") as dest:
            shutil.copyfileobj(source, dest, 1024**2)
        tmp.replace(target)


def zenodo(record):
    response = requests.get(f"https://zenodo.org/api/records/{record}", timeout=90)
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "raw")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["ueyes", "mobile_ui", "websaliency", "fiwi", "adserp"],
        default=["ueyes", "mobile_ui", "websaliency", "fiwi", "adserp"],
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not args.download:
        print(
            json.dumps(
                dict(
                    destination=str(args.root),
                    datasets=args.datasets,
                    note="Pass --download to fetch. UEyes uses selective remote ZIP extraction.",
                ),
                indent=2,
            )
        )
        return
    for source in args.datasets:
        folder = args.root / source
        folder.mkdir(parents=True, exist_ok=True)
        if source == "ueyes":
            from remotezip import RemoteZip

            metadata = zenodo(8010312)
            save(folder / "source_metadata.json", metadata)
            files = [f for f in metadata["files"] if f["key"].lower().endswith(".zip")]
            if len(files) != 1:
                raise ValueError("Unexpected UEyes archive inventory")
            with RemoteZip(files[0]["links"]["self"]) as archive:
                extract(
                    archive,
                    folder,
                    lambda n: "/images/" in n
                    or "/eyetracker_logs/" in n
                    or n.endswith(("image_types.csv", "info.csv", "README.md")),
                )
        elif source == "websaliency":
            for name, (identity, sha) in WEB.items():
                path = folder / name
                download(
                    f"https://drive.google.com/file/d/{identity}/view",
                    path,
                    sha,
                    identity,
                )
                if path.suffix == ".zip":
                    with zipfile.ZipFile(path) as archive:
                        extract(archive, folder / path.stem)
        elif source == "adserp":
            metadata = zenodo(15236546)
            save(folder / "source_metadata.json", metadata)
            wanted = {
                "fixation-data.zip",
                "full-page-screenshots.zip",
                "trial-metadata.zip",
            }
            files = [f for f in metadata["files"] if f["key"] in wanted]
            if len(files) != 3:
                raise ValueError("Unexpected AdSERP inventory")
            for f in files:
                path = folder / f["key"]
                download(f["links"]["self"], path, f["checksum"])
                with zipfile.ZipFile(path) as archive:
                    extract(archive, folder)
        else:
            if source == "mobile_ui":
                url = "https://userinterfaces.aalto.fi/mobile-saliency/resources/mobile-ui-saliency.zip"
                sha = "d9a3e52478ad37e2c14f6c851ca4fa3426d2bacc87036976d185b068d72ad9f6"
            else:
                url, sha = (
                    FIWI,
                    "e2931b93eaa6858a6fbbe5383e6e86ed2169097f628d793b2ccb39570a7f6bc2",
                )
            path = folder / "release.zip"
            download(url, path, sha)
            with zipfile.ZipFile(path) as archive:
                extract(archive, folder)


if __name__ == "__main__":
    main()
