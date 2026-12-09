"""Resumable downloads, published to the cache only after checksum validation."""

import hashlib
import re
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from filelock import FileLock


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _transfer(url, partial, filename):
    from huggingface_hub.utils import tqdm

    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        size = response.headers.get("Content-Length")
        expected = int(size) if size is not None else None
        if response.status == 206:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match:
                raise ValueError(f"Invalid download range: {filename}")
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or end < start
                or end >= total
                or (expected is not None and expected != end - start + 1)
            ):
                raise ValueError(f"Invalid download range: {filename}")
            expected = total
        else:
            # A server may ignore Range. Replace the partial file in that case.
            offset = 0
        with (
            partial.open("ab" if offset else "wb") as stream,
            tqdm(
                total=expected,
                initial=offset,
                unit="B",
                unit_scale=True,
                desc=filename,
                leave=False,
            ) as progress,
        ):
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
                progress.update(len(chunk))
            if expected is not None and stream.tell() != expected:
                raise URLError(f"Incomplete download: {filename}")


def fetch_verified(url, digest, filename, cache_dir, offline):
    from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

    directory = Path(cache_dir or HF_HUB_CACHE) / "salunblo-upstream" / digest
    target = directory / filename
    if target.is_file() and sha256(target) == digest:
        return target
    if offline or HF_HUB_OFFLINE:
        raise FileNotFoundError(
            f"{filename} unavailable offline. Download once with local_files_only=False."
        )
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with FileLock(str(target) + ".lock"):
        if target.is_file() and sha256(target) == digest:
            return target
        if partial.is_file() and sha256(partial) == digest:
            partial.replace(target)
            return target
        for attempt in range(3):
            try:
                _transfer(url, partial, filename)
                if sha256(partial) != digest:
                    raise ValueError(f"Upstream checksum mismatch: {filename}")
                partial.replace(target)
                return target
            except HTTPError as error:
                if error.code == 416:
                    partial.unlink(missing_ok=True)
                elif error.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                if attempt == 2:
                    raise
            except (URLError, TimeoutError, ConnectionError, IncompleteRead):
                if attempt == 2:
                    raise
            except ValueError:
                partial.unlink(missing_ok=True)
                raise
            time.sleep(2**attempt)
