import hashlib
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from salunblo._weights import fetch_verified


DATA = b"verified model bytes" * 1000
DIGEST = hashlib.sha256(DATA).hexdigest()


@contextmanager
def server(mode):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            offset = int(
                self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0]
            )
            requests.append(offset)
            if mode == "range-rejected" and offset:
                self.send_error(416)
                return
            if mode == "missing" or (mode == "retry" and len(requests) == 1):
                self.send_error(404 if mode == "missing" else 503)
                return
            start = offset if mode != "ignore-range" else 0
            self.send_response(206 if start else 200)
            if start:
                self.send_header(
                    "Content-Range",
                    "invalid"
                    if mode == "bad-range"
                    else f"bytes {start}-{len(DATA) - 1}/{len(DATA)}",
                )
            self.send_header("Content-Length", str(len(DATA) - start))
            self.end_headers()
            if mode in ("resume", "ignore-range", "interrupt") and len(requests) == 1:
                self.wfile.write(DATA[:5000])
                self.wfile.flush()
                self.close_connection = True
            elif mode == "interrupt":
                self.close_connection = True
            else:
                self.wfile.write(DATA[start:])

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/weights", requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.mark.parametrize("mode", ["resume", "ignore-range", "retry"])
def test_download_recovers_from_transient_failure(tmp_path, mode):
    with server(mode) as (url, requests):
        result = fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert result.read_bytes() == DATA
    assert len(requests) == 2
    assert requests[1] == (0 if mode == "retry" else 5000)
    assert not result.with_name(result.name + ".part").exists()


def test_download_keeps_partial_for_next_invocation(tmp_path):
    with server("interrupt") as (url, requests):
        with pytest.raises(OSError):
            fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert len(requests) == 3
    with server("normal") as (url, requests):
        result = fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert requests == [5000]
    assert result.read_bytes() == DATA


def test_missing_resource_is_not_retried(tmp_path):
    from urllib.error import HTTPError

    with server("missing") as (url, requests):
        with pytest.raises(HTTPError) as error:
            fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert error.value.code == 404
    assert requests == [0]


def test_offline_never_opens_network(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Offline download opened a network connection")

    monkeypatch.setattr("salunblo._download.urlopen", unexpected)
    with pytest.raises(FileNotFoundError, match="offline"):
        fetch_verified(
            "https://example.invalid/weights", DIGEST, "model.pt", tmp_path, True
        )


def partial_file(cache, data):
    path = cache / "salunblo-upstream" / DIGEST / "model.pt.part"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


def test_invalid_range_never_publishes_weights(tmp_path):
    partial = partial_file(tmp_path, DATA[:5000])
    with server("bad-range") as (url, requests):
        with pytest.raises(ValueError, match="range"):
            fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert requests == [5000]
    assert not partial.exists()
    assert not partial.with_suffix("").exists()


def test_rejected_range_restarts_download(tmp_path):
    partial_file(tmp_path, b"outdated partial data")
    with server("range-rejected") as (url, requests):
        result = fetch_verified(url, DIGEST, "model.pt", tmp_path, False)
    assert requests == [len(b"outdated partial data"), 0]
    assert result.read_bytes() == DATA


def test_concurrent_downloads_share_verified_cache(tmp_path):
    with server("normal") as (url, requests), ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(fetch_verified, url, DIGEST, "model.pt", tmp_path, False)
            for _ in range(2)
        ]
        paths = [future.result() for future in futures]
    assert paths[0] == paths[1]
    assert paths[0].read_bytes() == DATA
    assert requests == [0]


def test_completed_partial_is_verified_without_redownloading(tmp_path, monkeypatch):
    partial_file(tmp_path, DATA)

    def unexpected(*args, **kwargs):
        pytest.fail("A complete verified partial file was downloaded again")

    monkeypatch.setattr("salunblo._download.urlopen", unexpected)
    result = fetch_verified(
        "https://example.invalid/weights", DIGEST, "model.pt", tmp_path, False
    )
    assert result.read_bytes() == DATA
