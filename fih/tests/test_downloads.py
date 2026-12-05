"""Real HTTP recovery tests: no model or external network access required."""

import hashlib
import importlib
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

PAYLOAD = bytes(range(256)) * 2048
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def server():
    state = {
        "disconnect": False,
        "ignore_range": False,
        "etag": '"v1"',
        "body": PAYLOAD,
        "requests": [],
        "wrong_range": False,
        "redirect": None,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            state["requests"].append(dict(self.headers))
            if state["redirect"]:
                self.send_response(302)
                self.send_header("Location", state["redirect"])
                self.end_headers()
                return
            body = state["body"]
            offset = 0
            requested = self.headers.get("Range")
            if requested and not state["ignore_range"] and self.headers.get("If-Range") == state["etag"]:
                offset = int(requested.removeprefix("bytes=").removesuffix("-"))
            self.send_response(206 if offset else 200)
            self.send_header("Content-Length", str(len(body) - offset))
            self.send_header("ETag", state["etag"])
            if offset:
                start = offset + 1 if state["wrong_range"] else offset
                self.send_header("Content-Range", f"bytes {start}-{len(body)-1}/{len(body)}")
            self.end_headers()
            if state["disconnect"]:
                state["disconnect"] = False
                self.wfile.write(body[offset : offset + 131072])
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
            else:
                try:
                    self.wfile.write(body[offset:])
                except (BrokenPipeError, ConnectionResetError):
                    pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/weights.gguf", state
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def api():
    # Assertion gives the initial red test an explicit missing-feature failure.
    assert importlib.util.find_spec("fih.downloads"), "download recovery module is missing"
    return importlib.import_module("fih.downloads")


def test_disconnect_resumes_with_range_and_validator(server, tmp_path):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    state["disconnect"] = True
    with pytest.raises(d.DownloadError):
        d.download_verified(url, target, DIGEST, len(PAYLOAD))
    assert not target.exists()
    partial_size = target.with_name(target.name + ".part").stat().st_size
    assert 0 < partial_size < len(PAYLOAD)
    progress = []
    assert (
        d.download_verified(
            url, target, DIGEST, len(PAYLOAD), progress=lambda n, total: progress.append((n, total))
        )
        == target
    )
    assert target.read_bytes() == PAYLOAD
    assert state["requests"][-1]["Range"] == f"bytes={partial_size}-"
    assert state["requests"][-1]["If-Range"] == '"v1"'
    assert progress[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert not target.with_name(target.name + ".part").exists()


@pytest.mark.parametrize("changed_etag", [False, True])
def test_ignored_range_or_changed_resource_restarts(server, tmp_path, changed_etag):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    state["disconnect"] = True
    with pytest.raises(d.DownloadError):
        d.download_verified(url, target, DIGEST)
    state["etag"] = '"v2"' if changed_etag else state["etag"]
    state["ignore_range"] = not changed_etag
    d.download_verified(url, target, DIGEST)
    assert target.read_bytes() == PAYLOAD


def test_corrupt_download_never_replaces_existing_destination(server, tmp_path):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    target.write_bytes(b"previous valid model")
    state["body"] = b"x" * len(PAYLOAD)
    with pytest.raises(d.VerificationError, match="SHA-256"):
        d.download_verified(url, target, DIGEST, len(PAYLOAD))
    assert target.read_bytes() == b"previous valid model"
    assert not target.with_name(target.name + ".part").exists()


def test_size_mismatch_cannot_publish(server, tmp_path):
    d = api()
    url, _ = server
    target = tmp_path / "model.gguf"
    with pytest.raises(d.VerificationError, match="size"):
        d.download_verified(url, target, DIGEST, len(PAYLOAD) + 1)
    assert not target.exists()


def test_cancel_keeps_a_resumable_partial(server, tmp_path):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    cancel = threading.Event()
    with pytest.raises(d.DownloadCancelled):
        d.download_verified(
            url, target, DIGEST, cancel=cancel, progress=lambda n, total: cancel.set() if n else None
        )
    assert not target.exists()
    cancel.clear()
    d.download_verified(url, target, DIGEST, cancel=cancel)
    assert target.read_bytes() == PAYLOAD
    assert "Range" in state["requests"][-1]


def test_wrong_content_range_is_rejected(server, tmp_path):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    state["disconnect"] = True
    with pytest.raises(d.DownloadError):
        d.download_verified(url, target, DIGEST)
    state["wrong_range"] = True
    with pytest.raises(d.DownloadError, match="range"):
        d.download_verified(url, target, DIGEST)
    assert not target.exists()


@pytest.mark.parametrize("suffix", ["", ".part", ".part.json", ".lock"])
def test_symlink_destinations_and_sidecars_are_rejected(server, tmp_path, suffix):
    d = api()
    url, state = server
    victim = tmp_path / "victim"
    victim.write_bytes(b"untouched")
    target = tmp_path / "model.gguf"
    (tmp_path / ("model.gguf" + suffix)).symlink_to(victim)
    with pytest.raises((ValueError, d.DownloadError), match="symlink"):
        d.download_verified(url, target, DIGEST)
    assert victim.read_bytes() == b"untouched"
    assert not state["requests"]


def test_insecure_external_http_is_rejected_before_network(tmp_path):
    d = api()
    with pytest.raises(ValueError, match="HTTPS"):
        d.download_verified("http://example.com/model", tmp_path / "model", DIGEST)


def test_redirect_cannot_bypass_transport_policy(server, tmp_path):
    d = api()
    url, state = server
    state["redirect"] = "http://example.com/model"
    with pytest.raises(ValueError, match="HTTPS"):
        d.download_verified(url, tmp_path / "model", DIGEST)


def test_insufficient_space_fails_before_http(server, tmp_path, monkeypatch):
    d = api()
    url, state = server
    from collections import namedtuple

    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(d.shutil, "disk_usage", lambda _: Usage(100, 99, 1))
    with pytest.raises(d.DownloadError, match="space"):
        d.download_verified(url, tmp_path / "model", DIGEST, len(PAYLOAD))
    assert not state["requests"]


def test_verified_existing_file_is_reused_without_http(server, tmp_path):
    d = api()
    url, state = server
    target = tmp_path / "model.gguf"
    target.write_bytes(PAYLOAD)
    d.download_verified(url, target, DIGEST, len(PAYLOAD))
    assert not state["requests"]
