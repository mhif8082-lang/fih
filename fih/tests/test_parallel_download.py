import hashlib, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest


def test_parallel_ranges_publish_verified_file_and_reuse(tmp_path):
    from fih.parallel_download import download_parallel

    data = b"FORGE verified parallel artifact " * 50000
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            start, end = map(int, self.headers["Range"].split("=")[1].split("-"))
            seen.append((start, end))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(data[start : end + 1])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        path = tmp_path / "model"
        url = f"http://127.0.0.1:{server.server_port}/artifact"
        sha = hashlib.sha256(data).hexdigest()
        download_parallel(url, path, sha, len(data), workers=3, chunk_size=100000)
        assert path.read_bytes() == data and len(seen) > 3
        count = len(seen)
        download_parallel(url, path, sha, len(data))
        assert len(seen) == count
    finally:
        server.shutdown()
        server.server_close()


def test_wrong_range_is_rejected_and_not_published(tmp_path):
    from fih.parallel_download import download_parallel

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"bad")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(Exception, match="Range"):
            download_parallel(
                f"http://127.0.0.1:{server.server_port}/a",
                tmp_path / "x",
                "0" * 64,
                20,
                workers=2,
                chunk_size=10,
            )
        assert not (tmp_path / "x").exists()
    finally:
        server.shutdown()
        server.server_close()
