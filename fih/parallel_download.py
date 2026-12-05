"""Bounded parallel HTTP Range acquisition of pinned, hash-verified artifacts."""

import concurrent.futures, fcntl, json, os, re, shutil, threading, time, urllib.request
from pathlib import Path
from .downloads import (
    _validate_url,
    _CheckedRedirect,
    _safe_path,
    _hash_file,
    _space,
    _cancelled,
    DownloadError,
    DownloadCancelled,
    VerificationError,
)


def download_parallel(
    url, destination, sha256, expected_size, workers=4, chunk_size=64 * 2**20, cancel=None, progress=None
):
    _validate_url(url)
    if not re.fullmatch("[0-9a-f]{64}", sha256) or type(expected_size) is not int or expected_size <= 0:
        raise ValueError("Pinned SHA-256 and positive size are required")
    if not 1 <= workers <= 6 or chunk_size <= 0:
        raise ValueError("Use 1–6 workers and a positive chunk size")
    target = Path(destination).expanduser().absolute()
    _safe_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(target.name + ".lock")
    _safe_path(lock)
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DownloadError("Another download is writing this destination")
        if target.exists() and target.stat().st_size == expected_size and _hash_file(target) == sha256:
            return target
        directory = target.with_name(target.name + ".segments")
        if directory.is_symlink():
            raise ValueError("Segment directory cannot be a symlink")
        directory.mkdir(exist_ok=True)
        identity = {"url": url, "sha256": sha256, "size": expected_size, "chunk_size": chunk_size}
        meta = directory / "identity.json"
        _safe_path(meta)
        if meta.exists() and json.loads(meta.read_text()) != identity:
            raise ValueError("Partial segments belong to another artifact/configuration")
        meta.write_text(json.dumps(identity))
        _space(target.parent, expected_size * 2)
        pieces = [
            (i, start, min(expected_size, start + chunk_size) - 1)
            for i, start in enumerate(range(0, expected_size, chunk_size))
        ]
        # Reuse a verified-identity serial partial without trusting it as complete bytes.
        serial = target.with_name(target.name + ".part")
        serial_meta = target.with_name(target.name + ".part.json")
        _safe_path(serial)
        _safe_path(serial_meta)
        if serial.exists() and serial_meta.exists():
            saved = json.loads(serial_meta.read_text())
            if saved.get("url") == url and saved.get("sha256") == sha256:
                with serial.open("rb") as prefix:
                    for i, start, end in pieces:
                        part = directory / str(i)
                        _safe_path(part)
                        if part.exists():
                            continue
                        prefix.seek(start)
                        data = prefix.read(min(end - start + 1, max(0, serial.stat().st_size - start)))
                        if data:
                            part.write_bytes(data)
        counts = {}
        mutex = threading.Lock()
        failed = threading.Event()
        for i, start, end in pieces:
            part = directory / str(i)
            _safe_path(part)
            counts[i] = part.stat().st_size if part.exists() else 0
            if counts[i] > end - start + 1:
                raise ValueError("Oversized partial segment")

        def stopped():
            return failed.is_set() or _cancelled(cancel)

        def fetch(piece):
            i, start, end = piece
            part = directory / str(i)
            for attempt in range(4):
                if stopped():
                    raise DownloadCancelled("Parallel download cancelled; segments preserved")
                offset = part.stat().st_size if part.exists() else 0
                if offset == end - start + 1:
                    return
                request = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={start+offset}-{end}",
                        "Accept-Encoding": "identity",
                        "User-Agent": "FORGE-parallel-verified/1",
                    },
                )
                try:
                    with urllib.request.build_opener(_CheckedRedirect()).open(
                        request, timeout=30
                    ) as response:
                        _validate_url(response.geturl())
                        expected = f"bytes {start+offset}-{end}/{expected_size}"
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range") != expected
                            or response.headers.get("Content-Encoding", "identity") != "identity"
                        ):
                            raise VerificationError("Range response does not match requested segment")
                        with part.open("ab") as stream:
                            while data := response.read(2**20):
                                if stopped():
                                    raise DownloadCancelled("Parallel download cancelled; segments preserved")
                                if offset + len(data) > end - start + 1:
                                    raise VerificationError("Range response exceeds segment")
                                stream.write(data)
                                offset += len(data)
                                with mutex:
                                    counts[i] = offset
                                    if progress:
                                        progress(sum(counts.values()), expected_size)
                            stream.flush()
                            os.fsync(stream.fileno())
                        if offset != end - start + 1:
                            raise DownloadError("Range response ended early")
                    return
                except (VerificationError, DownloadCancelled):
                    raise
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(0.5 * (attempt + 1))

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fetch, piece) for piece in pieces]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        future.result()
                    except BaseException:
                        failed.set()
                        raise
            joined = target.with_name(target.name + ".joining")
            _safe_path(joined)
            with joined.open("wb") as output:
                for i, _, _ in pieces:
                    with (directory / str(i)).open("rb") as stream:
                        shutil.copyfileobj(stream, output, 2**20)
                output.flush()
                os.fsync(output.fileno())
            if joined.stat().st_size != expected_size or _hash_file(joined) != sha256:
                joined.unlink(missing_ok=True)
                raise VerificationError(
                    "Completed parallel artifact failed SHA-256 verification; segments retained for inspection"
                )
            os.replace(joined, target)
            shutil.rmtree(directory)
            serial.unlink(missing_ok=True)
            serial_meta.unlink(missing_ok=True)
            return target
        finally:
            failed.set()
