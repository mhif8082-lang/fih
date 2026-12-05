"""Resumable, content-verified acquisition without executing repository code.

Callers supply a trusted destination and a SHA-256 obtained from a pinned
publisher revision. A hash authenticates those bytes, not the publisher's
quality claims. Partials survive transport failure/cancellation; invalid
completed downloads are removed. Concurrent writers to one destination fail.
"""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request


class DownloadError(RuntimeError):
    """Acquisition failed; a validated resume record may remain."""


class DownloadCancelled(DownloadError):
    """The caller cancelled acquisition; downloaded bytes remain resumable."""


class VerificationError(DownloadError):
    """The response did not match the requested size or SHA-256."""


def _validate_url(url):
    parsed = urllib.parse.urlsplit(url)
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Download URL must have a host and no credentials or fragment")
    if parsed.scheme == "https":
        return
    try:
        loopback = ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        loopback = False
    if parsed.scheme != "http" or not loopback:
        raise ValueError("Downloads require HTTPS; HTTP is allowed only for literal loopback addresses")


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        _validate_url(newurl)
        return super().redirect_request(request, response, code, message, headers, newurl)


def _safe_path(path):
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError(f"Download destination cannot contain a symlink: {item}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Download destination must be a regular file: {path}")


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _cancelled(cancel):
    return cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel())


def _space(parent, required):
    # Leave room for metadata and other processes rather than filling the disk.
    if shutil.disk_usage(parent).free < max(required, 0) + 1024 * 1024:
        raise DownloadError("Insufficient free disk space for the remaining download")


def _write_metadata(path, data):
    temporary = path.with_name(path.name + ".tmp")
    _safe_path(temporary)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def download_verified(url, destination, sha256, expected_size=None, cancel=None, progress=None):
    """Download and atomically publish verified bytes; return a ``Path``.

    ``cancel`` is a zero-argument predicate or threading.Event. ``progress``
    receives ``(downloaded_bytes, total_bytes_or_None)`` synchronously. HTTPS
    redirects are checked; unencrypted HTTP is limited to literal loopback IPs
    for local fixtures. Network errors are retryable by calling this function
    again. The helper performs no hidden retries and never runs downloaded code.
    """
    _validate_url(url)
    sha256 = str(sha256).removeprefix("sha256:").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Expected SHA-256 must contain 64 hexadecimal characters")
    if expected_size is not None and (type(expected_size) is not int or expected_size < 0):
        raise ValueError("Expected size must be a nonnegative integer")
    target = Path(destination).expanduser()
    if ".." in target.parts:
        raise ValueError("Download destination cannot contain parent traversal")
    target = target.absolute()
    partial = target.with_name(target.name + ".part")
    metadata = target.with_name(target.name + ".part.json")
    lock = target.with_name(target.name + ".lock")
    for path in (target, partial, metadata, lock, metadata.with_name(metadata.name + ".tmp")):
        _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DownloadError("Another download is writing this destination") from error
        try:
            return _download(url, target, partial, metadata, sha256, expected_size, cancel, progress)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            raise DownloadError(f"Download interrupted: {error}") from error


def _download(url, target, partial, metadata, sha256, expected_size, cancel, progress):
    if _cancelled(cancel):
        raise DownloadCancelled("Download cancelled")
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size):
        if _hash_file(target) == sha256:
            if progress:
                progress(target.stat().st_size, target.stat().st_size)
            return target

    identity = {"url": url, "sha256": sha256, "expected_size": expected_size}
    saved = {}
    if metadata.exists():
        try:
            saved = json.loads(metadata.read_text())
        except (ValueError, UnicodeError):
            pass
    if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in identity.items()):
        saved = {}
    offset = partial.stat().st_size if partial.exists() and saved else 0
    total = expected_size if expected_size is not None else saved.get("total")
    if offset and offset == total and _hash_file(partial) == sha256:
        os.replace(partial, target)
        metadata.unlink(missing_ok=True)
        if progress:
            progress(offset, total)
        return target
    validator = saved.get("etag") or saved.get("last_modified")
    if not validator or (total is not None and offset >= total):
        offset = 0
    if expected_size is not None:
        _space(target.parent, expected_size - offset)

    headers = {"Accept-Encoding": "identity", "User-Agent": "FORGE-verified-acquisition/1"}
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_CheckedRedirect())
    with opener.open(request, timeout=30) as response:
        _validate_url(response.geturl())
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise DownloadError("Encoded download cannot be safely resumed")
        status = response.status
        length = response.headers.get("Content-Length")
        try:
            length = int(length) if length is not None else None
        except ValueError as error:
            raise DownloadError("Invalid content length") from error
        if length is not None and length < 0:
            raise DownloadError("Invalid content length")
        if status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise DownloadError("Missing or malformed content range")
            start, end, total = map(int, match.groups())
            if start != offset or end < start or end != total - 1:
                raise DownloadError("Response content range does not match requested range")
            if length is not None and length != end - start + 1:
                raise DownloadError("Response range length does not match content length")
            if saved.get("etag") and response.headers.get("ETag") != saved["etag"]:
                raise DownloadError("Response validator changed during range resume")
        elif status == 200:
            # If Range was ignored or If-Range failed, truncate rather than append.
            offset, total = 0, length
        else:
            raise DownloadError(f"Unexpected HTTP download status {status}")
        if expected_size is not None and total is not None and total != expected_size:
            raise VerificationError(f"Download size mismatch: expected {expected_size}, reported {total}")
        total = expected_size if expected_size is not None else total
        _space(target.parent, (total - offset) if total is not None else 1024 * 1024)
        etag = response.headers.get("ETag")
        if etag and etag.startswith("W/"):
            etag = None  # HTTP If-Range must not use a weak entity tag.
        _write_metadata(
            metadata,
            {
                **identity,
                "etag": etag,
                "last_modified": response.headers.get("Last-Modified"),
                "total": total,
            },
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_APPEND if offset else os.O_TRUNC)
        fd = os.open(partial, flags, 0o600)
        count = offset
        with os.fdopen(fd, "ab" if offset else "wb") as stream:
            if progress:
                progress(count, total)
            while True:
                if _cancelled(cancel):
                    raise DownloadCancelled("Download cancelled; partial retained")
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                if total is not None and count + len(chunk) > total:
                    raise VerificationError("Download exceeds expected size")
                _space(target.parent, len(chunk))
                stream.write(chunk)
                count += len(chunk)
                if progress:
                    progress(count, total)
            stream.flush()
            os.fsync(stream.fileno())
        if total is not None and count != total:
            raise DownloadError(f"Download interrupted at {count} of {total} bytes; partial retained")
    if _cancelled(cancel):
        raise DownloadCancelled("Download cancelled; partial retained")
    if _hash_file(partial) != sha256:
        partial.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)
        raise VerificationError("Downloaded SHA-256 does not match pinned artifact")
    os.replace(partial, target)
    metadata.unlink(missing_ok=True)
    # Make the rename durable on the target filesystem.
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if progress:
        progress(count, total if total is not None else count)
    return target
