"""Reproducible catalog acquisition. Default is a plan; --apply downloads/imports.

python -m fih.acquire MODEL_ID --apply
Existing pinned aliases are reused. Different bytes under an existing alias
are never silently overwritten. Model weights may require gigabytes of space.
"""

from __future__ import annotations
import argparse, json, os, shutil, time, uuid
from pathlib import Path
import httpx
from .downloads import download_verified
from .storage import Store, utcnow

ROOT = Path(__file__).parent


def import_config(entry):
    config = entry.get("import_config")
    if config is None and entry["id"] == "huihui-qwen35-9b":
        config = {
            "renderer": "qwen3.5",
            "parser": "qwen3.5",
            "parameters": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 1.5,
                "num_ctx": 4096,
            },
            "license_file": "huihui-qwen35-9b-Apache-2.0.txt",
        }
    if not config:
        raise ValueError("No reviewed import configuration for this architecture")
    if "template_file" in config:
        if set(config) != {"template_file", "template_sha256", "parameters", "license_file"}:
            raise ValueError("Invalid native template configuration")
        filename = config["template_file"]
        if Path(filename).name != filename or not filename.endswith(".template"):
            raise ValueError("Template must be a catalog-managed filename")
        raw = (ROOT / filename).read_bytes()
        if __import__("hashlib").sha256(raw).hexdigest() != config["template_sha256"]:
            raise ValueError("Native template hash mismatch")
        rendering = {"template": raw.decode()}
    else:
        if set(config) != {"renderer", "parser", "parameters", "license_file"}:
            raise ValueError("No reviewed import configuration for this architecture")
        if config["renderer"] != "qwen3.5" or config["parser"] != "qwen3.5":
            raise ValueError("Unsupported native renderer/parser; GPT-OSS uses the pinned Harmony template")
        rendering = {"renderer": config["renderer"], "parser": config["parser"]}
    filename = config["license_file"]
    if Path(filename).name != filename or not filename.endswith(".txt"):
        raise ValueError("License must be a catalog-managed filename")
    license = (ROOT / "licenses" / filename).read_bytes().decode("utf-8")
    return {**rendering, "parameters": config["parameters"], "license": license}


def acquisition_plan(entry):
    variants = entry.get("installed_variants", [])
    preferred = next((v for v in variants if v.get("preferred")), variants[0] if variants else None)
    artifact = entry.get("quantized_artifact")
    if not preferred:
        raise ValueError("This alternative is documentation-only; choose an acquired catalog entry")
    alias = entry.get("selectable_alias") or entry["recommended_alias"]
    if ":" not in alias:
        alias += ":latest"
    size = artifact["size_bytes"] if artifact else preferred["size_bytes"]
    return {
        "catalog_id": entry["id"],
        "alias": alias,
        "expected_manifest_digest": preferred["digest"],
        "license": entry["upstream"].get("license"),
        "source": artifact["url"] if artifact else entry["ollama_model"],
        "method": "pinned-huggingface-gguf" if artifact else "pinned-inventory-or-registry",
        "download_bytes": size,
        "peak_temporary_disk_bytes": size * 2 + 2**30,
        "note": "Existing aliases/blobs can reduce additional disk use. Registry tag changes are rejected rather than silently replacing the recorded revision.",
    }


def acquire(store, entry, url, apply=False):
    # Validate the endpoint with the same local-only policy without opening a client.
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Runtime must be a loopback HTTP endpoint")
    plan = acquisition_plan(entry)
    if not apply:
        return plan
    if plan["license"] != "apache-2.0":
        raise ValueError(
            "This acquisition path is limited to the Apache-2.0 entries already reviewed in the catalog. Review other licenses explicitly."
        )
    with httpx.Client(base_url=url.rstrip("/"), timeout=3600, trust_env=False) as client:

        def request(method, path, **kwargs):
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json() if response.content else {}

        models = request("GET", "/api/tags")["models"]
        existing = next((m for m in models if m["name"] == plan["alias"]), None)
        if existing:
            if existing["digest"] != plan["expected_manifest_digest"]:
                raise ValueError(
                    "Existing alias has a different revision. It was preserved; inspect and rename it explicitly before acquisition."
                )
            return dict(plan, status="reused-existing-pinned-alias", downloaded_bytes=0)
        if shutil.disk_usage(store.data_dir).free < plan["peak_temporary_disk_bytes"]:
            raise ValueError("Insufficient disk space for verified staging plus runtime import")
        id = store.execute(
            "INSERT INTO downloads(url,expected_sha256,total_bytes,status) VALUES (?,?,?,'running')",
            (plan["source"], entry.get("quantized_artifact", {}).get("sha256"), plan["download_bytes"]),
        )
        try:
            if entry.get("quantized_artifact"):
                artifact = entry["quantized_artifact"]
                destination = store.data_dir / "acquisition" / artifact["filename"]
                last = [0.0]

                def progress(received, total):
                    now = time.monotonic()
                    if now - last[0] >= 1 or received == total:
                        store.execute(
                            "UPDATE downloads SET bytes_received=?,total_bytes=? WHERE id=?",
                            (received, total, id),
                        )
                        print(json.dumps({"received": received, "total": total}), flush=True)
                        last[0] = now

                path = download_verified(
                    artifact["url"],
                    destination,
                    artifact["sha256"],
                    artifact["size_bytes"],
                    progress=progress,
                )
                digest = "sha256:" + artifact["sha256"]
                blob = "/api/blobs/" + digest
                head = client.head(blob)
                if head.status_code == 404:
                    with path.open("rb") as source:
                        response = client.post(
                            blob,
                            content=iter(lambda: source.read(2**20), b""),
                            headers={"Content-Length": str(path.stat().st_size)},
                        )
                        response.raise_for_status()
                else:
                    head.raise_for_status()
                config = import_config(entry)
                temporary = "forge-import-" + uuid.uuid4().hex + ":latest"
                payload = {
                    "model": temporary,
                    "files": {artifact["filename"]: digest},
                    **config,
                    "stream": False,
                }
                try:
                    result = request("POST", "/api/create", json=payload)
                    if result.get("error"):
                        raise ValueError(result["error"])
                    imported = next(
                        (m for m in request("GET", "/api/tags")["models"] if m["name"] == temporary), None
                    )
                    if not imported or imported["digest"] != plan["expected_manifest_digest"]:
                        raise ValueError(
                            "Imported manifest differs from the pinned revision; final alias was not created. Review runtime conversion behavior."
                        )
                    request("POST", "/api/copy", json={"source": temporary, "destination": plan["alias"]})
                finally:
                    cleanup = client.request("DELETE", "/api/delete", json={"model": temporary})
                    if cleanup.status_code not in (200, 404):
                        cleanup.raise_for_status()
            else:
                source = next((m for m in models if m["digest"] == plan["expected_manifest_digest"]), None)
                if not source:
                    with client.stream(
                        "POST", "/api/pull", json={"model": plan["source"], "stream": True}
                    ) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if not line:
                                continue
                            progress = json.loads(line)
                            if progress.get("error"):
                                raise ValueError(progress["error"])
                            store.execute(
                                "UPDATE downloads SET bytes_received=?,total_bytes=? WHERE id=?",
                                (progress.get("completed", 0), progress.get("total"), id),
                            )
                            print(json.dumps(progress), flush=True)
                    source = next(
                        (
                            m
                            for m in request("GET", "/api/tags")["models"]
                            if m["digest"] == plan["expected_manifest_digest"]
                        ),
                        None,
                    )
                    if not source:
                        raise ValueError(
                            "Registry tag no longer matches the recorded digest; downloaded tag retained, FORGE alias not changed. Review the new artifact before using it."
                        )
                request("POST", "/api/copy", json={"source": source["name"], "destination": plan["alias"]})
            installed = next(m for m in request("GET", "/api/tags")["models"] if m["name"] == plan["alias"])
            store.execute(
                "UPDATE downloads SET status='completed',bytes_received=total_bytes WHERE id=?", (id,)
            )
            result = dict(
                plan,
                status="installed",
                installed_digest=installed["digest"],
                manifest_matches=installed["digest"] == plan["expected_manifest_digest"],
            )
            store.audit("model.acquired", result)
            return result
        except BaseException:
            store.execute("UPDATE downloads SET status='interrupted' WHERE id=?", (id,))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog_id")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--data-dir", default=".forge")
    a = parser.parse_args()
    catalog = json.loads((ROOT / "model_catalog.json").read_text())
    entry = next((m for m in catalog["models"] if m["id"] == a.catalog_id), None)
    if not entry:
        raise SystemExit("Unknown catalog ID")
    result = acquire(
        Store(Path(a.data_dir)), entry, os.environ.get("FORGE_OLLAMA_URL", "http://127.0.0.1:11434"), a.apply
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
