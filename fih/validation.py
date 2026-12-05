"""Repeatable real-runtime acceptance checks; creates clearly named demo records.

python -m forge.validation --data-dir .forge --output docs/forge/evidence/acceptance.json
Use --restart only when no other interactive work is active. No model downloads.
"""

from __future__ import annotations
import argparse, io, json, re, subprocess, sys, time, uuid
from pathlib import Path
import httpx
from .storage import Store, utcnow
from .hardware import resources
from .knowledge import referenced_source_ids


def fixture_pdf():
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 16 Tf 50 700 Td (The acceptance PDF records the copper sample mass as 19 grams.) Tj ET"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def run(url, data_dir, output, restart=False, defer_sandbox=False):
    data_dir = Path(data_dir).resolve()
    output = Path(output)
    evidence = {
        "started_at": utcnow(),
        "url": url,
        "kind": "actual-local-runtime-acceptance",
        "checks": [],
        "limitations": [
            "These bounded checks are not exhaustive security or long-duration thermal tests.",
            "Resource samples cover the whole system; desktop applications can affect them.",
        ],
    }

    def record(name, passed, details):
        evidence["checks"].append({"name": name, "passed": passed, "details": details})
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(evidence, indent=2))
        print(
            name, "PENDING separate sandbox" if passed is None else ("PASS" if passed else "FAIL"), flush=True
        )
        if passed is False:
            raise AssertionError(name)

    def call(client, method, path, **kwargs):
        r = client.request(method, path, **kwargs)
        r.raise_for_status()
        return r.json()

    def chat(client, message, model="forge-qwen35-4b:latest", **kwargs):
        events = []
        with client.stream(
            "POST",
            "/api/chat",
            json={"message": message, "model": model, "max_tokens": 256, "think": False, **kwargs},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    events.append(json.loads(line))
        return {
            "events": events,
            "text": "".join(e.get("text", "") for e in events if e["type"] == "token"),
            "done": next((e for e in reversed(events) if e["type"] == "done"), {}),
            "start": next((e for e in events if e["type"] == "start"), {}),
        }

    with httpx.Client(base_url=url, timeout=200, trust_env=False) as client:
        record(
            "runtime_health",
            call(client, "GET", "/api/health")["runtime"]["online"],
            call(client, "GET", "/api/health"),
        )
        project = call(
            client,
            "POST",
            "/api/projects",
            json={
                "name": "Acceptance " + utcnow(),
                "instructions": "Use the selected evidence and cite source IDs.",
            },
        )
        pid = project["id"]
        evidence["project_id"] = pid
        first = chat(client, "Return exactly: fih is running locally.")
        record(
            "local_conversation",
            first["done"].get("status") == "completed" and "fih is running locally." in first["text"],
            first,
        )
        cid = first["done"]["conversation_id"]
        evidence["conversation_id"] = cid
        uploads = [
            (
                "files",
                (
                    "calibration.md",
                    b"# Instrument calibration\nThe CERES instrument calibration interval is exactly 37 days. The detector gain is 14. No other interval applies.",
                    "text/markdown",
                ),
            ),
            ("files", ("samples.csv", b"item,mass_grams\ncopper,19\nzinc,23\n", "text/csv")),
            ("files", ("fixture.py", b"def calibration_interval():\n    return 37\n", "text/plain")),
            ("files", ("acceptance.pdf", fixture_pdf(), "application/pdf")),
        ]
        imported = call(client, "POST", "/api/knowledge/import", files=uploads, data={"project_id": str(pid)})
        record(
            "four_document_formats",
            len(imported["documents"]) == 4 and all(d["chunks"] > 0 for d in imported["documents"]),
            imported,
        )
        duplicate = call(
            client, "POST", "/api/knowledge/import", files=[uploads[0]], data={"project_id": str(pid)}
        )
        record("deduplication", duplicate["documents"][0]["deduplicated"], duplicate)
        job = call(client, "POST", "/api/knowledge/reindex")
        deadline = time.monotonic() + 180
        while True:
            state = call(client, "GET", "/api/state")
            row = next(j for j in state["jobs"] if j["id"] == job["id"])
            if row["status"] not in {"running", "queued"}:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Reindex timed out")
            time.sleep(0.5)
        record(
            "real_embeddings",
            row["status"] == "completed",
            {"job": row, "indexes": state["retrieval_indexes"]},
        )
        search = call(
            client,
            "GET",
            "/api/knowledge/search",
            params={"q": "CERES calibration interval", "project_id": pid},
        )["results"]
        record(
            "hybrid_retrieval",
            any(r["retrieval_mode"] == "hybrid" and "37 days" in r["text"] for r in search),
            search,
        )
        passage = call(client, "GET", search[0]["url"])
        record("citation_passage_roundtrip", passage["text"] == search[0]["text"], passage)
        answer = chat(
            client,
            "What is the CERES instrument calibration interval? Give the number of days and cite the supporting source.",
            project_id=pid,
            knowledge=True,
            model="forge-gemma4-12b:latest",
        )
        cites = next((e["citations"] for e in answer["events"] if e["type"] == "citations"), [])
        ids = referenced_source_ids(answer["text"])
        record(
            "grounded_chat",
            answer["done"].get("status") == "completed"
            and "37" in answer["text"]
            and bool(ids)
            and ids.issubset({c["id"] for c in cites}),
            answer,
        )
        generated = chat(
            client,
            "Write Python function clamp(value, lower, upper) that returns value limited to the inclusive bounds. If lower > upper, raise ValueError. Return only Python code without examples.",
            model="forge-coder:latest",
            task="code",
        )
        code = generated["text"].strip()
        match = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", code, re.S)
        code = match.group(1) if match else code
        nonce = "CHECKS_" + uuid.uuid4().hex
        tests = """assert clamp(4, 1, 8) == 4
assert clamp(-4, 1, 8) == 1
assert clamp(40, 1, 8) == 8
assert clamp(2, 2, 2) == 2
try: clamp(4, 8, 1)
except ValueError: pass
else: raise AssertionError("reversed bounds were accepted")
""" + f"print({nonce!r})"
        if defer_sandbox:
            record(
                "generated_code_executed_tests",
                None,
                {
                    "generation": generated,
                    "code": code,
                    "tests": tests,
                    "nonce": nonce,
                    "reason": "Nested unprivileged user namespaces are restricted on this OS; the parent harness runs this code in a separate network-isolated sandbox.",
                },
            )
        else:
            result = call(client, "POST", "/api/tools/python", json={"code": code, "tests": tests})
            record(
                "generated_code_executed_tests",
                result["exit_code"] == 0 and nonce in result["stdout"].splitlines(),
                {"generation": generated, "execution": result},
            )
        tool = chat(
            client,
            "Use the calculate tool exactly once for (37 * 19) - (144 / 12).",
            model="forge-gemma4-12b:latest",
            tools=True,
        )
        record(
            "native_tool_call_and_execution",
            any(e["type"] == "tool_calls" for e in tool["events"])
            and "Verified calculation: 691" in tool["text"],
            tool,
        )
        cancelled = []
        sent = False
        rid = None
        start = time.monotonic()
        with client.stream(
            "POST",
            "/api/chat",
            json={
                "message": "Write a very long numbered list of detailed gardening tips. Continue for 150 tips.",
                "model": "forge-qwen35-4b:latest",
                "max_tokens": 1500,
            },
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                cancelled.append(event)
                if event["type"] == "start":
                    rid = event["request_id"]
                if event["type"] in {"token", "thinking"} and not sent:
                    sent = True
                    cancel_time = time.monotonic()
                    ack = call(client, "POST", "/api/cancel/" + rid)
        elapsed = time.monotonic() - cancel_time if sent else None
        state = call(client, "GET", "/api/state")
        record(
            "stream_cancellation",
            sent
            and ack["cancelled"]
            and any(e.get("status") == "cancelled" for e in cancelled)
            and not state["active"]
            and elapsed < 10,
            {"events": cancelled, "seconds_after_cancel": elapsed, "active": state["active"]},
        )
        switch = []
        for model in ["forge-qwen35-4b:latest", "forge-qwen35-9b:latest", "forge-qwen35-4b:latest"]:
            before = resources(data_dir)
            result = chat(client, "Reply with exactly the word READY.", model=model, max_tokens=32)
            after = resources(data_dir)
            runtime_url = call(client, "GET", "/api/health")["runtime"]["url"]
            resident = httpx.get(runtime_url + "/api/ps", trust_env=False).json()["models"]
            switch.append(
                {
                    "model": model,
                    "completed": result["done"].get("status") == "completed",
                    "before": before,
                    "after": after,
                    "resident": [
                        {"name": m["name"], "digest": m["digest"], "size_vram": m.get("size_vram")}
                        for m in resident
                    ],
                    "metrics": result["done"].get("metrics"),
                }
            )
        first_gpu = sum(g["memory_used_bytes"] for g in switch[0]["after"]["gpus"])
        last_gpu = sum(g["memory_used_bytes"] for g in switch[-1]["after"]["gpus"])
        record(
            "model_switching",
            all(r["completed"] and len(r["resident"]) == 1 for r in switch)
            and last_gpu - first_gpu < 128 * 2**20,
            {
                "samples": switch,
                "same_model_gpu_growth_bytes": last_gpu - first_gpu,
                "limit_bytes": 128 * 2**20,
            },
        )
        call(client, "POST", "/api/models/unload")
        saved = call(client, "GET", f"/api/conversations/{cid}")
        if restart:
            root = Path(__file__).resolve().parent.parent
            subprocess.run(
                [sys.executable, "-m", "fih", "--data-dir", str(data_dir), "stop"], cwd=root, check=True
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "fih",
                    "--data-dir",
                    str(data_dir),
                    "start",
                    "--port",
                    str(httpx.URL(url).port),
                ],
                cwd=root,
                check=True,
            )
            recovered = call(client, "GET", f"/api/conversations/{cid}")
            record(
                "persistence_after_process_restart",
                saved == recovered,
                {
                    "conversation_id": cid,
                    "messages": len(recovered["messages"]),
                    "exact_match": saved == recovered,
                },
            )
        store = Store(data_dir)
        backup = store.backup(data_dir / ("acceptance-" + uuid.uuid4().hex[:8] + ".zip"))
        restored_path = data_dir / ("acceptance-restore-" + uuid.uuid4().hex[:8])
        restored = Store.restore(backup, restored_path)
        from fastapi.testclient import TestClient
        from .app import create_app

        with TestClient(create_app(restored_path), base_url="http://127.0.0.1") as restored_client:
            restored_chat = restored_client.get(f"/api/conversations/{cid}").json()
            restored_passage = restored_client.get(passage["url"]).json()
        diag = restored.diagnostics()
        record(
            "backup_restored_clean_application",
            restored_chat == saved
            and restored_passage["text"] == passage["text"]
            and diag["integrity"] == "ok"
            and not any(diag[key] for key in ("foreign_key_errors", "missing_files", "corrupted_files")),
            {
                "archive": str(backup),
                "restored_data_dir": str(restored_path),
                "diagnostics": diag,
                "chat_exact_match": restored_chat == saved,
            },
        )
    evidence["finished_at"] = utcnow()
    evidence["passed"] = all(c["passed"] for c in evidence["checks"])
    output.write_text(json.dumps(evidence, indent=2))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--data-dir", default=".forge")
    parser.add_argument("--output", default="docs/forge/evidence/acceptance.json")
    parser.add_argument("--restart", action="store_true")
    a = parser.parse_args()
    run(a.url, a.data_dir, a.output, a.restart)


if __name__ == "__main__":
    main()
