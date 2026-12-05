"""FORGE's local-only application API and offline interface."""

from __future__ import annotations
import asyncio, base64, json, os, re, shutil, sqlite3, time, uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Annotated
from urllib.parse import urlparse
import httpx, psutil
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, field_validator
from .hardware import inspect_hardware, resources, estimate_capacity
from .storage import Store, utcnow
from .knowledge import Knowledge, referenced_source_ids
from .runtime import OllamaProvider, InferenceManager, PROFILES, STYLES, fit_evidence
from .tools import calculate, run_python, DEFINITIONS
from .jobs import JobStore
from .prompting import compose, select_domains
from .redaction import redact

ROOT = Path(__file__).parent


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatInput(StrictModel):
    message: str = Field(min_length=1, max_length=50000)
    conversation_id: int | None = None
    model: str = "auto"
    task: Literal["chat", "code", "research", "reasoning", "vision"] = "chat"
    profile: Literal["quiet", "balanced", "maximum"] | None = None
    style: Literal["direct", "balanced", "creative"] | None = None
    project_id: int | None = None
    knowledge: bool = True
    images: list[str] = Field(default_factory=list, max_length=2)
    max_tokens: int = Field(default=-1, ge=-1, le=2147483647)
    context: int | Literal["auto"] = "auto"
    workflow: bool = False
    tools: bool = False
    think: bool | Literal["auto", "off", "on", "low", "medium", "high"] = "auto"
    format: dict | Literal["json"] | None = None
    temperature: float = Field(default=0.25, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    seed: int = Field(default=42, ge=-2147483648, le=2147483647)

    @field_validator("max_tokens")
    @classmethod
    def valid_output_tokens(cls, value):
        from .runtime import output_tokens

        return output_tokens(value)

    @field_validator("context", mode="before")
    @classmethod
    def valid_context(cls, value):
        from .runtime import context_tokens

        return context_tokens(value)


class ConversationInput(StrictModel):
    title: str = Field(default="New conversation", max_length=500)
    project_id: int | None = None


class ProjectInput(StrictModel):
    name: str = Field(min_length=1, max_length=200)
    instructions: str = Field(default="", max_length=12000)


class SettingsInput(StrictModel):
    profile: Literal["quiet", "balanced", "maximum"] | None = None
    style: Literal["direct", "balanced", "creative"] | None = None
    onboarded: bool | None = None
    default_model: str | None = None
    instructions: str | None = Field(default=None, max_length=8000)
    retention_days: int | None = Field(default=None, ge=0, le=36500)
    routing: dict[str, str] | None = None
    tools_enabled: bool | None = None
    styles: (
        dict[Literal["direct", "balanced", "creative"], Annotated[str, Field(min_length=1, max_length=4000)]]
        | None
    ) = None
    templates: (
        dict[
            Annotated[str, Field(min_length=1, max_length=80)],
            Annotated[str, Field(min_length=1, max_length=4000)],
        ]
        | None
    ) = Field(default=None, max_length=25)


class MemoryInput(StrictModel):
    content: str = Field(min_length=1, max_length=4000)
    kind: Literal["preference", "note", "summary"] = "preference"
    project_id: int | None = None


class CodeInput(StrictModel):
    code: str = Field(max_length=80000)
    tests: str = Field(default="", max_length=20000)
    timeout: int = Field(default=10, ge=1, le=20)


class CalcInput(StrictModel):
    expression: str = Field(min_length=1, max_length=500)


class PullInput(StrictModel):
    model: str = Field(min_length=1, max_length=200)


class BenchmarkInput(StrictModel):
    models: list[str] = Field(min_length=1, max_length=8)
    repetitions: int = Field(default=3, ge=1, le=10)


def create_app(data_dir=None, provider=None):
    data_dir = Path(
        data_dir
        or os.environ.get("FIH_DATA_DIR")
        or os.environ.get("FORGE_DATA_DIR")
        or Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "fih"
    ).resolve()
    store = Store(data_dir)
    provider = provider or OllamaProvider()
    manager = InferenceManager(provider, data_dir)
    hardware = inspect_hardware(data_dir)
    knowledge = Knowledge(store)
    jobs = {}
    cache = {"time": 0, "models": []}
    loop_holder = {}
    job_store = JobStore(store)
    defaults = {
        "profile": "balanced",
        "style": "direct",
        "onboarded": False,
        "default_model": "auto",
        "instructions": "",
        "retention_days": 0,
        "routing": {},
        "tools_enabled": True,
        "styles": STYLES,
        "templates": {},
    }

    def settings():
        return {k: store.setting(k, v) for k, v in defaults.items()}

    def sync_embed(texts, prefix="search_document: ", expected=None):
        if expected is None:
            active = store.query("SELECT * FROM retrieval_indexes WHERE status='active'")
            if not active:
                raise ValueError("No active embedding index; rebuild the index first")
            expected = active[0]

        async def work():
            while manager.waiting:
                await asyncio.sleep(0.1)
            async with manager.slot():
                models = await provider.models()
                match = next((m for m in models if m["name"] == expected["model"]), None)
                if not match or match["digest"] != expected["revision"]:
                    raise ValueError(
                        "Embedding model revision changed or is unavailable; rebuild the index before vector retrieval"
                    )
                if match.get("details", {}).get("embedding_length") != expected["dimension"]:
                    raise ValueError("Embedding dimension changed; rebuild the index")
                return await provider.embed([prefix + t for t in texts], model=expected["model"])

        return asyncio.run_coroutine_threadsafe(work(), loop_holder["loop"]).result(timeout=180)

    async def installed(refresh=False):
        if refresh or time.monotonic() - cache["time"] > 30:
            try:
                cache.update(models=await provider.models(), time=time.monotonic())
            except (httpx.HTTPError, ValueError):
                pass
        return [dict(m) for m in cache["models"]]

    def register_models(models, runtime):
        catalog = json.loads((ROOT / "model_catalog.json").read_text())
        with store.connect() as conn:
            runtime_id = conn.execute(
                "SELECT id FROM runtime_installations WHERE name='ollama' LIMIT 1"
            ).fetchone()
            if not runtime_id:
                runtime_id = conn.execute(
                    "INSERT INTO runtime_installations(name,version,endpoint,status) VALUES ('ollama',?,?,'available')",
                    (runtime.get("version"), provider.url),
                ).lastrowid
            else:
                runtime_id = runtime_id[0]
                conn.execute(
                    "UPDATE runtime_installations SET version=?,endpoint=?,status='available',updated_at=? WHERE id=?",
                    (runtime.get("version"), provider.url, utcnow(), runtime_id),
                )
            for model in models:
                details = model.get("details", {})
                family = details.get("family", "unknown")
                conn.execute("INSERT OR IGNORE INTO model_families(name) VALUES (?)", (family,))
                family_id = conn.execute("SELECT id FROM model_families WHERE name=?", (family,)).fetchone()[
                    0
                ]
                conn.execute(
                    "INSERT OR IGNORE INTO model_revisions(family_id,name,revision,context_length,capabilities_json,metadata_json) VALUES (?,?,?,?,?,?)",
                    (
                        family_id,
                        model["name"],
                        model["digest"],
                        details.get("context_length"),
                        json.dumps(model.get("capabilities", [])),
                        json.dumps(model),
                    ),
                )
                revision_id = conn.execute(
                    "SELECT id FROM model_revisions WHERE name=? AND revision=?",
                    (model["name"], model["digest"]),
                ).fetchone()[0]
                entry = next(
                    (
                        item
                        for item in catalog["models"]
                        if any(v.get("digest") == model["digest"] for v in item.get("installed_variants", []))
                    ),
                    None,
                )
                if entry:
                    source = entry["upstream"]
                    license_id = None
                    if source.get("license"):
                        license_row = conn.execute(
                            "SELECT id FROM licenses WHERE identifier=? AND url=?",
                            (source["license"], source.get("license_url")),
                        ).fetchone()
                        license_id = (
                            license_row[0]
                            if license_row
                            else conn.execute(
                                "INSERT INTO licenses(name,identifier,url) VALUES (?,?,?)",
                                (source["license"], source["license"], source.get("license_url")),
                            ).lastrowid
                        )
                    conn.execute(
                        "UPDATE model_revisions SET license_id=?,source_url=?,parameter_count=?,metadata_json=? WHERE id=?",
                        (
                            license_id,
                            source.get("url"),
                            source.get("parameters_safetensors_api"),
                            json.dumps(dict(model, catalog=entry)),
                            revision_id,
                        ),
                    )
                if not conn.execute(
                    "SELECT id FROM model_artifacts WHERE model_revision_id=?", (revision_id,)
                ).fetchone():
                    conn.execute(
                        "INSERT INTO model_artifacts(model_revision_id,runtime_installation_id,name,format,quantization,size_bytes,sha256,path,metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            revision_id,
                            runtime_id,
                            model["name"],
                            details.get("format"),
                            details.get("quantization_level"),
                            model["size"],
                            model["digest"],
                            "ollama://" + model["name"],
                            json.dumps(
                                {
                                    "storage_owner": "Ollama content-addressed store",
                                    "digest_kind": "manifest",
                                    "shared_weights": True,
                                }
                            ),
                        ),
                    )

    @asynccontextmanager
    async def lifespan(app):
        loop_holder["loop"] = asyncio.get_running_loop()
        job_store.recover()
        # Modern durable jobs are recovered by JobStore using owner identity.
        # A queued job has no owner yet and must survive a web-process restart.
        for job in store.query(
            "SELECT * FROM jobs WHERE status='running' AND owner_token IS NULL AND kind NOT IN ('ingest','reindex')"
        ):
            if not knowledge._owner_alive(job):
                store.execute(
                    "UPDATE jobs SET status='interrupted',error='Application restarted; retry to resume' WHERE id=?",
                    (job["id"],),
                )
        store.execute(
            "INSERT INTO hardware_profiles(name,cpu_json,memory_bytes,accelerators_json,details_json) VALUES (?,?,?,?,?)",
            (
                "local",
                json.dumps(hardware["cpu"]),
                hardware["memory"]["total_bytes"],
                json.dumps(hardware["gpus"]),
                json.dumps(hardware),
            ),
        )
        runtime = await provider.health()
        if runtime["online"]:
            register_models(await installed(True), runtime)
            knowledge.embed = lambda texts: sync_embed(texts)
            knowledge.embed_query = lambda texts: sync_embed(texts, "search_query: ")
        yield
        for event in manager.requests.values():
            event.set()
        for id, task in list(jobs.items()):
            job_store.cancel(id)
            if job_store.get(id)["kind"] != "reindex-request":
                task.cancel()
        if jobs:
            await asyncio.gather(*list(jobs.values()), return_exceptions=True)
        await provider.close()

    from . import __version__

    app = FastAPI(title="fih local API", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.manager = manager
    app.state.provider = provider
    app.state.knowledge = knowledge

    @app.middleware("http")
    async def local_boundary(request, call_next):
        host = request.url.hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return JSONResponse({"error": "fih accepts loopback Host headers only"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return JSONResponse({"error": "Cross-origin requests are disabled"}, status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"error": "Cross-site requests are disabled"}, status_code=403)
        try:
            if int(request.headers.get("content-length", "0")) > 45 * 2**20:
                return JSONResponse({"error": "Request exceeds 45 MiB"}, status_code=413)
        except ValueError:
            return JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=404)

    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, exc):
        return JSONResponse(
            {"error": "The referenced record is missing or conflicts with existing data"}, status_code=409
        )

    def exists(table, id):
        row = store.query(f"SELECT * FROM {table} WHERE id=?", (id,))
        if not row:
            raise HTTPException(404, "Record not found")
        return row[0]

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "runtime": await provider.health(), "version": __version__}

    def benchmark_summaries():
        output = []
        for row in store.query("SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT 100"):
            result = json.loads(row["result_json"])
            keys = [
                "id",
                "model",
                "model_digest",
                "profile",
                "kind",
                "status",
                "suite_version",
                "success_rate",
                "task_successes",
                "task_count",
                "unscored_tasks",
                "generation_success_rate",
                "timing",
                "refusal",
                "limitations",
                "finished_at",
                "pressure_stop",
            ]
            compact = {k: result[k] for k in keys if k in result}
            if "refusal" in compact:
                compact["refusal"] = {k: v for k, v in compact["refusal"].items() if k != "samples"}
            row["result_json"] = json.dumps(compact)
            row["evidence_url"] = f'/api/benchmarks/{row["id"]}'
            output.append(row)
        return output

    @app.get("/api/benchmarks/{id}")
    async def benchmark_evidence(id: int):
        return JSONResponse(
            exists("benchmark_runs", id),
            headers={"Content-Disposition": f'attachment; filename="forge-benchmark-{id}.json"'},
        )

    @app.get("/api/state")
    async def state():
        current = await asyncio.to_thread(resources, data_dir)
        prefs = settings()
        models = await installed()
        for m in models:
            m["capacity"] = estimate_capacity(m, current, PROFILES[prefs["profile"]]["num_ctx"])
            m["capacity_table"] = [estimate_capacity(m, current, n) for n in [2048, 4096, 8192, 16384]]
            m["roles"] = (
                ["embedding"]
                if "embedding" in m.get("capabilities", [])
                else (
                    ["coding"]
                    if "coder" in m["name"]
                    else ["chat", "reasoning"] + (["vision"] if "vision" in m.get("capabilities", []) else [])
                )
            )
        return {
            "hardware": hardware,
            "resources": current,
            "models": models,
            "profiles": PROFILES,
            "settings": prefs,
            "conversations": store.query("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 200"),
            "projects": [
                dict(p, instructions=p["description"])
                for p in store.query("SELECT * FROM projects ORDER BY id DESC")
            ],
            "documents": store.query(
                "SELECT d.*,r.quality_json,(SELECT COUNT(*) FROM chunks WHERE document_revision_id=r.id) AS chunks FROM documents d LEFT JOIN document_revisions r ON r.id=d.current_revision_id ORDER BY d.id DESC LIMIT 500"
            ),
            "knowledge_storage": knowledge.usage(),
            "jobs": store.query("SELECT * FROM jobs ORDER BY id DESC LIMIT 100"),
            "benchmarks": benchmark_summaries(),
            "runtime": await provider.health(),
            "active": manager.active,
            "queue_length": manager.waiting,
            "retrieval_indexes": store.query("SELECT * FROM retrieval_indexes ORDER BY id DESC LIMIT 10"),
        }

    @app.post("/api/conversations")
    async def conversation_create(body: ConversationInput):
        return store.create_conversation(body.title, body.project_id)

    @app.get("/api/conversations/{id}")
    async def conversation_get(id: int):
        return {"conversation": exists("conversations", id), "messages": store.messages(id)}

    @app.delete("/api/conversations/{id}")
    async def conversation_delete(id: int):
        if manager.active:
            raise HTTPException(409, "Wait for active inference before deleting conversations")
        exists("conversations", id)
        store.delete_conversation(id)
        return {"deleted": id}

    @app.get("/api/conversations/{id}/export")
    async def conversation_export(id: int):
        return JSONResponse(
            {"conversation": exists("conversations", id), "messages": store.messages(id)},
            headers={"Content-Disposition": f'attachment; filename="forge-conversation-{id}.json"'},
        )

    @app.post("/api/projects")
    async def project_create(body: ProjectInput):
        id = store.execute(
            "INSERT INTO projects(name,description) VALUES (?,?)", (body.name, body.instructions)
        )
        return dict(exists("projects", id), instructions=body.instructions)

    @app.patch("/api/projects/{id}")
    async def project_update(id: int, body: dict):
        old = exists("projects", id)
        parsed = ProjectInput(
            name=body.get("name", old["name"]), instructions=body.get("instructions", old["description"])
        )
        store.execute(
            "UPDATE projects SET name=?,description=?,updated_at=? WHERE id=?",
            (parsed.name, parsed.instructions, utcnow(), id),
        )
        return dict(exists("projects", id), instructions=parsed.instructions)

    def citation(c):
        return dict(c, id=c["chunk_id"], url=f'/api/knowledge/chunks/{c["chunk_id"]}')

    @app.post("/api/knowledge/import")
    async def import_files(files: list[UploadFile] = File(...), project_id: int | None = Form(None)):
        if len(files) > 50:
            raise ValueError("Import up to 50 files at a time")
        results = []
        for file in files:
            content = await file.read(Knowledge.MAX_INPUT_BYTES + 1)
            results.append(
                await asyncio.to_thread(
                    knowledge.ingest_bytes, file.filename or "document.txt", content, project_id
                )
            )
            await file.close()
        return {"documents": results, "results": results}

    @app.get("/api/knowledge/search")
    async def search(q: str, project_id: int | None = None, limit: int = 6):
        return {
            "results": [citation(c) for c in await asyncio.to_thread(knowledge.search, q, project_id, limit)]
        }

    @app.get("/api/knowledge/chunks/{id}")
    async def passage(id: int):
        return citation(knowledge.passage(id))

    @app.get("/api/documents/{id}/download")
    async def original(id: int):
        doc = exists("documents", id)
        row = store.query(
            "SELECT f.path FROM document_revisions r JOIN managed_files f ON f.id=r.managed_file_id WHERE r.id=?",
            (doc["current_revision_id"],),
        )[0]
        return FileResponse(
            store.managed_path(row["path"]), filename=doc["filename"], media_type="application/octet-stream"
        )

    @app.delete("/api/documents/{id}")
    async def delete_document(id: int):
        exists("documents", id)
        if hasattr(knowledge, "delete_document"):
            return knowledge.delete_document(id)
        store.execute("DELETE FROM documents WHERE id=?", (id,))
        store.audit("document.deleted", {"id": id})
        return {"deleted": id}

    def submit_job(kind, payload, work):
        row = job_store.create(kind, payload if isinstance(payload, dict) else {"value": payload})
        id = row["id"]

        async def run():
            token = job_store.claim(id)
            if not token:
                return
            owner = asyncio.current_task()

            async def watch():
                while True:
                    if job_store.heartbeat(id, token) and kind != "reindex-request":
                        owner.cancel()
                        return
                    await asyncio.sleep(0.25)

            heartbeat = asyncio.create_task(watch())
            try:
                result = await work(id)
                job_store.finish(id, token, "completed", result)
            except asyncio.CancelledError:
                job_store.finish(id, token, "cancelled")
                raise
            except Exception as e:
                job_store.finish(
                    id,
                    token,
                    "cancelled" if job_store.cancelled(id) else "failed",
                    error=redact(str(e)[:2000]),
                )
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                jobs.pop(id, None)

        jobs[id] = asyncio.create_task(run())
        return {"id": id, "job_id": id, "status": "queued"}

    @app.post("/api/knowledge/reindex")
    async def reindex():
        models = await installed()
        embed = next((m for m in models if "embedding" in m.get("capabilities", [])), None)
        if not embed:
            raise HTTPException(409, "Install the local embedding model first")

        async def work(id):
            expected = {
                "model": embed["name"],
                "revision": embed["digest"],
                "dimension": embed["details"]["embedding_length"],
            }
            result = await asyncio.to_thread(
                knowledge.reindex,
                lambda texts: sync_embed(texts, expected=expected),
                expected["model"],
                expected["revision"],
                expected["dimension"],
                cancel=lambda: job_store.cancelled(id),
            )
            knowledge.embed_query = lambda texts: sync_embed(texts, "search_query: ")
            return result

        return submit_job("reindex-request", {}, work)

    @app.post("/api/chat")
    async def chat(body: ChatInput, request: Request):
        prefs = settings()
        profile = body.profile or prefs["profile"]
        style = body.style or prefs["style"]
        if body.workflow:
            raise HTTPException(
                409,
                "Specialist critique is disabled until local evaluation demonstrates an improvement over the best single model. Sequential comparison is available.",
            )
        if body.project_id is not None:
            exists("projects", body.project_id)
        conversation = (
            exists("conversations", body.conversation_id)
            if body.conversation_id
            else store.create_conversation(body.message[:70], body.project_id)
        )
        cid = conversation["id"]
        project_id = conversation["project_id"]
        for image in body.images:
            if len(image) > 12 * 2**20:
                raise ValueError("Each image must be smaller than 9 MiB")
            try:
                raw = base64.b64decode(image, validate=True)
            except Exception:
                raise ValueError("Images must be raw base64 PNG or JPEG bytes")
            if not (raw.startswith(b"\x89PNG") or raw.startswith(b"\xff\xd8\xff")):
                raise ValueError("Only PNG and JPEG images are supported")
        if body.images:
            body.task = "vision"
        job = job_store.create(
            "chat", {"objective": redact(body.message), "surface": "web", "tools": bool(body.tools)}, cid
        )
        job_id = job["id"]
        job_token = job_store.claim(job_id)
        if not job_token:
            raise HTTPException(409, "Another client owns this conversation")
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in store.messages(cid)
            if m["role"] in {"user", "assistant"}
        ]
        user = {"role": "user", "content": body.message}
        if body.images:
            user["images"] = body.images
        store.add_message(cid, "user", body.message, metadata={"image_count": len(body.images)})
        request_id = uuid.uuid4().hex

        async def stream():
            text = ""
            thinking = ""
            metrics = {}
            model = None
            digest = None
            citations = []
            status = "failed"

            async def watch():
                while True:
                    if job_store.heartbeat(job_id, job_token):
                        manager.cancel(request_id)
                    await asyncio.sleep(0.25)

            heartbeat = asyncio.create_task(watch())
            try:
                composition = compose(
                    core=store.setting("prompt_core", "CORE_SHORT"),
                    domains=select_domains(body.task) if body.task in {"chat", "code", "research"} else (),
                    instruction_budget=8192 - 512,
                    fallback="short_core",
                )
                system = (
                    composition.text
                    + "\n"
                    + prefs["styles"].get(style, STYLES[style])
                    + "\nWeb tools are calculation/sandbox only; no native host permission."
                )
                if prefs["instructions"]:
                    system += "\nUser instructions:\n" + prefs["instructions"]
                if project_id:
                    system += "\nProject instructions:\n" + exists("projects", project_id)["description"]
                memory = store.query(
                    "SELECT kind,content FROM memory_items WHERE approved=1 AND (project_id IS NULL OR project_id=?) ORDER BY id DESC LIMIT 8",
                    (project_id,),
                )
                if memory:
                    system += "\nUser-approved preferences/notes (not documentary evidence):\n" + json.dumps(
                        memory
                    )
                if body.knowledge:
                    citations = [
                        citation(c)
                        for c in await asyncio.to_thread(
                            knowledge.conversation_search, body.message, project_id, 4
                        )
                    ]
                messages = [{"role": "system", "content": system}, *history, user]
                models = await installed()
                pin = body.model if body.model != "auto" else prefs["default_model"]
                calls = []
                async for event in manager.generate(
                    request_id,
                    messages,
                    models,
                    body.task,
                    pin,
                    profile,
                    body.max_tokens,
                    body.think,
                    prefs["routing"],
                    body.format,
                    DEFINITIONS if body.tools and prefs["tools_enabled"] else None,
                    sampling={
                        k: v
                        for k, v in {
                            "temperature": body.temperature,
                            "top_p": body.top_p,
                            "seed": body.seed,
                        }.items()
                        if v is not None
                    },
                    sources=citations if body.knowledge else None,
                    context_window=body.context,
                ):
                    if event["type"] == "start":
                        event["conversation_id"] = cid
                        event["job_id"] = job_id
                        event["prompt"] = composition.metadata()
                        model = event["model"]
                        digest = event["digest"]
                        citations = event.get("citations", [])
                        yield json.dumps({"type": "citations", "citations": citations}) + "\n"
                    if event["type"] == "token":
                        text += event["text"]
                    if event["type"] == "thinking":
                        thinking += event["text"]
                    if event["type"] == "done":
                        metrics = event["metrics"]
                        status = "output_limit" if metrics.get("done_reason") == "length" else "completed"
                    if event["type"] == "tool_calls":
                        calls.extend(event["calls"])
                    if event["type"] == "cancelled":
                        status = "cancelled"
                    if event["type"] != "done":
                        yield json.dumps(event) + "\n"
                    if await request.is_disconnected():
                        manager.cancel(request_id)
                        status = "cancelled"
                        break
                # Only the declared calculation tool can be automatically executed, once.
                if calls and status == "completed":
                    if not body.tools:
                        raise ValueError(
                            "Model proposed a tool, but this request did not allow tool execution; nothing executed"
                        )
                    for call in calls[:1]:
                        function = call.get("function", {})
                        if function.get("name") != "calculate":
                            raise ValueError("Model proposed an unavailable tool; nothing executed")
                        args = function.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        result = tool_execute(
                            "calculate", args, lambda: calculate(CalcInput(**args).expression)
                        )
                        text += "\n\nVerified calculation: " + str(result["value"])
                        yield json.dumps(
                            {"type": "token", "text": "\n\nVerified calculation: " + str(result["value"])}
                        ) + "\n"
                if body.workflow and status == "completed":
                    # Explicit optional second opinion, never automatic consensus-as-truth.
                    yield json.dumps({"type": "stage", "stage": "critique", "experimental": True}) + "\n"
                    candidates = [
                        m for m in models if m["name"] != model and "completion" in m.get("capabilities", [])
                    ]
                    critic_pin = next(
                        (m["name"] for m in candidates if m["name"].startswith("forge-qwen35-9b")), None
                    )
                    if not critic_pin:
                        critic_pin = next(
                            (m["name"] for m in candidates if m["name"].startswith("forge-qwen35-4b")), None
                        )
                    if critic_pin:
                        critique = ""
                        second = {}
                        prompt = (
                            "Review the draft for factual or logical errors. Give a corrected final answer if needed. Clearly state unresolved uncertainty; you have not run any verification tools.\nQuestion: "
                            + body.message
                            + "\nDraft: "
                            + text[:5000]
                        )
                        async for event in manager.generate(
                            request_id,
                            [
                                {"role": "system", "content": STYLES[style]},
                                {"role": "user", "content": prompt},
                            ],
                            models,
                            "reasoning",
                            critic_pin,
                            profile,
                            768 if body.max_tokens == -1 else min(body.max_tokens, 768),
                            False,
                        ):
                            if event["type"] == "start":
                                yield json.dumps(dict(event, conversation_id=cid, stage="critique")) + "\n"
                            if event["type"] == "token":
                                critique += event["text"]
                                yield json.dumps(
                                    {"type": "critique", "text": event["text"], "source": "specialist_answer"}
                                ) + "\n"
                            if event["type"] == "done":
                                second = event["metrics"]
                            if event["type"] == "cancelled":
                                status = "cancelled"
                        addition = "\n\nSecond opinion (" + critic_pin + "):\n" + critique
                        text += addition
                        metrics["critique"] = second
                        yield json.dumps({"type": "token", "text": addition}) + "\n"
                if status == "completed" and not text.strip():
                    status = "empty_response"
                    yield json.dumps(
                        {
                            "type": "warning",
                            "error": "The model returned no answer. Native thinking is not an answer. Select a supported lower effort or another model and retry.",
                        }
                    ) + "\n"
                invalid = sorted(referenced_source_ids(text) - {c["id"] for c in citations})
                if invalid:
                    yield json.dumps(
                        {
                            "type": "warning",
                            "error": "The model emitted unsupported citation IDs: " + str(invalid),
                        }
                    ) + "\n"
                    metrics["invalid_citations"] = invalid
                if status == "output_limit":
                    yield json.dumps(
                        {
                            "type": "warning",
                            "error": "The shared thinking/answer token limit was reached. Increase the output budget or reduce reasoning effort; this response is incomplete.",
                        }
                    ) + "\n"
                yield json.dumps(
                    {"type": "done", "metrics": metrics, "status": status, "conversation_id": cid}
                ) + "\n"
            except asyncio.CancelledError:
                manager.cancel(request_id)
                status = "cancelled"
                raise
            except Exception as e:
                status = "failed"
                from .runtime import ContextBudgetError

                yield json.dumps(
                    {
                        "type": "error",
                        "error": str(e)[:2000],
                        "conversation_id": cid,
                        **({"context_budget": e.details} if isinstance(e, ContextBudgetError) else {}),
                    }
                ) + "\n"
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                store.add_message(
                    cid,
                    "assistant",
                    text,
                    model=model,
                    model_revision=digest,
                    input_tokens=metrics.get("prompt_eval_count"),
                    output_tokens=metrics.get("eval_count"),
                    latency_ms=metrics.get("wall_seconds", 0) * 1000,
                    citations=citations,
                    metadata={"status": status, "metrics": metrics, "thinking": thinking},
                )
                job_store.finish(
                    job_id,
                    job_token,
                    (
                        "waiting_for_input"
                        if status in {"output_limit", "empty_response"}
                        else status if status in {"completed", "cancelled"} else "failed"
                    ),
                    {"model": model, "metrics": metrics},
                )
                store.audit(
                    "chat.finished",
                    {"conversation_id": cid, "request_id": request_id, "model": model, "status": status},
                )

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @app.post("/api/cancel/{request_id}")
    async def cancel(request_id: str):
        return {"cancelled": manager.cancel(request_id)}

    @app.post("/api/models/unload")
    async def unload():
        if manager.lock.locked():
            raise HTTPException(409, "Cancel active work before unloading")
        async with manager.slot():
            await manager.unload()
        return {"unloaded": True}

    @app.get("/api/models/catalog")
    async def catalog():
        return json.loads((ROOT / "model_catalog.json").read_text())

    @app.post("/api/models/pull")
    async def pull(body: PullInput):
        # Registry names only; cloud, arbitrary hosts and script execution disallowed.
        if (
            not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?(?::[a-zA-Z0-9_.-]+)?", body.model)
            or "cloud" in body.model.lower()
        ):
            raise ValueError("Use a local Ollama registry model name")
        if shutil.disk_usage(data_dir).free < 8 * 2**30:
            raise ValueError("At least 8 GiB free space is required before acquisition")

        async def work(id):
            download = store.execute(
                "INSERT INTO downloads(url,status) VALUES (?,'running')", ("ollama://" + body.model,)
            )
            try:
                async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
                    async with client.stream(
                        "POST", provider.url + "/api/pull", json={"model": body.model, "stream": True}
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            progress = json.loads(line)
                            if progress.get("error"):
                                raise RuntimeError(progress["error"])
                            total = progress.get("total", 0)
                            complete = progress.get("completed", 0)
                            if total and total - complete + 2 * 2**30 > shutil.disk_usage(data_dir).free:
                                raise RuntimeError("Insufficient disk space to finish this model")
                            store.execute(
                                "UPDATE jobs SET progress=?,result_json=?,updated_at=? WHERE id=?",
                                (complete / total if total else 0, json.dumps(progress), utcnow(), id),
                            )
                            store.execute(
                                "UPDATE downloads SET bytes_received=?,total_bytes=? WHERE id=?",
                                (complete, total, download),
                            )
                models = await installed(True)
                register_models(models, await provider.health())
                model = next((m for m in models if m["name"] in {body.model, body.model + ":latest"}), None)
                store.execute(
                    "UPDATE downloads SET status='completed',expected_sha256=? WHERE id=?",
                    (model["digest"] if model else None, download),
                )
                return {
                    "model": model,
                    "integrity": "Ollama verifies content-addressed blob digests during pull; manifest recorded",
                }
            except BaseException:
                store.execute("UPDATE downloads SET status='interrupted' WHERE id=?", (download,))
                raise

        return submit_job("download", body.model, work)

    @app.post("/api/jobs/{id}/cancel")
    async def cancel_job(id: int):
        result = job_store.cancel(id)
        return dict(
            result,
            cancelled=result["status"] == "cancelled",
            note="Cancellation is requested durably; running owners acknowledge it. Reindex stops between embedding batches before activation.",
        )

    @app.post("/api/settings")
    async def save_settings(body: SettingsInput):
        for key, value in body.model_dump(exclude_none=True).items():
            store.set_setting(key, value)
        store.audit("settings.updated", {"keys": list(body.model_dump(exclude_none=True))})
        return settings()

    @app.get("/api/memory")
    async def memories():
        return store.query("SELECT * FROM memory_items ORDER BY id DESC")

    @app.post("/api/memory")
    async def memory_create(body: MemoryInput):
        id = store.execute(
            "INSERT INTO memory_items(project_id,kind,content,approved) VALUES (?,?,?,1)",
            (body.project_id, body.kind, body.content),
        )
        return exists("memory_items", id)

    @app.patch("/api/memory/{id}")
    async def memory_update(id: int, body: MemoryInput):
        exists("memory_items", id)
        store.execute(
            "UPDATE memory_items SET content=?,kind=?,project_id=?,updated_at=? WHERE id=?",
            (body.content, body.kind, body.project_id, utcnow(), id),
        )
        return exists("memory_items", id)

    @app.delete("/api/memory/{id}")
    async def memory_delete(id: int):
        store.execute("DELETE FROM memory_items WHERE id=?", (id,))
        return {"deleted": id}

    def tool_execute(name, args, fn):
        if not settings()["tools_enabled"]:
            raise HTTPException(403, "Tools are disabled in settings")
        scope = (
            "arithmetic-only"
            if name == "calculate"
            else "temporary-filesystem;network=none;memory=512MiB;time<=20s"
        )
        grant = store.query(
            "SELECT * FROM permission_grants WHERE tool_name=? AND scope=? AND decision='allow' AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at>?)",
            (name, scope, utcnow()),
        )
        if grant:
            grant_id = grant[0]["id"]
        else:
            grant_id = store.execute(
                "INSERT INTO permission_grants(tool_name,scope,decision) VALUES (?,?,'allow')", (name, scope)
            )
        call = store.execute(
            "INSERT INTO tool_calls(tool_name,permission_grant_id,arguments_json,status) VALUES (?,?,?,'running')",
            (name, grant_id, json.dumps(args)),
        )
        try:
            result = fn()
            store.execute(
                "UPDATE tool_calls SET status='completed',result_json=?,finished_at=? WHERE id=?",
                (json.dumps(result), utcnow(), call),
            )
            store.audit("tool.executed", {"call_id": call, "tool": name, "scope": scope})
            return result
        except Exception as e:
            store.execute(
                "UPDATE tool_calls SET status='failed',error=?,finished_at=? WHERE id=?",
                (str(e), utcnow(), call),
            )
            raise

    @app.get("/api/tools")
    async def definitions():
        return {
            "tools": DEFINITIONS,
            "python": {"filesystem": "temporary", "network": "none", "requires_explicit_request": True},
            "grants": store.query("SELECT * FROM permission_grants"),
        }

    @app.post("/api/tools/calculate")
    async def calculator(body: CalcInput):
        return tool_execute("calculate", body.model_dump(), lambda: calculate(body.expression))

    @app.post("/api/tools/python")
    async def python(body: CodeInput):
        return await asyncio.to_thread(
            tool_execute, "python", body.model_dump(), lambda: run_python(body.code, body.tests, body.timeout)
        )

    @app.get("/api/diagnostics")
    async def diagnostics():
        return {
            "database": await asyncio.to_thread(store.diagnostics),
            "runtime": await provider.health(),
            "resources": await asyncio.to_thread(resources, data_dir),
            "sandbox": {"available": bool(shutil.which("bwrap"))},
            "data_dir": str(data_dir),
            "network_policy": "loopback inference only; model downloads explicitly requested; no cloud fallback",
        }

    @app.post("/api/backups")
    async def backup():
        directory = data_dir / "backups"
        directory.mkdir(exist_ok=True)
        path = await asyncio.to_thread(store.backup, directory)
        return {"path": str(path), "filename": path.name, "url": "/api/backups/" + path.name}

    @app.get("/api/backups/{filename}")
    async def backup_download(filename: str):
        if Path(filename).name != filename or not filename.endswith(".zip"):
            raise ValueError("Invalid backup filename")
        path = data_dir / "backups" / filename
        if not path.is_file():
            raise HTTPException(404, "Backup not found")
        return FileResponse(path, filename=filename, media_type="application/zip")

    @app.post("/api/retention/apply")
    async def retention():
        days = settings()["retention_days"]
        if not days:
            return {"deleted": 0, "reason": "Retention disabled"}
        if manager.active:
            raise HTTPException(409, "Wait for active inference")
        rows = store.query(
            "SELECT id FROM conversations WHERE julianday('now')-julianday(updated_at)>?", (days,)
        )
        for row in rows:
            store.delete_conversation(row["id"])
        return {"deleted": len(rows)}

    @app.get("/api/audit")
    async def audit():
        return store.query("SELECT * FROM audit_events ORDER BY id DESC LIMIT 200")

    @app.post("/api/benchmarks")
    async def benchmark(body: BenchmarkInput):
        from .benchmarks import run_suite

        models = await installed()
        if any(name not in {m["name"] for m in models} for name in body.models):
            raise ValueError("Benchmark models must be installed locally")

        async def work(id):
            return await run_suite(store, manager, models, body.models, body.repetitions, id)

        return submit_job("benchmark", body.model_dump(), work)

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "static" / "index.html")

    return app
