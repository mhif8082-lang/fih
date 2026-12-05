"""Portable CLI: python -m fih --help."""

from __future__ import annotations
import argparse, asyncio, json, os, signal, subprocess, sys, time
from pathlib import Path
import httpx, psutil
from .hardware import inspect_hardware
from .storage import Store


def parser():
    p = argparse.ArgumentParser(prog="fih", description="fih private local AI workstation")
    p.add_argument(
        "--data-dir",
        default=os.environ.get("FIH_DATA_DIR")
        or os.environ.get("FORGE_DATA_DIR")
        or str(Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "fih"),
    )
    sub = p.add_subparsers(dest="command")
    for name in ["tui", "chat", "ask", "run", "research", "math", "security"]:
        term = sub.add_parser(name, help="Native terminal " + name)
        if name in {"ask", "run", "research", "math", "security"}:
            term.add_argument("prompt", nargs="*")
        if name == "math":
            term.add_argument("--output-dir")
        if name == "security":
            term.add_argument(
                "--security-module",
                action="store_true",
                help="Opt into the experimental cybersecurity prompt; no measured quality improvement yet",
            )
        term.add_argument("--workspace", default=os.getcwd())
        term.add_argument("--access", choices=["read", "workspace", "full"])
        term.add_argument("--model")
        term.add_argument("--profile", choices=["quiet", "balanced", "maximum"])
        term.add_argument("--session", type=int)
        from .runtime import output_tokens, context_tokens

        term.add_argument(
            "--context",
            type=context_tokens,
            help="auto (grows up to 32768) or a supported token count; checked against native context and free memory",
        )
        term.add_argument("--max-steps", type=int, default=30)
        term.add_argument(
            "--timeout",
            type=float,
            default=0,
            help="Task deadline in seconds; 0 (default) runs until finished or cancelled",
        )
        term.add_argument(
            "--max-tokens",
            type=output_tokens,
            help="unlimited (default) or a positive count; model context and task timeout still apply",
        )
        term.add_argument("--json", action="store_true")
        term.add_argument("--think", action="store_true", default=None)
        term.add_argument("--reasoning", choices=["auto", "off", "on", "low", "medium", "high"])
        term.add_argument("--show-thinking", dest="show_thinking", action="store_true", default=True)
        term.add_argument("--hide-thinking", dest="show_thinking", action="store_false")
    models = sub.add_parser("models", help="Manage compatible shared local model artifacts")
    models.add_argument(
        "action",
        nargs="?",
        choices=["list", "guide", "discover", "inspect", "install", "benchmark"],
        default="list",
    )
    models.add_argument("model", nargs="?")
    models.add_argument("--json", action="store_true")
    models.add_argument("--dry-run", action="store_true")
    models.add_argument("--repetitions", type=int, default=3)
    for name, actions in [
        ("profiles", ["list"]),
        ("permissions", ["show"]),
        ("tools", ["list"]),
        ("jobs", ["list", "show", "cancel", "recover", "submit", "work"]),
        ("schedules", ["list", "show", "create", "enable", "disable", "cancel"]),
        ("prompts", ["list", "inspect"]),
    ]:
        node = sub.add_parser(name)
        node.add_argument("action", nargs="?", choices=actions, default=actions[0])
        node.add_argument("target", nargs="?")
        node.add_argument("--json", action="store_true")
        if name == "permissions":
            node.add_argument("--session", type=int)
        if name == "tools":
            node.add_argument("--access", choices=["read", "workspace", "full"])
        if name in {"jobs", "schedules"}:
            node.add_argument("--workspace", default=os.getcwd())
            node.add_argument("--access", choices=["read", "workspace", "full"], default="workspace")
            node.add_argument("--model", default="auto")
            node.add_argument("--profile", choices=["quiet", "balanced", "maximum"], default="maximum")
            node.add_argument("--once", action="store_true")
            node.add_argument("--max-steps", type=int, default=8)
            node.add_argument("--timeout", type=float, default=300)
        if name == "schedules":
            node.add_argument("--every-seconds", type=int, default=3600)
    sessions = sub.add_parser("sessions")
    sessions.add_argument(
        "action", choices=["list", "resume", "branch", "rename", "export"], nargs="?", default="list"
    )
    sessions.add_argument("session", nargs="?", type=int)
    sessions.add_argument("value", nargs="?")
    sessions.add_argument("--title")
    sessions.add_argument("--search", default="")
    sessions.add_argument("--json", action="store_true")
    sessions.add_argument("--plain", action="store_true")
    knowledge = sub.add_parser("knowledge")
    ks = knowledge.add_subparsers(dest="action", required=True)
    search = ks.add_parser("search")
    search.add_argument("query")
    search.add_argument("--project-id", type=int)
    search.add_argument("--json", action="store_true")
    imports = ks.add_parser("import")
    imports.add_argument("paths", nargs="+")
    imports.add_argument("--project-id", type=int)
    imports.add_argument("--recursive", action="store_true")
    imports.add_argument("--json", action="store_true")
    for name in ["sources", "reindex", "status"]:
        ks.add_parser(name).add_argument("--json", action="store_true")
    refresh = ks.add_parser("refresh")
    refresh.add_argument("sources", nargs="*")
    refresh.add_argument("--json", action="store_true")
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("action", choices=["list", "restore", "diff"], nargs="?", default="list")
    checkpoint.add_argument("id", nargs="?", type=int)
    checkpoint.add_argument("--session", type=int)
    checkpoint.add_argument("--json", action="store_true")
    for name, action in [("ml", "run"), ("finance", "backtest")]:
        flow = sub.add_parser(name)
        flow.add_argument("action", choices=[action])
        flow.add_argument("config")
        flow.add_argument("--output-dir")
        flow.add_argument("--json", action="store_true")
    completion = sub.add_parser("completion")
    completion.add_argument("shell", choices=["bash", "zsh"])
    for name in ["start", "serve"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--port", type=int, default=8787)
    sub.add_parser("stop")
    sub.add_parser("status")
    sub.add_parser("doctor")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--output")
    backup = sub.add_parser("backup")
    backup.add_argument("destination", nargs="?")
    restore = sub.add_parser("restore")
    restore.add_argument("archive")
    restore.add_argument("destination")
    imp = sub.add_parser("import")
    imp.add_argument("paths", nargs="+")
    imp.add_argument("--project-id", type=int)
    imp.add_argument("--recursive", action="store_true")
    sub.add_parser("reindex")
    sub.add_parser("manifest")
    sub.add_parser("schema")
    sub.add_parser("repair")
    bench = sub.add_parser("benchmark")
    bench.add_argument(
        "--models",
        nargs="+",
        default=["forge-qwen35-4b:latest", "forge-qwen35-9b:latest", "forge-coder:latest"],
    )
    bench.add_argument("--repetitions", type=int, default=3)
    profiles = sub.add_parser("benchmark-profiles")
    profiles.add_argument(
        "--models", nargs="+", default=["forge-qwen35-4b:latest", "forge-gemma4-12b:latest"]
    )
    profiles.add_argument("--repetitions", type=int, default=3)
    profiles.add_argument("--sustained", type=int, default=5)
    sub.add_parser("uninstall", help="Stop fih, preserving application data, dependencies and models")
    return p


def print_json(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def suitable_terminal():
    return (
        sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("TERM", "") not in {"", "dumb", "unknown"}
    )


async def model_command(args, store):
    from .runtime import OllamaProvider, InferenceManager
    from .hardware import resources, estimate_capacity

    provider = OllamaProvider()
    try:
        if args.action == "discover":
            from .discovery import inventory

            return inventory(Path.home(), (await provider.get("/api/tags"))["models"])
        if args.action == "install":
            if not args.model:
                raise ValueError("Provide an exact catalog ID; see forge manifest")
            from .acquire import acquire

            catalog = json.loads((Path(__file__).parent / "model_catalog.json").read_text())
            entry = next((m for m in catalog["models"] if m["id"] == args.model), None)
            if not entry:
                raise ValueError("Unknown catalog ID; see forge manifest")
            # Acquisition progress is diagnostic output; stdout remains one JSON result.
            import contextlib

            with contextlib.redirect_stdout(sys.stderr):
                return await asyncio.to_thread(acquire, store, entry, provider.url, not args.dry_run)
        models = await provider.models()
        if args.action == "guide":
            return [
                {
                    "model": m["name"],
                    "digest": m["digest"],
                    "aliases": m.get("aliases", []),
                    "reasoning": m.get("reasoning_control"),
                    **m["guide"],
                }
                for m in models
            ]
        if args.action == "list":
            sample = await asyncio.to_thread(resources, store.data_dir)
            return [
                dict(
                    m,
                    runtime="ollama",
                    capacity=estimate_capacity(m, sample),
                    evaluation="See benchmark_runs and model catalog; discovery does not prove task quality",
                )
                for m in models
            ]
        if not args.model:
            raise ValueError("Provide a model name")
        chosen = next(
            (
                m
                for m in models
                if args.model in {m["name"], m["name"].removesuffix(":latest")}
                or args.model in m.get("aliases", [])
            ),
            None,
        )
        if not chosen:
            raise ValueError("Model is not installed; use forge models discover")
        if args.action == "inspect":
            sample = await asyncio.to_thread(resources, store.data_dir)
            return {
                "model": chosen,
                "native_metadata": await provider.metadata(chosen["name"]),
                "capacity_estimates": {
                    str(n): estimate_capacity(chosen, sample, n)
                    for n in [2048, 4096, 8192, 16384, 32768, 65536, 131072]
                },
                "runtime": await provider.health(),
            }
        if not 1 <= args.repetitions <= 20:
            raise ValueError("Repetitions must be between 1 and 20")
        from .benchmarks import run_suite

        return await run_suite(
            store, InferenceManager(provider, store.data_dir), models, [chosen["name"]], args.repetitions
        )
    finally:
        await provider.close()


def management_command(args, store):
    from .console import sessions, session_record, branch_session, rename_session, permissions

    if args.command == "profiles":
        from .runtime import PROFILES

        return PROFILES
    if args.command == "permissions":
        return permissions(store, args.session)
    if args.command == "tools":
        from .host_tools import definitions

        access = args.access or store.setting("terminal_access", "workspace")
        return {"access": access, "tools": definitions(access)}
    if args.command == "prompts":
        from .prompting import list_assets, inspect_asset

        if args.action == "inspect" and not args.target:
            raise ValueError("Provide a prompt asset ID")
        return inspect_asset(args.target) if args.action == "inspect" else list_assets()
    if args.command == "schedules":
        from .schedules import Schedules

        schedules = Schedules(store)
        if args.action == "list":
            return schedules.list()
        if not args.target:
            raise ValueError("Provide an objective for create or a schedule ID")
        if args.action == "create":
            return schedules.create(
                args.target,
                args.workspace,
                args.every_seconds,
                access=args.access,
                model=args.model,
                profile=args.profile,
                max_steps=args.max_steps,
                timeout=args.timeout,
            )
        if args.action == "enable":
            return schedules.enable(int(args.target))
        if args.action in {"disable", "cancel"}:
            return schedules.disable(int(args.target), cancel=args.action == "cancel")
        return schedules.get(int(args.target))
    if args.command == "jobs":
        from .jobs import JobStore

        jobs = JobStore(store)
        if args.action == "list":
            return jobs.list()
        if args.action == "recover":
            return jobs.recover()
        if args.action == "submit":
            from .runner import enqueue

            if not args.target:
                raise ValueError("Provide the quoted task objective")
            return enqueue(
                store,
                args.target,
                args.workspace,
                args.access,
                args.model,
                args.profile,
                args.max_steps,
                args.timeout,
            )
        if args.action == "work":
            from .runner import serve

            asyncio.run(serve(store, args.once))
            return {"runner": "stopped", "queued_jobs_preserved": True}
        if not args.target:
            raise ValueError("Provide a job ID")
        return jobs.cancel(int(args.target)) if args.action == "cancel" else jobs.get(int(args.target))
    if args.command == "sessions":
        if args.action == "list":
            return sessions(store, args.search)
        if args.session is None:
            raise ValueError("Provide a session ID")
        if args.action == "branch":
            return branch_session(store, args.session, args.title or args.value)
        if args.action == "rename":
            return rename_session(store, args.session, args.title or args.value or "")
        record = session_record(store, args.session)
        if not args.value:
            raise ValueError("Provide an export destination")
        from .host_tools import HostTools

        tools = HostTools(store, record["workspace"], record["access"], args.session)
        path = tools.path(args.value)
        if path.exists():
            tools.read_file(str(path))
        tools.write_file(
            str(path),
            json.dumps(
                {"session": record, "messages": store.messages(args.session)}, indent=2, ensure_ascii=False
            ),
        )
        return {"exported": str(path), "session": args.session}
    if args.command == "checkpoint":
        if args.action == "list":
            clause = " WHERE conversation_id=?" if args.session else ""
            return store.query(
                "SELECT id,conversation_id,path,created_at,restored_at FROM file_checkpoints"
                + clause
                + " ORDER BY id DESC LIMIT 200",
                (args.session,) if args.session else (),
            )
        if args.id is None:
            raise ValueError("Provide a checkpoint ID")
        row = store.query("SELECT conversation_id FROM file_checkpoints WHERE id=?", (args.id,))
        if not row:
            raise ValueError("Checkpoint not found")
        session = args.session or row[0]["conversation_id"]
        if not session:
            raise ValueError("Checkpoint session no longer exists; inspect the backup before restoring")
        record = session_record(store, session)
        from .host_tools import HostTools

        tools = HostTools(store, record["workspace"], record["access"], session)
        if args.action == "restore":
            return tools.restore(args.id)
        from types import SimpleNamespace
        from .console import checkpoint_diff

        return {
            "checkpoint_id": args.id,
            "diff": checkpoint_diff(SimpleNamespace(store=store, tools=tools), args.id),
        }
    raise ValueError("Unsupported management command")


def _main():
    args = parser().parse_args()
    directory = Path(args.data_dir).expanduser().resolve()
    pidfile = directory / "server.json"
    if args.command is None:
        terminal = "tui" if suitable_terminal() else "chat"
        args = parser().parse_args(["--data-dir", str(directory), terminal])
    if args.command == "completion":
        print((Path(__file__).parent / "completions" / ("fih." + args.shell)).read_text())
        return
    if args.command == "sessions" and args.action == "resume":
        if args.session is None:
            raise ValueError("Provide a session ID")
        mode = "chat" if args.plain or not suitable_terminal() else "tui"
        args = parser().parse_args(
            ["--data-dir", str(directory), mode, "--session", str(args.session)]
            + (["--json"] if args.json and mode == "chat" else [])
        )
    if args.command in {"ml", "finance"} or (
        args.command == "math" and args.prompt and args.prompt[0] == "verify"
    ):
        from . import workflows

        if args.command == "math":
            if len(args.prompt) != 2:
                raise ValueError("Use forge math verify CONFIG [--output-dir PATH]")
            config = args.prompt[1]
            runner = workflows.run_math
        else:
            config = args.config
            runner = workflows.run_ml if args.command == "ml" else workflows.run_backtest
        from .workflows.managed import run_managed

        kind = "math" if args.command == "math" else ("ml" if args.command == "ml" else "finance")
        print_json(run_managed(Store(directory), kind, config, output_dir=args.output_dir))
        return
    if args.command in {"tui", "chat", "ask", "run", "research", "math", "security"}:
        from .agent import Agent
        from .console import plain

        store = Store(directory)
        if args.command == "tui" and suitable_terminal():
            from .terminal import ForgeTerminal

            agent = Agent(
                store,
                args.workspace,
                access=args.access,
                model=args.model,
                profile=args.profile,
                session=args.session,
                max_steps=args.max_steps,
                timeout=args.timeout,
                context=args.context,
            )
            if args.reasoning is not None or args.think is not None:
                from .console import set_session_metadata

                set_session_metadata(
                    agent, "reasoning", args.reasoning if args.reasoning is not None else args.think
                )
            ForgeTerminal(agent, show_thinking=args.show_thinking, max_tokens=args.max_tokens).run()
        else:
            if args.command == "tui":
                args.command = "chat"
            raise SystemExit(asyncio.run(plain(args, store)))
        return
    if args.command == "models":
        print_json(asyncio.run(model_command(args, Store(directory))))
        return
    if args.command in {
        "sessions",
        "profiles",
        "permissions",
        "tools",
        "jobs",
        "schedules",
        "prompts",
        "checkpoint",
    }:
        result = management_command(args, Store(directory))
        if args.command == "jobs" and args.action == "work":
            print(json.dumps(result, ensure_ascii=False))
        else:
            print_json(result)
        return
    if args.command == "knowledge":
        if args.action in {"refresh", "status"}:
            from .corpus import refresh, status

            store = Store(directory)
            result = (
                refresh(
                    store,
                    args.sources,
                    progress=lambda event: print(json.dumps(event), file=sys.stderr, flush=True),
                )
                if args.action == "refresh"
                else status(store)
            )
            print_json(result)
            return
        if args.action == "import":
            args.command = "import"
        elif args.action == "reindex":
            args.command = "reindex"
        elif args.action == "sources":
            print_json(
                Store(directory).query(
                    "SELECT id,filename,source_key,project_id,current_revision_id FROM documents ORDER BY id DESC LIMIT 200"
                )
            )
            return
        else:
            from .knowledge import Knowledge

            print_json(Knowledge(Store(directory)).search(args.query, project_id=args.project_id))
            return
    if args.command == "inspect":
        result = inspect_hardware(directory if directory.exists() else directory.parent)
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2))
        else:
            print_json(result)
        return
    if args.command == "restore":
        result = Store.restore(Path(args.archive), Path(args.destination))
        print_json({"restored_to": str(result.data_dir), "diagnostics": result.diagnostics()})
        return
    if args.command == "serve":
        if not 1024 <= args.port <= 65535:
            raise SystemExit("Choose a port between 1024 and 65535")
        import uvicorn
        from .app import create_app

        uvicorn.run(
            create_app(directory), host="127.0.0.1", port=args.port, log_level="info", access_log=False
        )
        return
    if args.command == "start":
        directory.mkdir(parents=True, exist_ok=True)
        if pidfile.exists():
            info = json.loads(pidfile.read_text())
            try:
                process = psutil.Process(info["pid"])
                if abs(process.create_time() - info["create_time"]) < 0.01 and "forge" in process.cmdline():
                    print(f'fih is already running at http://127.0.0.1:{info["port"]}')
                    return
            except psutil.NoSuchProcess:
                pass
        with (directory / "server.log").open("ab") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "fih",
                    "--data-dir",
                    str(directory),
                    "serve",
                    "--port",
                    str(args.port),
                ],
                cwd=Path(__file__).resolve().parent.parent,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        info = {
            "pid": child.pid,
            "create_time": psutil.Process(child.pid).create_time(),
            "port": args.port,
            "data_dir": str(directory),
        }
        pidfile.write_text(json.dumps(info))
        for _ in range(80):
            if child.poll() is not None:
                raise SystemExit(f'Server failed; inspect {directory / "server.log"}')
            try:
                response = httpx.get(f"http://127.0.0.1:{args.port}/api/health", timeout=0.5, trust_env=False)
                if response.status_code == 200:
                    print(f"fih is running at http://127.0.0.1:{args.port}")
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
        raise SystemExit(f'Server is still starting; inspect {directory / "server.log"}')
    if args.command in {"stop", "uninstall"}:
        if pidfile.exists():
            info = json.loads(pidfile.read_text())
            try:
                process = psutil.Process(info["pid"])
                if (
                    abs(process.create_time() - info["create_time"]) < 0.01
                    and "forge" in process.cmdline()
                    and "serve" in process.cmdline()
                ):
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except psutil.TimeoutExpired:
                        raise SystemExit(
                            "Server is finishing active work. Retry stop; no force-kill was performed."
                        )
            except psutil.NoSuchProcess:
                pass
            pidfile.unlink(missing_ok=True)
        print("fih stopped. All data and model weights are preserved.")
        return
    if args.command == "status":
        if not pidfile.exists():
            print_json({"running": False})
            return
        info = json.loads(pidfile.read_text())
        try:
            print_json(
                httpx.get(f'http://127.0.0.1:{info["port"]}/api/health', timeout=5, trust_env=False).json()
            )
        except httpx.HTTPError:
            print_json({"running": False})
        return
    store = Store(directory)
    if args.command == "backup":
        destination = Path(args.destination).expanduser() if args.destination else directory / "backups"
        if not args.destination:
            destination.mkdir(parents=True, exist_ok=True)
        print_json({"archive": str(store.backup(destination))})
        return
    if args.command == "schema":
        for row in store.query(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"
        ):
            print(row["sql"] + ";")
        return
    if args.command == "doctor":
        print_json(
            {
                "database": store.diagnostics(),
                "hardware": inspect_hardware(directory),
                "sandbox": bool(__import__("shutil").which("bwrap")),
            }
        )
        return
    if args.command == "repair":
        from .knowledge import Knowledge

        knowledge = Knowledge(store)
        # Rebuild derived full-text index; never rewrite user documents or model weights.
        with store.connect() as conn:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        print_json({"fts_rebuilt": True, "diagnostics": store.diagnostics()})
        return
    if args.command == "import":
        from .knowledge import Knowledge

        knowledge = Knowledge(store)
        results = []
        for selected in args.paths:
            root = Path(selected).expanduser().resolve()
            candidates = (
                list(root.rglob("*") if args.recursive else root.iterdir()) if root.is_dir() else [root]
            )
            for path in candidates:
                if path.is_symlink() or not path.is_file():
                    continue
                if not path.resolve().is_relative_to(root if root.is_dir() else root.parent):
                    continue
                if any(
                    part.startswith(".")
                    for part in path.relative_to(root if root.is_dir() else root.parent).parts
                ):
                    continue
                if path.suffix.lower() not in Knowledge.TEXT_FORMATS | {".pdf"}:
                    continue
                if path.stat().st_size > Knowledge.MAX_INPUT_BYTES:
                    results.append({"path": str(path), "error": "exceeds20MiB"})
                    continue
                results.append(
                    knowledge.ingest_bytes(
                        path.name,
                        path.read_bytes(),
                        args.project_id,
                        source_key="file:" + str(path.resolve()),
                    )
                )
        print_json(
            {
                "imports": results,
                "note": "Run reindex to add vectors. Only explicitly selected roots were inspected.",
            }
        )
        return

    async def runtime_action():
        from .runtime import OllamaProvider, InferenceManager

        provider = OllamaProvider()
        manager = InferenceManager(provider, directory)
        try:
            models = await provider.models()
            if args.command == "manifest":
                return {
                    "runtime": await provider.health(),
                    "models": models,
                    "profiles": __import__("fih.runtime", fromlist=["PROFILES"]).PROFILES,
                    "catalog": json.loads((Path(__file__).parent / "model_catalog.json").read_text()),
                    "settings": {
                        row["key"]: json.loads(row["value_json"])
                        for row in store.query("SELECT key,value_json FROM settings")
                    },
                }
            if args.command == "benchmark":
                from .benchmarks import run_suite

                return await run_suite(store, manager, models, args.models, args.repetitions)
            if args.command == "benchmark-profiles":
                from .benchmarks import run_profile_sweep

                return await run_profile_sweep(
                    store,
                    manager,
                    models,
                    args.models,
                    repetitions=args.repetitions,
                    sustained=args.sustained,
                )
            if args.command == "reindex":
                from .knowledge import Knowledge

                model = next((m for m in models if "embedding" in m.get("capabilities", [])), None)
                if not model:
                    raise ValueError("Install a local embedding model first")
                dimension = model["details"]["embedding_length"]
                loop = asyncio.get_running_loop()

                async def embed_batch(texts):
                    async with manager.slot():
                        current = next(
                            (m for m in await provider.models() if m["name"] == model["name"]), None
                        )
                        if not current or current["digest"] != model["digest"]:
                            raise ValueError(
                                "Embedding revision changed during indexing; retry with the new revision"
                            )
                        return await provider.embed(["search_document: " + t for t in texts], model["name"])

                def embedding(texts):
                    return asyncio.run_coroutine_threadsafe(embed_batch(texts), loop).result(timeout=180)

                return await asyncio.to_thread(
                    Knowledge(store).reindex, embedding, model["name"], model["digest"], dimension
                )
        finally:
            await provider.close()

    print_json(asyncio.run(runtime_action()))


def main():
    try:
        return _main()
    except (ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
        from .console import safe_display

        print(json.dumps({"error": safe_display(str(exc))}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print('{"status":"cancelled"}', file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
