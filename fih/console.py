"""Terminal commands shared by the TUI, plain console and scriptable CLI."""

from __future__ import annotations
import asyncio
import difflib
import json
import shlex
import signal
import sys
from pathlib import Path
from .agent import Agent, terminal_text
from .hardware import resources
from .knowledge import Knowledge
from .storage import utcnow

COMMANDS = [
    "/help",
    "/models",
    "/model",
    "/profiles",
    "/profile",
    "/access",
    "/permissions",
    "/tools",
    "/workspace",
    "/sessions",
    "/resume",
    "/new",
    "/rename",
    "/branch",
    "/project",
    "/context",
    "/compact",
    "/prompts",
    "/reasoning",
    "/budget",
    "/search",
    "/sources",
    "/import",
    "/reindex",
    "/jobs",
    "/job",
    "/schedules",
    "/doctor",
    "/resources",
    "/checkpoints",
    "/diff",
    "/restore",
    "/backup",
    "/export",
    "/approvals",
    "/seed",
    "/cancel",
    "/stop",
    "/quit",
]
HELP = """fih terminal commands
/models · /model NAME|auto        Inspect models or pin a local artifact
/profiles · /profile quiet|balanced|maximum
/access read|workspace|full       Change native tool scope through user input
/permissions · /tools · /workspace PATH
/sessions [SEARCH] · /resume ID · /new
/rename TITLE · /branch [TITLE] · /project [ID|none|create NAME]
/context [auto|TOKENS]  Inspect or set context capacity; Auto grows up to 32K
/compact FACTUAL_SUMMARY  Preserve exact history and summarize completed work
/prompts [ASSET_ID] · /reasoning auto|off|on|low|medium|high
/budget [unlimited|auto|TOKENS]  Set generation length; unlimited is the default
/prompts use CORE_SHORT|CORE_STANDARD TASK [agent]  Select a bounded composition
/search QUERY · /sources · /import FILE · /reindex
/jobs · /job ID [cancel] · /doctor · /resources
/schedules [show|enable|disable|cancel ID]  Configure new objectives with forge schedules create
/checkpoints · /diff ID · /restore ID
/backup [PATH] · /export PATH
/seed [random|N]  Vary or pin sampling · /approvals [on|off]  Ask before shell/workflow/outside-workspace writes in full access
/cancel · /stop · /quit
!COMMAND  Explicit shell execution in the displayed access scope.
Enter sends; Shift+Enter or Ctrl+J inserts a newline. Alt+Up/Down recalls input.
Tab completes slash commands. Ctrl+K opens commands, F3 models, F4 settings, Ctrl+O sessions.
F2 opens tool/thinking activity. Ctrl+Y copies the last answer; Ctrl+E exports the session.
F6 opens every page of the full answer. Left/Right page details; Escape closes them.
Full access uses your OS account, without sudo. Shell changes have no automatic checkpoint.
forge ask is conversation only; forge run enables the bounded native agent.
"""


def as_json(value):
    return json.dumps(value, indent=2, ensure_ascii=False)


def safe_display(text):
    """Never render terminal controls or common inline credential assignments."""
    try:
        from .redaction import redact

        text = redact(str(text))
    except ImportError:
        import re

        text = re.sub(
            r"(?i)((?:api[_-]?key|access[_-]?token|password|secret)\s*[=:]\s*)[^\s,;]+",
            r"\1[REDACTED]",
            str(text),
        )
    return terminal_text(text)


def sessions(store, search="", limit=50):
    pattern = "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    return store.query(
        """SELECT c.id,c.title,c.project_id,c.updated_at,t.model,t.access,t.workspace,t.profile,
        (SELECT substr(content,1,160) FROM messages WHERE conversation_id=c.id AND content LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT 1) AS matching_excerpt
        FROM conversations c JOIN terminal_sessions t ON t.conversation_id=c.id
        WHERE c.title LIKE ? ESCAPE '\\' OR EXISTS(SELECT 1 FROM messages m WHERE m.conversation_id=c.id AND m.content LIKE ? ESCAPE '\\')
        ORDER BY c.updated_at DESC LIMIT ?""",
        (pattern, pattern, pattern, max(1, min(limit, 200))),
    )


def session_record(store, session):
    rows = store.query(
        "SELECT c.*,t.workspace,t.access,t.model,t.profile,t.max_steps,t.metadata_json FROM conversations c JOIN terminal_sessions t ON t.conversation_id=c.id WHERE c.id=?",
        (session,),
    )
    if not rows:
        raise ValueError("Terminal session not found")
    return rows[0]


def rename_session(store, session, title):
    session_record(store, session)
    title = title.strip()
    if not title or len(title) > 500:
        raise ValueError("Title must contain 1–500 characters")
    store.execute("UPDATE conversations SET title=?,updated_at=? WHERE id=?", (title, utcnow(), session))
    return {"id": session, "title": title}


def branch_session(store, session, title=None):
    """Copy a transactionally consistent transcript, including native tool metadata."""
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT c.*,t.workspace,t.access,t.model,t.profile,t.max_steps,t.metadata_json FROM conversations c JOIN terminal_sessions t ON t.conversation_id=c.id WHERE c.id=?",
            (session,),
        ).fetchone()
        if row is None:
            raise ValueError("Terminal session not found")
        title = (title or row["title"] + " · branch").strip()
        if not title or len(title) > 500:
            raise ValueError("Title must contain 1–500 characters")
        target = conn.execute(
            "INSERT INTO conversations(title,project_id) VALUES (?,?)", (title, row["project_id"])
        ).lastrowid
        metadata = json.loads(row["metadata_json"])
        metadata["branch_source"] = {"session_id": session, "created_at": utcnow()}
        # Message IDs change in the branch, so a provenance summary must be remapped.
        mapping = {}
        columns = "role,content,model,model_revision,configuration_id,input_tokens,output_tokens,latency_ms,citations_json,metadata_json,created_at"
        for message in conn.execute(
            "SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (session,)
        ).fetchall():
            new = conn.execute(
                f'INSERT INTO messages(conversation_id,{columns}) VALUES ({",".join("?" for _ in range(12))})',
                [target, *[message[name] for name in columns.split(",")]],
            ).lastrowid
            mapping[message["id"]] = new
        if "context_summary" in metadata:
            summary = metadata["context_summary"]
            summary["through_message_id"] = mapping.get(summary.get("through_message_id"), 0)
            summary["source_message_ids"] = [
                mapping[i] for i in summary.get("source_message_ids", []) if i in mapping
            ]
        conn.execute(
            "INSERT INTO terminal_sessions(conversation_id,workspace,access,model,profile,max_steps,metadata_json,updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                target,
                row["workspace"],
                row["access"],
                row["model"],
                row["profile"],
                row["max_steps"],
                json.dumps(metadata),
                utcnow(),
            ),
        )
    store.audit("terminal.session_branched", {"source": session, "target": target})
    return session_record(store, target)


def permissions(store, session=None):
    current = session_record(store, session) if session else None
    return {
        "effective_access": current["access"] if current else store.setting("terminal_access", "workspace"),
        "workspace": current["workspace"] if current else None,
        "modes": {
            "read": "Inspect permitted files; no execution or writes",
            "workspace": "Filesystem-scoped file tools; bubblewrap shell without network",
            "full": "Current OS user filesystem, process and network access; no elevation",
        },
        "grants": store.query(
            "SELECT id,tool_name,scope,decision,expires_at,revoked_at FROM permission_grants WHERE revoked_at IS NULL ORDER BY id DESC LIMIT 100"
        ),
    }


def checkpoint_diff(agent, checkpoint_id):
    rows = agent.store.query("SELECT * FROM file_checkpoints WHERE id=?", (checkpoint_id,))
    if not rows:
        raise ValueError("Checkpoint not found")
    row = rows[0]
    path = agent.tools.path(row["path"])
    if path.exists() and (not path.is_file() or path.stat().st_size > 2**20):
        raise ValueError("Current file exceeds the 1 MiB diff limit")
    before = (row["before_blob"] or b"").decode(errors="replace")
    after = path.read_text(errors="replace") if path.exists() else ""
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            fromfile=f"checkpoint:{checkpoint_id}",
            tofile=str(path),
        )
    )
    return diff[:65536] + ("\n[Diff excerpt limited to 64 KiB]" if len(diff) > 65536 else "")


def set_session_metadata(agent, key, value):
    with agent.store.connect() as conn:
        row = conn.execute(
            "SELECT metadata_json FROM terminal_sessions WHERE conversation_id=?", (agent.session,)
        ).fetchone()
        metadata = json.loads(row[0])
        metadata[key] = value
        conn.execute(
            "UPDATE terminal_sessions SET metadata_json=?,updated_at=? WHERE conversation_id=?",
            (json.dumps(metadata), utcnow(), agent.session),
        )


async def command(agent, line):
    parts = shlex.split(line)
    if not parts:
        return ""
    name = parts[0]
    arg = line.partition(" ")[2].strip()
    if name == "/help":
        return HELP
    if name in {"/cancel", "/stop"}:
        agent.cancel()
        return "Cancellation requested"
    if agent.busy:
        raise ValueError("Cancel or wait for the running task before changing the session")
    if name == "/models":
        models = await agent.provider.models()
        if arg.startswith("inspect"):
            target = arg.removeprefix("inspect").strip() or agent.model
            chosen = next(
                (
                    m
                    for m in models
                    if target in {m["name"], m["name"].removesuffix(":latest")}
                    or target in m.get("aliases", [])
                ),
                None,
            )
            if not chosen:
                raise ValueError("Provide an installed model name: /models inspect MODEL")
            return as_json(chosen)
        return as_json(
            [
                {"model": m["name"], "reasoning": m.get("reasoning_control"), **m.get("guide", {})}
                for m in models
            ]
            if arg == "guide"
            else models
        )
    if name == "/profiles":
        from .runtime import PROFILES

        return as_json(PROFILES)
    if name == "/permissions":
        return as_json(permissions(agent.store, agent.session))
    if name == "/tools":
        from .host_tools import definitions

        return as_json(definitions(agent.access))
    if name in {"/model", "/access", "/profile", "/workspace"}:
        if not arg:
            raise ValueError("Provide a value; use /help")
        field = name[1:]
        old = getattr(agent, field)
        if field == "model" and arg != "auto":
            models = await agent.provider.models()
            chosen = next(
                (
                    m
                    for m in models
                    if arg in {m["name"], m["name"].removesuffix(":latest")} or arg in m.get("aliases", [])
                ),
                None,
            )
            if chosen is None:
                raise ValueError("Model is not installed; use /models")
            arg = chosen["name"]
        try:
            setattr(
                agent, field, Path(arg).expanduser().resolve(strict=True) if field == "workspace" else arg
            )
            agent.save_settings()
        except Exception:
            setattr(agent, field, old)
            raise
        if field == "profile":
            from .runtime import PROFILES

            return as_json({"profile": agent.profile, "configuration": PROFILES[agent.profile]})
        return f"{field}: {getattr(agent,field)}"
    if name == "/sessions":
        return as_json(sessions(agent.store, arg))
    if name == "/rename":
        return as_json(rename_session(agent.store, agent.session, arg))
    if name == "/branch":
        new = branch_session(agent.store, agent.session, arg or None)
        return await command(agent, f'/resume {new["id"]}')
    if name in {"/new", "/resume"}:
        session = int(arg) if name == "/resume" else None
        replacement = Agent(
            agent.store,
            agent.workspace,
            access=None if session else agent.access,
            model=None if session else agent.model,
            profile=None if session else agent.profile,
            session=session,
            provider=agent.provider,
            max_steps=agent.max_steps,
            timeout=agent.timeout,
        )
        approver = agent.approver
        agent.__dict__.update(replacement.__dict__)
        agent.approver = approver
        return f"Session {agent.session} · {agent.access} · {agent.workspace}"
    if name == "/seed":
        if arg:
            if arg != "random" and not arg.lstrip("-").isdigit():
                raise ValueError("Use /seed random or /seed NUMBER")
            set_session_metadata(agent, "seed", arg if arg == "random" else int(arg))
        seed = json.loads(
            agent.store.query(
                "SELECT metadata_json FROM terminal_sessions WHERE conversation_id=?", (agent.session,)
            )[0]["metadata_json"]
        ).get("seed", "random")
        return f"Seed {seed}. random lets retries differ; a fixed number makes answers reproducible."
    if name == "/approvals":
        if arg in {"on", "off"}:
            agent.store.set_setting("terminal_approvals", arg == "on")
            agent.session_approvals.clear()
        state = "on" if agent.store.setting("terminal_approvals", True) else "off"
        return (
            f"Approvals {state}. With host-user (full) access, interactive sessions ask before shell commands, "
            "workflows and writes outside the workspace. Use /approvals on|off."
        )
    if name == "/project":
        if not arg:
            return as_json(
                {
                    "current": session_record(agent.store, agent.session)["project_id"],
                    "projects": agent.store.query(
                        "SELECT id,name,description FROM projects ORDER BY id DESC LIMIT 100"
                    ),
                }
            )
        if arg.startswith("create "):
            project_name = arg[7:].strip()
            if not project_name or len(project_name) > 200:
                raise ValueError("Project name must contain 1–200 characters")
            project = agent.store.execute("INSERT INTO projects(name) VALUES (?)", (project_name,))
        else:
            project = None if arg == "none" else int(arg)
            if project is not None and not agent.store.query(
                "SELECT id FROM projects WHERE id=?", (project,)
            ):
                raise ValueError("Project not found; use /project create NAME")
        agent.store.execute(
            "UPDATE conversations SET project_id=?,updated_at=? WHERE id=?",
            (project, utcnow(), agent.session),
        )
        return as_json({"session": agent.session, "project_id": project})
    if name == "/compact":
        if not arg or len(arg.encode()) > 8192:
            raise ValueError(
                "Provide a factual summary of completed work, constraints and unresolved decisions (up to 8 KiB)"
            )
        history = agent.history()
        summary = {
            "text": arg,
            "through_message_id": history[-1]["id"] if history else 0,
            "source_message_ids": [m["id"] for m in history],
            "created_at": utcnow(),
            "origin": "explicit-user-summary",
        }
        set_session_metadata(agent, "context_summary", summary)
        agent.store.audit(
            "terminal.context_compacted",
            {"session": agent.session, "through_message_id": summary["through_message_id"]},
        )
        return "Summary saved with provenance. Exact messages and tool exchanges remain available for export."
    if name == "/context":
        from .runtime import PROFILES

        if arg and agent.busy:
            raise ValueError("Stop or finish the task before changing context")
        context = agent.context_budget(arg or None)
        record = session_record(agent.store, agent.session)
        return as_json(
            {
                "session": agent.session,
                "profile": PROFILES[agent.profile],
                "messages": len(agent.history()),
                "context": context,
                "metadata": json.loads(record["metadata_json"]),
                "budget_note": "Final serialized-request budget is reported at generation start; displayed estimates are not exact tokenizer counts.",
            }
        )
    if name == "/reasoning":
        values = {"auto": "auto", "off": False, "on": True, "low": "low", "medium": "medium", "high": "high"}
        if arg not in values:
            raise ValueError(
                "Choose auto, off, on, low, medium or high; native model support is enforced by the provider"
            )
        from .runtime import choose_model, reasoning_control

        if agent.model == "auto" and arg != "auto":
            raise ValueError("Pin a model first to select its native reasoning control, or use auto")
        if agent.model != "auto":
            selected, _ = choose_model(await agent.provider.models(), pin=agent.model)
            reasoning_control(selected, values[arg])
        agent.think = values[arg]
        set_session_metadata(agent, "reasoning", agent.think)
        return as_json(
            {
                "reasoning": agent.think,
                "note": "Boolean on/off for supported thinking models; low/medium/high only when the native protocol supports effort levels.",
            }
        )
    if name == "/budget":
        from .runtime import output_tokens

        requested = ("auto" if arg == "auto" else output_tokens(arg)) if arg else None
        result = agent.output_budget(requested)
        if arg:
            set_session_metadata(agent, "output_budget", requested)
        return as_json(result)
    if name == "/prompts":
        from .prompting import list_assets, inspect_asset, compose, select_domains

        if len(parts) > 1 and parts[1] == "use":
            if len(parts) not in {4, 5} or (len(parts) == 5 and parts[4] != "agent"):
                raise ValueError(
                    "Use /prompts use CORE_SHORT|CORE_STANDARD chat|math|code|ml|finance|ml-finance|research|design [agent]"
                )
            from .runtime import PROFILES

            composition = compose(
                core=parts[2],
                domains=select_domains(parts[3]),
                agent_operations=len(parts) == 5,
                instruction_budget=8192 - 512,
            )
            for key, value in [
                ("prompt_core", parts[2]),
                ("domain", parts[3]),
                ("agent_operations", len(parts) == 5),
            ]:
                set_session_metadata(agent, key, value)
            agent.domain = parts[3]
            return as_json(composition.metadata())
        return as_json(inspect_asset(arg) if arg else list_assets())
    if name == "/resources":
        return as_json(await asyncio.to_thread(resources, agent.store.data_dir))
    if name == "/doctor":
        return as_json({"database": agent.store.diagnostics(), "runtime": await agent.provider.health()})
    if name == "/schedules":
        from .schedules import Schedules

        schedules = Schedules(agent.store)
        if len(parts) == 1:
            return as_json(schedules.list())
        if len(parts) != 3 or parts[1] not in {"show", "enable", "disable", "cancel"}:
            raise ValueError("Use /schedules [show|enable|disable|cancel ID]")
        id = int(parts[2])
        return as_json(
            schedules.get(id)
            if parts[1] == "show"
            else (
                schedules.enable(id)
                if parts[1] == "enable"
                else schedules.disable(id, cancel=parts[1] == "cancel")
            )
        )
    if name in {"/jobs", "/job"}:
        from .jobs import JobStore

        jobs = JobStore(agent.store)
        if name == "/jobs":
            return as_json(jobs.list(limit=30))
        if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] != "cancel"):
            raise ValueError("Use /job ID [cancel]")
        return as_json(jobs.cancel(int(parts[1])) if len(parts) == 3 else jobs.get(int(parts[1])))
    if name == "/search":
        if not arg:
            raise ValueError("Provide a search query")
        return as_json(await asyncio.to_thread(Knowledge(agent.store).search, arg))
    if name == "/sources":
        if arg:
            return as_json(Knowledge(agent.store).passage(int(arg)))
        return as_json(
            agent.store.query(
                "SELECT id,filename,source_key,project_id,current_revision_id FROM documents ORDER BY id DESC LIMIT 100"
            )
        )
    if name == "/import":
        p = agent.tools.path(arg)
        if not p.is_file() or p.stat().st_size > Knowledge.MAX_INPUT_BYTES:
            raise ValueError("Select a regular document no larger than 20 MiB")
        project = session_record(agent.store, agent.session)["project_id"]
        return as_json(
            Knowledge(agent.store).ingest_bytes(p.name, p.read_bytes(), project, source_key="file:" + str(p))
        )
    if name == "/reindex":
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "fih",
            "--data-dir",
            str(agent.store.data_dir),
            "reindex",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            out, err = await asyncio.wait_for(child.communicate(), 1800)
        except BaseException:
            import os

            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            await child.wait()
            raise
        if child.returncode:
            raise RuntimeError(err.decode()[-2000:])
        return out.decode()[-65536:]
    if name == "/checkpoints":
        return as_json(
            agent.store.query(
                "SELECT id,path,created_at,restored_at FROM file_checkpoints WHERE conversation_id=? ORDER BY id DESC",
                (agent.session,),
            )
        )
    if name == "/diff":
        return checkpoint_diff(agent, int(arg))
    if name == "/restore":
        return as_json(agent.tools.restore(int(arg)))
    if name == "/backup":
        agent.tools.writable()
        return str(agent.store.backup(agent.tools.path(arg or "forge-backup.zip")))
    if name == "/export":
        if not arg:
            raise ValueError("Provide an export path")
        path = agent.tools.path(arg)
        if path.exists():
            agent.tools.read_file(str(path))
        agent.tools.write_file(
            str(path),
            as_json({"session": session_record(agent.store, agent.session), "messages": agent.history()}),
        )
        return str(path)
    raise ValueError("Unknown command. Use /help")


async def plain(args, store):
    agent = Agent(
        store,
        args.workspace,
        access=args.access,
        model=args.model,
        profile=args.profile,
        session=args.session,
        max_steps=args.max_steps,
        timeout=args.timeout,
        context=getattr(args, "context", None),
    )
    if sys.stdin.isatty() and not args.json:

        async def approver(request):
            shown = (
                request["arguments"].get("command")
                or request["arguments"].get("path")
                or json.dumps(request["arguments"], ensure_ascii=False)
            )
            print(
                f"\n[approval] {request['tool']} with your full account access:\n  {safe_display(str(shown))[:2000]}",
                file=sys.stderr,
                flush=True,
            )
            answer = (
                (await asyncio.to_thread(input, "Allow? [y]es once / [a]lways this session / [N]o: "))
                .strip()
                .lower()
            )
            return "once" if answer in {"y", "yes"} else "session" if answer in {"a", "always"} else "deny"

        agent.approver = approver
    requested = getattr(args, "reasoning", None)
    if requested is None:
        requested = getattr(args, "think", None)
    thinking = {"started": False}

    def emit(event):
        if args.json:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        elif event["type"] == "token":
            if thinking["started"]:
                print("\n[answer]", file=sys.stderr, flush=True)
                thinking["started"] = False
            print(safe_display(event["text"]), end="", flush=True)
        elif event["type"] == "thinking" and getattr(args, "show_thinking", True):
            if not thinking["started"]:
                print(
                    "\n[native thinking · " + event.get("model", "active model") + "]",
                    file=sys.stderr,
                    flush=True,
                )
                thinking["started"] = True
            print(safe_display(event["text"]), end="", file=sys.stderr, flush=True)
        elif event["type"] in {
            "tool_start",
            "tool_result",
            "error",
            "warning",
            "done",
            "start",
            "session",
            "citations",
        }:
            print("\n" + safe_display(json.dumps(event, ensure_ascii=False)), flush=True)

    try:
        if args.command in {"ask", "run", "research", "math", "security"}:
            prompt = " ".join(args.prompt) if args.prompt else sys.stdin.read()
            result = None
            domain = {
                "research": "research",
                "math": "math",
                "security": "security-review" if getattr(args, "security_module", False) else "security",
            }.get(args.command)
            options = {"domain": domain} if domain else {}
            async for event in agent.run(
                prompt,
                use_tools=args.command != "ask",
                think=requested,
                max_tokens=args.max_tokens,
                **options,
            ):
                emit(event)
                result = event
            return 0 if result and result.get("status") == "completed" else 1
        if args.max_tokens is not None:
            agent.output_budget(args.max_tokens)
            set_session_metadata(agent, "output_budget", args.max_tokens)
        if not args.json:
            print(
                f"fih · session {agent.session} · {agent.access} · {agent.workspace}\n/help for commands; end a line with \\ to continue it"
            )
        try:
            import readline

            readline.set_completer(
                lambda text, state: (
                    ([c + " " for c in COMMANDS if c.startswith(text)] + [None])[state]
                    if state <= len([c for c in COMMANDS if c.startswith(text)])
                    else None
                )
            )
            readline.parse_and_bind("tab: complete")
        except ImportError:
            pass
        while True:
            try:
                line = await asyncio.to_thread(input, "" if args.json or not sys.stdin.isatty() else "fih> ")
                while line.endswith("\\"):
                    line = (
                        line[:-1]
                        + "\n"
                        + await asyncio.to_thread(
                            input, "" if args.json or not sys.stdin.isatty() else "... "
                        )
                    )
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip() in {"/quit", "/exit"}:
                break
            if not line.strip():
                continue
            try:
                if line.startswith("/"):
                    response = await command(agent, line)
                    (
                        emit({"type": "command", "result": response})
                        if args.json
                        else print(safe_display(response))
                    )
                    continue
                if line.startswith("!"):
                    agent.stop = asyncio.Event()
                    result = await agent.tools.dispatch("shell", {"command": line[1:]}, agent.stop)
                    emit({"type": "tool_result", "result": result})
                    continue
                async for event in agent.run(line, think=getattr(agent, "think", requested)):
                    emit(event)
            except Exception as exc:
                if args.json:
                    print(json.dumps({"error": str(exc)}), file=sys.stderr)
                else:
                    print("Error:", safe_display(str(exc)), file=sys.stderr)
        return 0
    finally:
        await agent.close()
