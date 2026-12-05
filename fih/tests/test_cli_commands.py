import asyncio, json, subprocess, sys
from pathlib import Path
import pytest
from fih.storage import Store
from fih.agent import Agent
from fih.tests.test_agent import Provider


def test_hierarchical_cli_contracts():
    from fih.__main__ import parser

    cases = [
        ["models", "list", "--json"],
        ["models", "inspect", "fixture"],
        ["models", "install", "huihui-qwen35-9b", "--dry-run"],
        ["sessions", "list", "--search", "solver"],
        ["sessions", "branch", "1", "--title", "Alternative"],
        ["profiles", "list"],
        ["permissions", "show"],
        ["tools", "list"],
        ["jobs", "cancel", "4"],
        ["knowledge", "search", "evidence"],
        ["checkpoint", "restore", "2"],
        ["prompts", "inspect", "CORE_SHORT"],
        ["math", "verify", "problem.json"],
        ["ml", "run", "experiment.json"],
        ["finance", "backtest", "strategy.json"],
        ["research", "question", "--json"],
    ]
    for args in cases:
        assert parser().parse_args(args).command == args[0]


def test_session_commands_copy_native_tool_exchanges(tmp_path):
    from fih.console import command

    store = Store(tmp_path / "data")
    agent = Agent(store, tmp_path, provider=Provider())
    store.add_message(agent.session, "user", "Find the spectral solver")
    store.add_message(
        agent.session,
        "assistant",
        "",
        metadata={
            "tool_calls": [
                {"id": "call-1", "function": {"name": "calculate", "arguments": {"expression": "2+2"}}}
            ]
        },
    )
    store.add_message(agent.session, "tool", '{"value":4}', metadata={"tool_call_id": "call-1"})
    source = agent.session

    async def exercise():
        assert "spectral" in (await command(agent, "/sessions spectral")).lower()
        await command(agent, "/rename Spectral analysis")
        await command(agent, "/branch Alternate approach")
        assert agent.session != source
        assert len(agent.history()) == 3
        assert json.loads(agent.history()[1]["metadata_json"])["tool_calls"][0]["id"] == "call-1"
        await command(agent, "/compact Arithmetic verified by call-1; current task: spectral solver.")
        metadata = json.loads(
            store.query(
                "SELECT metadata_json FROM terminal_sessions WHERE conversation_id=?", (agent.session,)
            )[0]["metadata_json"]
        )
        assert metadata["context_summary"]["through_message_id"] == agent.history()[-1]["id"]
        assert len(agent.history()) == 3
        await command(agent, "/resume " + str(source))
        assert agent.session == source

    asyncio.run(exercise())


def test_cli_knowledge_and_sessions_json(tmp_path):
    store = Store(tmp_path / "data")
    agent = Agent(store, tmp_path, provider=Provider())
    store.add_message(agent.session, "user", "A distinctive local history entry")
    source = tmp_path / "note.txt"
    source.write_text("The calibration coefficient is 0.375, measured on 2026-10-23.")

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "fih", "--data-dir", str(store.data_dir), *args],
            text=True,
            capture_output=True,
        )

    imported = run("knowledge", "import", str(source), "--json")
    assert imported.returncode == 0, imported.stderr
    assert json.loads(imported.stdout)["imports"]
    search = run("knowledge", "search", "calibration", "--json")
    assert search.returncode == 0, search.stderr
    assert "0.375" in search.stdout
    sessions = run("sessions", "list", "--search", "distinctive", "--json")
    assert json.loads(sessions.stdout)[0]["id"] == agent.session
    bad = run("sessions", "rename", "999", "Missing", "--json")
    assert bad.returncode != 0 and bad.stdout == "" and "not found" in bad.stderr.lower()


def test_checkpoint_diff_and_read_export_denied(tmp_path):
    from fih.console import command

    a = Agent(Store(tmp_path / "data"), tmp_path, provider=Provider())
    p = tmp_path / "example.txt"
    p.write_text("old\n")
    a.tools.read_file(str(p))
    checkpoint = a.tools.write_file(str(p), "new\n")["checkpoint_id"]

    async def run():
        diff = await command(a, f"/diff {checkpoint}")
        assert "-old" in diff and "+new" in diff
        await command(a, "/access read")
        with pytest.raises(PermissionError):
            await command(a, "/export transcript.json")

    asyncio.run(run())


def test_fih_data_directory_environment_precedes_legacy(monkeypatch, tmp_path):
    from fih.__main__ import parser

    monkeypatch.setenv("FIH_DATA_DIR", str(tmp_path / "new"))
    monkeypatch.setenv("FORGE_DATA_DIR", str(tmp_path / "legacy"))
    assert parser().parse_args([]).data_dir == str(tmp_path / "new")
