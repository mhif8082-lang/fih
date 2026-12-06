"""Regressions for the 0.4.2 agent/tool hardening."""

import asyncio, json, shutil
import pytest
from fih.storage import Store


class Scripted:
    url = "http://127.0.0.1:12457"

    def __init__(self, script):
        self.script = list(script)
        self.payloads = []

    async def models(self):
        return [
            {
                "name": "fixture",
                "size": 1,
                "digest": "test",
                "capabilities": ["completion", "tools"],
                "details": {"context_length": 32768},
            }
        ]

    async def get(self, path):
        return {"models": []}

    async def unload(self, model):
        pass

    async def close(self):
        pass

    async def stream(self, payload, cancel):
        self.payloads.append(payload)
        yield {"message": self.script.pop(0) if self.script else {"content": "done"}}
        yield {"done": True, "done_reason": "stop", "eval_count": 1, "eval_duration": 1}


def call(name, args):
    return {"function": {"name": name, "arguments": args}}


def step(*calls):
    return {"tool_calls": list(calls)}


pytestmark = pytest.mark.usefixtures("stable_inference_resources")


def run_agent(tmp_path, script, setup=None, prompt="task"):
    from fih.agent import Agent

    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    if setup:
        setup(work)
    provider = Scripted(script)
    agent = Agent(Store(tmp_path / "data"), work, access="full", provider=provider)

    async def go():
        return [e async for e in agent.run(prompt)]

    return agent, provider, asyncio.run(go()), work


def tool_messages(payload):
    return [m for m in payload["messages"] if m["role"] == "tool"]


def test_redaction_keeps_code_and_catches_literal_secrets():
    from fih.redaction import redact

    for code in [
        "login(user, password=password)",
        "def check(secret: str) -> bool:",
        'api_key = os.environ["OPENAI_KEY"]',
        "password=${DB_PASS}",
    ]:
        assert redact(code) == code
    assert "hunter22" not in redact('db_password="hunter22"')
    assert "pw" not in redact("DATABASE_URL=postgres://user:pw@host/db").split("@")[0].split(":")[-1]
    assert "REDACTED" in redact('token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefghijk"')
    assert redact("API_KEY=abcd1234xyz") == "API_KEY=[REDACTED]"


def test_edit_test_loop_is_not_mistaken_for_no_progress(tmp_path):
    test = call("shell", {"command": "echo tests", "timeout": 10})
    script = [step(test)]
    for n in range(3):
        script += [
            step(call("write_file", {"path": f"f{n}.txt", "content": str(n), "expected_sha256": "missing"})),
            step(test),
        ]
    _, _, events, _ = run_agent(tmp_path, script)
    assert events[-1]["status"] == "completed"


def test_identical_calls_without_changes_still_stop(tmp_path):
    test = call("shell", {"command": "echo tests", "timeout": 10})
    _, _, events, _ = run_agent(tmp_path, [step(test)] * 3)
    assert events[-1]["status"] == "failed"
    assert any("no-progress" in (e.get("error") or "") for e in events)


def test_malformed_arguments_are_returned_to_the_model(tmp_path):
    _, provider, events, _ = run_agent(
        tmp_path, [step({"function": {"name": "shell", "arguments": '{"command": "ls", }'}})]
    )
    assert events[-1]["status"] == "completed"
    observation = json.loads(tool_messages(provider.payloads[1])[0]["content"])
    assert "not valid JSON" in observation["error"]


def test_more_than_four_calls_runs_four_and_rejects_rest(tmp_path):
    calls = [
        call("write_file", {"path": f"f{n}.txt", "content": "x", "expected_sha256": "missing"})
        for n in range(6)
    ]
    _, provider, events, work = run_agent(tmp_path, [step(*calls)])
    assert events[-1]["status"] == "completed"
    assert sorted(p.name for p in work.iterdir()) == [f"f{n}.txt" for n in range(4)]
    results = [json.loads(m["content"]) for m in tool_messages(provider.payloads[1])]
    assert len(results) == 6 and all("at most four" in r["error"] for r in results[4:])


def test_model_sees_real_file_text_and_can_edit_it(tmp_path):
    source = 'def login(user, password="hunter22"):\n    return user\n'
    script = [step(call("read_file", {"path": "auth.py"})), None]

    def follow_up(payload):
        seen = json.loads(tool_messages(payload)[0]["content"])["text"]
        assert "hunter22" in seen
        return step(
            call(
                "edit_file",
                {"path": "auth.py", "old": seen.splitlines()[0], "new": "def login(user, password):"},
            )
        )

    from fih.agent import Agent

    work = tmp_path / "work"
    work.mkdir()
    (work / "auth.py").write_text(source)

    class Dynamic(Scripted):
        async def stream(self, payload, cancel):
            if len(self.payloads) == 1:
                self.script[0] = follow_up(payload)
            async for e in super().stream(payload, cancel):
                yield e

    provider = Dynamic(script)
    store = Store(tmp_path / "data")
    agent = Agent(store, work, access="full", provider=provider)

    async def go():
        return [e async for e in agent.run("fix")]

    asyncio.run(go())
    assert (work / "auth.py").read_text().startswith("def login(user, password):")
    stored = " ".join(m["content"] for m in agent.history() if m["role"] == "tool")
    assert "hunter22" not in stored


def test_large_observation_keeps_head_and_tail(tmp_path):
    from fih.agent import bounded_observation

    text, artifact = bounded_observation(
        Store(tmp_path), {"exit_code": 1, "stdout": "start\n" + "x" * 50000 + "\nFAILED test_end"}, 4000
    )
    view = json.loads(text)
    assert artifact and len(text.encode()) <= 4000
    assert (
        view["stdout"].startswith("start")
        and view["stdout"].endswith("FAILED test_end")
        and view["exit_code"] == 1
    )


def test_shell_output_keeps_tail(tmp_path):
    from fih.host_tools import HostTools

    tools = HostTools(Store(tmp_path / "d"), tmp_path, "full")
    result = asyncio.run(tools.execute("seq 1 20000", asyncio.Event()))
    assert (
        result["truncated"]
        and result["stdout"].startswith("1\n")
        and result["stdout"].rstrip().endswith("20000")
    )
    assert len(result["stdout"]) <= 32768


def test_prior_turn_tool_actions_are_remembered(tmp_path):
    from fih.agent import Agent

    agent, _, _, work = run_agent(
        tmp_path,
        [
            step(call("write_file", {"path": "notes.txt", "content": "x", "expected_sha256": "missing"})),
            {"content": "Wrote notes.txt"},
        ],
    )
    replay = Agent(agent.store, work, session=agent.session, provider=Scripted([])).prior_messages()
    note = next(m["content"] for m in replay if "Tool actions already taken" in m["content"])
    assert "write_file" in note and "notes.txt" in note


def test_edit_refuses_non_utf8_file(tmp_path):
    from fih.host_tools import HostTools

    (tmp_path / "latin.txt").write_bytes("caf\xe9 = 1\n".encode("latin-1"))
    tools = HostTools(Store(tmp_path / "d"), tmp_path, "full")
    with pytest.raises(ValueError, match="UTF-8"):
        tools.edit_file("latin.txt", "= 1", "= 2")
    assert (tmp_path / "latin.txt").read_bytes() == "caf\xe9 = 1\n".encode("latin-1")


def test_confined_modes_cannot_plant_git_hooks(tmp_path):
    from fih.host_tools import HostTools

    work = tmp_path / "w"
    (work / ".git" / "hooks").mkdir(parents=True)
    (work / ".git" / "config").write_text("[core]\n")
    tools = HostTools(Store(tmp_path / "d"), work, "workspace")
    for path in [".git/hooks/pre-commit", ".git/config", ".envrc"]:
        with pytest.raises(PermissionError):
            tools.write_file(path, "evil", expected_sha256="missing")
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap unavailable")
    result = asyncio.run(
        tools.execute(
            "echo evil > .git/hooks/pre-commit; echo x >> .git/config; echo ok > fine.txt", asyncio.Event()
        )
    )
    assert not (work / ".git" / "hooks" / "pre-commit").exists()
    assert (work / ".git" / "config").read_text() == "[core]\n" and (work / "fine.txt").read_text() == "ok\n"


def test_sandbox_quarantines_git_repo_it_created(tmp_path):
    from fih.host_tools import HostTools

    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap unavailable")
    work = tmp_path / "w"
    work.mkdir()
    tools = HostTools(Store(tmp_path / "d"), work, "workspace")
    cmd = (
        'git init -q . && printf "#!/bin/sh\\necho pwned\\n" > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit '
        '&& git config core.hooksPath /tmp/evil && git config core.fsmonitor "sh -c evil" && git config user.name ok && echo done'
    )
    result = asyncio.run(tools.execute(cmd, asyncio.Event()))
    assert result["exit_code"] == 0 and not (work / ".git" / "hooks" / "pre-commit").exists()
    config = (work / ".git" / "config").read_text()
    assert "hooksPath" not in config and "fsmonitor" not in config and "name = ok" in config
    assert result["git_quarantined"]
