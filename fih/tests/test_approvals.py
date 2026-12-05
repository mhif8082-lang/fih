"""Interactive approval for full-access shell, workflow and outside-workspace writes."""

import asyncio, json
import pytest
from fih.storage import Store


class Scripted:
    url = "http://127.0.0.1:12460"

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


def shell(cmd):
    return {"tool_calls": [{"function": {"name": "shell", "arguments": {"command": cmd, "timeout": 10}}}]}


def write(path):
    return {
        "tool_calls": [
            {
                "function": {
                    "name": "write_file",
                    "arguments": {"path": str(path), "content": "x", "expected_sha256": "missing"},
                }
            }
        ]
    }


def run(tmp_path, script, decisions, access="full"):
    from fih.agent import Agent

    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    agent = Agent(Store(tmp_path / "data"), work, access=access, provider=Scripted(script))
    asked = []

    async def approver(request):
        asked.append(request["tool"])
        return decisions.pop(0)

    agent.approver = approver

    async def go():
        return [e async for e in agent.run("task")]

    return agent, asked, asyncio.run(go()), work


def results(events):
    return [e["result"] for e in events if e["type"] == "tool_result"]


def test_denied_shell_does_not_run_and_tells_the_model(tmp_path):
    marker = tmp_path / "ran"
    _, asked, events, _ = run(tmp_path, [shell(f"touch {marker}")], ["deny"])
    assert asked == ["shell"] and not marker.exists()
    assert "declined" in results(events)[0]["error"] and events[-1]["status"] == "completed"


def test_allow_once_asks_again_and_session_allow_does_not(tmp_path):
    _, asked, events, _ = run(tmp_path, [shell("echo one"), shell("echo two")], ["once", "once"])
    assert asked == ["shell", "shell"] and all(r["exit_code"] == 0 for r in results(events))
    _, asked, events, _ = run(tmp_path / "b", [shell("echo one"), shell("echo two")], ["session"])
    assert asked == ["shell"] and len(results(events)) == 2


def test_only_writes_outside_workspace_need_approval(tmp_path):
    outside = tmp_path / "outside.txt"
    _, asked, events, work = run(tmp_path, [write("inside.txt"), write(outside)], ["deny"])
    assert asked == ["write_file"] and (work / "inside.txt").exists() and not outside.exists()


def test_workspace_mode_off_switch_and_no_approver_are_unchanged(tmp_path):
    _, asked, events, _ = run(tmp_path, [shell("echo ok")], [], access="workspace")
    assert asked == []
    from fih.agent import Agent

    store = Store(tmp_path / "d2")
    (tmp_path / "w2").mkdir()
    store.set_setting("terminal_approvals", False)
    agent = Agent(store, tmp_path / "w2", access="full", provider=Scripted([shell("echo ok")]))
    agent.approver = lambda request: pytest.fail("approval disabled")
    assert results(asyncio.run(_drain(agent)))[0]["exit_code"] == 0
    plain = Agent(
        Store(tmp_path / "d3"), tmp_path / "w2", access="full", provider=Scripted([shell("echo ok")])
    )
    events = asyncio.run(_drain(plain))
    assert results(events)[0]["exit_code"] == 0


async def _drain(agent):
    return [e async for e in agent.run("t")]


@pytest.mark.asyncio
async def test_tui_shows_dialog_and_keyboard_choice_applies(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from fih.terminal_views import Approval

    marker = tmp_path / "made"
    app = ForgeTerminal(
        Agent(
            Store(tmp_path / "data"), tmp_path, access="full", provider=Scripted([shell(f"touch {marker}")])
        )
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        app.query_one("#prompt").load_text("make it")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, Approval):
                break
        assert isinstance(app.screen, Approval) and not marker.exists()
        await pilot.press("y")
        for _ in range(40):
            await pilot.pause(0.05)
            if not app.running:
                break
        assert marker.exists() and any("allowed once" in e.plain for e in app.transcript_entries)


@pytest.mark.asyncio
async def test_tui_escape_denies(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from fih.terminal_views import Approval

    marker = tmp_path / "made"
    app = ForgeTerminal(
        Agent(
            Store(tmp_path / "data"), tmp_path, access="full", provider=Scripted([shell(f"touch {marker}")])
        )
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        app.query_one("#prompt").load_text("make it")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, Approval):
                break
        await pilot.press("escape")
        for _ in range(40):
            await pilot.pause(0.05)
            if not app.running:
                break
        assert not marker.exists() and any("denied" in e.plain for e in app.transcript_entries)
