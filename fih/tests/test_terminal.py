import asyncio, json, subprocess, sys
import pytest
from pathlib import Path
from fih.storage import Store
from fih.tests.test_agent import Provider


def test_terminal_commands_change_scope_and_preserve_session(tmp_path):
    from fih.agent import Agent
    from fih.console import command

    work = tmp_path / "work"
    work.mkdir()
    agent = Agent(Store(tmp_path / "data"), work, provider=Provider())

    async def run():
        assert "full" in await command(agent, "/access full")
        assert agent.tools.access == "full"
        assert "quiet" in await command(agent, "/profile quiet")
        assert "fixture" in await command(agent, "/models")
        assert str(agent.session) in await command(agent, "/sessions")
        await command(agent, "/new")
        assert len(agent.history()) == 0

    asyncio.run(run())


def test_cli_parses_terminal_options_and_data_location(tmp_path):
    from fih.__main__ import parser

    args = parser().parse_args(
        [
            "run",
            "Create tests",
            "--workspace",
            str(tmp_path),
            "--access",
            "full",
            "--max-steps",
            "3",
            "--json",
        ]
    )
    assert args.access == "full" and args.json and args.max_steps == 3
    assert parser().parse_args([]).command is None


def test_session_output_budget_survives_resume_and_reaches_provider(tmp_path):
    from fih.agent import Agent
    from fih.console import command

    class Answer(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "437"}}
            yield {"done": True, "done_reason": "stop"}

    async def run():
        store = Store(tmp_path / "data")
        a = Agent(store, tmp_path, profile="maximum", provider=Answer())
        assert json.loads(await command(a, "/budget 3072"))["effective"] == 3072
        b = Agent(store, tmp_path, session=a.session, provider=Answer())
        events = [e async for e in b.run("Calculate 19*23", use_tools=False)]
        assert b.provider.payloads[0]["options"]["num_predict"] == 3072
        assert events[-1]["status"] == "completed"
        with pytest.raises(ValueError):
            await command(b, "/budget 2147483648")
        assert json.loads(await command(b, "/budget auto"))["effective"] == 2048
        await command(b, "/profile quiet")
        assert json.loads(await command(b, "/budget"))["effective"] == 512

    asyncio.run(run())


@pytest.mark.asyncio
async def test_effort_picker_uses_native_controls_and_repairs_old_invalid_setting(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from fih.console import set_session_metadata, command
    from textual.widgets import Select

    class Thinking(Provider):
        async def models(self):
            return [
                {
                    "name": "fixture",
                    "size": 1,
                    "digest": "test",
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [False, True], "default": True},
                }
            ]

    a = Agent(Store(tmp_path / "data"), tmp_path, model="fixture", provider=Thinking())
    set_session_metadata(a, "reasoning", "low")
    app = ForgeTerminal(a)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.2)
        assert app.requested_reasoning == "auto"
        assert app.query_one("#reasoning", Select).value == "auto"
        with pytest.raises(ValueError):
            await command(a, "/reasoning low")
        assert (
            json.loads(
                a.store.query(
                    "SELECT metadata_json FROM terminal_sessions WHERE conversation_id=?", (a.session,)
                )[0]["metadata_json"]
            )["reasoning"]
            == "auto"
        )


@pytest.mark.asyncio
async def test_tui_budget_argument_and_resumed_incomplete_warning(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal

    store = Store(tmp_path / "data")
    a = Agent(store, tmp_path, provider=Provider())
    store.add_message(
        a.session,
        "assistant",
        "Partial answer",
        metadata={"status": "completed", "metrics": {"done_reason": "length"}},
    )
    app = ForgeTerminal(a, max_tokens=1536)
    logged = []
    original = app.write_log

    def capture(text, style=None, **kwargs):
        logged.append(text)
        original(text, style, **kwargs)

    app.write_log = capture
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.1)
        assert a.output_budget()["effective"] == 1536
        assert any("incomplete" in text.lower() for text in logged)


def test_prompt_selection_persists_and_native_domain_command_is_valid(tmp_path):
    from fih.agent import Agent
    from fih.console import command

    a = Agent(Store(tmp_path / "data"), tmp_path, provider=Provider())
    result = json.loads(asyncio.run(command(a, "/prompts use CORE_SHORT math")))
    assert result["asset_ids"] == ["CORE_SHORT", "MATHEMATICS"]
    assert "Check theorem prerequisites." in a.system_prompt(False)
    b = Agent(a.store, tmp_path, session=a.session, provider=Provider())
    assert "Check theorem prerequisites." in b.system_prompt(False)


@pytest.mark.asyncio
async def test_tui_sends_tool_task_and_retains_transcript(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from textual.widgets import TextArea, Select, RichLog

    work = tmp_path / "work"
    work.mkdir()
    agent = Agent(Store(tmp_path / "data"), work, provider=Provider())
    app = ForgeTerminal(agent)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.2)
        app.query_one("#prompt", TextArea).load_text("Create answer.txt.")
        await pilot.press("enter")
        for _ in range(30):
            await pilot.pause(0.05)
            if (work / "answer.txt").exists() and not agent.busy:
                break
        assert (work / "answer.txt").read_text() == "verified local edit"
        assert app.query_one("#transcript", RichLog).lines
        app.query_one("#access", Select).value = "read"
        await pilot.pause(0.1)
        assert agent.access == "read"


@pytest.mark.asyncio
async def test_tui_streams_before_newline_and_fits_small_terminal(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from textual.widgets import Static

    gate = asyncio.Event()

    class Streaming(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"content": "Visible before completion"}}
            await gate.wait()
            yield {"done": True, "eval_count": 3}

    app = ForgeTerminal(Agent(Store(tmp_path / "data"), tmp_path, provider=Streaming()))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.1)
        task = asyncio.create_task(app.submit("hello"))
        await pilot.pause(0.3)
        try:
            assert "Visible before completion" in str(app.query_one("#live", Static).render())
            assert app.query_one("#sidebar").display is False
            status = str(app.query_one("#status", Static).render())
            assert all(len(line) <= 80 for line in status.splitlines())
            assert "output" in status.lower()
        finally:
            gate.set()
            await task


@pytest.mark.asyncio
async def test_multiline_completion_history_and_tool_details(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal, PromptEditor
    from fih.terminal_views import Details

    app = ForgeTerminal(Agent(Store(tmp_path / "data"), tmp_path, provider=Provider()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.1)
        editor = app.query_one("#prompt", PromptEditor)
        editor.load_text("/resou")
        editor.move_cursor((0, 6))
        await pilot.press("tab")
        assert editor.text == "/resources "
        editor.load_text("Create answer.txt.")
        editor.move_cursor((0, len(editor.text)))
        await pilot.press("ctrl+j")
        assert "\n" in editor.text
        editor.insert("Verify the result.")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if (tmp_path / "answer.txt").exists() and not app.running:
                break
        assert (tmp_path / "answer.txt").exists()
        assert any("finished" in record["title"] for record in app.activity)
        await pilot.press("f2")
        await pilot.pause(0.1)
        assert isinstance(app.screen, Details)
        assert "answer.txt" in app.screen.content and "File diff" in app.screen.content
        await pilot.press("escape")
        await pilot.pause(0.05)
        editor.focus()
        await pilot.press("alt+up")
        assert "Verify the result." in editor.text
        await pilot.resize_terminal(60, 20)
        assert app.query_one("#sidebar").display is False
        await pilot.pause(0.15)
        from textual.widgets import RichLog, Static

        log = app.query_one("#transcript", RichLog)
        assert log.virtual_size.width <= log.scrollable_content_region.width
        status = str(app.query_one("#status", Static).render())
        assert all(len(line) <= 60 for line in status.splitlines())
        assert "Thinking" in status and "output" in status


@pytest.mark.asyncio
async def test_resume_syncs_controls_and_does_not_reset_access(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from textual.widgets import Select

    store = Store(tmp_path / "data")
    original = Agent(store, tmp_path, access="read", model="fixture", profile="quiet", provider=Provider())
    app = ForgeTerminal(Agent(store, tmp_path, access="workspace", provider=Provider()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.1)
        await app.submit("/resume " + str(original.session))
        await pilot.pause(0.1)
        assert app.agent.session == original.session
        assert app.query_one("#access", Select).value == "read"
        assert app.query_one("#profile", Select).value == "quiet"


@pytest.mark.asyncio
async def test_native_thinking_is_streamed_separately_and_persisted(tmp_path):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal
    from textual.widgets import Static

    gate = asyncio.Event()

    class Thinking(Provider):
        async def models(self):
            return [
                {
                    "name": "fixture",
                    "size": 1,
                    "digest": "test",
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [False, True], "default": True},
                }
            ]

        async def stream(self, payload, cancel):
            assert payload["think"] is True
            yield {"message": {"thinking": "Native reasoning before answer"}}
            await gate.wait()
            yield {"message": {"content": "Final answer"}}
            yield {"done": True, "eval_count": 5}

    agent = Agent(Store(tmp_path / "data"), tmp_path, provider=Thinking())
    app = ForgeTerminal(agent)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.1)
        task = asyncio.create_task(app.submit("A task"))
        for _ in range(30):
            await pilot.pause(0.03)
            if "Native reasoning before answer" in str(app.query_one("#live", Static).render()):
                break
        assert "Native reasoning before answer" in str(app.query_one("#live", Static).render())
        assert "Native thinking: True" in app.reasoning_status
        gate.set()
        await task
        meta = json.loads(agent.history()[-1]["metadata_json"])
        assert meta["thinking"] == "Native reasoning before answer"
        assert meta["metrics"]["reasoning"]["effective"] is True
