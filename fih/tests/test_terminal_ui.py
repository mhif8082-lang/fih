import asyncio
import pytest
from pathlib import Path
from fih.agent import Agent
from fih.storage import Store
from fih.terminal import ForgeTerminal, PromptEditor
from fih.tests.test_agent import Provider
from textual.widgets import Static, RichLog, Input, OptionList


def make_app(tmp_path):
    return ForgeTerminal(Agent(Store(tmp_path / "data"), tmp_path, provider=Provider()))


@pytest.mark.asyncio
async def test_initial_widget_events_preserve_pinned_model_and_effort(tmp_path):
    from fih.console import set_session_metadata

    class Thinking(Provider):
        async def models(self):
            await asyncio.sleep(0.15)
            return [
                {
                    "name": "fixture",
                    "digest": "test",
                    "size": 1,
                    "capabilities": ["completion", "thinking"],
                    "thinking": {"values": [False, True], "default": True},
                }
            ]

    agent = Agent(
        Store(tmp_path / "data"),
        tmp_path,
        provider=Thinking(),
        model="fixture",
        access="read",
        profile="quiet",
    )
    set_session_metadata(agent, "reasoning", "off")
    app = ForgeTerminal(agent)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.4)
        assert agent.model == "fixture"
        assert agent.access == "read" and agent.profile == "quiet"
        assert app.requested_reasoning == "off"
        assert app.metadata()["reasoning"] == "off"


@pytest.mark.asyncio
async def test_new_session_clears_old_view_and_copy_state(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        await pilot.pause(0.15)
        app.write_log("OLD_SESSION_ONLY")
        app.last_answer = "OLD_ANSWER"
        original = app.agent.session
        await app.action_new()
        await pilot.pause(0.1)
        assert app.agent.session != original
        assert not any("OLD_SESSION_ONLY" in e.plain for e in app.transcript_entries)
        assert app.last_answer == ""


@pytest.mark.asyncio
async def test_failed_request_retains_draft_without_overwriting_new_typing(tmp_path):
    app = make_app(tmp_path)

    async def fail(prompt):
        yield {"type": "error", "error": "Backend unavailable"}
        yield {"type": "done", "status": "failed", "steps": 0, "seconds": 0}

    app.agent.run = fail
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.15)
        editor = app.query_one("#prompt", PromptEditor)
        editor.load_text("Keep this request")
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert editor.text == "Keep this request"
        editor.load_text("A new draft")
        await app.submit("An older failed request")
        assert editor.text == "A new draft"


@pytest.mark.asyncio
async def test_new_output_respects_reader_scrollback(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.15)
        for i in range(90):
            app.write_log("History line " + str(i))
        await pilot.pause(0.15)
        log = app.query_one("#transcript", RichLog)
        log.scroll_home(animate=False, immediate=True)
        await pilot.pause(0.1)
        assert log.scroll_y == 0
        app.write_log("New background output")
        await pilot.pause(0.1)
        assert log.scroll_y == 0


@pytest.mark.asyncio
async def test_token_burst_uses_bounded_render_batches(tmp_path):
    app = make_app(tmp_path)

    async def burst(prompt):
        for i in range(1000):
            yield {"type": "token", "text": "part "}
            if i % 10 == 0:
                await asyncio.sleep(0.001)
        yield {"type": "done", "status": "completed", "steps": 1, "seconds": 1}

    app.agent.run = burst
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        live = app.query_one("#live", Static)
        old = live.update
        calls = []

        def count(*args, **kwargs):
            calls.append(1)
            return old(*args, **kwargs)

        live.update = count
        await app.submit("Stream the answer")
        assert app.last_answer == "part " * 1000
        assert len(calls) < 80


@pytest.mark.asyncio
async def test_searchable_menu_and_escape_preserve_draft_and_task(tmp_path):
    app = make_app(tmp_path)
    cancelled = []
    app.agent.cancel = lambda: cancelled.append(True)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.15)
        app.query_one("#prompt", PromptEditor).load_text("Unsent draft")
        await pilot.press("ctrl+k")
        await pilot.pause(0.1)
        search = app.screen.query_one("#picker-search", Input)
        search.value = "models"
        await pilot.pause(0.1)
        assert app.screen.query_one("#picker-options", OptionList).option_count == 1
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert not cancelled
        assert app.query_one("#prompt", PromptEditor).text == "Unsent draft"


@pytest.mark.asyncio
async def test_tiny_terminal_keeps_input_and_send_visible(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(44, 18)) as pilot:
        await pilot.pause(0.15)
        editor = app.query_one("#prompt", PromptEditor)
        send = app.query_one("#send")
        assert editor.region.height >= 2 and editor.region.bottom <= 18
        assert send.region.bottom <= 18 and send.region.width >= 4
        assert app.query_one("#transcript").region.height >= 4


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (44, 18)])
async def test_picker_selection_resize_and_background_stream(tmp_path, size):
    app = make_app(tmp_path)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def stream(prompt):
        yield {"type": "token", "text": "Visible partial answer"}
        started.set()
        await finish.wait()
        yield {"type": "token", "text": " with a verified result."}
        yield {"type": "done", "status": "completed", "steps": 1, "seconds": 1}

    app.agent.run = stream
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.15)
        app.query_one("#prompt", PromptEditor).load_text("A harmless task")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 2)
        await pilot.press("ctrl+k")
        await pilot.pause(0.1)
        app.screen.query_one(Input).value = "models"
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert "Choose a model" == app.screen.heading
        options = app.screen.query_one(OptionList)
        assert options.region.height >= 3
        await pilot.press("down")
        assert options.highlighted == 1
        # Metadata polling and rendering continue beneath a modal.
        app.update_status()
        await app.refresh_resources()
        await pilot.resize_terminal(size[0] + 2, size[1])
        finish.set()
        for _ in range(30):
            await pilot.pause(0.05)
            if not app.running:
                break
        assert app.last_answer == "Visible partial answer with a verified result."
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert any("verified result" in e.plain for e in app.transcript_entries)
        assert app.query_one("#prompt", PromptEditor).has_focus


@pytest.mark.asyncio
async def test_long_unicode_stream_remains_bounded_and_safe(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(44, 20)) as pilot:
        await pilot.pause(0.15)
        app._pending = "界" * 10000
        app._answer = app._pending
        app._dirty = True
        app.flush_stream(force=True)
        assert len(app._pending) == 10000 - 2048
        app.finish_segment()
        app.write_log("\x1b]52;c;unsafe\x07safe\x1b[2J password=abcd")
        assert app.transcript_entries[-1].plain == "safe password=[REDACTED]"
        await pilot.resize_terminal(80, 24)
        await pilot.pause(0.15)
        log = app.query_one("#transcript", RichLog)
        assert log.virtual_size.width <= log.scrollable_content_region.width


@pytest.mark.asyncio
async def test_escape_dismisses_settings_dropdown_before_cancelling(tmp_path):
    from textual.widgets import Select

    app = make_app(tmp_path)
    cancelled = []
    app.agent.cancel = lambda: cancelled.append(True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.15)
        app.running = True
        await pilot.press("f4")
        await pilot.press("enter")
        await pilot.pause(0.05)
        selector = app.query_one("#model", Select)
        assert selector.expanded
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert not selector.expanded and not cancelled
        await pilot.press("escape")
        assert cancelled
        app.running = False


@pytest.mark.asyncio
async def test_latest_activity_and_long_answer_opening_remain_accessible(tmp_path):
    app = make_app(tmp_path)
    answer = "OPENING_MARKER\n" + ("long answer line\n" * 6000) + "ENDING_MARKER"

    async def stream(prompt):
        for start in range(0, len(answer), 1024):
            yield {"type": "token", "text": answer[start : start + 1024]}
        yield {"type": "done", "status": "completed", "steps": 1, "seconds": 1}

    app.agent.run = stream
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.15)
        await app.submit("Show the whole answer")
        assert app.last_answer == answer
        transcript = "\n".join(e.plain for e in app.transcript_entries)
        assert "OPENING_MARKER" in transcript and "ENDING_MARKER" in transcript
        for n in range(6):
            app.add_activity("Tool " + str(n), "output " * 4600)
        app.add_activity("Latest tool", "LATEST_RESULT_MARKER")
        await pilot.press("f2")
        await pilot.pause(0.1)
        assert "LATEST_RESULT_MARKER" in "".join(line.text for line in app.screen.query_one(RichLog).lines)
        await pilot.press("escape")
        await pilot.press("f6")
        await pilot.pause(0.1)
        assert "OPENING_MARKER" in "".join(line.text for line in app.screen.query_one(RichLog).lines)
        app.screen.page_number = 999
        app.screen.render_page()
        assert "ENDING_MARKER" in "".join(line.text for line in app.screen.query_one(RichLog).lines)


@pytest.mark.asyncio
async def test_auto_output_selection_busy_guard_preserves_mode(tmp_path):
    from textual.widgets import Select

    app = make_app(tmp_path)
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.15)
        selector = app.query_one("#output-length", Select)
        selector.value = "auto"
        for _ in range(80):
            await pilot.pause(0.05)
            if app.metadata().get("output_budget") == "auto":
                break
        assert app.metadata()["output_budget"] == "auto"
        app.running = True
        selector.value = "1024"
        for _ in range(80):
            await pilot.pause(0.05)
            if selector.value == "auto":
                break
        assert selector.value == "auto" and app.metadata()["output_budget"] == "auto"
        app.running = False


@pytest.mark.asyncio
async def test_resize_updates_toolbar_and_keeps_followed_answer_visible(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.15)
        for i in range(35):
            app.write_log("A long line of conversational context " * 4 + str(i))
        app.write_log("LATEST_ANSWER")
        await pilot.pause(0.15)
        log = app.query_one("#transcript", RichLog)
        assert log.scroll_y == log.max_scroll_y and app.follow_output
        await pilot.resize_terminal(44, 20)
        await pilot.pause(0.3)
        assert not app.query_one("#sessions-button").display
        assert not app.query_one("#settings-button").display
        assert log.scroll_y == log.max_scroll_y


@pytest.mark.asyncio
async def test_context_picker_persists_and_busy_change_is_reverted(tmp_path):
    from textual.widgets import Select

    app = make_app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.2)
        picker = app.query_one("#context-window", Select)
        assert picker.value == "auto"
        picker.value = "32768"
        for _ in range(80):
            await pilot.pause(0.05)
            if app.agent.context_budget()["requested"] == 32768:
                break
        assert app.agent.context_budget()["requested"] == 32768
        app.running = True
        picker.value = "65536"
        for _ in range(80):
            await pilot.pause(0.05)
            if picker.value == "32768":
                break
        assert picker.value == "32768"
        assert app.agent.context_budget()["requested"] == 32768
        app.running = False
        await app.apply_command("/context auto")
        await pilot.pause(0.1)
        assert picker.value == "auto"


@pytest.mark.asyncio
async def test_context_error_updates_status_instead_of_showing_previous_step(tmp_path):
    app = make_app(tmp_path)

    async def fail(prompt):
        yield {
            "type": "error",
            "error": "Context cannot fit.",
            "context_budget": {"required_tokens": 12917, "context_limit": 8192, "output_reserve": 2048},
        }
        yield {"type": "done", "status": "failed", "steps": 2, "seconds": 0}

    app.agent.run = fail
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.15)
        app.context_used = 4958
        app.context_limit = 8192
        await app.submit("A benign request")
        text = str(app.query_one("#status", Static).render())
        assert "12917" in text and "4958" not in text
        assert "required" in text
