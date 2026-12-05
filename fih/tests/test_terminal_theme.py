"""Terminal themes, palette-driven rendering and the new view actions."""

import pytest
from fih.storage import Store


class Provider:
    url = "http://127.0.0.1:12458"

    async def models(self):
        return [
            {
                "name": "fixture",
                "size": 1,
                "digest": "test",
                "capabilities": ["completion", "tools"],
                "details": {"context_length": 8192},
            }
        ]

    async def get(self, path):
        return {"models": []}

    async def unload(self, model):
        pass

    async def close(self):
        pass

    async def stream(self, payload, cancel):
        yield {"message": {"content": "Here:\n\n```python\nprint(1)\n```\n"}}
        yield {"done": True, "done_reason": "stop", "eval_count": 1, "eval_duration": 1}


def make_app(tmp_path, store=None):
    from fih.agent import Agent
    from fih.terminal import ForgeTerminal

    return ForgeTerminal(Agent(store or Store(tmp_path / "data"), tmp_path, provider=Provider()))


def test_palettes_are_complete_and_valid():
    from fih.terminal_theme import PALETTES, DEFAULT_THEME, gradient, meter
    from pygments.styles import get_style_by_name

    assert DEFAULT_THEME in PALETTES and len(PALETTES) >= 6
    for p in PALETTES.values():
        for field in (
            "background",
            "surface",
            "panel",
            "border",
            "foreground",
            "muted",
            "primary",
            "accent",
            "user",
            "thinking",
            "success",
            "warning",
            "error",
        ):
            value = getattr(p, field)
            assert value.startswith("#") and len(value) == 7
        from fih.terminal_theme import CODE_THEMES

        if p.code_theme not in CODE_THEMES:
            get_style_by_name(p.code_theme)
        assert p.theme().name == p.name
    assert gradient("fih", "#000000", "#ffffff").plain == "fih"
    assert meter(0.5, 4, "red", "blue").plain == "▰▰▱▱" and meter(None, 3, "r", "b").plain == "▱▱▱"


@pytest.mark.asyncio
async def test_theme_switch_persists_and_recolours_history(tmp_path):
    store = Store(tmp_path / "data")
    app = make_app(tmp_path, store)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        assert app.theme == "fih-graphite"
        app.write_log("You", role="user-head", time="10:00")
        await app.submit("/theme ember")
        await pilot.pause(0.05)
        assert app.theme == "fih-ember" and store.setting("terminal_theme") == "fih-ember"
        rendered = app.transcript_entries[-1].render(app.palette)
        assert any(app.palette.user in str(span.style) for span in rendered.spans)
        with pytest.raises(ValueError):
            app.set_theme("fih-missing")
    again = make_app(tmp_path, store)
    async with again.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        assert again.theme == "fih-ember"


@pytest.mark.asyncio
async def test_theme_picker_previews_and_escape_restores(tmp_path):
    from textual.widgets import OptionList
    from fih.terminal_views import Picker

    store = Store(tmp_path / "data")
    app = make_app(tmp_path, store)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        await pilot.press("f5")
        await pilot.pause(0.1)
        assert isinstance(app.screen, Picker)
        await pilot.press("down")
        await pilot.pause(0.1)
        assert app.theme == "fih-onyx" and store.setting("terminal_theme", None) is None
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert app.theme == "fih-graphite"
        await pilot.press("f5")
        await pilot.pause(0.1)
        await pilot.press("down", "down", "enter")
        await pilot.pause(0.1)
        assert app.theme == "fih-paper" and store.setting("terminal_theme") == "fih-paper"


@pytest.mark.asyncio
async def test_copy_code_clear_view_and_narrow_status(tmp_path):
    from textual.widgets import Static

    app = make_app(tmp_path)
    copied = []
    async with app.run_test(size=(60, 20)) as pilot:
        app.copy_to_clipboard = copied.append
        await pilot.pause(0.1)
        app.query_one("#prompt").load_text("show code")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if not app.running:
                break
        await pilot.press("f8")
        assert copied == ["print(1)"]
        assert any(e.role == "user" and e.plain == "show code" for e in app.transcript_entries)
        status = str(app.query_one("#status", Static).render())
        assert (
            all(len(line) <= 60 for line in status.splitlines())
            and "Thinking" in status
            and "output" in status
        )
        await pilot.press("ctrl+l")
        await pilot.pause(0.05)
        assert not app.transcript_entries and app.agent.history()
