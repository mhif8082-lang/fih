"""Small terminal dialogs. All choices are user events, never model-granted actions."""

from __future__ import annotations
import asyncio
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical, Horizontal
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static, Button, RichLog
from textual.widgets.option_list import Option
from .console import safe_display


class Picker(ModalScreen[str | None]):
    BINDINGS = [("escape", "dismiss(None)", "Close")]
    CSS = """
    Picker { align: center middle; background: $fih-ink 70%; }
    Picker #picker-box { width: 80; max-width: 96%; height: 90%; max-height: 34; min-height: 10; background: $fih-surface; border: round $primary; border-title-color: $primary; border-title-style: bold; padding: 0 1; }
    Picker #picker-title { height: 1; text-style: bold; color: $primary; margin: 0 1; }
    Picker Input { margin: 0; height: 3; border: tall $fih-border; background: $background; }
    Picker Input:focus { border: tall $primary; }
    Picker OptionList { height: 1fr; border: none; background: $fih-surface; padding: 0 1; }
    Picker OptionList > .option-list--option-highlighted { background: $primary 30%; color: $foreground; text-style: bold; }
    Picker #picker-detail { height: 4; max-height: 4; color: $fih-muted; padding: 0 1; border-top: hkey $fih-border; overflow-y: auto; }
    Picker #picker-help { height: 1; color: $fih-muted; margin: 0 1; }
    """

    def __init__(self, title, rows, searcher=None, on_highlight=None, initial=0):
        super().__init__()
        self.heading = title
        self.rows = rows
        self.searcher = searcher
        self.filtered_rows = []
        self.on_highlight = on_highlight
        self.initial = initial

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-box"):
            yield Static(safe_display(self.heading), id="picker-title", markup=False)
            yield Input(placeholder="Search…", id="picker-search")
            yield OptionList(id="picker-options", markup=False)
            yield Static("", id="picker-detail", markup=False)
            yield Static("↑ ↓ move   Enter select   Esc close", id="picker-help", markup=False)

    def on_mount(self):
        self.populate(self.rows)
        self.query_one(Input).focus()
        if self.initial and self.initial < len(self.filtered_rows):
            self.query_one(OptionList).highlighted = self.initial

    def populate(self, rows):
        self.filtered_rows = rows[:200]
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(
            [Option(Text(safe_display(r["title"])), id=str(i)) for i, r in enumerate(self.filtered_rows)]
        )
        options.highlighted = 0 if rows else None
        self.query_one("#picker-detail", Static).update(
            safe_display(rows[0].get("detail", "")) if rows else "No matches. Try a different search."
        )

    def on_input_changed(self, event: Input.Changed):
        self.run_worker(self.search(event.value), exclusive=True, group="picker-search", exit_on_error=False)

    async def search(self, query):
        if self.searcher:
            await asyncio.sleep(0.08)
            rows = await asyncio.to_thread(self.searcher, query)
        else:
            words = query.casefold().split()
            rows = [
                r
                for r in self.rows
                if all(word in (r["title"] + " " + r.get("detail", "")).casefold() for word in words)
            ]
        if self.is_mounted and self.query_one(Input).value == query:
            self.populate(rows)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted):
        if event.option.id is not None and int(event.option.id) < len(self.filtered_rows):
            row = self.filtered_rows[int(event.option.id)]
            self.query_one("#picker-detail", Static).update(safe_display(row.get("detail", "")))
            if self.on_highlight:
                self.on_highlight(row["value"])

    def select_highlighted(self):
        index = self.query_one(OptionList).highlighted
        if index is not None and index < len(self.filtered_rows):
            self.dismiss(self.filtered_rows[index]["value"])

    def on_input_submitted(self, event: Input.Submitted):
        self.select_highlighted()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        self.select_highlighted()

    def on_key(self, event):
        if event.key in {"up", "down"} and isinstance(self.focused, Input):
            options = self.query_one(OptionList)
            if event.key == "down":
                options.action_cursor_down()
            else:
                options.action_cursor_up()
            event.stop()
            event.prevent_default()


class Details(ModalScreen):
    BINDINGS = [
        ("escape", "dismiss", "Close"),
        ("right", "next_page", "Next page"),
        ("left", "previous_page", "Previous page"),
    ]
    CSS = """
    Details { align: center middle; background: $fih-ink 70%; }
    Details #detail-box { width: 100; max-width: 96%; height: 88%; background: $fih-surface; border: round $primary; padding: 1 2; }
    Details #detail-title { height: 1; text-style: bold; color: $primary; }
    Details RichLog { height: 1fr; background: $fih-surface; margin: 1 0; scrollbar-color: $fih-border; scrollbar-color-hover: $primary; scrollbar-background: $fih-surface; }
    Details #detail-footer { height: 1; color: $fih-muted; }
    """
    PAGE_SIZE = 16384

    def __init__(self, title, content):
        super().__init__()
        self.heading = title
        self.content = safe_display(content)
        self.page_number = 0

    def compose(self):
        with Vertical(id="detail-box"):
            yield Static(safe_display(self.heading), id="detail-title", markup=False)
            yield RichLog(id="detail-text", wrap=True, min_width=1, markup=False, max_lines=4000)
            yield Static("↑ ↓ scroll   ← → pages   Esc close", id="detail-footer", markup=False)

    def on_mount(self):
        self.render_page()
        self.query_one(RichLog).focus()

    def render_page(self):
        pages = max(1, (len(self.content) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page_number = max(0, min(self.page_number, pages - 1))
        start = self.page_number * self.PAGE_SIZE
        self.query_one("#detail-title", Static).update(self.heading + f" · {self.page_number+1}/{pages}")
        log = self.query_one(RichLog)
        log.clear()
        log.write(Text(self.content[start : start + self.PAGE_SIZE]), scroll_end=False)
        log.scroll_home(animate=False)

    def action_next_page(self):
        self.page_number += 1
        self.render_page()

    def action_previous_page(self):
        self.page_number -= 1
        self.render_page()


class TextPrompt(ModalScreen[str | None]):
    BINDINGS = [("escape", "dismiss(None)", "Cancel")]
    CSS = """
    TextPrompt { align: center middle; background: $fih-ink 70%; }
    TextPrompt Vertical { width: 76; max-width: 96%; height: auto; background: $fih-surface; border: round $primary; padding: 1 2; }
    TextPrompt Static { height: auto; color: $fih-muted; }
    TextPrompt #dialog-title { color: $primary; text-style: bold; }
    TextPrompt Input { margin: 1 0; border: tall $fih-border; background: $background; }
    TextPrompt Input:focus { border: tall $primary; }
    """

    def __init__(self, title, placeholder="", value=""):
        super().__init__()
        self.heading = title
        self.placeholder = placeholder
        self.value = value

    def compose(self):
        with Vertical():
            yield Static(safe_display(self.heading), id="dialog-title", markup=False)
            yield Input(value=self.value, placeholder=self.placeholder, id="dialog-input")
            yield Static("Enter confirm   Esc cancel", markup=False)

    def on_mount(self):
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted):
        if event.value.strip():
            self.dismiss(event.value.strip())


class Approval(ModalScreen[str | None]):
    """Ask before a full-access action runs. Escape or N denies; nothing runs until a key is chosen."""

    BINDINGS = [
        ("y", 'choose("once")', "Allow once"),
        ("a", 'choose("session")', "Always this session"),
        ("n", 'choose("deny")', "Deny"),
        ("escape", 'choose("deny")', "Deny"),
    ]
    CSS = """
    Approval { align: center middle; background: $fih-ink 75%; }
    Approval #approval-box { width: 90; max-width: 96%; height: auto; max-height: 90%; background: $fih-surface; border: heavy $warning; padding: 1 2; }
    Approval #approval-title { color: $warning; text-style: bold; height: auto; }
    Approval #approval-scope { color: $fih-muted; height: auto; margin-top: 1; }
    Approval #approval-action { height: auto; max-height: 14; overflow-y: auto; background: $background; color: $foreground; padding: 0 1; margin: 1 0; border-left: outer $warning; }
    Approval Horizontal { height: 3; align-horizontal: center; }
    Approval Button { margin: 0 1; min-width: 16; border: none; height: 3; background: $fih-panel; color: $foreground; }
    Approval #approve-once { background: $success; color: $fih-ink; text-style: bold; }
    Approval #approve-session { background: $primary; color: $fih-ink; }
    Approval #approve-deny { background: $error; color: $fih-ink; text-style: bold; }
    """

    def __init__(self, request):
        super().__init__()
        self.request = request

    def compose(self):
        r = self.request
        args = r.get("arguments") or {}
        if r["tool"] == "shell":
            title, shown = "Run a shell command as your user account?", "$ " + str(args.get("command", ""))
        elif r["tool"] == "workflow":
            title, shown = (
                "Run a scientific workflow with full access?",
                f"{args.get('kind','')} · config {args.get('config','')} → {args.get('output_dir','')}",
            )
        else:
            title, shown = "Write a file outside the workspace?", str(args.get("path", "")) + (
                f"\n\n{str(args.get('content',''))[:1200]}" if args.get("content") else ""
            )
        with Vertical(id="approval-box"):
            yield Static("▲ " + title, id="approval-title", markup=False)
            yield Static(
                safe_display(
                    f"Tool {r['tool']} · access {r['access']} · workspace {r['workspace']}\nThe model proposed this. Check it before allowing."
                ),
                id="approval-scope",
                markup=False,
            )
            yield Static(safe_display(shown), id="approval-action", markup=False)
            with Horizontal():
                yield Button("Y  Allow once", id="approve-once")
                yield Button("A  Always this session", id="approve-session")
                yield Button("N  Deny", id="approve-deny")

    def on_mount(self):
        self.query_one("#approve-deny", Button).focus()

    def action_choose(self, value):
        self.dismiss(value)

    def on_button_pressed(self, event):
        self.dismiss(
            {"approve-once": "once", "approve-session": "session", "approve-deny": "deny"}[event.button.id]
        )
