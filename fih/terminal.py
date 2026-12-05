"""Full-screen native fih workspace with bounded rendering and keyboard controls."""

from __future__ import annotations
import asyncio
import json
import time
from dataclasses import dataclass
from collections import deque
from datetime import datetime
from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.markdown import Markdown
from rich.cells import cell_len, set_cell_size
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Header, Footer, Static, RichLog, Select, Button, TextArea, Collapsible
from .console import command, HELP, COMMANDS, safe_display, checkpoint_diff
from .hardware import resources, estimate_capacity
from .terminal_views import Picker, Details, TextPrompt, Approval
from .terminal_theme import (
    PALETTES,
    DEFAULT_THEME,
    palette,
    code_theme,
    gradient,
    meter,
    level_colour,
    spinner,
    LOGO,
    shimmer_logo,
    pulse_brand,
)

TUI_COMMANDS = COMMANDS + ["/theme", "/clear", "/copycode", "/motion"]


class PromptEditor(TextArea):
    """Enter sends; explicit newline and history keys work on SSH terminals too."""

    BINDINGS = [
        Binding("enter", "submit", "Send", priority=True),
        Binding("shift+enter", "newline", "New line", show=False, priority=True),
        Binding("ctrl+j", "newline", "New line", show=False, priority=True),
        Binding("alt+up", "previous", "Previous input", show=False, priority=True),
        Binding("alt+down", "next", "Next input", show=False, priority=True),
        Binding("tab", "complete", "Complete command", show=False, priority=True),
    ]

    class Submitted(Message):
        def __init__(self, editor, text):
            self.editor = editor
            self.text = text
            super().__init__()

    def __init__(self, **kwargs):
        super().__init__(soft_wrap=True, show_line_numbers=False, **kwargs)
        self.entries = []
        self.position = 0
        self.draft = ""

    def remember(self, text):
        if text and (not self.entries or self.entries[-1] != text):
            self.entries.append(text[:50000])
            self.entries = self.entries[-100:]
        self.position = len(self.entries)
        self.draft = ""

    def action_submit(self):
        self.post_message(self.Submitted(self, self.text))

    def action_newline(self):
        self.insert("\n")

    def action_previous(self):
        if self.position == len(self.entries):
            self.draft = self.text
        if self.position > 0:
            self.position -= 1
            self.load_text(self.entries[self.position])
            self.move_cursor(self.document.end)

    def action_next(self):
        if self.position < len(self.entries):
            self.position += 1
            self.load_text(self.entries[self.position] if self.position < len(self.entries) else self.draft)
            self.move_cursor(self.document.end)

    def action_complete(self):
        if self.text.startswith("/") and " " not in self.text and "\n" not in self.text:
            candidates = [value for value in TUI_COMMANDS if value.startswith(self.text)]
            if candidates:
                self.load_text(candidates[0] + " ")
                self.move_cursor(self.document.end)
                return
        self.app.action_focus_next()


@dataclass
class TranscriptEntry:
    plain: str
    style: str = ""
    markdown: bool = False
    stream_id: int | None = None
    role: str = ""
    meta: dict | None = None

    def render(self, p=None):
        """Resolve the semantic role against the active palette, so theme changes re-colour history."""
        p = p or palette(None)
        meta = self.meta or {}
        stamp = meta.get("time", "")
        if self.markdown:
            return Markdown(
                self.plain,
                code_theme=code_theme(p),
                hyperlinks=False,
                inline_code_lexer="text",
                inline_code_theme=code_theme(p),
            )
        if self.role == "turn-rule":
            return Rule(style=p.border, characters="─")
        if self.role == "user-head":
            return Text.assemble(
                "\n", ("❯ ", "bold " + p.user), ("You", "bold " + p.user), ("  " + stamp, p.muted)
            )
        if self.role == "assistant-head":
            head = Text("\n")
            head.append_text(gradient("◆ fih", p.primary, p.accent))
            if meta.get("model"):
                head.append("  " + meta["model"], style="bold " + p.foreground)
            head.append("  " + stamp, style=p.muted)
            return head
        if self.role == "user":
            return Panel(
                Text(self.plain, style=p.foreground),
                box=box.ROUNDED,
                border_style=p.user,
                padding=(0, 1),
                expand=False,
            )
        icons = {
            "tool-run": ("◌ ", p.muted, p.muted),
            "tool-ok": ("✓ ", p.success, p.success),
            "tool-fail": ("✗ ", p.error, p.error),
            "done-ok": ("✓ ", p.success, p.muted),
            "done-bad": ("■ ", p.warning, p.warning),
            "error": ("✗ ", p.error, p.error),
            "notice": ("! ", p.warning, p.warning),
            "source": ("▸ ", p.accent, p.muted),
            "muted": ("", p.muted, p.muted),
        }
        if self.role in icons:
            icon, icon_style, text_style = icons[self.role]
            line = Text("  ")
            line.append(icon, style="bold " + icon_style)
            line.append(self.plain.strip("\n"), style=text_style)
            if meta.get("hint"):
                line.append("   " + meta["hint"], style="dim " + p.muted)
            if meta.get("detail"):
                line.append("\n      " + meta["detail"], style=p.muted)
            return line
        return Text(self.plain, style=self.style or p.foreground)


class Transcript(RichLog):
    def on_resize(self, event):
        super().on_resize(event)
        if getattr(self.app, "ready", False):
            self.app.schedule_reflow()

    def on_mouse_scroll_up(self, event):
        self.app.follow_output = False

    def on_mouse_scroll_down(self, event):
        self.call_after_refresh(self.remember_scroll)

    def on_mouse_down(self, event):
        self.app.follow_output = False

    def on_mouse_up(self, event):
        self.call_after_refresh(self.remember_scroll)

    def on_key(self, event):
        if event.key in {"up", "pageup", "home", "ctrl+home"}:
            self.app.follow_output = False
        elif event.key in {"down", "pagedown", "end", "ctrl+end"}:
            self.call_after_refresh(self.remember_scroll)

    def remember_scroll(self):
        self.app.follow_output = self.max_scroll_y - self.scroll_y < 2

    def scroll_home(self, *args, **kwargs):
        if self.is_attached and not getattr(self.app, "_reflowing", False):
            self.app.follow_output = False
        return super().scroll_home(*args, **kwargs)


class ForgeTerminal(App):
    TITLE = "fih"
    SUB_TITLE = "Local workspace"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: $background; color: $foreground; }
    #topbar { height: 2; padding: 0 2; background: $fih-surface; align-vertical: middle; }
    #brand { width: auto; min-width: 7; height: 1; margin-right: 2; }
    #workspace-title { width: 1fr; height: 1; color: $foreground; }
    #resource-line { width: auto; max-width: 52; height: 1; color: $fih-muted; }
    #toolbar { height: 3; padding: 0 1; background: $background; border-bottom: hkey $fih-border; }
    #toolbar Button { height: 2; min-width: 8; border: none; background: $background; color: $fih-muted; margin: 0; padding: 0 1; }
    #toolbar Button:hover { background: $fih-panel; color: $foreground; }
    #toolbar Button:focus { background: $fih-panel; color: $primary; text-style: bold; }
    #toolbar #model-picker { width: 1fr; content-align: left middle; text-align: left; color: $foreground; text-style: bold; }
    #body { height: 1fr; }
    #chat-area { width: 1fr; }
    #welcome { height: auto; padding: 1 3; margin-top: 1; color: $fih-muted; }
    #transcript { height: 1fr; padding: 0 3; background: $background; scrollbar-size: 1 1; scrollbar-color: $fih-border; scrollbar-color-hover: $primary; scrollbar-color-active: $primary; scrollbar-background: $background; scrollbar-corner-color: $background; }
    #live { height: auto; max-height: 5; padding: 0 3; color: $foreground; overflow-y: auto; }
    #sidebar { display: none; width: 46; padding: 0 1 0 2; background: $fih-surface; border-left: vkey $fih-border; overflow-y: auto; scrollbar-size-vertical: 1; scrollbar-color: $fih-border; scrollbar-color-hover: $primary; scrollbar-background: $fih-surface; scrollbar-corner-color: $fih-surface; }
    #sidebar Static { height: auto; color: $fih-muted; }
    #sidebar .section-label { color: $primary; text-style: bold; margin-top: 1; }
    #sidebar Select { width: 100%; height: 3; margin: 0; }
    #sidebar SelectCurrent { background: $fih-panel; border: tall $fih-border; }
    #sidebar Select:focus > SelectCurrent { border: tall $primary; }
    #sidebar Button { width: 100%; height: 3; margin-top: 1; background: $fih-panel; color: $foreground; border: none; }
    #sidebar Button:hover, #sidebar Button:focus { background: $primary; color: $fih-ink; text-style: bold; }
    #identity { margin-top: 1; color: $fih-muted; }
    #status { height: 2; padding: 0 2; color: $fih-muted; background: $background; }
    #composer { height: 5; margin: 0 2; border: round $fih-border; padding: 0; background: $fih-surface; }
    #composer:focus-within { border: round $primary; }
    #prompt { width: 1fr; height: 100%; border: none; background: $fih-surface; padding: 0 1; }
    #prompt .text-area--cursor-line { background: $fih-surface; }
    #send { width: 9; min-width: 7; height: 3; border: none; background: $primary; color: $fih-ink; text-style: bold; margin: 0 1 0 0; }
    #send:hover { background: $accent; }
    #send.busy { background: $error; color: $fih-ink; }
    #composer-hint { height: 1; padding: 0 3; color: $fih-muted; }
    Footer { background: $fih-surface; }
    Toast { background: $fih-panel; color: $foreground; border-left: outer $primary; }
    Toast.-error { border-left: outer $error; }
    Toast.-warning { border-left: outer $warning; }
    .compact #resource-line, .compact #new-button { display: none; }
    .compact #topbar { padding: 0 1; height: 1; }
    .compact #toolbar { padding: 0; }
    .compact #toolbar Button { min-width: 7; padding: 0 1; }
    .compact #transcript, .compact #live { padding: 0 1; }
    .compact #welcome { padding: 0 1; margin: 0; }
    .compact #status { padding: 0 1; }
    .compact #composer { margin: 0 1; height: 4; }
    .compact #composer-hint { padding: 0 1; }
    .short #welcome, .short #composer-hint { display: none; }
    .short #topbar { height: 1; }
    .short #live { max-height: 3; }
    .short #composer { height: 4; }
    .narrow #sessions-button, .narrow #settings-button { display: none; }
    """
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("escape", "cancel", "Stop", priority=True),
        Binding("ctrl+c", "cancel", "Stop", show=False, priority=True),
        Binding("ctrl+k", "menu", "Commands", priority=True),
        Binding("ctrl+p", "menu", "Commands", show=False, priority=True),
        Binding("ctrl+o", "sessions", "Sessions", priority=True),
        Binding("ctrl+n", "new", "New", show=False, priority=True),
        Binding("f1", "help", "Help", show=False, priority=True),
        Binding("f2", "expand_tool", "Activity", priority=True),
        Binding("f3", "models", "Models", show=False, priority=True),
        Binding("f4", "settings", "Settings", show=False, priority=True),
        Binding("ctrl+t", "thinking", "Thinking", show=False, priority=True),
        Binding("ctrl+y", "copy_answer", "Copy answer", show=False, priority=True),
        Binding("ctrl+e", "export", "Export", show=False, priority=True),
    ]
    BINDINGS.append(Binding("f6", "view_answer", "Full answer", show=False, priority=True))
    BINDINGS += [
        Binding("f5", "theme", "Theme", priority=True),
        Binding("f8", "copy_code", "Copy code", show=False, priority=True),
        Binding("ctrl+l", "clear", "Clear view", show=False, priority=True),
        Binding("ctrl+g", "latest", "Latest", show=False, priority=True),
    ]
    STREAM_INTERVAL = 0.08

    def __init__(self, agent, show_thinking=True, max_tokens=None):
        super().__init__()
        self.agent = agent
        if max_tokens is not None:
            from .console import set_session_metadata

            agent.output_budget(max_tokens)
            set_session_metadata(agent, "output_budget", max_tokens)
        self.running = False
        self.job = None
        self.ready = False
        self.model_info = {}
        self.last_answer = ""
        self.last_tool = None
        self.context_status = "Context calculated on send"
        self.reasoning_status = "Native thinking: model default"
        self.show_thinking = show_thinking
        self.requested_reasoning = self.metadata().get("reasoning", "auto")
        self.transcript_entries = deque()
        self.transcript_characters = 0
        self.transcript_width = None
        self.follow_output = True
        self._reflowing = False
        self.activity = deque(maxlen=24)
        self.sidebar_open = False
        self.phase = "Ready"
        self.context_used = None
        self.context_limit = None
        self.context_required = False
        self._pending = ""
        self._thought = ""
        self._answer = ""
        self._stream_id = 0
        self._dirty = False
        self._last_flush = 0
        self._reflow_timer = None
        self._resource_busy = False
        self._reasoning_signature = None
        self.started = None
        self.last_status = None
        self.resource_sample = None
        self.unseen_output = False
        self.turns = 0
        self._motion_start = time.monotonic()
        self._welcome_body = None
        self.palette = palette(agent.store.setting("terminal_theme", DEFAULT_THEME))
        agent.approver = self.approve

    async def approve(self, request):
        """Show the approval dialog and wait for the user's decision."""
        decision = asyncio.get_running_loop().create_future()
        self.phase = "Waiting for approval"
        self.update_status()

        def done(value):
            if not decision.done():
                decision.set_result(value or "deny")

        self.push_screen(Approval(request), done)
        try:
            result = await decision
        finally:
            self.phase = "Generating"
            self.update_status()
        label = {"once": "allowed once", "session": "allowed for this session"}.get(result, "denied")
        self.write_log(f'{request["tool"]} {label}', role="notice" if result == "deny" else "muted")
        return result

    def get_theme_variable_defaults(self):
        return palette(None).variables()

    def metadata(self):
        return json.loads(
            self.agent.store.query(
                "SELECT metadata_json FROM terminal_sessions WHERE conversation_id=?", (self.agent.session,)
            )[0]["metadata_json"]
        )

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(gradient("◆ fih", palette(None).primary, palette(None).accent), id="brand")
            yield Static("Local workspace", id="workspace-title", markup=False)
            yield Static("", id="resource-line", markup=False)
        with Horizontal(id="toolbar"):
            yield Button("Models", id="model-picker")
            yield Button("New", id="new-button")
            yield Button("Sessions", id="sessions-button")
            yield Button("Settings", id="settings-button")
            yield Button("Menu", id="menu-button")
        with Horizontal(id="body"):
            with Vertical(id="chat-area"):
                yield Static("", id="welcome")
                yield Transcript(
                    id="transcript",
                    wrap=True,
                    min_width=1,
                    highlight=False,
                    markup=False,
                    max_lines=4000,
                    auto_scroll=False,
                )
                yield Static("", id="live", markup=False)
            with Vertical(id="sidebar"):
                yield Static("Session settings", classes="section-label")
                yield Static(str(self.agent.workspace), id="workspace", markup=False)
                yield Static("Model", classes="section-label")
                models = [("Auto · task routing", "auto")]
                if self.agent.model != "auto":
                    models.append((self.agent.model, self.agent.model))
                yield Select(models, value=self.agent.model, allow_blank=False, id="model")
                yield Static("Native thinking / effort", classes="section-label")
                effort = [("Auto · native default", "auto")]
                key = self.reasoning_key()
                if key != "auto":
                    effort.append(("Saved · " + key, key))
                yield Select(effort, value=key, allow_blank=False, id="reasoning")
                yield Static("Response length", classes="section-label")
                budget = self.output_key()
                lengths = [
                    ("Unlimited · until model stops", "-1"),
                    ("Auto · fast profile limit", "auto"),
                    ("1024 tokens", "1024"),
                    ("4096 tokens", "4096"),
                    ("8192 tokens", "8192"),
                ]
                if str(budget) not in {v for _, v in lengths}:
                    lengths.append((str(budget) + " tokens", str(budget)))
                yield Select(lengths, value=str(budget), allow_blank=False, id="output-length")
                yield Static("Context capacity", classes="section-label")
                yield Select(
                    self.context_choices(), value=self.context_key(), allow_blank=False, id="context-window"
                )
                yield Static("Access", classes="section-label")
                yield Select(
                    [
                        ("Inspect · read only", "read"),
                        ("Workspace sandbox", "workspace"),
                        ("Host user · your OS account", "full"),
                    ],
                    value=self.agent.access,
                    allow_blank=False,
                    id="access",
                )
                yield Static("Performance", classes="section-label")
                yield Select(
                    [(n.capitalize(), n) for n in ["quiet", "balanced", "maximum"]],
                    value=self.agent.profile,
                    allow_blank=False,
                    id="profile",
                )
                yield Static("", id="identity", markup=False)
                yield Static("", id="metrics", markup=False)
                yield Button("Reconnect runtime", id="reconnect")
                yield Button("Close settings", id="close-settings")
        yield Static("", id="status", markup=False)
        with Horizontal(id="composer"):
            yield PromptEditor(placeholder="Ask fih…  / for commands", id="prompt")
            yield Button("Send", id="send")
        yield Static("", id="composer-hint")
        yield Footer()

    @staticmethod
    def fit(text, width):
        text = safe_display(text)
        width = max(1, width)
        return set_cell_size(text, width - 1) + "…" if cell_len(text) > width else text

    # ---------- presentation helpers ----------
    @staticmethod
    def stamp(value=None):
        try:
            moment = (
                datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone()
                if value
                else datetime.now()
            )
            return moment.strftime("%H:%M")
        except ValueError:
            return ""

    @staticmethod
    def short_model(name):
        return str(name or "").removeprefix("forge-").removesuffix(":latest")

    def write_user(self, text, stamp=""):
        if self.transcript_entries:
            self.write_log("", role="turn-rule")
        self.write_log("You", role="user-head", time=stamp)
        self.write_log(text, role="user")

    @staticmethod
    def argument_summary(name, args):
        if not isinstance(args, dict):
            return ""
        if name == "shell":
            return "$ " + str(args.get("command", "")).replace("\n", " ⏎ ")[:160]
        for key in ("path", "query", "expression", "config"):
            if args.get(key):
                return str(args[key])[:160]
        return ""

    @staticmethod
    def result_summary(result):
        if not isinstance(result, dict):
            return ""
        if result.get("error"):
            return str(result["error"]).splitlines()[0][:200]
        tail = (result.get("stderr") or result.get("stdout") or "").strip().splitlines()
        return tail[-1][:200] if tail else ""

    def motion(self):
        import os

        return not os.environ.get("NO_MOTION") and self.agent.store.setting("terminal_motion", True)

    def welcome_text(self, phase=None, reveal=1.0):
        p = self.palette
        if phase is None or not self.motion():
            out = Text()
            for row in LOGO:
                out.append_text(gradient(row, p.primary, p.accent))
                out.append("\n")
        else:
            out = shimmer_logo(p, phase, reveal)
        if getattr(self, "_welcome_body", None) is None or self._welcome_body[0] != p.name:
            self._welcome_body = (p.name, self.welcome_body())
        out.append_text(self._welcome_body[1])
        return out

    def welcome_body(self):
        p = self.palette
        out = Text()
        out.append("\nWhat are we working on?\n", style="bold " + p.foreground)
        out.append("Ask a question, work on this project, or search your local knowledge.\n\n", style=p.muted)
        tips = [
            ("Ctrl+K", "commands"),
            ("F3", "models"),
            ("F4", "settings"),
            ("Ctrl+O", "sessions"),
            ("F5", "themes"),
            ("F1", "help"),
        ]
        for n, (key, label) in enumerate(tips):
            out.append(f" {key} ", style=f"bold {p.background} on {p.primary}")
            out.append(f" {label}", style=p.muted)
            out.append("\n" if n == 2 else "   ")
        access = {
            "read": ("Inspect · read only", p.accent),
            "workspace": ("Workspace sandbox", p.success),
            "full": (
                "Host user · commands run as your account · "
                + (
                    "approval required"
                    if self.agent.store.setting("terminal_approvals", True)
                    else "approvals OFF"
                ),
                p.warning,
            ),
        }[self.agent.access]
        out.append("\n\nAccess  ", style=p.muted)
        out.append("● " + access[0], style=access[1])
        out.append("\nFolder  ", style=p.muted)
        out.append(safe_display(str(self.agent.workspace)), style=p.foreground)
        try:
            from .console import sessions

            recent = [r for r in sessions(self.agent.store, "", 6) if r["id"] != self.agent.session][:3]
        except Exception:
            recent = []
        if recent:
            out.append("\n\nRecent sessions  ", style=p.muted)
            out.append("Ctrl+O to resume", style="dim " + p.muted)
            for r in recent:
                out.append("\n  ▸ ", style=p.accent)
                out.append(f'#{r["id"]} ', style=p.muted)
                out.append(safe_display(r["title"])[:70], style=p.foreground)
        return out

    def hint_text(self):
        p = self.palette
        out = Text()
        hints = [
            ("Enter", "send"),
            ("Ctrl+J", "newline"),
            ("Alt+↑", "history"),
            ("Ctrl+Y", "copy"),
            ("F8", "copy code"),
            ("Ctrl+G", "latest"),
        ]
        for key, label in hints:
            out.append(key, style="bold " + p.primary)
            out.append(" " + label + "   ", style=p.muted)
        return out

    def phase_style(self):
        p = self.palette
        phase = self.phase.lower()
        if self.running:
            return p.primary
        if phase.startswith(("error", "failed", "runtime unavailable")):
            return p.error
        if phase.startswith(("incomplete", "no answer", "stopped", "stopping")):
            return p.warning
        return p.success

    def set_theme(self, name, persist=True, announce=True):
        if name not in PALETTES:
            raise ValueError("Unknown theme. Choose: " + ", ".join(n.removeprefix("fih-") for n in PALETTES))
        self.palette = palette(name)
        self.theme = name
        if persist:
            self.agent.store.set_setting("terminal_theme", name)
        self.query_one("#brand", Static).update(gradient("◆ fih", self.palette.primary, self.palette.accent))
        self._welcome_body = None
        self.query_one("#welcome", Static).update(self.welcome_text())
        self.query_one("#composer-hint", Static).update(self.hint_text())
        self.reflow_transcript(force=True)
        self._dirty = True
        self.flush_stream(force=True)
        if self.resource_sample:
            self.render_resources()
        if announce:
            self.notify("Theme · " + self.palette.label)

    def action_theme(self):
        original = self.palette.name
        rows = [
            {
                "value": name,
                "title": ("● " if name == original else "  ") + pal.label.split(" · ")[0],
                "detail": pal.label
                + ("\nLight theme" if not pal.dark else "\nDark theme")
                + " · preview applies as you move",
            }
            for name, pal in PALETTES.items()
        ]

        def preview(value):
            if value in PALETTES and value != self.palette.name:
                self.set_theme(value, persist=False, announce=False)

        def chosen(value):
            if value:
                self.set_theme(value)
            elif self.palette.name != original:
                self.set_theme(original, persist=False, announce=False)

        self.push_screen(
            Picker("Themes", rows, on_highlight=preview, initial=list(PALETTES).index(original)), chosen
        )

    def action_clear(self):
        self.transcript_entries.clear()
        self.transcript_characters = 0
        self.query_one("#transcript", RichLog).clear()
        self.follow_output = True
        self.apply_layout()
        self.notify("View cleared. The session history is unchanged; /resume reloads it.")

    def action_latest(self):
        self.follow_output = True
        self.unseen_output = False
        self.query_one("#transcript", RichLog).scroll_end(animate=False)
        self.update_status()

    def action_copy_code(self):
        import re

        blocks = re.findall(r"```[^\n]*\n(.*?)```", self.last_answer or "", flags=re.S)
        if blocks:
            self.copy_to_clipboard(safe_display(blocks[-1].rstrip("\n")))
            self.notify(f"Copied the last code block ({len(blocks[-1].splitlines())} lines).")
        else:
            self.notify("No code block in the latest answer.")

    def write_log(self, text, style=None, markdown=False, stream_id=None, role="", **meta):
        content = safe_display(text)
        if len(content) > 65536:
            content = content[:65536] + "\n[Display limited to64KiB. Export retains stored content.]"
        entry = TranscriptEntry(
            content,
            style or "",
            markdown,
            stream_id,
            role,
            {k: safe_display(v) for k, v in meta.items() if v} or None,
        )
        self.transcript_entries.append(entry)
        self.transcript_characters += len(content)
        while len(self.transcript_entries) > 600 or self.transcript_characters > 262144:
            self.transcript_characters -= len(self.transcript_entries.popleft().plain)
        log = self.query_one("#transcript", RichLog)
        follow = self.follow_output
        if not follow and self.running:
            self.unseen_output = True
        log.write(entry.render(self.palette), scroll_end=follow)
        self.query_one("#welcome").display = False

    def schedule_reflow(self):
        if self._reflow_timer:
            self._reflow_timer.stop()
        self._reflow_timer = self.set_timer(0.09, self.reflow_transcript)

    def reflow_transcript(self, force=False):
        if not self.ready or not self.query("#transcript"):
            return
        self.apply_layout()
        log = self.query_one("#transcript", RichLog)
        width = max(1, log.scrollable_content_region.width)
        if force or width != self.transcript_width:
            self.transcript_width = width
            position = log.scroll_y
            follow = self.follow_output
            self._reflowing = True
            try:
                with self.batch_update():
                    log.clear()
                    for entry in self.transcript_entries:
                        log.write(entry.render(self.palette), width=width, scroll_end=False)
            finally:
                self._reflowing = False
            if follow:
                log.scroll_end(animate=False)
            else:
                log.scroll_to(y=position, animate=False)
        self.update_status()

    def reset_view(self):
        self._welcome_body = None
        self.transcript_entries.clear()
        self.transcript_characters = 0
        self.query_one("#transcript", RichLog).clear()
        self.follow_output = True
        self.last_answer = ""
        self.activity.clear()
        self.last_tool = None
        self._pending = ""
        self._thought = ""
        self._answer = ""
        self.context_used = None
        self.context_limit = None
        self.context_required = False
        self.phase = "Ready"
        self.last_status = None
        self.query_one("#live", Static).update("")
        self.query_one("#welcome").display = True
        editor = self.query_one("#prompt", PromptEditor)
        editor.entries = []
        editor.position = 0
        for m in self.agent.history()[-50:]:
            if m["role"] == "user":
                editor.remember(m["content"])
        self.show_history(self.agent.history()[-30:])

    def show_history(self, messages):
        for message in messages:
            meta = json.loads(message.get("metadata_json", "{}"))
            role = message["role"]
            if meta.get("thinking"):
                self.add_activity("Native thinking · " + str(message.get("model")), meta["thinking"])
            if role == "tool" or meta.get("tool_calls"):
                self.add_activity(
                    "Stored tool exchange",
                    message["content"] + "\n" + json.dumps(meta.get("tool_calls", []), ensure_ascii=False),
                )
                if not message["content"]:
                    continue
            if role in {"user", "assistant"}:
                stamp = self.stamp(message.get("created_at"))
                if role == "user":
                    self.write_user(message["content"], stamp)
                else:
                    self.write_log(
                        "fih",
                        role="assistant-head",
                        model=self.short_model(message.get("model") or ""),
                        time=stamp,
                    )
                    self.write_answer(message["content"])
                    self.last_answer = message["content"]
            status = meta.get("status")
            if (
                status
                in {"output_limit", "empty_response", "failed", "cancelled", "interrupted", "time_limit"}
                or meta.get("metrics", {}).get("done_reason") == "length"
            ):
                self.write_log(
                    "Incomplete response · "
                    + str(status or "output limit")
                    + ". The saved request is available in history.",
                    role="done-bad",
                )

    def apply_layout(self):
        screen = getattr(self, "workspace_screen", self.screen)
        compact = self.size.width < 100
        screen.set_class(compact, "compact")
        screen.set_class(self.size.height < 25, "short")
        screen.set_class(self.size.width < 60, "narrow")
        self.query_one("#welcome").display = not self.transcript_entries and self.size.height >= 25
        self.query_one("#sidebar").display = self.sidebar_open
        self.query_one("#sidebar").styles.width = "100%" if compact else 46
        self.query_one("#chat-area").display = not (compact and self.sidebar_open)
        self.query_one("#settings-button", Button).label = "Close" if self.sidebar_open else "Settings"
        self.update_status()

    def on_resize(self, event):
        if self.ready:
            self.apply_layout()
            self.schedule_reflow()

    def reasoning_key(self):
        return (
            "on"
            if self.requested_reasoning is True
            else "off" if self.requested_reasoning is False else self.requested_reasoning
        )

    def output_key(self):
        budget = self.agent.output_budget()
        return "auto" if budget["requested"] == "auto" else str(budget["effective"])

    def context_key(self):
        return str(self.agent.context_budget()["requested"])

    def context_choices(self):
        choices = [("Auto · grow up to 32K", "auto")] + [
            (f"{n//1024}K · native/memory checked", str(n))
            for n in (4096, 8192, 16384, 32768, 65536, 131072, 262144)
        ]
        key = self.context_key()
        if key not in {value for _, value in choices}:
            choices.append((key + " tokens", key))
        return choices

    def sync_controls(self):
        self.requested_reasoning = self.metadata().get("reasoning", "auto")
        for field in ["model", "access", "profile"]:
            selector = self.query_one("#" + field, Select)
            with selector.prevent(Select.Changed):
                try:
                    selector.value = getattr(self.agent, field)
                except Exception:
                    pass
        length = self.output_key()
        selector = self.query_one("#output-length", Select)
        options = [
            ("Unlimited · until model stops", "-1"),
            ("Auto · fast profile limit", "auto"),
            ("1024 tokens", "1024"),
            ("4096 tokens", "4096"),
            ("8192 tokens", "8192"),
        ]
        if str(length) not in {v for _, v in options}:
            options.append((str(length) + " tokens", str(length)))
        with selector.prevent(Select.Changed):
            selector.set_options(options)
            selector.value = str(length)
        selector = self.query_one("#context-window", Select)
        with selector.prevent(Select.Changed):
            selector.set_options(self.context_choices())
            selector.value = self.context_key()
        self.update_identity()
        self.update_status()

    def update_identity(self):
        model = self.model_info.get(self.agent.model)
        from .runtime import reasoning_choices

        choices = reasoning_choices(model)
        key = self.reasoning_key()
        if not model and self.agent.model != "auto" and key not in {v for _, v in choices}:
            choices = [*choices, ("Saved · " + key + " (metadata pending)", key)]
        if key not in {v for _, v in choices} and (model or self.agent.model == "auto"):
            from .console import set_session_metadata

            self.write_log(
                f"Saved effort {key!r} does not apply to this model; restored native default.", role="notice"
            )
            self.requested_reasoning = "auto"
            key = "auto"
            set_session_metadata(self.agent, "reasoning", "auto")
        signature = (tuple(choices), key)
        if signature != self._reasoning_signature:
            selector = self.query_one("#reasoning", Select)
            with selector.prevent(Select.Changed):
                selector.set_options(choices)
                selector.value = key if key in {v for _, v in choices} else "auto"
            self._reasoning_signature = signature
        text = "Auto selects a model for the task and available memory. F3 shows model uses and limitations."
        if model:
            text = (
                f'{model.get("size",0)/2**30:.1f}GiB · {model.get("details",{}).get("quantization_level","unknown precision")}\n'
                + ", ".join(model.get("capabilities", []))
            )
            text += "\nFit estimate: " + model.get("capacity", {}).get("classification", "unknown")
            text += "\n" + model.get("guide", {}).get("suggested_use", "Quality not yet evaluated.")
            if model.get("generation_blocked_reason"):
                text += "\nUnavailable: " + model["generation_blocked_reason"]
        self.query_one("#identity", Static).update(safe_display(text))

    async def on_mount(self):
        for pal in PALETTES.values():
            self.register_theme(pal.theme())
        self.theme = self.palette.name
        self.query_one("#brand", Static).update(gradient("◆ fih", self.palette.primary, self.palette.accent))
        self.query_one("#welcome", Static).update(self.welcome_text())
        self.query_one("#composer-hint", Static).update(self.hint_text())
        self.workspace_screen = self.screen
        self.ready = True
        self.reset_view()
        self.apply_layout()
        self.query_one("#prompt", PromptEditor).focus()
        self.set_interval(self.STREAM_INTERVAL, self.flush_stream)
        self.set_interval(1, self.update_status)
        self.set_interval(0.1, self.tick)
        self.set_interval(4, self.refresh_resources)
        self.run_worker(self.load_models(), group="metadata", exclusive=True, exit_on_error=False)
        self.run_worker(self.refresh_resources(), group="resources", exclusive=True, exit_on_error=False)

    async def load_models(self):
        try:
            models = await asyncio.wait_for(self.agent.provider.models(), 15)
            sample = await asyncio.to_thread(resources, self.agent.store.data_dir)
            self.model_info = {m["name"]: dict(m, capacity=estimate_capacity(m, sample)) for m in models}
            choices = [("Auto · task routing", "auto")]
            for model in list(self.model_info.values()):
                for alias in model.get("aliases", []):
                    self.model_info.setdefault(alias, model)
                if "completion" not in model.get("capabilities", []):
                    continue
                label = model["name"].removeprefix("forge-").removesuffix(":latest")
                choices.append((label, model["name"]))
            if self.agent.model != "auto" and self.agent.model not in {v for _, v in choices}:
                choices.append((self.agent.model, self.agent.model))
            selector = self.query_one("#model", Select)
            with selector.prevent(Select.Changed):
                selector.set_options(choices)
                selector.value = self.agent.model
            self.sync_controls()
        except Exception as exc:
            self.add_activity("Runtime unavailable", str(exc))
            self.phase = "Runtime unavailable · Settings → Reconnect"
            self.update_status()
            self.notify(
                "Runtime unavailable. Reconnect in Settings; your input stays editable.", severity="warning"
            )

    def update_status(self, text=None):
        if not self.ready or not self.query("#status"):
            return
        if text:
            self.context_status = text
        p = self.palette
        width = max(12, self.size.width - (2 if self.size.width < 100 else 4))
        model = self.short_model(self.agent.model)
        scope, scope_colour = {
            "read": ("Inspect", p.accent),
            "workspace": ("Workspace", p.success),
            "full": ("Host user", p.warning),
        }[self.agent.access]
        phase = "Queued" if getattr(self.agent.manager, "waiting", 0) else self.phase
        elapsed = f" {time.monotonic()-self.started:.0f}s" if self.running and self.started else ""
        job = f" · job {self.agent.job_id}" if self.running and getattr(self.agent, "job_id", None) else ""
        output = self.agent.output_budget()["effective"]
        output = "unlimited" if output == -1 else str(output)
        narrow = width < 90
        sep = Text(" · " if narrow else "  │  ", style=p.border)
        first = Text()
        first.append(
            (spinner(time.monotonic()) if self.running else "●") + " ", style="bold " + self.phase_style()
        )
        first.append(phase + elapsed + job, style="bold " + self.phase_style())
        first.append_text(sep)
        first.append("● ", style=scope_colour)
        first.append(scope, style=scope_colour)
        first.append_text(sep)
        first.append(model, style="bold " + p.foreground)
        first.append_text(sep)
        first.append(self.agent.profile, style=p.muted)
        first.append_text(sep)
        first.append(f"#{self.agent.session}", style=p.muted)
        if self.unseen_output and not self.follow_output:
            first.append_text(sep)
            first.append("↓ new output · Ctrl+G", style="bold " + p.accent)
        second = Text()
        if self.context_limit:
            fraction = (self.context_used or 0) / self.context_limit
            if not narrow:
                second.append("Context ", style=p.muted)
                second.append_text(meter(fraction, 8, level_colour(p, fraction), p.border))
                second.append(" ")
            label = "required " if self.context_required else "" if narrow else "total "
            second.append(
                f"{label}~{self.context_used}/{self.context_limit}",
                style=(
                    p.error
                    if self.context_required
                    else level_colour(p, fraction) if narrow else p.foreground
                ),
            )
        else:
            second.append(f"Context {self.context_key()}" + ("" if narrow else " · on send"), style=p.muted)
        second.append_text(sep)
        second.append("output ", style=p.muted)
        second.append(output, style=p.foreground)
        second.append_text(sep)
        second.append("Thinking ", style=p.muted)
        second.append(str(self.reasoning_key()), style=p.thinking)
        for line in (first, second):
            line.truncate(width, overflow="ellipsis")
        self.query_one("#status", Static).update(Text("\n").join([first, second]))
        title = Text()
        title.append(self.agent.workspace.name or str(self.agent.workspace), style="bold " + p.foreground)
        title.append("  /  ", style=p.border)
        title.append(self.session_title(), style=p.muted)
        title.truncate(max(10, self.size.width - (60 if self.size.width >= 100 else 12)), overflow="ellipsis")
        self.query_one("#workspace-title", Static).update(title)
        self.query_one("#workspace", Static).update(safe_display(str(self.agent.workspace)))
        self.query_one("#model-picker", Button).label = self.fit(
            "◆ " + model + "  ▾", max(8, self.size.width - (12 if self.size.width < 60 else 40))
        )
        send = self.query_one("#send", Button)
        send.label = "■ Stop" if self.running else "Send ⏎"
        send.set_class(self.running, "busy")

    def session_title(self):
        try:
            title = self.agent.store.query(
                "SELECT title FROM conversations WHERE id=?", (self.agent.session,)
            )[0]["title"]
        except Exception:
            title = ""
        return f"#{self.agent.session} " + safe_display(title or "session")

    def tick(self):
        if self.running:
            self.update_status()
        if not self.ready or not self.motion():
            return
        screen = getattr(self, "workspace_screen", None)
        if screen is None or not screen.is_attached:
            return
        from textual.css.query import NoMatches

        try:
            brand = screen.query_one("#brand", Static)
            welcome = screen.query_one("#welcome", Static)
        except NoMatches:
            return
        phase = time.monotonic() - self._motion_start
        brand.update(pulse_brand(self.palette, phase, self.running))
        if welcome.display:
            welcome.update(self.welcome_text(phase, min(1.0, phase / 0.9)))

    def render_resources(self):
        sample = self.resource_sample
        p = self.palette
        gpu = sample["gpus"][0] if sample["gpus"] else {}
        memory = sample["memory"]
        available = memory["available_bytes"] / 2**30
        total_ram = (memory.get("total_bytes") or 0) / 2**30
        used = (gpu.get("memory_used_bytes") or 0) / 2**30
        total = (gpu.get("memory_total_bytes") or 0) / 2**30
        ram_used = 1 - available / total_ram if total_ram else None
        gpu_used = used / total if total else None
        line = Text()
        line.append("RAM ", style=p.muted)
        line.append_text(meter(ram_used, 5, level_colour(p, ram_used), p.border))
        line.append(f" {available:.1f}G free", style=p.foreground)
        if total:
            line.append("   GPU ", style=p.muted)
            line.append_text(meter(gpu_used, 5, level_colour(p, gpu_used), p.border))
            line.append(f" {used:.1f}/{total:.0f}G", style=p.foreground)
        temperature = gpu.get("temperature_c")
        if temperature:
            line.append(
                f"  {temperature}°C",
                style=p.error if temperature >= 85 else p.warning if temperature >= 75 else p.muted,
            )
        self.query_one("#resource-line", Static).update(line)
        self.query_one("#metrics", Static).update(
            f'RAM available {available:.1f}GiB\nGPU {used:.1f}/{total:.1f}GiB\nTemperature {temperature or "—"}°C'
        )

    async def refresh_resources(self):
        if self._resource_busy:
            return
        self._resource_busy = True
        try:
            self.resource_sample = await asyncio.to_thread(resources, self.agent.store.data_dir)
            self.render_resources()
        except Exception as exc:
            self.add_activity("Resource monitor", str(exc))
        finally:
            self._resource_busy = False

    async def on_select_changed(self, event: Select.Changed):
        if not self.ready or event.value is Select.BLANK or event.value != event.select.value:
            return
        field = event.select.id
        if field not in {"model", "access", "profile", "reasoning", "output-length", "context-window"}:
            return
        old = (
            self.context_key()
            if field == "context-window"
            else (
                self.output_key()
                if field == "output-length"
                else self.reasoning_key() if field == "reasoning" else getattr(self.agent, field)
            )
        )
        if str(event.value) == old:
            return
        if self.running:
            with event.select.prevent(Select.Changed):
                event.select.value = old
            self.notify("Stop or finish the task before changing its settings.", severity="warning")
            return
        try:
            if field == "output-length":
                await command(self.agent, "/budget " + str(event.value))
            elif field == "context-window":
                await command(self.agent, "/context " + str(event.value))
                self.context_used = None
                self.context_limit = None
                self.context_required = False
            elif field == "reasoning":
                await command(self.agent, "/reasoning " + str(event.value))
                self.requested_reasoning = self.metadata().get("reasoning", "auto")
            else:
                setattr(self.agent, field, str(event.value))
                self.agent.save_settings()
            self.update_identity()
            self.update_status()
        except Exception as exc:
            if field not in {"reasoning", "output-length", "context-window"}:
                setattr(self.agent, field, old)
            with event.select.prevent(Select.Changed):
                event.select.value = old
            self.notify(safe_display(str(exc)), severity="error")

    async def on_prompt_editor_submitted(self, event: PromptEditor.Submitted):
        if self.running:
            self.notify("Task running. Stop it with Escape; your draft is preserved.")
            return
        line = event.text.strip()
        if not line:
            return
        if len(line) > 50000:
            self.notify("Request exceeds50,000characters. Import a file instead.", severity="error")
            return
        event.editor.remember(line)
        event.editor.load_text("")
        if line in {"/quit", "/exit"}:
            await self.action_quit()
            return
        if not line.startswith("/"):
            self.write_user(line, self.stamp())
        self.running = True
        self.started = time.monotonic()
        self.phase = "Preparing"
        self.update_status()
        self.job = self.run_worker(self.submit(line), exclusive=True, group="turn", exit_on_error=False)

    def add_activity(self, title, content):
        text = safe_display(content)
        if len(text) > 32768:
            text = (
                text[:16384]
                + "\n[Middle omitted from activity preview; Ctrl+E exports stored records.]\n"
                + text[-16384:]
            )
        self.activity.append({"title": safe_display(title), "content": text})

    async def tool_card(self, event):
        result = event.get("result", {})
        code = result.get("exit_code") if isinstance(result, dict) else None
        failed = isinstance(result, dict) and (
            result.get("error") or code not in (None, 0) or result.get("timed_out") or result.get("cancelled")
        )
        title = (
            event.get("name", "Tool")
            + " · "
            + ("failed" if failed else "finished")
            + (f" · exit {code}" if code is not None else "")
        )
        content = json.dumps(result, ensure_ascii=False, indent=2)
        if isinstance(result, dict) and result.get("checkpoint_id"):
            try:
                content += "\n\nFile diff\n" + checkpoint_diff(self.agent, result["checkpoint_id"])
            except Exception as exc:
                content += "\nDiff unavailable: " + str(exc)
        self.add_activity(title, content)
        self.last_tool = self.activity[-1]
        self.write_log(
            title,
            role="tool-fail" if failed else "tool-ok",
            hint="F2 details",
            detail=self.result_summary(result) if failed else "",
        )

    def flush_stream(self, force=False):
        if not self.ready or not self.query("#live"):
            return
        if not self._dirty and not force:
            return
        now = time.monotonic()
        if not force and now - self._last_flush < self.STREAM_INTERVAL:
            return
        self._last_flush = now
        self._dirty = False
        boundary = self._pending.rfind("\n") + 1
        if not boundary and len(self._pending) > 2048:
            boundary = self._pending.rfind(" ", 0, 2048) + 1 or 2048
        if boundary:
            self.write_log(self._pending[:boundary].rstrip("\n"), stream_id=self._stream_id)
            self._pending = self._pending[boundary:]
        if self._pending:
            self.query_one("#live", Static).update(Text(safe_display(self._pending[-4096:])))
        elif self._thought and self.show_thinking and not self._answer:
            p = self.palette
            preview = Text(spinner(time.monotonic()) + " Thinking", style="bold italic " + p.thinking)
            preview.append("  F2 to inspect", style="dim " + p.muted)
            preview.append("\n" + safe_display(self._thought[-360:]), style="italic " + p.thinking)
            self.query_one("#live", Static).update(preview)
        else:
            self.query_one("#live", Static).update("")

    def finish_segment(self):
        if self._thought:
            self.add_activity("Native thinking", self._thought)
        if self._answer:
            self.transcript_entries = deque(
                e for e in self.transcript_entries if e.stream_id != self._stream_id
            )
            self.transcript_characters = sum(len(e.plain) for e in self.transcript_entries)
            # Replace only this streaming segment once, rendering complete Markdown.
            self.write_answer(self._answer)
            self.reflow_transcript(force=True)
        self._pending = ""
        self._answer = ""
        self._thought = ""
        self._dirty = False
        self._stream_id += 1
        self.query_one("#live", Static).update("")

    def write_answer(self, text):
        """Keep copy/export complete; bound only the visible transcript window."""
        if len(text) <= 16384:
            self.write_log(text, markdown=True)
            return
        visible_limit = min(163840, max(8192, (self.size.width - 8) * 1800))
        if len(text) > visible_limit or text.count("\n") > 1800:
            head = "\n".join(text[: visible_limit // 2].split("\n")[:800])
            tail = "\n".join(text[-visible_limit // 2 :].split("\n")[-800:])
            text = (
                head
                + "\n[Display excerpt. F6 opens every page; Ctrl+Y copies the full answer; Ctrl+E exports it.]\n"
                + tail
            )
        for start in range(0, len(text), 8192):
            self.write_log(text[start : start + 8192])

    async def submit(self, line):
        self.last_status = None
        try:
            if line.startswith("/"):
                if line in {"/models", "/sessions", "/help", "/jobs", "/theme", "/clear", "/copycode"}:
                    {
                        "/models": self.action_models,
                        "/sessions": self.action_sessions,
                        "/help": self.action_help,
                        "/jobs": self.action_jobs,
                        "/theme": self.action_theme,
                        "/clear": self.action_clear,
                        "/copycode": self.action_copy_code,
                    }[line]()
                    return
                if line.startswith("/motion"):
                    value = line.split(None, 1)[1].strip().lower() if " " in line else ""
                    if value in {"on", "off"}:
                        self.agent.store.set_setting("terminal_motion", value == "on")
                    if not self.motion():
                        self.query_one("#welcome", Static).update(self.welcome_text())
                        self.query_one("#brand", Static).update(
                            gradient("◆ fih", self.palette.primary, self.palette.accent)
                        )
                    self.notify("Motion " + ("on" if self.motion() else "off") + " · /motion on|off")
                    return
                if line.startswith("/theme "):
                    name = line.split(None, 1)[1].strip().lower()
                    self.set_theme(name if name.startswith("fih-") else "fih-" + name)
                    return
                previous = self.agent.session
                result = await command(self.agent, line)
                if previous != self.agent.session:
                    self.reset_view()
                if line.startswith("/context "):
                    self.context_used = None
                    self.context_limit = None
                    self.context_required = False
                if result:
                    self.write_log(result)
                self.sync_controls()
                return
            if line.startswith("!"):
                self.agent.stop = asyncio.Event()
                self.phase = "Running command"
                self.update_status()
                result = await self.agent.tools.dispatch("shell", {"command": line[1:]}, self.agent.stop)
                await self.tool_card({"name": "shell", "result": result})
                return
            self.last_answer = ""
            self._answer = ""
            self._pending = ""
            self._thought = ""
            self._stream_id += 1
            self.unseen_output = False
            self.context_used = None
            self.context_limit = None
            self.context_required = False
            self.update_status()
            async for event in self.agent.run(line):
                kind = event["type"]
                if kind == "token":
                    if not self._answer:
                        self.phase = "Answering"
                    self._pending = (self._pending + event["text"])[-65536:]
                    self._answer += event["text"]
                    self.last_answer = self._answer
                    self._dirty = True
                    self.flush_stream()
                elif kind == "thinking":
                    self.phase = "Thinking"
                    self._thought = (self._thought + event["text"])[-65536:]
                    self._dirty = True
                    self.flush_stream()
                elif kind == "start":
                    self.finish_segment()
                    control = event.get("reasoning", {})
                    self.reasoning_status = "Native thinking: " + (
                        str(control.get("effective")) if control.get("supported") else "not exposed"
                    )
                    self.context_used = (
                        event.get("estimated_input_tokens", 0) + event.get("output_reserve", 0) + 128
                    )
                    self.context_limit = event.get("context_limit")
                    self.context_required = False
                    self.phase = "Generating"
                    self.write_log(
                        "fih",
                        role="assistant-head",
                        model=self.short_model(event["model"]),
                        time=self.stamp(),
                    )
                    self.add_activity(
                        "Generation · step " + str(event.get("step", 1)),
                        json.dumps(event, ensure_ascii=False, indent=2),
                    )
                    self.update_status()
                elif kind == "citations":
                    self.add_activity("Sources", json.dumps(event["citations"], ensure_ascii=False, indent=2))
                    for c in event["citations"]:
                        self.write_log(
                            "[source:" + str(c["id"]) + "] " + c["filename"],
                            role="source",
                            hint="/sources " + str(c["id"]),
                        )
                elif kind == "tool_start":
                    self.finish_segment()
                    self.phase = "Tool: " + event["name"]
                    self.update_status()
                    self.add_activity(
                        "Running " + event["name"],
                        json.dumps(event["arguments"], ensure_ascii=False, indent=2),
                    )
                    self.write_log(
                        "Running " + event["name"] + "…",
                        role="tool-run",
                        detail=self.argument_summary(event["name"], event.get("arguments")),
                    )
                elif kind == "tool_result":
                    await self.tool_card(event)
                elif kind in {"error", "warning"}:
                    self.finish_segment()
                    self.write_log(
                        ("Error: " if kind == "error" else "Notice: ") + event["error"],
                        role="error" if kind == "error" else "notice",
                    )
                    if event.get("context_budget"):
                        budget = event["context_budget"]
                        self.context_used = budget["required_tokens"]
                        self.context_limit = budget["context_limit"]
                        self.context_required = True
                        self.add_activity("Context capacity", json.dumps(budget, indent=2))
                    self.last_status = "failed" if kind == "error" else self.last_status
                elif kind == "done":
                    self.finish_segment()
                    self.last_status = event["status"]
                    self.phase = {
                        "completed": "Ready",
                        "cancelled": "Stopped",
                        "output_limit": "Incomplete · output limit",
                        "empty_response": "No answer returned",
                    }.get(event["status"], event["status"].replace("_", " ").capitalize())
                    self.write_log(
                        event["status"].replace("_", " ")
                        + " · "
                        + str(event.get("steps", 0))
                        + f' steps · {event.get("seconds",0):.1f}s',
                        role="done-ok" if event["status"] == "completed" else "done-bad",
                    )
            self.finish_segment()
        except Exception as exc:
            self.finish_segment()
            self.last_status = "failed"
            self.phase = "Error"
            self.write_log("Error: " + str(exc), role="error")
        finally:
            if line.startswith(("/", "!")) and self.phase in {"Preparing", "Running command"}:
                self.phase = "Ready" if self.last_status is None else "Error"
            self.running = False
            self.started = None
            self.update_status()
            editor = self.query_one("#prompt", PromptEditor)
            if (
                self.last_status
                and self.last_status != "completed"
                and not editor.text
                and not line.startswith(("/", "!"))
            ):
                editor.load_text(line)
            if self.screen is self.workspace_screen:
                editor.focus()

    def action_settings(self):
        self.sidebar_open = not self.sidebar_open
        self.apply_layout()
        self.schedule_reflow()
        if self.sidebar_open:
            self.query_one("#model", Select).focus()
        else:
            self.query_one("#prompt", PromptEditor).focus()

    def action_models(self):
        rows = [
            {
                "value": "auto",
                "title": "Auto · choose for the task",
                "detail": "Fast Qwen for everyday chat; Gemma for substantial agents. Native capability and live memory checks apply.",
            }
        ]
        seen = set()
        for m in self.model_info.values():
            if m["name"] in seen or "completion" not in m.get("capabilities", []):
                continue
            seen.add(m["name"])
            caps = ", ".join(m.get("capabilities", []))
            fit = m.get("capacity", {}).get("classification", "unknown")
            rows.append(
                {
                    "value": m["name"],
                    "title": m["name"].removeprefix("forge-").removesuffix(":latest")
                    + f'  {m.get("size",0)/2**30:.1f}G  {fit}',
                    "detail": m.get("guide", {}).get("suggested_use", "Untested model")
                    + "\n"
                    + caps
                    + " · "
                    + m.get("runtime", "Ollama")
                    + "\n"
                    + m.get("digest", "")[:24]
                    + (
                        "\nUnavailable: " + m["generation_blocked_reason"]
                        if m.get("generation_blocked_reason")
                        else ""
                    ),
                }
            )

        async def chosen(value):
            if not value:
                return
            if self.running:
                self.notify("Finish or stop the current task before switching models.")
                return
            await self.apply_command("/model " + value)

        self.push_screen(Picker("Choose a model", rows), chosen)

    def action_sessions(self):
        from .console import sessions

        def rows(query=""):
            return [
                {
                    "value": str(r["id"]),
                    "title": f'#{r["id"]}  ' + r["title"],
                    "detail": r["workspace"]
                    + "\n"
                    + r["access"]
                    + " · "
                    + r["profile"]
                    + " · "
                    + r["model"]
                    + "\n"
                    + (r.get("matching_excerpt") or ""),
                }
                for r in sessions(self.agent.store, query, 100)
            ]

        async def chosen(value):
            if value:
                await self.apply_command("/resume " + value)

        self.push_screen(Picker("Sessions · search titles and messages", rows(), searcher=rows), chosen)

    async def apply_command(self, line):
        if self.running:
            self.notify("Finish or stop the active task first.")
            return
        previous = self.agent.session
        try:
            result = await command(self.agent, line)
            if self.agent.session != previous:
                self.reset_view()
            if line.startswith("/context "):
                self.context_used = None
                self.context_limit = None
                self.context_required = False
            self.sync_controls()
            if line.startswith("/export"):
                self.notify("Session exported to " + line.removeprefix("/export "))
            elif result and line.startswith("/rename"):
                self.notify("Session renamed")
        except Exception as exc:
            self.notify(safe_display(str(exc)), severity="error")
        self.query_one("#prompt", PromptEditor).focus()

    def action_menu(self):
        rows = [
            ("models", "Models", "Choose a local artifact and inspect its capabilities. F3"),
            ("sessions", "Sessions", "Search and resume conversations. Ctrl+O"),
            ("settings", "Settings", "Change access, performance and native effort. F4"),
            ("activity", "Activity", "Inspect tool results, native thinking and generation details. F2"),
            ("new", "New session", "Start a clean conversation. Ctrl+N"),
            ("knowledge", "Search knowledge", "Find a passage in the local library."),
            ("jobs", "Jobs", "Inspect recent task state and cancellation commands."),
            ("export", "Export session", "Write the complete conversation to a chosen file. Ctrl+E"),
            ("rename", "Rename session", "Give this conversation a useful title."),
            ("workspace", "Change workspace", "Select an existing project directory."),
            (
                "thinking",
                "Toggle thinking preview",
                "Show or hide the native preview; stored evidence remains. Ctrl+T",
            ),
            ("copy", "Copy answer", "Copy the most recent answer. Ctrl+Y"),
            ("code", "Copy last code block", "Copy only the last fenced code block of the latest answer. F8"),
            (
                "theme",
                "Theme",
                "Switch colours with a live preview: Aurora, Ember, Forest, Ocean, Sakura, Contrast, Daylight. F5",
            ),
            ("clear", "Clear view", "Clear the screen; stored history is kept. Ctrl+L"),
            ("answer", "Full answer", "Read every page of the latest answer. F6"),
            ("help", "Keyboard help", "See all terminal commands and shortcuts. F1"),
        ]

        def chosen(value):
            if not value:
                return
            actions = {
                "models": self.action_models,
                "sessions": self.action_sessions,
                "settings": self.action_settings,
                "activity": self.action_expand_tool,
                "new": lambda: self.run_worker(self.action_new()),
                "knowledge": self.action_knowledge,
                "jobs": self.action_jobs,
                "export": self.action_export,
                "rename": lambda: self.prompt_command("Rename session", "/rename "),
                "workspace": lambda: self.prompt_command(
                    "Workspace directory", "/workspace ", str(self.agent.workspace)
                ),
                "thinking": self.action_thinking,
                "copy": self.action_copy_answer,
                "code": self.action_copy_code,
                "theme": self.action_theme,
                "clear": self.action_clear,
                "answer": self.action_view_answer,
                "help": self.action_help,
            }
            actions[value]()

        self.push_screen(
            Picker("Commands", [{"value": k, "title": t, "detail": d} for k, t, d in rows]), chosen
        )

    def prompt_command(self, title, prefix, value=""):
        async def selected(text):
            if text:
                await self.apply_command(prefix + text)

        self.push_screen(TextPrompt(title, value=value), selected)

    def action_export(self):
        self.prompt_command(
            "Export session · destination file", "/export ", f"fih-session-{self.agent.session}.json"
        )

    def action_knowledge(self):
        async def selected(text):
            if text:
                from .knowledge import Knowledge

                try:
                    project = self.agent.store.query(
                        "SELECT project_id FROM conversations WHERE id=?", (self.agent.session,)
                    )[0]["project_id"]
                    hits = await asyncio.to_thread(
                        Knowledge(self.agent.store).conversation_search, text, project
                    )
                    body = (
                        "\n\n".join(f'[source:{h["chunk_id"]}] {h["filename"]}\n{h["text"]}' for h in hits)
                        or "No matching passages. Try a more specific query."
                    )
                    self.push_screen(Details("Knowledge results", body))
                except Exception as exc:
                    self.notify(safe_display(str(exc)), severity="error")

        self.push_screen(TextPrompt("Search local knowledge", "A concept, filename or phrase"), selected)

    def action_jobs(self):
        rows = self.agent.store.query(
            "SELECT id,kind,status,progress,error FROM jobs ORDER BY id DESC LIMIT 50"
        )
        body = "\n".join(
            f'#{r["id"]}  {r["status"]:17}  {r["kind"]}  {r["progress"]*100:.0f}%'
            + ("  " + str(r["error"])[:150] if r["error"] else "")
            for r in rows
        )
        self.push_screen(Details("Jobs · /job ID cancel stops a chosen job", body or "No jobs yet."))

    async def on_button_pressed(self, event: Button.Pressed):
        actions = {
            "model-picker": self.action_models,
            "sessions-button": self.action_sessions,
            "menu-button": self.action_menu,
            "settings-button": self.action_settings,
            "close-settings": self.action_settings,
        }
        if event.button.id in actions:
            actions[event.button.id]()
            return
        if event.button.id == "new-button":
            await self.action_new()
        elif event.button.id == "reconnect":
            self.run_worker(self.load_models(), group="metadata", exclusive=True, exit_on_error=False)
        elif event.button.id == "send":
            if self.running:
                self.action_cancel()
            else:
                self.query_one("#prompt", PromptEditor).action_submit()

    def action_cancel(self):
        if self.screen is not self.workspace_screen:
            # Dismiss (not pop) so the dialog's callback runs, e.g. reverting a theme preview.
            self.screen.dismiss(None)
            return
        for selector in self.query(Select):
            if selector.expanded:
                selector.expanded = False
                selector.focus()
                return
        if self.running:
            self.agent.cancel()
            self.phase = "Stopping"
            self.update_status()
        elif self.sidebar_open:
            self.action_settings()
        else:
            self.notify("No active task to stop.")

    async def action_new(self):
        if self.running:
            self.notify("Stop or finish this task before starting a new session.")
            return
        await self.apply_command("/new")

    def action_help(self):
        keys = (
            "Ctrl+K commands · F3 models · F4 settings · F5 themes · Ctrl+O sessions\n"
            "F2 activity · F6 full answer · Ctrl+Y copy answer · F8 copy code · Ctrl+E export\n"
            "Enter send · Ctrl+J newline · Ctrl+G jump to latest · Ctrl+L clear view · Escape stop/close · Ctrl+Q quit\n\n"
            "Terminal-only: /motion on|off · /theme [graphite|onyx|paper|aurora|ember|forest|ocean|sakura|contrast|daylight] · /clear · /copycode\n\n"
        )
        self.push_screen(Details("fih keyboard and command guide", keys + HELP))

    def action_expand_tool(self):
        parts = [r["title"] + "\n" + r["content"] for r in reversed(self.activity)]
        if self._thought:
            parts.insert(0, "Native thinking · in progress\n" + safe_display(self._thought))
        if self._answer:
            parts.insert(0, "Answer · in progress\n" + safe_display(self._answer))
        self.push_screen(
            Details(
                "Activity · snapshot of native events",
                "\n\n────────────────────\n\n".join(parts)
                or "No activity yet. Tool results, native thinking and settings appear here.",
            )
        )

    def action_thinking(self):
        self.show_thinking = not self.show_thinking
        self._dirty = True
        self.flush_stream(force=True)
        self.notify(
            "Native thinking preview "
            + ("shown" if self.show_thinking else "hidden")
            + ". F2 retains the full available channel."
        )

    def action_copy_answer(self):
        if self.last_answer:
            self.copy_to_clipboard(safe_display(self.last_answer))
            self.notify("Answer copied through the terminal clipboard.")
        else:
            self.notify("No answer to copy in this session.")

    def action_view_answer(self):
        self.push_screen(Details("Full answer", self.last_answer or "No answer in this session yet."))

    async def action_quit(self):
        self.agent.cancel()
        if self.job:
            try:
                await asyncio.wait_for(self.job.wait(), 5)
            except Exception:
                self.job.cancel()
                try:
                    await asyncio.wait_for(self.job.wait(), 2)
                except Exception:
                    pass
        await self.agent.close()
        self.exit()
