"""Colour themes and small visual helpers for the fih terminal workspace.

Every colour in the TUI comes from the active palette, so switching themes
re-renders the whole transcript consistently. Glyphs are limited to box-drawing,
geometric shapes and braille, which render as single cells in common terminals.
"""

from __future__ import annotations
from dataclasses import dataclass
from rich.text import Text
from textual.theme import Theme
from pygments.style import Style
from pygments.token import (
    Token,
    Comment,
    Keyword,
    Name,
    String,
    Number,
    Operator,
    Punctuation,
    Generic,
    Text as TokenText,
)
from rich.syntax import PygmentsSyntaxTheme


def _mono(background, base, strong, soft, faint):
    class Mono(Style):
        background_color = background
        styles = {
            Token: base,
            TokenText: base,
            Name: base,
            Keyword: "bold " + strong,
            Keyword.Constant: "bold " + strong,
            Name.Function: "bold " + strong,
            Name.Class: "bold " + strong,
            Name.Builtin: strong,
            Name.Decorator: "italic " + soft,
            String: soft,
            String.Doc: "italic " + faint,
            Number: strong,
            Comment: "italic " + faint,
            Operator: soft,
            Punctuation: soft,
            Generic.Heading: "bold " + strong,
            Generic.Deleted: faint,
            Generic.Inserted: strong,
        }

    return PygmentsSyntaxTheme(Mono)


CODE_THEMES = {
    "fih-mono-dark": _mono("#161618", "#d4d4d6", "#ffffff", "#a8a8ad", "#6c6c72"),
    "fih-mono-black": _mono("#0f0f0f", "#d0d0d0", "#ffffff", "#a3a3a3", "#6a6a6a"),
    "fih-mono-light": _mono("#f2f2f2", "#2a2a2a", "#000000", "#555555", "#8a8a8a"),
}


def code_theme(p):
    """Rich Syntax theme for a palette: a named Pygments style or a built-in greyscale one."""
    return CODE_THEMES.get(p.code_theme, p.code_theme)


@dataclass(frozen=True)
class Palette:
    name: str
    label: str
    dark: bool
    background: str
    surface: str
    panel: str
    border: str
    foreground: str
    muted: str
    primary: str
    accent: str
    user: str
    thinking: str
    success: str
    warning: str
    error: str
    code_theme: str

    def theme(self) -> Theme:
        return Theme(
            name=self.name,
            primary=self.primary,
            secondary=self.accent,
            accent=self.accent,
            foreground=self.foreground,
            background=self.background,
            surface=self.surface,
            panel=self.panel,
            success=self.success,
            warning=self.warning,
            error=self.error,
            dark=self.dark,
            variables=self.variables(),
        )

    def variables(self) -> dict[str, str]:
        return {
            "fih-muted": self.muted,
            "fih-border": self.border,
            "fih-user": self.user,
            "fih-thinking": self.thinking,
            "fih-surface": self.surface,
            "fih-panel": self.panel,
            "fih-ink": self.background,
            "footer-key-foreground": self.primary,
            "footer-background": self.surface,
            "footer-description-foreground": self.muted,
            "block-cursor-background": self.primary,
            "block-cursor-foreground": self.background,
            "input-selection-background": self.primary + " 35%",
        }


PALETTES = {
    p.name: p
    for p in [
        Palette(
            "fih-graphite",
            "Graphite · black, white and soft greys",
            True,
            "#0b0b0c",
            "#131314",
            "#1b1b1d",
            "#2c2c2f",
            "#ececec",
            "#8e8e93",
            "#f5f5f5",
            "#b4b4b8",
            "#d6d6d9",
            "#a1a1a6",
            "#a9c7a9",
            "#d8c79a",
            "#e09a9a",
            "fih-mono-dark",
        ),
        Palette(
            "fih-onyx",
            "Onyx · pure black with silver",
            True,
            "#000000",
            "#0a0a0a",
            "#121212",
            "#262626",
            "#f2f2f2",
            "#7c7c7c",
            "#ffffff",
            "#c7c7c7",
            "#e5e5e5",
            "#9a9a9a",
            "#9fc29f",
            "#d4c48f",
            "#de8f8f",
            "fih-mono-black",
        ),
        Palette(
            "fih-paper",
            "Paper · white with ink greys",
            False,
            "#fafafa",
            "#ffffff",
            "#f0f0f0",
            "#d4d4d4",
            "#171717",
            "#6b6b6b",
            "#171717",
            "#525252",
            "#262626",
            "#737373",
            "#3f6f45",
            "#8a6a1f",
            "#a33a3a",
            "fih-mono-light",
        ),
        Palette(
            "fih-aurora",
            "Aurora · violet and teal on deep night",
            True,
            "#0e1017",
            "#151824",
            "#1c2031",
            "#2a3046",
            "#e6e8f2",
            "#8a90a8",
            "#9d8cff",
            "#2dd4bf",
            "#7dd3fc",
            "#c4b5fd",
            "#4ade80",
            "#fbbf24",
            "#fb7185",
            "dracula",
        ),
        Palette(
            "fih-ember",
            "Ember · amber and rose on charcoal",
            True,
            "#130f0d",
            "#1c1613",
            "#261d19",
            "#3a2c25",
            "#f4ebe4",
            "#a8968a",
            "#fb923c",
            "#f43f5e",
            "#fcd34d",
            "#fdba74",
            "#a3e635",
            "#facc15",
            "#ef4444",
            "coffee",
        ),
        Palette(
            "fih-forest",
            "Forest · mint and lime on pine",
            True,
            "#0c130f",
            "#121c16",
            "#19261e",
            "#26382c",
            "#e2efe6",
            "#88a393",
            "#34d399",
            "#a3e635",
            "#6ee7b7",
            "#bef264",
            "#4ade80",
            "#facc15",
            "#f87171",
            "gruvbox-dark",
        ),
        Palette(
            "fih-ocean",
            "Ocean · sky and indigo on abyss",
            True,
            "#09111e",
            "#0e192b",
            "#14223a",
            "#213352",
            "#e2ecf8",
            "#8ca1bf",
            "#38bdf8",
            "#818cf8",
            "#7dd3fc",
            "#a5b4fc",
            "#34d399",
            "#fbbf24",
            "#f87171",
            "nord-darker",
        ),
        Palette(
            "fih-sakura",
            "Sakura · pink and lilac on plum",
            True,
            "#150f14",
            "#1f161d",
            "#291d27",
            "#3d2b3a",
            "#f7e8f1",
            "#b496a8",
            "#f472b6",
            "#c084fc",
            "#f9a8d4",
            "#d8b4fe",
            "#86efac",
            "#fcd34d",
            "#fb7185",
            "dracula",
        ),
        Palette(
            "fih-contrast",
            "Contrast · maximum legibility",
            True,
            "#000000",
            "#0a0a0a",
            "#141414",
            "#5a5a5a",
            "#ffffff",
            "#c8c8c8",
            "#ffd60a",
            "#00e5ff",
            "#7cf7ff",
            "#e0b0ff",
            "#5dff7a",
            "#ffd60a",
            "#ff5c5c",
            "github-dark",
        ),
        Palette(
            "fih-daylight",
            "Daylight · light theme for bright rooms",
            False,
            "#f6f7fb",
            "#ffffff",
            "#eceef5",
            "#cfd3e0",
            "#1b1e2c",
            "#5b6177",
            "#6d4fe0",
            "#0d9488",
            "#0369a1",
            "#7c3aed",
            "#15803d",
            "#b45309",
            "#dc2626",
            "friendly",
        ),
    ]
}
DEFAULT_THEME = "fih-graphite"


def palette(name: str | None) -> Palette:
    return PALETTES.get(name or DEFAULT_THEME, PALETTES[DEFAULT_THEME])


def _rgb(value: str):
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def blend(a: str, b: str, t: float) -> str:
    x, y = _rgb(a), _rgb(b)
    return "#" + "".join(f"{round(p+(q-p)*t):02x}" for p, q in zip(x, y))


def gradient(text: str, start: str, end: str, bold: bool = True) -> Text:
    out = Text()
    n = max(1, len(text) - 1)
    for i, ch in enumerate(text):
        out.append(ch, style=("bold " if bold else "") + blend(start, end, i / n))
    return out


def meter(fraction: float | None, width: int, fill: str, empty: str) -> Text:
    """A compact bar such as ▰▰▰▱▱; the fill colour shifts toward warning/error by caller."""
    width = max(1, width)
    if fraction is None:
        return Text("▱" * width, style=empty)
    filled = max(0, min(width, round(max(0.0, min(1.0, fraction)) * width)))
    return Text("▰" * filled, style=fill) + Text("▱" * (width - filled), style=empty)


def level_colour(p: Palette, fraction: float | None) -> str:
    if fraction is None:
        return p.muted
    return p.error if fraction >= 0.9 else p.warning if fraction >= 0.7 else p.success


SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def spinner(now: float) -> str:
    return SPINNER[int(now * 12) % len(SPINNER)]


LOGO = ("█▀▀ █ █ █", "█▀  █ █▀█", "▀   ▀ ▀ ▀")


def shimmer_logo(p: Palette, phase: float, reveal: float = 1.0) -> Text:
    """The block logo with a moving highlight band; ``reveal`` (0..1) wipes it in from the left."""
    width = max(len(row) for row in LOGO)
    band = (phase % 1.6) * (width + 8) - 4
    out = Text()
    for r, row in enumerate(LOGO):
        for i, ch in enumerate(row):
            if i > reveal * (width + 2) - r or ch == " ":
                out.append(" " if i > reveal * (width + 2) - r else ch)
                continue
            base = blend(p.primary, p.accent, i / max(1, width - 1))
            glow = max(0.0, 1 - abs(i + r * 0.6 - band) / 3.2)
            out.append(ch, style="bold " + blend(base, p.foreground if p.dark else p.background, glow * 0.85))
        out.append("\n")
    return out


def pulse_brand(p: Palette, phase: float, active: bool) -> Text:
    """Top-bar brand; the diamond breathes while a task runs."""
    if not active:
        return gradient("◆ fih", p.primary, p.accent)
    t = (1 + __import__("math").sin(phase * 6.0)) / 2
    out = Text(
        "◆" if t > 0.35 else "◇", style="bold " + blend(p.accent, p.foreground if p.dark else p.primary, t)
    )
    out.append_text(gradient(" fih", p.primary, p.accent))
    return out
