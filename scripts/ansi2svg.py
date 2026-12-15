"""Render ANSI-colored terminal output from stdin as an SVG terminal capture.

Usage: python3 ansi2svg.py OUT.svg [TITLE]

The canvas is as wide as the longest line, and at least 60 columns. TITLE becomes the
window title; make_screenshots.sh passes the command that produced the output. The palette is
Rich's SVG export theme with vivid red, green and yellow, close to how a dark terminal shows
the efficiency colors. Needs rich.
"""

import sys

from rich.console import Console
from rich.terminal_theme import TerminalTheme
from rich.text import Text

THEME = TerminalTheme(
    (41, 41, 41),
    (197, 200, 198),
    [(75, 78, 85), (255, 85, 85), (80, 250, 123), (241, 250, 140),
     (96, 138, 177), (152, 114, 159), (104, 160, 179), (197, 200, 198)],
    [(154, 155, 153), (255, 110, 110), (105, 255, 148), (255, 255, 165),
     (25, 132, 233), (255, 44, 122), (57, 130, 128), (253, 253, 197)],
)

out = sys.argv[1]
title = sys.argv[2] if len(sys.argv) > 2 else ""
text = Text.from_ansi(sys.stdin.read().rstrip("\n"))
width = max((len(line) for line in text.plain.splitlines()), default=80)
console = Console(record=True, force_terminal=True, width=max(60, width + 1))
console.print(text)
console.save_svg(out, title=title, theme=THEME)
print("  wrote %s (%d lines)" % (out, text.plain.count("\n") + 1), file=sys.stderr)
