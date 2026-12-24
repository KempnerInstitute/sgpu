"""Check public documentation and user-facing text against the release style rules.

Markdown, the example templates, the text of the SVG figures, the messages and usage text of
the shell scripts, the container definition and the workflows, and the strings in the package
and its scripts, read as the program prints them, must use US spelling and must not use em
dashes, a spaced double hyphen as a
dash, Markdown or HTML emphasis, task markers, or AI attributions. README.md must reference
images by relative paths to files in the tree, so they show while the repository is private,
or by badge URLs from shields.io, the repository's workflows or Codecov,
must link only to files that are in the tree or to absolute URLs, and must not tell readers to
install sgpu, an unrelated project on PyPI, by name from an index. Code blocks, code spans
and URLs are ignored, and so
is the -- that ends a shell command's options, and so is an indented line of a package string
that holds only a command registering the sgpu server with an MCP client (claude mcp add,
codex mcp add).

    python tools/check_docs.py
"""

import ast
import html
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

BADGES = ("https://img.shields.io/badge/",
          "https://img.shields.io/pypi/v/sgpu-tools",
          "https://github.com/KempnerInstitute/sgpu/actions/workflows/",
          "https://codecov.io/gh/KempnerInstitute/sgpu/")

BRITISH = re.compile(
    r"\b(?:un|re|mis|pre)?(colours?|coloured|colouring|greys?|greyed|behaviours?|"
    r"optimis(?:e|ed|es|ing|ation)|"
    r"organis(?:e|ed|es|ing|ation)|recognis(?:e|ed|es|ing)|summaris(?:e|ed|es|ing)|"
    r"initialis(?:e|ed|es|ing)|normalis(?:e|ed|es|ing)|serialis(?:e|ed|es|ing)|"
    r"analyse|analysed|analysing|centres?|favour(?:s|ed|ite)?|honour|labour|licence|"
    r"cancelled|cancelling|modelling|labelled|labelling|travelled|signalled|signalling|"
    r"levelled|artefacts?|catalogue[ds]?|programmes?|whilst|amongst|learnt|spelt|"
    r"pseudonymis(?:e|ed|es|ing)|minimis(?:e|ed|es|ing)|maximis(?:e|ed|es|ing)|"
    r"prioritis(?:e|ed|es|ing)|utilis(?:e|ed|es|ing|ation)|realis(?:e|ed|es|ing)|"
    r"specialis(?:e|ed|es|ing)|randomis(?:e|ed|es|ing)|parallelis(?:e|ed|es|ing))\b",
    re.IGNORECASE)

ATTRIBUTION = re.compile(r"\b(Claude|Anthropic|Codex|ChatGPT|OpenAI|Copilot|Gemini|LLM|"
                         r"AI[- ]generated|generated (?:by|with) AI)\b", re.IGNORECASE)

TASKS = re.compile(r"\b(TODO|TBD|FIXME|coming soon)\b", re.IGNORECASE)

EMPHASIS = re.compile(r"(?<![\w*])(\*\*|__)(?=\S)(.+?)(?<=\S)\1(?![\w*])"
                      r"|(?<![\w*\\])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])"
                      r"|(?<![\w\\])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?![\w])")

HTML_EMPHASIS = re.compile(r"<\s*(b|strong|em|i|u)\b", re.IGNORECASE)

DASH = re.compile(r"\s--\s")

ENDING_DASH = re.compile(r"\s--$")

SPACED_DASH = "spaced double hyphen used as a dash"

URL = re.compile(r"https?://\S+")

CLIENT_COMMAND = re.compile(r"^[ \t]+(?:claude mcp add(?: -s (?:local|user|project))?|codex mcp add) sgpu -- "
                            r"(?:ssh -T [\w.@-]+ )?[\w./-]*sgpu mcp$", re.M)

SVG_TEXT = re.compile(r"<(text|title|desc)\b([^>]*)>(.*?)</\1\s*>", re.S)

HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")

SHELL_MESSAGE = re.compile(r"(?:^|[\s;&|({])(?:echo|printf)\s(.*)")


def tracked(*patterns: str) -> list[pathlib.Path]:
    """The files of the repository at ROOT, whatever repository, index or pathspec rule a GIT_
    variable other than a configuration one names."""
    env = {name: value for name, value in os.environ.items()
           if name.startswith("GIT_CONFIG") or not name.startswith("GIT_")}
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others",
                              "--exclude-standard", *patterns], env=env, capture_output=True,
                             text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("cannot list the files to check: git ls-files failed in %s (%s). "
                         "Run this from a git checkout." % (ROOT, exc))
    return [ROOT / line for line in out.stdout.splitlines() if (ROOT / line).is_file()]


def prose_lines(text: str):
    """(line number, text) for Markdown prose, with code blocks and code spans removed."""
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or line.startswith("    "):
            continue
        visible = re.sub(r"`[^`]*`", "", line)
        visible = re.sub(r"\]\([^)]*\)", "]", visible)
        visible = re.sub(r"<[^>]+>", lambda m: m.group(0) if HTML_EMPHASIS.match(m.group(0))
                         else "", visible)
        yield number, URL.sub("", visible)


def text_problems(line: str, markdown: bool) -> list[str]:
    problems = []
    if "—" in line:
        problems.append("em dash")
    if DASH.search(line):
        problems.append(SPACED_DASH)
    for match in BRITISH.finditer(line):
        if not match.group(0).isupper():
            problems.append("British spelling %r" % match.group(0))
    if ATTRIBUTION.search(line):
        problems.append("AI attribution %r" % ATTRIBUTION.search(line).group(0))
    if TASKS.search(line):
        problems.append("task marker %r" % TASKS.search(line).group(0))
    if HTML_EMPHASIS.search(line):
        problems.append("HTML emphasis")
    if markdown and EMPHASIS.search(line):
        problems.append("Markdown emphasis %r" % EMPHASIS.search(line).group(0)[:30])
    return problems


def markdown_problems(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    out = []
    for number, line in prose_lines(text):
        out += ["%d: %s" % (number, problem) for problem in text_problems(line, True)]
    if "—" in text and not out:
        out.append("em dash in code")
    return out


def readme_problems(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    out = []
    images = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text)
    images += re.findall(r"<img[^>]+src=\"([^\"]+)\"", text)
    images += [url for url in re.findall(r"^\[[^\]]+\]:\s*(\S+)", text, re.MULTILINE)
               if re.search(r"\.(png|svg|jpe?g|gif)$", url)]
    for url in images:
        if url.startswith(BADGES):
            continue
        if re.match(r"[a-z][a-z0-9+.-]*:|/", url):
            out.append("image %s is not a relative path in the repository" % url)
        elif not (ROOT / url).is_file():
            out.append("image %s is not in the tree" % url)
    for target in re.findall(r"(?<!!)\[[^\]]*\]\(([^)\s]+)", text):
        if re.match(r"(https?://|mailto:|#)", target):
            continue
        if not (ROOT / target.split("#")[0]).exists():
            out.append("link %s names a file that is not in the tree" % target)
    for match in re.finditer(r"pip install\s+(['\"]?)(sgpu(?![\w.-])(?:\[[^\]]*\])?)([^'\"\n]*)", text):
        if "@" not in match.group(3):
            out.append("tells readers to install sgpu by name from a package index")
    return out


def string_values(source: str):
    """(line, value) for each string literal, its escapes decoded and adjacent literals joined.

    The value of an f-string holds {} where it interpolates, so a dash written as an escape,
    split across two literals or ending a message is seen as the program prints it.
    """
    inside: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.JoinedStr):
            inside.update(id(part) for part in ast.walk(node) if part is not node)
            yield node.lineno, "".join(part.value if isinstance(part, ast.Constant) else "{}"
                                       for part in node.values)
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and id(node) not in inside):
            yield node.lineno, node.value


def string_problems(path: pathlib.Path) -> list[str]:
    out = []
    for number, value in string_values(path.read_text(encoding="utf-8")):
        text = CLIENT_COMMAND.sub("", URL.sub("", value))
        problems = [p for p in text_problems(text, False) if not p.startswith("task marker")]
        if SPACED_DASH not in problems and ENDING_DASH.search(text):
            problems.append(SPACED_DASH)
        out += ["%d: %s" % (number, problem) for problem in problems]
    return out


def template_problems(path: pathlib.Path) -> list[str]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        out += ["%d: %s" % (number, p) for p in text_problems(URL.sub("", line), False)]
    return out


def svg_problems(path: pathlib.Path) -> list[str]:
    """The text a reader sees; the pieces of one row of a terminal capture are checked joined."""
    source = path.read_text(encoding="utf-8")
    rows: list[tuple[int, str | None, list[str]]] = []
    for match in SVG_TEXT.finditer(source):
        attributes = dict(re.findall(r'([\w:-]+)="([^"]*)"', match.group(2)))
        text = html.unescape(re.sub(r"<[^>]+>", "", match.group(3)))
        row = attributes.get("y") if "textLength" in attributes else None
        if row is not None and rows and rows[-1][1] == row:
            rows[-1][2].append(text)
        else:
            rows.append((source.count("\n", 0, match.start()) + 1, row, [text]))
    out = []
    for number, _row, parts in rows:
        out += ["%d: %s" % (number, p) for p in text_problems(URL.sub("", "".join(parts)), False)]
    return out


def shell_message(line: str) -> str:
    """What an echo or printf on this line prints, without its command substitutions."""
    found = SHELL_MESSAGE.search(line)
    if not found:
        return ""
    text, previous = found.group(1), None
    while text != previous:
        previous, text = text, re.sub(r"\$\([^()]*\)", "", text)
    return re.sub(r"^--\s", "", text.lstrip())


def heredoc_end(line: str) -> str:
    """The delimiter of the here-document this line starts, or "" when it starts none."""
    quote = ""
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif line.startswith("<<", index) and not line.startswith("<<<", index) and (
                index == 0 or line[index - 1] != "<"):
            found = HEREDOC.match(line, index)
            if found:
                return found.group(2)
    return ""


def shell_problems(path: pathlib.Path) -> list[str]:
    """Shell code may end options with --; its messages, usage text and %help are prose."""
    out = []
    ending = ""
    help_text = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if path.suffix == ".def" and line.startswith("%"):
            help_text = line.split()[0] == "%help"
            continue
        if ending and line.strip() == ending:
            ending = ""
            continue
        prose = bool(ending) or help_text
        problems = [p for p in text_problems(URL.sub("", line), False)
                    if prose or p != SPACED_DASH]
        if not prose and DASH.search(URL.sub("", shell_message(line))):
            problems.append(SPACED_DASH)
        out += ["%d: %s" % (number, p) for p in problems]
        if not prose:
            ending = heredoc_end(line)
    return out


def main() -> int:
    failures = 0
    checks = [(p, markdown_problems) for p in tracked("*.md")]
    checks += [(ROOT / "README.md", readme_problems)]
    checks += [(p, string_problems) for p in tracked("src/*.py", "bin/*.py", "scripts/*.py")]
    checks += [(p, template_problems) for p in tracked("examples/*.txt", "examples/*.html",
                                                       "docs/*.txt")]
    checks += [(p, svg_problems) for p in tracked("*.svg")]
    checks += [(p, shell_problems) for p in tracked("*.sh", "container/sgpu-container", "*.def",
                                                    ".github/workflows/*.yml")]
    for path, check in checks:
        if not path.is_file():
            continue
        for problem in check(path):
            failures += 1
            print("%s:%s" % (path.relative_to(ROOT), problem))
    print("%d problem(s)" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
