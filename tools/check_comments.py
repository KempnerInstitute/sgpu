"""Fail on comments in first-party code and on strings posing as docstrings.

Python is read with tokenize for comments and with the AST for docstrings, so a ``#`` inside
a string is never mistaken for a comment. Shell scripts, SQL, TOML, YAML and HTML templates
are scanned with small quote-aware scanners, and so are the examples in Markdown code blocks
marked as shell, console commands, TOML, YAML, PromQL, Python or SQL; output shown in a block
with no language is not code. A shebang on line 1 of an executable file or of an example and
``#SBATCH`` or ``#SCRON`` scheduler directives are allowed.

    python tools/check_comments.py
"""

import ast
import io
import os
import pathlib
import re
import subprocess
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parents[1]

TASK_MARKERS = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b")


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


def _shebang_allowed(path: pathlib.Path, number: int, text: str) -> bool:
    return number == 1 and text.startswith("#!") and os.access(path, os.X_OK)


def python_problems(path: pathlib.Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    problems = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not _shebang_allowed(path, token.start[0],
                                                                   token.string):
            problems.append("%d: comment %s" % (token.start[0], token.string[:60]))
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for index, statement in enumerate(body):
            if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)):
                is_docstring = index == 0 and isinstance(
                    node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                if not is_docstring:
                    problems.append("%d: a bare string that is not a docstring"
                                    % statement.lineno)
                elif TASK_MARKERS.search(statement.value.value):
                    problems.append("%d: a task marker in a docstring" % statement.lineno)
    return problems


def _strip_quoted(line: str, quotes: str) -> str:
    out, quote = [], ""
    for char in line:
        if quote:
            if char == quote:
                quote = ""
            out.append(" ")
        elif char in quotes:
            quote = char
            out.append(" ")
        else:
            out.append(char)
    return "".join(out)


HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")

DIRECTIVE = re.compile(r"^#(SBATCH|SCRON)\s")


def _lines(path: pathlib.Path) -> list[tuple[int, str]]:
    return list(enumerate(path.read_text(encoding="utf-8").splitlines(), 1))


def shell_comments(lines: list[tuple[int, str]], shebang: bool) -> list[str]:
    problems = []
    ending = ""
    for index, (number, line) in enumerate(lines):
        if ending:
            if line.strip() == ending:
                ending = ""
            continue
        if (shebang and index == 0 and line.startswith("#!")) or DIRECTIVE.match(line):
            continue
        visible = _strip_quoted(line, "'\"")
        visible = re.sub(r"\$\{#|\$#|\$\(\(#", "", visible)
        if re.search(r"(^|\s)#", visible):
            problems.append("%d: comment %s" % (number, line.strip()[:60]))
        found = HEREDOC.search(visible) or HEREDOC.search(line)
        if found and "<<<" not in line:
            ending = found.group(2)
    return problems


def sql_comments(lines: list[tuple[int, str]]) -> list[str]:
    problems = []
    for number, line in lines:
        visible = _strip_quoted(line, "'")
        if "--" in visible or "/*" in visible:
            problems.append("%d: comment %s" % (number, line.strip()[:60]))
    return problems


def hash_comments(lines: list[tuple[int, str]]) -> list[str]:
    problems = []
    for number, line in lines:
        visible = _strip_quoted(line, "'\"")
        if re.search(r"(^|\s)#", visible):
            problems.append("%d: comment %s" % (number, line.strip()[:60]))
    return problems


def shell_problems(path: pathlib.Path) -> list[str]:
    return shell_comments(_lines(path), os.access(path, os.X_OK))


def sql_problems(path: pathlib.Path) -> list[str]:
    return sql_comments(_lines(path))


def hash_problems(path: pathlib.Path) -> list[str]:
    return hash_comments(_lines(path))


FENCE = re.compile(r"( *)(`{3,}|~{3,})\s*([\w+-]*)")

EXAMPLES = {
    "bash": "shell", "sh": "shell", "shell": "shell", "zsh": "shell", "console": "console",
    "toml": "hash", "yaml": "hash", "yml": "hash", "promql": "hash", "python": "hash",
    "py": "hash", "sql": "sql",
}


def example_comments(language: str, block: list[tuple[int, str]]) -> list[str]:
    """Comments in one fenced example; a console block's commands are the lines after "$ "."""
    kind = EXAMPLES.get(language.lower())
    if kind == "console":
        commands = [(n, line.lstrip()[2:]) for n, line in block if line.lstrip().startswith("$ ")]
        return shell_comments(commands, False)
    if kind == "shell":
        return shell_comments(block, True)
    if kind == "sql":
        return sql_comments(block)
    if kind == "hash":
        return hash_comments(block)
    return []


def markdown_problems(path: pathlib.Path) -> list[str]:
    """Each fenced block's lines lose the fence's indentation, as Markdown renders them."""
    problems = []
    fence, indent, language, block = "", 0, "", []
    for number, line in _lines(path):
        if not fence:
            opened = FENCE.match(line)
            if opened:
                indent, fence, language = len(opened.group(1)), opened.group(2), opened.group(3)
                block = []
            continue
        if re.fullmatch(r"\s*%s+\s*" % re.escape(fence[0]), line) and (
                len(line.strip()) >= len(fence)):
            problems += example_comments(language, block)
            fence = ""
            continue
        trimmed = len(line) - len(line.lstrip(" "))
        block.append((number, line[min(indent, trimmed):]))
    return problems


def html_problems(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return ["%d: HTML comment" % (text[:match.start()].count("\n") + 1)
            for match in re.finditer(r"<!--", text)]


CHECKS = (
    (("*.py",), python_problems),
    (("*.sh", "container/sgpu-container"), shell_problems),
    (("*.sql",), sql_problems),
    (("*.toml", ".github/workflows/*.yml", "*.def", "*.tcss"), hash_problems),
    (("*.html",), html_problems),
    (("*.md",), markdown_problems),
)


def main() -> int:
    failures = 0
    for patterns, check in CHECKS:
        for path in tracked(*patterns):
            if path.suffix == ".tcss":
                continue
            for problem in check(path):
                failures += 1
                print("%s:%s" % (path.relative_to(ROOT), problem))
    print("%d problem(s)" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
