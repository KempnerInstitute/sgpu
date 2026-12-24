import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

REPOSITORY = "KempnerInstitute/sgpu"

TAG = "v0.1.1"

PINNED = re.compile(r"https://(?:raw\.githubusercontent\.com/%s/%s|github\.com/%s/(?:blob|tree)/%s)"
                    r"/([^)\s\"#]+)" % (REPOSITORY, TAG, REPOSITORY, TAG))

LINK = re.compile(r"\[[^\]]*\]\(\s*(?!https?://|mailto:|#)([^)\s]+)")

IMG = re.compile(r'<img\s[^>]*src="(?!https?://)([^"]+)"')


def docs():
    for path in sorted(ROOT.rglob("*.md")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith((".venv/", ".pytest_cache/", "container/.build-")):
            continue
        yield path


def targets(path):
    text = path.read_text()
    for kind, pattern in (("link", LINK), ("img", IMG)):
        for match in pattern.finditer(text):
            raw = match.group(1)
            bare = raw.split("#", 1)[0]
            if not bare:
                continue
            yield kind, raw, (path.parent / bare).resolve()
    for match in PINNED.finditer(text):
        yield "pinned", match.group(0), ROOT / match.group(1)


@pytest.mark.parametrize("path", list(docs()), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_relative_link_resolves(path):
    broken = [(kind, raw) for kind, raw, resolved in targets(path) if not resolved.exists()]
    assert not broken, "%s: %s" % (
        path.relative_to(ROOT),
        ", ".join("%s -> %s" % (kind, raw) for kind, raw in broken))


def test_the_docs_reference_every_figure_that_exists():
    figures = {p.name for p in (ROOT / "docs" / "figures").glob("*.svg")}
    assert figures, "no figures found -- did docs/figures move?"
    embedded = set()
    for path in docs():
        for _kind, raw, _resolved in targets(path):
            embedded.add(pathlib.PurePosixPath(raw.split("#", 1)[0]).name)
    orphans = sorted(figures - embedded)
    assert not orphans, "figures embedded by nothing: %s" % ", ".join(orphans)


def test_source_and_test_comments_name_real_doc_paths():
    mentioned = {}
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if (rel.startswith((".venv/", "docs/", "container/.build-"))
                or path.name == "test_docs.py"):
            continue
        for match in re.finditer(r"\bdocs/[A-Za-z0-9_./-]+\.(?:md|toml|txt)", path.read_text()):
            mentioned.setdefault(match.group(0), []).append(rel)
    missing = {doc: where for doc, where in mentioned.items()
               if not (ROOT / doc).exists()}
    assert not missing, "\n".join("%s named in %s" % (d, ", ".join(w))
                                 for d, w in sorted(missing.items()))


def test_every_captured_figure_is_captioned_with_its_own_command():
    prose = "\n".join(p.read_text() for p in docs())
    checked = 0
    for svg in sorted((ROOT / "docs" / "figures").glob("*.svg")):
        text = svg.read_text()
        if "rich-terminal" not in text:
            continue
        titles = re.findall(r"<text[^>]*>([^<]*)</text>", text)
        assert titles, "%s has no text at all" % svg.name
        command = titles[0].replace("&#160;", " ").strip()
        assert command.startswith("sgpu "), "%s: title %r is not a command" % (svg.name, command)
        assert "<code>%s</code>" % command in prose or "`%s`" % command in prose, (
            "%s was made by %r, which no caption quotes" % (svg.name, command))
        checked += 1
    assert checked >= 3, "expected the three terminal captures, checked %d" % checked


def test_the_readme_describes_the_tools_the_way_the_cli_does():
    from sgpu import cli

    readme = (ROOT / "README.md").read_text()
    for name, (_module, blurb) in cli.SUBAPPS.items():
        row = "| `sgpu %s` | %s |" % (name, blurb)
        assert row in readme, "README's %s row is not `sgpu --help`'s blurb: %r" % (name, blurb)
