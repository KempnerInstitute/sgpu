import ast
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "sgpu"

STDLIB = set(getattr(sys, "stdlib_module_names", ()))

IMPORT_TO_DIST = {"yaml": "pyyaml", "textual_plotext": "textual-plotext"}


def _declared() -> set:
    text = (ROOT / "pyproject.toml").read_text()
    names = set()
    for block in re.findall(r"^(?:dependencies|\w+)\s*=\s*\[(.*?)\]", text, re.S | re.M):
        for raw in re.findall(r'"([^"]+)"', block):
            name = re.split(r"[<>=!;\[\s]", raw, maxsplit=1)[0].strip().lower()
            if name:
                names.add(name.replace("_", "-"))
    return names


def _catches_import_error(handlers) -> bool:
    for handler in handlers:
        names = []
        if isinstance(handler.type, ast.Name):
            names = [handler.type.id]
        elif isinstance(handler.type, ast.Tuple):
            names = [e.id for e in handler.type.elts if isinstance(e, ast.Name)]
        elif handler.type is None:
            return True
        if {"ImportError", "ModuleNotFoundError"} & set(names):
            return True
    return False


def _third_party_imports():
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text())
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and _catches_import_error(node.handlers):
                for inner in ast.walk(node):
                    if isinstance(inner, (ast.Import, ast.ImportFrom)):
                        guarded.add(id(inner))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module.split(".")[0]] if node.module and not node.level else []
            else:
                continue
            if id(node) in guarded:
                continue
            for mod in mods:
                if mod in STDLIB or mod == "sgpu" or mod.startswith("_"):
                    continue
                found.setdefault(mod, []).append(str(path.relative_to(ROOT)))
    return found


def test_every_imported_package_is_declared():
    declared = _declared()
    missing = {mod: files for mod, files in _third_party_imports().items()
               if IMPORT_TO_DIST.get(mod, mod).replace("_", "-") not in declared}
    assert not missing, "imported in src/ but not declared in pyproject.toml:\n" + "\n".join(
        "  %s -- %s" % (mod, ", ".join(sorted(set(files))[:3])) for mod, files in sorted(missing.items()))


def test_click_is_declared_in_its_own_right():
    assert "click" in _declared()


def test_console_scripts_match_the_subcommand_table():
    from sgpu import cli
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"^\[project\.scripts\]\s*\n(.*?)(?=^\[|\Z)", text, re.M | re.S)
    assert block, "missing project.scripts"
    entries = re.findall(r'^\s*([\w-]+)\s*=\s*"([^"]+)"\s*$', block.group(1), re.M)
    assert entries == [("sgpu", "sgpu.cli:app")] + [
        ("sgpu-" + name, "sgpu.cli:subcommand_main") for name in cli.SUBAPPS]


@pytest.mark.parametrize("mod", ["click", "typer", "requests"])
def test_the_runtime_dependencies_are_importable(mod):
    __import__(mod)


def test_ci_builds_with_the_lowest_backend_the_project_allows():
    requires = re.search(r'^requires = \["setuptools>=(\d+)"\]$',
                         (ROOT / "pyproject.toml").read_text(), re.M)
    assert requires, "the build backend floor moved; update this test and the CI job"
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    pins = re.findall(r'"setuptools==(\d+)\.[\d.]+"', ci)
    assert pins == [requires.group(1)]
    assert "python -m build --no-isolation" in ci
