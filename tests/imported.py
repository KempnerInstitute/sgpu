"""Which modules a source file imports or a fresh interpreter loads, for the guards between tools."""

import ast
import importlib.util
import json
import pathlib
import subprocess
import sys

from tests import child_env

LIGHT_SCOPE = ("sgpu.scope", "sgpu.scope.errors")


def scope_modules(names, allowed=LIGHT_SCOPE) -> list:
    """The names in ``names`` of modules inside sgpu.scope that ``allowed`` does not list."""
    return sorted(name for name in names
                  if (name == "sgpu.scope" or name.startswith("sgpu.scope."))
                  and name not in allowed)


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def imported_modules(path, package: str, top_level=False) -> set:
    """The absolute name of each module an import statement in the source at ``path`` names.

    A relative import is resolved against ``package``, the package the source belongs to, and
    each NAME of ``from PACKAGE import NAME`` that is a module itself counts as well.
    ``top_level`` leaves out the statements inside a function or a class.
    """
    tree = ast.parse(pathlib.Path(path).read_text())
    found = set()
    for node in tree.body if top_level else ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            found.add(base)
            found.update(name for name in ("%s.%s" % (base, alias.name) for alias in node.names)
                         if _is_module(name))
    return found


def modules_loaded_by(code: str) -> list:
    """The modules a fresh interpreter holds once it has run ``code``."""
    done = subprocess.run(
        [sys.executable, "-c", code + "\nimport json, sys\nprint(json.dumps(sorted(sys.modules)))\n"],
        capture_output=True, text=True, env=child_env.environment())
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])
