import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
READERS = ("src", "tools", "scripts", "bin")


def _module(path: pathlib.Path) -> tuple[str, bool]:
    """The dotted name of ``path`` below src, and whether it is a package."""
    if SRC not in path.parents:
        return "", False
    parts = path.relative_to(SRC).with_suffix("").parts
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _origin(node: ast.ImportFrom, own: str, package: bool) -> str:
    if not node.level:
        return node.module or ""
    parts = own.split(".") if package else own.split(".")[:-1]
    parts = parts[:len(parts) - node.level + 1]
    return ".".join(parts + ([node.module] if node.module else []))


def _dotted(node: ast.expr, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, "")
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value, aliases)
        return head and "%s.%s" % (head, node.attr)
    return ""


def _reads(modules: dict[str, pathlib.Path]) -> set[tuple[str, str]]:
    """(module, name) for each name read in its own module, imported, or read as an attribute."""
    found = set()
    for top in READERS:
        for path in sorted((ROOT / top).rglob("*.py")):
            tree = ast.parse(path.read_text())
            own, package = _module(path)
            aliases = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        bound = alias.asname or alias.name.split(".")[0]
                        aliases[bound] = alias.name if alias.asname else bound
                elif isinstance(node, ast.ImportFrom):
                    origin = _origin(node, own, package)
                    for alias in node.names:
                        found.add((origin, alias.name))
                        if "%s.%s" % (origin, alias.name) in modules:
                            aliases[alias.asname or alias.name] = "%s.%s" % (origin, alias.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    found.add((_dotted(node.value, aliases), node.attr))
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    found.add((own, node.id))
    return found


def test_every_constant_the_package_defines_is_read_by_the_code_that_ships():
    """Vulture matches bare names, so a constant read only by tests, or only under another
    module's name, looks used to it."""
    modules = {_module(path)[0]: path for path in sorted((SRC / "sgpu").rglob("*.py"))}
    reads = _reads(modules)
    unread = []
    for module, path in modules.items():
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            unread += ["%s:%d %s" % (path.relative_to(ROOT), node.lineno, name.id)
                       for target in targets for name in ast.walk(target)
                       if isinstance(name, ast.Name) and name.id.lstrip("_").isupper()
                       and (module, name.id) not in reads]
    assert unread == []
