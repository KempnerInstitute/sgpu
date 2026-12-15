import os
import re
import sqlite3
import urllib.parse
from collections.abc import Callable, Mapping, Sequence

import click
import typer


def stale_read(exc: BaseException) -> bool:
    """Whether an NFS replica replacement left this SQLite read stale."""
    return isinstance(exc, sqlite3.OperationalError) and "disk I/O error" in str(exc)


def _from_mro(name: str, fallback):
    return next((c for c in typer.BadParameter.__mro__ if c.__name__ == name), fallback)


UsageError = _from_mro("UsageError", click.UsageError)

USAGE_ERRORS = tuple({UsageError, click.UsageError})
CLICK_EXCEPTIONS = tuple({_from_mro("ClickException", click.ClickException),
                          click.ClickException})
EXITS = tuple({typer.Exit, click.exceptions.Exit})
ABORTS = tuple({typer.Abort, click.Abort})

try:
    from typer._click.globals import get_current_context as _typer_context
    _CONTEXT_GETTERS = (_typer_context, click.get_current_context)
except ImportError:
    _CONTEXT_GETTERS = (click.get_current_context,)


def current_context():
    for getter in _CONTEXT_GETTERS:
        ctx = getter(silent=True)
        if ctx is not None:
            return ctx
    return None

BARE = "\x00bare"

ANY = None


def insert_bare_values(argv: Sequence[str],
                       table: dict[str, Callable[[str], bool] | None],
                       on_reclaim: Callable[[str, str], None] | None = None,
                       ) -> list[str]:
    out: list[str] = []
    for index, arg in enumerate(argv):
        out.append(arg)
        if arg not in table or "=" in arg:
            continue
        nxt = argv[index + 1] if index + 1 < len(argv) else None
        if nxt is None or nxt.startswith("-"):
            out.append(BARE)
            continue
        predicate = table[arg]
        if predicate is None or predicate(nxt):
            continue
        out.append(BARE)
        if on_reclaim is not None:
            on_reclaim(arg, nxt)
    return out


def value_of(raw: str | None, bare, absent=False):
    if raw is None:
        return absent
    if raw == BARE:
        return bare
    return raw


def exit_status(exc: BaseException) -> int:
    import sys as _sys
    code = getattr(exc, "code", 0)
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=_sys.stderr)
    return 1


def version_callback(ctx, _param, value) -> None:
    if not value or ctx.resilient_parsing:
        return
    import click

    from sgpu import __version__
    click.echo("sgpu %s" % __version__)
    ctx.exit()


def choice_callback(noun: str, choices: Sequence[str]) -> Callable:
    def callback(ctx, param, value):
        if value is None or value == BARE or value in choices:
            return value
        raise typer.BadParameter(
            "%r is not a %s. Choose from: %s" % (value, noun, ", ".join(choices)),
            ctx=ctx, param=param)

    return callback


def write_raw(formatter, text: str, indent: int = 0) -> None:
    if not text:
        return
    formatter.write_paragraph()
    pad = " " * (formatter.current_indent + indent)
    for line in text.splitlines():
        formatter.write("%s%s\n" % (pad, line))


CONFIG_DIR = "configfiles"

LONGEST_DURATION = 36500 * 86400


_OCTAL = re.compile(r"[0-7]+")


def file_mode(value: object) -> int:
    """``value``, an octal string such as "0640" that is at most "0777", as a permission mode.

    Raises ValueError for anything else, a setuid, setgid or sticky bit included.
    """
    if isinstance(value, str) and _OCTAL.fullmatch(value) and int(value, 8) <= 0o777:
        return int(value, 8)
    raise ValueError('must be an octal file mode from "0000" to "0777", such as "0640", not %s'
                     % shown(value))


def apply_mode(path: str, mode: str) -> None:
    """chmod that ignores OSError: some mounts refuse chmod outright."""
    bits = file_mode(mode)
    try:
        os.chmod(path, bits)
    except OSError:
        pass


def unwritable_directory(path: str) -> str:
    """Why this account cannot write files into the directory ``path``, or "" when it can.

    A missing directory passes when the nearest one above it that exists is a writable
    directory, since the writers make it and any missing parents.
    """
    path = os.path.abspath(path or ".")
    if os.path.isdir(path):
        return "" if os.access(path, os.W_OK | os.X_OK) else (
            "the directory %s is not writable by you" % path)
    above = path
    while not os.path.lexists(above):
        above = os.path.dirname(above)
    if not os.path.isdir(above):
        return "%s is not a directory" % above
    if not os.access(above, os.W_OK | os.X_OK):
        return "the directory %s is not writable by you" % above
    return ""


def unwritable_file(path: str, replaced: bool = False) -> str:
    """Why this account cannot write the file ``path``, or "" when it can.

    A file written in place needs its directory to exist, and itself to be writable when it
    exists. A ``replaced`` file is written beside it and renamed over it, so only its
    directory, which is made when missing, has to be writable.
    """
    if os.path.isdir(path):
        return "it is a directory"
    directory = os.path.dirname(os.path.abspath(path))
    if replaced:
        return unwritable_directory(directory)
    if os.path.exists(path):
        return "" if os.access(path, os.W_OK) else "it is not writable by you"
    if not os.path.isdir(directory):
        return ("%s is not a directory" if os.path.lexists(directory)
                else "the directory %s does not exist") % directory
    if not os.access(directory, os.W_OK | os.X_OK):
        return "the directory %s is not writable by you" % directory
    return ""


def repo_root(module_file: str, *layout: str) -> str | None:
    here = os.path.abspath(module_file)
    root = here
    for _ in range(len(layout)):
        root = os.path.dirname(root)
    if os.path.join(root, *layout) != here:
        return None
    if not (os.path.isfile(os.path.join(root, "pyproject.toml"))
            or os.path.exists(os.path.join(root, ".git"))):
        return None
    return root


def present(path: "str | os.PathLike[str]") -> bool:
    """Whether anything is at ``path``. Only a path that is not there is False: ENOENT, or
    ENOTDIR when a directory on the way is a file. Any other error in looking it up, such as
    EACCES or EIO, raises OSError, so a file that cannot be seen is never taken for no file."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def config_present(path: "str | os.PathLike[str]", error: Callable[[str], Exception]) -> bool:
    """:func:`present` for a configuration file. A lookup that fails raises ``error`` with the
    path and the cause, so a search never passes over a file it cannot see to the next one."""
    try:
        return present(path)
    except OSError as exc:
        raise error("cannot look up %s: %s" % (redact_value(path), exc.strerror or exc)) from exc


NOLOCK_PATHS_ENV = "SGPU_NOLOCK_PATHS"

SNAPSHOT_TIMEOUT = 1800

_USERINFO_AFTER_SCHEME = re.compile(r"//[^\s'\"]*@")

_USERINFO_BARE = re.compile(r"(?<![\w/@.-])[^\s/@:'\"]+:(?!//)[^\s'\"]+@(?=[\w.-])")


def redact_credentials(text: str) -> str:
    """Replace the user and password of every URL in ``text``, with or without a scheme.

    A credential runs to the last ``@`` before a space or a quote, so one that holds an
    unencoded ``/`` or ``@`` is hidden whole.
    """
    return _USERINFO_BARE.sub("***@", _USERINFO_AFTER_SCHEME.sub("//***@", text))


_USERINFO_IN_PATH = re.compile(r"(?<![\w@.-])[^\s/@:'\"]+:(?!//)[^\s'\"]+@(?=[\w.-])")


def redact_path(text: object) -> str:
    """:func:`redact_credentials` for a path, which also masks a user and password after a ``/``.

    A URL used as a path keeps its credential once the path is joined or normalized:
    ``/work/https:/alice:TOKEN@host/db`` is shown as ``/work/***@host/db``.
    """
    return _USERINFO_IN_PATH.sub("***@", redact_credentials(str(text)))


_USERINFO_IN_VALUE_AFTER_SCHEME = re.compile(r"//.*@", re.DOTALL)

_USERINFO_IN_VALUE = re.compile(r"(?<![\w@.-])[^/:]+:(?!//).*@(?!\s)", re.DOTALL)


def redact_value(value: object) -> str:
    """One configured value, key or path, with the user and password of any URL in it masked.

    The bounds of the value are known, so a credential runs to its last ``@``, quotes, spaces
    and any other character included. Ambiguous text, a ``:`` or ``//`` before an ``@``, is
    masked too.
    """
    text = str(value)
    if "@" not in text:
        return text
    return _USERINFO_IN_VALUE.sub("***@", _USERINFO_IN_VALUE_AFTER_SCHEME.sub("//***@", text))


def shown(value: object) -> str:
    """``value`` as ``repr`` writes it, with :func:`redact_value` applied to every string in it,
    the keys and items of a table or a list included.

    A refusal names a configured value through it, so a credential written in the wrong place
    does not reach the terminal or a log.
    """
    return repr(_redacted(value))


def _redacted(value: object) -> object:
    if isinstance(value, str):
        return redact_value(value)
    if isinstance(value, Mapping):
        return {_redacted(key): _redacted(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redacted(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redacted(item) for item in value)
    return value


_NOT_IN_A_URL = re.compile(r"[\x00-\x20\x7f]")


def is_http_url(url: str) -> bool:
    """An http or https URL with a host and a usable port, no space or control character, and
    no ``@`` after the host.

    An ``@`` after the host ends a credential that holds an unencoded reserved character, and
    a request would read part of that credential as the host.
    """
    if _NOT_IN_A_URL.search(url):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
    except ValueError:
        return False
    return usable and "@" not in parts.path + parts.query + parts.fragment


def nolock_prefixes() -> tuple[str, ...]:
    """Directories, from $SGPU_NOLOCK_PATHS, whose filesystem cannot be trusted to lock."""
    raw = os.environ.get(NOLOCK_PATHS_ENV, "")
    return tuple(os.path.join(os.path.realpath(part), "")
                 for part in raw.split(os.pathsep) if part.strip())


def nolock_by_path(path: str) -> bool:
    real = os.path.realpath(path)
    return any(real.startswith(prefix) or os.path.join(real, "") == prefix
               for prefix in nolock_prefixes())


def sqlite_uri(path: str, read_only: bool = False, nolock: bool = False) -> str:
    """The SQLite URI of the file at ``path``, its absolute path percent-encoded whole.

    Unencoded, a ``#`` or ``?`` in the path would end the file name there and drop
    ``mode=ro``, and a ``%`` would read as an escape: SQLite would open another file.
    """
    name = urllib.parse.quote_from_bytes(os.fsencode(os.path.abspath(path)), safe="/")
    query = "&".join(param for param, wanted in (("mode=ro", read_only), ("nolock=1", nolock))
                     if wanted)
    return "file://%s%s" % (name, "?" + query if query else "")


def upsert(table: str, columns: Sequence[str], keys: Sequence[str]) -> str:
    columns, keys = list(columns), list(keys)
    updates = [c for c in columns if c not in keys]
    return ("INSERT INTO %s (%s) VALUES (%s) ON CONFLICT (%s) DO UPDATE SET %s"
            % (table, ", ".join(columns), ", ".join("?" * len(columns)),
               ", ".join(keys),
               ", ".join("%s=excluded.%s" % (c, c) for c in updates)))


def exclusive(pairs: Sequence, note: str = "") -> None:
    given = [name for name, on in pairs if on]
    if len(given) > 1:
        raise UsageError("%s: not allowed with %s%s"
                               % (given[0], ", ".join(given[1:]), note))
