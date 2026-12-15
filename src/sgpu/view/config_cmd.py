import sys

from sgpu import _cliutil
from sgpu.view import settings

EXAMPLE = """\
[view]
window = "1h"
step = 0
all_metrics = false

[select]
mode = "running"
partition = ""
account = ""
user = ""
all_users = false
min_elapsed = "30m"
timeout = 0.0
workers = 8
"""


def run(config_path: str | None = None, example: bool = False) -> int:
    if example:
        sys.stdout.write(EXAMPLE)
        return 0

    path = settings.find_config(config_path)
    print("%-22s %s" % ("config file", _cliutil.redact_value(path) if path
                        else "(none; built-in defaults)"))
    print("%-22s %s" % ("search order", " -> ".join(
        ("$%s" % settings.ENV_CONFIG,)
        + tuple(_cliutil.redact_value(one) for one in settings.config_search_paths()))))
    print("%-22s %s" % ("precedence", "a flag of sgpu view, then a variable, then the file, "
                                      "then the default"))
    print("")

    for name in settings.SECTIONS:
        print("[%s]" % name)
        for key, found in settings.effective(name, config_path).items():
            print("  %-16s %-16s %s" % (key, _cliutil.shown(found.value), found.source))
            if name == "select" and key == "min_elapsed" and not found.value:
                print("  %-16s %s" % ("", _scope_floor()))
        print("")
    return 0


def _scope_floor() -> str:
    from sgpu.scope import config
    from sgpu.scope.errors import ScopeError
    try:
        defaults = config.load_config().defaults
    except (ScopeError, OSError) as exc:
        return ("(unset: sgpu scope's [defaults] applies, but its config did not load: %s)"
                % _cliutil.redact_path(str(exc)))
    running, running_key = defaults.min_elapsed_for("running")
    finished, _ = defaults.min_elapsed_for("finished")
    return ("(unset: sgpu scope's [defaults] apply: running %s from %s, finished %s from "
            "min_elapsed)" % (running, running_key, finished))


def main(argv: list[str] | None = None) -> int:
    from sgpu.view import cli
    return cli.invoke(argv, command="config")


if __name__ == "__main__":
    sys.exit(main())
