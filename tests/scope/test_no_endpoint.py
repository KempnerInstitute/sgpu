import re

from sgpu.scope import config
from tests.test_help import TREE

SCOPE_FLAGS = {opt for path, node in TREE if path[:1] == ["scope"]
               for param in getattr(node, "params", ()) for opt in getattr(param, "opts", ())}


def _message() -> str:
    return config._no_endpoint_message(config.load_config(None))


def test_the_no_endpoint_error_names_only_flags_sgpu_scope_has():
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", _message()))
    assert named and named <= SCOPE_FLAGS, sorted(named - SCOPE_FLAGS)


def test_the_no_endpoint_error_says_what_is_measured_without_one():
    message = _message()
    first = message.splitlines()[0]
    assert first.startswith("no Prometheus endpoint configured; ") and first.endswith("."), first
    assert "only finished jobs" in message and "[store]" in message, message
    assert "'sgpu scope running --cpu' still needs an endpoint" in message, message
