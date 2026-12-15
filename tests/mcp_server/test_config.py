"""MCP configuration defaults and validation."""

import pytest

from sgpu.scope.config import Mcp, load_config
from sgpu.scope.errors import ScopeError


def test_defaults(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("")
    assert load_config(str(path), env={}).mcp == Mcp(False, 150, 14, 8)


@pytest.mark.parametrize("key,value,expected", [
    ("other_users", "true", True),
    ("timeout", "20.5", 20.5),
    ("max_days", "3", 3),
    ("max_jobs", "2", 2),
])
def test_each_key(tmp_path, key, value, expected):
    path = tmp_path / "scope.toml"
    path.write_text("[mcp]\n%s = %s\n" % (key, value))
    assert getattr(load_config(str(path), env={}).mcp, key) == expected


@pytest.mark.parametrize("key,value", [
    ("unknown", "1"), ("other_users", '"true"'), ("other_users", "1"),
    ("timeout", '"20"'), ("timeout", "true"), ("timeout", "nan"), ("timeout", "-1"),
    ("timeout", "0"), ("timeout", "0.0"), ("timeout", "inf"), ("timeout", "-inf"),
    ("max_days", "1.5"), ("max_days", "true"), ("max_jobs", '"8"'), ("max_jobs", "0"),
])
def test_invalid_key_or_type(tmp_path, key, value):
    path = tmp_path / "scope.toml"
    path.write_text("[mcp]\n%s = %s\n" % (key, value))
    with pytest.raises(ScopeError, match=r"\[mcp\]"):
        load_config(str(path), env={})
