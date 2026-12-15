"""Output destinations that a command must refuse before it does any work."""

import os

import pytest


def locked_directory(tmp_path):
    """A directory under ``tmp_path`` that this account cannot write into; skips as root."""
    if os.geteuid() == 0:
        pytest.skip("root writes into any directory")
    path = tmp_path / "locked"
    path.mkdir(mode=0o500)
    return path
