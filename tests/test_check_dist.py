import io
import tarfile
import zipfile

import pytest

from tests.release_tools import load

check_dist = load("check_dist")

PROJECT = check_dist.project()

VERSION = PROJECT["version"]

OTHER = "0.0.9"


def _metadata(version: str) -> str:
    return ("Metadata-Version: 2.4\nName: %s\nVersion: %s\nRequires-Python: %s\n"
            "License-Expression: %s\nProject-URL: Repository, https://github.com/KempnerInstitute/sgpu\n\n"
            % (PROJECT["name"], version, PROJECT["requires-python"], PROJECT["license"]))


def _wheel(directory, version=VERSION, filename=None, metadata_version=None):
    path = directory / (filename or "sgpu-%s-py3-none-any.whl" % version)
    info = "sgpu-%s.dist-info" % version
    with zipfile.ZipFile(path, "w") as wheel:
        for member in check_dist.WHEEL_REQUIRED:
            wheel.writestr(member, "x = 1\n")
        wheel.writestr(info + "/METADATA", _metadata(metadata_version or version))
        wheel.writestr(info + "/licenses/LICENSE", "MIT License\n")
    return path


def _sdist(directory, version=VERSION, filename=None):
    path = directory / (filename or "sgpu-%s.tar.gz" % version)
    members = [(name, "x\n") for name in check_dist.SDIST_REQUIRED]
    members.append(("PKG-INFO", _metadata(version)))
    with tarfile.open(path, "w:gz") as sdist:
        for name, text in members:
            data = text.encode()
            entry = tarfile.TarInfo("sgpu-%s/%s" % (version, name))
            entry.size = len(data)
            sdist.addfile(entry, io.BytesIO(data))
    return path


def _verdict(directory, capsys):
    status = check_dist.main(["check_dist.py", str(directory)])
    return status, capsys.readouterr().out


@pytest.fixture
def approved(tmp_path):
    _wheel(tmp_path)
    _sdist(tmp_path)
    return tmp_path


def test_the_approved_wheel_and_sdist_pass(approved, capsys):
    status, out = _verdict(approved, capsys)
    assert status == 0, out
    assert "sgpu-%s-py3-none-any.whl" % VERSION in out and "sgpu-%s.tar.gz" % VERSION in out


def test_an_extra_wheel_of_another_version_is_refused(approved, capsys):
    _wheel(approved, OTHER)
    status, out = _verdict(approved, capsys)
    assert status == 1
    assert "sgpu-%s-py3-none-any.whl" % OTHER in out


def test_an_extra_sdist_of_another_version_is_refused(approved, capsys):
    _sdist(approved, OTHER)
    status, out = _verdict(approved, capsys)
    assert status == 1
    assert "sgpu-%s.tar.gz" % OTHER in out


def test_a_second_wheel_of_the_same_version_is_refused(approved, capsys):
    _wheel(approved, filename="sgpu-%s-py310-none-any.whl" % VERSION)
    status, out = _verdict(approved, capsys)
    assert status == 1
    assert "py310-none-any" in out


def test_a_file_that_is_no_distribution_is_refused(approved, capsys):
    (approved / "SHA256SUMS").write_text("0" * 64 + "  sgpu-%s.tar.gz\n" % VERSION)
    status, out = _verdict(approved, capsys)
    assert status == 1
    assert "SHA256SUMS" in out


def test_the_pair_of_another_version_is_refused(tmp_path, capsys):
    _wheel(tmp_path, OTHER)
    _sdist(tmp_path, OTHER)
    status, out = _verdict(tmp_path, capsys)
    assert status == 1
    assert "sgpu-%s-py3-none-any.whl" % VERSION in out


def test_a_wheel_named_for_this_version_that_carries_another_is_refused(tmp_path, capsys):
    _wheel(tmp_path, OTHER, filename="sgpu-%s-py3-none-any.whl" % VERSION)
    _sdist(tmp_path)
    status, out = _verdict(tmp_path, capsys)
    assert status == 1
    assert OTHER in out


def test_an_sdist_named_for_this_version_that_carries_another_is_refused(tmp_path, capsys):
    _wheel(tmp_path)
    _sdist(tmp_path, OTHER, filename="sgpu-%s.tar.gz" % VERSION)
    status, out = _verdict(tmp_path, capsys)
    assert status == 1
    assert OTHER in out


def test_wheel_metadata_of_another_version_is_refused(tmp_path, capsys):
    _wheel(tmp_path, metadata_version=OTHER)
    _sdist(tmp_path)
    status, out = _verdict(tmp_path, capsys)
    assert status == 1
    assert "Version is %r" % OTHER in out


def test_a_damaged_wheel_is_refused_not_a_crash(approved, capsys):
    (approved / ("sgpu-%s-py3-none-any.whl" % VERSION)).write_bytes(b"not a zip archive")
    status, out = _verdict(approved, capsys)
    assert status == 1
    assert "cannot read wheel" in out


def test_a_missing_directory_is_refused(tmp_path, capsys):
    status, out = _verdict(tmp_path / "absent", capsys)
    assert status == 1
    assert "absent" in out

