"""Inspect built distributions before they are published.

Checks that the directory holds exactly the approved wheel and sdist of the version in
pyproject.toml and nothing else, that both carry the license and the package data the tools
read at run time, that their metadata matches pyproject.toml, and that neither contains site
configuration, credentials, databases, caches or private material.

    python tools/check_dist.py dist
"""

import email.parser
import fnmatch
import pathlib
import re
import sys
import tarfile
import zipfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]

WHEEL_TAG = "py3-none-any"

WHEEL_REQUIRED = (
    "sgpu/__init__.py",
    "sgpu/cli.py",
    "sgpu/mcp_server/server.py",
    "sgpu/scope/config.example.toml",
    "sgpu/scope/store.sql",
    "sgpu/sweep/schema.sql",
    "sgpu/sweep/scheduler.py",
    "sgpu/view/app.tcss",
)

SDIST_REQUIRED = ("LICENSE", "README.md", "pyproject.toml", "src/sgpu/__init__.py",
                  "src/sgpu/sweep/schema.sql", "src/sgpu/scope/store.sql")

FORBIDDEN = (
    "*.sqlite3", "*.sqlite3-*", "*__pycache__*", "*.pyc", "*/.venv/*",
    "*-secret.toml", "*-token.json", "*recipients*.toml", "*addresses*.toml", "*/secrets/*",
    "*/configfiles/*.toml", "*/configfiles/email_template*", "*/docs/history/*",
    "*/release-private/*", "*release-tasks*", "*/.claude/*", "*.orig", "*/out/*",
    "*/.coverage*", "*coverage.json",
)


def project() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)["project"]


def stem(expected: dict) -> str:
    return "%s-%s" % (re.sub(r"[-_.]+", "_", expected["name"]).lower(), expected["version"])


def approved(expected: dict) -> tuple[str, str]:
    """The file names of the one wheel and the one sdist a release of this version holds."""
    return "%s-%s.whl" % (stem(expected), WHEEL_TAG), "%s.tar.gz" % stem(expected)


def _forbidden(names: list[str]) -> list[str]:
    return sorted(n for n in names if any(fnmatch.fnmatch("/" + n, "*" + p.lstrip("*"))
                                          or fnmatch.fnmatch(n, p) for p in FORBIDDEN))


def check_wheel(path: pathlib.Path, expected: dict) -> list[str]:
    problems = []
    dist_info = stem(expected) + ".dist-info"
    try:
        with zipfile.ZipFile(path) as wheel:
            names = wheel.namelist()
            infos = sorted({n.split("/")[0] for n in names
                            if n.split("/")[0].endswith(".dist-info")})
            if infos != [dist_info]:
                return ["wheel %s carries metadata for %s, expected only %s"
                        % (path.name, infos, dist_info)]
            metadata = email.parser.Parser().parsestr(
                wheel.read(dist_info + "/METADATA").decode("utf-8"))
    except (OSError, KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        return ["cannot read wheel %s: %s" % (path.name, exc)]
    licenses = [n for n in names if n.startswith(dist_info + "/licenses/")]
    for required in WHEEL_REQUIRED:
        if required not in names:
            problems.append("wheel lacks %s" % required)
    if not licenses:
        problems.append("wheel carries no license file")
    problems += ["wheel contains %s" % n for n in _forbidden(names)]
    problems += ["wheel contains %s" % n for n in names if ".egg-info/" in n]
    problems += _metadata_problems(metadata, expected, "wheel")
    return problems


def check_sdist(path: pathlib.Path, expected: dict) -> list[str]:
    problems = []
    top = stem(expected)
    try:
        with tarfile.open(path) as sdist:
            names = sdist.getnames()
            tops = sorted({n.split("/")[0] for n in names})
            if tops != [top]:
                return ["sdist %s unpacks to %s, expected only %s" % (path.name, tops, top)]
            member = sdist.extractfile(top + "/PKG-INFO")
            if member is None:
                return ["sdist %s has no PKG-INFO file" % path.name]
            metadata = email.parser.Parser().parsestr(member.read().decode("utf-8"))
    except (OSError, KeyError, UnicodeDecodeError, tarfile.TarError) as exc:
        return ["cannot read sdist %s: %s" % (path.name, exc)]
    relative = [n[len(top) + 1:] for n in names if "/" in n]
    for required in SDIST_REQUIRED:
        if required not in relative:
            problems.append("sdist lacks %s" % required)
    problems += ["sdist contains %s" % n for n in _forbidden(relative)]
    problems += _metadata_problems(metadata, expected, "sdist")
    return problems


def _metadata_problems(metadata, expected: dict, what: str) -> list[str]:
    problems = []
    for field, want in (("Name", expected["name"]), ("Version", expected["version"]),
                        ("Requires-Python", expected["requires-python"]),
                        ("License-Expression", expected["license"])):
        if metadata.get(field) != want:
            problems.append("%s %s is %r, expected %r" % (what, field, metadata.get(field), want))
    urls = metadata.get_all("Project-URL") or []
    for url in urls:
        if "KempnerInstitute/sgpu" not in url:
            problems.append("%s project URL %r is not the canonical repository" % (what, url))
    if not urls:
        problems.append("%s has no project URLs" % what)
    return problems


def main(argv: list[str]) -> int:
    directory = pathlib.Path(argv[1] if len(argv) > 1 else "dist")
    expected = project()
    wheel, sdist = approved(expected)
    if not directory.is_dir():
        print("FAIL: %s is not a directory" % directory)
        return 1
    problems = ["%s holds %s, which is neither the approved wheel %s nor the approved sdist %s"
                % (directory, name, wheel, sdist)
                for name in sorted(p.name for p in directory.iterdir())
                if name not in (wheel, sdist)]
    for name, check in ((wheel, check_wheel), (sdist, check_sdist)):
        if (directory / name).is_file():
            problems += check(directory / name, expected)
        else:
            problems.append("%s lacks the approved %s" % (directory, name))
    for problem in problems:
        print("FAIL: %s" % problem)
    if not problems:
        print("distributions passed: %s, %s" % (wheel, sdist))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
