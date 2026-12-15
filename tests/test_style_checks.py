import pathlib
import subprocess

import pytest

from tests.conftest import git_environment
from tests.release_tools import load

check_docs = load("check_docs")

check_comments = load("check_comments")

ROOT = pathlib.Path(__file__).resolve().parents[1]

DASH = "spaced double hyphen used as a dash"

CAPTURE = "\n".join([
    '<svg class="rich-terminal" xmlns="http://www.w3.org/2000/svg">',
    '<text class="title" x="374" y="27">sgpu&#160;scope&#160;-j&#160;1&#160;--plot-ts</text>',
    '<text class="r1" x="0" y="20" textLength="61">-----</text>',
    '<text class="r1" x="0" y="44.4" textLength="97.6">&#160;bars&#160;</text>',
    '<text class="r2" x="97.6" y="44.4" textLength="48.8">--&#160;over</text>',
    '<text class="r1" x="732" y="44.4" textLength="12.2">',
    '</text>',
    '</svg>',
]) + "\n"


def _write(tmp_path, name, text, mode=0o644):
    path = tmp_path / name
    path.write_text(text)
    path.chmod(mode)
    return path


def test_a_dash_split_across_the_pieces_of_a_captured_row_is_found(tmp_path):
    assert check_docs.svg_problems(_write(tmp_path, "capture.svg", CAPTURE)) == ["4: %s" % DASH]


def test_a_rule_and_the_flags_in_a_capture_title_are_not_dashes(tmp_path):
    clean = CAPTURE.replace("&#160;bars&#160;</text>", "&#160;bars,</text>").replace(
        ">--&#160;over<", ">&#160;over<")
    assert check_docs.svg_problems(_write(tmp_path, "capture.svg", clean)) == []


def test_figure_labels_and_descriptions_are_read(tmp_path):
    figure = _write(tmp_path, "figure.svg",
                    '<svg xmlns="http://www.w3.org/2000/svg"><desc>the colour key</desc>\n'
                    '<text x="1" y="2">jobs &#8212; nodes</text></svg>\n')
    assert check_docs.svg_problems(figure) == ["1: British spelling 'colour'", "2: em dash"]


@pytest.mark.parametrize("word", ["unlabelled", "relabelled", "uncancelled", "mislabelled"])
def test_a_british_spelling_behind_a_prefix_is_found(word):
    assert check_docs.text_problems("the image is %s" % word, False) == [
        "British spelling %r" % word]


@pytest.mark.parametrize("word", ["unlabeled", "relabeled", "canceled", "reprocessed"])
def test_us_spellings_with_a_prefix_pass(word):
    assert check_docs.text_problems("the image is %s" % word, False) == []


SCRIPT = """#!/bin/bash
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
git -C "$REPO" diff --quiet "$LABEL" HEAD -- src pyproject.toml
printf -- '%s\\n' "$HERE"
echo "image  : $(basename -- "$SIF")  (${LABEL:-<unlabeled>})"
echo "verified<<VERIFIED" >> "$OUT"
(cd dist && sha256sum -- *)
cat <<'USAGE'
Usage: deploy.sh [--dry-run] [--force] DEST
USAGE
"""


def test_shell_code_may_end_its_options_with_a_double_hyphen(tmp_path):
    assert check_docs.shell_problems(_write(tmp_path, "deploy.sh", SCRIPT, 0o755)) == []


@pytest.mark.parametrize("line,problem", [
    ('echo "image  : $(basename -- "$SIF")  (${LABEL:-<unlabelled>})"',
     "British spelling 'unlabelled'"),
    ('[ -n "$DEST" ] || { echo "deploy.sh: a directory -- not a file" >&2; exit 2; }', DASH),
    ('printf "%s -- done\\n" "$DEST"', DASH),
    ('echo "deploy.sh: refusing — the tree is dirty"', "em dash"),
])
def test_a_message_a_script_prints_is_prose(tmp_path, line, problem):
    script = _write(tmp_path, "deploy.sh", SCRIPT + line + "\n", 0o755)
    assert check_docs.shell_problems(script) == ["%d: %s" % (SCRIPT.count("\n") + 1, problem)]


def test_usage_text_is_prose(tmp_path):
    script = SCRIPT.replace("Usage: deploy.sh", "Copy the parts -- nothing else. Usage: deploy.sh")
    assert check_docs.shell_problems(_write(tmp_path, "deploy.sh", script, 0o755)) == [
        "9: %s" % DASH]


def test_the_container_help_section_is_prose(tmp_path):
    definition = _write(tmp_path, "sgpu.def",
                        "Bootstrap: docker\n%post\n    cd -- /opt\n%help\n"
                        "    sgpu -- the tool\n%labels\n    Tool sgpu\n")
    assert check_docs.shell_problems(definition) == ["5: %s" % DASH]


def _strings(tmp_path, source):
    return check_docs.string_problems(_write(tmp_path, "module.py", source))


@pytest.mark.parametrize("source,problem", [
    ('TITLE = "Every GPU \\u2014 its metrics overlaid"\n', "em dash"),
    ('LABEL = f"{1} jobs \\u2014 {2} nodes"\n', "em dash"),
    ('NOTE = ("a value split across --"\n        " two literals")\n', DASH),
    ('NOTE = "a dash at the end of a line --\\n      and the next line"\n', DASH),
    ('NOTE = "a dash that ends the message --"\n', DASH),
])
def test_a_string_is_checked_as_the_program_prints_it(tmp_path, source, problem):
    assert _strings(tmp_path, source) == ["1: %s" % problem]


def test_flags_option_ends_and_rules_in_strings_are_not_dashes(tmp_path):
    source = ('ARGV = ["srun", "--", "--help", "--no-store"]\n'
              'RULE = "-" * 20 + "\\n" + "--------" + "\\n--------\\n"\n'
              'HELP = ("use --help, or --no-store"\n        " --all-metrics for more")\n')
    assert _strings(tmp_path, source) == []


def test_indented_client_setup_commands_in_strings_are_not_prose(tmp_path):
    source = ('HELP = "Add it:\\n\\n  claude mcp add -s user sgpu -- sgpu mcp\\n'
              '  codex mcp add sgpu -- ssh -T LOGIN sgpu mcp\\n'
              '  codex mcp add sgpu -- ssh -T me@login.example.org /opt/sgpu/bin/sgpu mcp\\n"\n')
    assert _strings(tmp_path, source) == []


@pytest.mark.parametrize("source,problems", [
    ('NOTE = "Generated with Claude"\n', ["1: AI attribution 'Claude'"]),
    ('NOTE = "claude mcp add sgpu -- sgpu mcp"\n', ["1: %s" % DASH, "1: AI attribution 'claude'"]),
    ('NOTE = "  codex is the client"\n', ["1: AI attribution 'codex'"]),
    ('NOTE = "  claude mcp add -s user sgpu -- sgpu mcp # Generated with OpenAI"\n',
     ["1: %s" % DASH, "1: AI attribution 'claude'"]),
    ('NOTE = "  claude mcp add helper -- other-tool"\n', ["1: %s" % DASH, "1: AI attribution 'claude'"]),
])
def test_client_names_outside_a_setup_command_are_still_found(tmp_path, source, problems):
    assert _strings(tmp_path, source) == problems


def test_the_shipped_package_strings_pass():
    paths = [path for folder in ("src", "bin", "scripts")
             for path in sorted((ROOT / folder).rglob("*.py"))]
    assert paths
    problems = ["%s:%s" % (path.relative_to(ROOT), problem)
                for path in paths for problem in check_docs.string_problems(path)]
    assert problems == []


def test_the_shipped_figures_and_scripts_pass():
    figures = sorted((ROOT / "docs" / "figures").glob("*.svg"))
    assert figures
    scripts = [ROOT / "container" / name for name in ("deploy.sh", "build.sh", "sgpu-container")]
    for path in figures + scripts:
        problems = (check_docs.svg_problems(path) if path.suffix == ".svg"
                    else check_docs.shell_problems(path))
        assert problems == [], "%s: %s" % (path.relative_to(ROOT), problems)


def _markdown(tmp_path, text):
    return check_comments.markdown_problems(_write(tmp_path, "guide.md", text))


def test_an_explanatory_comment_in_a_shell_example_is_found(tmp_path):
    problems = _markdown(tmp_path, "# Setup\n\n```bash\nsgpu scope probe\n"
                                   "sgpu scope config    # what resolved\n```\n")
    assert [p.split(":")[0] for p in problems] == ["5"]


def test_a_commented_out_setting_in_an_indented_example_is_found(tmp_path):
    problems = _markdown(tmp_path, "- Health gate:\n\n  ```toml\n  [health]\n"
                                   "  # storage_paths = [\"/scratch\"]\n  ```\n")
    assert [p.split(":")[0] for p in problems] == ["5"]


def test_query_and_console_examples_are_checked(tmp_path):
    problems = _markdown(tmp_path, "```promql\nup == 1    # every target\n```\n\n"
                                   "```console\n$ sgpu scope -j 1    # one job\n"
                                   "JOBID  #GPU  GPU%\n1      4     99\n```\n")
    assert [p.split(":")[0] for p in problems] == ["2", "6"]


def test_directives_quotes_shebangs_and_output_are_not_comments(tmp_path):
    problems = _markdown(tmp_path, "```bash\n#!/bin/bash\n#SBATCH --time=01:00:00\n"
                                   "echo \"a # b\" ${#names[@]}\n```\n\n"
                                   "```\n#SCRON --partition=<partition>\n"
                                   "JOBID  #GPU\n```\n\n```text\n# a heading of output\n```\n")
    assert problems == []


def _markdown_files(home) -> list[str]:
    """The tracked Markdown files, or outside a git checkout every one beside the code."""
    try:
        return subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, env=git_environment(home),
                              capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        skip = {"build", "dist", "node_modules"}
        return sorted(str(path.relative_to(ROOT)) for path in ROOT.rglob("*.md")
                      if not any(part.startswith(".") or part in skip
                                 or part.endswith(".egg-info")
                                 for part in path.relative_to(ROOT).parts[:-1]))


def test_the_documentation_examples_carry_no_comments(tmp_path):
    listed = _markdown_files(tmp_path)
    assert "docs/scope/admin.md" in listed
    for name in listed:
        assert check_comments.markdown_problems(ROOT / name) == [], name
