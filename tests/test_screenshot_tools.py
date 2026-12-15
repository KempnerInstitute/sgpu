import importlib.util
import pathlib
import shutil
import subprocess
import sys

import pytest

from tests import child_env

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
BASH = shutil.which("bash") or "/bin/bash"
TOOLS = ("awk", "cat", "dirname", "head", "id", "mkdir", "mktemp", "mv", "rm", "sed", "sort", "tr")
FIGURES = ("scope-timeseries.svg", "scope-efficiency.svg", "view-outline.svg")
TEXTS = ("onejob.txt", "summary.txt")
REAL = ("jdoe42", "rsmith7", "kpatel3", "kempner_jdoe_lab", "research_project", "smithlab_gpu",
        "smithlab_prio", "smithlab_train")

TABLE_HEAD = """\
JOBID        USER         STATE     NODE  CPU%   MEM%   #GPU  GPU%
--------------------------------------------------------------------
"""

ONEJOB = """\
  User:      jdoe42
  Account:   kempner_jdoe_lab
  Partition: gpu_part
""" + TABLE_HEAD + """\
1001         jdoe42       COMPLETED 1     47     52     1     56
"""

SUMMARY = """\
  User:      (all users)
  Account:   (all accounts)
  Partition: gpu_part
  Select:    last 1 day, completed
""" + TABLE_HEAD + """\
1001         jdoe42       COMPLETED 1     47     52     1     56
1002         rsmith7      COMPLETED 1     11     0      1     90
1003         kpatel3      COMPLETED 1     5      38     -     -
Used/GPU-hr:                              49     41           73
Store: nothing archived for the 2 GPU job(s) here

1. Problem jobs
------------------------------------
CPU-only (1): CPU% below 10
  USER     JOBID  CPU%  RUNTIME
  kpatel3  1003   5     00:10:00
"""

EFFICIENCY = """\
  User:      jdoe42
""" + TABLE_HEAD + """\
1001         jdoe42       COMPLETED 1     47     52     1     56

2. Average efficiency  (filled = used, gray = idle)
---------------------------------------------------
     GPU%   56%  #####-----
"""

OUTLINE = """\
jdoe42  (1 jobs, 61 samples)
  1001  (1 nodes, 1 GPUs)
    node7  (1 GPUs, 0 host rows)
      GPU 0 H100  (61 samples)  GPU%=99.6
"""

FETCHING = "sgpu view: fetching account kempner_jdoe_lab user jdoe42 last 1 job ...\n"

SCOPE_HEAD = """\
  User:      (all users)
  Account:   (all accounts)
  Partition: gpu_part
"""


def _job_table(header: str, *rows: str) -> str:
    return SCOPE_HEAD + header + "\n" + "-" * len(header) + "\n" + "".join(r + "\n" for r in rows)


SHOW_ACCOUNT = _job_table(
    "JOBID  USER     ACCOUNT           STATE      CPU%  GPU%  RUNTIME   PARTITION     GPU_TYPE",
    "1001   jdoe42   kempner_jdoe_lab  COMPLETED  47    56    00:07:00  gpu_part      H100",
    "1002   rsmith7  research_project  COMPLETED  11    90    00:02:40  smithlab_gpu  A100")

ALL_METRICS = _job_table(
    "JOBID  USER     ACCOUNT           QOS            WAIT   STATE      RUNTIME   PARTITION     GPU_TYPE",
    "1001   jdoe42   kempner_jdoe_lab  normal         2m     COMPLETED  00:07:00  gpu_part      H100",
    "1002   rsmith7  research_project  smithlab_prio  1h02m  COMPLETED  00:02:40  smithlab_gpu  A100")

NAME_COLUMN = _job_table("JOBID  USER    NAME            STATE      PARTITION",
                         "1001   jdoe42  smithlab_train  COMPLETED  gpu_part")

MISALIGNED = _job_table("JOBID  USER    ACCOUNT           STATE      PARTITION",
                        "1001   jdoe42  kempner_jdoe_lab  COMPLETED  1  gpu_part")

GROUPED = SCOPE_HEAD.replace("(all accounts)", "kempner_jdoe_lab") + """\
GROUP       USER  CPU%  GPU%
----------------------------
gpu_part          47    56
  jdoe42          47    56
Used:             47    56
"""

PER_GPU = SCOPE_HEAD.replace("(all users)", "jdoe42") + """\
Job 1001  [COMPLETED]  smithlab_train  research_project
  NODE   GPU  CPU%
  ----------------
  node7  0    47
"""

FAKE_SGPU = """#!/bin/bash
case "$*" in
  *--plot-ts-overlay*) out=timeseries ;;
  "view --outline"*) out=outline ;;
  "scope finished -N"*) out=efficiency ;;
  "scope finished"*) out=summary ;;
  "scope -j"*) out=onejob ;;
  *) echo "fake sgpu: unexpected arguments: $*" >&2; exit 9 ;;
esac
cat "FAKES/$out" || exit 3
if [ -f "FAKES/$out.err" ]; then cat "FAKES/$out.err" >&2; fi
"""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _outputs(**changed) -> dict:
    outputs = {"timeseries": "job 1001  node7\n  GPU%  56\n", "efficiency": EFFICIENCY,
               "onejob": ONEJOB, "summary": SUMMARY, "outline": OUTLINE,
               "outline.err": FETCHING, "squeue": "bystander\n", "sacct": "jdoe42\n"}
    outputs.update(changed)
    return outputs


def _screenshots(tmp_path, outputs: dict, old: str = "", **env):
    """Run a copy of the screenshot script under tmp_path, with fake sgpu, squeue and sacct."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    for name in ("make_screenshots.sh", "mask_users.py", "trim_rows.py", "ansi2svg.py"):
        shutil.copy(SCRIPTS / name, root / "scripts" / name)
    if old:
        for folder, names in (("figures", FIGURES), ("scope", TEXTS)):
            (root / "docs" / folder).mkdir(parents=True)
            for name in names:
                (root / "docs" / folder / name).write_text(old)
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    for name, text in outputs.items():
        (fakes / name).write_text(text)
    box = tmp_path / "bin"
    box.mkdir()
    for tool in TOOLS:
        found = shutil.which(tool)
        assert found, "%s is not installed" % tool
        (box / tool).symlink_to(found)
    for name, body in (("sgpu", FAKE_SGPU), ("squeue", '#!/bin/bash\ncat "FAKES/squeue"\n'),
                       ("sacct", '#!/bin/bash\ncat "FAKES/sacct"\n')):
        (box / name).write_text(body.replace("FAKES", str(fakes)))
        (box / name).chmod(0o755)
    environment = child_env.environment(
        {}, first=[box], HOME=str(tmp_path), SGPU=str(box / "sgpu"), PYBIN=sys.executable,
        TS_JOB="1001", SUM_SELECT="-p gpu_part -D 1")
    environment.update(env)
    done = subprocess.run([BASH, str(root / "scripts" / "make_screenshots.sh")],
                          capture_output=True, text=True, env=environment, cwd=str(tmp_path),
                          timeout=150)
    return root, done


def _mask_users(*args: str, text: str = "jdoe42 ran job 1001\n"):
    return subprocess.run([sys.executable, str(SCRIPTS / "mask_users.py"), *args], input=text,
                          capture_output=True, text=True, timeout=60, env=child_env.environment())


def test_mask_users_given_no_names_fails_and_writes_nothing():
    done = _mask_users()
    assert done.returncode == 1
    assert done.stdout == ""
    assert "no user or account name" in done.stderr


def test_mask_users_fails_when_the_capture_shows_no_user_or_account_name(tmp_path):
    capture = tmp_path / "capture.txt"
    capture.write_text("  User:      (all users)\n  Partition: gpu_part\n(nothing matched jobs 1001)\n")
    done = _mask_users("--names-in", str(capture))
    assert done.returncode == 1
    assert done.stdout == ""


def test_mask_users_masks_the_names_a_capture_shows(tmp_path):
    capture = tmp_path / "capture.txt"
    capture.write_text(SUMMARY)
    done = _mask_users("--names-in", str(capture), text=SUMMARY)
    assert done.returncode == 0, done.stderr
    assert not [name for name in REAL if name in done.stdout]
    assert {"alice", "bob", "carol"} <= set(done.stdout.split())


SUMMARY_NAMES = {"jdoe42": "user", "rsmith7": "user", "kpatel3": "user", "gpu_part": "partition"}


def test_printed_names_reads_every_users_row_and_not_the_lines_after_a_table():
    assert _load("mask_users").printed_names(SUMMARY) == SUMMARY_NAMES


def test_printed_names_reads_the_header_lines():
    names = _load("mask_users").printed_names(ONEJOB.replace("jdoe42", "jdoe42, rsmith7", 1))
    assert names == {"jdoe42": "user", "rsmith7": "user", "kempner_jdoe_lab": "account",
                     "gpu_part": "partition"}


def test_printed_names_reads_colored_tables():
    colored = SUMMARY.replace("rsmith7", "\x1b[31mrsmith7\x1b[0m").replace("JOBID", "\x1b[1mJOBID")
    assert _load("mask_users").printed_names(colored) == SUMMARY_NAMES


def test_printed_names_reads_a_view_outline_and_its_fetching_line():
    fetching = FETCHING.replace("account", "partition smithlab_gpu account")
    names = _load("mask_users").printed_names(fetching + OUTLINE)
    assert names == {"jdoe42": "user", "kempner_jdoe_lab": "account", "smithlab_gpu": "partition"}


def test_printed_names_leaves_out_placeholders():
    text = "  User:      (explicit job IDs)\n" + TABLE_HEAD + "1001  -  COMPLETED  1  47  -  -  -\n"
    assert _load("mask_users").printed_names(text) == {}


@pytest.mark.parametrize("capture", [SHOW_ACCOUNT, ALL_METRICS], ids=["show-account", "all-metrics"])
def test_printed_names_reads_the_account_column_when_the_header_names_no_account(capture):
    names = _load("mask_users").printed_names(capture)
    assert {name: kind for name, kind in names.items() if kind != "qos"} == {
        "jdoe42": "user", "rsmith7": "user", "kempner_jdoe_lab": "account",
        "research_project": "account", "gpu_part": "partition", "smithlab_gpu": "partition"}


def test_the_qos_column_of_all_metrics_is_read_and_masked():
    masker = _load("mask_users")
    names = masker.printed_names(ALL_METRICS)
    assert {name for name, kind in names.items() if kind == "qos"} == {"normal", "smithlab_prio"}
    rows = [line.split() for line in masker.mask(ALL_METRICS, names).splitlines()]
    assert [row[3] for row in rows if row[:1] in (["1001"], ["1002"])] == ["qos", "qos2"]


@pytest.mark.parametrize("capture", [SHOW_ACCOUNT, ALL_METRICS], ids=["show-account", "all-metrics"])
def test_mask_users_masks_the_user_and_the_account_of_one_row(tmp_path, capture):
    path = tmp_path / "capture.txt"
    path.write_text(capture)
    done = _mask_users("--names-in", str(path), text=capture)
    assert done.returncode == 0, done.stderr
    assert not [real for real in REAL if real in done.stdout]
    row = next(line.split() for line in done.stdout.splitlines() if line.startswith("1002"))
    assert row[:3] == ["1002", "bob", "lab_dave"]
    assert row[-2:] == ["gpu2", "A100"]


def test_mask_replaces_qos_and_partition_names_only_as_whole_words():
    text = "test on shared, \x1b[1mtest\x1b[0m; latest tests unshared, normal not abnormal\n"
    names = {"shared": "partition", "test": "partition", "normal": "qos"}
    assert _load("mask_users").mask(text, names) == (
        "gpu2 on gpu   , \x1b[1mgpu2\x1b[0m; latest tests unshared, qos    not abnormal\n")


@pytest.mark.parametrize("capture, reason", [
    (NAME_COLUMN, "a job table with a NAME column"),
    (GROUPED, "--group table"),
    (PER_GPU, "--per-gpu or --per-node"),
    (MISALIGNED, "job 1001 does not line up"),
], ids=["name-column", "group-table", "per-gpu-job-line", "misaligned-row"])
def test_mask_users_refuses_a_capture_whose_names_it_cannot_tell_apart(tmp_path, capture, reason):
    path = tmp_path / "capture.txt"
    path.write_text(capture)
    done = _mask_users("--names-in", str(path), text=capture)
    assert done.returncode == 1
    assert done.stdout == ""
    assert reason in done.stderr


def test_a_finished_jobs_owner_is_masked_in_every_figure(tmp_path):
    root, done = _screenshots(tmp_path, _outputs(), ONLY="svg", VIEW_SELECT="-u jdoe42 -N 1")
    assert done.returncode == 0, done.stderr
    for name in FIGURES:
        figure = (root / "docs" / "figures" / name).read_text()
        assert not [real for real in REAL if real in figure], name
    assert "alice" in (root / "docs" / "figures" / "view-outline.svg").read_text()
    assert not list((root / "docs").glob(".captures.*"))


def test_a_multi_user_selection_masks_every_user(tmp_path):
    root, done = _screenshots(tmp_path, _outputs(), ONLY="text")
    assert done.returncode == 0, done.stderr
    summary = (root / "docs" / "scope" / "summary.txt").read_text()
    onejob = (root / "docs" / "scope" / "onejob.txt").read_text()
    assert not [real for real in REAL if real in summary + onejob]
    assert {"alice", "bob", "carol"} <= set(summary.split())
    assert "  User:      alice\n" in onejob
    assert "  Account:   lab_alice\n" in onejob


@pytest.mark.parametrize("select, summary", [
    ("-p gpu_part -D 1 --show account", SHOW_ACCOUNT),
    ("-p gpu_part -D 1 --all-metrics", ALL_METRICS),
], ids=["show-account", "all-metrics"])
def test_a_summary_with_an_account_column_is_captured_with_every_name_masked(tmp_path, select, summary):
    root, done = _screenshots(tmp_path, _outputs(summary=summary), ONLY="text", SUM_SELECT=select)
    assert done.returncode == 0, done.stderr
    captured = (root / "docs" / "scope" / "summary.txt").read_text()
    assert not [real for real in REAL if real in captured]
    assert {"alice", "bob", "lab_carol", "lab_dave", "gpu2"} <= set(captured.split())


@pytest.mark.parametrize("only, changed, message", [
    ("svg", {"outline": "(nothing matched jobs 1001)\n",
             "outline.err": "sgpu view: fetching jobs 1001 ...\n", "squeue": ""},
     "no user or account name"),
    ("text", {"summary": SCOPE_HEAD}, "no user or account name"),
    ("text", {"summary": GROUPED}, "--group table"),
], ids=["figures", "text", "grouped-summary"])
def test_a_capture_without_names_to_read_stops_the_run_and_keeps_the_old_captures(tmp_path, only,
                                                                                    changed, message):
    root, done = _screenshots(tmp_path, _outputs(**changed), old="old capture\n", ONLY=only)
    assert done.returncode != 0
    assert message in done.stderr
    for folder, names in (("figures", FIGURES), ("scope", TEXTS)):
        for name in names:
            assert (root / "docs" / folder / name).read_text() == "old capture\n", name
    assert not list((root / "docs").glob(".captures.*"))


def test_a_failing_step_keeps_the_old_captures(tmp_path):
    outputs = _outputs()
    del outputs["outline"]
    root, done = _screenshots(tmp_path, outputs, old="old capture\n", ONLY="svg")
    assert done.returncode != 0
    for name in FIGURES:
        assert (root / "docs" / "figures" / name).read_text() == "old capture\n", name


def _table(values, users=("jdoe42",)) -> str:
    rows = "".join("%d         %-12s COMPLETED 1     47     52     1     %s\n"
                   % (2000 + n, users[n % len(users)], value) for n, value in enumerate(values))
    return "  User:      (all users)\n" + TABLE_HEAD + rows + "\n1. Problem jobs\n---\n"


def _kept(output: str) -> list:
    return [fields[0] for fields in map(str.split, output.splitlines())
            if fields and fields[0].isdigit()]


def _trim(*args: str, text: str):
    return subprocess.run([sys.executable, str(SCRIPTS / "trim_rows.py"), *args], input=text,
                          capture_output=True, text=True, timeout=60, env=child_env.environment())


def test_trim_keeps_the_first_rows_when_no_row_has_a_value():
    done = _trim(text=_table(["-"] * 8))
    assert done.returncode == 0, done.stderr
    assert _kept(done.stdout) == ["2000", "2001", "2002", "2003", "2004", "2005"]
    assert "... 2 more rows ..." in done.stdout


def test_trim_with_keep_one_keeps_the_median_row():
    done = _trim("--keep", "1", text=_table([10, 50, 30, 90, 70]))
    assert done.returncode == 0, done.stderr
    assert _kept(done.stdout) == ["2001"]
    assert "... 4 more rows ..." in done.stdout


def test_trim_spreads_the_rows_from_lowest_to_highest():
    done = _trim("--keep", "3", text=_table([90 - 10 * n for n in range(10)]))
    assert done.returncode == 0, done.stderr
    assert _kept(done.stdout) == ["2000", "2005", "2009"]


def test_trim_fills_places_left_with_rows_without_a_value():
    done = _trim("--keep", "4", text=_table(["-", 40, "-", "-", 10, "-", "nan", "-"]))
    assert done.returncode == 0, done.stderr
    assert _kept(done.stdout) == ["2000", "2001", "2002", "2004"]


@pytest.mark.parametrize("ending", ["", "\n"], ids=["no-newline", "newline"])
def test_trim_of_a_table_without_sections_repeats_no_row(ending):
    done = _trim("--column", "2", "--keep", "1", text="JOBID GPU%\n1 10\n2 20\n3 30" + ending)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "JOBID GPU%\n2 20\n... 2 more rows ..." + ending


def test_trim_keeps_a_section_right_below_the_rows_and_repeats_no_row():
    done = _trim("--column", "2", "--keep", "1",
                 text="JOBID GPU%\n1 10\n2 20\n3 30\n1. Problem jobs\n")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "JOBID GPU%\n2 20\n... 2 more rows ...\n1. Problem jobs\n"


def test_trim_passes_a_short_table_through():
    table = _table([1, 2, 3])
    done = _trim(text=table)
    assert done.returncode == 0, done.stderr
    assert done.stdout == table


@pytest.mark.parametrize("args", [
    ("--keep", "0"), ("--keep", "-1"), ("--column", "0"), ("--column", "x"), ("--keep",),
    ("--rows", "3"),
], ids=lambda args: " ".join(args))
def test_trim_refuses_bad_arguments_and_writes_nothing(args):
    done = _trim(*args, text=_table(range(8)))
    assert done.returncode == 2
    assert done.stdout == ""


def test_a_summary_whose_rows_have_no_value_is_still_captured(tmp_path):
    summary = _table(["-"] * 8, users=("jdoe42", "rsmith7"))
    root, done = _screenshots(tmp_path, _outputs(summary=summary), old="old capture\n",
                              ONLY="text")
    assert done.returncode == 0, done.stderr
    captured = (root / "docs" / "scope" / "summary.txt").read_text()
    assert len(_kept(captured)) == 6
    assert "... 2 more rows ..." in captured
    assert not [real for real in REAL if real in captured]
