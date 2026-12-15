import subprocess
import sys

from tests import child_env

from .conftest import FIXTURES


def _without_textual(code: str) -> subprocess.CompletedProcess:
    block = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('textual', 'textual_plotext'):\n"
        "            raise ImportError('no %s in this install' % name, name=name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "for m in [m for m in sys.modules\n"
        "          if m.split('.')[0] in ('textual','textual_plotext')]:\n"
        "    del sys.modules[m]\n"
    )
    return subprocess.run([sys.executable, "-c", block + code],
                          capture_output=True, text=True, env=child_env.environment())


def test_a_base_install_names_the_extra_rather_than_tracebacking():
    done = _without_textual(
        "from sgpu.view import tui\n"
        "raise SystemExit(tui.launch(object()))\n")
    assert done.returncode == 2, done.stderr
    assert "[view] extra" in done.stderr and "textual" in done.stderr
    assert "Traceback" not in done.stderr


def test_it_points_at_the_two_paths_that_still_work():
    done = _without_textual(
        "from sgpu.view import tui\n"
        "raise SystemExit(tui.launch(object()))\n")
    assert "--outline" in done.stderr and "--summary" in done.stderr


def test_the_import_is_of_a_name_not_a_module():
    done = _without_textual(
        "try:\n"
        "    from sgpu.view.app import ViewApp\n"
        "except ImportError as exc:\n"
        "    print(type(exc).__name__, exc.name)\n")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[0] == "ImportError"


def test_the_text_paths_need_no_terminal_library():
    done = _without_textual(
        "from sgpu.view import cli\n"
        "raise SystemExit(cli.main(['--outline', '--from', %r]))\n"
        % str(FIXTURES / "ts_sample.csv"))
    assert done.returncode == 0, done.stderr
    assert "alice" in done.stdout
