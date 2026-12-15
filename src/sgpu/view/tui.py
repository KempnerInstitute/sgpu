import sys

MESSAGE = (
    "sgpu view: the terminal interface needs textual, textual-plotext and plotext,\n"
    "           which the optional view extra of sgpu provides. Install sgpu with its\n"
    "           [view] extra.\n"
    "\n"
    "           Or, needing none of them:\n"
    "             sgpu view --outline    the tree as text\n"
    "             sgpu view --summary    bars and rankings as text\n"
)


def launch(tree, **kwargs) -> int:
    try:
        from sgpu.view.app import ViewApp
    except ImportError:
        sys.stderr.write(MESSAGE)
        return 2
    ViewApp(tree, **kwargs).run()
    return 0
