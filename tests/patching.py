"""Patch a function wherever the package holds it, and leave no copy behind after the test."""

import contextlib
import sys


def _package_modules() -> list:
    return [module for name, module in list(sys.modules.items())
            if module is not None and (name == "sgpu" or name.startswith("sgpu."))]


def _rebind(swaps: dict) -> list:
    """(module, attribute, new) for each package attribute that holds an old value of ``swaps``.

    ``swaps`` maps id(old) to (old, new).
    """
    found = []
    for module in _package_modules():
        for attribute, value in list(vars(module).items()):
            swap = swaps.get(id(value))
            if swap is not None and value is swap[0]:
                found.append((module, attribute, swap[1]))
    return found


@contextlib.contextmanager
def patched_everywhere(monkeypatch, *patches):
    """Each (owner, name, replacement) in place on its owner and in every package module holding it.

    A module that imported the function by name holds its own reference, which patching the
    owner alone misses. A module first imported inside the block binds whatever the owner held
    then, the replacement or a test's own stub of it; on leaving, every package module still
    holding one of those gets the original back, so no module keeps it after the test.
    """
    originals = []
    for owner, name, replacement in patches:
        original = getattr(owner, name)
        originals.append((owner, name, original, replacement))
        monkeypatch.setattr(owner, name, replacement)
    for module, attribute, new in _rebind({id(original): (original, replacement)
                                           for _owner, _name, original, replacement in originals}):
        monkeypatch.setattr(module, attribute, new)
    try:
        yield
    finally:
        swaps = {}
        for owner, name, original, replacement in originals:
            for held in (replacement, getattr(owner, name)):
                if held is not original:
                    swaps[id(held)] = (held, original)
        for module, attribute, new in _rebind(swaps):
            setattr(module, attribute, new)
