__all__ = ["__version__"]


def __getattr__(name: str) -> str:
    if name != "__version__":
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("sgpu-tools")
    except PackageNotFoundError:
        return "0.0.0"
