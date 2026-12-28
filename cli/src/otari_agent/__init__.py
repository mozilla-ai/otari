import time

LOADED_NS = time.time_ns()

# Written at build time by setuptools-scm from the Git tag; absent in a source tree nothing has
# built.
try:
    from otari_agent._version import __version__
except ImportError:
    __version__ = "0.0.0"

__all__ = ["LOADED_NS", "__version__"]
