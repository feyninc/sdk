"""Feyn Python SDK. Traces and scores live in `feyn.trace`, training in `feyn.tune`."""

from feyn._http import FeynError
from feyn._version import __version__

__all__ = ["FeynError", "__version__"]
