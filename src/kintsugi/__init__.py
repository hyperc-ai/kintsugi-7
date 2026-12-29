"""Kintsugi 7: a pretrained model that decides what to order from an incomplete and damaged business record."""

from importlib.metadata import PackageNotFoundError, version

from .model import DEFAULT_CAUTION, Decision, Kintsugi, NotEnoughHistory

try:
    __version__ = version("kintsugi-7")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["DEFAULT_CAUTION", "Decision", "Kintsugi", "NotEnoughHistory", "__version__"]
