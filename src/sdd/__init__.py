
"""Sensitive Data Discovery (SDD): A read-only, sample-based personal identifier discovery tool for Linux."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sensitive-data-discovery")
except PackageNotFoundError:
    __version__ = "0+unknown"
