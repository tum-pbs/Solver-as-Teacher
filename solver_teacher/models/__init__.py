"""Student model protocol and lazy optional wrappers."""

from importlib import import_module
from .base import PDEFoundationModel
from .factory import build_model

_WRAPPERS = {
    "P3DWrapper": "p3d_wrapper",
}
__all__ = ["PDEFoundationModel", "build_model", *_WRAPPERS]


def __getattr__(name):
    if name in _WRAPPERS:
        value = getattr(import_module("." + _WRAPPERS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
