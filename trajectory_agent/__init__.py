"""Bounded, evidence-driven selection of dense-trajectory encoders.

``compress(source, epsilon=...)`` runs the selection of every scope and returns
a ``Result``; ``decode(data)`` opens every file this project writes. Lazy
exports keep numerical runtimes unloaded until CLI limits are installed.
"""

__version__ = "0.3.0"
_EXPORTS = {
    "compress": "entry",
    "Result": "entry",
    "scope_of": "entry",
    "decode": "decoding",
    "select_encoder": "selection",
    "profile_field": "selection",
    "recommend_candidates": "selection",
    "track_tiles": "selection",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module("." + _EXPORTS[name], __name__), name)
    raise AttributeError(name)
