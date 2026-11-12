"""Bounded, evidence-driven selection of dense-trajectory encoders.

Lazy exports keep numerical runtimes unloaded until CLI limits are installed.
"""

__version__ = "0.3.0"
__all__ = ["select_encoder", "profile_field", "recommend_candidates", "track_tiles"]


def __getattr__(name):
    if name in __all__:
        from . import selection

        return getattr(selection, name)
    raise AttributeError(name)
