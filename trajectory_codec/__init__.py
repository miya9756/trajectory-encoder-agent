"""Bounded, sample-time trajectory compression experiments.

Lazy imports let the command-line launcher establish process limits before
loading numerical runtimes.
"""

__all__ = ['METHODS', 'TrajectoryRecord', 'audit', 'decode', 'encode', 'workspace_bound']


def __getattr__(name):
    if name in __all__:
        from trajectory_codec import api

        return getattr(api, name)
    raise AttributeError(name)
