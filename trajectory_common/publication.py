"""Atomic publication of a new owned output directory without replacement."""

from __future__ import annotations

from trajectory_common import platform_limits


def publish_directory(stage, target):
    """Atomically rename staging to a new target; never replace another owner."""
    # os.rename can replace an existing empty directory; the platform layer
    # gives a rename that refuses an existing target, races included.
    try:
        platform_limits.rename_noreplace(stage, target)
    except FileExistsError as error:
        raise FileExistsError('Output appeared before publication: ' + str(target)) from error
