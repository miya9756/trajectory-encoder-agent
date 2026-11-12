"""Mechanics shared by every finite candidate search in the agent.

The point pilot, complete-mesh and observed-field selectors each measure a
finite ordered candidate list and keep the smallest passing complete result.
Their saved plan formats differ and stay with each selector; the rules below
are common: a failure or timeout carries its plan as evidence, a failed
candidate is recorded and never wins, byte ties keep the earlier candidate, and
the implementation must not change while a search runs.

No numerical module is imported here.
"""

from __future__ import annotations

from pathlib import Path

MAX_ERROR_TEXT = 2048


class SearchFailure(ValueError):
    """A finished search without an acceptable winner; ``plan`` is its evidence."""

    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.evidence = plan


class SearchTimeout(TimeoutError):
    """A search stopped by its whole-action deadline; ``plan`` is incomplete evidence."""

    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.evidence = plan


def implementation_fingerprints():
    """Bounded recursive source inventory of the product packages for a measured run."""
    from trajectory_common import source_inventory

    return source_inventory.source_fingerprints(Path(__file__).resolve().parents[1])


def failure_fields(error):
    """Bounded JSON fields describing one failed candidate."""
    return dict(error_type=type(error).__name__, error=str(error)[:MAX_ERROR_TEXT])


class Incumbent:
    """The smallest passing complete archive so far; an equal size keeps the earlier one."""

    def __init__(self):
        self.blob = None
        self.info = None

    def __bool__(self):
        return self.blob is not None

    def __len__(self):
        return len(self.blob) if self.blob is not None else 0

    def offer(self, blob, info):
        """Retain ``blob`` and its description if strictly smaller; say whether it won."""
        if self.blob is not None and len(blob) >= len(self.blob):
            return False
        self.blob, self.info = blob, info
        return True

    def clear(self):
        self.blob = self.info = None
