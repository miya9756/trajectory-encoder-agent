"""The one finite candidate search every selector runs.

``search`` measures an ordered candidate list and keeps the smallest passing
complete result. The point pilot, complete-mesh and observed-field selectors
supply what differs between them (how one candidate is measured and how a row
is written) and keep their own saved plan formats. The rules are the same for
all three and live here:

- candidates run in the given order and an equal size keeps the earlier one;
- a failed candidate is recorded and never wins; any ordinary exception fails
  only that candidate;
- a ``TimeoutError`` stops the whole search when no deadline was given or the
  deadline has passed, and otherwise fails only that candidate (an author
  child running out of its own allowance does not end the search);
- the caller owns the row list, so a failure or timeout always carries the
  rows measured so far as evidence;
- the implementation must not change while a search runs.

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
    """The smallest passing complete result so far; an equal size keeps the earlier one.

    ``blob`` is the archive when the search keeps one, or ``None`` when only a
    size is ranked (the point pilot ranks a sum of tile packets).
    """

    def __init__(self):
        self.blob = None
        self.info = None
        self.size = None

    def __bool__(self):
        return self.size is not None

    def __len__(self):
        return len(self.blob) if self.blob is not None else 0

    def offer(self, blob, info, size=None):
        """Retain the result if strictly smaller; say whether it won."""
        size = len(blob) if size is None else size
        if self.size is not None and size >= self.size:
            return False
        self.blob, self.info, self.size = blob, info, size
        return True

    def clear(self):
        self.blob = self.info = self.size = None


SKIPPED = 'skipped'


def search(
    candidates,
    rows,
    *,
    begin,
    trial,
    failed,
    expired=None,
    recorded=None,
    deadline_message='Whole-search deadline exhausted',
):
    """Measure ``candidates`` in order; append one row each to ``rows``; return the Incumbent.

    ``begin(candidate, best)`` returns the row for this candidate. A row whose
    ``status`` is ``SKIPPED`` is recorded and not run.

    ``trial(candidate, row, best)`` encodes, freshly decodes and audits the
    candidate, fills ``row`` with its measurements and returns
    ``(blob, info, size)``: the complete archive (or ``None``), what to remember
    about a winner, and the size to rank (``None`` means ``len(blob)``). It
    raises on any failure; a partial result must never be returned.

    ``failed(candidate, row, error)`` writes the failure into ``row``.

    ``expired()`` says whether the whole-search deadline has passed; ``None``
    means there is no deadline.

    ``recorded(row)`` is called after each row is appended (progress reporting).
    """
    best = Incumbent()

    def record(row):
        rows.append(row)
        if recorded is not None:
            recorded(row)

    for candidate in candidates:
        row = begin(candidate, best)
        if row.get('status') == SKIPPED:
            record(row)
            continue
        try:
            blob, info, size = trial(candidate, row, best)
            best.offer(blob, info, size)
            blob = None
        except TimeoutError as error:
            failed(candidate, row, error)
            record(row)
            if expired is None or expired():
                raise
            continue
        except Exception as error:
            # Failure is evidence, never a winning result. Process interruption
            # and hard resource kills still propagate normally.
            failed(candidate, row, error)
            record(row)
            if expired is not None and expired():
                raise TimeoutError(deadline_message) from error
            continue
        record(row)
    return best
