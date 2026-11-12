"""The one record every decoder returns.

A field is dense positions ``[tracks, frames, xyz]`` on one clock. The optional
members say which kind of field it is; a decoder sets only what the archive
carries and never invents the rest:

- ``valid`` marks observed samples (hidden samples are NaN in ``positions``);
- ``triangles`` is the fixed topology of a fully visible mesh;
- ``track_ids`` and ``labels`` are the original row identities of an observed
  field (``labels`` is stored in archives under the name ``organ_labels``);
- ``retained_tracks`` and ``source_valid`` are present only when a caller
  explicitly allowed coverage loss.

This module imports no numerical package.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Field:
    positions: object
    times: object
    valid: object = None
    triangles: object = None
    track_ids: object = None
    labels: object = None
    metadata: dict = field(default_factory=dict)
    retained_tracks: object = None
    source_valid: object = None

    @property
    def scope(self):
        """``mesh``, ``observed`` or ``points``, from the members that are set."""
        if self.triangles is not None:
            return 'mesh'
        if self.track_ids is not None:
            return 'observed'
        return 'points'
