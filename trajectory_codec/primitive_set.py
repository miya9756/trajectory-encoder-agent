"""The record a decoder of parametric primitives returns.

A primitive set is not a field of sampled positions. Each row is one primitive
described by parameters: for a 4EVER (FEVER4D) scene, a 4D ellipsoid with an
fp16 mean, a temporal mean, two isoclinic quaternions, four log-scales, a base
colour with opacity and spherical-harmonic (SH) codes. Its motion follows from
those parameters, so there are no per-frame samples to store or to bound.

- ``header`` is the scene header exactly as the source file had it;
- ``attributes`` maps an attribute name to one integer row per primitive;
- ``sh`` holds the SH codes, one int8 array per degree.

Rows come back in the order of the archive, which need not be the source's:
the archive records that its writer had permission to reorder.

This module imports no numerical package.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PrimitiveSet:
    header: bytes
    attributes: dict
    sh: tuple
    metadata: dict = field(default_factory=dict)

    @property
    def scope(self):
        return 'primitives'

    @property
    def count(self):
        return len(self.attributes['rgba'])
