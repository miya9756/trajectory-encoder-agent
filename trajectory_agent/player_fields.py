"""Archives of the common decoder registry in the local player.

A native stream is indexed packet by packet and decoded one packet at a time
(``player.ArchiveIndex``). Every other archive the system writes, a mesh, an
observed field with births or a tiled field, is decoded whole by the one
registry (``trajectory_agent.archive``) and shown as one packet of all its
tracks. The player never chooses a decoder itself, and it starts no external
program: an archive that needs one is reported as such.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from trajectory_common.budget import DEFAULT_WORK_BYTES

# Edges of a mesh drawn in a preview, among the tracks the preview keeps.
MAX_EDGES = 16384
# What a checkout without Git LFS holds in place of an archive.
LFS_POINTER = b'version https://git-lfs.github.com/spec/'


def _label(meta, scope):
    """A short name of the path that wrote the archive."""
    if meta.get('kind') == 'base-sparse-v1' and isinstance(meta.get('base'), str):
        order = ['morton'] if meta.get('order') == 'morton' else []
        return '+'.join(order + meta['base'].split('-') + ['sparse'])
    for key in ('method', 'kind'):
        if isinstance(meta.get(key), str):
            return meta[key][:80]
    return str(scope)


class FieldArchive:
    """One decoded archive of the registry, with the interface of ``ArchiveIndex``."""

    def __init__(self, path, *, name=None, archive_id=None, max_work_bytes=DEFAULT_WORK_BYTES):
        import numpy as np
        from trajectory_agent import player
        from trajectory_agent.archive import decode_archive

        self.path = Path(path)
        self.name = str(name if name is not None else self.path.name)[:160]
        self.max_work_bytes = player._int(max_work_bytes, 'max_work_bytes', 1 << 20, 1 << 30)
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError('Archive must be a regular file, not a symlink')
        self.fingerprint = player._fingerprint(self.path)
        self.bytes = self.fingerprint[2]
        self.id = (
            archive_id
            or hashlib.sha256(repr((self.path.name, self.fingerprint)).encode()).hexdigest()[:24]
        )
        if self.bytes > self.max_work_bytes:
            raise MemoryError('Archive exceeds working-memory limit')
        record = decode_archive(self.path.read_bytes(), max_work_bytes=self.max_work_bytes)
        positions = record.positions
        if (
            not isinstance(positions, np.ndarray)
            or positions.ndim != 3
            or positions.shape[2] not in (2, 3)
            or positions.dtype.str not in ('<f4', '<f8')
            or 0 in positions.shape
        ):
            raise ValueError('Decoded archive is not a float32 or float64 trajectory field')
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        epsilon = meta.get('epsilon')
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or epsilon <= 0
        ):
            epsilon = None
        self.record = record
        self.scope = str(record.scope)
        self.shape = tuple(int(v) for v in positions.shape)
        self.dtype = positions.dtype.str
        self._times = record.times
        codec = _label(meta, self.scope)
        self.packets = (
            player.Packet(0, self.bytes, 0, self.shape[0], codec, epsilon and float(epsilon)),
        )
        self.check_unchanged()

    def check_unchanged(self):
        from trajectory_agent import player

        if self.path.is_symlink() or player._fingerprint(self.path) != self.fingerprint:
            raise ValueError('Archive changed; refresh the archive list')

    def metadata(self):
        return dict(
            id=self.id,
            name=self.name,
            bytes=self.bytes,
            shape=list(self.shape),
            dtype='float32' if self.dtype == '<f4' else 'float64',
            packet_count=1,
            scope=self.scope,
        )

    def extras(self, rows):
        """Labels of the kept rows and mesh edges among them, or ``None`` for each."""
        import numpy as np

        labels = self.record.labels
        if labels is not None:
            labels = np.asarray(labels)
            if (
                labels.shape == (self.shape[0],)
                and labels.dtype.kind in 'iu'
                and np.abs(labels.astype(np.int64)).max(initial=0) < 1 << 31
            ):
                labels = np.ascontiguousarray(labels[rows], dtype='<i4')
            else:
                labels = None
        edges = None
        faces = self.record.triangles
        if faces is not None and len(faces):
            where = np.full(self.shape[0], -1, np.int64)
            where[rows] = np.arange(len(rows))
            corners = where[np.asarray(faces, dtype=np.int64)]
            pairs = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
            pairs = np.sort(pairs[(pairs >= 0).all(axis=1) & (pairs[:, 0] != pairs[:, 1])], axis=1)
            pairs = np.unique(pairs, axis=0)[:MAX_EDGES]
            edges = np.ascontiguousarray(pairs, dtype='<u4')
        return labels, edges


def open_archive(path, *, max_packets=None, **options):
    """The index of a native stream, or any other archive decoded by the registry."""
    from trajectory_agent import player

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Archive must be a regular file, not a symlink')
    with path.open('rb') as handle:
        start = handle.read(max(len(player.ARCHIVE_MAGIC), len(LFS_POINTER)))
    if start.startswith(LFS_POINTER):
        raise ValueError('This file is a Git LFS pointer, not the archive; run git lfs pull')
    native = start.startswith(player.ARCHIVE_MAGIC)
    if native:
        if max_packets is not None:
            options['max_packets'] = max_packets
        return player.ArchiveIndex(path, **options)
    return FieldArchive(path, **options)
