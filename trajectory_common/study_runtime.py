"""Neutral bounded metadata and provenance helpers for new measured studies.

Dataset plans, codec policies, record types and numerical acceptance stay with
the study. This module imports only the standard library and shared metadata
infrastructure. Immutable old snapshots keep their original implementations.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import stat
import sys

from .experiment_runtime import sha
from .source_inventory import verify_source_snapshot

THREADS = (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMBA_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'OMP_THREAD_LIMIT',
    'BLIS_NUM_THREADS',
)
MAX_JSON = 16 << 20


def load(path):
    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_JSON:
        raise MemoryError('Metadata exceeds16MiB')
    with path.open('rb') as handle:
        raw = handle.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise MemoryError('Metadata exceeds16MiB')
    return json.loads(raw)


def dump(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > MAX_JSON:
        raise MemoryError('Metadata exceeds16MiB')
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(raw)
    temporary.replace(path)


def pin(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not 0 < path.stat().st_size <= 256 << 20:
        raise ValueError('Pinned file extent exceeds256MiB')
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def verify_files(records):
    for record in records:
        path = Path(record['path'])
        if (
            not path.is_file()
            or path.stat().st_size != record['bytes']
            or sha(path) != record['sha256']
        ):
            raise ValueError('Pinned file changed: ' + str(path))


def disk_inventory(root, *, max_entries=12000, max_depth=32):
    """Count regular bytes and directory entries in one bounded walk.

    Only disappearance is ignored. Links, special files, unexpected I/O errors
    and excessive entry/depth counts fail rather than underreporting the ledger.
    """
    if any(type(v) is not int or v < 1 for v in (max_entries, max_depth)):
        raise ValueError('Disk inventory bounds must be positive integers')
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Study paths cannot contain symlinks')
    total = count = 0

    def vanished(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    for folder, directories, files in os.walk(
        root, topdown=True, followlinks=False, onerror=vanished
    ):
        if len(Path(folder).relative_to(root).parts) > max_depth:
            raise MemoryError('Study directory depth exceeds cap')
        count += len(directories) + len(files)
        if count > max_entries:
            raise MemoryError('Study file inventory exceeds cap')
        for name in directories + files:
            try:
                info = (Path(folder) / name).lstat()
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError('Study paths cannot contain symlinks')
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
                elif not stat.S_ISDIR(info.st_mode):
                    raise ValueError('Study paths require regular files or directories')
            except FileNotFoundError:
                pass
    return dict(bytes=total, entries=count)


def disk_bytes(root, *, max_entries=12000, max_depth=32):
    """Preserve the original byte-count API and identical walk/error policy."""
    return disk_inventory(root, max_entries=max_entries, max_depth=max_depth)['bytes']


def environment():
    packages = {}
    for name in ('numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl'):
        distribution = importlib.metadata.distribution(name)
        packages[name] = dict(
            version=distribution.version, metadata=pin(Path(distribution._path) / 'METADATA')
        )
    return dict(
        python=sys.version,
        executable=pin(sys.executable),
        platform=platform.platform(),
        distributions=packages,
    )


def verify_study_binding(protocol, root, *, protocol_sha256, source_options):
    """Require the *initial* digest plus unchanged manifest/source membership.

    The controller captures ``protocol_sha256`` once, after preparation. Workers
    receive that immutable expectation; it must never be recomputed to authorize
    a later phase. The study separately verifies its inputs and trusted binaries.
    """
    root = Path(root)
    if sha(root / 'protocol.json') != protocol_sha256:
        raise ValueError('Initially pinned protocol identity changed')
    for name, key in (
        ('manifest.json', 'manifest_sha256'),
        ('measured-source.zip', 'source_zip_sha256'),
    ):
        if sha(root / name) != protocol[key]:
            raise ValueError('Frozen study metadata/source snapshot changed')
    verify_source_snapshot(
        protocol['original_product'], root / 'runtime', protocol['source_sha256'], **source_options
    )
