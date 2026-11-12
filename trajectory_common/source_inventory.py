"""Bounded, recursive implementation identities without numerical imports.

Inventories include Python modules added below a package after a refactor. They
exclude ``__pycache__`` and may explicitly include non-code assets or individual
study modules. Limits apply before hashing; callers retain the returned names
and hashes in each new measurement rather than rewriting historical guards.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import sys

PRODUCT_PACKAGES = ('trajectory_common', 'trajectory_codec', 'trajectory_agent')


@dataclass(frozen=True)
class SourceInventoryLimits:
    max_files: int = 512
    max_entries: int = 8192
    max_depth: int = 16
    max_file_bytes: int = 2 << 20
    max_total_bytes: int = 16 << 20

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(name + ' must be a positive integer')


DEFAULT_SOURCE_LIMITS = SourceInventoryLimits()


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or '\0' in value:
        raise ValueError('Source names must be literal relative POSIX paths')
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(p in ('.', '..') for p in path.parts):
        raise ValueError('Source names must stay inside the implementation root')
    return path


def source_paths(
    root, *, packages=PRODUCT_PACKAGES, files=(), asset_directories=(), limits=DEFAULT_SOURCE_LIMITS
):
    """Return sorted relative-name/path pairs after bounded extent admission.

    Packages contribute recursive ``*.py`` modules. Asset directories contribute
    every regular file. Missing sources, links, special files and unexpected I/O
    errors fail closed; disappearing scratch is only tolerated by disk monitors.
    """
    if not isinstance(limits, SourceInventoryLimits):
        raise TypeError('Expected SourceInventoryLimits')
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Implementation root cannot be a symlink')
    root = root.resolve(strict=True)
    selected, entries, total, requests = {}, 0, 0, 0

    def locate(name):
        relative = _relative(name)
        path = root
        for part in relative.parts:
            path /= part
            if path.is_symlink():
                raise ValueError('Source inventory cannot contain symlinks: ' + name)
        return path

    def add(path):
        nonlocal total
        name = path.relative_to(root).as_posix()
        if name in selected:
            return
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Source inventory requires regular files: ' + name)
        if len(selected) >= limits.max_files:
            raise MemoryError('Source file inventory exceeds cap')
        if info.st_size > limits.max_file_bytes or total + info.st_size > limits.max_total_bytes:
            raise MemoryError('Source inventory byte extent exceeds cap')
        selected[name] = path
        total += info.st_size

    def walk_error(error):
        raise error

    for names, python_only in ((packages, True), (asset_directories, False)):
        for name in names:
            requests += 1
            if requests > limits.max_entries:
                raise MemoryError('Source inventory request count exceeds cap')
            directory = locate(name)
            if not directory.is_dir():
                raise ValueError('Source package/asset directory is missing: ' + name)
            for folder, directories, filenames in os.walk(
                directory, topdown=True, followlinks=False, onerror=walk_error
            ):
                if len(Path(folder).relative_to(directory).parts) > limits.max_depth:
                    raise MemoryError('Source directory depth exceeds cap')
                entries += len(directories) + len(filenames)
                if entries > limits.max_entries:
                    raise MemoryError('Source directory inventory exceeds cap')
                for child in directories + filenames:
                    if (Path(folder) / child).is_symlink():
                        raise ValueError('Source inventory cannot contain symlinks: ' + child)
                directories[:] = sorted(d for d in directories if d != '__pycache__')
                for child in sorted(filenames):
                    if not python_only or child.endswith('.py'):
                        add(Path(folder) / child)
    for name in files:
        requests += 1
        if requests > limits.max_entries:
            raise MemoryError('Source inventory request count exceeds cap')
        add(locate(name))
    return dict(sorted(selected.items()))


def source_fingerprints(root, **options):
    """Hash an admitted inventory with bounded reads and stable relative names."""
    result, total = {}, 0
    limits = options.get('limits', DEFAULT_SOURCE_LIMITS)
    for name, path in source_paths(root, **options).items():
        before = path.stat()
        digest, size = hashlib.sha256(), 0
        with path.open('rb') as handle:
            while True:
                block = handle.read(min(1 << 20, limits.max_file_bytes - size + 1))
                if not block:
                    break
                size += len(block)
                total += len(block)
                if size > limits.max_file_bytes or total > limits.max_total_bytes:
                    raise MemoryError('Source bytes changed beyond inventory cap')
                digest.update(block)
        result[name] = digest.hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise ValueError('Source changed while fingerprinting: ' + name)
    return result


def verify_source_snapshot(original, frozen, expected, **options):
    """Check both exact module membership and bytes against the frozen identity."""
    if source_fingerprints(original, **options) != expected:
        raise ValueError('Original runtime source inventory changed')
    if source_fingerprints(frozen, **options) != expected:
        raise ValueError('Frozen runtime source inventory changed')


def imported_source_receipt(root, expected, *, prefixes=PRODUCT_PACKAGES, modules=()):
    """Record already-imported implementation modules; never import a backend.

    Prefixes/module names are trusted caller policy, not archive-selected imports.
    Every selected module must resolve inside the frozen root and match its pin.
    """
    root = Path(root).resolve(strict=True)
    found = {}
    for name, module in list(sys.modules.items()):
        if name not in modules and not any(name == p or name.startswith(p + '.') for p in prefixes):
            continue
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Runtime escaped frozen snapshot: ' + name)
        relative = path.relative_to(root).as_posix()
        # Bounded hashing also verifies membership; do not load unlisted modules.
        if relative not in expected or path.stat().st_size > DEFAULT_SOURCE_LIMITS.max_file_bytes:
            raise ValueError('Imported source identity differs: ' + name)
        with path.open('rb') as handle:
            data = handle.read(DEFAULT_SOURCE_LIMITS.max_file_bytes + 1)
        if len(data) > DEFAULT_SOURCE_LIMITS.max_file_bytes:
            raise MemoryError('Imported source extent exceeds cap')
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected[relative]:
            raise ValueError('Imported source identity differs: ' + name)
        found[name] = relative
    return found
