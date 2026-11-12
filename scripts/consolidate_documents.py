#!/usr/bin/env python3
"""Retire superseded prose without changing a measured evidence byte.

The snapshot is a deterministic, bounded ZIP of original files, addressed by
their original repository paths.  Old output manifests are deliberately kept:
their hashes resolve to either the live file or this exact-byte snapshot.
This program uses the standard library only and never opens trajectory arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import stat
import tempfile
import zipfile


MAX_FILES = 4096
MAX_RETIRED_FILES = 512
MAX_FILE_BYTES = 64 << 20
MAX_TOTAL_BYTES = 256 << 20
HISTORY = 'docs/history'
ZIP_NAME = HISTORY + '/narrative-snapshot.zip'
MANIFEST_NAME = HISTORY + '/retirement-manifest.json'
KEEP_FILES = {'docs/README.md', 'docs/evidence.md'}
KEEP_FIGURES = {
    'docs/benchmarks/knot-allocation/allocation-results.pdf',
    'docs/benchmarks/knot-allocation/allocation-examples.pdf',
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(128 << 10), b''):
            result.update(block)
    return result.hexdigest()


def safe_path(root, relative):
    p = PurePosixPath(relative)
    if p.is_absolute() or '..' in p.parts or '\\' in relative or not p.parts:
        raise ValueError('Unsafe repository path: ' + relative)
    root = Path(root).resolve(strict=True)
    path = root.joinpath(*p.parts)
    if any(parent.is_symlink() for parent in [path, *path.parents] if parent != root):
        raise ValueError('Symlink in repository path: ' + relative)
    if not path.resolve().is_relative_to(root):
        raise ValueError('Repository path escapes root: ' + relative)
    return path


def retired(relative):
    p = PurePosixPath(relative)
    if relative == 'scripts/build_codec_guide.py':
        return True
    if not relative.startswith('docs/') or relative in KEEP_FILES or relative in KEEP_FIGURES:
        return False
    if any(
        part in {'cookbook', 'history', 'assets', 'figures', 'evidence', 'validation'}
        for part in p.parts
    ):
        return False
    if any(
        word in p.name.lower()
        for word in ('attribution', 'license', 'copying', 'notice', 'references')
    ):
        return False
    return p.suffix.lower() in {'.md', '.html', '.tex', '.pdf'}


def replacement(relative):
    if 'contracts' in relative:
        anchor = 'data-contract'
    elif 'encoder-selection' in relative:
        anchor = 'selection'
    elif 'archive-decoding' in relative:
        anchor = 'archive-decoding'
    elif 'mesh-sequences' in relative:
        anchor = 'mesh-sequences'
    elif 'trajectory-player' in relative or '/growfields/' in relative:
        anchor = 'playback'
    elif (
        '/research/' in relative
        or 'temporal-refinement' in relative
        or 'shared-temporal-knots' in relative
    ):
        anchor = 'temporal-allocation'
    elif 'extending-codecs' in relative:
        anchor = 'extension'
    elif '/codec-guide/' in relative or relative.endswith('/algorithm.md'):
        anchor = 'codec-families'
    elif '/development/' in relative or relative.startswith('scripts/'):
        anchor = 'reproduction'
    elif relative.endswith('/usage.md') or relative.startswith('docs/guides/'):
        anchor = 'recipes'
    else:
        anchor = 'evidence'
    return 'docs/cookbook/report.md#' + anchor


def _record(root, relative, expected=None, *, limit=MAX_FILE_BYTES):
    path = safe_path(root, relative)
    if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Missing regular file: ' + relative)
    size = path.stat().st_size
    if size > limit:
        raise ValueError('File exceeds snapshot cap: ' + relative)
    sha = digest(path)
    if expected is not None and sha != expected:
        raise ValueError('Baseline SHA-256 mismatch: ' + relative)
    return {'bytes': size, 'sha256': sha}


def plan(project_root, source_root, baseline_path):
    baseline_path = Path(baseline_path)
    if baseline_path.stat().st_size > 4 << 20:
        raise ValueError('Oversized baseline manifest')
    baseline = json.loads(baseline_path.read_text())
    files = baseline['files']
    if len(files) > MAX_FILES or not isinstance(baseline['head'], str):
        raise ValueError('Invalid/oversized baseline inventory')
    removed, preserved = {}, {}
    for relative, sha in sorted(files.items()):
        if retired(relative):
            original = _record(source_root, relative, sha)
            if _record(project_root, relative, sha) != original:
                raise ValueError('Staged retirement differs from original: ' + relative)
            removed[relative] = dict(original, member=relative, replacement=replacement(relative))
        elif relative.startswith('docs/') and relative not in KEEP_FILES:
            # Includes every raw CSV/JSON/ZIP/log/image, citation and validation
            # source, even when a historical manifest also names retired prose.
            preserved[relative] = _record(project_root, relative, sha)
    total = sum(item['bytes'] for item in removed.values())
    if not removed or len(removed) > MAX_RETIRED_FILES or total > MAX_TOTAL_BYTES:
        raise ValueError('Empty/oversized narrative snapshot')
    return dict(
        schema=1,
        source_commit=baseline['head'],
        baseline_manifest_sha256=digest(baseline_path),
        purpose='Superseded human reports and guides; exact original bytes, not regenerated measurements.',
        current_documentation='docs/cookbook/report.md',
        policy=dict(
            retired_suffixes=['.md', '.html', '.tex', '.pdf'],
            preserved='Raw records, source snapshots, CSV/JSON, images and figures, evidence/validation trees, attribution/license notices and bibliographies.',
            historical_manifests='Unchanged; retired output paths resolve by original path and SHA-256 in this snapshot.',
        ),
        limits=dict(
            one_cpu=True,
            address_space_bytes=256 << 20,
            max_files=MAX_FILES,
            max_retired_files=MAX_RETIRED_FILES,
            max_file_bytes=MAX_FILE_BYTES,
            max_snapshot_uncompressed_bytes=MAX_TOTAL_BYTES,
        ),
        retired=removed,
        preserved_document_files=preserved,
    )


def _validate_archive(project_root, manifest):
    archive_path = safe_path(project_root, ZIP_NAME)
    if _record(project_root, ZIP_NAME, limit=MAX_TOTAL_BYTES) != {
        k: manifest['archive'][k] for k in ('bytes', 'sha256')
    }:
        raise ValueError('Narrative archive identity differs')
    expected = manifest['retired']
    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        if (
            len(infos) > MAX_RETIRED_FILES
            or len(names) != len(set(names))
            or set(names) != set(expected)
        ):
            raise ValueError('Narrative archive membership differs')
        if sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
            raise ValueError('Narrative archive expansion cap exceeded')
        for info in infos:
            safe_path(project_root, info.filename)
            mode = info.external_attr >> 16
            if (
                info.is_dir()
                or info.flag_bits & 1
                or stat.S_ISLNK(mode)
                or info.file_size > MAX_FILE_BYTES
            ):
                raise ValueError('Unsafe narrative archive member')
            record = expected[info.filename]
            checksum = hashlib.sha256()
            count = 0
            with archive.open(info) as stream:
                for chunk in iter(lambda: stream.read(128 << 10), b''):
                    count += len(chunk)
                    if count > record['bytes']:
                        raise ValueError('Narrative archive member exceeds recorded size')
                    checksum.update(chunk)
            if count != record['bytes'] or checksum.hexdigest() != record['sha256']:
                raise ValueError('Narrative archive member SHA-256 differs: ' + info.filename)


def verify(project_root):
    manifest_path = safe_path(project_root, MANIFEST_NAME)
    if manifest_path.stat().st_size > 4 << 20:
        raise ValueError('Oversized retirement manifest')
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get('schema') != 1
        or not isinstance(manifest.get('retired'), dict)
        or not isinstance(manifest.get('preserved_document_files'), dict)
        or not 0 < len(manifest['retired']) <= MAX_RETIRED_FILES
        or len(manifest['retired']) + len(manifest['preserved_document_files']) > MAX_FILES
    ):
        raise ValueError('Invalid retirement manifest')
    _validate_archive(project_root, manifest)
    for relative in manifest['retired']:
        if safe_path(project_root, relative).exists():
            raise ValueError('Retired document is still live: ' + relative)
    for relative, expected in manifest['preserved_document_files'].items():
        if _record(project_root, relative) != expected:
            raise ValueError('Preserved evidence changed: ' + relative)
    return dict(
        status='pass',
        retired_files=len(manifest['retired']),
        preserved_document_files=len(manifest['preserved_document_files']),
        archived_original_bytes=sum(i['bytes'] for i in manifest['retired'].values()),
        archive_sha256=manifest['archive']['sha256'],
        retirement_manifest_sha256=digest(manifest_path),
        original_measured_files_unchanged=True,
        source_arrays_opened=False,
        encoders_or_decoders_run=False,
    )


def consolidate(project_root, source_root, baseline_path):
    project_root = Path(project_root).resolve(strict=True)
    history = project_root / HISTORY
    history.mkdir(parents=True, exist_ok=True)
    if (project_root / MANIFEST_NAME).exists() or (project_root / ZIP_NAME).exists():
        raise ValueError('History output exists; use --verify instead of overwriting')
    manifest = plan(project_root, source_root, baseline_path)
    handle, temporary = tempfile.mkstemp(prefix='.narratives-', suffix='.zip', dir=history)
    os.close(handle)
    temporary = Path(temporary)
    try:
        with zipfile.ZipFile(
            temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for relative in manifest['retired']:
                info = zipfile.ZipInfo(relative, (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                with safe_path(source_root, relative).open('rb') as source, archive.open(
                    info, 'w'
                ) as target:
                    for chunk in iter(lambda: source.read(128 << 10), b''):
                        target.write(chunk)
        temporary.rename(project_root / ZIP_NAME)
        manifest['archive'] = dict(
            path=ZIP_NAME, **_record(project_root, ZIP_NAME, limit=MAX_TOTAL_BYTES)
        )
        _validate_archive(project_root, manifest)
        # Refuse concurrent edits before deleting even though original snapshots
        # have already been independently checked against the frozen baseline.
        for relative, expected in manifest['retired'].items():
            _record(project_root, relative, expected['sha256'])
        manifest_path = project_root / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        for relative in manifest['retired']:
            safe_path(project_root, relative).unlink()
        return verify(project_root)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.apply and args.verify:
        parser.error('--apply and --verify are mutually exclusive')
    if not args.verify and (args.source_root is None or args.baseline is None):
        parser.error('--source-root and --baseline are required for plan/apply')
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(affinity)})
    if args.verify:
        result = verify(args.project_root)
    elif args.apply:
        result = consolidate(args.project_root, args.source_root, args.baseline)
    else:
        result = plan(args.project_root, args.source_root, args.baseline)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
