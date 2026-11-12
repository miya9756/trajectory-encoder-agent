"""Strict package framing for exact legacy RGB-grid recompression.

The original renderer consumes a retained legacy package. A mixed package uses
this standalone decoder. Both preserve every stored GOP-local code and asset.
"""

from __future__ import annotations
import hashlib
import math
from pathlib import Path, PurePosixPath
import shutil
import time

from decode_selector import json_bytes, load_json, metadata_hash, relative_path, sha
from unified_io import (
    decode_gop,
    dequantize_rgb,
    fresh_output,
    inspect_source,
    load_canonical_xyz,
    load_metas,
    read_code_array,
    verify_source,
)

MANIFEST = 'unified_integer_manifest.json'
KIND = 'unified-integer-package-v1'
MAX_PACKET = 64 << 20
WORK = 256 << 20


def packet_identity(path, count, digest):
    if type(count) is not int or not 0 < count <= MAX_PACKET:
        raise ValueError('Packet size outside bounded interface')
    if path.stat().st_size != count or sha(path) != digest:
        raise ValueError('Packet bytes changed')


def make_manifest(inventory, cache, winners, ffmpeg_sha256):
    lookup = {g['gop_id']: g for g in cache['gops']}
    records = []
    for spec, winner in zip(inventory['gops'], winners):
        gid = spec['gop_id']
        if winner['gop_id'] != gid or winner['status'] != 'pass':
            raise ValueError('A complete audited winner is required for each GOP')
        keep = winner['method'] == 'keep-original'
        route = 'keep-original' if keep else winner['method'].split(':', 1)[0]
        file = spec['means_mkv'] if keep else f'code_packets/gop_{gid:03d}.bin'
        records.append(
            dict(
                gop_id=gid,
                rows=spec['rows'],
                frames=spec['frames'],
                codes_shape=spec['codes_shape'],
                video_shape=spec['video_shape'],
                frame_indices=spec['frame_indices'],
                meta_files=spec['meta_files'],
                metadata_sha256=metadata_hash(inventory['source_root'], spec['meta_files']),
                canonical_npz=spec['canonical_npz'],
                code_payload_sha256=lookup[gid]['code_payload_sha256'],
                route=route,
                method=winner['method'],
                file=file,
                bytes=winner['complete_bytes'],
                sha256=winner['payload_sha256'],
            )
        )
    if len(records) != len(inventory['gops']) or len(winners) != len(records):
        raise ValueError('Incomplete package coverage')
    needs_video = any(
        g['route'] == 'keep-original'
        or g['method'] in ('grid:hevc-lossless', 'grid:hevc-rgb-lossless')
        for g in records
    )
    return validate_manifest(
        dict(
            schema=1,
            kind=KIND,
            fidelity='exact-decoded-rgb8',
            code_dtype='|u1',
            row_identity='Original GOP-local stored rows; no cross-GOP identity inference',
            clock=inventory['clock'],
            canonical_npz_sha256=sha(Path(inventory['source_root']) / records[0]['canonical_npz']),
            ffmpeg_sha256=ffmpeg_sha256 if needs_video else None,
            gops=records,
        )
    )


def validate_manifest(value):
    if (
        not isinstance(value, dict)
        or value.get('schema') != 1
        or type(value.get('schema')) is not int
        or value.get('kind') != KIND
        or value.get('fidelity') != 'exact-decoded-rgb8'
        or value.get('code_dtype') != '|u1'
        or not isinstance(value.get('gops'), list)
        or not 1 <= len(value['gops']) <= 64
    ):
        raise ValueError('Unsupported exact integer package')

    def digest(v):
        return isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v)

    def literal(v):
        if not isinstance(v, str) or not 0 < len(v) <= 1024 or '\\' in v or '\0' in v:
            return False
        p = PurePosixPath(v)
        return (
            not p.is_absolute() and p.as_posix() == v and all(x not in ('.', '..') for x in p.parts)
        )

    if not digest(value.get('canonical_npz_sha256')):
        raise ValueError('Canonical NPZ requires a bounded SHA256 identity')
    from trajectory_codec.video.unified_grid import METHODS as GRID_METHODS
    from trajectory_codec.video.unified_normalized import METHODS as NORMAL_METHODS

    paths = set()
    for expected, g in enumerate(value['gops']):
        n, t = g['rows'], g['frames']
        if (
            type(g['gop_id']) is not int
            or g['gop_id'] != expected
            or type(n) is not int
            or not 1 <= n <= 512**2
            or math.isqrt(n) ** 2 != n
            or type(t) is not int
            or not 1 <= t <= 64
            or n * t * 3 > 16 << 20
            or g['codes_shape'] != [n, t, 3]
            or g['video_shape'] != [math.isqrt(n), math.isqrt(n), 3]
            or len(g['frame_indices']) != t
            or len(g['meta_files']) != t
            or any(type(x) is not int for x in g['frame_indices'])
            or any(b <= a for a, b in zip(g['frame_indices'], g['frame_indices'][1:]))
            or g['route'] not in ('keep-original', 'grid', 'normalized')
            or g['file'] in paths
            or type(g['bytes']) is not int
            or not 0 < g['bytes'] <= MAX_PACKET
            or not literal(g['file'])
            or not literal(g['canonical_npz'])
            or any(not literal(p) for p in g['meta_files'])
            or any(
                not digest(g.get(k)) for k in ('sha256', 'metadata_sha256', 'code_payload_sha256')
            )
        ):
            raise ValueError('Invalid package GOP shape, clock, route or coverage')
        if g['route'] == 'keep-original':
            if g['method'] != 'keep-original':
                raise ValueError('Legacy route mismatch')
        else:
            methods = GRID_METHODS if g['route'] == 'grid' else NORMAL_METHODS
            if g['method'] not in tuple(g['route'] + ':' + x for x in methods):
                raise ValueError('Packet family mismatch')
        paths.add(g['file'])
    needs_video = any(
        g['route'] == 'keep-original'
        or g['method'] in ('grid:hevc-lossless', 'grid:hevc-rgb-lossless')
        for g in value['gops']
    )
    if (needs_video and not digest(value.get('ffmpeg_sha256'))) or (
        not needs_video and value.get('ffmpeg_sha256') is not None
    ):
        raise ValueError('Package decoder dependency identity differs from its routes')
    return value


def decode_record(bundle, g, *, ffmpeg=None, ffprobe=None, scratch, wall_seconds=180):
    """Decode a registered member without consulting original source/cache paths."""
    bundle = Path(bundle).resolve()
    path = relative_path(bundle, g['file'])
    packet_identity(path, g['bytes'], g['sha256'])
    if metadata_hash(bundle, g['meta_files']) != g['metadata_sha256']:
        raise ValueError('XYZ normalization metadata changed')
    if g['route'] == 'keep-original':
        spec = dict(g, means_mkv=g['file'], source_mkv_sha256=g['sha256'])
        decode_gop(
            spec,
            bundle,
            scratch,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            max_work_bytes=WORK,
            wall_seconds=wall_seconds,
        )
        codes = read_code_array(Path(scratch) / 'code.npy')
    elif g['route'] == 'grid':
        from trajectory_codec.video.unified_grid import decode

        codes = decode(
            path.read_bytes(),
            ffmpeg=ffmpeg,
            max_work_bytes=WORK,
            wall_seconds=min(120.0, wall_seconds),
        )
    elif g['route'] == 'normalized':
        from trajectory_codec.video.unified_normalized import decode

        codes = decode(
            path.read_bytes(),
            load_metas(bundle, g['meta_files'], g['rows']),
            max_work_bytes=WORK,
            wall_seconds=min(120.0, wall_seconds),
        )
    else:
        raise ValueError('Unregistered package route')
    import numpy as np

    if (
        codes.dtype != np.uint8
        or codes.shape != tuple(g['codes_shape'])
        or hashlib.sha256(codes.tobytes()).hexdigest() != g['code_payload_sha256']
    ):
        raise ValueError('Restored GOP codes differ from accepted source identity')
    return codes


def copy_files(source, target, records):
    for row in records:
        path = relative_path(source, row['relative_path'])
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Original asset changed before copying')
        dest = target / row['relative_path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open('rb') as src, dest.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        if sha(dest) != row['sha256']:
            raise ValueError('Copied asset checksum differs')


def publish(source, output, inventory, cache, winners, ffmpeg_sha256):
    """Compare complete bytes, charging framing, before any new-format publication."""
    source, output = Path(source), Path(output)
    if source.resolve() != Path(inventory['source_root']).resolve():
        raise ValueError('Inventory belongs to a different original source')
    verify_source(inventory)
    if any(
        r['relative_path'] == MANIFEST or r['relative_path'].split('/')[0] == 'code_packets'
        for r in inventory['files']
    ):
        raise ValueError('Original package conflicts with the new format namespace')
    manifest = make_manifest(inventory, cache, winners, ffmpeg_sha256)
    raw = json_bytes(manifest)
    proposed = inventory['unchanged_bytes'] + sum(w['complete_bytes'] for w in winners) + len(raw)
    output = fresh_output(source, output)
    output.mkdir(parents=True)
    fallback = proposed >= inventory['total_bytes']
    if fallback:
        copy_files(source, output, inventory['files'])
        expected = inventory['total_bytes']
    else:
        means = {g['means_mkv'] for g in inventory['gops']}
        copy_files(
            source, output, [r for r in inventory['files'] if r['relative_path'] not in means]
        )
        for g, w in zip(manifest['gops'], winners):
            src = Path(w['payload_path'])
            packet_identity(src, g['bytes'], g['sha256'])
            dest = output / g['file']
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src.open('rb') as f, dest.open('xb') as h:
                shutil.copyfileobj(f, h, 1 << 20)
        with (output / MANIFEST).open('xb') as f:
            f.write(raw)
        expected = proposed
    actual = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if actual != expected:
        raise ValueError('Complete published byte accounting differs')
    return dict(
        format='legacy-original-copy' if fallback else KIND,
        keep_original=fallback,
        complete_bytes=actual,
        proposed_mixed_complete_bytes=proposed,
        proposed_manifest_bytes=len(raw),
        saved_bytes=inventory['total_bytes'] - actual,
        saving_fraction=1 - actual / inventory['total_bytes'],
        bundle=str(output),
    )


def decode_package(
    bundle,
    output,
    *,
    ffmpeg=None,
    ffprobe=None,
    wall_seconds=600,
    dynamic_positions=False,
    disk_bytes=1 << 30,
):
    """Source-free selected-package decode, including the unchanged legacy route."""
    import numpy as np
    import tempfile

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 3600
        or type(disk_bytes) is not int
        or not 1 << 20 <= disk_bytes <= 2 << 30
    ):
        raise ValueError('Finite bounded decode wall/disk limits required')
    bundle = Path(bundle).resolve(strict=True)
    output = fresh_output(bundle, output)
    started = time.monotonic()
    if (bundle / MANIFEST).exists():
        m = validate_manifest(load_json(bundle / MANIFEST))
        if m.get('ffmpeg_sha256') is not None and (
            ffmpeg is None or sha(Path(ffmpeg)) != m['ffmpeg_sha256']
        ):
            raise ValueError('Provide the explicitly trusted matching FFmpeg binary')
        records, legacy = m['gops'], False
        canonical_digest = m['canonical_npz_sha256']
    else:
        inv = inspect_source(bundle)
        records = []
        for g in inv['gops']:
            p = relative_path(bundle, g['means_mkv'])
            records.append(
                dict(
                    g,
                    route='keep-original',
                    method='keep-original',
                    file=g['means_mkv'],
                    bytes=p.stat().st_size,
                    sha256=sha(p),
                    metadata_sha256=metadata_hash(bundle, g['meta_files']),
                )
            )
        legacy = True
        canonical_digest = sha(bundle / records[0]['canonical_npz'])
    required = sum(
        g['rows'] * g['frames'] * (15 + (12 if dynamic_positions else 0)) + 4096 for g in records
    )
    if required + (32 << 20) > disk_bytes:
        raise MemoryError('Decoded output exceeds declared disk cap')
    output.mkdir(parents=True)
    rows = []
    for g in records:
        left = wall_seconds - (time.monotonic() - started)
        if left <= 0:
            raise TimeoutError('Whole-package decode deadline')
        folder = output / f'gop_{g["gop_id"]:03d}'
        folder.mkdir()
        with tempfile.TemporaryDirectory(prefix='package-decode-', dir=output) as temp:
            if legacy:
                decode_gop(
                    g,
                    bundle,
                    Path(temp) / 'legacy',
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    max_work_bytes=WORK,
                    wall_seconds=min(180.0, left),
                )
                codes = read_code_array(Path(temp) / 'legacy/code.npy')
            else:
                codes = decode_record(
                    bundle,
                    g,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    scratch=Path(temp) / 'legacy',
                    wall_seconds=min(180.0, left),
                )
        metas = load_metas(bundle, g['meta_files'], g['rows'])
        offsets = dequantize_rgb(codes, metas)
        np.save(folder / 'code.npy', codes, allow_pickle=False)
        np.save(
            folder / 'times.npy', np.asarray(g['frame_indices'], np.float64), allow_pickle=False
        )
        np.save(folder / 'physicaloffset.npy', offsets, allow_pickle=False)
        if dynamic_positions:
            canonical = relative_path(bundle, g['canonical_npz'])
            if sha(canonical) != canonical_digest:
                raise ValueError('Canonical Gaussian data changed')
            xyz = load_canonical_xyz(canonical, g['gop_id'], g['rows'])
            np.save(
                folder / 'dynamicpositions.npy',
                (xyz[:, None, :] + offsets).astype(np.float32),
                allow_pickle=False,
            )
        rows.append(
            dict(
                gop_id=g['gop_id'],
                shape=list(codes.shape),
                code_payload_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
            )
        )
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > disk_bytes:
            raise MemoryError('Decoded outputs exceed disk cap')
        del codes, offsets
    if time.monotonic() - started >= wall_seconds:
        raise TimeoutError('Final decode action deadline')
    result = dict(
        schema=1,
        status='complete',
        source_free=True,
        legacy=legacy,
        seconds=time.monotonic() - started,
        gops=rows,
    )
    receipt = json_bytes(result)
    if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) + len(receipt) > disk_bytes:
        raise MemoryError('Final decode receipt exceeds disk cap')
    if time.monotonic() - started >= wall_seconds:
        raise TimeoutError('Final decode receipt deadline')
    with (output / 'decode-summary.json').open('xb') as f:
        f.write(receipt)
    return result
