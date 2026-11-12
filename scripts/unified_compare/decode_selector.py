#!/usr/bin/env python3
"""Source-free decoder for bounded, exact decoded-RGB trajectory bundles.

The selector approximates integer samples by less than half a code unit.
Nearest-integer restoration is then exact. Original XYZ metadata and the
canonical Gaussian NPZ are copied into the bundle; input MKVs and decode caches
are never consulted here. Encoder and renderer software are shared dependencies.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import resource
import struct
import sys
import time

MANIFEST = 'selector_manifest.json'
KIND = 'unified-rgb-selector-bundle-v1'
EPSILON = 0.49
CONTROL_MAGIC = b'URGBZ01\0'
U32 = struct.Struct('<I')
MAX_JSON = 16 << 20
MAX_SHARD = 64 << 20


def project_path(value=None):
    """An installed package works directly; checkout users may name its root."""
    root = Path(value).resolve() if value else Path(__file__).resolve().parents[2]
    if (root / 'trajectory_common').is_dir():
        sys.path.insert(0, str(root))
        existing = os.environ.get('PYTHONPATH', '')
        os.environ['PYTHONPATH'] = str(root) + (os.pathsep + existing if existing else '')
    return root


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def json_bytes(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    if len(raw) > MAX_JSON:
        raise MemoryError('Metadata exceeds16MiB')
    return raw


def load_json(path):
    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_JSON:
        raise ValueError('Invalid bounded metadata extent')
    return json.loads(path.read_bytes())


def relative_path(root, value):
    """Reject traversal, links and archive-selected external data paths."""
    if not isinstance(value, str) or not 0 < len(value) <= 1024 or '\\' in value or '\0' in value:
        raise ValueError('Expected a bounded POSIX bundle-relative path')
    p = PurePosixPath(value)
    if (
        p.is_absolute()
        or not p.parts
        or p.as_posix() != value
        or any(part in ('', '.', '..') for part in p.parts)
    ):
        raise ValueError('Unsafe bundle-relative path')
    root = Path(root).resolve()
    target = root.joinpath(*p.parts)
    for component in [root.joinpath(*p.parts[:i]) for i in range(1, len(p.parts) + 1)]:
        if component.is_symlink():
            raise ValueError('Bundle paths cannot traverse symlinks')
    if not target.resolve().is_relative_to(root):
        raise ValueError('Bundle path escaped its root')
    return target


def fresh_output(output, source):
    output = Path(output).resolve()
    source = Path(source).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Decoded output must be separate from the immutable input bundle')
    output.mkdir(parents=True, exist_ok=False)
    return output


def restore_codes(record, first, count, times):
    """Validate observed identity/clock and restore uint8 without clipping."""
    import numpy as np

    x = record.positions
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.shape != (count, len(times), 3)
        or not np.isfinite(x).all()
        or record.times.dtype != np.float64
        or record.times.shape != times.shape
        or record.times.tobytes() != times.tobytes()
        or record.valid.dtype != np.bool_
        or record.valid.shape != x.shape[:2]
        or not record.valid.all()
        or record.track_ids.dtype != np.dtype('<u4')
        or not np.array_equal(record.track_ids, np.arange(first, first + count, dtype='<u4'))
        or record.organ_labels is not None
        or getattr(record, 'triangles', None) is not None
    ):
        raise ValueError(
            'Decoded shard changed dtype, shape, clock, visibility or original GOP row IDs'
        )
    rounded = np.rint(x.astype(np.float64))
    if not np.isfinite(rounded).all() or np.any(rounded < 0) or np.any(rounded > 255):
        raise ValueError('Rounded RGB values exceed uint8; clipping is forbidden')
    error = np.hypot.reduce(x.astype(np.float64) - rounded, axis=2)
    maximum = float(error.max(initial=0.0))
    if maximum > EPSILON:
        raise ValueError('Decoded float-to-integer distance exceeds the strict0.49 vector bound')
    codes = rounded.astype(np.uint8)
    return codes, dict(
        max_float_code_error=maximum,
        rms_float_code_error=float(np.sqrt(np.square(error).mean())) if error.size else 0.0,
        code_units=True,
        nearest_integer_restore=True,
        clipping=False,
    )


def encode_control(codes, mode):
    """Cheap uint8 lossless controls; these are not selector results."""
    import numpy as np
    import zstandard as zstd

    if (
        not isinstance(codes, np.ndarray)
        or codes.dtype != np.uint8
        or codes.ndim != 3
        or codes.shape[2] != 3
        or any(n <= 0 for n in codes.shape)
        or codes.shape[0] > 8192
        or codes.shape[1] > 4096
        or codes.shape[0] * codes.shape[1] > 1048576
    ):
        raise ValueError('Controls accept C-order uint8 RGB trajectories')
    if mode not in ('raw-zstd', 'delta-zstd'):
        raise ValueError('Unknown RGB control')
    transformed = np.ascontiguousarray(codes).copy()
    if mode == 'delta-zstd':
        transformed[:, 1:] = (
            (codes[:, 1:].astype(np.int16) - codes[:, :-1].astype(np.int16)) & 255
        ).astype(np.uint8)
    raw = transformed.tobytes()
    header = json_bytes(
        dict(
            schema=1,
            mode=mode,
            shape=list(codes.shape),
            dtype='|u1',
            code_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
        )
    )
    compressed = zstd.ZstdCompressor(
        level=9, threads=0, write_content_size=True, write_checksum=True
    ).compress(raw)
    blob = CONTROL_MAGIC + U32.pack(len(header)) + header + compressed
    if len(blob) > MAX_SHARD:
        raise MemoryError('Control shard exceeds64MiB')
    return blob


def decode_control(blob, shape, mode, *, max_work_bytes=256 << 20):
    import numpy as np
    import zstandard as zstd

    if (
        not isinstance(blob, bytes)
        or not len(CONTROL_MAGIC) + 4 < len(blob) <= MAX_SHARD
        or not blob.startswith(CONTROL_MAGIC)
    ):
        raise ValueError('Invalid RGB control magic or extent')
    size = U32.unpack_from(blob, len(CONTROL_MAGIC))[0]
    start = len(CONTROL_MAGIC) + 4
    if not 0 < size <= 65536 or start + size >= len(blob):
        raise ValueError('Invalid RGB control header extent')
    header = json.loads(blob[start : start + size])
    if (
        header.get('schema') != 1
        or header.get('mode') != mode
        or header.get('shape') != list(shape)
        or header.get('dtype') != '|u1'
    ):
        raise ValueError('RGB control identity differs from shard index')
    expected = math.prod(shape)
    if expected <= 0 or expected * 12 + len(blob) * 4 + (8 << 20) > max_work_bytes:
        raise MemoryError('RGB control exceeds declared workspace')
    frame = blob[start + size :]
    params = zstd.get_frame_parameters(frame)
    if params.content_size != expected or params.window_size > max_work_bytes:
        raise ValueError('RGB control Zstd extent differs')
    raw = zstd.ZstdDecompressor().decompress(
        frame, max_output_size=expected, allow_extra_data=False
    )
    if len(raw) != expected:
        raise ValueError('RGB control decompressed length differs')
    codes = np.frombuffer(raw, np.uint8).reshape(shape).copy()
    if mode == 'delta-zstd':
        codes = (np.cumsum(codes, axis=1, dtype=np.uint32) & 255).astype(np.uint8)
    elif mode != 'raw-zstd':
        raise ValueError('Unknown RGB control')
    if hashlib.sha256(codes.tobytes()).hexdigest() != header['code_sha256']:
        raise ValueError('RGB control exact-code checksum differs')
    return codes


def metadata_hash(root, names):
    value = hashlib.sha256()
    for name in names:
        path = relative_path(root, name)
        if not 0 < path.stat().st_size <= 4096:
            raise ValueError('XYZ metadata exceeds its bounded4KiB scope')
        raw = path.read_bytes()
        value.update(name.encode() + b'\0')
        value.update(struct.pack('<Q', len(raw)))
        value.update(raw)
    return value.hexdigest()


def validate_manifest(manifest):
    if (
        type(manifest.get('schema')) is not int
        or manifest.get('schema') != 1
        or manifest.get('kind') != KIND
        or manifest.get('engine') not in ('selector', 'raw-zstd', 'delta-zstd')
        or manifest.get('rounding') != 'nearest-integer-no-clipping'
        or manifest.get('code_dtype') != '|u1'
        or manifest.get('float_epsilon') != EPSILON
        or not isinstance(manifest.get('gops'), list)
        or not 1 <= len(manifest['gops']) <= 1024
    ):
        raise ValueError('Unsupported exact-RGB bundle policy')
    seen = set()
    paths = set()
    for gop in manifest['gops']:
        gid = gop['gop_id']
        rows = gop['rows']
        frames = gop['frames']
        if (
            type(gid) is not int
            or gid < 0
            or gid in seen
            or type(rows) is not int
            or not 1 <= rows <= 1 << 24
            or type(frames) is not int
            or not 1 <= frames <= 4096
        ):
            raise ValueError('Invalid or duplicate GOP shape/identity')
        seen.add(gid)
        if len(gop['frame_indices']) != frames or len(gop['meta_files']) != frames:
            raise ValueError('GOP clock/metadata count differs')
        first = 0
        for shard in gop['shards']:
            if (
                type(shard['first']) is not int
                or shard['first'] != first
                or type(shard['count']) is not int
                or not 1 <= shard['count'] <= 8192
                or shard['count'] * frames > 1048576
                or type(shard['bytes']) is not int
                or not 0 < shard['bytes'] <= MAX_SHARD
                or shard['file'] in paths
            ):
                raise ValueError('Shard index has gaps, duplicates or invalid sizes')
            paths.add(shard['file'])
            first += shard['count']
        if first != rows:
            raise ValueError('GOP shard index is incomplete')
    return manifest


def decode_bundle(
    bundle,
    output,
    *,
    decoder_binaries=None,
    max_work_bytes=256 << 20,
    wall_seconds=3600,
    disk_bytes=2 << 30,
    dynamic_positions=False,
):
    import numpy as np
    from unified_io import load_metas, dequantize_rgb, load_canonical_xyz
    from trajectory_agent.archive import decode_archive

    bundle = Path(bundle).resolve()
    manifest = validate_manifest(load_json(bundle / MANIFEST))
    started = time.monotonic()
    output = fresh_output(output, bundle)
    binaries = decoder_binaries or {}
    for family, expected in manifest.get('decoder_binaries', {}).items():
        if family not in binaries or sha(binaries[family]) != expected:
            raise ValueError(
                'Provide the explicitly trusted matching ' + family + ' decoder binary'
            )
    minimum = sum(
        g['rows'] * g['frames'] * (3 + 12 + (12 if dynamic_positions else 0))
        + 8 * g['frames']
        + 4096
        for g in manifest['gops']
    ) + (16 << 20)
    if minimum > disk_bytes:
        raise MemoryError('Decoded output exceeds declared disk cap')
    summary = []
    for gop in manifest['gops']:
        if time.monotonic() - started >= wall_seconds:
            raise TimeoutError('Source-free decode study deadline')
        shape = (gop['rows'], gop['frames'], 3)
        if math.prod(shape) * 32 + (16 << 20) > max_work_bytes:
            raise MemoryError('One GOP reconstruction exceeds workspace')
        folder = output / ('gop_' + str(gop['gop_id']).zfill(3))
        folder.mkdir()
        times = np.array(gop['frame_indices'], dtype=np.float64)
        if not np.isfinite(times).all() or not np.all(times[1:] > times[:-1]):
            raise ValueError('Invalid original frame clock')
        if metadata_hash(bundle, gop['meta_files']) != gop['metadata_sha256']:
            raise ValueError('Copied XYZ metadata changed')
        codes = np.empty(shape, dtype=np.uint8)
        for shard in gop['shards']:
            path = relative_path(bundle, shard['file'])
            if path.stat().st_size != shard['bytes'] or sha(path) != shard['sha256']:
                raise ValueError('Stored shard identity differs')
            blob = path.read_bytes()
            first = shard['first']
            count = shard['count']
            if manifest['engine'] == 'selector':
                record = decode_archive(
                    blob,
                    decoder_binaries=binaries,
                    max_work_bytes=max_work_bytes,
                    wall_seconds=min(
                        120.0, max(0.001, wall_seconds - (time.monotonic() - started))
                    ),
                )
                rebuilt, _ = restore_codes(record, first, count, times)
            else:
                rebuilt = decode_control(
                    blob,
                    (count, gop['frames'], 3),
                    manifest['engine'],
                    max_work_bytes=max_work_bytes,
                )
            codes[first : first + count] = rebuilt
        digest = hashlib.sha256(codes.tobytes()).hexdigest()
        if digest != gop['code_payload_sha256']:
            raise ValueError(
                'Source-free restored RGB differs from the accepted source-code digest'
            )
        metas = load_metas(bundle, gop['meta_files'], gop['rows'])
        offsets = dequantize_rgb(codes, metas)
        np.save(folder / 'code.npy', codes, allow_pickle=False)
        np.save(folder / 'times.npy', times, allow_pickle=False)
        np.save(folder / 'physicaloffset.npy', offsets, allow_pickle=False)
        if dynamic_positions:
            canonical = relative_path(bundle, gop['canonical_npz'])
            if sha(canonical) != manifest['canonical_npz_sha256']:
                raise ValueError('Copied canonical Gaussian NPZ changed')
            xyz = load_canonical_xyz(canonical, gop['gop_id'], gop['rows'])
            np.save(
                folder / 'dynamicpositions.npy',
                (xyz[:, None, :] + offsets).astype(np.float32),
                allow_pickle=False,
            )
        summary.append(
            dict(
                gop_id=gop['gop_id'],
                shape=list(shape),
                code_payload_sha256=digest,
                exact_restored_codes=True,
                source_files_opened=False,
            )
        )
        if time.monotonic() - started >= wall_seconds:
            raise TimeoutError('Source-free decode whole-action deadline')
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > disk_bytes:
            raise MemoryError('Source-free decoded output exceeded its disk cap')
    if time.monotonic() - started >= wall_seconds:
        raise TimeoutError('Source-free decode final deadline')
    result = dict(
        schema=1,
        status='complete',
        source_free=True,
        additional_code_error=0,
        gops=summary,
        seconds=time.monotonic() - started,
        manifest_sha256=sha(bundle / MANIFEST),
    )
    (output / 'decode-summary.json').write_bytes(json_bytes(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--mdz', type=Path)
    parser.add_argument('--hrtc', type=Path)
    parser.add_argument('--dynamic-positions', action='store_true')
    parser.add_argument('--memory-mib', type=int, default=2048)
    parser.add_argument('--work-mib', type=int, default=256)
    parser.add_argument('--cpu-seconds', type=int, default=3600)
    parser.add_argument('--wall-seconds', type=float, default=3600)
    parser.add_argument('--disk-mib', type=int, default=2048)
    args = parser.parse_args(argv)
    project_path(args.project_root)
    from trajectory_common.experiment_runtime import install_limits

    if (
        not 64 <= args.memory_mib <= 8192
        or not 1 <= args.work_mib <= 256
        or not 1 <= args.cpu_seconds <= 86400
        or not 0 < args.wall_seconds <= 86400
        or not 1 <= args.disk_mib <= 65536
    ):
        parser.error('Resource bounds outside supported finite limits')
    install_limits(
        True,
        limits=dict(
            worker_soft_address_space_bytes=args.memory_mib << 20,
            worker_hard_address_space_bytes=args.memory_mib << 20,
            trial_cpu_upper_bound_seconds=args.cpu_seconds,
        ),
    )
    import signal

    signal.alarm(math.ceil(args.wall_seconds))
    result = decode_bundle(
        args.bundle,
        args.output,
        decoder_binaries={
            k: str(v.resolve()) for k, v in [('mdz', args.mdz), ('hrtc', args.hrtc)] if v
        },
        max_work_bytes=args.work_mib << 20,
        wall_seconds=args.wall_seconds,
        disk_bytes=args.disk_mib << 20,
        dynamic_positions=args.dynamic_positions,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
