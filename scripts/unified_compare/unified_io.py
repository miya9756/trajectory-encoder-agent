"""Read-only legacy unified-GOP inspection and bounded RGB-code decoding.

The integer RGB samples are the primary recompression source. Physical offsets
can be recovered using the original per-frame JSONs; no physical cross-GOP row
identity or observation clock is inferred from the video container.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import sys
import tempfile
import zipfile

MAX_WORK_BYTES = 256 << 20
MAX_FILES = 4096
MAX_SOURCE_BYTES = 2 << 30
MAX_ROWS = 1_048_576
MAX_FRAMES = 4096
NPZ_NAME = 'quantized_gaussian_pruned.npz'


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def safe_relative(root, name):
    """Resolve an explicit local member without traversal or symlink components."""
    if not isinstance(name, str) or '\\' in name or '\0' in name:
        raise ValueError('Expected a literal relative POSIX path')
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(p in ('.', '..') for p in relative.parts)
    ):
        raise ValueError('Unsafe relative path')
    root = Path(root).resolve(strict=True)
    result = root
    for part in relative.parts:
        result = result / part
        if result.is_symlink():
            raise ValueError('Symlink members are not supported')
    if not result.resolve().is_relative_to(root):
        raise ValueError('Relative member escapes its root')
    return result


def fresh_output(source, output):
    """Validate first: a result cannot be inside, equal to or above its input."""
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve(strict=False)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Output and source must be disjoint, including ancestors')
    if output.exists():
        raise FileExistsError('A fresh output directory is required')
    return output


def dump_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if len(raw) > 16 << 20:
        raise MemoryError('JSON output exceeds16MiB')
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(raw)
    temporary.replace(path)


def _npy_header(stream):
    prefix = stream.read(8)
    if (
        len(prefix) != 8
        or prefix[:6] != b'\x93NUMPY'
        or prefix[6:] not in (b'\x01\x00', b'\x02\x00', b'\x03\x00')
    ):
        raise ValueError('Unsupported NPY header')
    length_bytes = 2 if prefix[6] == 1 else 4
    encoded = stream.read(length_bytes)
    if len(encoded) != length_bytes:
        raise ValueError('Truncated NPY header length')
    length = struct.unpack('<H' if length_bytes == 2 else '<I', encoded)[0]
    if not 0 < length <= 4096:
        raise ValueError('NPY header exceeds fixed metadata cap')
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError('Truncated NPY header')
    header = ast.literal_eval(raw.decode('utf8' if prefix[6] == 3 else 'latin1').strip())
    if (
        not isinstance(header, dict)
        or set(header) != {'descr', 'fortran_order', 'shape'}
        or not isinstance(header['descr'], str)
        or header['fortran_order'] is not False
        or not isinstance(header['shape'], tuple)
        or any(type(x) is not int or x < 0 for x in header['shape'])
    ):
        raise ValueError('Malformed C-order numerical NPY header')
    return header, 8 + length_bytes + length


def _npz_member(archive, name, *, scalar=False):
    member = name + '.npy'
    info = archive.getinfo(member)
    if info.file_size > 32 << 20:
        raise MemoryError('Canonical NPZ member exceeds32MiB')
    with archive.open(member) as stream:
        header, offset = _npy_header(stream)
        sizes = {'<f2': 2, '<f4': 4, '<i8': 8}
        if (
            header['descr'] in sizes
            and info.file_size - offset != math.prod(header['shape']) * sizes[header['descr']]
        ):
            raise ValueError('Canonical NPY payload extent differs from descriptor')
        if scalar:
            if (
                header != {'descr': '<i8', 'fortran_order': False, 'shape': ()}
                or info.file_size - offset != 8
            ):
                raise ValueError('Expected an exact int64 split scalar')
            return struct.unpack('<q', stream.read(8))[0]
    return header


def validate_meta(meta, rows):
    if (
        not isinstance(meta, dict)
        or set(meta) != {'shape', 'dtype', 'mins', 'maxs'}
        or meta['shape'] != [rows, 3]
        or any(type(v) is not int for v in meta['shape'])
        or meta['dtype'] != 'float32'
    ):
        raise ValueError('XYZ side metadata changed row count, channels or source dtype')
    for key in ('mins', 'maxs'):
        if (
            not isinstance(meta[key], list)
            or len(meta[key]) != 3
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in meta[key]
            )
        ):
            raise ValueError('XYZ min/max must be three finite numbers')
    if any(a > b for a, b in zip(meta['mins'], meta['maxs'])):
        raise ValueError('XYZ minimum exceeds maximum')
    return meta


def load_metas(root, relative_files, rows):
    if not isinstance(relative_files, (list, tuple)) or not 1 <= len(relative_files) <= MAX_FRAMES:
        raise ValueError('Expected a bounded list of original XYZ JSON paths')
    result = []
    for name in relative_files:
        path = safe_relative(root, name)
        if not path.is_file() or not 0 < path.stat().st_size <= 4096:
            raise ValueError('Expected a bounded original XYZ JSON member')
        result.append(validate_meta(json.loads(path.read_text()), rows))
    return result


def _file_inventory(source):
    rows = []
    total = 0
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Source symlinks are not supported')
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        if len(PurePosixPath(relative).parts) > 8:
            raise ValueError('Source nesting exceeds8 levels')
        total += path.stat().st_size
        if len(rows) >= MAX_FILES or total > MAX_SOURCE_BYTES:
            raise MemoryError('Source inventory exceeds file/byte cap')
        rows.append(dict(relative_path=relative, bytes=path.stat().st_size, sha256=sha256(path)))
    return rows, total


def inspect_source(source, *, step_size=30, overlap_frames=5):
    """Hash every source file and interpret only bounded scalar/header metadata."""
    if (
        type(step_size) is not int
        or not 2 <= step_size <= MAX_FRAMES + 1
        or type(overlap_frames) is not int
        or not 0 <= overlap_frames < step_size
    ):
        raise ValueError('Invalid explicit GOP step/overlap')
    source = Path(source).resolve(strict=True)
    if not source.is_dir():
        raise ValueError('Expected a unified source directory')
    files, total = _file_inventory(source)
    indexed = {r['relative_path']: r for r in files}
    canonical = safe_relative(source, NPZ_NAME)
    if not canonical.is_file() or canonical.stat().st_size > 64 << 20:
        raise ValueError('Expected the bounded unified canonical NPZ')
    videos = {}
    for name in indexed:
        match = re.fullmatch(r'gop_(\d+)_xyz_offsets_u\.mkv', name)
        if match:
            gid = int(match[1])
            if gid in videos or name != f'gop_{gid}_xyz_offsets_u.mkv':
                raise ValueError('Ambiguous GOP movie name')
            videos[gid] = name
        if re.fullmatch(r'gop_\d+_xyz_offsets_l\.mkv', name):
            raise ValueError('This standalone tool handles upper-only RGB8 XYZ streams')
    gids = sorted(videos)
    if not gids or len(gids) > 64 or gids != list(range(len(gids))):
        raise ValueError('XYZ GOP IDs must be contiguous from0, at most64')
    gops = []
    with zipfile.ZipFile(canonical) as archive:
        if (
            len(archive.infolist()) > 4096
            or sum(i.file_size for i in archive.infolist()) > MAX_WORK_BYTES
        ):
            raise MemoryError('Canonical NPZ inventory exceeds limits')
        canonical_gids = sorted(
            int(m.group(1))
            for name in archive.namelist()
            if (m := re.fullmatch(r'gop_(\d+)_position\.npy', name))
        )
        if canonical_gids != gids:
            raise ValueError('Canonical NPZ and XYZ movie GOP inventories differ')
        for gid in gids:
            folder = f'gop_{gid}_motion_vectors_meta/xyz_offsets'
            paths = [r for r in indexed if PurePosixPath(r).parent.as_posix() == folder]
            if any(not re.fullmatch(r'\d{3,4}\.json', PurePosixPath(r).name) for r in paths):
                raise ValueError('Unexpected XYZ side metadata filename')
            paths.sort(key=lambda n: int(PurePosixPath(n).stem))
            local = [int(PurePosixPath(n).stem) for n in paths]
            if not local or local != list(range(1, len(paths) + 1)) or len(paths) > MAX_FRAMES:
                raise ValueError('Motion frame metadata must be contiguous and skip keyframe0')
            if len(paths) != step_size - 1 and gid != gids[-1] or len(paths) > step_size - 1:
                raise ValueError('Motion frame count conflicts with explicit GOP layout')
            metas = []
            for name in paths:
                path = safe_relative(source, name)
                if path.stat().st_size > 4096:
                    raise MemoryError('One XYZ side JSON exceeds4KiB')
                metas.append(json.loads(path.read_text()))
            shape = metas[0].get('shape') if isinstance(metas[0], dict) else None
            if (
                not isinstance(shape, list)
                or len(shape) != 2
                or shape[1] != 3
                or type(shape[0]) is not int
                or not 1 <= shape[0] <= MAX_ROWS
            ):
                raise ValueError('Invalid XYZ row/channel shape')
            rows = shape[0]
            side = math.isqrt(rows)
            if side * side != rows:
                raise ValueError('Legacy XYZ image requires a square stored row count')
            for meta in metas:
                validate_meta(meta, rows)
            position_name = f'gop_{gid}_position'
            position = _npz_member(archive, position_name)
            if (
                position['descr'] not in ('<f2', '<f4')
                or len(position['shape']) != 2
                or position['shape'][1] != 3
                or position['shape'][0] < rows
            ):
                raise ValueError('Malformed original canonical position descriptor')
            split_name = f'gop_{gid}_' + ('static_idx' if gid == 0 else 'dynamic_idx')
            split = _npz_member(archive, split_name, scalar=True)
            expected = position['shape'][0] - split if gid == 0 else split
            if expected != rows:
                raise ValueError('Motion row count conflicts with canonical dynamic split')
            start = gid * (step_size - overlap_frames)
            gops.append(
                dict(
                    gop_id=gid,
                    rows=rows,
                    frames=len(paths),
                    codes_shape=[rows, len(paths), 3],
                    code_dtype='|u1',
                    real_dynamic_rows=rows,
                    means_mkv=videos[gid],
                    meta_files=paths,
                    metas=metas,
                    frame_indices=[start + i for i in local],
                    local_frame_indices=local,
                    keyframe_index=start,
                    canonical_npz=NPZ_NAME,
                    canonical_position_member=position_name,
                    npz_position_shape=list(position['shape']),
                    npz_position_dtype=position['descr'],
                    video_shape=[side, side, 3],
                    source_mkv_sha256=indexed[videos[gid]]['sha256'],
                    row_identity='GOP-local stored row index; no cross-GOP dynamic identity map',
                )
            )
    means = sum(indexed[g['means_mkv']]['bytes'] for g in gops)
    side_bytes = sum(indexed[n]['bytes'] for g in gops for n in g['meta_files'])
    return dict(
        schema=1,
        source_root=str(source),
        files=files,
        gops=gops,
        total_bytes=total,
        means_mkv_bytes=means,
        xyz_meta_bytes=side_bytes,
        unchanged_bytes=total - means,
        motion_payload_bytes=means + side_bytes,
        unchanged_except_motion_payload_bytes=total - means - side_bytes,
        clock=dict(
            basis='Caller-declared exporter GOP convention; physical sampling clock not recorded',
            step_size=step_size,
            overlap_frames=overlap_frames,
        ),
        source_fidelity='Recompression reference is decoded existing HEVC codes, not pre-HEVC training states',
    )


def verify_source(inventory):
    source = Path(inventory['source_root']).resolve(strict=True)
    current, total = _file_inventory(source)
    if current != inventory['files'] or total != inventory['total_bytes']:
        raise ValueError('Original source file inventory/content changed')
    return True


def read_code_array(path, *, max_work_bytes=MAX_WORK_BYTES):
    import numpy as np

    path = Path(path)
    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= MAX_WORK_BYTES:
        raise ValueError('Workspace must be1..256MiB')
    with path.open('rb') as stream:
        header, offset = _npy_header(stream)
    shape = header['shape']
    if (
        header['descr'] != '|u1'
        or len(shape) != 3
        or shape[2] != 3
        or not 1 <= shape[0] <= MAX_ROWS
        or not 1 <= shape[1] <= MAX_FRAMES
    ):
        raise ValueError('Expected a bounded C-order uint8(N,T,3) code array')
    size = math.prod(shape)
    if offset + size != path.stat().st_size or 2 * size + (16 << 20) > max_work_bytes:
        raise MemoryError('Code array file/workspace extent invalid')
    result = np.load(path, allow_pickle=False)
    if not result.flags.c_contiguous:
        raise ValueError('Code cache must be C-order')
    return result


def dequantize_rgb(codes, metas, *, max_work_bytes=MAX_WORK_BYTES):
    """Exact legacy upper-byte dequantization, with per-frame float32 stages."""
    import numpy as np

    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= MAX_WORK_BYTES:
        raise ValueError('Workspace must be1..256MiB')
    one = isinstance(metas, dict)
    if one:
        if not isinstance(codes, np.ndarray) or codes.ndim != 2:
            raise ValueError('One metadata record requires a two-dimensional RGB matrix')
        codes = codes[:, None, :]
        metas = [metas]
    if (
        not isinstance(codes, np.ndarray)
        or codes.dtype != np.uint8
        or codes.ndim != 3
        or codes.shape[2] != 3
    ):
        raise ValueError('Expected uint8 RGB code trajectories')
    rows, frames, _ = codes.shape
    if not isinstance(metas, (list, tuple)) or len(metas) != frames:
        raise ValueError('One original XYZ metadata record is required per frame')
    if codes.nbytes * 5 + rows * 3 * 20 + (16 << 20) > max_work_bytes:
        raise MemoryError('Dequantized field exceeds declared workspace')
    result = np.empty(codes.shape, dtype=np.float32)
    for j, meta in enumerate(metas):
        validate_meta(meta, rows)
        upper = codes[:, j, :].astype(np.uint16) << 8
        normalized = (upper.astype(np.float64) / 65535.0).astype(np.float32)
        low = np.asarray(meta['mins'], dtype=np.float32)
        high = np.asarray(meta['maxs'], dtype=np.float32)
        result[:, j, :] = normalized * (high - low) + low
    if not np.isfinite(result).all():
        raise ValueError('Decoded physical offsets are nonfinite')
    return result[:, 0, :] if one else result


def load_canonical_xyz(npz_path, gop_id, rows, *, max_work_bytes=MAX_WORK_BYTES):
    """Read only the GOP-local dynamic canonical rows; no shared statics copied."""
    import numpy as np

    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= MAX_WORK_BYTES:
        raise ValueError('Workspace must be1..256MiB')
    if type(gop_id) is not int or gop_id < 0 or type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError('Invalid canonical GOP/row request')
    name = f'gop_{gop_id}_position'
    with zipfile.ZipFile(npz_path) as archive:
        header = _npz_member(archive, name)
        if (
            header['descr'] not in ('<f2', '<f4')
            or len(header['shape']) != 2
            or header['shape'][1] != 3
            or header['shape'][0] < rows
        ):
            raise ValueError('Malformed canonical position array')
        if header['shape'][0] * 3 * 12 + (16 << 20) > max_work_bytes:
            raise MemoryError('Canonical array exceeds workspace')
    with np.load(npz_path, allow_pickle=False) as archive:
        result = archive[name][-rows:].astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Canonical positions are nonfinite')
    return result


def decode_gop(
    spec,
    source,
    output_dir,
    *,
    ffmpeg,
    ffprobe=None,
    max_work_bytes=MAX_WORK_BYTES,
    wall_seconds=300,
):
    """Decode once into a fresh row-major code cache, bounded by shared runtime."""
    import numpy as np
    from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

    runtime = ReferenceRuntime(
        ReferencePolicy(
            'Unified MKV decode',
            cpu_seconds=300,
            child_address_space_bytes=768 << 20,
            max_stream_bytes=32 << 20,
            max_transient_bytes=40 << 20,
            max_binary_bytes=128 << 20,
            max_work_bytes=MAX_WORK_BYTES,
        )
    )
    work = runtime.work(max_work_bytes)
    budget = runtime.budget(wall_seconds)
    binary, binary_sha = runtime.binary(ffmpeg)
    probe_binary, probe_sha = runtime.binary(ffprobe or shutil.which('ffprobe') or '')
    rows, frames, channels = spec['codes_shape']
    if channels != 3 or rows != spec['rows'] or frames != spec['frames']:
        raise ValueError('GOP code shape differs from inventory')
    raw_bytes = rows * frames * 3
    if 3 * raw_bytes + (16 << 20) > work or raw_bytes > 31 << 20:
        raise MemoryError('GOP decode exceeds declared workspace/stream caps')
    source = Path(source).resolve(strict=True)
    target = fresh_output(source, output_dir)
    video = safe_relative(source, spec['means_mkv'])
    if sha256(video) != spec['source_mkv_sha256']:
        raise ValueError('Source movie changed since inspection')
    target.mkdir(parents=True)
    side = math.isqrt(rows)
    if side * side != rows or spec['video_shape'] != [side, side, 3]:
        raise ValueError('GOP rows do not match the stored image grid')
    with tempfile.TemporaryDirectory(prefix='ffmpeg-', dir=target) as temporary:
        temporary = Path(temporary)
        raw = temporary / 'rgb.raw'
        probe_path = temporary / 'probe.json'
        # Older FFprobe releases write JSON only to stdout. Redirect by literal
        # argv in the already resource-limited child, then exec the trusted probe.
        capture_stdout = (
            'import os,sys;f=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);'
            'os.dup2(f,1);os.close(f);os.execv(sys.argv[2],sys.argv[2:])'
        )
        runtime.run(
            [
                sys.executable,
                '-S',
                '-c',
                capture_stdout,
                probe_path,
                probe_binary,
                '-v',
                'error',
                '-select_streams',
                'v',
                '-show_entries',
                'stream=codec_name,width,height,pix_fmt,avg_frame_rate,bits_per_raw_sample',
                '-of',
                'json',
                video,
            ],
            temporary,
            budget,
            64 << 10,
        )
        if not probe_path.is_file() or not 0 < probe_path.stat().st_size <= 4096:
            raise ValueError('Video probe did not return bounded metadata')
        streams = json.loads(probe_path.read_text()).get('streams')
        if (
            not isinstance(streams, list)
            or len(streams) != 1
            or streams[0].get('width') != side
            or streams[0].get('height') != side
            or streams[0].get('pix_fmt')
            not in ('gbrp', 'rgb24', 'bgr24', 'bgr0', 'rgb0', 'yuv444p', 'yuv420p', 'yuv422p')
        ):
            raise ValueError('Original movie grid/sample depth differs from RGB8 metadata')
        if str(streams[0].get('bits_per_raw_sample', '0')) not in ('0', '8'):
            raise ValueError('Higher-depth source cannot be narrowed to RGB8')
        command = [
            binary,
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-threads',
            '1',
            '-filter_threads',
            '1',
            '-filter_complex_threads',
            '1',
            '-i',
            video,
            '-map',
            '0:v:0',
            '-an',
            '-sn',
            '-dn',
            '-frames:v',
            str(frames + 1),
            '-pix_fmt',
            'rgb24',
            '-vsync',
            '0',
            '-f',
            'rawvideo',
            '-y',
            raw,
        ]
        elapsed = runtime.run(command, temporary, budget, raw_bytes + rows * 3)
        if not raw.is_file() or raw.stat().st_size != raw_bytes:
            raise ValueError('Decoded RGB frame count/grid differs from original metadata')
        rgb = raw.read_bytes()
        codes = (
            np.frombuffer(rgb, dtype=np.uint8).reshape(frames, rows, 3).transpose(1, 0, 2).copy()
        )
        np.save(target / 'code.npy', codes, allow_pickle=False)
        clock = np.asarray(spec['frame_indices'], dtype=np.float64)
        if clock.shape != (frames,) or not np.all(clock[1:] > clock[:-1]):
            raise ValueError('Invalid original frame-index clock')
        np.save(target / 'times.npy', clock, allow_pickle=False)
    budget.remaining()
    return dict(
        gop_id=spec['gop_id'],
        code_file_sha256=sha256(target / 'code.npy'),
        code_payload_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
        code_file_bytes=(target / 'code.npy').stat().st_size,
        times_file_sha256=sha256(target / 'times.npy'),
        decoded_frame_major_rgb_sha256=hashlib.sha256(rgb).hexdigest(),
        decoded_rgb_bytes=raw_bytes,
        ffmpeg_sha256=binary_sha,
        decode_seconds=elapsed,
        commands=budget.commands,
        ffprobe_sha256=probe_sha,
        video_metadata=streams[0],
        child_limits=budget.child_limits,
    )
