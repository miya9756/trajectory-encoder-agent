#!/usr/bin/env python3
"""Decode an exact integer mixed package or an unchanged legacy package copy."""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import resource
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_selector import json_bytes, load_json, relative_path, sha
from package_io import decode_package


def audit_worker(request_path):
    request = load_json(request_path)
    from trajectory_common.experiment_runtime import install_limits, worker_usage

    install_limits(True, limits=request['limits'])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.alarm(180)
    import numpy as np
    from compare_selector import check_sources

    folder = Path(request['trial_dir'])
    started = time.monotonic()
    result = dict(status='failed', schema=1)
    try:
        check_sources(request['software_sources'])
        for entry in request['binaries'].values():
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Decoder dependency changed')
        decoded = decode_package(
            request['bundle'],
            request['output'],
            ffmpeg=request['binaries']['ffmpeg']['path'],
            ffprobe=request['binaries']['ffprobe']['path'],
            wall_seconds=120,
            dynamic_positions=True,
        )
        output = Path(request['output'])
        original_cache = Path(request['decoded'])
        source = Path(request['source'])
        observations = 0
        for g in request['cache']['gops']:
            restored = output / f'gop_{g["gop_id"]:03d}'
            codes = np.load(restored / 'code.npy', allow_pickle=False)
            original = relative_path(original_cache, g['code_path'])
            if sha(original) != g['code_file_sha256']:
                raise ValueError('Original code cache changed during acceptance')
            if codes.dtype != np.uint8 or list(codes.shape) != g['codes_shape']:
                raise ValueError('Final reconstructed dtype/shape differs')
            if hashlib.sha256(codes.tobytes()).hexdigest() != g['code_payload_sha256']:
                raise ValueError('Final package lost original codes')
            times = np.load(restored / 'times.npy', allow_pickle=False)
            if times.dtype != np.float64 or not np.array_equal(
                times, np.asarray(g['frame_indices'], np.float64)
            ):
                raise ValueError('Final package changed the GOP observation clock')
            offsets = np.load(restored / 'physicaloffset.npy', allow_pickle=False, mmap_mode='r')
            positions = np.load(
                restored / 'dynamicpositions.npy', allow_pickle=False, mmap_mode='r'
            )
            with np.load(source / g['canonical_npz'], allow_pickle=False) as archive:
                canonical = archive[f'gop_{g["gop_id"]}_position'][-g['rows'] :].astype(np.float32)
            for j, name in enumerate(g['meta_files']):
                meta = load_json(relative_path(source, name))
                normalized = ((codes[:, j].astype(np.uint16) << 8) / 65535).astype(np.float32)
                low, high = (np.asarray(meta[k], np.float32) for k in ('mins', 'maxs'))
                expected = normalized * (high - low) + low
                if offsets.dtype != np.float32 or expected.tobytes() != offsets[:, j].tobytes():
                    raise ValueError('Physical offsets differ from independent NumPy reference')
                if (
                    positions.dtype != np.float32
                    or (canonical + expected).tobytes() != positions[:, j].tobytes()
                ):
                    raise ValueError('Physical positions differ from independent NumPy reference')
            observations += g['rows'] * g['frames']
            del codes, offsets, positions, canonical
        check_sources(request['software_sources'])
        for entry in request['binaries'].values():
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Decoder dependency changed during audit')
        result.update(
            status='pass',
            source_free_reconstruction=True,
            acceptance_auditor_reads_reference=True,
            decoder_receipt=decoded,
            exact_original_codes=True,
            exact_original_clock=True,
            additional_code_error=0,
            physical_precision_scope='Bit-exact to independent legacy NumPy formula; GPU float arithmetic may differ by an ULP',
            motion_observations=observations,
            gops=len(request['cache']['gops']),
        )
    except BaseException as error:
        result.update(
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc()[-12000:],
        )
    result.update(worker_usage(), wall_seconds=time.monotonic() - started)
    with (folder / 'result.json').open('xb') as f:
        f.write(json_bytes(result))
    return 0 if result['status'] == 'pass' else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path, nargs='?')
    p.add_argument('--output', type=Path)
    p.add_argument('--ffmpeg', type=Path)
    p.add_argument('--ffprobe', type=Path)
    p.add_argument('--dynamic-positions', action='store_true')
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        return audit_worker(args.worker)
    if not args.bundle or not args.output:
        p.error('Supply bundle and --output')
    from trajectory_common.experiment_runtime import install_limits

    install_limits(
        True,
        limits=dict(
            worker_soft_address_space_bytes=2 << 30,
            worker_hard_address_space_bytes=2 << 30,
            trial_cpu_upper_bound_seconds=600,
        ),
    )
    signal.alarm(600)
    result = decode_package(
        args.bundle,
        args.output,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        dynamic_positions=args.dynamic_positions,
    )
    print(json_bytes(result).decode(), end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
