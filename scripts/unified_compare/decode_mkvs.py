"""Decode legacy unified XYZ movies into a fresh, immutable-source code cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import resource
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from unified_io import decode_gop, dump_json, fresh_output, inspect_source, sha256, verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ffmpeg', type=Path, required=True)
    parser.add_argument(
        '--ffprobe', type=Path, help='trusted FFprobe; defaults to the installed PATH entry'
    )
    parser.add_argument('--step-size', type=int, default=30)
    parser.add_argument('--overlap-frames', type=int, default=5)
    parser.add_argument('--wall-seconds', type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 3600:
        parser.error('wall seconds must be1..3600')
    from trajectory_common.experiment_runtime import install_limits, worker_usage

    install_limits(
        True,
        limits=dict(
            worker_soft_address_space_bytes=2 << 30,
            worker_hard_address_space_bytes=2 << 30,
            trial_cpu_upper_bound_seconds=args.wall_seconds,
        ),
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))

    def deadline(signum, frame):
        raise TimeoutError('Whole decode wall deadline exhausted')

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.wall_seconds)
    started = time.monotonic()
    output = fresh_output(args.source, args.output_dir)
    inventory = inspect_source(
        args.source, step_size=args.step_size, overlap_frames=args.overlap_frames
    )
    expected = sum(g['rows'] * g['frames'] * 3 + 4096 for g in inventory['gops'])
    if expected + (64 << 20) > 2 << 30:
        raise MemoryError('Decoded cache exceeds2GiB disk cap')
    output.mkdir(parents=True)
    dump_json(output / 'inventory.json', inventory)
    manifest = dict(
        schema=1,
        status='running',
        source_inventory_sha256=sha256(output / 'inventory.json'),
        source_root=inventory['source_root'],
        gops=[],
        limits=dict(
            one_cpu=True,
            parent_address_space_bytes=2 << 30,
            max_work_bytes=256 << 20,
            ffmpeg_child_address_space_bytes=768 << 20,
            disk_cap_bytes=2 << 30,
            whole_decode_wall_seconds=args.wall_seconds,
        ),
    )
    dump_json(output / 'manifest.json', manifest)
    try:
        for spec in inventory['gops']:
            remaining = args.wall_seconds - (time.monotonic() - started)
            if remaining < 1:
                raise TimeoutError('Whole decode deadline exhausted')
            prefix = f'gop_{spec["gop_id"]:03d}'
            result = decode_gop(
                spec,
                inventory['source_root'],
                output / prefix,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                wall_seconds=remaining,
            )
            manifest['gops'].append(
                dict(
                    spec, **result, code_path=prefix + '/code.npy', times_path=prefix + '/times.npy'
                )
            )
            dump_json(output / 'manifest.json', manifest)
            if sum(path.stat().st_size for path in output.rglob('*') if path.is_file()) > 2 << 30:
                raise MemoryError('Decoded output exceeds2GiB disk cap')
        verify_source(inventory)
        manifest.update(
            status='complete',
            source_files_unchanged=True,
            elapsed_seconds=time.monotonic() - started,
            **worker_usage(),
        )
        dump_json(output / 'manifest.json', manifest)
    except BaseException as error:
        manifest.update(
            status='failed',
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - started,
            **worker_usage(),
        )
        dump_json(output / 'manifest.json', manifest)
        raise
    print(f'Decoded {len(manifest["gops"])} GOPs; original source unchanged; outputs: {output}')


if __name__ == '__main__':
    main()
