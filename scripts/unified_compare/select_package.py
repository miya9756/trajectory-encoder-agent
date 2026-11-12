#!/usr/bin/env python3
"""Bounded exact-code package selection with a verified original incumbent.

This is the legacy RGB8 package scope, separate from float XYZ/balanced. Each
complete GOP competes under the identical byte-recovery contract. Reports and
timing logs remain outside counted bundles; every new output path must be fresh.
"""

from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_selector import cache_inputs, check_cache, check_sources, write_json
from decode_selector import json_bytes, load_json, relative_path, sha
from package_io import KIND, MANIFEST, WORK, decode_package, make_manifest, publish
from unified_io import decode_gop, fresh_output, load_metas, read_code_array, verify_source

METHODS = (
    'keep-original',
    'grid:raw',
    'grid:time-delta',
    'grid:space-delta',
    'grid:space-time',
    'grid:hevc-lossless',
    'grid:hevc-rgb-lossless',
    'normalized:normalized-delta',
    'normalized:normalized-linear',
    'normalized:normalized-knots4',
    'normalized:normalized-knots8',
)
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=512 << 20,
    parent_hard_address_space_bytes=2 << 30,
    worker_soft_address_space_bytes=2 << 30,
    worker_hard_address_space_bytes=2 << 30,
    trial_cpu_upper_bound_seconds=180,
    trial_wall_seconds=180,
    max_work_bytes=WORK,
    author_child_address_space_bytes=768 << 20,
    study_wall_seconds=3600,
    study_disk_cap_bytes=2 << 30,
    transient_disk_reserve_bytes=96 << 20,
)


def source_pins():
    files = list(Path(__file__).resolve().parent.glob('*.py'))
    for name in ('trajectory_codec', 'trajectory_agent', 'trajectory_common'):
        files.extend((ROOT / name).glob('*.py'))
    return {str(p.resolve()): sha(p) for p in sorted(files)}


def choose_winner(rows, gid):
    accepted = [r for r in rows if r['gop_id'] == gid and r['status'] == 'pass']
    originals = [r for r in accepted if r['method'] == 'keep-original']
    if len(originals) != 1:
        raise ValueError('Every GOP needs a freshly audited original incumbent')
    for r in accepted:
        if type(r.get('complete_bytes')) is not int or r['complete_bytes'] <= 0:
            raise ValueError('Accepted payload lacks complete byte accounting')
    # The first candidate is the original, so exact payload ties preserve it.
    return min(accepted, key=lambda r: (r['complete_bytes'], r['method'] != 'keep-original'))


def check_times(decoded, cache):
    for g in cache['gops']:
        if sha(relative_path(decoded, g['times_path'])) != g['times_file_sha256']:
            raise ValueError('Immutable original clock cache changed')


def worker(request_path):
    request = load_json(request_path)
    from trajectory_common.experiment_runtime import install_limits, worker_usage

    install_limits(True, limits=request['limits'])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    signal.alarm(request['limits']['trial_wall_seconds'])
    import numpy as np

    folder = Path(request['trial_dir'])
    spec = request['spec']
    method = request['method']
    started = time.monotonic()
    row = dict(
        schema=1,
        method=method,
        gop_id=spec['gop_id'],
        status='failed',
        complete_bytes=None,
        payload_path=None,
        whole_gop=True,
    )
    try:
        if method not in METHODS:
            raise ValueError('Unregistered exact-code method')
        check_sources(request['software_sources'])
        for entry in request['binaries'].values():
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Trusted binary changed')
        source, cache = Path(request['source']), Path(request['decoded'])
        code_path = relative_path(cache, spec['code_path'])
        if sha(code_path) != spec['code_file_sha256']:
            raise ValueError('Original code cache changed')
        if sha(relative_path(cache, spec['times_path'])) != spec['times_file_sha256']:
            raise ValueError('Original clock cache changed')
        codes = read_code_array(code_path)
        original = hashlib.sha256(codes.tobytes()).hexdigest()
        if original != spec['code_payload_sha256']:
            raise ValueError('Code payload digest mismatch')
        ffmpeg, ffprobe = (request['binaries'][key]['path'] for key in ('ffmpeg', 'ffprobe'))
        stage = time.perf_counter()
        if method == 'keep-original':
            metrics = decode_gop(
                spec,
                source,
                folder / 'original-decoded',
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                max_work_bytes=WORK,
                wall_seconds=120,
            )
            rebuilt = read_code_array(folder / 'original-decoded/code.npy')
            payload = relative_path(source, spec['means_mkv'])
            public_encode_seconds = None
            decode_seconds = time.perf_counter() - stage
        else:
            family, mode = method.split(':', 1)
            if family == 'grid':
                from trajectory_codec.video.unified_grid import encode, decode

                blob, metrics = encode(
                    codes, method=mode, ffmpeg=ffmpeg, max_work_bytes=WORK, wall_seconds=120
                )
                public_encode_seconds = time.perf_counter() - stage
                d = time.perf_counter()
                rebuilt = decode(blob, ffmpeg=ffmpeg, max_work_bytes=WORK, wall_seconds=120)
            elif family == 'normalized':
                from trajectory_codec.video.unified_normalized import encode, decode

                metas = load_metas(source, spec['meta_files'], spec['rows'])
                blob, metrics = encode(
                    codes, metas, method=mode, max_work_bytes=WORK, wall_seconds=120
                )
                public_encode_seconds = time.perf_counter() - stage
                d = time.perf_counter()
                rebuilt = decode(blob, metas, max_work_bytes=WORK, wall_seconds=120)
            else:
                raise ValueError('Unknown exact-code family')
            decode_seconds = time.perf_counter() - d
            payload = folder / 'payload.bin'
            with payload.open('xb') as f:
                f.write(blob)
        if (
            rebuilt.dtype != np.uint8
            or rebuilt.shape != codes.shape
            or rebuilt.tobytes() != codes.tobytes()
        ):
            raise ValueError('Fresh decode changed original RGB codes, rows or frames')
        check_sources(request['software_sources'])
        for entry in request['binaries'].values():
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Trusted binary changed during trial')
        row.update(
            status='pass',
            complete_bytes=payload.stat().st_size,
            payload_path=str(payload),
            payload_sha256=sha(payload),
            code_payload_sha256=original,
            exact_rgb_bytes=True,
            additional_code_error=0,
            observations=codes.shape[0] * codes.shape[1],
            metrics=metrics,
            public_encode_seconds=public_encode_seconds,
            decode_seconds=decode_seconds,
            verified_processing_seconds=time.perf_counter() - stage,
        )
    except BaseException as error:
        (folder / 'payload.bin').unlink(missing_ok=True)
        row.update(
            status='budget_failure' if isinstance(error, (TimeoutError, MemoryError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error)[:4096],
            traceback=traceback.format_exc()[-12000:],
        )
    row.update(worker_usage(), wall_seconds=time.monotonic() - started)
    write_json(folder / 'result.json', row)
    return 0 if row['status'] == 'pass' else 1


def execute_trial(output, request, index, deadline):
    from trajectory_common.experiment_runtime import execute_worker, supervise_result

    folder = (
        output
        / 'trials'
        / f'{index:04d}-{request["method"].replace(":", "-")}-gop{request["spec"]["gop_id"]}'
    )
    folder.mkdir(parents=True)
    request = dict(request, trial_dir=str(folder))
    write_json(folder / 'request.json', request)

    def monitor():
        if time.monotonic() >= deadline:
            raise TimeoutError('Whole study deadline')
        if (
            sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
            + LIMITS['transient_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Whole study disk cap')

    outcome = execute_worker(
        folder,
        root=Path(__file__).resolve().parent,
        worker_module='select_package',
        wall_seconds=min(LIMITS['trial_wall_seconds'], max(0.01, deadline - time.monotonic())),
        monitor=monitor,
    )
    present = (folder / 'result.json').is_file()
    row = (
        load_json(folder / 'result.json')
        if present
        else dict(
            status='failed',
            complete_bytes=None,
            method=request['method'],
            gop_id=request['spec']['gop_id'],
            error='No worker result',
        )
    )
    row = supervise_result(
        row, returncode=outcome['returncode'], timed_out=outcome['timed_out'], has_result=present
    )
    compact = {k: v for k, v in row.items() if k not in ('metrics', 'traceback')}
    compact.update(
        result_path=str(folder / 'result.json'),
        result_sha256=sha(folder / 'result.json') if present else None,
    )
    write_json(folder / 'row.json', compact)
    return compact


def family_table(inventory, cache, rows, methods, ffmpeg_sha256, output):
    result = []
    for method in methods:
        members = [r for r in rows if r['method'] == method]
        passing = [r for r in members if r['status'] == 'pass']
        complete = len(passing) == len(inventory['gops']) and {r['gop_id'] for r in passing} == {
            g['gop_id'] for g in inventory['gops']
        }
        row = dict(
            method=method,
            status='complete' if complete else 'incomplete',
            passing_gops=len(passing),
            expected_gops=len(inventory['gops']),
            complete_bytes=None,
            public_encode_seconds=None,
            fresh_decode_seconds=None,
        )
        if complete:
            ordered = sorted(passing, key=lambda r: r['gop_id'])
            manifest_bytes = 0
            if method == 'keep-original':
                total = inventory['total_bytes']
            else:
                manifest = make_manifest(inventory, cache, ordered, ffmpeg_sha256)
                raw = json_bytes(manifest)
                manifest_bytes = len(raw)
                name = method.replace(':', '-') + '.json'
                with (output / 'candidate-manifests' / name).open('xb') as f:
                    f.write(raw)
                total = (
                    inventory['unchanged_bytes']
                    + sum(r['complete_bytes'] for r in ordered)
                    + manifest_bytes
                )
            row.update(
                complete_bytes=total,
                payload_bytes=sum(r['complete_bytes'] for r in ordered),
                manifest_bytes=manifest_bytes,
                common_bytes=inventory['unchanged_bytes'],
                saved_bytes=inventory['total_bytes'] - total,
                ratio=inventory['total_bytes'] / total,
                additional_code_error=0,
                observations=sum(r['observations'] for r in ordered),
                public_encode_seconds=None
                if method == 'keep-original'
                else sum(r['public_encode_seconds'] for r in ordered),
                fresh_decode_seconds=sum(r['decode_seconds'] for r in ordered),
                verified_processing_seconds=sum(r['verified_processing_seconds'] for r in ordered),
                max_individual_process_rss_mib=max(
                    r['max_individual_process_rss_mib'] for r in ordered
                ),
                storage_scope='Verified complete GOP packets plus exact charged candidate manifest and unchanged assets; only selected bundle is materialized',
            )
        result.append(row)
    return result


def execute_final_audit(folder, deadline, monitor=None):
    from trajectory_common.experiment_runtime import execute_worker

    return execute_worker(
        folder,
        root=Path(__file__).resolve().parent,
        worker_module='decode_package',
        wall_seconds=min(600.0, max(0.01, deadline - time.monotonic())),
        monitor=monitor,
    )


def run(args):
    from trajectory_common.experiment_runtime import install_limits

    install_limits(False, limits=LIMITS, parent_cpu_seconds=180)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lock = open('/tmp/trajectory-baseline-one-build.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.monotonic()
    deadline = started + LIMITS['study_wall_seconds']
    source, decoded = args.source.resolve(), args.decoded.resolve()
    output = fresh_output(source, args.output)
    fresh_output(decoded, output)
    methods = tuple(args.methods.split(',')) if args.methods else METHODS
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in METHODS for m in methods)
        or methods[0] != 'keep-original'
    ):
        raise ValueError('Use unique registered methods with keep-original first')
    inventory, cache = cache_inputs(source, decoded)
    if inventory['clock']['step_size'] != 30 or inventory['clock']['overlap_frames'] != 5:
        raise ValueError(
            'This legacy-package workflow declares the 30-frame/5-overlap exporter convention'
        )
    check_times(decoded, cache)
    pins = source_pins()
    binaries = {}
    from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

    rt = ReferenceRuntime(ReferencePolicy('Package dependencies', max_binary_bytes=128 << 20))
    for key in ('ffmpeg', 'ffprobe'):
        p, digest = rt.binary(getattr(args, key))
        binaries[key] = dict(path=str(p), sha256=digest)
    output.mkdir(parents=True)
    (output / 'trials').mkdir()
    (output / 'candidate-manifests').mkdir()
    protocol = dict(
        schema=1,
        scope='legacy-unified-rgb8-package',
        methods=methods,
        fidelity='Exact equality to every RGB8 code decoded from existing HEVC; zero additional loss',
        source_root=str(source),
        decoded_root=str(decoded),
        source_inventory_sha256=sha(decoded / 'inventory.json'),
        cache_manifest_sha256=sha(decoded / 'manifest.json'),
        software_sources=pins,
        binaries=binaries,
        limits=LIMITS,
        original_total_bytes=inventory['total_bytes'],
        common_bytes=inventory['unchanged_bytes'],
        original_xyz_movies_bytes=inventory['means_mkv_bytes'],
        expected_trials=len(methods) * len(cache['gops']),
        note='Original stored grid reused. No PLAS rerun, row removal, geometry quantization or cross-GOP matching. Earlier float-field balanced profile is not rerun.',
        environment=dict(
            python=sys.version,
            executable=sys.executable,
            platform=platform.platform(),
            packages={name: importlib.metadata.version(name) for name in ('numpy', 'zstandard')},
        ),
    )
    write_json(output / 'protocol.json', protocol)
    # Pin the exact measured runtime before any experiment. Previous evidence is untouched.
    with zipfile.ZipFile(
        output / 'measured-source.zip', 'x', compression=zipfile.ZIP_DEFLATED
    ) as z:
        for path, digest in pins.items():
            p = Path(path)
            if sha(p) != digest:
                raise ValueError('Runtime changed before source snapshot')
            z.write(p, p.relative_to(ROOT).as_posix())
        z.write(output / 'protocol.json', 'protocol.json')
    rows = []

    def whole_study_monitor():
        if time.monotonic() >= deadline:
            raise TimeoutError('Whole study deadline')
        total = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if total + LIMITS['transient_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Whole study disk cap, including reserved active codec scratch')

    def verify_binaries():
        for entry in binaries.values():
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Pinned experiment binary changed')

    summary = dict(
        schema=1,
        status='running',
        expected_trials=protocol['expected_trials'],
        rows=rows,
        original_total_bytes=inventory['total_bytes'],
        limits=LIMITS,
    )
    write_json(output / 'summary.json', summary)
    try:
        for spec in cache['gops']:
            for method in methods:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Whole study deadline')
                check_sources(pins)
                request = dict(
                    method=method,
                    spec=spec,
                    source=str(source),
                    decoded=str(decoded),
                    software_sources=pins,
                    binaries=binaries,
                    limits=LIMITS,
                )
                row = execute_trial(output, request, len(rows), deadline)
                rows.append(row)
                progress = dict(
                    status='running',
                    completed_trials=len(rows),
                    expected_trials=protocol['expected_trials'],
                    elapsed_seconds=time.monotonic() - started,
                    last={k: row.get(k) for k in ('method', 'gop_id', 'status', 'complete_bytes')},
                )
                write_json(output / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
                write_json(output / 'summary.json', summary)
                if method == 'keep-original' and row['status'] != 'pass':
                    raise ValueError(
                        'Required original incumbent failed its fresh decode; comparison aborted'
                    )
        whole_study_monitor()
        verify_binaries()
        check_sources(pins)
        verify_source(inventory)
        check_cache(decoded, cache, protocol)
        check_times(decoded, cache)
        from package_io import packet_identity

        for row in rows:
            if row['status'] == 'pass':
                packet_identity(
                    Path(row['payload_path']), row['complete_bytes'], row['payload_sha256']
                )
        families = family_table(
            inventory, cache, rows, methods, binaries['ffmpeg']['sha256'], output
        )
        winners = [choose_winner(rows, g['gop_id']) for g in inventory['gops']]
        selection = publish(
            source, output / 'selected', inventory, cache, winners, binaries['ffmpeg']['sha256']
        )
        whole_study_monitor()
        selection['proposed_gop_choices'] = {str(w['gop_id']): w['method'] for w in winners}
        selection['proposed_histogram'] = dict(Counter(w['method'] for w in winners))
        write_json(output / 'selection.json', selection)
        # Standalone source-free decoder is executed in a fresh bounded worker next.
        final_request = dict(
            source=str(source),
            decoded=str(decoded),
            bundle=str(output / 'selected'),
            output=str(output / 'restored'),
            cache=cache,
            binaries=binaries,
            limits=LIMITS,
            software_sources=pins,
            trial_dir=str(output / 'final-audit'),
        )
        (output / 'final-audit').mkdir()
        write_json(output / 'final-audit/request.json', final_request)
        final = execute_final_audit(output / 'final-audit', deadline, monitor=whole_study_monitor)
        if final['returncode'] != 0 or final['timed_out']:
            raise ValueError('Final source-free selected-package audit failed')
        audit = load_json(output / 'final-audit/result.json')
        if audit.get('status') != 'pass':
            raise ValueError('Final package audit incomplete')
        whole_study_monitor()
        verify_binaries()
        check_sources(pins)
        verify_source(inventory)
        check_cache(decoded, cache, protocol)
        check_times(decoded, cache)
        summary.update(
            status='complete',
            source_contents_unchanged=True,
            code_and_time_cache_unchanged=True,
            all_trials_passed=all(r['status'] == 'pass' for r in rows),
            families=families,
            selection=selection,
            final_audit=audit,
            elapsed_seconds=time.monotonic() - started,
            all_observations_verified=True,
            runtime_source_snapshot_sha256=sha(output / 'measured-source.zip'),
        )
    except BaseException as error:
        summary.update(
            status='failed',
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - started,
            traceback=traceback.format_exc()[-12000:],
        )
        write_json(output / 'summary.json', summary)
        raise
    write_json(output / 'summary.json', summary)
    write_json(
        output / 'progress.json',
        {k: summary[k] for k in ('status', 'elapsed_seconds', 'all_trials_passed')},
    )
    print(
        json.dumps({k: summary[k] for k in ('status', 'elapsed_seconds', 'selection')}), flush=True
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--decoded', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ffmpeg', type=Path)
    parser.add_argument('--ffprobe', type=Path)
    parser.add_argument('--methods', help='Fixed comma-separated registered subset; original first')
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if not all(getattr(args, k) for k in ('source', 'decoded', 'output', 'ffmpeg', 'ffprobe')):
        parser.error('Supply --source, --decoded, --output, --ffmpeg and --ffprobe')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
