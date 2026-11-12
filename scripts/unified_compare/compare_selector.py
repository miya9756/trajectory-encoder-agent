#!/usr/bin/env python3
"""Compare exact decoded-RGB recompression against untouched PLAS/HEVC assets.

Run ``probe`` for one explicitly identified shard, then ``run`` in a DIFFERENT
fresh directory for the complete fixed cohort. No pilot is called a full result.
The compressed bundles retain all original non-XYZ-video assets. Scratch, logs
and provenance inventories live outside the counted bundles.
"""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import shutil
import sys
import time
import traceback

from decode_selector import (
    EPSILON,
    KIND,
    MANIFEST,
    MAX_SHARD,
    decode_control,
    encode_control,
    json_bytes,
    load_json,
    metadata_hash,
    project_path,
    relative_path,
    restore_codes,
    sha,
    validate_manifest,
)

ENGINES = ('raw-zstd', 'delta-zstd', 'selector')
PINS = {
    'mdz': '2921d87f40e95c4c9e7dea43b03e1173723eff5bf48a6fa695f680a17707cfb3',
    'hrtc': '53c9fda9902b196233a9c8f5ff38a6ead6e8f28238057e799ba88f5ec148cbee',
}
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=512 << 20,
    parent_hard_address_space_bytes=2 << 30,
    worker_soft_address_space_bytes=2 << 30,
    worker_hard_address_space_bytes=2 << 30,
    trial_cpu_upper_bound_seconds=180,
    trial_wall_seconds=180,
    max_work_bytes=256 << 20,
    study_wall_seconds=3600,
    study_disk_cap_bytes=2 << 30,
    author_child_address_space_bytes=768 << 20,
)


def source_byte_bound(
    common_bytes, verified_payload_bytes, original_bytes, processed_shards, expected_shards
):
    """Conservative folder-byte bound; never a completed archive measurement.

    Only copied immutable assets and finalized, fully verified independent
    shard packets contribute. Remaining shards and an unpublished index have
    nonnegative size. A global outer compressor is outside this objective.
    """
    values = (
        common_bytes,
        verified_payload_bytes,
        original_bytes,
        processed_shards,
        expected_shards,
    )
    if (
        any(type(value) is not int or value < 0 for value in values)
        or original_bytes == 0
        or expected_shards == 0
        or processed_shards > expected_shards
    ):
        raise ValueError('Invalid complete-source byte-bound counts')
    lower = common_bytes + verified_payload_bytes
    return dict(
        dominated=lower >= original_bytes,
        lower_bound_bytes=lower,
        original_total_bytes=original_bytes,
        fixed_copied_common_bytes=common_bytes,
        finalized_verified_payload_bytes=verified_payload_bytes,
        processed_shards=processed_shards,
        remaining_shards=expected_shards - processed_shards,
        expected_shards=expected_shards,
        objective='sum of complete bundle files; no global outer compression',
        proof_rule='Copied unchanged files + finalized verified independent shard bytes; unencoded shards and absent manifest contribute nonnegative bytes',
        certified_full_selector_archive=False,
    )


def resolution_flags(records, expected_engines):
    """A byte-bound exclusion resolves a comparison without completing a codec."""
    if type(expected_engines) is not int or expected_engines <= 0:
        raise ValueError('Invalid expected engine count')
    complete = len(records) == expected_engines and all(
        row['status'] == 'complete' for row in records
    )
    resolved = len(records) == expected_engines
    for row in records:
        if row['status'] == 'complete':
            continue
        if row['status'] != 'dominated-by-source-byte-bound':
            resolved = False
            continue
        if row.get('engine') != 'selector':
            raise ValueError('Only the selector can use the optional byte-bound exclusion')
        proof = row.get('dominance_proof', {})
        if not proof.get('dominated') or proof.get('lower_bound_bytes', -1) < proof.get(
            'original_total_bytes', 0
        ):
            raise ValueError('A dominated comparison requires its conservative source-byte proof')
        if any(
            row.get(key) is not None
            for key in (
                'complete_bytes',
                'package_saved_bytes',
                'package_ratio',
                'package_saving_fraction',
                'position_payload_bytes',
                'position_package_bytes',
                'position_saving_fraction',
            )
        ):
            raise ValueError('A pruned selector cannot claim a completed package or ratio')
    return dict(all_engines_complete=complete, all_comparisons_resolved=resolved)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(json_bytes(value))
    temporary.replace(path)


def software_sources(project):
    result = {}
    script = Path(__file__).resolve().parent
    for name in ('compare_selector.py', 'decode_selector.py', 'unified_io.py', 'decode_mkvs.py'):
        path = script / name
        if path.is_file():
            result[str(path)] = sha(path)
    for package in ('trajectory_agent', 'trajectory_codec', 'trajectory_common'):
        folder = Path(project) / package
        if folder.is_dir():
            for path in sorted(folder.glob('*.py')):
                result[str(path.resolve())] = sha(path)
    if not 4 <= len(result) <= 160:
        raise ValueError('Unexpected bounded software inventory')
    return result


def check_sources(expected):
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError('Software changed during the fixed experiment: ' + path)


def check_input_files(source, inventory):
    source = Path(source)
    current = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Original input cannot contain symlinks')
        if path.is_file():
            current.append(path.relative_to(source).as_posix())
    expected = {row['relative_path']: row for row in inventory['files']}
    if set(current) != set(expected):
        raise ValueError('Original file inventory changed')
    for name, row in expected.items():
        path = relative_path(source, name)
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Original input changed: ' + name)


def disk_usage(root):
    size = 0
    entries = 0
    for folder, dirs, files in os.walk(root):
        if len(Path(folder).relative_to(root).parts) > 12:
            raise ValueError('Unexpected output nesting')
        for name in dirs + files:
            entries += 1
            if entries > 100000:
                raise MemoryError('Output file-count cap')
            path = Path(folder) / name
            if path.is_symlink():
                raise ValueError('Outputs cannot contain symlinks')
        for name in files:
            try:
                size += (Path(folder) / name).stat().st_size
            except FileNotFoundError:
                pass
    return size


def code_header(path):
    import numpy as np

    with Path(path).open('rb') as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError('Only bounded NPY1/2 code caches are supported')
        offset = handle.tell()
    if (
        fortran
        or dtype != np.uint8
        or len(shape) != 3
        or shape[2] != 3
        or any(type(n) is not int or n <= 0 for n in shape)
    ):
        raise ValueError('Expected C-order uint8 (rows,motion-times,3) code cache')
    if shape[1] > 4096 or math.prod(shape) + offset != Path(path).stat().st_size:
        raise ValueError('Code cache extent differs from its NPY header')
    return shape, offset


def read_code_rows(path, first, count, shape):
    import numpy as np

    actual, offset = code_header(path)
    if (
        list(actual) != list(shape)
        or not 0 <= first < actual[0]
        or not 1 <= count <= min(8192, actual[0] - first)
        or count * actual[1] > 1048576
    ):
        raise ValueError('Requested row shard does not match the frozen code cache')
    with Path(path).open('rb') as handle:
        handle.seek(offset + first * actual[1] * 3)
        data = np.fromfile(handle, np.uint8, count=count * actual[1] * 3)
    if data.size != count * actual[1] * 3:
        raise ValueError('Code cache truncated while reading a bounded row shard')
    return data.reshape(count, actual[1], 3)


def worker(request_path):
    request = load_json(request_path)
    project_path(request['project_root'])
    from trajectory_common.experiment_runtime import install_limits, worker_usage

    install_limits(True, limits=request['limits'])
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    import signal

    signal.alarm(math.ceil(request['limits']['trial_wall_seconds']))
    import numpy as np
    from trajectory_agent.archive import decode_archive
    from trajectory_agent.observed import select_field_encoder

    folder = Path(request['trial_dir'])
    spec = request['spec']
    started = time.monotonic()
    row = dict(
        schema=1,
        status='failed',
        engine=request['engine'],
        gop_id=spec['gop_id'],
        first=request['first'],
        count=request['count'],
        complete_bytes=None,
        whole_dataset=False,
    )
    try:
        check_sources(request['software_sources'])
        path = Path(request['code_path'])
        if path.stat().st_size != spec['code_file_bytes'] or sha(path) != spec['code_file_sha256']:
            raise ValueError('Decoded code cache changed')
        for family, entry in request['binaries'].items():
            if sha(entry['path']) != entry['sha256']:
                raise ValueError('Trusted author binary changed: ' + family)
        codes = read_code_rows(path, request['first'], request['count'], spec['codes_shape'])
        original_hash = hashlib.sha256(codes.tobytes()).hexdigest()
        times = np.asarray(spec['frame_indices'], dtype=np.float64)
        if (
            len(times) != spec['frames']
            or not np.isfinite(times).all()
            or not np.all(times[1:] > times[:-1])
        ):
            raise ValueError('Frozen GOP frame clock differs')
        left = lambda: max(
            0.001, request['limits']['trial_wall_seconds'] - (time.monotonic() - started)
        )
        stage = time.perf_counter()
        if request['engine'] == 'selector':
            values = codes.astype(np.float32)
            valid = np.ones(values.shape[:2], bool)
            ids = np.arange(request['first'], request['first'] + len(values), dtype='<u4')
            blob, plan = select_field_encoder(
                values,
                times,
                valid,
                EPSILON,
                track_ids=ids,
                organ_labels=None,
                decoder_binaries={k: r['path'] for k, r in request['binaries'].items()},
                profile=request['profile'],
                objective='compact',
                batch_tracks=256,
                max_work_bytes=request['limits']['max_work_bytes'],
                wall_seconds=min(120.0, left()),
                progress=lambda p: write_json(folder / 'selection-progress.json', p),
            )
            public_seconds = time.perf_counter() - stage
            decode_started = time.perf_counter()
            record = decode_archive(
                blob,
                decoder_binaries={k: r['path'] for k, r in request['binaries'].items()},
                max_work_bytes=request['limits']['max_work_bytes'],
                wall_seconds=min(120.0, left()),
            )
            rebuilt, audit = restore_codes(record, request['first'], request['count'], times)
            decode_seconds = time.perf_counter() - decode_started
            row.update(
                selected=plan['selected']['label'],
                plan=plan,
                code_audit=audit,
                public_encode_seconds=public_seconds,
            )
        else:
            blob = encode_control(codes, request['engine'])
            public_seconds = time.perf_counter() - stage
            decode_started = time.perf_counter()
            rebuilt = decode_control(
                blob,
                codes.shape,
                request['engine'],
                max_work_bytes=request['limits']['max_work_bytes'],
            )
            decode_seconds = time.perf_counter() - decode_started
            row.update(selected=request['engine'], public_encode_seconds=public_seconds)
        if not np.array_equal(rebuilt, codes) or rebuilt.tobytes() != codes.tobytes():
            raise ValueError(
                'Nearest-integer restored RGB bytes differ from every original decoded sample'
            )
        if hashlib.sha256(codes.tobytes()).hexdigest() != original_hash:
            raise ValueError('Source code shard was mutated')
        if sha(path) != spec['code_file_sha256']:
            raise ValueError('Decoded cache changed during encoding')
        check_sources(request['software_sources'])
        if len(blob) > MAX_SHARD:
            raise MemoryError('Complete shard exceeds64MiB')
        (folder / 'payload.bin').write_bytes(blob)
        row.update(
            status='pass',
            complete_bytes=len(blob),
            sha256=hashlib.sha256(blob).hexdigest(),
            exact_rgb_bytes=True,
            additional_code_error=0,
            visible_samples=int(codes.shape[0] * codes.shape[1]),
            source_code_sha256=original_hash,
            decode_seconds=decode_seconds,
            verified_encode_seconds=time.perf_counter() - stage,
            error_scope='Every decoded uint8 RGB sample, all GOP-local motion indices, no dropped rows',
        )
    except BaseException as error:
        row.update(
            error_type=type(error).__name__,
            error=str(error)[:4096],
            complete_bytes=None,
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            traceback=traceback.format_exc()[-12000:],
        )
        if getattr(error, 'plan', None) is not None:
            row['failed_plan'] = error.plan
        (folder / 'payload.bin').unlink(missing_ok=True)
    row.update(worker_usage())
    row['wall_seconds'] = time.monotonic() - started
    write_json(folder / 'result.json', row)
    return 0 if row['status'] == 'pass' else 1


def cache_inputs(source, decoded):
    from unified_io import inspect_source

    source = Path(source).resolve()
    decoded = Path(decoded).resolve()
    inventory = load_json(decoded / 'inventory.json')
    cache = load_json(decoded / 'manifest.json')
    if cache.get('status') != 'complete' or cache.get('source_inventory_sha256') != sha(
        decoded / 'inventory.json'
    ):
        raise ValueError('Complete immutable MKV decode cache required')
    if Path(inventory['source_root']).resolve() != source:
        raise ValueError('Cache belongs to a different original source root')
    check_input_files(source, inventory)
    # Validate the format independently, including the fixed per-GOP row/frame scope.
    inspected = inspect_source(
        source,
        step_size=inventory['clock']['step_size'],
        overlap_frames=inventory['clock']['overlap_frames'],
    )
    if inspected['files'] != inventory['files'] or inspected['gops'] != inventory['gops']:
        raise ValueError('Source format inventory differs from the immutable video decode')
    lookup = {g['gop_id']: g for g in inventory['gops']}
    seen = set()
    for spec in cache['gops']:
        gid = spec['gop_id']
        if gid in seen or gid not in lookup:
            raise ValueError('Duplicate or unknown decoded GOP')
        seen.add(gid)
        for key, value in lookup[gid].items():
            if spec.get(key) != value:
                raise ValueError('Decoded GOP semantic identity differs: ' + key)
        path = relative_path(decoded, spec['code_path'])
        if path.stat().st_size != spec['code_file_bytes'] or sha(path) != spec['code_file_sha256']:
            raise ValueError('Decoded code cache hash differs')
    if seen != set(lookup):
        raise ValueError('Decoded GOP cache is incomplete')
    return inventory, cache


def check_cache(decoded, cache, protocol):
    if (
        sha(decoded / 'inventory.json') != protocol['source_inventory_sha256']
        or sha(decoded / 'manifest.json') != protocol['cache_manifest_sha256']
    ):
        raise ValueError('Immutable decode-cache metadata changed')
    for spec in cache['gops']:
        path = relative_path(decoded, spec['code_path'])
        if path.stat().st_size != spec['code_file_bytes'] or sha(path) != spec['code_file_sha256']:
            raise ValueError('Immutable decoded RGB cache changed')


def copy_common(source, bundle, inventory, deadline):
    means = {g['means_mkv'] for g in inventory['gops']}
    records = []
    for row in inventory['files']:
        name = row['relative_path']
        if name in means:
            continue
        if name == MANIFEST or name.split('/')[0] == 'shards':
            raise ValueError('Input conflicts with the new bundle namespace')
        if time.monotonic() > deadline:
            raise TimeoutError('Whole-study deadline during immutable asset copy')
        src = relative_path(source, name)
        dst = relative_path(bundle, name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open('rb') as inp, dst.open('xb') as out:
            shutil.copyfileobj(inp, out, 1 << 20)
        if sha(dst) != row['sha256']:
            raise ValueError('Copied unchanged original asset differs')
        records.append(dict(relative_path=name, bytes=dst.stat().st_size, sha256=row['sha256']))
    return records


def run_case(run, request, index, deadline):
    from trajectory_common.experiment_runtime import execute_worker, supervise_result

    folder = (
        run
        / 'trials'
        / f'{index:04d}-{request["engine"]}-gop{request["spec"]["gop_id"]}-{request["first"]}'
    )
    folder.mkdir(parents=True)
    scratch = folder / 'scratch'
    scratch.mkdir()
    request = dict(request, trial_dir=str(folder))
    write_json(folder / 'request.json', request)

    def monitor():
        if time.monotonic() > deadline:
            raise TimeoutError('Whole-study wall deadline')
        if disk_usage(run) > LIMITS['study_disk_cap_bytes'] - (64 << 20):
            raise MemoryError('Monitored output disk cap/headroom')

    monitor()
    left = min(LIMITS['trial_wall_seconds'], max(0.001, deadline - time.monotonic()))
    execution = execute_worker(
        folder,
        root=Path(__file__).resolve().parent,
        worker_module='compare_selector',
        wall_seconds=left,
        scratch=scratch,
        monitor=monitor,
    )
    has = (folder / 'result.json').is_file()
    row = (
        load_json(folder / 'result.json')
        if has
        else dict(
            status='failed',
            complete_bytes=None,
            error='No final worker result',
            resource_measurement_missing_reason='worker_exited_without_final_result',
        )
    )
    row = supervise_result(
        row, returncode=execution['returncode'], timed_out=execution['timed_out'], has_result=has
    )
    row.update(
        engine=request['engine'],
        gop_id=request['spec']['gop_id'],
        first=request['first'],
        count=request['count'],
        trial_dir=str(folder),
        returncode=execution['returncode'],
        supervisor_timeout=execution['timed_out'],
    )
    if row['status'] == 'pass':
        path = folder / 'payload.bin'
        if (
            not path.is_file()
            or path.stat().st_size != row['complete_bytes']
            or sha(path) != row['sha256']
        ):
            row.update(status='failed', complete_bytes=None, error='Final payload identity differs')
    # Full numerical decisions remain in result.json. Retaining80 copies of
    # those nested plans in a coordinator would defeat the bounded runtime.
    compact = {
        key: value for key, value in row.items() if key not in ('plan', 'failed_plan', 'traceback')
    }
    if has:
        compact['result_path'] = str(folder / 'result.json')
        compact['result_sha256'] = sha(folder / 'result.json')
    plan = row.get('plan', row.get('failed_plan'))
    if isinstance(plan, dict):
        compact['candidate_summary'] = [
            {k: c.get(k) for k in ('label', 'status', 'complete_bytes')}
            for c in plan.get('candidates', [])
        ]
    write_json(folder / 'row.json', compact)
    return compact


def cohort(args):
    project = project_path(args.project_root)
    from trajectory_common.experiment_runtime import install_limits, LOCK

    install_limits(False, limits=LIMITS, parent_cpu_seconds=3600)
    started = time.monotonic()
    deadline = started + LIMITS['study_wall_seconds']
    source = args.source.resolve()
    decoded = args.decoded.resolve()
    run = args.output.resolve()
    if (
        run == source
        or run.is_relative_to(source)
        or source.is_relative_to(run)
        or run == decoded
        or run.is_relative_to(decoded)
    ):
        raise ValueError('New output must be separate from original input and decoded cache')
    inventory, cache = cache_inputs(source, decoded)
    run.mkdir(parents=True, exist_ok=False)
    software = software_sources(project)
    binaries = {}
    for family, path in [('mdz', args.mdz), ('hrtc', args.hrtc)]:
        if path is not None:
            path = path.resolve()
            digest = sha(path)
            if digest != PINS[family]:
                raise ValueError(
                    'Explicit ' + family + ' binary differs from the retained authored reference'
                )
            binaries[family] = dict(path=str(path), sha256=digest, bytes=path.stat().st_size)
    specs = sorted(cache['gops'], key=lambda g: g['gop_id'])
    cases = []
    for spec in specs:
        size = min(args.chunk_rows, 8192, 1048576 // spec['frames'])
        for first in range(0, spec['rows'], size):
            cases.append((spec, first, min(size, spec['rows'] - first)))
    if args.action == 'probe':
        spec = next(g for g in specs if g['gop_id'] == args.gop_id)
        count = min(
            args.count or args.chunk_rows,
            spec['rows'] - args.first,
            8192,
            1048576 // spec['frames'],
        )
        if args.first < 0 or count < 1:
            raise ValueError('Invalid explicitly requested probe shard')
        cases = [(spec, args.first, count)]
    engines = ['selector'] if args.action == 'probe' else list(ENGINES)
    protocol = dict(
        schema=1,
        purpose='Representative shard only; no full-dataset result'
        if args.action == 'probe'
        else 'Complete exact decoded-RGB recompression',
        profile=args.profile,
        float_epsilon=EPSILON,
        rounding='nearest-integer-no-clipping',
        chunk_rows=args.chunk_rows,
        expected_shards=len(cases),
        engines=engines,
        limits=LIMITS,
        source_inventory_sha256=sha(decoded / 'inventory.json'),
        cache_manifest_sha256=sha(decoded / 'manifest.json'),
        clock=inventory['clock'],
        software_sources=software,
        binaries=binaries,
        original_total_bytes=inventory['total_bytes'],
        replaced_xyz_mkv_bytes=inventory['means_mkv_bytes'],
        preserved_common_bytes=inventory['unchanged_bytes'],
        no_retries=True,
        source_root=str(source),
        decoded_root=str(decoded),
    )
    protocol['stop_selector_when_source_byte_bound_reached'] = bool(
        getattr(args, 'stop_when_larger', False)
    )
    if protocol['stop_selector_when_source_byte_bound_reached']:
        protocol['purpose'] += '; optional selector source-byte dominance proof'
    protocol['environment'] = dict(
        python=sys.version,
        python_executable=str(Path(sys.executable).resolve()),
        python_executable_sha256=sha(Path(sys.executable).resolve()),
        platform=platform.platform(),
        machine=platform.machine(),
        packages={
            name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl')
        },
    )
    write_json(run / 'protocol.json', protocol)
    write_json(run / 'input-inventory.json', inventory)
    rows = []
    summaries = []
    stop = None
    os.environ['NUMBA_CACHE_DIR'] = str(run / 'numba-cache')
    lock = LOCK.open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        for engine in engines:
            bundle = run / 'bundles' / engine
            if args.action != 'probe':
                if (
                    disk_usage(run) + inventory['unchanged_bytes'] + (128 << 20)
                    > LIMITS['study_disk_cap_bytes']
                ):
                    stop = 'Insufficient disk headroom before preserving unchanged assets'
                    break
                bundle.mkdir(parents=True)
                copied = copy_common(source, bundle, inventory, deadline)
                if sum(row['bytes'] for row in copied) != inventory['unchanged_bytes']:
                    raise ValueError(
                        'Copied common-byte total differs from the fixed source inventory'
                    )
                write_json(run / (engine + '-copy-audit.json'), copied)
            engine_rows = []
            bundle_gops = {}
            dominance = None
            verified_payload_bytes = 0
            for spec, first, count in cases:
                if time.monotonic() > deadline:
                    stop = 'Whole-study3600-second deadline'
                    break
                request = dict(
                    schema=1,
                    project_root=str(project),
                    spec=spec,
                    first=first,
                    count=count,
                    engine=engine,
                    code_path=str(relative_path(decoded, spec['code_path'])),
                    profile=args.profile,
                    binaries=binaries,
                    limits=LIMITS,
                    software_sources=software,
                )
                try:
                    row = run_case(run, request, len(rows), deadline)
                except (MemoryError, TimeoutError) as error:
                    stop = str(error)
                    break
                rows.append(row)
                engine_rows.append(row)
                if row['status'] == 'pass':
                    verified_payload_bytes += row['complete_bytes']
                if row['status'] == 'pass' and args.action != 'probe':
                    entry = bundle_gops.setdefault(
                        spec['gop_id'],
                        dict(
                            gop_id=spec['gop_id'],
                            rows=spec['rows'],
                            frames=spec['frames'],
                            frame_indices=spec['frame_indices'],
                            meta_files=spec['meta_files'],
                            canonical_npz=spec['canonical_npz'],
                            local_frame_indices=spec['local_frame_indices'],
                            keyframe_index=spec['keyframe_index'],
                            code_payload_sha256=spec['code_payload_sha256'],
                            metadata_sha256=metadata_hash(bundle, spec['meta_files']),
                            shards=[],
                        ),
                    )
                    name = f'shards/gop_{spec["gop_id"]:03d}_{first:08d}.bin'
                    target = relative_path(bundle, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Move only a finalized verified payload; new-output namespaces cannot overwrite inputs.
                    target.write_bytes((Path(row['trial_dir']) / 'payload.bin').read_bytes())
                    if (
                        target.stat().st_size != row['complete_bytes']
                        or sha(target) != row['sha256']
                    ):
                        raise ValueError(
                            'Finalized copied shard changed before its byte count could be used'
                        )
                    entry['shards'].append(
                        dict(
                            first=first,
                            count=count,
                            file=name,
                            bytes=row['complete_bytes'],
                            sha256=row['sha256'],
                        )
                    )
                write_json(
                    run / 'progress.json',
                    dict(
                        status='running',
                        elapsed_seconds=time.monotonic() - started,
                        completed_trials=len(rows),
                        expected_trials=len(cases) * len(engines),
                        last={
                            k: row.get(k)
                            for k in (
                                'engine',
                                'gop_id',
                                'first',
                                'status',
                                'selected',
                                'complete_bytes',
                            )
                        },
                    ),
                )
                print(
                    json.dumps(
                        dict(
                            phase='shard-complete',
                            engine=engine,
                            gop_id=spec['gop_id'],
                            first=first,
                            count=count,
                            status=row['status'],
                            selected=row.get('selected'),
                            complete_bytes=row.get('complete_bytes'),
                            wall_seconds=row.get('wall_seconds'),
                            completed_trials=len(rows),
                            expected_trials=len(cases) * len(engines),
                        ),
                        sort_keys=True,
                    ),
                    flush=True,
                )
                if (
                    engine == 'selector'
                    and getattr(args, 'stop_when_larger', False)
                    and row['status'] == 'pass'
                ):
                    proof = source_byte_bound(
                        inventory['unchanged_bytes'],
                        verified_payload_bytes,
                        inventory['total_bytes'],
                        len(engine_rows),
                        len(cases),
                    )
                    if proof['dominated']:
                        dominance = proof
                        print(
                            json.dumps(
                                dict(phase='selector-source-byte-bound', **proof), sort_keys=True
                            ),
                            flush=True,
                        )
                        break
            complete = (
                len(engine_rows) == len(cases)
                and all(r['status'] == 'pass' for r in engine_rows)
                and stop is None
                and dominance is None
            )
            record = dict(
                engine=engine,
                status='complete' if complete else 'incomplete',
                passing=sum(r['status'] == 'pass' for r in engine_rows),
                expected_shards=len(cases),
                complete_bytes=None,
                additional_code_error=0 if complete else None,
                position_payload_bytes=sum(r['complete_bytes'] for r in engine_rows)
                if complete
                else None,
                verified_encode_seconds=sum(
                    r.get('verified_encode_seconds', 0) for r in engine_rows
                ),
                independent_decode_seconds=sum(r.get('decode_seconds', 0) for r in engine_rows),
                selected_histogram={
                    key: sum(r.get('selected') == key for r in engine_rows)
                    for key in sorted({r.get('selected', 'failed') for r in engine_rows})
                },
            )
            if dominance is not None:
                record.update(
                    status='dominated-by-source-byte-bound',
                    complete_bytes=None,
                    package_ratio=None,
                    package_saved_bytes=None,
                    package_saving_fraction=None,
                    position_payload_bytes=None,
                    position_package_bytes=None,
                    position_saving_fraction=None,
                    additional_code_error=None,
                    dominance_proof=dominance,
                    lower_bound_bytes=dominance['lower_bound_bytes'],
                    processed_shards=len(engine_rows),
                    remaining_shards=len(cases) - len(engine_rows),
                    partial_verified_payload_bytes=verified_payload_bytes,
                    full_selector_coverage_certified=False,
                    timing_scope='Processed verified shards only',
                )
            if complete and args.action != 'probe':
                check_input_files(source, inventory)
                check_cache(decoded, cache, protocol)
                check_sources(software)
                used = {
                    family: binaries[family]['sha256']
                    for family in binaries
                    if any(
                        (
                            r.get('selected', '').startswith('mdz')
                            if family == 'mdz'
                            else r.get('selected') == 'hrtc'
                        )
                        for r in engine_rows
                    )
                }
                canonical = specs[0]['canonical_npz']
                manifest = dict(
                    schema=1,
                    kind=KIND,
                    engine=engine,
                    code_dtype='|u1',
                    float_epsilon=EPSILON,
                    rounding='nearest-integer-no-clipping',
                    clock=inventory['clock'],
                    cross_gop_identity='none; row identity is (gop_id,dynamic-row-index)',
                    canonical_npz_sha256=sha(relative_path(bundle, canonical)),
                    decoder_binaries=used,
                    gops=[bundle_gops[g['gop_id']] for g in specs],
                )
                validate_manifest(manifest)
                (bundle / MANIFEST).write_bytes(json_bytes(manifest))
                size = disk_usage(bundle)
                record.update(
                    complete_bytes=size,
                    bundle=str(bundle),
                    manifest_bytes=(bundle / MANIFEST).stat().st_size,
                    original_total_bytes=inventory['total_bytes'],
                    preserved_common_bytes=inventory['unchanged_bytes'],
                    original_position_movie_bytes=inventory['means_mkv_bytes'],
                    package_saved_bytes=inventory['total_bytes'] - size,
                    package_ratio=inventory['total_bytes'] / size,
                    package_saving_fraction=1 - size / inventory['total_bytes'],
                )
                record.update(
                    original_position_bytes=inventory['means_mkv_bytes']
                    + inventory['xyz_meta_bytes'],
                    position_package_bytes=record['position_payload_bytes']
                    + record['manifest_bytes']
                    + inventory['xyz_meta_bytes'],
                    xyz_metadata_bytes=inventory['xyz_meta_bytes'],
                )
                record['position_saving_fraction'] = (
                    1 - record['position_package_bytes'] / record['original_position_bytes']
                )
                if (
                    size
                    != inventory['unchanged_bytes']
                    + record['position_payload_bytes']
                    + record['manifest_bytes']
                ):
                    raise ValueError('Complete bundle contains missing or unaccounted files')
            summaries.append(record)
            if stop:
                break
        unchanged = True
        try:
            check_input_files(source, inventory)
            check_cache(decoded, cache, protocol)
            check_sources(software)
        except Exception as error:
            unchanged = False
            stop = str(error)
        if not unchanged:
            for item in summaries:
                item.update(
                    status='failed-input-or-code-change',
                    complete_bytes=None,
                    package_saved_bytes=None,
                    package_ratio=None,
                    package_saving_fraction=None,
                    position_payload_bytes=None,
                    position_package_bytes=None,
                    position_saving_fraction=None,
                    additional_code_error=None,
                )
            for engine in engines:
                (run / 'bundles' / engine / MANIFEST).unlink(missing_ok=True)
        all_shards = (
            unchanged
            and len(rows) == len(cases) * len(engines)
            and all(r['status'] == 'pass' for r in rows)
        )
        flags = resolution_flags(summaries, len(engines))
        all_engines = flags['all_engines_complete']
        status = (
            ('probe-complete' if all_shards and not stop else 'probe-failed')
            if args.action == 'probe'
            else (
                'complete'
                if all_engines and not stop
                else 'resolved'
                if flags['all_comparisons_resolved'] and not stop
                else 'incomplete'
            )
        )
        result = dict(
            schema=1,
            status=status,
            whole_dataset=args.action != 'probe' and all_engines,
            whole_dataset_requested=args.action != 'probe',
            source_unchanged=unchanged,
            stop_reason=stop,
            elapsed_seconds=time.monotonic() - started,
            source_files_touched=False,
            original_total_bytes=inventory['total_bytes'],
            replaced_xyz_mkv_bytes=inventory['means_mkv_bytes'],
            unchanged_common_bytes=inventory['unchanged_bytes'],
            expected_trials=len(cases) * len(engines),
            all_requested_shards_passed=all_shards,
            **flags,
            recorded_trials=len(rows),
            summaries=summaries,
            rows=rows,
            interpretation='Exact equality to decoded HEVC RGB codes; this does not reverse the original HEVC loss or refit PLAS',
            compressed_storage_scope='All copied non-XYZ-video original files plus every new shard and minimal manifest; caches/logs excluded',
            missing_total_rule='Any missing/failed shard leaves that complete package size null; no passing subset or automatic budget rescue',
        )
        write_json(run / 'summary.json', result)
        return result
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == '--worker':
        return worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('probe', 'run'):
        p = sub.add_parser(action)
        p.add_argument('--source', type=Path, required=True)
        p.add_argument('--decoded', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--project-root', type=Path)
        p.add_argument('--mdz', type=Path)
        p.add_argument('--hrtc', type=Path)
        p.add_argument('--profile', choices=('quick', 'balanced', 'thorough'), default='balanced')
        p.add_argument('--chunk-rows', type=int, default=8192)
        if action == 'run':
            p.add_argument(
                '--stop-when-larger',
                action='store_true',
                help='Default off: stop only selector after its verified independent-shard byte bound cannot beat the original package; controls still run fully',
            )
        if action == 'probe':
            p.add_argument('--gop-id', type=int, default=0)
            p.add_argument('--first', type=int, default=0)
            p.add_argument('--count', type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.chunk_rows <= 8192:
        parser.error('chunk-rows must be in1..8192')
    result = cohort(args)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ('status', 'whole_dataset', 'elapsed_seconds', 'recorded_trials')
            },
            sort_keys=True,
        )
    )
    return 0 if result['status'] in ('complete', 'probe-complete', 'resolved') else 1


if __name__ == '__main__':
    raise SystemExit(main())
