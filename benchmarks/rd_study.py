"""Fresh rate-distortion measurements for every series on a fixed set of fields.

One case is one field, one series and one setting. Each case runs a verified
encode in its own bounded process and then a cold, source-free decode in a
second process; the decoder sees the original arrays only after its timer has
stopped. Nothing is reused from an earlier study: every archive is produced by
the checked-out encoders, which are snapshotted and hash-bound before the
first case. This controller imports no numerical implementation.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time
import zipfile

from trajectory_common.study_runtime import (
    THREADS,
    disk_bytes,
    dump,
    environment,
    load,
    pin,
    sha,
    verify_files,
    verify_study_binding,
)
from trajectory_common.catalogue import DEFAULT_PROFILES
from trajectory_common.source_inventory import source_paths

ROOT = Path(__file__).resolve().parents[1]
SOURCE_OPTIONS = dict(
    files=(
        'benchmarks/__init__.py',
        'benchmarks/field_audit.py',
        'benchmarks/rd_study.py',
        'benchmarks/rd_worker.py',
    ),
    asset_directories=('LICENSES',),
)

# Maximum-error ceilings. Meshes scale with the initial-frame bounding-box
# diagonal D0; the GrowFields bake has strict ceilings in source units.
STRICT_MESH_RATIOS = (0.0001, 0.0002, 0.0005, 0.00075, 0.001)
STRICT_GROW_EPSILONS = (0.125, 0.25, 0.5, 1.0, 2.0)
COARSE_RATIOS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
MIDDLE, LOOSEST = 2, 4
VIDEO_CRFS = (None, 0, 8, 16, 24, 32)
FIELD_COUNTS = dict(growfields=1, cloth=6, dt4d=6)
MESH = ('cloth', 'dt4d')
EVERY = ('growfields',) + MESH

# The four members of the first published study. Comparisons that add a
# member to them name it explicitly.
FOUR_MEMBER_OPTIONS = dict(
    model_profile='lattice',
    ordering_profile='morton',
    combined_profile='morton-lattice',
    model_storage='auto-bitplanes',
)
# The selectors are the shipped defaults: the staged mesh selector and the
# observed-field selector, each with the profile it runs when none is named.
# Neither needs an installed program. The staged selection has 150 s of the
# 180 s a trial is allowed; the rest is its fresh decode and the audit.
MESH_SELECTOR_PROFILE = DEFAULT_PROFILES['mesh-staged']
POINT_SELECTOR_PROFILE = DEFAULT_PROFILES['observed-field']
MESH_SELECTOR_WALL_SECONDS = 150.0


def _author(module, binary, **options):
    return dict(encoder='author-mesh', module=module, binary=binary, options=options)


def _staged(label):
    return dict(encoder='staged-mesh', candidate=label)


def _native(storage_layout):
    return dict(
        encoder='native-mesh', method='greedy-mixed', options=dict(storage_layout=storage_layout)
    )


def _video(layout):
    return dict(
        encoder='hevc-native',
        options=dict(bit_depth=8, sample_layout=layout),
        settings='crf',
        gpu=True,
        binaries=('hevc',),
    )


# series name -> (datasets, definition). Order is the execution order.
SERIES = {
    'selector': (
        EVERY,
        dict(encoder='selector', settings='strict+coarse'),
    ),
    # Single pipelines of the mesh selector, each run on its own.
    # The linear base at its computed rank, run on its own: the profile fast.
    'sparse-spectrum': (MESH, _staged('basis+sparse')),
    'sparse-basis': (MESH, _staged('basis64+sparse')),
    'sparse-rig': (MESH, _staged('rig64+basis64+sparse')),
    'mdz': (MESH, _author('reference_mdz', 'mdz', profile='adp-full')),
    'mdz-morton': (MESH, _author('reference_mdz_ordered', 'mdz', profile='morton')),
    'mdz-lattice': (
        MESH,
        _author('reference_mdz_models', 'mdz', profile='lattice', model_storage='auto-bitplanes'),
    ),
    'mdz-combined': (
        MESH,
        _author(
            'reference_mdz_ordered_models',
            'mdz',
            profile='morton-lattice',
            model_storage='auto-bitplanes',
        ),
    ),
    'mdz-basis': (
        MESH,
        _author('reference_mdz_models', 'mdz', profile='basis64', model_storage='auto-bitplanes'),
    ),
    'mdz-rig': (
        MESH,
        _author(
            'reference_mdz_models', 'mdz', profile='rig64-basis64', model_storage='auto-bitplanes'
        ),
    ),
    'hrtc': (EVERY, _author('reference_hrtc', 'hrtc', profile='qp25')),
    'pfpl': (MESH, _author('reference_pfpl', 'pfpl', profile='abs-serial')),
    'sperr': (MESH, _author('reference_sperr', 'sperr', profile='planes-tn')),
    'sperr-lattice': (
        MESH,
        _author('reference_sperr_models', 'sperr', profile='lattice', ordering_profile='morton'),
    ),
    'mixpiece': (MESH, _author('reference_mixpiece', 'mixpiece', profile='flat-nt')),
    'native-auto': (MESH, _native('auto')),
    'native-bitplanes': (MESH, _native('auto-bitplanes')),
    'native-temporal': (
        ('growfields',),
        dict(encoder='observed-candidate', candidate='native-temporal'),
    ),
    'hevc8-gray': (EVERY, _video('gray')),
    'hevc8-rgb': (EVERY, _video('rgb')),
    'hevc12-lossless': (
        EVERY,
        dict(
            encoder='hevc-native',
            options=dict(bit_depth=12, sample_layout='gray'),
            settings='loosest',
            gpu=True,
            binaries=('hevc',),
        ),
    ),
    'hevc-byteplanes-v4': (
        EVERY,
        dict(encoder='hevc-byteplanes', settings='middle', gpu=True, binaries=('hevc',)),
    ),
}
# On the observed GrowFields field the HRTC series is the observed-field candidate.
GROWFIELDS_OVERRIDES = {'hrtc': dict(encoder='observed-candidate', candidate='hrtc')}

BINARY_NAMES = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece', 'hevc')
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=256 << 20,
    parent_hard_address_space_bytes=8 << 30,
    worker_soft_address_space_bytes=2 << 30,
    worker_hard_address_space_bytes=2 << 30,
    gpu_worker_hard_address_space_bytes=8 << 30,
    author_child_address_space_bytes=768 << 20,
    gpu_helper_hard_address_space_bytes=8 << 30,
    gpu_torch_allocator_bytes=512 << 20,
    max_work_bytes=256 << 20,
    trial_cpu_upper_bound_seconds=180,
    trial_wall_seconds=180,
    transient_disk_reserve_bytes=128 << 20,
)
MAX_DISK_ENTRIES = 100_000
FIELD_KEYS = (
    'dataset',
    'sample_id',
    'input_files',
    'semantic_files',
    'source_shape',
    'source_dtype',
    'visibility',
    'record_scope',
    'topology',
    'initial_bbox_diagonal',
)


def definition(series, dataset):
    """The frozen encoder definition of one series on one dataset."""
    datasets, base = SERIES[series]
    if dataset not in datasets:
        raise ValueError(series + ' is not defined for ' + dataset)
    result = dict(base)
    if dataset == 'growfields':
        result.update(GROWFIELDS_OVERRIDES.get(series, {}))
    if 'binary' in result:
        result.setdefault('binaries', (result['binary'],))
    if result['encoder'] == 'observed-candidate' and result['candidate'] == 'hrtc':
        result['binaries'] = ('hrtc',)
    result.setdefault('binaries', ())
    result.setdefault('settings', 'strict')
    result.setdefault('gpu', False)
    return result


def settings(kind, dataset, d0):
    """Ordered ``(label, epsilon, mode, value)`` ceilings for one field."""
    if isinstance(d0, bool) or not isinstance(d0, (int, float)) or not 0 < d0 < math.inf:
        raise ValueError('Finite positive initial bounding-box diagonal required')

    def strict(index):
        if dataset == 'growfields':
            value = STRICT_GROW_EPSILONS[index]
            return ('strict-' + str(index), value, 'absolute', value)
        value = STRICT_MESH_RATIOS[index]
        return ('strict-' + str(index), value * d0, 'bbox-diagonal-ratio', value)

    if kind == 'strict':
        return [strict(i) for i in range(len(STRICT_MESH_RATIOS))]
    if kind == 'strict+coarse':
        return [strict(i) for i in range(len(STRICT_MESH_RATIOS))] + [
            ('coarse-' + repr(r), r * d0, 'bbox-diagonal-ratio', r) for r in COARSE_RATIOS
        ]
    if kind == 'middle':
        return [strict(MIDDLE)]
    if kind == 'loosest':
        return [strict(LOOSEST)]
    if kind == 'crf':
        # The 8-bit quantizer does not depend on epsilon; the worker accepts
        # under a loose source-derived ceiling and reports the measured error.
        return [
            (
                'crf-' + ('lossless' if crf is None else str(crf)),
                None,
                'source-peak-exploration',
                crf,
            )
            for crf in VIDEO_CRFS
        ]
    raise ValueError('Unknown setting family: ' + str(kind))


def validate_fields(fields):
    if not isinstance(fields, list) or any(not isinstance(f, dict) for f in fields):
        raise ValueError('Fields must be a list of field descriptions')
    keys = [(f.get('dataset'), f.get('sample_id')) for f in fields]
    if len(set(keys)) != len(keys) or any(not all(isinstance(k, str) for k in key) for key in keys):
        raise ValueError('Each field needs a unique dataset and sample_id')
    for field in fields:
        if any(name not in field for name in FIELD_KEYS) or field['dataset'] not in FIELD_COUNTS:
            raise ValueError('Incomplete field description: ' + str(field.get('sample_id')))
        if field['record_scope'] != ('observed' if field['dataset'] == 'growfields' else 'mesh'):
            raise ValueError('Field record scope differs from its dataset')
    return fields


def prepare_cases(fields, series=None):
    """Every field, series and setting, in series order then setting then field."""
    validate_fields(fields)
    chosen = list(SERIES) if series is None else list(series)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in SERIES for s in chosen):
        raise ValueError('Unknown or repeated series')
    cases = []
    for name in chosen:
        members = [f for f in fields if f['dataset'] in SERIES[name][0]]
        labels = []
        for field in members:
            for item in settings(
                definition(name, field['dataset'])['settings'],
                field['dataset'],
                field['initial_bbox_diagonal'],
            ):
                if item[0] not in labels:
                    labels.append(item[0])
        for label in labels:
            for field in members:
                spec = definition(name, field['dataset'])
                chosen_setting = [
                    s
                    for s in settings(
                        spec['settings'], field['dataset'], field['initial_bbox_diagonal']
                    )
                    if s[0] == label
                ]
                if not chosen_setting:
                    continue
                _, epsilon, mode, value = chosen_setting[0]
                case = {key: field[key] for key in FIELD_KEYS}
                case.update(
                    case_id='-'.join((name, label, field['dataset'], field['sample_id'])),
                    series=name,
                    setting=label,
                    epsilon=epsilon,
                    epsilon_mode=mode,
                    epsilon_setting=value,
                    definition={
                        k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()
                    },
                )
                cases.append(case)
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Case identities are not unique')
    return cases


def aggregate(rows):
    """One point per dataset, series and setting; incomplete groups carry no bytes."""
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['series'], row['setting']), []).append(row)
    points = []
    for (dataset, series, setting), group in groups.items():
        complete = len(group) == FIELD_COUNTS[dataset] and all(r['status'] == 'pass' for r in group)
        point = dict(
            dataset=dataset,
            series=series,
            setting=setting,
            fields=len(group),
            passed_fields=sum(r['status'] == 'pass' for r in group),
            complete=complete,
        )
        if complete:
            samples = sum(r['visible_samples'] for r in group)
            size = sum(r['complete_bytes'] for r in group)
            mse = sum(r['visible_samples'] * r['normalized_mse'] for r in group) / samples
            point.update(
                complete_bytes=size,
                visible_samples=samples,
                rate_bits_per_observed_XYZ=8 * size / samples,
                rms_percent_D0=100 * math.sqrt(mse),
                max_error_percent_D0=max(
                    100 * r['max_error'] / r['initial_bbox_diagonal'] for r in group
                ),
                verified_encode_seconds=sum(r['verified_encode_seconds'] for r in group),
                sourcefree_decode_seconds=sum(r['sourcefree_decode_seconds'] for r in group),
            )
        points.append(point)
    return points


POINT_COLUMNS = (
    'dataset',
    'series',
    'setting',
    'fields',
    'passed_fields',
    'complete',
    'complete_bytes',
    'visible_samples',
    'rate_bits_per_observed_XYZ',
    'rms_percent_D0',
    'max_error_percent_D0',
    'verified_encode_seconds',
    'sourcefree_decode_seconds',
)


def write_points(path, points):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=POINT_COLUMNS)
        writer.writeheader()
        for point in points:
            writer.writerow({k: point.get(k, '') for k in POINT_COLUMNS})


def verify_binding(protocol, out, case=None, *, protocol_sha256):
    verify_study_binding(
        protocol, out, protocol_sha256=protocol_sha256, source_options=SOURCE_OPTIONS
    )
    verify_files(case['input_files'].values() if case else protocol['input_files'])
    verify_files([protocol['fields'], protocol['environment']['executable']])
    verify_files(list(protocol['binaries'].values()))
    if protocol['plas_python'] is not None:
        verify_files([protocol['plas_python']])
    verify_files([r['metadata'] for r in protocol['environment']['distributions'].values()])


def _binaries(values):
    result = {}
    for item in values or ():
        name, separator, path = item.partition('=')
        if not separator or name not in BINARY_NAMES or name in result or not path:
            raise ValueError('Binaries are NAME=PATH with NAME in ' + ', '.join(BINARY_NAMES))
        result[name] = pin(path)
        if not os.access(result[name]['path'], os.X_OK):
            raise ValueError('Binary is not executable: ' + name)
    return result


def prepare(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Fresh output required')
    if out == ROOT or out.is_relative_to(ROOT) or ROOT.is_relative_to(out):
        raise ValueError('Output must be disjoint from the source tree')
    fields_pin = pin(args.fields)
    fields = load(fields_pin['path'])
    cases = prepare_cases(fields, args.series)
    inputs = {v['path']: v for c in cases for v in c['input_files'].values()}
    verify_files(inputs.values())
    if any(out.is_relative_to(Path(r['path']).resolve().parent) for r in inputs.values()):
        raise ValueError('Output must be separate from every source field')
    binaries = _binaries(args.binary)
    needed = {name for c in cases for name in c['definition']['binaries']}
    if needed - set(binaries):
        raise ValueError('Missing binaries: ' + ', '.join(sorted(needed - set(binaries))))
    gpu = any(c['definition']['gpu'] for c in cases)
    if gpu and args.plas_python is None:
        raise ValueError('GPU series need --plas-python (a CUDA PyTorch with upstream PLAS)')
    # Keep the interpreter path as given: resolving a virtual-environment
    # launcher would lose its site-packages.
    plas_python = None
    if gpu:
        plas_python = dict(pin(args.plas_python), path=str(Path(args.plas_python).absolute()))
    paths = source_paths(ROOT, **SOURCE_OPTIONS)
    out.mkdir(parents=True)
    sources = {}
    for name, path in paths.items():
        target = out / 'runtime' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        sources[name] = sha(target)
        target.chmod(0o444)
    manifest = dict(
        schema=1,
        cases=cases,
        series=[c for c in SERIES if any(case['series'] == c for case in cases)],
        strict_mesh_ratios=STRICT_MESH_RATIOS,
        strict_growfields_epsilons=STRICT_GROW_EPSILONS,
        coarse_ratios=COARSE_RATIOS,
        video_crfs=VIDEO_CRFS,
        mesh_selector_profile=MESH_SELECTOR_PROFILE,
        mesh_selector_wall_seconds=MESH_SELECTOR_WALL_SECONDS,
        point_selector_profile=POINT_SELECTOR_PROFILE,
        ordering='series in declared order, then setting, then field; serial encode then cold decode',
    )
    dump(out / 'manifest.json', manifest)
    with zipfile.ZipFile(out / 'measured-source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in sources:
            z.write(out / 'runtime' / name, name)
        z.write(out / 'manifest.json', 'manifest.json')
    protocol = dict(
        schema=1,
        measurement_root=str(out),
        original_product=str(ROOT),
        limits=LIMITS,
        study_wall_seconds=args.study_hours * 3600.0,
        study_disk_cap_bytes=args.disk_gib << 30,
        fields=fields_pin,
        input_files=list(inputs.values()),
        binaries=binaries,
        plas_python=plas_python,
        source_sha256=sources,
        source_zip_sha256=sha(out / 'measured-source.zip'),
        manifest_sha256=sha(out / 'manifest.json'),
        environment=environment(),
        expected_cases=len(cases),
        encode_repetitions=1,
        decode_repetitions=1,
        warmups=0,
        no_retries=True,
        numerical_threads=1,
        parallel_cases=1,
        timing_scope='E is one verified encode including its fresh decode and source audit; D is one cold source-free decode in a separate process',
        numba_cache_scope='result-owned cache/numba; first compilation falls inside the first timed encode',
    )
    dump(out / 'protocol.json', protocol)
    return protocol


def execute_phase(out, protocol, case, index, phase, deadline, encode=None, *, protocol_sha256):
    from trajectory_common.experiment_runtime import execute_worker, supervise_result

    verify_binding(protocol, out, case, protocol_sha256=protocol_sha256)
    folder = out / 'trials' / f'{index:04d}-{case["case_id"]}-{phase}'
    folder.mkdir(parents=True)
    scratch = folder / 'scratch'
    scratch.mkdir()
    allowance = min(float(LIMITS['trial_wall_seconds']), max(0.001, deadline - time.monotonic()))
    request = dict(
        schema=1,
        case=case,
        phase=phase,
        trial_dir=str(folder),
        measurement_root=str(out),
        protocol_sha256=protocol_sha256,
        limits=LIMITS,
        phase_wall_seconds=allowance,
    )
    if encode:
        request.update(
            archive_path=encode['archive_path'],
            archive_sha256=encode['archive_sha256'],
            encode_decoded_sha256=encode['decoded_sha256'],
            acceptance_epsilon=encode['acceptance_epsilon'],
        )
    dump(folder / 'request.json', request)

    def monitor():
        if time.monotonic() >= deadline:
            raise TimeoutError('Whole-study deadline')
        if (
            disk_bytes(out, max_entries=MAX_DISK_ENTRIES) + LIMITS['transient_disk_reserve_bytes']
            > protocol['study_disk_cap_bytes']
        ):
            raise MemoryError('Study disk cap including transient reserve')

    monitor()
    execution = execute_worker(
        folder,
        root=out / 'runtime',
        worker_module='benchmarks.rd_worker',
        wall_seconds=allowance,
        scratch=scratch,
    )
    monitor()
    has = (folder / 'result.json').is_file()
    row = (
        load(folder / 'result.json')
        if has
        else dict(status='failed', complete_bytes=None, error='No worker result')
    )
    row = supervise_result(
        row, returncode=execution['returncode'], timed_out=execution['timed_out'], has_result=has
    )
    row.update(
        process_returncode=execution['returncode'], supervisor_timeout=execution['timed_out']
    )
    if row['status'] == 'pass' and phase == 'encode':
        path = folder / 'archive.trc'
        if (
            not path.is_file()
            or path.stat().st_size != row['complete_bytes']
            or sha(path) != row['archive_sha256']
        ):
            row.update(status='failed', complete_bytes=None, error='Accepted packet changed')
        else:
            row['archive_path'] = str(path)
    shutil.rmtree(scratch, ignore_errors=True)
    return {k: v for k, v in row.items() if k not in ('metrics', 'traceback', 'imported_sources')}


def combine(case, encode=None, decode=None):
    passed = bool(encode and decode and encode['status'] == decode['status'] == 'pass')
    if passed and encode['decoded_sha256'] != decode['decoded_sha256']:
        raise ValueError('Cold decoder differs from the encoder witness')
    quality = decode['independent_audit'] if passed else {}
    samples = case['visibility']['visible_samples']
    d0 = case['initial_bbox_diagonal']
    failed = next((p for p in (encode, decode) if p and p['status'] != 'pass'), None)
    return dict(
        case_id=case['case_id'],
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        series=case['series'],
        setting=case['setting'],
        epsilon=encode.get('acceptance_epsilon') if encode else case['epsilon'],
        epsilon_mode=case['epsilon_mode'],
        epsilon_setting=case['epsilon_setting'],
        visible_samples=samples,
        initial_bbox_diagonal=d0,
        status='pass' if passed else failed['status'] if failed else 'incomplete',
        error=None if passed else (failed or {}).get('error'),
        complete_bytes=encode['complete_bytes'] if passed else None,
        archive_kind=encode.get('archive_kind') if passed else None,
        archive_sha256=encode.get('archive_sha256') if passed else None,
        archive_path=encode.get('archive_path') if passed else None,
        decoded_sha256=decode.get('decoded_sha256') if passed else None,
        selected=encode.get('selected') if passed else None,
        rms_error=quality.get('rms_error'),
        max_error=quality.get('max_error'),
        normalized_mse=(quality['rms_error'] / d0) ** 2 if passed else None,
        bits_per_observed_position=8 * encode['complete_bytes'] / samples if passed else None,
        verified_encode_seconds=encode.get('verified_encode_seconds') if passed else None,
        sourcefree_decode_seconds=decode.get('decode_seconds') if passed else None,
        encode=encode,
        decode=decode,
    )


def run(args):
    from trajectory_common.experiment_runtime import install_limits

    install_limits(False, limits=LIMITS, parent_cpu_seconds=max(600, int(args.study_hours * 360)))
    for name in THREADS:
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    lock = open('/tmp/trajectory-baseline-one-build.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = prepare(args)
    out = args.output.resolve()
    digest = sha(out / 'protocol.json')
    cases = load(out / 'manifest.json')['cases']
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'cache/numba')
    started = time.monotonic()
    deadline = started + protocol['study_wall_seconds']
    rows = []
    summary = dict(
        schema=1,
        status='running',
        expected_cases=len(cases),
        protocol_sha256=digest,
        rows=rows,
        all_cases_passed=False,
        no_retries=True,
    )

    def checkpoint():
        summary.update(
            recorded_cases=len(rows),
            passed_cases=sum(r['status'] == 'pass' for r in rows),
            elapsed_seconds=time.monotonic() - started,
            points=aggregate(rows),
        )
        dump(out / 'summary.json', summary)

    checkpoint()
    try:
        for index, case in enumerate(cases):
            if time.monotonic() >= deadline:
                raise TimeoutError('Whole-study deadline')
            encode = execute_phase(
                out, protocol, case, index, 'encode', deadline, protocol_sha256=digest
            )
            decode = None
            if encode['status'] == 'pass':
                decode = execute_phase(
                    out, protocol, case, index, 'decode', deadline, encode, protocol_sha256=digest
                )
            rows.append(combine(case, encode, decode))
            checkpoint()
            print(
                json.dumps(
                    dict(
                        completed_cases=len(rows),
                        expected_cases=len(cases),
                        case_id=case['case_id'],
                        status=rows[-1]['status'],
                        complete_bytes=rows[-1]['complete_bytes'],
                    )
                ),
                flush=True,
            )
            if encode.get('error') == 'No worker result':
                raise ValueError('Worker infrastructure failure')
        verify_binding(protocol, out, protocol_sha256=digest)
        summary.update(
            status='complete',
            source_inputs_binaries_unchanged=True,
            all_cases_passed=all(r['status'] == 'pass' for r in rows),
        )
    except BaseException as error:
        summary.update(status='failed', error_type=type(error).__name__, error=str(error))
        checkpoint()
        write_points(out / 'points.csv', summary['points'])
        raise
    checkpoint()
    write_points(out / 'points.csv', summary['points'])
    return {
        k: summary[k]
        for k in ('status', 'recorded_cases', 'passed_cases', 'all_cases_passed', 'elapsed_seconds')
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('run', 'preflight'))
    p.add_argument('--fields', type=Path, required=True, help='JSON list of field descriptions')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--series', type=lambda v: v.split(','), help='comma-separated subset')
    p.add_argument('--binary', action='append', help='NAME=PATH, repeated')
    p.add_argument('--plas-python', type=Path)
    p.add_argument('--study-hours', type=float, default=8.0)
    p.add_argument('--disk-gib', type=int, default=16)
    args = p.parse_args(argv)
    if not 0 < args.study_hours <= 48 or not 1 <= args.disk_gib <= 256:
        p.error('study hours must be in (0,48] and disk in [1,256] GiB')
    if args.command == 'preflight':
        cases = prepare_cases(load(args.fields), args.series)
        counts = {}
        for case in cases:
            counts[case['series']] = counts.get(case['series'], 0) + 1
        result = dict(status='pass', cases=len(cases), by_series=counts, numerical_imports=False)
    else:
        result = run(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
