"""Fixed GPU-free shipped-selector extension at eight coarser error ceilings.

This is curve context for the separate native8 experiment, not a new selector
or a search for favorable tolerances. No numerical implementations load here.
"""

from __future__ import annotations
import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import zipfile

from trajectory_common.study_runtime import (
    sha,
    load,
    dump,
    pin,
    verify_files,
    disk_bytes,
    environment,
    THREADS,
    verify_study_binding,
)
from trajectory_common.source_inventory import source_paths

ROOT = Path(__file__).resolve().parents[1]
SOURCE_OPTIONS = dict(
    files=(
        'benchmarks/__init__.py',
        'benchmarks/field_audit.py',
        'benchmarks/hevc_coarse_study.py',
        'benchmarks/hevc_coarse_worker.py',
    ),
    asset_directories=('LICENSES',),
)
RATIOS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
GRID_CHOICES = ('coarse', 'unified-rd')
STRICT_GROW_EPSILONS = (0.125, 0.25, 0.5, 1.0, 2.0)
STRICT_MESH_RATIOS = (0.0001, 0.0002, 0.0005, 0.00075, 0.001)
MESH_OPTIONS = dict(
    model_profile='lattice',
    ordering_profile='morton',
    combined_profile='morton-lattice',
    model_storage='auto-bitplanes',
)
MESH_ENCODER_WALL_SECONDS = 88.0
SOURCEFREE_DECODE_WALL_SECONDS = 86.0
PINS = dict(
    mdz='2921d87f40e95c4c9e7dea43b03e1173723eff5bf48a6fa695f680a17707cfb3',
    hrtc='53c9fda9902b196233a9c8f5ff38a6ead6e8f28238057e799ba88f5ec148cbee',
)
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=256 << 20,
    parent_hard_address_space_bytes=2 << 30,
    worker_soft_address_space_bytes=2 << 30,
    worker_hard_address_space_bytes=2 << 30,
    author_child_address_space_bytes=768 << 20,
    max_work_bytes=256 << 20,
    trial_cpu_upper_bound_seconds=180,
    trial_wall_seconds=180,
    case_wall_seconds=180,
    study_wall_seconds=3600,
    study_disk_cap_bytes=2 << 30,
    transient_disk_reserve_bytes=128 << 20,
)


def grid_spec(grid='coarse'):
    """Describe fixed dataset-specific bounds without numerical implementations."""
    if grid not in GRID_CHOICES:
        raise ValueError('Unknown fixed error grid: ' + str(grid))
    groups = []
    if grid == 'unified-rd':
        for index, (absolute, ratio) in enumerate(zip(STRICT_GROW_EPSILONS, STRICT_MESH_RATIOS)):
            groups.append(
                dict(
                    cohort_id='strict',
                    ceiling_index=index,
                    growfields=dict(mode='absolute', value=absolute),
                    mesh=dict(mode='bbox-diagonal-ratio', value=ratio),
                )
            )
    for index, ratio in enumerate(RATIOS):
        groups.append(
            dict(
                cohort_id='coarse',
                ceiling_index=index,
                growfields=dict(mode='bbox-diagonal-ratio', value=ratio),
                mesh=dict(mode='bbox-diagonal-ratio', value=ratio),
            )
        )
    return dict(
        grid=grid,
        expected_cases=13 * len(groups),
        expected_fields_per_dataset=dict(growfields=1, cloth=6, dt4d=6),
        ceiling_groups=groups,
        ordering='Bound groups in listed order, then original field order; serial E and source-free D',
    )


def _case_settings(field, group, grid):
    bound = group['growfields' if field['dataset'] == 'growfields' else 'mesh']
    d0 = field['initial_bbox_diagonal']
    if isinstance(d0, bool) or not isinstance(d0, (int, float)) or not math.isfinite(d0) or d0 <= 0:
        raise ValueError('Finite positive original bbox diagonal required')
    epsilon = bound['value'] if bound['mode'] == 'absolute' else bound['value'] * d0
    cohort, index = group['cohort_id'], group['ceiling_index']
    suffix = repr(bound['value']) if cohort == 'coarse' else str(index)
    return dict(
        grid=grid,
        cohort_id=cohort,
        ceiling_index=index,
        epsilon_mode=bound['mode'],
        epsilon_setting=bound['value'],
        case_id=cohort + '-' + suffix + '-' + field['dataset'] + '-' + field['sample_id'],
        variant_id='shipped-selector-' + suffix
        if cohort == 'coarse'
        else 'shipped-selector-strict-' + suffix,
        epsilon=epsilon,
        epsilon_ratio=bound['value'] if bound['mode'] == 'bbox-diagonal-ratio' else epsilon / d0,
    )


def prepare_cases(old, *, grid='coarse'):
    specification = grid_spec(grid)
    fields = {}
    for c in old['cases']:
        key = c['dataset'], c['sample_id']
        if key not in fields:
            fields[key] = c
        elif c['input_files'] != fields[key]['input_files']:
            raise ValueError('Prior settings disagree on original source')
    if {
        d: sum(k[0] == d for k in fields) for d in ('growfields', 'cloth', 'dt4d')
    } != specification['expected_fields_per_dataset'] or len(fields) != 13:
        raise ValueError('Expected original1/6/6 fields')
    cases = []
    for group in specification['ceiling_groups']:
        for field in fields.values():
            c = copy.deepcopy(field)
            for name in ('bit_depth', 'crf', 'lossless', 'sample_layout', 'archive_kind'):
                c.pop(name, None)
            c.update(
                _case_settings(field, group, grid),
                original_max_error_ceiling=field['epsilon'],
                selector='observed-balanced'
                if field['dataset'] == 'growfields'
                else 'selector-four',
                candidate='shipped-observed-balanced'
                if field['dataset'] == 'growfields'
                else 'shipped-selector-four',
                phase_kind='standalone-selector',
                ordering=None,
                objective='plain',
                acceptance_scope='Every original observed position under this explicit maximum-error ceiling; units declared by epsilon_mode',
            )
            cases.append(c)
    validate_cases(cases, grid=grid)
    return cases


def validate_cases(cases, *, grid='coarse'):
    specification = grid_spec(grid)
    expected = specification['expected_cases']
    if len(cases) != expected or len({c['case_id'] for c in cases}) != expected:
        raise ValueError('Expected' + str(expected) + ' unique fixed cases')
    fields = {}
    for row in cases:
        key = row['dataset'], row['sample_id']
        if key not in fields:
            fields[key] = row
        elif any(
            row.get(k) != fields[key].get(k)
            for k in (
                'input_files',
                'field_id',
                'visibility',
                'record_scope',
                'initial_bbox_diagonal',
                'original_max_error_ceiling',
            )
        ):
            raise ValueError('Grid cases disagree on original field identity')
    if (
        len(fields) != 13
        or {d: sum(k[0] == d for k in fields) for d in ('growfields', 'cloth', 'dt4d')}
        != specification['expected_fields_per_dataset']
    ):
        raise ValueError('Each grid must retain thirteen original fields')
    for group in specification['ceiling_groups']:
        rows = [
            r
            for r in cases
            if (r.get('cohort_id'), r.get('ceiling_index'))
            == (group['cohort_id'], group['ceiling_index'])
        ]
        if len(rows) != 13 or {(r['dataset'], r['sample_id']) for r in rows} != set(fields):
            raise ValueError('Each ceiling must retain thirteen original fields')
        for r in rows:
            expected_settings = _case_settings(r, group, grid)
            selector = 'observed-balanced' if r['dataset'] == 'growfields' else 'selector-four'
            candidate = (
                'shipped-observed-balanced'
                if r['dataset'] == 'growfields'
                else 'shipped-selector-four'
            )
            if (
                any(r.get(k) != v for k, v in expected_settings.items())
                or r['selector'] != selector
                or r['objective'] != 'plain'
                or r.get('candidate') != candidate
                or r.get('ordering') is not None
                or r.get('phase_kind') != 'standalone-selector'
            ):
                raise ValueError('Fixed selector/ceiling/grid policy differs')


def verify_binding(protocol, out, case=None, *, protocol_sha256):
    verify_study_binding(
        protocol, out, protocol_sha256=protocol_sha256, source_options=SOURCE_OPTIONS
    )
    verify_files(case['input_files'].values() if case else protocol['input_files'])
    verify_files(
        [
            protocol['old_manifest'],
            protocol['old_protocol'],
            protocol['environment']['executable'],
            *protocol['binaries'].values(),
        ]
    )
    verify_files([r['metadata'] for r in protocol['environment']['distributions'].values()])


def prepare(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Fresh output required')
    if out == ROOT or out.is_relative_to(ROOT) or ROOT.is_relative_to(out):
        raise ValueError('Output must be disjoint from source tree')
    old_manifest = pin(args.old_manifest)
    old_protocol = pin(args.old_protocol or args.old_manifest.parent / 'protocol.json')
    if out.is_relative_to(Path(old_manifest['path']).parent) or out.is_relative_to(
        Path(old_protocol['path']).parent
    ):
        raise ValueError('Output cannot be inside preserved evidence')
    old = load(old_manifest['path'])
    prior = load(old_protocol['path'])
    if prior['manifest_sha256'] != old_manifest['sha256'] or prior['manifest'] != old:
        raise ValueError('Prior identity binding differs')
    specification = grid_spec(getattr(args, 'grid', 'coarse'))
    cases = prepare_cases(old, grid=specification['grid'])
    inputs = {v['path']: v for c in cases for v in c['input_files'].values()}
    verify_files(inputs.values())
    if any(
        out.is_relative_to(Path(r['path']).resolve().parent)
        or Path(r['path']).resolve().is_relative_to(out)
        for r in inputs.values()
    ):
        raise ValueError('Output must be separate from every source field')
    binaries = {name: pin(getattr(args, name)) for name in ('mdz', 'hrtc')}
    for name, p in binaries.items():
        if p['sha256'] != PINS[name] or not os.access(p['path'], os.X_OK):
            raise ValueError('Trusted authored binary differs: ' + name)
    paths = source_paths(ROOT, **SOURCE_OPTIONS)
    out.mkdir(parents=True)
    sources = {}
    for name, p in paths.items():
        target = out / 'runtime' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
        sources[name] = sha(target)
        target.chmod(0o444)
    manifest = dict(
        schema=1,
        cases=cases,
        ratios=RATIOS,
        **specification,
        mesh_options=MESH_OPTIONS,
        grow_profile='balanced',
        objective='plain',
        purpose='Fixed shipped-selector RD context at explicit strict/coarse bounds'
        if specification['grid'] == 'unified-rd'
        else 'Fixed coarser shipped-selector RD context',
        design_timing='Eight ceilings fixed after previewing native8 distortion range, before observing any coarse-selector outcomes',
        range_context_reason='Previewed GrowFields native8 CRF32 RMS reached9.14 percentD0; extend through0.5D0 maximum-error ceiling to measure high-loss comparison context',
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
        old_manifest=old_manifest,
        old_protocol=old_protocol,
        input_files=list(inputs.values()),
        binaries=binaries,
        source_sha256=sources,
        source_zip_sha256=sha(out / 'measured-source.zip'),
        manifest_sha256=sha(out / 'manifest.json'),
        environment=environment(),
        grid=specification['grid'],
        ceiling_groups=specification['ceiling_groups'],
        expected_cases=len(cases),
        encode_repetitions=1,
        decode_repetitions=1,
        warmups=0,
        no_retries=True,
        gpu_calls=0,
        numerical_threads=1,
        parallel_cases=1,
        numba_cache_scope='Result-owned cache/numba, charged to study disk; no explicit warmup, first compilation inside E, later process cache reuse recorded',
        topology_dtype_framing=dict(
            kind='mesh-topology-dtype-envelope-v1',
            purpose='Public encoders preserve exact source face dtype before selection and acceptance',
            uint32_source='Inner packet returned unchanged',
            accounting='Public complete transported bytes drive selection; no benchmark-only framing',
        ),
        mesh_encoder_wall_seconds=MESH_ENCODER_WALL_SECONDS,
        sourcefree_decode_wall_seconds=SOURCEFREE_DECODE_WALL_SECONDS,
        context='Explicit normalized/absolute maximum-error ceilings on original data and shipped profiles; public exact-topology transport is counted before selection. Timings are a separate cold process cohort.',
    )
    dump(out / 'protocol.json', protocol)
    return protocol


def execute_phase(out, protocol, case, index, phase, deadline, encode=None, *, protocol_sha256):
    from trajectory_common.experiment_runtime import execute_worker, supervise_result

    verify_binding(protocol, out, case, protocol_sha256=protocol_sha256)
    folder = out / 'trials' / f'{index:03d}-{case["case_id"]}-{phase}'
    folder.mkdir(parents=True)
    scratch = folder / 'scratch'
    scratch.mkdir()
    allowance = min(180.0, max(0.001, deadline - time.monotonic()))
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
        )
    dump(folder / 'request.json', request)

    def monitor():
        if time.monotonic() >= deadline:
            raise TimeoutError('Shared case/study deadline')
        if (
            disk_bytes(out) + LIMITS['transient_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Study disk cap including transient reserve')

    monitor()
    execution = execute_worker(
        folder,
        root=out / 'runtime',
        worker_module='benchmarks.hevc_coarse_worker',
        wall_seconds=allowance,
        scratch=scratch,
        monitor=monitor,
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
        result_path=str(folder / 'result.json'),
        result_sha256=sha(folder / 'result.json') if has else None,
        process_returncode=execution['returncode'],
        supervisor_timeout=execution['timed_out'],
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
    compact = {
        k: v for k, v in row.items() if k not in ('metrics', 'traceback', 'imported_sources')
    }
    dump(folder / 'row.json', compact)
    return compact


def combine(case, encode=None, decode=None):
    passed = bool(encode and decode and encode['status'] == decode['status'] == 'pass')
    if passed and encode['decoded_sha256'] != decode['decoded_sha256']:
        raise ValueError('Cold decoder differs from encoder witness')
    q = decode['independent_audit'] if passed else {}
    n = case['visibility']['visible_samples']
    d0 = case['initial_bbox_diagonal']
    return dict(
        case_id=case['case_id'],
        field_id=case['field_id'],
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        selector=case['selector'],
        method='selector-balanced' if case['dataset'] == 'growfields' else 'selector-four',
        shipped=True,
        transport='plain',
        epsilon=case['epsilon'],
        epsilon_ratio=case['epsilon_ratio'],
        grid=case['grid'],
        cohort_id=case['cohort_id'],
        ceiling_index=case['ceiling_index'],
        epsilon_mode=case['epsilon_mode'],
        epsilon_setting=case['epsilon_setting'],
        reference_epsilon=case['epsilon'],
        reference_pass=q['max_error'] <= case['epsilon'] if passed else None,
        old_cap_epsilon=case['original_max_error_ceiling'],
        old_cap_pass=q.get('old_cap_pass') if passed else None,
        visible_samples=n,
        initial_bbox_diagonal=d0,
        status='pass'
        if passed
        else encode.get('status', 'incomplete')
        if encode and encode['status'] != 'pass'
        else decode.get('status', 'incomplete')
        if decode
        else 'incomplete',
        complete_bytes=encode['complete_bytes'] if passed else None,
        archive_sha256=encode.get('archive_sha256') if passed else None,
        archive_path=encode.get('archive_path') if passed else None,
        decoded_sha256=decode.get('decoded_sha256') if passed else None,
        rms_error=q.get('rms_error'),
        max_error=q.get('max_error'),
        normalized_mse=(q['rms_error'] / d0) ** 2 if passed else None,
        rms_percent_D0=100 * q['rms_error'] / d0 if passed else None,
        bits_per_observed_position=8 * encode['complete_bytes'] / n if passed else None,
        verified_encode_seconds=encode.get('verified_encode_seconds') if passed else None,
        sourcefree_decode_seconds=decode.get('decode_seconds') if passed else None,
        independent_audit=q if passed else None,
        encode=encode,
        decode=decode,
    )


def run(args):
    from trajectory_common.experiment_runtime import install_limits

    install_limits(False, limits=LIMITS, parent_cpu_seconds=180)
    for name in THREADS:
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    lock = open('/tmp/trajectory-baseline-one-build.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = prepare(args)
    out = args.output.resolve()
    digest = sha(out / 'protocol.json')
    manifest = load(out / 'manifest.json')
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'cache/numba')
    started = time.monotonic()
    deadline = started + LIMITS['study_wall_seconds']
    rows = []
    summary = dict(
        schema=1,
        status='running',
        expected_cases=len(manifest['cases']),
        protocol_sha256=digest,
        ratios=RATIOS,
        rows=rows,
        grid=manifest['grid'],
        ceiling_groups=manifest['ceiling_groups'],
        expected_fields_per_dataset=manifest['expected_fields_per_dataset'],
        all_cases_passed=False,
        no_retries=True,
        gpu_calls=0,
    )

    def checkpoint():
        phases = [p for row in rows for p in (row['encode'], row['decode']) if p]
        rss = [
            p['max_individual_process_rss_mib']
            for p in phases
            if p.get('max_individual_process_rss_mib') is not None
        ]
        summary.update(
            recorded_cases=len(rows),
            passed_cases=sum(r['status'] == 'pass' for r in rows),
            elapsed_seconds=time.monotonic() - started,
            disk_bytes=disk_bytes(out),
            maximum_measured_individual_rss_mib=max(rss, default=None),
        )
        dump(out / 'summary.json', summary)

    checkpoint()
    try:
        for index, case in enumerate(manifest['cases']):
            if time.monotonic() >= deadline:
                raise TimeoutError('Whole study deadline')
            if (
                disk_bytes(out) + LIMITS['transient_disk_reserve_bytes']
                > LIMITS['study_disk_cap_bytes']
            ):
                raise MemoryError('Disk admission cap')
            verify_binding(protocol, out, case, protocol_sha256=digest)
            case_deadline = min(deadline, time.monotonic() + 180.0)
            encode = execute_phase(
                out, protocol, case, index, 'encode', case_deadline, protocol_sha256=digest
            )
            decode = None
            if encode['status'] == 'pass' and time.monotonic() < case_deadline:
                decode = execute_phase(
                    out,
                    protocol,
                    case,
                    index,
                    'decode',
                    case_deadline,
                    encode,
                    protocol_sha256=digest,
                )
            rows.append(combine(case, encode, decode))
            checkpoint()
            dump(
                out / 'progress.json',
                dict(
                    status='running',
                    completed_cases=len(rows),
                    expected_cases=summary['expected_cases'],
                    passed_cases=summary['passed_cases'],
                    elapsed_seconds=summary['elapsed_seconds'],
                    last={
                        k: rows[-1][k]
                        for k in ('case_id', 'status', 'complete_bytes', 'rms_error', 'max_error')
                    },
                ),
            )
            print(
                json.dumps(
                    dict(
                        completed_cases=len(rows),
                        expected_cases=summary['expected_cases'],
                        case_id=case['case_id'],
                        status=rows[-1]['status'],
                    )
                ),
                flush=True,
            )
            if encode.get('error') == 'No worker result':
                raise ValueError('Worker infrastructure failure')
        verify_binding(protocol, out, protocol_sha256=digest)
        if time.monotonic() >= deadline:
            raise TimeoutError('Final acceptance deadline')
        if (
            disk_bytes(out) + LIMITS['transient_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Final disk cap')
        summary.update(
            status='complete',
            source_inputs_binaries_unchanged=True,
            all_cases_passed=all(r['status'] == 'pass' for r in rows),
        )
    except BaseException as error:
        summary.update(
            status='failed',
            error_type=type(error).__name__,
            error=str(error),
            source_inputs_binaries_unchanged=None,
        )
        checkpoint()
        raise
    checkpoint()
    dump(
        out / 'progress.json',
        {k: summary[k] for k in ('status', 'recorded_cases', 'passed_cases', 'elapsed_seconds')},
    )
    return {k: summary[k] for k in ('status', 'recorded_cases', 'passed_cases', 'elapsed_seconds')}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('run', 'preflight'))
    p.add_argument('--old-manifest', type=Path, required=True)
    p.add_argument('--old-protocol', type=Path)
    p.add_argument(
        '--grid',
        choices=GRID_CHOICES,
        default='coarse',
        help='Fixed bound matrix; coarse104 by default, unified-rd169 including five strict groups',
    )
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mdz', type=Path, required=True)
    p.add_argument('--hrtc', type=Path, required=True)
    args = p.parse_args(argv)
    result = (
        dict(
            status='pass',
            grid=args.grid,
            cases=len(prepare_cases(load(args.old_manifest), grid=args.grid)),
            numerical_imports=False,
        )
        if args.command == 'preflight'
        else run(args)
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
