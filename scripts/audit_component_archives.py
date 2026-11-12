#!/usr/bin/env python3
"""Decode retained paired component archives without refitting or encoding.

The coordinator imports only the standard library and shared stdlib runtime.
Every pair runs in a fresh, bounded worker and must exit normally. This checks
lossless representation changes; original source-error audits remain the study's
separate evidence. No source trajectory arrays are loaded by this script.
"""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trajectory_common import experiment_runtime as runtime

PAIRS = {
    'packing': (('native-auto', 'native-bitplanes', 'native'),),
    'models': (
        ('mdz-lattice-legacy', 'mdz-lattice-bitplanes', 'lattice'),
        ('combined-legacy', 'combined-bitplanes', 'combined'),
    ),
}
RATIOS = (0.0001, 0.0005, 0.001)
PAIR_WALL = 30.0
PAIR_CPU = 30
WHOLE_WALL = 240.0
WHOLE_CPU = 180
WORK_BYTES = 256 << 20
ARCHIVE_CAP = 64 << 20
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=96 << 20,
    trial_wall_seconds=PAIR_WALL,
    trial_cpu_upper_bound_seconds=PAIR_CPU,
    concurrent_effective_address_space_bytes=(96 + 384 + 768 + 768) << 20,
    study_wall_seconds=WHOLE_WALL,
    max_work_bytes=WORK_BYTES,
)


def dump(path, value):
    runtime.dump(path, value)


def source_hashes():
    paths = [Path(__file__).resolve()]
    for package in ('trajectory_common', 'trajectory_codec', 'trajectory_agent', 'benchmarks'):
        paths.extend(sorted((ROOT / package).glob('*.py')))
    if len(paths) > 256 or sum(p.stat().st_size for p in paths) > 8 << 20:
        raise MemoryError('Audit source inventory exceeds its bounded scope')
    return {str(p.relative_to(ROOT)): runtime.sha(p) for p in paths}


def unchanged(files):
    return all(Path(p).is_file() and runtime.sha(p) == digest for p, digest in files.items())


def archive_spec(row, study_dir):
    path = Path(row['archive_path'])
    path = (path if path.is_absolute() else study_dir / path).resolve(strict=True)
    size = row.get('complete_bytes')
    digest = row.get('archive_sha256')
    if (
        row.get('status') != 'pass'
        or type(size) is not int
        or not 0 < size <= ARCHIVE_CAP
        or not isinstance(digest, str)
        or len(digest) != 64
        or path.stat().st_size != size
        or runtime.sha(path) != digest
    ):
        raise ValueError('Retained archive bytes/SHA/status differ from the completed study')
    return dict(path=str(path), bytes=size, sha256=digest)


def pair_plan(report, mode, study_dir):
    if (
        mode not in PAIRS
        or report.get('status') != 'complete'
        or report.get('all_evaluation_passed') is not True
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('protocol', {}).get('mode') != mode
    ):
        raise ValueError('A completed unchanged component study of the requested mode is required')
    protocol = report['protocol']
    samples = protocol.get('samples', [])
    ids = {s['id']: s for s in samples}
    if (
        len(samples) != 9
        or len(ids) != 9
        or sum(s['split'] == 'calibration' for s in samples) != 3
        or sum(s['split'] == 'evaluation' for s in samples) != 6
        or tuple(protocol.get('evaluation_epsilon_ratios', ())) != RATIOS
        or protocol.get('calibration_epsilon_ratio') != 0.0005
    ):
        raise ValueError('Study split or original error bounds differ')
    expected = {
        (s['split'], s['id'], ratio)
        for s in samples
        for ratio in ((0.0005,) if s['split'] == 'calibration' else RATIOS)
    }
    methods = {m for before, after, _ in PAIRS[mode] for m in (before, after)}
    lookup = {}
    for row in report.get('rows', []):
        method = row.get('method')
        key = (row.get('split'), row.get('sample_id'), row.get('epsilon_ratio'))
        if method not in methods or key not in expected or (method, key) in lookup:
            raise ValueError('Unexpected, duplicate or out-of-split study row')
        selection = report.get('selections', {}).get(method, {})
        if selection.get('status') != 'selected' or row.get('profile') != selection.get('profile'):
            raise ValueError('Row differs from the fixed study method/profile')
        sample = ids[row['sample_id']]
        if row.get('epsilon') != row['epsilon_ratio'] * sample['initial_bbox_diagonal']:
            raise ValueError('Original full-initial-mesh error normalization differs')
        if row.get('independent_audit', {}).get('full_coverage') is not True:
            raise ValueError('Original study lacks a complete source observation audit')
        lookup[(method, key)] = row
    if len(lookup) != len(methods) * 21:
        raise ValueError('Complete calibration/evaluation paired coverage is required')
    result = []
    for before, after, family in PAIRS[mode]:
        for sample in samples:
            for ratio in (0.0005,) if sample['split'] == 'calibration' else RATIOS:
                key = (sample['split'], sample['id'], ratio)
                old = lookup[(before, key)]
                new = lookup[(after, key)]
                result.append(
                    dict(
                        index=len(result),
                        mode=mode,
                        family=family,
                        split=sample['split'],
                        sample_id=sample['id'],
                        epsilon_ratio=ratio,
                        epsilon=old['epsilon'],
                        shape=sample['shape'],
                        old_method=before,
                        new_method=after,
                        old=archive_spec(old, study_dir),
                        new=archive_spec(new, study_dir),
                        study_audit_metrics_equal=old['independent_audit']
                        == new['independent_audit'],
                    )
                )
    return result


def _read_archive(spec):
    path = Path(spec['path'])
    if path.stat().st_size != spec['bytes'] or runtime.sha(path) != spec['sha256']:
        raise ValueError('Retained archive changed before decoding')
    blob = path.read_bytes()
    if len(blob) != spec['bytes'] or hashlib.sha256(blob).hexdigest() != spec['sha256']:
        raise ValueError('Retained archive changed while reading')
    return blob


def _array_record(array):
    return dict(
        shape=list(array.shape),
        dtype=array.dtype.str,
        sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest(),
    )


def _equal_array(a, b, name):
    import numpy as np

    if (
        not isinstance(a, np.ndarray)
        or not isinstance(b, np.ndarray)
        or a.shape != b.shape
        or a.dtype != b.dtype
        or a.tobytes(order='C') != b.tobytes(order='C')
    ):
        raise ValueError('Paired decoded ' + name + ' words differ')
    return _array_record(a)


def _model_parts(blob, family):
    import numpy as np
    from trajectory_codec import container

    outer, metadata = container.unpack(blob, max_bytes=ARCHIVE_CAP)
    permutation = None
    if family == 'combined':
        if (
            set(outer) != {'permutation', 'inner'}
            or metadata.get('kind') != 'mdz-ordered-shared-model-reference'
        ):
            raise ValueError('Expected the complete Morton/lattice wrapper')
        permutation = outer['permutation']
        if permutation.dtype != np.int32:
            raise ValueError('Permutation is not exact int32')
        inner = outer['inner'].tobytes()
        outer, metadata = container.unpack(inner, max_bytes=ARCHIVE_CAP)
    if set(outer) != {'model', 'residual'} or metadata.get('kind') != 'mdz-shared-model-reference':
        raise ValueError('Expected complete model and authored residual packets')
    return outer['model'].tobytes(), outer['residual'].tobytes(), metadata, permutation


def _model_proof(old_blob, new_blob, family):
    from trajectory_codec import container
    from trajectory_codec.native import motion_model

    old_model, old_residual, old_meta, old_order = _model_parts(old_blob, family)
    new_model, new_residual, new_meta, new_order = _model_parts(new_blob, family)
    if old_meta != new_meta or old_residual != new_residual:
        raise ValueError(
            'Lossless model storage changed outer settings or the authored residual packet'
        )
    order = None
    if family == 'combined':
        order = _equal_array(old_order, new_order, 'Morton permutation')
    old_arrays, old_features = motion_model.decode_model(
        old_model, old_meta['shape'], old_meta['profile'], WORK_BYTES
    )
    new_arrays, new_features = motion_model.decode_model(
        new_model, new_meta['shape'], new_meta['profile'], WORK_BYTES
    )
    if set(old_arrays) != set(new_arrays):
        raise ValueError('Decoded canonical model array names differ')
    words = {
        name: _equal_array(old_arrays[name], new_arrays[name], 'model ' + name)
        for name in sorted(old_arrays)
    }
    features = _equal_array(old_features, new_features, 'model features')
    old_predictor = motion_model.predict(old_arrays, old_features)
    new_predictor = motion_model.predict(new_arrays, new_features)
    predictor = _equal_array(old_predictor, new_predictor, 'decoded predictor')
    return dict(
        residual_packet_bytes=len(old_residual),
        residual_packet_sha256=hashlib.sha256(old_residual).hexdigest(),
        residual_packets_identical=True,
        canonical_model_arrays=words,
        canonical_model_words_identical=True,
        features=features,
        predictor=predictor,
        decoded_predictors_identical=True,
        permutation=order,
        old_model_bytes=len(old_model),
        new_model_bytes=len(new_model),
        old_model_metadata=container.packet_info(old_model)['metadata'],
        new_model_metadata=container.packet_info(new_model)['metadata'],
    )


def worker(request_path):
    if request_path.stat().st_size > 1 << 20:
        raise MemoryError('Audit worker metadata exceeds 1 MiB')
    q = json.loads(request_path.read_text())
    pair = q['pair']
    limits = dict(LIMITS, trial_cpu_upper_bound_seconds=q['cpu_seconds'])
    runtime.install_limits(True, limits=limits)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, q['wall_seconds'])
    started = time.monotonic()
    phase = 'preflight'
    result = None
    try:
        import numpy as np

        if source_hashes() != q['source_sha256'] or not unchanged(q['evidence_sha256']):
            raise ValueError('Audit source/input/binary identity changed')
        old_blob = _read_archive(pair['old'])
        new_blob = _read_archive(pair['new'])
        if len(new_blob) > len(old_blob):
            raise ValueError('New complete archive is larger than its paired legacy archive')
        phase = 'complete-source-free-decode'
        if pair['mode'] == 'packing':
            from trajectory_codec.mesh import mesh_archive

            old = mesh_archive.unpack_mesh(old_blob, max_work_bytes=WORK_BYTES, threads=1)
            new = mesh_archive.unpack_mesh(new_blob, max_work_bytes=WORK_BYTES, threads=1)
        else:
            from trajectory_codec.author import (
                reference_mdz_models as mdz_models,
                reference_mdz_ordered_models as mdz_ordered_models,
            )

            module = mdz_models if pair['family'] == 'lattice' else mdz_ordered_models

            def decode(blob):
                remaining = q['wall_seconds'] - (time.monotonic() - started) - 0.5
                if remaining <= 0:
                    raise TimeoutError('Pair decode wall budget exhausted')
                return module.decode_archive(
                    blob, binary=q['binary'], max_work_bytes=WORK_BYTES, wall_seconds=remaining
                )

            old = decode(old_blob)
            new = decode(new_blob)
        if (
            old.positions.dtype != np.float32
            or list(old.positions.shape) != pair['shape']
            or old.times.dtype != np.float64
            or old.triangles.dtype != np.uint32
            or not np.all(np.isfinite(old.positions))
            or not np.all(np.isfinite(new.positions))
        ):
            raise ValueError('Paired decoder changed the declared original source contract')
        decoded = {
            name: _equal_array(getattr(old, name), getattr(new, name), name)
            for name in ('positions', 'times', 'triangles')
        }
        phase = 'lossless-model-details'
        model_proof = (
            _model_proof(old_blob, new_blob, pair['family']) if pair['mode'] == 'models' else None
        )
        del old, new
        archive_after = {
            spec['path']: runtime.sha(spec['path']) for spec in (pair['old'], pair['new'])
        }
        if (
            archive_after != {spec['path']: spec['sha256'] for spec in (pair['old'], pair['new'])}
            or source_hashes() != q['source_sha256']
            or not unchanged(q['evidence_sha256'])
        ):
            raise ValueError('Retained archives/source/binary changed during pair audit')
        result = dict(
            status='pass',
            decoded_float32_words_identical=True,
            clock_topology_words_identical=True,
            new_complete_bytes_not_larger=True,
            decoded=decoded,
            model=model_proof,
            retained_archive_sha256_before={
                spec['path']: spec['sha256'] for spec in (pair['old'], pair['new'])
            },
            retained_archive_sha256_after=archive_after,
            source_sha256_before=q['source_sha256'],
            source_sha256_after=source_hashes(),
            evidence_sha256_before=q['evidence_sha256'],
            evidence_sha256_after=q['evidence_sha256'],
        )
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            phase=phase,
            error_type=type(error).__name__,
            error=str(error)[:2000],
        )
    result.update(
        runtime.worker_usage(),
        worker_elapsed_seconds=time.monotonic() - started,
        worker_address_space_limit_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
        worker_affinity_cpus=len(os.sched_getaffinity(0)),
    )
    dump(request_path.parent / 'result.json', result)
    return 0 if result['status'] == 'pass' else 2


def execute_pair(folder, wall_seconds, cpu_seconds):
    # A small stdlib coordinator can have a lower AS limit than Python's
    # installed startup hooks. Raise only the child's limit before exec.
    def bootstrap():
        resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

    env = dict(os.environ, TMPDIR=str(folder / 'scratch'))
    process = None
    timed_out = False
    launch_error = None
    control_error = None
    with (folder / 'process.log').open('w') as log:
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    '--worker',
                    str(folder / 'request.json'),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=bootstrap,
            )
            process.wait(timeout=wall_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
        except BaseException as error:
            if process is None:
                launch_error = error
            else:
                control_error = error
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    return dict(
        returncode=process.returncode if process is not None else None,
        timed_out=timed_out,
        launch_error=launch_error,
        control_error=control_error,
    )


def coordinator(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=WHOLE_CPU)
    started = time.monotonic()
    start_cpu = runtime.worker_usage()['cpu_seconds']

    def remaining():
        wall = WHOLE_WALL - (time.monotonic() - started)
        cpu = WHOLE_CPU - (runtime.worker_usage()['cpu_seconds'] - start_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError('Whole archive-audit CPU/wall budget exhausted')
        return wall, cpu

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    def deadline(signum, frame):
        raise TimeoutError('Whole archive-audit wall deadline exhausted')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, WHOLE_WALL)
    output = args.output.resolve()
    work = output.with_name(output.stem + '.work')
    if output.exists() or work.exists():
        raise ValueError('Audit output/work paths must be new')
    output.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir()
    os.environ.setdefault('NUMBA_CACHE_DIR', str(output.parent / 'numba-cache'))
    report = dict(
        schema=1,
        kind='component-archive-pair-audit',
        mode=args.mode,
        status='running',
        normal_worker_exit_required=True,
        scope='Read-only retained archive comparisons; no refitting, re-encoding or source trajectory arrays loaded',
        limits=dict(
            LIMITS,
            pair_wall_seconds=PAIR_WALL,
            pair_cpu_seconds=PAIR_CPU,
            whole_wall_seconds=WHOLE_WALL,
            whole_cpu_seconds=WHOLE_CPU,
            author_child_address_space_bytes=768 << 20,
            coordinator_plus_idle_study_worker_author_bytes=(96 + 384 + 768 + 768) << 20,
        ),
        pairs=[],
    )
    dump(output, report)
    try:
        study = args.study_dir.resolve(strict=True)
        report_path = study / 'report.json'
        if report_path.stat().st_size > 16 << 20:
            raise MemoryError('Study report exceeds 16 MiB')
        study_report = json.loads(report_path.read_text())
        plan = pair_plan(study_report, args.mode, study)
        evidence = {str(report_path): runtime.sha(report_path)}
        binary = None
        if args.mode == 'models':
            author = study_report['protocol'].get('author') or {}
            binary = Path(args.binary or author['binary']).resolve(strict=True)
            if runtime.sha(binary) != author['binary_sha256']:
                raise ValueError('MDZ decoder differs from the stored executable identity')
            evidence.update(
                {
                    str(Path(p).resolve()): h
                    for p, h in author.get('decoder_files_sha256', {}).items()
                    if Path(p).resolve() != Path(author['binary']).resolve()
                }
            )
            evidence[str(binary)] = author['binary_sha256']
            if not unchanged(evidence):
                raise ValueError('Original decoder dependencies differ')
        sources = source_hashes()
        archives = {
            spec['path']: spec['sha256'] for pair in plan for spec in (pair['old'], pair['new'])
        }
        report.update(
            study_report_path=str(report_path),
            study_report_sha256=evidence[str(report_path)],
            expected_pairs=len(plan),
            study_recorded_source_sha256=study_report['protocol']['source_sha256'],
            source_sha256_before=sources,
            binary=str(binary) if binary else None,
            binary_sha256_before=runtime.sha(binary) if binary else None,
            evidence_sha256_before=evidence,
            retained_archive_sha256_before=archives,
        )
        dump(output, report)
        for pair in plan:
            remaining()
            with runtime.LOCK.open('a') as lock:
                while True:
                    wall, cpu = remaining()
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(0.1)
                pair_wall = min(PAIR_WALL, wall, cpu)
                pair_cpu = max(1, min(PAIR_CPU, int(cpu)))
                if source_hashes() != sources or not unchanged(evidence):
                    raise ValueError('Frozen audit source/report/decoder changed')
                folder = (
                    work
                    / f'{pair["index"]:03d}-{pair["family"]}-{pair["sample_id"]}-{pair["epsilon_ratio"]:g}'
                )
                folder.mkdir()
                scratch = folder / 'scratch'
                scratch.mkdir()
                request = dict(
                    pair=pair,
                    binary=str(binary) if binary else None,
                    source_sha256=sources,
                    evidence_sha256=evidence,
                    wall_seconds=pair_wall,
                    cpu_seconds=pair_cpu,
                )
                dump(folder / 'request.json', request)
                trial_start = time.monotonic()
                execution = execute_pair(folder, pair_wall, pair_cpu)
                result_path = folder / 'result.json'
                if result_path.exists():
                    row = json.loads(result_path.read_text())
                else:
                    row = dict(
                        status='budget_failure',
                        error='Worker exited without a complete audit result',
                        cpu_seconds=None,
                        max_individual_process_rss_mib=None,
                        resource_measurement_missing_reason='worker_exited_without_result',
                    )
                row = runtime.supervise_result(
                    row,
                    returncode=execution['returncode'],
                    timed_out=execution['timed_out'],
                    has_result=result_path.exists(),
                )
                if execution['launch_error'] is not None:
                    row.update(
                        status='failed',
                        error_type=type(execution['launch_error']).__name__,
                        error=str(execution['launch_error']),
                    )
                if execution['control_error'] is not None:
                    row.update(
                        status='failed',
                        error_type=type(execution['control_error']).__name__,
                        error=str(execution['control_error']),
                    )
                row.update(
                    pair=pair,
                    process_returncode=execution['returncode'],
                    process_wall_seconds=time.monotonic() - trial_start,
                    proof_accepted=row['status'] == 'pass'
                    and execution['returncode'] == 0
                    and not execution['timed_out'],
                )
                if not row['proof_accepted']:
                    row['status'] = 'failed' if row['status'] == 'pass' else row['status']
                    row['process_log_tail'] = (folder / 'process.log').read_text(errors='replace')[
                        -2000:
                    ]
            report['pairs'].append(row)
            report['elapsed_seconds'] = time.monotonic() - started
            dump(output, report)
            print(
                json.dumps(
                    dict(
                        pair=pair['index'],
                        family=pair['family'],
                        sample_id=pair['sample_id'],
                        epsilon_ratio=pair['epsilon_ratio'],
                        status=row['status'],
                    )
                ),
                flush=True,
            )
            if not row['proof_accepted']:
                raise RuntimeError(
                    'A pair failed or did not exit normally; no complete audit pass is claimed'
                )
        remaining()
        after_archives = {p: runtime.sha(p) for p in archives}
        after_sources = source_hashes()
        if after_archives != archives or after_sources != sources or not unchanged(evidence):
            raise ValueError('Final retained archive/source/report/decoder identity changed')
        if len(report['pairs']) != len(plan) or not all(
            r['proof_accepted'] for r in report['pairs']
        ):
            raise ValueError('Incomplete paired proof')
        report.update(
            status='pass',
            all_pairs_bitwise_equal=True,
            all_new_archives_not_larger=True,
            retained_archive_sha256_after=after_archives,
            source_sha256_after=after_sources,
            evidence_sha256_after=evidence,
            binary_sha256_after=runtime.sha(binary) if binary else None,
        )
    except BaseException as error:
        report.update(
            status='failed',
            all_pairs_bitwise_equal=False,
            error_type=type(error).__name__,
            error=str(error)[:2000],
        )
    usage = runtime.worker_usage()
    unknown = sum(r.get('cpu_seconds') is None for r in report['pairs'])
    report.update(
        elapsed_seconds=time.monotonic() - started,
        resources=dict(
            cpu_seconds=usage['cpu_seconds'] - start_cpu
            if not unknown and report['status'] == 'pass'
            else None,
            known_observed_cpu_seconds=usage['cpu_seconds'] - start_cpu,
            unknown_pair_cpu_attempts=unknown,
            max_observed_individual_process_rss_mib=usage['max_individual_process_rss_mib'],
            rss_scope='maximum observed individual process; not simultaneous process-tree peak',
        ),
        runtime_versions={
            name: importlib.metadata.version(name)
            for name in ('numpy', 'numba', 'zstandard', 'threadpoolctl')
        },
    )
    dump(output, report)
    print(
        json.dumps(
            dict(
                status=report['status'],
                pairs=len(report['pairs']),
                expected_pairs=report.get('expected_pairs'),
                output=str(output),
            )
        ),
        flush=True,
    )
    return 0 if report['status'] == 'pass' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=tuple(PAIRS))
    parser.add_argument('--study-dir', type=Path)
    parser.add_argument(
        '--binary', type=Path, help='Optional MDZ executable; must match the frozen binary SHA256'
    )
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.mode is None or args.study_dir is None or args.output is None:
        parser.error('Provide mode, completed study directory and a new JSON output path')
    return coordinator(args)


if __name__ == '__main__':
    raise SystemExit(main())
