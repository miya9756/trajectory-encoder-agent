"""Run MDZ/HRTC author-core baselines on the frozen cloth cases.

No source arrays or codecs are imported before resource limits. Each method
selects one profile on calibration; the evaluation profiles never change.
"""

from __future__ import annotations
import argparse, fcntl, hashlib, importlib, json, math, os, resource, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('mdz', 'hrtc')
PROFILES = {'mdz': ('adp-batch10', 'adp-full'), 'hrtc': ('qp10', 'qp25', 'qp50', 'qp75')}
RATIOS = (0.0001, 0.0005, 0.001)
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

LIMITS = dict(runtime.DEFAULT_LIMITS)
LOCK = runtime.LOCK
sha = runtime.sha
identity = runtime.identity
dump = runtime.dump


def limits(worker=False):
    return runtime.install_limits(worker, limits=LIMITS)


def source_hashes():
    paths = [
        *runtime.source_files(ROOT),
        *sorted((ROOT / 'trajectory_codec').rglob('*.py')),
        ROOT / 'trajectory_agent/mesh.py',
        ROOT / 'benchmarks/cloth_mesh.py',
        ROOT / 'benchmarks/hpez_reference.py',
        ROOT / 'trajectory_codec/author/reference_mdz.py',
        ROOT / 'trajectory_codec/author/reference_hrtc.py',
        Path(__file__).resolve(),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def select_profile(rows, method, calibration_ids, profiles):
    """Require three distinct known calibration clips; failed/missing profiles lose."""
    calibration_ids = list(calibration_ids)
    ids = set(calibration_ids)
    if len(calibration_ids) != 3 or len(ids) != 3 or len(profiles) != len(set(profiles)):
        raise ValueError('Expected three distinct calibration IDs and unique profiles')
    relevant = [r for r in rows if r['method'] == method and r['split'] == 'calibration']
    seen = set()
    lookup = {}
    for r in relevant:
        key = (r['sample_id'], r['profile'])
        if key in seen or key[0] not in ids or key[1] not in profiles:
            raise ValueError('Duplicate or unexpected calibration row')
        seen.add(key)
        lookup[key] = r
        if r['status'] == 'pass' and (
            type(r.get('complete_bytes')) is not int or r['complete_bytes'] <= 0
        ):
            raise ValueError('Passing row requires positive complete bytes')
        if r['status'] != 'pass' and r.get('complete_bytes') is not None:
            raise ValueError('Failure cannot advertise archive bytes')
    scores = []
    for index, profile in enumerate(profiles):
        values = [lookup.get((sid, profile)) for sid in ids]
        if all(r is not None and r['status'] == 'pass' for r in values):
            scores.append((sum(r['complete_bytes'] for r in values), index, profile))
    if not scores:
        return dict(
            status='ineligible',
            profile=None,
            reason='No profile passed every calibration clip within the frozen budget',
        )
    total, _, profile = min(scores)
    return dict(
        status='selected',
        profile=profile,
        calibration_complete_bytes=total,
        rule='smallest sum of complete archives on exactly the three calibration clips; ties use frozen profile order',
    )


def worker(request_path):
    limits(True)
    from benchmarks.cloth_mesh import _prepared_record
    import numpy as np

    q = json.loads(Path(request_path).read_text())
    out = Path(q['trial_dir'])
    sample = q['sample']
    start = time.monotonic()
    before = source_hashes()
    phase = 'preflight'
    try:
        if before != q['source_sha256']:
            raise ValueError('Measured source identity changed')
        _prepared_record(sample)
        module = importlib.import_module('trajectory_codec.author.reference_' + q['method'])
        x = np.load(sample['positions_path'], mmap_mode='r', allow_pickle=False)
        clock = np.load(sample['times_path'], allow_pickle=False)
        faces = np.load(sample['triangles_path'], allow_pickle=False)
        phase = 'encode-decode-audit'
        blob, metrics = module.encode_candidate(
            x,
            clock,
            faces,
            q['epsilon'],
            binary=Path(q['binary']),
            profile=q['profile'],
            author_commit=q['author_commit'],
            max_work_bytes=LIMITS['max_work_bytes'],
            wall_seconds=88,
        )
        if (
            not metrics.get('audit_passed')
            or not metrics.get('full_coverage')
            or metrics['max_error'] > q['epsilon']
            or not math.isfinite(metrics['max_error'])
            or metrics['complete_bytes'] != len(blob)
            or metrics['source_shape'] != list(x.shape)
            or metrics['visible_samples'] != x.shape[0] * x.shape[1]
        ):
            raise ValueError('Complete result failed coverage/identity/error validation')
        if source_hashes() != before or sha(q['binary']) != q['binary_sha256']:
            raise ValueError('Source or author executable changed during trial')
        for name, key in [
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        ]:
            if sha(sample[key]) != sample['prepared_files'][name]['sha256']:
                raise ValueError('Prepared source changed')
        phase = 'artifact'
        target = out / 'native.reference'
        target.write_bytes(blob)
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        result = dict(
            status='pass',
            complete_bytes=len(blob),
            archive_path=str(target),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            metrics=metrics,
            elapsed_seconds=time.monotonic() - start,
            cpu_seconds=own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime,
            max_individual_process_rss_mib=max(own.ru_maxrss, children.ru_maxrss) / 1024,
            source_sha256_before=before,
            source_sha256_after=source_hashes(),
        )
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - start,
        )
    result = runtime.record_worker_result(result, contract_id=MESH_CONTRACT, phase=phase)
    dump(out / 'result.json', result)
    return 0 if result['status'] == 'pass' else 2


def run_trial(output, index, method, profile, sample, ratio, entry, sources):
    return runtime.run_trial(
        output,
        index,
        method,
        profile,
        sample,
        ratio,
        entry,
        sources,
        root=ROOT,
        worker_module='benchmarks.trajectory_baselines',
        limits=LIMITS,
        missing_result_error='Process exited {returncode} without a complete result',
        nonzero_result_error='Worker did not exit successfully',
    )


def aggregate(rows, samples, method, ratio):
    evals = [s for s in samples if s['split'] == 'evaluation']
    ids = {s['id'] for s in evals}
    matches = [
        r
        for r in rows
        if r['method'] == method and r['split'] == 'evaluation' and r['epsilon_ratio'] == ratio
    ]
    valid = (
        len(matches) == len(ids)
        and {r['sample_id'] for r in matches} == ids
        and all(r['status'] == 'pass' for r in matches)
    )
    raw = sum(s['raw_geometry_bytes'] for s in evals)
    size = sum(r['complete_bytes'] for r in matches) if valid else None
    return dict(
        method=method,
        epsilon_ratio=ratio,
        complete_bytes=size,
        raw_geometry_bytes=raw,
        raw_to_complete_ratio=raw / size if size else None,
        passing_clips=sum(r['status'] == 'pass' for r in matches),
        expected_clips=len(ids),
        comparison_complete=valid,
    )


def run(args):
    limits()
    start = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Study output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.cloth_mesh import _prepared_record, validate_manifest

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    native = json.loads(args.native_evaluation.read_text())
    cal = json.loads(args.native_calibration.read_text())
    if (
        native['status'] != 'complete'
        or cal['status'] != 'complete'
        or native['split'] != 'evaluation'
        or cal['split'] != 'calibration'
    ):
        raise ValueError('Need completed immutable native records for both splits')
    if native['protocol']['data_manifest_sha256'] != sha(args.data_manifest) or cal['protocol'][
        'data_manifest_sha256'
    ] != sha(args.data_manifest):
        raise ValueError('Prepared data differs from native comparison')
    scales = {s['id']: s for rec in [cal, native] for s in rec['protocol']['samples']}
    samples = []
    for sample in data['samples']:
        record = _prepared_record(sample)
        frozen = scales[sample['id']]
        if (
            record['initial_bbox_diagonal'] != frozen['initial_bbox_diagonal']
            or record['shape'] != frozen['shape']
        ):
            raise ValueError('Geometry identity/normalization changed')
        samples.append(
            dict(
                sample,
                initial_bbox_diagonal=frozen['initial_bbox_diagonal'],
                raw_geometry_bytes=frozen['raw_geometry_bytes'],
            )
        )
    sources = source_hashes()
    entries = {}
    for method in METHODS:
        binary = getattr(args, method + '_binary').resolve(strict=True)
        author = getattr(args, method + '_author').resolve(strict=True)
        module = importlib.import_module('trajectory_codec.author.reference_' + method)
        if tuple(module.PROFILES) != PROFILES[method]:
            raise ValueError('Review the frozen codec profile list')
        manifest = json.loads(author.read_text())
        digest = sha(binary)
        if (
            manifest['author_commit'] != module.AUTHOR_COMMIT
            or manifest['binary_sha256'] != digest
            or tuple(manifest['profiles']) != PROFILES[method]
        ):
            raise ValueError('Author manifest/binary/profile identity differs')
        entries[method] = dict(
            binary=str(binary),
            binary_sha256=digest,
            author_manifest_path=str(author),
            author_manifest_sha256=sha(author),
            author_commit=module.AUTHOR_COMMIT,
        )
    protocol = dict(
        schema=1,
        data_manifest_sha256=sha(args.data_manifest),
        native_evaluation_sha256=sha(args.native_evaluation),
        native_calibration_sha256=sha(args.native_calibration),
        dataset_repository=data['repository'],
        dataset_revision=data['revision'],
        samples=samples,
        methods=entries,
        profiles={k: list(v) for k, v in PROFILES.items()},
        calibration_epsilon_ratio=0.0005,
        evaluation_epsilon_ratios=list(RATIOS),
        source_sha256=sources,
        limits=LIMITS,
        error_contract='Every original float32 XYZ at every original timestamp: max Euclidean error <= epsilon; scalar author tolerance epsilon/sqrt3 is a conservative cube versus a Euclidean ball',
        byte_scope='Complete author-core transport streams, all predictor/model/ordering data, exact float64 times, one lossless uint32 triangle array, wrapper metadata',
        evidence_scope='Additional baselines on the same already-seen six evaluation cases; not new unseen data or equal search effort to the ten-policy native workflow',
        normalization='initial-frame complete-mesh bbox diagonal, exactly copied/checked against immutable native records; no time/vertex subsampling',
    )
    dump(out / 'protocol.json', protocol)
    rows = []
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=identity(protocol),
        rows=rows,
        selections={},
        skipped_evaluation={},
        expected_calibration_rows=sum(len(v) * 3 for v in PROFILES.values()),
        maximum_evaluation_rows=36,
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - start
        report['complete_archive_bytes'] = sum(r.get('complete_bytes') or 0 for r in rows)
        report['aggregates'] = [aggregate(rows, samples, m, r) for m in METHODS for r in RATIOS]
        dump(out / 'report.json', report)

    def perform(method, profile, sample, ratio):
        if time.monotonic() - start + 90 > LIMITS['study_wall_seconds']:
            raise TimeoutError('Cumulative study wall budget exhausted')
        used = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if used + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Study disk reserve exhausted')
        if source_hashes() != sources:
            raise ValueError('Benchmark source changed')
        if sha(entries[method]['binary']) != entries[method]['binary_sha256']:
            raise ValueError('Author binary changed')
        with LOCK.open('a') as lock:
            # Build and encode jobs share one heavy-job slot; lock wait counts against study wall time.
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start + 90 > LIMITS['study_wall_seconds']:
                        raise TimeoutError('Heavy-job slot wait exhausted study budget')
                    time.sleep(0.2)
            row = run_trial(
                out, len(rows), method, profile, sample, ratio, entries[method], sources
            )
        rows.append(row)
        checkpoint()
        print(
            json.dumps(
                dict(
                    trial=row['trial_id'],
                    status=row['status'],
                    bytes=row.get('complete_bytes'),
                    wall=row['process_wall_seconds'],
                )
            ),
            flush=True,
        )

    try:
        for method in METHODS:
            for sample in samples:
                if sample['split'] == 'calibration':
                    for profile in PROFILES[method]:
                        perform(method, profile, sample, 0.0005)
        ids = [s['id'] for s in samples if s['split'] == 'calibration']
        selections = {m: select_profile(rows, m, ids, PROFILES[m]) for m in METHODS}
        dump(out / 'calibration-selection.json', selections)
        report['selections'] = selections
        report['selection_sha256'] = sha(out / 'calibration-selection.json')
        checkpoint()
        for method in METHODS:
            if selections[method]['status'] != 'selected':
                report['skipped_evaluation'][method] = 18
                checkpoint()
                continue
            for sample in samples:
                if sample['split'] == 'evaluation':
                    for ratio in RATIOS:
                        perform(method, selections[method]['profile'], sample, ratio)
        report['source_unchanged'] = source_hashes() == sources
        report['binary_unchanged'] = {
            m: sha(entries[m]['binary']) == entries[m]['binary_sha256'] for m in METHODS
        }
        if not report['source_unchanged'] or not all(report['binary_unchanged'].values()):
            raise ValueError('Final source/executable identity changed')
        report['status'] = 'complete'
        report['all_evaluation_passed'] = all(
            a['comparison_complete'] for a in report['aggregates']
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path)
    for name in [
        'data-manifest',
        'native-calibration',
        'native-evaluation',
        'mdz-binary',
        'mdz-author',
        'hrtc-binary',
        'hrtc-author',
        'output-dir',
    ]:
        p.add_argument('--' + name, type=Path)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(value is None for name, value in vars(args).items() if name != 'worker'):
        p.error(
            'Provide data/native records, both binaries/author manifests and an output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
