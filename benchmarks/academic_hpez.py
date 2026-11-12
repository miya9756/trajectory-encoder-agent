"""Bounded author-implementation HPEZ baseline on the frozen cloth cases.

This is an additional scientific-array comparison, not a specialist mesh-codec
reproduction. Layout is selected only on calibration. Native results stay frozen.
"""

from __future__ import annotations
import argparse, hashlib, json, math, os, resource, signal, subprocess, sys, time
from pathlib import Path
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ('planes-nt', 'planes-tn', 'joint-dnt')
AUTHOR_COMMIT = 'a506cb0b1599f810c6f56e75edfdc418f9fd226f'
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=512 << 20,
    worker_soft_address_space_bytes=512 << 20,
    worker_hard_address_space_bytes=1024 << 20,
    author_child_address_space_bytes=1024 << 20,
    concurrent_address_space_bound_bytes=2 << 30,
    trial_wall_seconds=90,
    trial_cpu_upper_bound_seconds=90,
    study_wall_seconds=1800,
    native_archive_disk_cap_bytes=256 << 20,
    max_work_bytes=256 << 20,
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def limits(worker=False):
    return runtime.install_limits(worker, limits=LIMITS, parent_cpu_seconds=120)


def source_hashes():
    files = [
        *runtime.source_files(ROOT),
        *sorted((ROOT / 'trajectory_codec').rglob('*.py')),
        ROOT / 'trajectory_agent/mesh.py',
        ROOT / 'benchmarks/cloth_mesh.py',
        ROOT / 'benchmarks/hpez_reference.py',
        Path(__file__).resolve(),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def select_layout(rows):
    scores = []
    for layout in LAYOUTS:
        subset = [r for r in rows if r['layout'] == layout]
        if len(subset) == 3 and all(r['status'] == 'pass' for r in subset):
            scores.append((sum(r['complete_bytes'] for r in subset), LAYOUTS.index(layout), layout))
    if not scores:
        raise ValueError('No layout passed all three calibration clips within budget')
    total, _, layout = min(scores)
    return dict(
        layout=layout,
        calibration_complete_bytes=total,
        rule='smallest sum of complete passing archives on the three calibration clips; ties follow frozen layout order',
    )


def worker(request):
    limits(True)
    from benchmarks.cloth_mesh import _prepared_record
    from benchmarks.hpez_reference import encode_candidate
    import numpy as np

    q = json.loads(Path(request).read_text())
    out = Path(q['trial_dir'])
    sample = q['sample']
    start = time.monotonic()
    phase = 'preflight'
    before = source_hashes()
    assert before == q['source_sha256'], 'Benchmark source changed'
    try:
        _prepared_record(sample)
        x = np.load(sample['positions_path'], mmap_mode='r', allow_pickle=False)
        clock = np.load(sample['times_path'], allow_pickle=False)
        faces = np.load(sample['triangles_path'], allow_pickle=False)
        phase = 'encode-decode-audit'
        blob, metrics = encode_candidate(
            x,
            clock,
            faces,
            q['epsilon'],
            binary=Path(q['binary']),
            layout=q['layout'],
            author_commit=AUTHOR_COMMIT,
            max_work_bytes=LIMITS['max_work_bytes'],
            wall_seconds=LIMITS['trial_wall_seconds'] - 2,
        )
        assert metrics['max_error'] <= q['epsilon'], 'Fresh Euclidean audit failed'
        assert source_hashes() == before, 'Benchmark source changed during trial'
        for name, key in [
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        ]:
            assert sha(sample[key]) == sample['prepared_files'][name]['sha256']
        phase = 'artifact'
        target = out / 'native.hpezm'
        assert not target.exists()
        target.write_bytes(blob)
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        row = dict(
            status='pass',
            complete_bytes=len(blob),
            archive_path=str(target),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            metrics=metrics,
            elapsed_seconds=time.monotonic() - start,
            cpu_seconds=own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime,
            max_process_rss_mib=max(own.ru_maxrss, children.ru_maxrss) / 1024,
            rss_scope='maximum observed individual-process peak; not the sum of concurrent RSS; concurrent address-space caps bound the job',
            source_sha256_before=before,
            source_sha256_after=source_hashes(),
        )
    except (Exception,) as error:
        row = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - start,
        )
    row = runtime.record_worker_result(row, contract_id=MESH_CONTRACT, phase=phase)
    dump(out / 'result.json', row)
    return 0 if row['status'] == 'pass' else 2


def run_trial(output, index, sample, ratio, layout, binary, sources, scale):
    name = f'{index:03d}-{sample["id"]}-{ratio:g}-{layout}'
    folder = output / 'trials' / name
    folder.mkdir(parents=True)
    request = dict(
        sample=sample,
        epsilon_ratio=ratio,
        epsilon=scale * ratio,
        layout=layout,
        binary=str(binary),
        source_sha256=sources,
        trial_dir=str(folder),
    )
    dump(folder / 'request.json', request)
    started = time.monotonic()
    execution = runtime.execute_worker(
        folder,
        root=ROOT,
        worker_module='benchmarks.academic_hpez',
        wall_seconds=LIMITS['trial_wall_seconds'],
    )
    code = execution['returncode']
    if (folder / 'result.json').is_file():
        row = json.loads((folder / 'result.json').read_text())
    else:
        row = dict(
            status='budget_failure',
            complete_bytes=None,
            error=f'Worker exited {code} without a complete result',
            resource_measurement_missing_reason='worker_exited_without_result',
        )
    row.update(
        trial_id=name,
        sample_id=sample['id'],
        split=sample['split'],
        epsilon_ratio=ratio,
        epsilon=scale * ratio,
        layout=layout,
        process_wall_seconds=time.monotonic() - started,
        process_returncode=code,
    )
    if execution['launch_error'] is not None:
        error = execution['launch_error']
        row.update(
            status='failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            resource_measurement_missing_reason='worker_not_started',
        )
    row = runtime.supervise_result(
        row,
        returncode=code,
        timed_out=execution['timed_out'],
        has_result=(folder / 'result.json').is_file(),
        nonzero_result_error='Process did not exit successfully',
    )
    row = runtime.attach_trial_result(
        row, contract_id=MESH_CONTRACT, origin='experiment-supervisor', phase='trial'
    )
    dump(folder / 'row.json', row)
    return row


def run(args):
    limits()
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Study directory must be fresh')
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.cloth_mesh import _prepared_record, validate_manifest

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    original = json.loads(args.native_evaluation.read_text())
    if (
        original['status'] != 'complete'
        or original['split'] != 'evaluation'
        or len(original['rows']) != 180
    ):
        raise ValueError('Expected the completed frozen native evaluation')
    if original['protocol']['data_manifest_sha256'] != sha(args.data_manifest):
        raise ValueError('Native and academic cases differ')
    sources = source_hashes()
    binary = args.binary.resolve(strict=True)
    samples = [
        dict(s, initial_bbox_diagonal=_prepared_record(s)['initial_bbox_diagonal'])
        for s in data['samples']
    ]
    protocol = dict(
        schema=1,
        paper='HPEZ / QoZ2, SIGMOD2024, DOI10.1145/3639259',
        author_commit=AUTHOR_COMMIT,
        author_binary_sha256=sha(binary),
        author_handoff_sha256=sha(args.author_handoff),
        adapter_source_sha256=sources,
        data_manifest_sha256=sha(args.data_manifest),
        native_evaluation_sha256=sha(args.native_evaluation),
        samples=samples,
        calibration_layouts=list(LAYOUTS),
        calibration_ratio=0.0005,
        evaluation_ratios=[0.0001, 0.0005, 0.001],
        native_flags=['-q', '4', '-T', 'CR', '-M', 'ABS'],
        scalar_bound='nextafter(epsilon/sqrt(3),0); componentwise cube is conservative relative to a Euclidean ball; fresh float32 Euclidean audit remains required',
        selection_scope='single layout frozen by summed complete calibration bytes, not per-evaluation-case minimum',
        prior_scope='Original six evaluation cases reused as an additional baseline, not new unseen evaluation; prior native results remain immutable',
        representation_context='HPEZ sees whole-field scalar arrays; native point policies use128-track packets, mesh-graph sees a whole field',
        limits=LIMITS,
    )
    dump(out / 'protocol.json', protocol)
    rows = []
    report = dict(
        schema=1,
        status='running',
        protocol_sha256=identity(protocol),
        protocol=protocol,
        rows=rows,
        selection=None,
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - started
        report['complete_archive_bytes'] = sum(r.get('complete_bytes') or 0 for r in rows)
        dump(out / 'report.json', report)

    def trial(sample, ratio, layout):
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Cumulative study wall cap reached')
        if (
            sum(r.get('complete_bytes') or 0 for r in rows) + 32 * (1 << 20)
            > LIMITS['native_archive_disk_cap_bytes']
        ):
            raise MemoryError('Conservative archive disk cap reached')
        if source_hashes() != sources or sha(binary) != protocol['author_binary_sha256']:
            raise ValueError('Code or author binary changed')
        row = run_trial(
            out, len(rows), sample, ratio, layout, binary, sources, sample['initial_bbox_diagonal']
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
        for sample in samples:
            if sample['split'] == 'calibration':
                for layout in LAYOUTS:
                    trial(sample, 0.0005, layout)
        selection = select_layout(rows)
        dump(out / 'calibration-selection.json', selection)
        report['selection'] = selection
        report['selection_sha256'] = sha(out / 'calibration-selection.json')
        checkpoint()
        for sample in samples:
            if sample['split'] == 'evaluation':
                for ratio in [0.0001, 0.0005, 0.001]:
                    trial(sample, ratio, selection['layout'])
        if source_hashes() != sources:
            raise ValueError('Final source differs')
        report['status'] = 'complete'
        report['source_unchanged'] = True
        report['author_binary_unchanged'] = sha(binary) == protocol['author_binary_sha256']
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path)
    p.add_argument('--data-manifest', type=Path)
    p.add_argument('--native-evaluation', type=Path)
    p.add_argument('--binary', type=Path)
    p.add_argument('--author-handoff', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, name) is None
        for name in ['data_manifest', 'native_evaluation', 'binary', 'author_handoff', 'output_dir']
    ):
        p.error(
            'Provide data manifest, native evaluation, binary, author handoff and output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
