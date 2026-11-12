#!/usr/bin/env python3
"""Optional, separately budgeted completion of an interrupted unified study.

The numerical project is immutable. Completed cases (including failures) are
never retried. Normally exited orphan phases may be reused; unobserved partial
attempts remain explicit extra costs. This driver is orchestration provenance,
not a new numerical algorithm. It never edits the original study directory.
"""

from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def key(row):
    return (row['method'], row['sample_id'], float(row['epsilon_ratio']))


def planned_map(protocol):
    result = {}
    for row in protocol['planned_cases']:
        value = key(row)
        if value in result:
            raise ValueError('Duplicate planned case')
        result[value] = row
    return result


def completed_map(report):
    planned = planned_map(report['protocol'])
    result = {}
    for row in report['rows']:
        value = key(row)
        if value not in planned or value in result:
            raise ValueError('Invalid/duplicate completed case')
        if row.get('status') not in ('pass', 'failed'):
            raise ValueError('Completed case has unknown outcome')
        result[value] = row
    return result


def folder_key(q):
    return (q['method'], q['sample']['id'], float(q['epsilon_ratio']))


def inventory(study, protocol):
    """Keep authoritative supervisor records distinct from producer snapshots."""
    result = {}
    all_phases = []
    planned = planned_map(protocol)
    for folder in sorted((Path(study) / 'trials').glob('*')):
        request = folder / 'request.json'
        if not folder.is_dir() or not request.is_file():
            continue
        q = json.loads(request.read_text())
        value = folder_key(q)
        phase = q.get('phase')
        if value not in planned or phase not in ('encode', 'decode'):
            raise ValueError('Trial outside original frozen plan')
        if (
            q.get('source_sha256') != protocol['source_sha256']
            or q.get('definition') != protocol['methods'][q['method']]
            or q.get('authors') != protocol['authors']
        ):
            raise ValueError('Trial differs from frozen numerical identity')
        sample = next(s for s in protocol['samples'] if s['id'] == value[1])
        if q['sample'] != sample or q['epsilon'] != sample['initial_bbox_diagonal'] * value[2]:
            raise ValueError('Trial source/normalization differs')
        slot = (value, phase)
        if slot in result:
            raise ValueError('Multiple original attempts at one phase are not supported')
        record_path = folder / 'row.json'
        authoritative = json.loads(record_path.read_text()) if record_path.is_file() else None
        if authoritative is not None and (
            key(authoritative) != value
            or authoritative.get('profile') != phase
            or authoritative.get('epsilon') != q['epsilon']
        ):
            raise ValueError('Supervisor record identity differs from request')
        snapshot = folder / 'result.json'
        producer = json.loads(snapshot.read_text()) if snapshot.is_file() else None
        entry = dict(
            folder=str(folder.resolve()),
            request_sha256=sha(request),
            row_sha256=sha(record_path) if record_path.is_file() else None,
            key=list(value),
            phase=phase,
            supervisor_record=authoritative,
            producer_snapshot=producer,
            final_measurements_known=authoritative is not None,
        )
        result[slot] = entry
        all_phases.append(entry)
    return result, all_phases


def accepted_phase(entry):
    if entry is None:
        return False
    row = entry['supervisor_record']
    return (
        row is not None
        and row.get('status') == 'pass'
        and row.get('process_returncode') == 0
        and not row.get('supervisor_timeout')
    )


def validate_reusable(entry, phase):
    if not accepted_phase(entry):
        raise ValueError('Only normally exited supervised phases may be reused')
    row = entry['supervisor_record']
    reps = row.get(phase + '_repetitions', [])
    if len(reps) != 3:
        raise ValueError('Reusable phase does not have three measured repetitions')
    field = 'verified_encode_seconds' if phase == 'encode' else 'decode_seconds'
    if any(
        not isinstance(r.get(field), (int, float)) or not math.isfinite(r[field]) or r[field] < 0
        for r in reps
    ):
        raise ValueError('Invalid reusable timing samples')
    if phase == 'encode':
        path = Path(row['archive_path'])
        if (
            not path.is_file()
            or path.stat().st_size != row['complete_bytes']
            or sha(path) != row['archive_sha256']
        ):
            raise ValueError('Reusable original archive changed')
    quality = row.get('independent_audit', {})
    if (
        quality.get('audit_passed') is not True
        or quality.get('full_coverage') is not True
        or quality.get('max_error', math.inf) > row['epsilon']
    ):
        raise ValueError('Reusable phase lacks an accepted original-source audit')
    return row


def costs(entries):
    """Never turn an interrupted phase's producer snapshot into final costs."""
    rows = []
    for entry in entries:
        supervised = entry['supervisor_record']
        if supervised is None:
            rows.append(
                dict(
                    folder=entry['folder'],
                    phase=entry['phase'],
                    status='unobserved',
                    cpu_seconds=None,
                    process_wall_seconds=None,
                    max_individual_process_rss_mib=None,
                    missing_reason='no authoritative supervisor row; producer snapshots are retained separately',
                    producer_snapshot=entry['producer_snapshot'],
                )
            )
        else:
            rows.append(
                dict(
                    folder=entry['folder'],
                    phase=entry['phase'],
                    status=supervised.get('status'),
                    cpu_seconds=supervised.get('cpu_seconds'),
                    process_wall_seconds=supervised.get('process_wall_seconds'),
                    max_individual_process_rss_mib=supervised.get('max_individual_process_rss_mib'),
                )
            )
    known_cpu = [r['cpu_seconds'] for r in rows if r['cpu_seconds'] is not None]
    known_wall = [r['process_wall_seconds'] for r in rows if r['process_wall_seconds'] is not None]
    return dict(
        scope='All supervised worker phases, including failed and orphan attempts; coordinator elapsed is reported by execution segment',
        phases=rows,
        phase_count=len(rows),
        known_cpu_seconds=sum(known_cpu),
        unknown_cpu_phases=len(rows) - len(known_cpu),
        total_cpu_seconds=sum(known_cpu) if len(known_cpu) == len(rows) else None,
        known_process_wall_seconds=sum(known_wall),
        unknown_wall_phases=len(rows) - len(known_wall),
        total_process_wall_seconds=sum(known_wall) if len(known_wall) == len(rows) else None,
    )


def with_phase_paths(row, study):
    row = copy.deepcopy(row)
    paths = {}
    for phase in ('encode', 'decode'):
        record = row.get(phase + '_process')
        paths[phase] = (
            str((Path(study) / 'trials' / record['trial_id']).resolve())
            if record and record.get('trial_id')
            else None
        )
    row['phase_paths'] = paths
    return row


def assemble(original, continuation, combined_dir):
    """Create a separate metadata-only full report; original files stay intact."""
    original = Path(original).resolve()
    continuation = Path(continuation).resolve()
    combined_dir = Path(combined_dir).resolve()
    first = json.loads((original / 'report.json').read_text())
    second = json.loads((continuation / 'report.json').read_text())
    expected = planned_map(first['protocol'])
    merged = completed_map(first)
    original_sha = sha(original / 'report.json')
    if second['protocol']['original_report_sha256'] != original_sha:
        raise ValueError('Original report changed before assembly')
    if (
        second['protocol_sha256'] != identity(second['protocol'])
        or second['protocol'].get('source_sha256') != first['protocol']['source_sha256']
        or second['protocol'].get('methods') != first['protocol']['methods']
        or second['protocol'].get('limits') != first['protocol']['limits']
        or second['protocol'].get('hardware') != first['protocol'].get('hardware')
    ):
        raise ValueError('Continuation numerical protocol identity differs')
    if sha(continuation / 'measured-source.zip') != sha(original / 'measured-source.zip'):
        raise ValueError('Continuation numerical source snapshot differs')
    if (
        sha(continuation / 'orchestration-driver.py')
        != second['protocol']['orchestration_driver_sha256']
    ):
        raise ValueError('Frozen continuation orchestration driver changed')
    rows = {k: with_phase_paths(v, original) for k, v in merged.items()}
    for row in second['rows']:
        value = key(row)
        if value not in expected or value in rows:
            raise ValueError('Continuation overlaps or invents a completed case')
        rows[value] = copy.deepcopy(row)
    complete = set(rows) == set(expected)
    ordered = [rows[k] for k in expected if k in rows]
    _, original_phases = inventory(original, first['protocol'])
    _, extra_phases = inventory(continuation, first['protocol'])
    if combined_dir.exists() and any(combined_dir.iterdir()):
        raise ValueError('Combined metadata directory must be new/empty')
    combined_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original / 'protocol.json', combined_dir / 'protocol.json')
    shutil.copyfile(original / 'measured-source.zip', combined_dir / 'measured-source.zip')
    if (original / 'methods.json').is_file():
        shutil.copyfile(original / 'methods.json', combined_dir / 'methods.json')
    segments = []
    for name, folder, report in [
        ('original', original, first),
        ('continuation', continuation, second),
    ]:
        segments.append(
            dict(
                id=name,
                study_dir=str(folder),
                report_path=str(folder / 'report.json'),
                report_sha256=sha(folder / 'report.json'),
                protocol_sha256=report['protocol_sha256'],
                status=report['status'],
                elapsed_seconds=report['elapsed_seconds'],
                limits=report['protocol']['limits'],
                measured_source_zip_sha256=sha(folder / 'measured-source.zip'),
            )
        )
    segments[1].update(
        driver_path=str(continuation / 'orchestration-driver.py'),
        driver_sha256=second['protocol']['orchestration_driver_sha256'],
    )
    result = dict(
        schema=1,
        status='complete' if complete and second['status'] == 'complete' else 'incomplete',
        protocol=first['protocol'],
        protocol_sha256=first['protocol_sha256'],
        rows=ordered,
        expected_cases=len(expected),
        finished_cases=len(ordered),
        failed_cases=sum(r['status'] != 'pass' for r in ordered),
        all_cases_passed=complete and all(r['status'] == 'pass' for r in ordered),
        execution_segments=segments,
        execution_scope='Two separately capped serial segments with identical frozen numerical code/profiles/data; not one 45-minute run',
        summed_segment_elapsed_seconds=sum(s['elapsed_seconds'] for s in segments),
        elapsed_seconds=sum(s['elapsed_seconds'] for s in segments),
        execution_costs=costs(original_phases + extra_phases),
        orchestration_driver_sha256=second['protocol']['orchestration_driver_sha256'],
        driver_path=str(continuation / 'orchestration-driver.py'),
        driver_sha256=second['protocol']['orchestration_driver_sha256'],
        assembly_driver_path=str(Path(__file__).resolve()),
        assembly_driver_sha256=sha(__file__),
        source_unchanged=second.get('source_unchanged', False),
        evidence_unchanged=second.get('evidence_unchanged', False),
        original_report_unchanged=sha(original / 'report.json') == original_sha,
        case_set_proof=dict(
            expected=len(expected),
            assembled=len(rows),
            unique=len(rows),
            complete=complete,
            completed_original_cases=len(merged),
            continuation_cases=len(second['rows']),
        ),
    )
    dump(combined_dir / 'report.json', result)
    return result


def install_parent_limits():
    # Limits precede both metadata assembly and numerical project imports.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    ):
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))


def run(args):
    project = args.project.resolve(strict=True)
    sys.path.insert(0, str(project))
    from benchmarks import unified as u
    from trajectory_common import experiment_runtime as runtime

    started = time.monotonic()
    original = args.original.resolve(strict=True)
    out = args.output_dir.resolve()
    original_report_path = original / 'report.json'
    original_report_sha = sha(original_report_path)
    first = json.loads(original_report_path.read_text())
    p = first['protocol']
    if (
        first.get('status') != 'incomplete'
        or first.get('error_type') != 'TimeoutError'
        or first.get('error') != 'Unified study cumulative wall deadline'
    ):
        raise ValueError('Fallback is restricted to the original global coordinator wall deadline')
    if (
        p.get('diagnostic_subset')
        or len(p['planned_cases']) != 216
        or p['methods'] != u.definitions()
        or p['limits'] != u.LIMITS
    ):
        raise ValueError('Original is not the exact full frozen unified study')
    current_hardware = u.hardware()
    if current_hardware != p['hardware']:
        raise ValueError(
            'Continuation hardware, Python/package versions, affinity or thread environment differs'
        )
    if (
        first['protocol_sha256'] != identity(p)
        or sha(original / 'measured-source.zip') != p['measured_source_zip_sha256']
        or u.source_hashes() != p['source_sha256']
    ):
        raise ValueError('Original numerical source/protocol identity differs')
    input_files = {}
    for sample in p['samples']:
        for name, field in (
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        ):
            input_files[str(Path(sample[field]).resolve())] = sample['prepared_files'][name][
                'sha256'
            ]
    if not u.unchanged(dict(p['evidence_sha256'], **input_files)):
        raise ValueError('Original calibration/input/author evidence changed')
    expected = planned_map(p)
    completed = completed_map(first)
    pending = [value for value in expected if value not in completed]
    if not pending:
        raise ValueError('No unfinished cases; do not create another segment')
    old_inventory, old_phases = inventory(original, p)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Continuation output must be new/empty')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original / 'measured-source.zip', out / 'measured-source.zip')
    shutil.copyfile(__file__, out / 'orchestration-driver.py')
    cache = original / 'numba-cache'
    if cache.is_dir():
        paths = list(cache.rglob('*'))
        if (
            len(paths) > 2048
            or sum(f.stat().st_size for f in paths if f.is_file()) > 64 << 20
            or any(f.is_symlink() for f in paths)
        ):
            raise MemoryError('Warm JIT cache seed exceeds bounded scope')
        shutil.copytree(cache, out / 'numba-cache')
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    evidence = dict(p['evidence_sha256'])
    evidence.update(input_files)
    evidence[str(original_report_path)] = original_report_sha
    evidence[str(original / 'protocol.json')] = sha(original / 'protocol.json')
    evidence[str(original / 'measured-source.zip')] = sha(original / 'measured-source.zip')
    evidence[str(Path(__file__).resolve())] = sha(__file__)
    evidence[str(out / 'orchestration-driver.py')] = sha(out / 'orchestration-driver.py')
    protocol = dict(
        schema=1,
        mode='unified-continuation',
        original_study=str(original),
        original_report_sha256=original_report_sha,
        original_protocol_sha256=first['protocol_sha256'],
        source_sha256=p['source_sha256'],
        methods=p['methods'],
        authors=p['authors'],
        samples=p['samples'],
        limits=u.LIMITS,
        repeats=3,
        ratios=list(u.RATIOS),
        planned_cases=[expected[v] for v in pending],
        measured_source_zip_sha256=sha(out / 'measured-source.zip'),
        orchestration_driver_sha256=sha(__file__),
        evidence_sha256=evidence,
        hardware=current_hardware,
        continuation_rule='Only unmerged cases. Completed pass/failure rows are preserved without retry. Normally exited accepted orphan phases may be reused after immutable archive checks. Unobserved partial attempts retain unknown final costs.',
        timing_contract=p['timing_contract'],
        scope=p['scope'],
        cumulative_scope='One additional separately capped 2700-second segment; combined reports charge both segments and every orphan attempt',
    )
    dump(out / 'protocol.json', protocol)
    evidence = dict(evidence)
    evidence[str(out / 'protocol.json')] = sha(out / 'protocol.json')
    evidence[str(out / 'measured-source.zip')] = sha(out / 'measured-source.zip')
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=identity(protocol),
        rows=[],
        expected_cases=len(pending),
        original_report_sha256=original_report_sha,
        orphan_attempts=[entry for entry in old_phases if tuple(entry['key']) in set(pending)],
        phase_reuse=[],
        source_unchanged=False,
        evidence_unchanged=False,
    )
    samples = {s['id']: s for s in p['samples']}
    next_index = 0

    def checkpoint():
        report.update(
            elapsed_seconds=time.monotonic() - started,
            finished_cases=len(report['rows']),
            failed_cases=sum(r['status'] != 'pass' for r in report['rows']),
        )
        dump(out / 'report.json', report)

    def perform(value, phase, extra=None):
        nonlocal next_index
        if (
            time.monotonic() - started + u.LIMITS['trial_wall_seconds']
            > u.LIMITS['study_wall_seconds']
        ):
            raise TimeoutError('Continuation segment cumulative wall deadline')
        if u.source_hashes() != p['source_sha256'] or not u.unchanged(evidence):
            raise ValueError('Frozen source/evidence changed')
        if (
            sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
            + u.LIMITS['trial_disk_reserve_bytes']
            > u.LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Continuation segment disk reserve exhausted')
        method, sample_id, ratio = value
        entry = dict(
            phase=phase,
            definition=p['methods'][method],
            authors=p['authors'],
            evidence_sha256=evidence,
        )
        if extra:
            entry.update(extra)
        row = runtime.run_trial(
            out,
            next_index,
            method,
            phase,
            samples[sample_id],
            ratio,
            entry,
            p['source_sha256'],
            root=project,
            worker_module='benchmarks.unified',
            limits=u.LIMITS,
        )
        next_index += 1
        return row, str((out / 'trials' / row['trial_id']).resolve())

    checkpoint()
    try:
        with runtime.LOCK.open('a') as lock:
            while True:
                if (
                    time.monotonic() - started + u.LIMITS['trial_wall_seconds']
                    > u.LIMITS['study_wall_seconds']
                ):
                    raise TimeoutError('Continuation lock deadline')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for value in pending:
                old_encode = old_inventory.get((value, 'encode'))
                old_decode = old_inventory.get((value, 'decode'))
                encoding = None
                decoding = None
                encode_path = None
                decode_path = None
                if old_encode and old_encode['supervisor_record'] is not None:
                    encoding = old_encode['supervisor_record']
                    encode_path = old_encode['folder']
                    if accepted_phase(old_encode):
                        validate_reusable(old_encode, 'encode')
                    elif encoding.get('status') == 'pass':
                        raise ValueError('Orphan claims pass without a supervised normal exit')
                    report['phase_reuse'].append(
                        dict(
                            case=list(value),
                            phase='encode',
                            folder=encode_path,
                            status=encoding['status'],
                        )
                    )
                else:
                    # A producer result without a supervised normal exit is not reusable.
                    encoding, encode_path = perform(value, 'encode')
                if encoding['status'] == 'pass':
                    if old_decode and old_decode['supervisor_record'] is not None:
                        decoding = old_decode['supervisor_record']
                        decode_path = old_decode['folder']
                        if accepted_phase(old_decode):
                            validate_reusable(old_decode, 'decode')
                        elif decoding.get('status') == 'pass':
                            raise ValueError(
                                'Orphan decode claims pass without a supervised normal exit'
                            )
                        if decoding.get('status') == 'pass' and decoding.get(
                            'archive_sha256'
                        ) != encoding.get('archive_sha256'):
                            raise ValueError(
                                'Orphan decode belongs to a different archived witness'
                            )
                        report['phase_reuse'].append(
                            dict(
                                case=list(value),
                                phase='decode',
                                folder=decode_path,
                                status=decoding['status'],
                            )
                        )
                    else:
                        decoding, decode_path = perform(
                            value,
                            'decode',
                            dict(
                                archive_path=encoding['archive_path'],
                                archive_sha256=encoding['archive_sha256'],
                            ),
                        )
                row = u.merge_case(encoding, decoding)
                row['phase_paths'] = dict(encode=encode_path, decode=decode_path)
                row['execution_segments'] = dict(
                    encode='original'
                    if encode_path and Path(encode_path).is_relative_to(original)
                    else 'continuation',
                    decode='original'
                    if decode_path and Path(decode_path).is_relative_to(original)
                    else 'continuation'
                    if decode_path
                    else None,
                )
                report['rows'].append(row)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=len(pending),
                            method=value[0],
                            sample=value[1],
                            ratio=value[2],
                            status=row['status'],
                            bytes=row['complete_bytes'],
                        )
                    ),
                    flush=True,
                )
        if u.source_hashes() != p['source_sha256'] or not u.unchanged(evidence):
            raise ValueError('Final frozen source/evidence changed')
        report.update(
            status='complete',
            all_cases_passed=all(r['status'] == 'pass' for r in report['rows']),
            source_unchanged=True,
            evidence_unchanged=True,
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    result = assemble(original, out, args.combined_dir)
    return 0 if result['status'] == 'complete' and result['all_cases_passed'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'original', 'output-dir', 'combined-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--assemble-only', action='store_true')
    args = parser.parse_args(argv)
    install_parent_limits()
    if args.assemble_only:
        result = assemble(args.original, args.output_dir, args.combined_dir)
        return 0 if result['status'] == 'complete' else 2
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
