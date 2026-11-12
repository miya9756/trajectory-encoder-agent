"""Fresh matched mesh timings on previously measured, unmodified fields.

This coordinator freezes the existing twelve profiles and original error
ceilings. Numerical work stays in the original unified/DT4D worker. Adjacent
field pairs reverse their complete method order at each bound, counterbalancing
every pair of methods within each six-field corpus and error ceiling.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import time

from benchmarks import unified
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)
ORDER = (
    'Three field pairs per bound; within each pair the second field uses '
    'the exact reverse method order. Pair rotations are 0, 4, 8 plus the '
    'bound index. Every method has mean position 5.5 and each pair of '
    'methods precedes the other three times at each bound.'
)


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError('Need bounded regular study metadata')
    return json.loads(path.read_text())


def balanced_plan(samples, methods, ratios=unified.RATIOS):
    """Return every evaluation field/bound/method exactly once, before timing."""
    samples = [s for s in samples if s['split'] == 'evaluation']
    if len(samples) != 6 or len({s['id'] for s in samples}) != 6 or not methods:
        raise ValueError('Matched mesh plan needs six distinct evaluation fields')
    names = list(methods)
    result = []
    for index, sample in enumerate(samples):
        for bound_index, ratio in enumerate(ratios):
            rotation = ((index // 2) * 4 + bound_index) % len(names)
            order = names[rotation:] + names[:rotation]
            if index % 2:
                order.reverse()
            result.extend((sample, ratio, method) for method in order)
    return result


def check_reference(report, config_sha):
    """Previous evidence fixes scope/profile, never supplies new timing data."""
    from benchmarks import dt4d_study

    methods = unified.definitions()
    p = dt4d_study.check_reference(report, methods, config_sha)
    samples = [s for s in p['samples'] if s['split'] == 'evaluation']
    balanced_plan(samples, methods)
    expected = {(s['id'], r, m) for s in samples for r in unified.RATIOS for m in methods}
    actual = [(r.get('sample_id'), r.get('epsilon_ratio'), r.get('method')) for r in report['rows']]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Previous evidence lacks the complete matched case set')
    return p, samples


def prepared_evidence(samples):
    files = {}
    for sample in samples:
        directory = Path(sample['positions_path']).parent
        for name, identity in sample['prepared_files'].items():
            path = directory / name
            if (
                Path(name).name != name
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != identity['bytes']
                or runtime.sha(path) != identity['sha256']
            ):
                raise ValueError('Original complete prepared field changed')
            files[str(path)] = identity['sha256']
    return files


def run_cases(
    out, protocol, finite, *, worker_module, evidence, started=None, contract_id=MESH_CONTRACT
):
    """Shared bounded supervisor; caller defines observation-specific workers."""
    started = time.monotonic() if started is None else started
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Matched study needs a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    sources = unified.source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = copy.deepcopy(protocol)
    protocol.update(
        schema=1,
        limits=LIMITS,
        repeats=unified.REPEATS,
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=dict(evidence),
        hardware=unified.hardware(),
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
    )
    runtime.dump(out / 'protocol.json', protocol)
    evidence = dict(evidence)
    evidence.update(
        {
            str(out / name): runtime.sha(out / name)
            for name in ('protocol.json', 'measured-source.zip')
        }
    )
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=runtime.identity(protocol),
        rows=[],
        expected_cases=len(finite),
    )

    def checkpoint():
        report.update(
            elapsed_seconds=time.monotonic() - started,
            finished_cases=len(report['rows']),
            failed_cases=sum(row['status'] != 'pass' for row in report['rows']),
        )
        runtime.dump(out / 'report.json', report)

    def preflight():
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Matched study cumulative wall deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen source/input/configuration/decoder changed')
        disk = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if disk + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Matched study disk reserve exhausted')

    def phase_run(index, sample, ratio, method, phase, extra=None):
        preflight()
        entry = dict(
            phase=phase,
            definition=protocol['methods'][method],
            authors=protocol['authors'],
            evidence_sha256=evidence,
        )
        if extra:
            entry.update(extra)
        return runtime.run_trial(
            out,
            index,
            method,
            phase,
            sample,
            ratio,
            entry,
            sources,
            root=ROOT,
            worker_module=worker_module,
            limits=LIMITS,
            contract_id=contract_id,
        )

    checkpoint()
    try:
        with runtime.LOCK.open('a') as lock:
            while True:
                preflight()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for index, (sample, ratio, method) in enumerate(finite):
                encoding = phase_run(2 * index, sample, ratio, method, 'encode')
                decoding = None
                if encoding['status'] == 'pass':
                    decoding = phase_run(
                        2 * index + 1,
                        sample,
                        ratio,
                        method,
                        'decode',
                        dict(
                            archive_path=encoding['archive_path'],
                            archive_sha256=encoding['archive_sha256'],
                        ),
                    )
                row = unified.merge_case(encoding, decoding)
                if row['status'] == 'pass':
                    from benchmarks.selector_cost_study import attach_witness

                    attach_witness(out, row)
                report['rows'].append(row)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=len(finite),
                            method=method,
                            sample=sample['id'],
                            epsilon=row['epsilon'],
                            status=row['status'],
                            bytes=row['complete_bytes'],
                            encode=row.get('encode_seconds', {}).get('median'),
                            decode=row.get('decode_seconds', {}).get('median'),
                        )
                    ),
                    flush=True,
                )
        preflight()
        report.update(
            status='complete',
            source_unchanged=True,
            evidence_unchanged=True,
            all_cases_passed=all(row['status'] == 'pass' for row in report['rows']),
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' and report.get('all_cases_passed') else 2


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    reference_path = args.reference_study.resolve(strict=True)
    methods_path = args.methods.resolve(strict=True)
    report = read(reference_path / 'report.json')
    previous, samples = check_reference(report, runtime.sha(methods_path))
    methods = unified.definitions()
    authors, evidence = unified.validate_authors(read(methods_path), methods)
    if authors != previous['authors']:
        raise ValueError('Matched study changed pinned authored executables/decoders')
    evidence.update(prepared_evidence(samples))
    for path in (
        methods_path,
        reference_path / 'report.json',
        reference_path / 'protocol.json',
        reference_path / 'measured-source.zip',
    ):
        evidence[str(path)] = runtime.sha(path)
    if (
        read(reference_path / 'protocol.json') != previous
        or runtime.sha(reference_path / 'measured-source.zip')
        != previous['measured_source_zip_sha256']
    ):
        raise ValueError('Previous immutable protocol/source snapshot changed')
    protocol = copy.deepcopy(previous)
    protocol.update(
        samples=samples,
        methods=methods,
        authors=authors,
        corpus=args.corpus,
        diagnostic_subset=False,
        method_order=ORDER,
        scope='Previously measured complete '
        + args.corpus
        + ' fields, unchanged data/error/profile scope; fresh current-source timings without retuning',
        timing_reference_report_sha256=runtime.sha(reference_path / 'report.json'),
        reference_timing_used=False,
    )
    return run_cases(
        args.output_dir,
        protocol,
        balanced_plan(samples, methods),
        worker_module='benchmarks.dt4d_study' if args.corpus == 'dt4d' else 'benchmarks.unified',
        evidence=evidence,
        started=started,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=('cloth', 'dt4d'), required=True)
    for name in ('reference-study', 'methods', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
