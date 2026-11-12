"""Bounded shared-work ablation beside the unchanged unified measurement driver.

The primary performance round uses ``benchmarks.unified`` without changing its
timing boundaries. This driver repeats only the four-member selector with
request-local work reuse disabled. Mandatory complete position audits remain on.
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

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)
METHOD = 'selector-no-reuse'
_BASE_DEFINITIONS = unified.definitions


def definitions():
    definition = copy.deepcopy(_BASE_DEFINITIONS()['selector-four'])
    definition['options']['reuse_work'] = False
    return {METHOD: definition}


def _expanded_definitions():
    return dict(_BASE_DEFINITIONS(), **definitions())


def read(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError('Need a bounded complete saved report')
    return json.loads(path.read_text())


def check_reference(report, manifest_sha, hardware, *, current_source=None):
    """Reject data, profile, budget or machine drift before any measured work."""
    if (
        report.get('status') != 'complete'
        or report.get('all_cases_passed') is not True
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('expected_cases') != 216
        or report.get('finished_cases') != 216
        or len(report.get('rows', [])) != 216
    ):
        raise ValueError('Need the completed 216-case unified reference')
    protocol = report['protocol']
    if (
        report.get('protocol_sha256') != runtime.identity(protocol)
        or protocol.get('data_manifest_sha256') != manifest_sha
        or protocol.get('methods') != _BASE_DEFINITIONS()
        or protocol.get('ratios') != list(unified.RATIOS)
        or protocol.get('repeats') != unified.REPEATS
        or protocol.get('limits') != LIMITS
        or protocol.get('hardware') != hardware
        or protocol.get('diagnostic_subset') is not False
    ):
        raise ValueError('Reference differs from the frozen data/profile/hardware/budget plan')
    if any(row.get('status') != 'pass' for row in report['rows']):
        raise ValueError('Reference contains a failed complete case')
    if current_source is not None and protocol.get('source_sha256') != current_source:
        raise ValueError('Primary and ablation numerical sources must be identical')
    return protocol


def worker(path):
    # A process-local extension lets the existing worker enforce the ablation's
    # exact definition. No historical driver file or global encoder is edited.
    unified.definitions = _expanded_definitions
    return unified.worker(path)


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Performance ablation requires a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.component_study import prepare_samples, snapshot

    manifest_path = args.data_manifest.resolve(strict=True)
    methods_path = args.methods.resolve(strict=True)
    reference_dir = args.reference_study.resolve(strict=True)
    reference_path = reference_dir / 'report.json'
    reference = read(reference_path)
    config = read(methods_path)
    manifest = read(manifest_path)
    sources = unified.source_hashes()
    machine = unified.hardware()
    old = check_reference(reference, runtime.sha(manifest_path), machine)
    methods = definitions()
    authors, evidence = unified.validate_authors(config, methods)
    evidence.update(
        {
            str(path): runtime.sha(path)
            for path in (
                manifest_path,
                methods_path,
                reference_path,
                reference_dir / 'protocol.json',
                reference_dir / 'measured-source.zip',
            )
        }
    )
    if authors.get('mdz') != old['authors'].get('mdz'):
        raise ValueError('Pinned MDZ identity differs from the unified reference')
    primary_sha = None
    if args.primary_study is not None:
        primary_path = args.primary_study.resolve(strict=True) / 'report.json'
        primary = read(primary_path)
        check_reference(primary, runtime.sha(manifest_path), machine, current_source=sources)
        primary_sha = runtime.sha(primary_path)
        evidence[str(primary_path)] = primary_sha
    samples = prepare_samples(manifest)
    if samples != old['samples']:
        raise ValueError(
            'Prepared original inputs or normalization differ from the unified reference'
        )
    plan = [
        (sample, ratio)
        for sample in samples
        if sample['split'] == 'evaluation'
        for ratio in unified.RATIOS
    ]
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= len(plan):
            raise ValueError('Diagnostic case limit outside the finite plan')
        plan = plan[: args.case_limit]
    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        samples=samples,
        methods=methods,
        authors=authors,
        limits=LIMITS,
        repeats=unified.REPEATS,
        ratios=list(unified.RATIOS),
        data_manifest_sha256=runtime.sha(manifest_path),
        methods_config_sha256=runtime.sha(methods_path),
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=machine,
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=METHOD) for s, r in plan],
        diagnostic_subset=args.case_limit is not None or args.primary_study is None,
        normalization=old['normalization'],
        observation_contract=old['observation_contract'],
        byte_scope=old['byte_scope'],
        timing_contract=old['timing_contract'],
        scope=old['scope'],
        selection=old['selection'],
        performance_round='Exact same four-member selector and complete audits; request-local work reuse disabled only',
        reference_report_sha256=runtime.sha(reference_path),
        primary_report_sha256=primary_sha,
        baseline_timing_scope='Saved earlier same-host unified study; not a contemporaneous baseline rerun',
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
        expected_cases=len(plan),
    )

    def checkpoint():
        report.update(
            elapsed_seconds=time.monotonic() - started,
            finished_cases=len(report['rows']),
            failed_cases=sum(row['status'] != 'pass' for row in report['rows']),
        )
        runtime.dump(out / 'report.json', report)

    def phase_run(index, sample, ratio, phase, extra=None):
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Performance ablation cumulative wall deadline')
        if not unified.unchanged(evidence) or unified.source_hashes() != sources:
            raise ValueError('Frozen source/data/configuration/decoder changed')
        disk = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if disk + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Performance ablation disk reserve exhausted')
        entry = dict(
            phase=phase, definition=methods[METHOD], authors=authors, evidence_sha256=evidence
        )
        if extra:
            entry.update(extra)
        return runtime.run_trial(
            out,
            index,
            METHOD,
            phase,
            sample,
            ratio,
            entry,
            sources,
            root=ROOT,
            worker_module='benchmarks.performance_study',
            limits=LIMITS,
        )

    checkpoint()
    try:
        with runtime.LOCK.open('a') as lock:
            while True:
                if (
                    time.monotonic() - started + LIMITS['trial_wall_seconds']
                    > LIMITS['study_wall_seconds']
                ):
                    raise TimeoutError('Performance ablation heavy-job lock deadline')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for index, (sample, ratio) in enumerate(plan):
                encoding = phase_run(2 * index, sample, ratio, 'encode')
                decoding = None
                if encoding['status'] == 'pass':
                    decoding = phase_run(
                        2 * index + 1,
                        sample,
                        ratio,
                        'decode',
                        dict(
                            archive_path=encoding['archive_path'],
                            archive_sha256=encoding['archive_sha256'],
                        ),
                    )
                row = unified.merge_case(encoding, decoding)
                report['rows'].append(row)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=len(plan),
                            method=METHOD,
                            sample=sample['id'],
                            ratio=ratio,
                            status=row['status'],
                            bytes=row['complete_bytes'],
                        )
                    ),
                    flush=True,
                )
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Final frozen source/data/configuration changed')
        report.update(
            status='complete',
            all_cases_passed=all(row['status'] == 'pass' for row in report['rows']),
            source_unchanged=True,
            evidence_unchanged=True,
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' and report.get('all_cases_passed') else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        'worker',
        'data-manifest',
        'methods',
        'reference-study',
        'primary-study',
        'output-dir',
    ):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, name) is None
        for name in ('data_manifest', 'methods', 'reference_study', 'output_dir')
    ):
        parser.error('Provide frozen data/methods/reference and fresh output paths')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
