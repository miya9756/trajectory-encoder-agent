"""Fresh complete-field DT4D evaluation with the existing unified timers.

Only input preparation and the predeclared corpus change. Authored executables,
candidate profiles, quality ratios, accepted-encode/source-free-decode timing and
resource ceilings remain fixed before measurement. This module imports no
numerical library until a bounded worker or prepared-input check requests one.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from benchmarks import dt4d_data, unified
from trajectory_common import experiment_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)


def read_report(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError('Need a bounded regular saved report')
    return json.loads(path.read_text())


def frozen_methods(plan):
    methods = plan.get('methods')
    if (
        methods != unified.definitions()
        or plan.get('methods_sha256') != runtime.identity(methods)
        or plan.get('ratios') != list(unified.RATIOS)
        or plan.get('repeats') != unified.REPEATS
        or plan.get('limits') != LIMITS
        or plan.get('expected_cases') != 216
    ):
        raise ValueError('Fresh study changed predeclared profiles, bounds, repetitions or budgets')
    return methods


def check_reference(report, methods, config_sha):
    p = report.get('protocol', {})
    if (
        report.get('status') != 'complete'
        or report.get('all_cases_passed') is not True
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('expected_cases') != 216
        or report.get('finished_cases') != 216
        or len(report.get('rows', [])) != 216
        or any(r.get('status') != 'pass' for r in report.get('rows', []))
        or p.get('methods') != methods
        or p.get('repeats') != unified.REPEATS
        or p.get('ratios') != list(unified.RATIOS)
        or p.get('limits') != LIMITS
        or p.get('methods_config_sha256') != config_sha
        or report.get('protocol_sha256') != runtime.identity(p)
        or p.get('diagnostic_subset') is not False
    ):
        raise ValueError('Need the complete frozen prior profile/timing reference')
    return p


def check_primary(primary, plan, samples, data_sha, sources, hardware, authors):
    """Shared complete-DT4D study guard; completed failures remain evidence."""
    p = primary.get('protocol', {})
    rows = primary.get('rows', [])
    failed = sum(row.get('status') != 'pass' for row in rows)
    if (
        primary.get('status') != 'complete'
        or primary.get('source_unchanged') is not True
        or primary.get('evidence_unchanged') is not True
        or primary.get('expected_cases') != 216
        or primary.get('finished_cases') != 216
        or len(rows) != 216
        or any(r.get('status') not in ('pass', 'failed') for r in rows)
        or primary.get('failed_cases') != failed
        or primary.get('all_cases_passed') is not (failed == 0)
        or any(r.get('status') == 'failed' and r.get('complete_bytes') is not None for r in rows)
        or p.get('data_manifest_sha256') != data_sha
        or p.get('source_sha256') != sources
        or p.get('methods') != plan['methods']
        or p.get('repeats') != unified.REPEATS
        or p.get('ratios') != list(unified.RATIOS)
        or p.get('samples') != samples
        or p.get('methods_config_sha256') != plan['author_config']['sha256']
        or p.get('limits') != LIMITS
        or p.get('hardware') != hardware
        or p.get('diagnostic_subset') is not False
        or p.get('authors', {}).get('mdz') != authors['mdz']
        or primary.get('protocol_sha256') != runtime.identity(p)
    ):
        raise ValueError('Experiment needs the exact complete current fresh-data primary')
    expected = {(m, s['id'], r) for m in plan['methods'] for s in samples for r in unified.RATIOS}
    actual = [
        (r.get('method'), r.get('sample_id'), r.get('epsilon_ratio')) for r in primary['rows']
    ]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Primary reference lacks the complete finite case set')
    return p


def worker(path):
    # The original unified worker hard-codes the cloth prepared-file checker.
    # Replace only that input guard in this isolated child; timers, public APIs,
    # decoder isolation and original-position audits remain the original code.
    from benchmarks import cloth_mesh

    original = cloth_mesh._prepared_record
    cloth_mesh._prepared_record = dt4d_data.validate_prepared_sample
    try:
        return unified.worker(path)
    finally:
        cloth_mesh._prepared_record = original


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Fresh study requires a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_manifest.resolve(strict=True)
    manifest = dt4d_data.read_json(manifest_path)
    plan_path = Path(manifest['frozen_plan_path']).resolve(strict=True)
    plan = dt4d_data.validate_plan(plan_path, manifest['frozen_plan_sha256'])
    methods = frozen_methods(plan)
    methods_path = args.methods.resolve(strict=True)
    if runtime.sha(methods_path) != plan['author_config']['sha256']:
        raise ValueError('Fresh study changed the pre-geometry authored configuration')
    prior_path = args.reference_study.resolve(strict=True) / 'report.json'
    reference = read_report(prior_path)
    old = check_reference(reference, methods, runtime.sha(methods_path))
    if args.methods_include:
        names = args.methods_include.split(',')
        if not names or len(names) != len(set(names)) or any(name not in methods for name in names):
            raise ValueError('Unknown or duplicate diagnostic method')
        methods = {name: methods[name] for name in names}
    authors, evidence = unified.validate_authors(dt4d_data.read_json(methods_path), methods)
    if any(author != old['authors'].get(name) for name, author in authors.items()):
        raise ValueError('Fresh study changed pinned authored executables/decoders')
    samples = dt4d_data.prepare_samples(manifest)
    evidence.update(
        {
            str(path): runtime.sha(path)
            for path in (
                manifest_path,
                plan_path,
                Path(plan['header_inventory']['path']),
                methods_path,
                prior_path,
            )
        }
    )
    sources = unified.source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    finite = [
        (sample, ratio, name) for sample in samples for ratio in unified.RATIOS for name in methods
    ]
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= len(finite):
            raise ValueError('Diagnostic case limit outside finite plan')
        finite = finite[: args.case_limit]
    ordered = []
    for i in range(0, len(finite), len(methods)):
        block = finite[i : i + len(methods)]
        rotation = (i // len(methods)) % len(block)
        ordered.extend(block[rotation:] + block[:rotation])
    finite = ordered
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
        frozen_input_plan_sha256=manifest['frozen_plan_sha256'],
        header_inventory_sha256=plan['header_inventory']['sha256'],
        pre_geometry_selection=plan['recipe'],
        dataset=plan['dataset'],
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
        diagnostic_subset=bool(args.case_limit is not None or args.methods_include),
        normalization='epsilon=ratio*complete original first-frame bbox diagonal D0; original coordinate units; one D0 for every block',
        observation_contract='Every original DT4D float32 base-plus-offset XYZ and vertex; complete original uint32 topology; exact float64 frame-index clock; no source fps is available',
        byte_scope=old['byte_scope'],
        timing_contract=old['timing_contract'],
        scope='Six fresh DT4D fields selected from metadata before geometry decoding; frozen prior profiles, no retuning; every original vertex/frame retained',
        selection=old['selection'],
        profile_timing_reference_report_sha256=runtime.sha(prior_path),
        source_preparation=manifest['preparation'],
        source_preparation_code_sha256=manifest['preparation_source_sha256'],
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

    def phase_run(index, method, sample, ratio, phase, extra=None):
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Fresh study cumulative wall deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen source/data/configuration/decoder changed')
        if (
            dt4d_data.disk_bytes(out) + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Fresh study disk reserve exhausted')
        entry = dict(
            phase=phase, definition=methods[method], authors=authors, evidence_sha256=evidence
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
            worker_module='benchmarks.dt4d_study',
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
                    raise TimeoutError('Fresh study heavy-job lock deadline')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for index, (sample, ratio, method) in enumerate(finite):
                encoding = phase_run(2 * index, method, sample, ratio, 'encode')
                decoding = None
                if encoding['status'] == 'pass':
                    decoding = phase_run(
                        2 * index + 1,
                        method,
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
                            expected=len(finite),
                            method=method,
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
    for name in ('worker', 'data-manifest', 'methods', 'reference-study', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--methods-include')
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, name) is None
        for name in ('data_manifest', 'methods', 'reference_study', 'output_dir')
    ):
        parser.error(
            'Need prepared fresh data, frozen methods, prior profile reference and new output paths'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
