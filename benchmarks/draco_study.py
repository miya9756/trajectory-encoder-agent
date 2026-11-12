"""Separate frozen18-case Draco supplement; primary216 and indexed36 are unchanged.

Reuses the unified accepted-public-API and isolated source-free decoder worker,
three repetitions and all original DT4D frames/vertices under the same limits.
"""

from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
from benchmarks import dt4d_data, unified
from benchmarks.dt4d_study import check_primary, read_report
from trajectory_common import experiment_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)


def definitions():
    return {
        'draco': dict(module='benchmarks.draco_reference', author='draco', profile='mesh-id-qbound')
    }


def worker(path):
    # Only replace the frozen method table and prepared-input guard in this
    # isolated worker. All timing/audit/isolation boundaries remain unified.
    from benchmarks import cloth_mesh

    original_definitions = unified.definitions
    original_guard = cloth_mesh._prepared_record
    unified.definitions = definitions
    cloth_mesh._prepared_record = dt4d_data.validate_prepared_sample
    try:
        return unified.worker(path)
    finally:
        unified.definitions = original_definitions
        cloth_mesh._prepared_record = original_guard


def validate_author(path):
    from benchmarks.draco_reference import AUTHOR_COMMIT

    config = dt4d_data.read_json(path)
    author = config.get('authors', {}).get('draco', {})
    if author.get('author_commit') != AUTHOR_COMMIT:
        raise ValueError('Need the pinned official Draco author commit')
    binary = Path(author['binary']).resolve(strict=True)
    deps = author.get('decoder_files_sha256')
    if (
        not binary.is_file()
        or not os.access(binary, os.X_OK)
        or not 0 < binary.stat().st_size <= 64 << 20
        or not isinstance(deps, dict)
        or deps.get(str(binary)) != runtime.sha(binary)
        or not unified.unchanged(deps)
    ):
        raise ValueError('Draco executable/decoder identities changed')
    evidence = config.get('build_evidence_sha256')
    if not isinstance(evidence, dict) or not evidence or not unified.unchanged(evidence):
        raise ValueError('Need unchanged source gate/build/license provenance')
    return {'draco': dict(author, binary=str(binary))}, dict(deps, **evidence)


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Draco supplement needs a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_manifest.resolve(strict=True)
    manifest = dt4d_data.read_json(manifest_path)
    plan_path = Path(manifest['frozen_plan_path']).resolve(strict=True)
    plan = dt4d_data.validate_plan(plan_path, manifest['frozen_plan_sha256'])
    samples = dt4d_data.prepare_samples(manifest)
    if len(samples) != 6:
        raise ValueError('Supplement requires exactly the same six complete fresh DT4D fields')
    base_config_path = Path(plan['author_config']['path']).resolve(strict=True)
    if runtime.sha(base_config_path) != plan['author_config']['sha256']:
        raise ValueError('Frozen primary author configuration changed')
    expected_authors, base_evidence = unified.validate_authors(
        dt4d_data.read_json(base_config_path), plan['methods']
    )
    sources = unified.source_hashes()
    hardware = unified.hardware()
    reference_path = args.reference_study.resolve(strict=True) / 'report.json'
    reference = read_report(reference_path)
    old = check_primary(
        reference, plan, samples, runtime.sha(manifest_path), sources, hardware, expected_authors
    )
    methods = definitions()
    config_path = args.methods.resolve(strict=True)
    authors, evidence = validate_author(config_path)
    evidence.update(base_evidence)
    evidence.update(
        {
            str(path): runtime.sha(path)
            for path in (
                manifest_path,
                plan_path,
                base_config_path,
                config_path,
                reference_path,
                Path(plan['header_inventory']['path']),
            )
        }
    )
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    finite = [(sample, ratio, 'draco') for sample in samples for ratio in unified.RATIOS]
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= 18:
            raise ValueError('Diagnostic case limit outside frozen18')
        finite = finite[: args.case_limit]
    protocol = dict(
        schema=1,
        samples=samples,
        methods=methods,
        authors=authors,
        limits=LIMITS,
        repeats=3,
        ratios=list(unified.RATIOS),
        data_manifest_sha256=runtime.sha(manifest_path),
        methods_config_sha256=runtime.sha(config_path),
        frozen_input_plan_sha256=manifest['frozen_plan_sha256'],
        header_inventory_sha256=plan['header_inventory']['sha256'],
        dataset=plan['dataset'],
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=hardware,
        diagnostic_subset=args.case_limit is not None,
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
        normalization=old['normalization'],
        observation_contract=old['observation_contract'],
        byte_scope=old['byte_scope'],
        timing_contract=old['timing_contract'],
        scope='Separate static per-frame Draco mesh supplement on the same six complete DT4D fields; no temporal/SOTA claim',
        selection='Frozen Edgebreaker for fully referenced vertices, sequential for isolated vertices; lossless original IDs; at most three upward quantization attempts per frame, first audited pass',
        primary_report_sha256=runtime.sha(reference_path),
        primary_expected_cases=216,
        supplement_expected_cases=18,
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
            raise TimeoutError('Supplement cumulative wall deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen supplement source/data/decoder changed')
        if (
            dt4d_data.disk_bytes(out) + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Supplement disk reserve exhausted')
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
            worker_module='benchmarks.draco_study',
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
                    raise TimeoutError('Supplement shared lock deadline')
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
            raise ValueError('Final supplement source/evidence changed')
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
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, name) is None
        for name in ('data_manifest', 'methods', 'reference_study', 'output_dir')
    ):
        parser.error(
            'Need prepared DT4D data, pinned Draco build, complete primary study and fresh output'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
