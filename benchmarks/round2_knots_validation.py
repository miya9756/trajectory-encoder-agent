"""Replay-only envelope acceptance correction for completed bbsolver rejections.

Preserves the original study and numerical profile. Repeats only cases whose
completed author output was rejected by our obsolete endpoint-span guard.
"""

from __future__ import annotations
import argparse, fcntl, json, resource, time
from pathlib import Path
from benchmarks import trajectory_baselines as base
from trajectory_common import experiment_runtime as runtime
from benchmarks import round2_knots as original
from trajectory_common.contracts import KNOT_PILOT_CONTRACT


def affected(rows):
    result = []
    for row in rows:
        if (
            row['method'] == 'bbsolver'
            and row['status'] == 'failed'
            and any(
                text in row.get('error', '')
                for text in ('Key span does not preserve pilot endpoints', 'clock outside key span')
            )
        ):
            result.append(row)
    keys = [(r['sample_id'], r['epsilon_ratio']) for r in result]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate original endpoint rejection')
    return result


def run(args):
    runtime.install_limits(limits=original.LIMITS)
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 2 << 30))
    start = time.monotonic()
    out = args.output_dir.resolve()
    if (out / 'report.json').exists() or (out / 'trials').exists():
        raise ValueError('Supplement output already has measurements')
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(args.original_study.read_text())
    old_hash = base.sha(args.original_study)
    if (
        old.get('status') != 'complete'
        or len(old['rows']) != 168
        or not all(
            old.get(k)
            for k in (
                'source_unchanged',
                'binary_unchanged',
                'evidence_unchanged',
                'prepared_unchanged',
                'author_source_unchanged',
            )
        )
    ):
        raise ValueError('Need final immutable original168-row study')
    original_zip = args.original_study.parent / 'measured-source.zip'
    if base.sha(original_zip) != old['protocol']['measured_source_zip_sha256']:
        raise ValueError('Original source ZIP differs')
    selected = affected(old['rows'])
    if not selected:
        raise ValueError('No affected completed envelope rejection exists')
    author = original.validate_author(args.author_manifest)
    for name in ('author_commit', 'binary', 'binary_sha256', 'source_file_hashes_sha256'):
        if author[name] != old['protocol']['author'][name]:
            raise ValueError('Author numerical engine changed')
    sources = original.source_hashes()
    previous = old['protocol']['source_sha256']
    changed = {
        name for name in set(sources) | set(previous) if sources.get(name) != previous.get(name)
    }
    if changed != {'benchmarks/bbsolver_reference.py', 'benchmarks/bbsolver_replay.cpp'}:
        raise ValueError('Only the two first-party acceptance guards may change')
    measured = dict(sources)
    relative = str(Path(__file__).resolve().relative_to(original.ROOT))
    measured[relative] = base.sha(Path(__file__))
    original.source_snapshot(out / 'validation-source.zip', measured)
    samples = {s['id']: s for s in old['protocol']['samples']}
    evidence = {
        str(args.original_study): old_hash,
        str(original_zip): base.sha(original_zip),
        str(args.author_manifest): base.sha(args.author_manifest),
        str(out / 'validation-source.zip'): base.sha(out / 'validation-source.zip'),
    }
    protocol = dict(
        schema=1,
        reason='Remove first-party endpoint-span rejection; unchanged author evaluator clamps outside keys',
        original_study_sha256=old_hash,
        source_sha256=measured,
        worker_source_sha256=sources,
        original_source_sha256=previous,
        changed_sources=sorted(changed),
        author=author,
        evidence_sha256=evidence,
        profile=original.BBSOLVER_PROFILE,
        selection_rule='Only original completed endpoint-envelope rejections; no timeouts or successful rows repeated',
        numeric_settings='Identical frozen original source samples, IDs, clock, epsilon, scalar tolerance, value kind, modes, fit options and author binary',
        limits=dict(original.LIMITS, parent_soft_address_space_bytes=384 << 20),
        rejected_original_trials=[r['trial_id'] for r in selected],
    )
    base.dump(out / 'protocol.json', protocol)
    rows = []
    report = dict(
        schema=1, status='running', original_study_sha256=old_hash, protocol=protocol, rows=rows
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - start
        base.dump(out / 'report.json', report)

    checkpoint()
    try:
        for prior in selected:
            if time.monotonic() - start + 90 > 900:
                raise TimeoutError('Validation supplement whole-study wall cap')
            if original.source_hashes() != sources or not original.check_author_files(author):
                raise ValueError('Fixed source/dependency changed')
            with base.LOCK.open('a') as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() - start + 90 > 900:
                            raise TimeoutError('Validation shared-lock deadline')
                        time.sleep(0.2)
                row = runtime.run_trial(
                    out,
                    len(rows),
                    'bbsolver',
                    original.BBSOLVER_PROFILE,
                    samples[prior['sample_id']],
                    prior['epsilon_ratio'],
                    dict(author=author),
                    sources,
                    root=original.ROOT,
                    limits=original.LIMITS,
                    worker_module='benchmarks.round2_knots',
                    contract_id=KNOT_PILOT_CONTRACT,
                )
            row['original_trial_id'] = prior['trial_id']
            row['original_status'] = prior['status']
            row['original_error'] = prior['error']
            rows.append(row)
            checkpoint()
            print(
                json.dumps(
                    dict(
                        original_trial=row['original_trial_id'],
                        status=row['status'],
                        bytes=row.get('complete_bytes'),
                    )
                ),
                flush=True,
            )
        report['source_unchanged'] = (
            original.source_hashes() == sources and base.sha(Path(__file__)) == measured[relative]
        )
        report['binary_unchanged'] = original.check_author_files(author)
        report['evidence_unchanged'] = all(
            base.sha(path) == value for path, value in evidence.items()
        )
        report['author_source_unchanged'] = original.validate_author(args.author_manifest) == author
        if not all(
            report[k]
            for k in (
                'source_unchanged',
                'binary_unchanged',
                'evidence_unchanged',
                'author_source_unchanged',
            )
        ):
            raise ValueError('Final supplement source/dependency/evidence identity differs')
        report['all_trials_passed'] = all(r['status'] == 'pass' for r in rows)
        report['status'] = 'complete'
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('original-study', 'author-manifest', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    return run(p.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
