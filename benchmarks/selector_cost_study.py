"""Paired, bounded old/new selector measurements with immutable old workers.

The coordinator runs existing worker entry points from two different source
roots. It never imports the old numerical modules into the new interpreter.
Every output is new; historical reports, source snapshots and packets stay put.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

from benchmarks import dt4d_sequence, unified
from trajectory_common import experiment_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)
ARMS = ('old', 'new')
PACKAGES = ('trajectory_common', 'trajectory_codec', 'trajectory_agent', 'benchmarks')


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError('Need bounded regular study metadata')
    return json.loads(path.read_text())


def tree_hashes(root):
    root = Path(root)
    paths = sorted(path for name in PACKAGES for path in (root / name).glob('*.py'))
    if not paths or len(paths) > 256 or sum(path.stat().st_size for path in paths) > 8 << 20:
        raise MemoryError('Frozen numerical source tree exceeds its finite scope')
    if any(path.is_symlink() for path in paths):
        raise ValueError('Source snapshots cannot contain symlinks')
    return {str(path.relative_to(root)): runtime.sha(path) for path in paths}


def check_reference(report, scope, hardware):
    p = report.get('protocol', {})
    rows = report.get('rows', [])
    expected = 216 if scope == 'primary' else 36
    methods = unified.definitions() if scope == 'primary' else dt4d_sequence.definitions()
    if (
        report.get('status') != 'complete'
        or report.get('all_cases_passed') is not True
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('expected_cases') != expected
        or report.get('finished_cases') != expected
        or len(rows) != expected
        or any(row.get('status') != 'pass' for row in rows)
        or report.get('failed_cases') != 0
        or p.get('methods') != methods
        or p.get('limits') != LIMITS
        or p.get('hardware') != hardware
        or p.get('ratios') != list(unified.RATIOS)
        or p.get('repeats') != unified.REPEATS
        or p.get('diagnostic_subset') is not False
        or report.get('protocol_sha256') != runtime.identity(p)
    ):
        raise ValueError('Historical reference changed its complete scope/profile/host/budget')
    samples = [s for s in p['samples'] if s['split'] == 'evaluation']
    keys = [(row['method'], row['sample_id'], row['epsilon_ratio']) for row in rows]
    required = {
        (method, s['id'], ratio) for method in methods for s in samples for ratio in unified.RATIOS
    }
    if len(samples) != 6 or len(keys) != len(set(keys)) or set(keys) != required:
        raise ValueError('Historical reference lacks six complete evaluation fields')
    return p


def verify_old_source(root, reference, zip_path):
    expected = reference['protocol']['source_sha256']
    zip_path = Path(zip_path)
    if zip_path.is_symlink() or not zip_path.is_file() or zip_path.stat().st_size > 8 << 20:
        raise ValueError('Need a bounded regular old source ZIP')
    if runtime.sha(zip_path) != reference['protocol']['measured_source_zip_sha256']:
        raise ValueError('Old source ZIP changed from the immutable reference')
    if tree_hashes(root) != expected:
        raise ValueError('Old worker root differs from its complete frozen source map')
    with zipfile.ZipFile(zip_path) as archive:
        if sum(info.file_size for info in archive.infolist()) > 32 << 20:
            raise MemoryError('Old source ZIP exceeds its expansion cap')
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError('Old source ZIP inventory differs')
        import hashlib

        if any(
            hashlib.sha256(archive.read(name)).hexdigest() != digest
            for name, digest in expected.items()
        ):
            raise ValueError('Old source ZIP bytes differ from its source inventory')
    return expected


def make_pairs(scope, references):
    """Finite order fixed before timing; arm order alternates for every pair."""
    samples = {
        name: [s for s in r['protocol']['samples'] if s['split'] == 'evaluation']
        for name, r in references.items()
    }
    finite = []
    if scope == 'primary':
        for index in range(6):
            corpora = ('cloth', 'dt4d') if index % 2 == 0 else ('dt4d', 'cloth')
            for corpus in corpora:
                for ratio in unified.RATIOS:
                    finite.append((corpus, samples[corpus][index], ratio, 'selector-four'))
    elif scope == 'sequence':
        for sample in samples['dt4d']:
            for ratio in unified.RATIOS:
                methods = list(dt4d_sequence.definitions())
                # Counterbalance block-policy order as well as old/new order.
                if (len(finite) // 2) % 2:
                    methods.reverse()
                finite.extend(('dt4d', sample, ratio, method) for method in methods)
    else:
        raise ValueError('Unknown paired scope')
    return [
        dict(
            pair_id=index,
            corpus=corpus,
            sample_id=sample['id'],
            sample=sample,
            epsilon_ratio=ratio,
            method=method,
            arm_order=list(ARMS if index % 2 == 0 else ARMS[::-1]),
        )
        for index, (corpus, sample, ratio, method) in enumerate(finite)
    ]


def phase_path(study, row, phase):
    name = row.get(phase + '_process', {}).get('trial_id')
    if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid phase witness identity')
    return Path(study) / 'trials' / name


def attach_witness(study, row, protocol=None):
    """Certify equality fields from producer AND final supervised snapshots."""
    if row.get('status') != 'pass':
        return row
    for phase in ('encode', 'decode'):
        folder = phase_path(study, row, phase)
        actual = read(folder / 'result.json')
        supervised = read(folder / 'row.json')
        if protocol is not None:
            request = read(folder / 'request.json')
            samples = {s['id']: s for s in protocol['samples']}
            if (
                request.get('phase') != phase
                or request.get('method') != row['method']
                or request.get('epsilon_ratio') != row['epsilon_ratio']
                or request.get('epsilon') != row['epsilon']
                or request.get('sample') != samples.get(row['sample_id'])
                or request.get('definition') != protocol['methods'][row['method']]
                or request.get('source_sha256') != protocol['source_sha256']
            ):
                raise ValueError(
                    'Historical raw phase request differs from its frozen scope/source'
                )
        fields = ['archive_sha256', 'complete_bytes', phase + '_repetitions']
        fields += (
            ['metrics']
            if phase == 'encode'
            else ['independent_audit', 'source_loaded_after_all_decode_timers']
        )
        if (
            actual.get('status') != 'pass'
            or supervised.get('status') != 'pass'
            or supervised.get('process_returncode') != 0
            or supervised.get('supervisor_timeout') is True
            or any(actual.get(k) != row.get(k) or supervised.get(k) != row.get(k) for k in fields)
        ):
            raise ValueError('Merged equality fields differ from immutable supervised witnesses')
        if phase == 'decode':
            digest = actual.get('warmup_decoded_sha256')
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or supervised.get('warmup_decoded_sha256') != digest
                or any(rep.get('decoded_sha256') != digest for rep in row['decode_repetitions'])
            ):
                raise ValueError('Full decoder lacks a stable source-free warmup identity')
            row['warmup_decoded_sha256'] = digest
            for key in ('frame_queries', 'extra_audit_decode'):
                if key in actual:
                    if supervised.get(key) != actual[key]:
                        raise ValueError('Indexed decoder witnesses disagree')
                    row[key] = actual[key]
    return row


def quality_identity(row):
    audit = row.get('independent_audit', {})
    keys = (
        'audit_passed',
        'full_coverage',
        'visible_samples',
        'exact_original_timestamps',
        'exact_original_identities',
        'max_error',
        'rms_error',
    )
    return {key: audit.get(key) for key in keys}


def choice_identity(row):
    metrics = row.get('metrics', {})
    if 'selection' in metrics:
        return metrics['selection'].get('selected_counts')
    return metrics.get('selected_label')


def frame_identity(row):
    return [
        dict(
            frame=query['frame'],
            expected=query['expected_full_decode_frame_sha256'],
            repetitions=[r['frame_sha256'] for r in query['repetitions']],
        )
        for query in row.get('frame_queries', [])
    ]


def compare_rows(old, new, historical):
    if any(row.get('status') != 'pass' for row in (old, new, historical)):
        return dict(
            status='failed',
            all_equal=False,
            reason='An arm or historical witness failed; no partial size wins',
        )
    checks = {}
    for name, row in (('new', new), ('historical', historical)):
        checks[name + '_packet'] = row['archive_sha256'] == old['archive_sha256']
        checks[name + '_bytes'] = row['complete_bytes'] == old['complete_bytes']
        checks[name + '_all_encode_packets'] = len(row['encode_repetitions']) == 3 and all(
            rep['archive_sha256'] == old['archive_sha256']
            and rep['complete_bytes'] == old['complete_bytes']
            for rep in row['encode_repetitions']
        )
        checks[name + '_decoded'] = row['warmup_decoded_sha256'] == old['warmup_decoded_sha256']
        checks[name + '_quality'] = quality_identity(row) == quality_identity(old)
        checks[name + '_choice'] = choice_identity(row) == choice_identity(old)
        checks[name + '_frames'] = frame_identity(row) == frame_identity(old)
    checks['old_all_encode_packets'] = len(old['encode_repetitions']) == 3 and all(
        rep['archive_sha256'] == old['archive_sha256']
        and rep['complete_bytes'] == old['complete_bytes']
        for rep in old['encode_repetitions']
    )
    return dict(
        status='pass' if all(checks.values()) else 'mismatch',
        all_equal=all(checks.values()),
        checks=checks,
        complete_bytes=old['complete_bytes'],
        archive_sha256=old['archive_sha256'],
        decoded_sha256=old['warmup_decoded_sha256'],
        selected=choice_identity(old),
    )


def prepared_evidence(samples):
    evidence = {}
    for sample in samples:
        directory = Path(sample['positions_path']).parent
        for name, item in sample['prepared_files'].items():
            path = directory / name
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != item['bytes']
                or runtime.sha(path) != item['sha256']
            ):
                raise ValueError('Original complete prepared field changed')
            evidence[str(path)] = item['sha256']
    return evidence


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Paired study needs a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    machine = unified.hardware()
    dt_path = args.dt4d_reference.resolve(strict=True)
    dt = read(dt_path / 'report.json')
    check_reference(dt, 'primary', machine)
    old_root = args.old_source_dir.resolve(strict=True)
    old_sources = verify_old_source(old_root, dt, dt_path / 'measured-source.zip')
    paths = {'dt4d': dt_path}
    references = {'dt4d': dt}
    if args.scope == 'primary':
        paths['cloth'] = args.cloth_reference.resolve(strict=True)
        references['cloth'] = read(paths['cloth'] / 'report.json')
        check_reference(references['cloth'], 'primary', machine)
    else:
        paths['dt4d'] = args.sequence_reference.resolve(strict=True)
        references['dt4d'] = read(paths['dt4d'] / 'report.json')
        seq = check_reference(references['dt4d'], 'sequence', machine)
        for key in (
            'samples',
            'source_sha256',
            'data_manifest_sha256',
            'methods_config_sha256',
            'authors',
        ):
            expected = (
                {'mdz': dt['protocol']['authors']['mdz']}
                if key == 'authors'
                else dt['protocol'][key]
            )
            if seq.get(key) != expected:
                raise ValueError('Historical sequence changed its DT4D/source/author scope')
    methods_path = args.methods.resolve(strict=True)
    config = read(methods_path)
    authors, evidence = unified.validate_authors(
        config, {'selector-four': unified.definitions()['selector-four']}
    )
    for reference in references.values():
        p = reference['protocol']
        if (
            p['methods_config_sha256'] != runtime.sha(methods_path)
            or p['authors']['mdz'] != authors['mdz']
        ):
            raise ValueError('Paired study changed its pinned MDZ executable/configuration')
    sources = unified.source_hashes()
    pairs = make_pairs(args.scope, references)
    evidence[str(methods_path)] = runtime.sha(methods_path)
    evidence.update(prepared_evidence(pair['sample'] for pair in pairs))
    for path in set(paths.values()) | {dt_path}:
        for name in ('report.json', 'protocol.json', 'measured-source.zip'):
            evidence[str(path / name)] = runtime.sha(path / name)
    evidence.update({str(old_root / name): digest for name, digest in old_sources.items()})
    historical = {}
    for corpus, reference in references.items():
        retained = out / 'historical' / corpus
        retained.mkdir(parents=True)
        for name in ('report.json', 'protocol.json'):
            shutil.copyfile(paths[corpus] / name, retained / name)
        for row in reference['rows']:
            if row['method'] in (
                {'selector-four'} if args.scope == 'primary' else dt4d_sequence.definitions()
            ):
                copied = attach_witness(paths[corpus], copy.deepcopy(row), reference['protocol'])
                historical[corpus, row['sample_id'], row['epsilon_ratio'], row['method']] = copied
                for phase in ('encode', 'decode'):
                    original = phase_path(paths[corpus], row, phase)
                    destination = retained / 'trials' / original.name
                    destination.mkdir(parents=True)
                    for name in ('request.json', 'result.json', 'row.json'):
                        shutil.copyfile(original / name, destination / name)
                        evidence[str(original / name)] = runtime.sha(original / name)
        if runtime.sha(retained / 'report.json') != runtime.sha(paths[corpus] / 'report.json'):
            raise ValueError('Historical third-arm report changed while copying')
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    shutil.copyfile(dt_path / 'measured-source.zip', out / 'old-measured-source.zip')
    views = {}
    view_paths = {}
    view_evidence = {}
    for corpus in references:
        for arm in ARMS:
            view = out / (corpus + '-' + arm)
            view.mkdir()
            view_paths[corpus, arm] = view
            before = references[corpus]['protocol']
            methods = (
                {'selector-four': before['methods']['selector-four']}
                if args.scope == 'primary'
                else before['methods']
            )
            p = copy.deepcopy(before)
            p.update(
                methods=methods,
                authors=authors,
                source_sha256=old_sources if arm == 'old' else sources,
                evidence_sha256=dict(evidence),
                diagnostic_subset=False,
                planned_cases=[
                    {k: pair[k] for k in ('sample_id', 'epsilon_ratio', 'method')}
                    for pair in pairs
                    if pair['corpus'] == corpus
                ],
                paired_arm=arm,
                paired_scope=args.scope,
                paired_corpus=corpus,
                historical_report_sha256=runtime.sha(paths[corpus] / 'report.json'),
                scope='Already-seen complete '
                + corpus
                + ' fields; contemporaneous frozen-source versus exact optimized-source selector replay',
            )
            shutil.copyfile(
                out / ('old-measured-source.zip' if arm == 'old' else 'measured-source.zip'),
                view / 'measured-source.zip',
            )
            p['measured_source_zip_sha256'] = runtime.sha(view / 'measured-source.zip')
            runtime.dump(view / 'protocol.json', p)
            views[corpus, arm] = dict(
                schema=1,
                status='running',
                protocol=p,
                protocol_sha256=runtime.identity(p),
                rows=[],
                expected_cases=sum(pair['corpus'] == corpus for pair in pairs),
            )
            view_evidence[corpus, arm] = dict(
                evidence,
                **{
                    str(view / 'protocol.json'): runtime.sha(view / 'protocol.json'),
                    str(view / 'measured-source.zip'): runtime.sha(view / 'measured-source.zip'),
                },
            )
    protocol = dict(
        schema=1,
        scope=args.scope,
        limits=LIMITS,
        repeats=3,
        ratios=list(unified.RATIOS),
        hardware=machine,
        old_source_dir=str(old_root),
        source_sha256=sources,
        old_source_sha256=old_sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        old_source_zip_sha256=runtime.sha(out / 'old-measured-source.zip'),
        references={
            corpus: dict(path=str(path), report_sha256=runtime.sha(path / 'report.json'))
            for corpus, path in paths.items()
        },
        evidence_sha256=dict(evidence),
        planned_pairs=[{k: v for k, v in pair.items() if k != 'sample'} for pair in pairs],
        substudies=[
            dict(corpus=corpus, arm=arm, path=path.name)
            for (corpus, arm), path in view_paths.items()
        ],
        order='Alternate old/new versus new/old per pair; primary corpus order reverses on odd field indices and sequence block-policy order alternates per field/bound, balancing each corpus/policy and error ceiling',
        scope_note='Both corpora are development-known; no data/profile/error/coverage retuning; historical packets are independent equality witnesses, not timing controls',
        equality='All repeated winning packet hashes, source-free full decoded hashes, first-packet source quality and selected label/block counts; indexed frame hashes for sequence',
        decoder_timing='Existing isolated worker boundaries unchanged; source loading occurs only after full/frame timers',
    )
    runtime.dump(out / 'protocol.json', protocol)
    evidence[str(out / 'protocol.json')] = runtime.sha(out / 'protocol.json')
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=runtime.identity(protocol),
        rows=[],
        pairs=[],
        expected_cases=2 * len(pairs),
        expected_pairs=len(pairs),
    )
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')

    def checkpoint():
        for key, view in views.items():
            view.update(
                finished_cases=len(view['rows']),
                failed_cases=sum(row['status'] != 'pass' for row in view['rows']),
            )
            runtime.dump(view_paths[key] / 'report.json', view)
        report.update(
            elapsed_seconds=time.monotonic() - started,
            finished_cases=len(report['rows']),
            finished_pairs=len(report['pairs']),
            failed_cases=sum(row['status'] != 'pass' for row in report['rows']),
            unequal_pairs=sum(not pair['comparison']['all_equal'] for pair in report['pairs']),
        )
        runtime.dump(out / 'report.json', report)

    def preflight():
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Paired study cumulative deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen paired source/evidence changed')
        disk = sum(path.stat().st_size for path in out.rglob('*') if path.is_file())
        if disk + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Paired study disk reserve exhausted')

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
            for pair in pairs:
                corpus = pair['corpus']
                observed = {}
                for arm in pair['arm_order']:
                    key = corpus, arm
                    view = views[key]
                    folder = view_paths[key]
                    root = old_root if arm == 'old' else ROOT
                    source = old_sources if arm == 'old' else sources
                    module = (
                        'benchmarks.dt4d_sequence'
                        if args.scope == 'sequence'
                        else 'benchmarks.dt4d_study'
                        if corpus == 'dt4d'
                        else 'benchmarks.unified'
                    )
                    definition = view['protocol']['methods'][pair['method']]

                    def phase_run(phase, extra=None):
                        preflight()
                        entry = dict(
                            phase=phase,
                            definition=definition,
                            authors=authors,
                            evidence_sha256=view_evidence[key],
                        )
                        if extra:
                            entry.update(extra)
                        return runtime.run_trial(
                            folder,
                            2 * len(report['rows']) + (phase == 'decode'),
                            pair['method'],
                            phase,
                            pair['sample'],
                            pair['epsilon_ratio'],
                            entry,
                            source,
                            root=root,
                            worker_module=module,
                            limits=LIMITS,
                        )

                    encoding = phase_run('encode')
                    decoding = None
                    if encoding['status'] == 'pass':
                        decoding = phase_run(
                            'decode',
                            dict(
                                archive_path=encoding['archive_path'],
                                archive_sha256=encoding['archive_sha256'],
                            ),
                        )
                    row = attach_witness(folder, unified.merge_case(encoding, decoding))
                    view['rows'].append(row)
                    observed[arm] = row
                    report['rows'].append(
                        dict(
                            pair_id=pair['pair_id'],
                            corpus=corpus,
                            arm=arm,
                            sample_id=pair['sample_id'],
                            epsilon_ratio=pair['epsilon_ratio'],
                            method=pair['method'],
                            status=row['status'],
                        )
                    )
                    checkpoint()
                witness = historical[
                    corpus, pair['sample_id'], pair['epsilon_ratio'], pair['method']
                ]
                comparison = compare_rows(observed['old'], observed['new'], witness)
                report['pairs'].append(
                    dict(
                        pair_id=pair['pair_id'],
                        corpus=corpus,
                        sample_id=pair['sample_id'],
                        epsilon_ratio=pair['epsilon_ratio'],
                        method=pair['method'],
                        arm_order=pair['arm_order'],
                        comparison=comparison,
                    )
                )
                checkpoint()
                print(json.dumps(report['pairs'][-1]), flush=True)
        preflight()
        for view in views.values():
            view.update(
                status='complete',
                source_unchanged=True,
                evidence_unchanged=True,
                all_cases_passed=all(row['status'] == 'pass' for row in view['rows']),
            )
        report.update(
            status='complete',
            source_unchanged=True,
            evidence_unchanged=True,
            all_cases_passed=all(row['status'] == 'pass' for row in report['rows']),
            all_pairs_exact=all(pair['comparison']['all_equal'] for pair in report['pairs']),
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return (
        0
        if report['status'] == 'complete'
        and report.get('all_cases_passed')
        and report.get('all_pairs_exact')
        else 2
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('primary', 'sequence'), required=True)
    for name in (
        'old-source-dir',
        'cloth-reference',
        'dt4d-reference',
        'sequence-reference',
        'methods',
        'output-dir',
    ):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    required = [
        'old_source_dir',
        'dt4d_reference',
        'methods',
        'output_dir',
        'cloth_reference' if args.scope == 'primary' else 'sequence_reference',
    ]
    if any(getattr(args, name) is None for name in required):
        parser.error('Need frozen source/reference/configuration and new output paths')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
