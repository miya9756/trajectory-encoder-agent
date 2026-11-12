"""Bounded author-code comparisons on the immutable existing cloth split."""

from __future__ import annotations
import argparse, fcntl, hashlib, importlib, importlib.metadata, json, math, os, platform, resource, time, zipfile
from pathlib import Path
from benchmarks import trajectory_baselines as b
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'pfpl': 'trajectory_codec.author.reference_pfpl',
    'sperr': 'trajectory_codec.author.reference_sperr',
    'mixpiece': 'trajectory_codec.author.reference_mixpiece',
}
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    worker_soft_address_space_bytes=512 << 20,
    shared_idle_coordinator_address_space_bytes=384 << 20,
    concurrent_effective_address_space_bytes=2 << 30,
)


def sources(methods):
    result = b.source_hashes()
    for name in [
        'benchmarks/round2_codecs.py',
        *[MODULES[m].replace('.', '/') + '.py' for m in methods],
    ]:
        result[name] = b.sha(ROOT / name)
    return result


def files_unchanged(entry):
    return all(
        Path(p).is_file() and b.sha(p) == h for p, h in entry['decoder_files_sha256'].items()
    )


def freeze_selector(rows, selections):
    """Choose a finite two-attempt policy using calibration records only."""
    ranked = []
    for index, (method, selection) in enumerate(selections.items()):
        if selection['status'] != 'selected':
            continue
        cal = [
            r
            for r in rows
            if r['split'] == 'calibration'
            and r['method'] == method
            and r['profile'] == selection['profile']
        ]
        if (
            len(cal) != 3
            or len({r['sample_id'] for r in cal}) != 3
            or any(r['status'] != 'pass' for r in cal)
        ):
            raise ValueError('Incomplete selected calibration profile')
        ranked.append((sum(r['complete_bytes'] for r in cal), index, method))
    order = [r[2] for r in sorted(ranked)]
    return dict(
        schema=1,
        scope='Predeclared replay over the new author-codec families on already-seen development clips',
        fixed_method=order[0] if order else None,
        bounded_methods=order[:2],
        oracle_methods=order,
        selected_profiles={m: selections[m]['profile'] for m in order},
        rule='Rank families by pooled complete calibration bytes; fixed tries first, bounded tries first two and keeps smallest passing archive; oracle tries every eligible family',
        maximum_trials_per_case=min(2, len(order)),
        per_trial_wall_seconds=90,
        timing='Replay charges every attempted full encode, fresh decode and audit, including failures; no wall-clock speedup is inferred from reused evidence',
    )


def replay_selector(rows, policy, samples):
    """Charge actual attempts, retaining failures and finite-oracle byte regret."""
    lookup = {}
    for r in rows:
        if r['split'] != 'evaluation':
            continue
        if (
            r['method'] not in policy['selected_profiles']
            or r['profile'] != policy['selected_profiles'][r['method']]
        ):
            raise ValueError('Evaluation differs from frozen method/profile')
        key = (r['sample_id'], r['epsilon_ratio'], r['method'])
        if key in lookup:
            raise ValueError('Duplicate evaluation candidate')
        lookup[key] = r
    cases = []
    for sample in samples:
        if sample['split'] != 'evaluation':
            continue
        for ratio in b.RATIOS:
            case = dict(sample_id=sample['id'], epsilon_ratio=ratio, policies={})
            for label, methods in [
                ('fixed', [policy['fixed_method']] if policy['fixed_method'] else []),
                ('bounded_two', policy['bounded_methods']),
                ('finite_oracle', policy['oracle_methods']),
            ]:
                attempted = [lookup.get((sample['id'], ratio, m)) for m in methods]
                passing = [r for r in attempted if r is not None and r['status'] == 'pass']
                best = min(passing, key=lambda r: r['complete_bytes']) if passing else None
                case['policies'][label] = dict(
                    status='pass' if best else 'failed',
                    method=best['method'] if best else None,
                    complete_bytes=best['complete_bytes'] if best else None,
                    attempts=len(methods),
                    failures=sum(r is None or r['status'] != 'pass' for r in attempted),
                    charged_process_wall_seconds=sum(
                        r.get('process_wall_seconds', 0) for r in attempted if r
                    ),
                    known_cpu_seconds=sum(r.get('cpu_seconds') or 0 for r in attempted if r),
                    unknown_cpu_attempts=sum(
                        r is None or r.get('cpu_seconds') is None for r in attempted
                    ),
                    charged_cpu_seconds=sum(r['cpu_seconds'] for r in attempted)
                    if all(r is not None and r.get('cpu_seconds') is not None for r in attempted)
                    else None,
                    evidence_complete=all(r is not None for r in attempted),
                )
            cases.append(case)
    totals = []
    for ratio in b.RATIOS:
        group = [c for c in cases if c['epsilon_ratio'] == ratio]
        oracle = sum(c['policies']['finite_oracle']['complete_bytes'] or 0 for c in group)
        for label in ('fixed', 'bounded_two', 'finite_oracle'):
            p = [c['policies'][label] for c in group]
            complete = bool(p) and all(x['status'] == 'pass' and x['evidence_complete'] for x in p)
            size = sum(x['complete_bytes'] or 0 for x in p) if complete else None
            totals.append(
                dict(
                    policy=label,
                    epsilon_ratio=ratio,
                    comparison_complete=complete,
                    complete_bytes=size,
                    finite_oracle_byte_regret=size / oracle - 1
                    if size is not None
                    and oracle
                    and all(c['policies']['finite_oracle']['status'] == 'pass' for c in group)
                    else None,
                    attempts=sum(x['attempts'] for x in p),
                    failed_attempts=sum(x['failures'] for x in p),
                    charged_process_wall_seconds=sum(x['charged_process_wall_seconds'] for x in p),
                    known_cpu_seconds=sum(x['known_cpu_seconds'] for x in p),
                    unknown_cpu_attempts=sum(x['unknown_cpu_attempts'] for x in p),
                    charged_cpu_seconds=sum(x['charged_cpu_seconds'] for x in p)
                    if all(x['charged_cpu_seconds'] is not None for x in p)
                    else None,
                )
            )
    return dict(scope=policy['scope'], cases=cases, aggregates=totals)


def worker(path):
    runtime.install_limits(True, limits=LIMITS)
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 768 << 20))
    from benchmarks.cloth_mesh import _prepared_record
    import numpy as np

    q = json.loads(path.read_text())
    out = Path(q['trial_dir'])
    s = q['sample']
    started = time.monotonic()
    before = sources(q['methods'])
    phase = 'preflight'
    try:
        if before != q['source_sha256'] or not files_unchanged(q):
            raise ValueError('Frozen source/decoder changed')
        _prepared_record(s)
        x = np.load(s['positions_path'], mmap_mode='r', allow_pickle=False)
        clock = np.load(s['times_path'], allow_pickle=False)
        faces = np.load(s['triangles_path'], allow_pickle=False)
        mod = importlib.import_module(MODULES[q['method']])
        phase = 'encode-decode-audit'
        blob, m = mod.encode_candidate(
            x,
            clock,
            faces,
            q['epsilon'],
            binary=Path(q['binary']),
            profile=q['profile'],
            author_commit=q['author_commit'],
            max_work_bytes=256 << 20,
            wall_seconds=88,
        )
        if (
            not m.get('audit_passed')
            or not m.get('full_coverage')
            or not math.isfinite(m['max_error'])
            or m['max_error'] > q['epsilon']
            or m['complete_bytes'] != len(blob)
            or m['source_shape'] != list(x.shape)
            or m['visible_samples'] != x.shape[0] * x.shape[1]
        ):
            raise ValueError('Full source-dtype XYZ/identity contract failed')
        if before != sources(q['methods']) or not files_unchanged(q):
            raise ValueError('Measured source/decoder changed')
        for name, key in [
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        ]:
            if b.sha(s[key]) != s['prepared_files'][name]['sha256']:
                raise ValueError('Prepared input changed')
        phase = 'artifact'
        dest = out / 'native.reference'
        dest.write_bytes(blob)
        a, c = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        r = dict(
            status='pass',
            complete_bytes=len(blob),
            archive_path=str(dest),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            metrics=m,
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=a.ru_utime + a.ru_stime + c.ru_utime + c.ru_stime,
            max_individual_process_rss_mib=max(a.ru_maxrss, c.ru_maxrss) / 1024,
            source_sha256_before=before,
            source_sha256_after=sources(q['methods']),
        )
    except Exception as e:
        a, c = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        r = dict(
            status='budget_failure' if isinstance(e, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(e).__name__,
            error=str(e),
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=a.ru_utime + a.ru_stime + c.ru_utime + c.ru_stime,
            max_individual_process_rss_mib=max(a.ru_maxrss, c.ru_maxrss) / 1024,
        )
    r = runtime.record_worker_result(r, contract_id=MESH_CONTRACT, phase=phase)
    b.dump(out / 'result.json', r)
    return 0 if r['status'] == 'pass' else 2


def run(args):
    runtime.install_limits(limits=LIMITS)
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, resource.getrlimit(resource.RLIMIT_AS)[1]))
    start = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Need new/empty output')
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.cloth_mesh import validate_manifest, _prepared_record

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    old = json.loads(args.reference.read_text())
    if (
        old['status'] != 'complete'
        or not old['all_evaluation_passed']
        or old['protocol']['data_manifest_sha256'] != b.sha(args.data_manifest)
    ):
        raise ValueError('Need matching completed reference')
    frozen = {s['id']: s for s in old['protocol']['samples']}
    samples = []
    for s in data['samples']:
        checked = _prepared_record(s)
        f = frozen[s['id']]
        if (
            checked['shape'] != f['shape']
            or checked['initial_bbox_diagonal'] != f['initial_bbox_diagonal']
        ):
            raise ValueError('Prepared geometry changed')
        samples.append(
            dict(
                s,
                initial_bbox_diagonal=f['initial_bbox_diagonal'],
                raw_geometry_bytes=f['raw_geometry_bytes'],
            )
        )
    config = json.loads(args.methods.read_text())
    entries = {}
    blocked = {}
    profiles = {}
    for method, info in config.items():
        if method not in MODULES:
            raise ValueError('Unknown method')
        if info.get('status') == 'blocked':
            blocked[method] = info
            continue
        manifest_path = Path(info['author_manifest']).resolve(strict=True)
        a = json.loads(manifest_path.read_text())
        binary = Path(a['binary']).resolve(strict=True)
        mod = importlib.import_module(MODULES[method])
        p = list(mod.PROFILES)
        if (
            a['binary_sha256'] != b.sha(binary)
            or a['author_commit'] != mod.AUTHOR_COMMIT
            or list(a['profiles']) != p
        ):
            raise ValueError('Author identity/profile mismatch')
        deps = dict(a.get('decoder_files_sha256', {}))
        deps[str(binary)] = a['binary_sha256']
        deps[str(manifest_path)] = b.sha(manifest_path)
        entries[method] = dict(
            binary=str(binary),
            binary_sha256=a['binary_sha256'],
            author_commit=a['author_commit'],
            author_manifest_path=str(manifest_path),
            author_manifest_sha256=b.sha(manifest_path),
            decoder_files_sha256=deps,
            methods=[],
        )
        if not files_unchanged(entries[method]):
            raise ValueError('Decoder dependency mismatch')
        profiles[method] = p
    methods = list(entries)
    for e in entries.values():
        e['methods'] = methods
    source = sources(methods)
    with zipfile.ZipFile(
        out / 'measured-source.zip', 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name, digest in sorted(source.items()):
            if b.sha(ROOT / name) != digest:
                raise ValueError('Source changed before snapshot')
            archive.write(ROOT / name, name)
    protocol = dict(
        schema=1,
        methods=entries,
        blocked_methods=blocked,
        profiles=profiles,
        samples=samples,
        limits=LIMITS,
        source_sha256=source,
        data_manifest_sha256=b.sha(args.data_manifest),
        reference_sha256=b.sha(args.reference),
        methods_config_sha256=b.sha(args.methods),
        measured_source_zip_sha256=b.sha(out / 'measured-source.zip'),
        runtime_versions={
            name: importlib.metadata.version(name) for name in ('numpy', 'numba', 'zstandard')
        },
        python=platform.python_version(),
        platform=platform.platform(),
        calibration_epsilon_ratio=0.0005,
        evaluation_epsilon_ratios=list(b.RATIOS),
        scope='Author-core references on the same already-seen six full cloth evaluation clips; no new unseen-data claim',
        error_contract='All original float32 XYZ at original times: Euclidean max<=epsilon; scalar eps/sqrt3 conservative versus ball',
        byte_scope='Complete native streams, predictor/settings/dictionaries, exact float64 clock, lossless static topology and all framing',
    )
    b.dump(out / 'protocol.json', protocol)
    rows = []
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=b.identity(protocol),
        rows=rows,
        selections={},
        skipped_evaluation={},
        expected_calibration_rows=sum(len(p) * 3 for p in profiles.values()),
        maximum_evaluation_rows=len(methods) * 18,
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - start
        report['complete_archive_bytes'] = sum(r.get('complete_bytes') or 0 for r in rows)
        report['aggregates'] = [b.aggregate(rows, samples, m, q) for m in methods for q in b.RATIOS]
        b.dump(out / 'report.json', report)

    def perform(method, profile, sample, ratio):
        if time.monotonic() - start + 90 > LIMITS['study_wall_seconds']:
            raise TimeoutError('Whole study deadline')
        if (
            sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Study disk reserve')
        if sources(methods) != source or not files_unchanged(entries[method]):
            raise ValueError('Frozen identities changed')
        with b.LOCK.open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start + 90 > LIMITS['study_wall_seconds']:
                        raise TimeoutError('Heavy job lock deadline')
                    time.sleep(0.2)
            r = runtime.run_trial(
                out,
                len(rows),
                method,
                profile,
                sample,
                ratio,
                entries[method],
                source,
                root=ROOT,
                limits=LIMITS,
                worker_module='benchmarks.round2_codecs',
            )
        rows.append(r)
        checkpoint()
        print(
            json.dumps(
                dict(
                    trial=r['trial_id'],
                    status=r['status'],
                    bytes=r.get('complete_bytes'),
                    error=r.get('error'),
                )
            ),
            flush=True,
        )

    try:
        for method in methods:
            for s in samples:
                if s['split'] == 'calibration':
                    for p in profiles[method]:
                        perform(method, p, s, 0.0005)
        ids = [s['id'] for s in samples if s['split'] == 'calibration']
        sel = {m: b.select_profile(rows, m, ids, profiles[m]) for m in methods}
        report['selections'] = sel
        b.dump(out / 'calibration-selection.json', sel)
        report['selection_sha256'] = b.sha(out / 'calibration-selection.json')
        policy = freeze_selector(rows, sel)
        b.dump(out / 'selection-policy.json', policy)
        report['selector_policy'] = policy
        report['selector_policy_sha256'] = b.sha(out / 'selection-policy.json')
        checkpoint()
        for m in methods:
            if sel[m]['status'] != 'selected':
                report['skipped_evaluation'][m] = 18
                continue
            for s in samples:
                if s['split'] == 'evaluation':
                    for q in b.RATIOS:
                        perform(m, sel[m]['profile'], s, q)
        report['source_unchanged'] = sources(methods) == source
        report['decoders_unchanged'] = {m: files_unchanged(e) for m, e in entries.items()}
        report['evidence_unchanged'] = (
            b.sha(args.data_manifest) == protocol['data_manifest_sha256']
            and b.sha(args.reference) == protocol['reference_sha256']
            and b.sha(args.methods) == protocol['methods_config_sha256']
            and b.sha(out / 'measured-source.zip') == protocol['measured_source_zip_sha256']
        )
        if (
            b.sha(out / 'selection-policy.json') != report['selector_policy_sha256']
            or freeze_selector(rows, sel) != policy
        ):
            raise ValueError('Pre-evaluation selector policy changed')
        report['selector_replay'] = replay_selector(rows, policy, samples)
        if (
            not report['source_unchanged']
            or not all(report['decoders_unchanged'].values())
            or not report['evidence_unchanged']
        ):
            raise ValueError('Final frozen identity changed')
        eligible = [m for m in methods if sel[m]['status'] == 'selected']
        report['status'] = 'complete'
        report['all_eligible_evaluation_passed'] = bool(eligible) and all(
            a['comparison_complete'] for a in report['aggregates'] if a['method'] in eligible
        )
        report['all_evaluation_passed'] = (
            not blocked
            and len(eligible) == len(methods)
            and report['all_eligible_evaluation_passed']
        )
    except Exception as e:
        report.update(status='incomplete', error_type=type(e).__name__, error=str(e))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path)
    for name in ('data-manifest', 'reference', 'methods', 'output-dir'):
        p.add_argument('--' + name, type=Path)
    a = p.parse_args()
    if a.worker:
        return worker(a.worker)
    if any(v is None for k, v in vars(a).items() if k != 'worker'):
        p.error('Provide all input/output paths')
    return run(a)


if __name__ == '__main__':
    raise SystemExit(main())
