"""Matched small-window allocation comparison, with distinct objectives.

Seven native policies share their original admitted quantized grammar. Two
SplineOP profiles search a predeclared authored penalty catalogue and then
enforce the same decoded maximum-error ceiling. All catalogue operating points
remain evidence even when no authored candidate meets that ceiling.

Each input/bound uses native and author encoding groups followed by one separate
source-free decoder group. Grouping saves process setup, not scientific cases:
each policy retains its own accepted packet, external public-encode timer and
failure. No scalar-axis replacement or synthesized observations are used.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from benchmarks import knot_allocation as native
from benchmarks import round2_knots as old
from benchmarks import unified
from trajectory_common import experiment_runtime as rt
from trajectory_common.contracts import KNOT_PILOT_CONTRACT, attach_trial_result

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.0001, 0.0005, 0.001)
NATIVE_PROFILES = (
    'uniform-linear',
    'greedy-linear',
    'dp-linear',
    'uniform-mixed',
    'greedy-mixed',
    'dp-mixed',
    'dp-count',
)
AUTHOR_PROFILES = ('observed', 'jitter5')
BETA_MULTIPLIERS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
SPEED_WINDOWS = (3, 8, 16, 32, 64)
DECODE_REPEATS = 3
LIMITS = dict(
    rt.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    max_work_bytes=64 << 20,
    study_wall_seconds=900,
    study_disk_cap_bytes=1 << 30,
    trial_disk_reserve_bytes=272 << 20,
    trial_wall_seconds=90,
    concurrent_effective_address_space_bytes=(384 + 768 + 768) << 20,
)


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 << 20:
        raise ValueError('Need bounded regular experiment metadata')
    return json.loads(path.read_text())


def source_hashes():
    sources = unified.source_hashes()
    name = 'benchmarks/author_drivers/splineop/transport.cpp'
    sources[name] = rt.sha(ROOT / name)
    return sources


def validate_author(path):
    from benchmarks import splineop_reference as author

    entry = read(path)
    if (
        entry.get('status') != 'complete'
        or entry.get('author_commit') != author.AUTHOR_COMMIT
        or tuple(author.PROFILES) != AUTHOR_PROFILES
        or not isinstance(entry.get('files_sha256'), dict)
        or tuple(author.BETA_MULTIPLIERS) != BETA_MULTIPLIERS
        or tuple(author.SPEED_WINDOWS) != SPEED_WINDOWS
        or not entry['files_sha256']
    ):
        raise ValueError('Expected complete pinned, synthetically validated SplineOP build')
    drivers = [
        digest
        for name, digest in entry['files_sha256'].items()
        if Path(name).parts[-4:] == ('benchmarks', 'author_drivers', 'splineop', 'transport.cpp')
    ]
    if (
        len(drivers) != 1
        or rt.sha(ROOT / 'benchmarks/author_drivers/splineop/transport.cpp') != drivers[0]
    ):
        raise ValueError('Measured SplineOP transport differs from its build receipt')
    binary = Path(entry['binary']).resolve(strict=True)
    if (
        binary.is_symlink()
        or not binary.is_file()
        or not os.access(binary, os.X_OK)
        or binary.stat().st_size > 32 << 20
        or rt.sha(binary) != entry['binary_sha256']
    ):
        raise ValueError('Pinned authored driver changed')
    evidence = dict(entry['files_sha256'])
    evidence[str(binary)] = entry['binary_sha256']
    evidence[str(Path(path).resolve())] = rt.sha(path)
    if not unified.unchanged(evidence):
        raise ValueError('Author source/build certificate changed')
    return dict(entry, binary=str(binary)), evidence


def prepare_samples(recipe):
    items = old.validate_recipe(recipe)
    if tuple(native.PROFILES) != NATIVE_PROFILES:
        raise ValueError('Native pilot grammar/profile drift')
    result = []
    evidence = {}
    for item in items:
        if item['split'] != 'evaluation':
            continue
        hashes = old.prepared_hashes(item)
        x, clock, ids = old.pilot_arrays(item)
        result.append(
            dict(
                id=item['sample_id'],
                split='evaluation',
                pilot_sample=item,
                initial_bbox_diagonal=item['initial_bbox_diagonal'],
                prepared_sha256=hashes,
                pilot_identity=old.pilot_identity(x, clock, ids),
            )
        )
        src = item['source_sample']
        for name, key in (
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        ):
            evidence[src[key]] = hashes[name]
    if len(result) != 6 or len({s['id'] for s in result}) != 6:
        raise ValueError('Need six unchanged evaluation windows')
    return result, evidence


def load_source(sample):
    if old.prepared_hashes(sample['pilot_sample']) != sample['prepared_sha256']:
        raise ValueError('Original prepared inputs changed')
    source = old.pilot_arrays(sample['pilot_sample'])
    if old.pilot_identity(*source) != sample['pilot_identity']:
        raise ValueError('Original selected positions, clock or IDs changed')
    return source


def fingerprint(record):
    h = hashlib.sha256()
    for name in ('positions', 'times', 'track_ids'):
        a = getattr(record, name)
        h.update(json.dumps([name, list(a.shape), a.dtype.str], separators=(',', ':')).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def decode(family, blob, work):
    if family == 'native':
        return native.decode_archive(blob, max_work_bytes=work)
    if family == 'splineop':
        from benchmarks import splineop_reference as author

        return author.decode_archive(blob, max_work_bytes=work)
    raise ValueError('Unknown allocation family')


def warm_native():
    """Small synthetic calls before timing, charged to group CPU/wall/RSS."""
    import numpy as np

    clock = np.arange(5, dtype=np.float64)
    x = np.zeros((1, 5, 3), np.float32)
    x[0, :, 0] = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ids = np.array([0], np.uint32)
    started = time.perf_counter()
    for profile in NATIVE_PROFILES:
        native.encode_candidate(
            x,
            clock,
            ids,
            0.01,
            profile=profile,
            max_work_bytes=LIMITS['max_work_bytes'],
            wall_seconds=45,
        )
    return time.perf_counter() - started


def encode_group(q, folder):
    x, clock, ids = load_source(q['sample'])
    family = q['family']
    if family not in ('native', 'splineop'):
        raise ValueError('Unknown encoding family')
    profiles = NATIVE_PROFILES if family == 'native' else AUTHOR_PROFILES
    warmup = warm_native() if family == 'native' else 0.0
    began = time.monotonic()
    candidates = []
    for profile in profiles:
        started = time.perf_counter()
        cpu = rt.worker_usage()['cpu_seconds']
        row = dict(
            family=family,
            profile=profile,
            complete_bytes=None,
            max_individual_process_rss_mib=None,
            resource_measurement_missing_reason='RSS recorded for the enclosing group, not a separately isolated policy',
        )
        try:
            remaining = 86 - (time.monotonic() - q['group_started'])
            if remaining <= 0:
                raise TimeoutError('Encoding group has no policy budget remaining')
            if family == 'native':
                blob, metrics = native.encode_candidate(
                    x,
                    clock,
                    ids,
                    q['epsilon'],
                    profile=profile,
                    max_work_bytes=LIMITS['max_work_bytes'],
                    wall_seconds=min(86, remaining),
                )
            else:
                from benchmarks import splineop_reference as author

                blob, metrics = author.encode_candidate(
                    x,
                    clock,
                    ids,
                    q['epsilon'],
                    binary=q['author']['binary'],
                    profile=profile,
                    author_commit=q['author']['author_commit'],
                    max_work_bytes=LIMITS['max_work_bytes'],
                    wall_seconds=min(86, remaining),
                )
            if (
                not isinstance(blob, bytes)
                or not 0 < len(blob) <= 1 << 20
                or metrics.get('complete_bytes') != len(blob)
                or metrics.get('audit_passed') is not True
                or metrics.get('full_coverage') is not True
            ):
                raise ValueError('Policy returned incomplete or unaudited bytes')
            restored = decode(family, blob, LIMITS['max_work_bytes'])
            quality = old.replay_audit(x, clock, ids, restored, q['epsilon'])
            seconds = time.perf_counter() - started
            target = folder / (family + '-' + profile + '.trc')
            target.write_bytes(blob)
            row.update(
                status='pass',
                complete_bytes=len(blob),
                archive_path=str(target),
                archive_sha256=hashlib.sha256(blob).hexdigest(),
                metrics=metrics,
                independent_audit=quality,
                verified_encode_seconds=seconds,
                encode_decoded_sha256=fingerprint(restored),
            )
        except Exception as error:
            row.update(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
                attempted_encode_seconds=time.perf_counter() - started,
            )
            for attr in ('catalogue', 'metrics'):
                if hasattr(error, attr):
                    row[attr] = getattr(error, attr)
        if family == 'splineop':
            metrics = row.get('metrics', {})
            fit_count = len(metrics.get('catalogue', row.get('catalogue', [])))
            operating_count = len(metrics.get('operating_points', []))
            row['catalogue_receipt'] = dict(
                expected_fits=len(x) * len(BETA_MULTIPLIERS),
                completed_fits=fit_count,
                expected_global_beta_points=len(BETA_MULTIPLIERS),
                completed_global_beta_points=operating_count,
                complete=fit_count == len(x) * len(BETA_MULTIPLIERS)
                and operating_count == len(BETA_MULTIPLIERS),
            )
        row['cpu_seconds'] = rt.worker_usage()['cpu_seconds'] - cpu
        row = attach_trial_result(
            row, contract_id=KNOT_PILOT_CONTRACT, origin='grouped-policy', phase='verified-encode'
        )
        candidates.append(row)
        rt.dump(folder / 'progress.json', dict(candidates=candidates, warmup_seconds=warmup))
    return dict(
        status='complete',
        family=family,
        candidates=candidates,
        warmup_seconds=warmup,
        diagnostic_group_policy_seconds=time.monotonic() - began,
    )


def decode_group(q, folder):
    entries = q['accepted']
    blobs = []
    for entry in entries:
        family, profile = entry['family'], entry['profile']
        if family not in ('native', 'splineop') or profile not in (
            NATIVE_PROFILES if family == 'native' else AUTHOR_PROFILES
        ):
            raise ValueError('Unknown source-free decoder policy')
        path = Path(entry['archive_path'])
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != entry['complete_bytes']
            or not 0 < path.stat().st_size <= 1 << 20
            or rt.sha(path) != entry['archive_sha256']
        ):
            raise ValueError('First accepted policy archive changed')
        blobs.append(path.read_bytes())
    reserve = 2 * sum(map(len, blobs)) + (8 << 20)
    work = LIMITS['max_work_bytes'] - reserve
    if work < 8 << 20:
        raise MemoryError('Source-free group archive buffers exhaust workspace')
    rows = []
    records = []
    # No original source array has entered this process before all timers end.
    for entry, blob in zip(entries, blobs):
        row = dict(family=entry['family'], profile=entry['profile'], complete_bytes=None)
        try:
            restored, repetitions, warmup = unified.timed_decodes(
                blob,
                lambda b: decode(entry['family'], b, work),
                repeats=DECODE_REPEATS,
                fingerprint=fingerprint,
            )
            row.update(
                status='pass',
                complete_bytes=len(blob),
                decode_repetitions=repetitions,
                decode_seconds=unified.summary([r['decode_seconds'] for r in repetitions]),
                warmup=warmup,
                decoded_sha256=fingerprint(restored),
                archive_sha256=entry['archive_sha256'],
            )
            records.append((len(rows), restored))
        except Exception as error:
            row.update(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
        rows.append(row)
    x, clock, ids = load_source(q['sample'])
    for index, record in records:
        try:
            rows[index]['independent_audit'] = old.replay_audit(x, clock, ids, record, q['epsilon'])
        except Exception as error:
            rows[index].update(
                status='failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
    return dict(
        status='complete',
        candidates=rows,
        source_loaded_after_all_decode_timers=True,
        retained_archive_workspace_bytes=reserve,
        inner_decoder_work_bytes=work,
    )


def worker(path):
    rt.install_limits(True, limits=LIMITS)
    q = read(path)
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    try:
        if (
            q['phase'] not in ('native', 'splineop', 'decode')
            or q['epsilon_ratio'] not in RATIOS
            or q['epsilon'] != q['epsilon_ratio'] * q['sample']['initial_bbox_diagonal']
            or source_hashes() != q['source_sha256']
            or not unified.unchanged(q['evidence_sha256'])
        ):
            raise ValueError('Measured request, source or inputs changed')
        q['group_started'] = started
        result = (
            decode_group(q, folder)
            if q['phase'] == 'decode'
            else encode_group(dict(q, family=q['phase']), folder)
        )
        if source_hashes() != q['source_sha256'] or not unified.unchanged(q['evidence_sha256']):
            raise ValueError('Measured source or inputs changed during group')
        result.update(source_unchanged=True, evidence_unchanged=True)
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            error_type=type(error).__name__,
            error=str(error),
        )
    result.update(elapsed_seconds=time.monotonic() - started, resources=rt.worker_usage())
    rt.dump(folder / 'result.json', result)
    return 0 if result['status'] == 'complete' else 2


def merge_point(native_group, author_group, decoder_group, sample, ratio):
    """A policy needs normal group exits plus its own source acceptance."""
    enc = {}
    for group in (native_group, author_group):
        if group.get('status') == 'complete' and group.get('process_returncode') == 0:
            enc.update({(r['family'], r['profile']): r for r in group['candidates']})
    dec = (
        {(r['family'], r['profile']): r for r in decoder_group.get('candidates', [])}
        if decoder_group.get('status') == 'complete'
        and decoder_group.get('process_returncode') == 0
        else {}
    )
    result = []
    for family, profiles in (('native', NATIVE_PROFILES), ('splineop', AUTHOR_PROFILES)):
        for profile in profiles:
            a = enc.get((family, profile))
            b = dec.get((family, profile))
            accepted = (
                a is not None and a['status'] == 'pass' and b is not None and b['status'] == 'pass'
            )
            same_witness = (
                accepted
                and isinstance(a.get('archive_sha256'), str)
                and a.get('archive_sha256') == b.get('archive_sha256')
                and isinstance(a.get('encode_decoded_sha256'), str)
                and a.get('encode_decoded_sha256') == b.get('decoded_sha256')
            )
            passed = accepted and same_witness
            row = dict(
                method=family,
                profile=profile,
                sample_id=sample['id'],
                split='evaluation',
                epsilon_ratio=ratio,
                epsilon=ratio * sample['initial_bbox_diagonal'],
                status='pass' if passed else 'failed',
                complete_bytes=a['complete_bytes'] if passed else None,
                encoding=a,
                decoding=b,
                full_coverage=True if passed else None,
                verified_encode_seconds=a.get('verified_encode_seconds') if passed else None,
                decode_seconds=b.get('decode_seconds') if passed else None,
                independent_audit=b.get('independent_audit') if passed else None,
                source_loaded_after_all_decode_timers=decoder_group.get(
                    'source_loaded_after_all_decode_timers'
                )
                if passed
                else None,
            )
            if not passed:
                row['failure_phase'] = (
                    'encoding' if a is None or a['status'] != 'pass' else 'source-free-decode'
                )
                if accepted and not same_witness:
                    row['error'] = 'Accepted encode/decode packet or output witness differs'
            result.append(row)
    return result


def run(args):
    rt.install_limits(limits=LIMITS, parent_cpu_seconds=180)
    started = time.monotonic()
    recipe_path = args.pilot_recipe.resolve(strict=True)
    recipe = read(recipe_path)
    samples, evidence = prepare_samples(recipe)
    author, files = validate_author(args.author_manifest.resolve(strict=True))
    evidence.update(files)
    evidence[str(recipe_path)] = rt.sha(recipe_path)
    if args.data_manifest is not None:
        manifest = args.data_manifest.resolve(strict=True)
        if rt.sha(manifest) != recipe['data_manifest_sha256']:
            raise ValueError('Original data manifest changed')
        evidence[str(manifest)] = rt.sha(manifest)
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Need fresh allocation-comparison output')
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sources = source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        samples=samples,
        pilot_recipe_sha256=rt.sha(recipe_path),
        author=author,
        source_sha256=sources,
        measured_source_zip_sha256=rt.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        limits=LIMITS,
        ratios=list(RATIOS),
        native_profiles=list(NATIVE_PROFILES),
        author_profiles=list(AUTHOR_PROFILES),
        expected_points=18,
        expected_hard_bound_rows=162,
        expected_worker_groups=54,
        decode_repeats=DECODE_REPEATS,
        source_scope='Same six development-known cloth windows, eight original trajectories and 64 consecutive original frames each; no whole-field extrapolation',
        byte_scope='Complete packets with model data, original IDs and exact clock; shared Zstd3; SplineOP lossless float64 model values versus native quantized int32/int64 controls',
        timing_contract='One externally timed public accepted encoding plus common fresh decode/source audit per policy; native group common tiny synthetic warmup excluded but charged to group; separate source-free group with one warmup and three timed decodes per passing policy, original arrays loaded only after ALL timers; group CPU/RSS separate from policy latency',
        objective_scope='Hard decoded float32 maximum Euclidean epsilon for eligibility; authored penalized SSE catalogue retained separately for actual SSE versus semantic pieces curves; no fixed-K optimality claim',
        selection_scope='Native policies unchanged; SplineOP finite penalty search, per-track additive model-byte mixture, and smallest complete packet among that mixture plus six global-beta packets; no final entropy-global guarantee',
        author_catalogue=dict(
            beta_over_epsilon_squared=list(BETA_MULTIPLIERS),
            initial_speed_windows=list(SPEED_WINDOWS),
            seed=1,
            launches_per_profile=48,
            construction_scope='Each track/beta launches a separate authored process and repeats state/speed construction; public latency includes all launches and packing; author solve and child-process seconds are separate diagnostics',
            observed=dict(states=1, height_noise_standard_deviation=0.0),
            jitter5=dict(states=5, height_noise_standard_deviation='epsilon/(4 sqrt(3))'),
        ),
        plan=[
            dict(sample_id=s['id'], epsilon_ratio=r, phases=['native', 'splineop', 'decode'])
            for s in samples
            for r in RATIOS
        ],
    )
    rt.dump(out / 'protocol.json', protocol)
    evidence = dict(
        evidence,
        **{str(out / n): rt.sha(out / n) for n in ('protocol.json', 'measured-source.zip')},
    )
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=rt.identity(protocol),
        rows=[],
        groups=[],
    )

    def checkpoint():
        report.update(
            finished_points=len(report['rows']) // 9,
            finished_rows=len(report['rows']),
            failed_rows=sum(r['status'] != 'pass' for r in report['rows']),
            elapsed_seconds=time.monotonic() - started,
        )
        rt.dump(out / 'report.json', report)

    def check():
        if time.monotonic() - started + 90 > LIMITS['study_wall_seconds']:
            raise TimeoutError('Allocation comparison study deadline')
        if source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Measured snapshot/input/author drift')
        if (
            sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Allocation comparison disk reserve exhausted')

    def group(index, phase, sample, ratio, accepted=None):
        check()
        folder = out / 'trials' / f'{index:03d}-{sample["id"]}-{ratio:g}-{phase}'
        folder.mkdir(parents=True)
        q = dict(
            phase=phase,
            sample=sample,
            epsilon_ratio=ratio,
            epsilon=ratio * sample['initial_bbox_diagonal'],
            author=author,
            source_sha256=sources,
            evidence_sha256=evidence,
            trial_dir=str(folder),
            accepted=accepted or [],
        )
        rt.dump(folder / 'request.json', q)
        scratch = folder / 'scratch'
        scratch.mkdir()
        process_started = time.monotonic()
        execution = rt.execute_worker(
            folder,
            root=ROOT,
            worker_module='benchmarks.knot_comparison',
            wall_seconds=LIMITS['trial_wall_seconds'],
            scratch=scratch,
        )
        target = folder / 'result.json'
        row = (
            read(target)
            if target.exists()
            else dict(status='failed', error='Worker exited without a result')
        )
        if execution['timed_out'] or execution['returncode'] != 0:
            progress = folder / 'progress.json'
            snapshot = dict(result=row, progress=read(progress) if progress.is_file() else None)
            row = dict(
                status='budget_failure' if execution['timed_out'] else 'failed',
                error='Worker timed out' if execution['timed_out'] else 'Abnormal group exit',
                producer_snapshot=snapshot,
                resources=dict(
                    cpu_seconds=None,
                    max_individual_process_rss_mib=None,
                    missing_reason='Final group resources unknown after abnormal exit',
                ),
            )
        row.update(
            phase=phase,
            sample_id=sample['id'],
            epsilon_ratio=ratio,
            process_returncode=execution['returncode'],
            supervisor_timeout=execution['timed_out'],
            process_wall_seconds=time.monotonic() - process_started,
        )
        rt.dump(folder / 'row.json', row)
        report['groups'].append(row)
        return row

    checkpoint()
    try:
        with rt.LOCK.open('a') as lock:
            while True:
                check()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for sample in samples:
                for ratio in RATIOS:
                    a = group(len(report['groups']), 'native', sample, ratio)
                    b = group(len(report['groups']), 'splineop', sample, ratio)
                    accepted = [
                        r
                        for g in (a, b)
                        if g['status'] == 'complete' and g['process_returncode'] == 0
                        for r in g['candidates']
                        if r['status'] == 'pass'
                    ]
                    d = group(len(report['groups']), 'decode', sample, ratio, accepted)
                    report['rows'].extend(merge_point(a, b, d, sample, ratio))
                    checkpoint()
                    print(
                        json.dumps(
                            dict(
                                point=report['finished_points'],
                                expected=18,
                                sample=sample['id'],
                                ratio=ratio,
                                passed=sum(r['status'] == 'pass' for r in report['rows'][-9:]),
                            )
                        ),
                        flush=True,
                    )
        check()
        report.update(
            status='complete',
            source_unchanged=True,
            evidence_unchanged=True,
            all_hard_bound_rows_passed=all(r['status'] == 'pass' for r in report['rows']),
        )
        checkpoint()
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
        checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument(
        '--pilot-recipe',
        type=Path,
        default=ROOT / 'docs/demos/cloth/round2/protocol/knot-pilot.json',
    )
    parser.add_argument('--data-manifest', type=Path)
    parser.add_argument('--author-manifest', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.author_manifest is None or args.output_dir is None:
        parser.error('Need pinned author manifest and fresh output directory')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
