"""Fixed 8-track/64-frame knot-allocation pilot, with complete archive replay.

This is a diagnostic on already-seen cloth clips, not whole-mesh compression.
All seven native profiles and the one author bbsolver profile are predeclared;
calibration is reported separately and does not tune or exclude profiles.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import time
import zipfile

from benchmarks import trajectory_baselines as base
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import KNOT_PILOT_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
NATIVE_PROFILES = (
    'uniform-linear',
    'greedy-linear',
    'dp-linear',
    'uniform-mixed',
    'greedy-mixed',
    'dp-mixed',
    'dp-count',
)
BBSOLVER_PROFILE = 'dp-hold-linear-bezier'
RATIOS = (0.0001, 0.0005, 0.001)
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    max_work_bytes=64 << 20,
    author_child_address_space_bytes=512 << 20,
    concurrent_effective_address_space_bytes=(512 + 768 + 512) << 20,
)
EXTRA_SOURCES = (
    'benchmarks/trajectory_baselines.py',
    'benchmarks/cloth_mesh.py',
    'benchmarks/round2_knots.py',
    'benchmarks/knot_allocation.py',
    'benchmarks/bbsolver_reference.py',
    'benchmarks/bbsolver_replay.cpp',
)


def source_hashes():
    paths = [
        *runtime.source_files(ROOT),
        *sorted((ROOT / 'trajectory_codec').rglob('*.py')),
        *sorted((ROOT / 'trajectory_agent').glob('*.py')),
        *sorted((ROOT / 'benchmarks/author_drivers/bbsolver').glob('*.py')),
        *(ROOT / name for name in EXTRA_SOURCES),
    ]
    return {str(path.relative_to(ROOT)): base.sha(path) for path in paths}


def validate_recipe(recipe):
    if (
        recipe.get('schema') != 1
        or recipe.get('status') != 'frozen-before-round2-measurement'
        or tuple(recipe.get('evaluation_epsilon_ratios', ())) != RATIOS
        or recipe.get('calibration_epsilon_ratio') != 0.0005
        or tuple(recipe.get('native_profiles', ())) != NATIVE_PROFILES
        or recipe.get('limits', {}).get('tracks') != 8
        or recipe.get('limits', {}).get('frames') != 64
    ):
        raise ValueError('The predeclared knot-pilot recipe differs')
    samples = recipe.get('samples')
    if not isinstance(samples, list) or len(samples) != 9:
        raise ValueError('Exactly nine frozen pilot samples are required')
    seen, source_ids, splits = set(), set(), {'calibration': 0, 'evaluation': 0}
    seed = recipe.get('seed')
    if not isinstance(seed, str) or not seed:
        raise ValueError('Frozen hash-selection seed is required')
    for item in samples:
        sid, split = item.get('sample_id'), item.get('split')
        original = item.get('source_sample')
        if (
            not isinstance(sid, str)
            or sid in seen
            or split not in splits
            or not isinstance(original, dict)
            or original.get('id') != sid
            or original.get('split') != split
        ):
            raise ValueError('Duplicate, relabelled or missing pilot sample')
        source_id = original.get('source_npz_sha256')
        if not isinstance(source_id, str) or len(source_id) != 64 or source_id in source_ids:
            raise ValueError('Pilot source identities overlap')
        shape = original.get('shape')
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or any(type(v) is not int for v in shape)
            or shape[0] < 8
            or shape[1] < 64
            or shape[2] != 3
        ):
            raise ValueError('Invalid original XYZ shape')
        ids, first = item.get('original_track_ids'), item.get('frame_start')
        if (
            not isinstance(ids, list)
            or len(ids) != 8
            or len(set(ids)) != 8
            or any(type(i) is not int or not 0 <= i < shape[0] for i in ids)
            or type(first) is not int
            or not 0 <= first <= shape[1] - 64
            or item.get('frames') != 64
        ):
            raise ValueError('Invalid frozen track/window selection')
        expected_ids = sorted(
            range(shape[0]),
            key=lambda i: hashlib.sha256(f'{seed}|{sid}|track|{i}'.encode()).hexdigest(),
        )[:8]
        digest = hashlib.sha256(f'{seed}|{sid}|window'.encode()).digest()
        expected_first = int.from_bytes(digest[:8], 'big') % (shape[1] - 64 + 1)
        if ids != expected_ids or first != expected_first:
            raise ValueError('Pilot IDs/window do not match the frozen hash recipe')
        diagonal = item.get('initial_bbox_diagonal')
        if type(diagonal) not in (int, float) or not math.isfinite(diagonal) or diagonal <= 0:
            raise ValueError('Invalid complete-clip initial-box normalization')
        seen.add(sid)
        source_ids.add(source_id)
        splits[split] += 1
    if splits != {'calibration': 3, 'evaluation': 6}:
        raise ValueError('Pilot must preserve three calibration and six evaluation clips')
    return samples


def plan(samples):
    result = []
    for split in ('calibration', 'evaluation'):
        for sample in samples:
            if sample['split'] != split:
                continue
            for ratio in (0.0005,) if split == 'calibration' else RATIOS:
                for profile in NATIVE_PROFILES:
                    result.append(('native', profile, sample, ratio))
                result.append(('bbsolver', BBSOLVER_PROFILE, sample, ratio))
    return result


def pilot_arrays(sample):
    import numpy as np

    original = sample['source_sample']
    source = np.load(original['positions_path'], mmap_mode='r', allow_pickle=False)
    clock = np.load(original['times_path'], allow_pickle=False)
    if (
        list(source.shape) != original['shape']
        or source.dtype != np.float32
        or clock.dtype != np.float64
        or clock.shape != (source.shape[1],)
    ):
        raise ValueError('Original source dtype, shape or clock differs')
    ids = np.asarray(sample['original_track_ids'], dtype='<u4')
    first = sample['frame_start']
    x = np.ascontiguousarray(source[ids, first : first + 64, :], dtype='<f4')
    times = np.ascontiguousarray(clock[first : first + 64], dtype='<f8')
    if (
        not np.all(np.isfinite(x))
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError('Selected original positions/clock are not fully observed and finite')
    return x, times, ids


def pilot_identity(x, times, ids):
    return dict(
        positions_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        times_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
        track_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        source_shape=list(x.shape),
        raw_bytes=x.nbytes + times.nbytes + ids.nbytes,
    )


def prepared_hashes(sample):
    row = sample['source_sample']
    result = {}
    for name, key in (
        ('X.npy', 'positions_path'),
        ('times.npy', 'times_path'),
        ('triangles.npy', 'triangles_path'),
    ):
        digest = base.sha(row[key])
        if digest != row['prepared_files'][name]['sha256']:
            raise ValueError('Prepared source changed: ' + name)
        result[name] = digest
    return result


def replay_audit(x, times, ids, decoded, epsilon):
    import numpy as np

    positions = decoded.positions
    out_ids = getattr(decoded, 'track_ids', None)
    if out_ids is None:
        out_ids = getattr(decoded, 'original_track_ids', None)
    if (
        not isinstance(positions, np.ndarray)
        or positions.shape != x.shape
        or positions.dtype != np.float32
        or not np.all(np.isfinite(positions))
        or decoded.times.dtype != np.float64
        or decoded.times.shape != times.shape
        or decoded.times.tobytes() != times.tobytes()
        or not isinstance(out_ids, np.ndarray)
        or out_ids.dtype != np.uint32
        or out_ids.shape != ids.shape
        or out_ids.tobytes() != ids.tobytes()
    ):
        raise ValueError(
            'Independent replay changed source dtype, original identities, clock or coverage'
        )
    errors = np.linalg.norm(positions.astype(np.float64) - x.astype(np.float64), axis=2)
    maximum = float(errors.max())
    if not math.isfinite(maximum) or maximum > epsilon:
        raise ValueError('Independent original-float32 Euclidean audit failed')
    return dict(
        max_error=maximum,
        rms_error=float(np.sqrt(np.mean(errors * errors))),
        visible_samples=x.shape[0] * x.shape[1],
        full_coverage=True,
        exact_original_track_ids=True,
        exact_original_timestamps=True,
        audit_passed=True,
    )


def author_files(entry):
    return {
        entry['binary']: entry['binary_sha256'],
        entry['replay_binary']: entry['replay_binary_sha256'],
        **entry['decoder_files_sha256'],
    }


def check_author_files(entry):
    return all(base.sha(path) == expected for path, expected in author_files(entry).items())


def worker(path):
    runtime.install_limits(True, limits=LIMITS)
    import numpy as np

    q = json.loads(path.read_text())
    folder = Path(q['trial_dir'])
    sample = q['sample']
    started = time.monotonic()
    before = source_hashes()
    phase = 'preflight'
    try:
        if before != q['source_sha256']:
            raise ValueError('Measured source changed')
        original = sample['pilot_sample']
        prepared_before = prepared_hashes(original)
        x, clock, ids = pilot_arrays(original)
        if pilot_identity(x, clock, ids) != sample['pilot_identity']:
            raise ValueError('Pilot original-sample identity differs from preflight')
        if not check_author_files(q['author']):
            raise ValueError('Author encoder/replay dependency changed')
        phase = 'encode-decode-audit'
        if q['method'] == 'native':
            module = importlib.import_module('benchmarks.knot_allocation')
            if q['profile'] not in NATIVE_PROFILES:
                raise ValueError('Unknown frozen native profile')
            blob, metrics = module.encode_candidate(
                x,
                clock,
                ids,
                q['epsilon'],
                profile=q['profile'],
                max_work_bytes=LIMITS['max_work_bytes'],
                wall_seconds=86,
            )
            decoded = module.decode_archive(blob, max_work_bytes=LIMITS['max_work_bytes'])
        elif q['method'] == 'bbsolver' and q['profile'] == BBSOLVER_PROFILE:
            module = importlib.import_module('benchmarks.bbsolver_reference')
            blob, metrics = module.encode_candidate(
                x,
                clock,
                ids,
                q['epsilon'],
                binary=q['author']['binary'],
                replay_binary=q['author']['replay_binary'],
                profile=q['profile'],
                author_commit=q['author']['author_commit'],
                max_work_bytes=LIMITS['max_work_bytes'],
                wall_seconds=86,
            )
            remaining = 88 - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('No wall budget remains for independent packet replay')
            decoded = module.decode_archive(
                blob,
                replay_binary=q['author']['replay_binary'],
                max_work_bytes=LIMITS['max_work_bytes'],
                wall_seconds=remaining,
            )
        else:
            raise ValueError('Unknown frozen pilot method/profile')
        audit = replay_audit(x, clock, ids, decoded, q['epsilon'])
        if (
            not isinstance(blob, bytes)
            or len(blob) > 2 << 20
            or metrics.get('complete_bytes') != len(blob)
            or not metrics.get('audit_passed')
            or not metrics.get('full_coverage')
        ):
            raise ValueError('Adapter returned an incomplete or unaudited packet')
        if (
            source_hashes() != before
            or prepared_hashes(original) != prepared_before
            or not check_author_files(q['author'])
        ):
            raise ValueError('Source, original data or decoder dependency changed during trial')
        phase = 'artifact'
        target = folder / 'native.reference'
        target.write_bytes(blob)
        own, child = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        result = dict(
            status='pass',
            complete_bytes=len(blob),
            archive_path=str(target),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            metrics=metrics,
            independent_audit=audit,
            pilot_identity=pilot_identity(x, clock, ids),
            prepared_sha256_before=prepared_before,
            prepared_sha256_after=prepared_hashes(original),
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=own.ru_utime + own.ru_stime + child.ru_utime + child.ru_stime,
            max_individual_process_rss_mib=max(own.ru_maxrss, child.ru_maxrss) / 1024,
            source_sha256_before=before,
            source_sha256_after=source_hashes(),
        )
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - started,
        )
    result = runtime.record_worker_result(result, contract_id=KNOT_PILOT_CONTRACT, phase=phase)
    base.dump(folder / 'result.json', result)
    return 0 if result['status'] == 'pass' else 2


def aggregate(rows, samples, method, profile, ratio):
    ids = {sample['id'] for sample in samples if sample['split'] == 'evaluation'}
    matching = [
        r
        for r in rows
        if r['method'] == method
        and r['profile'] == profile
        and r['split'] == 'evaluation'
        and r['epsilon_ratio'] == ratio
    ]
    keys = [r['sample_id'] for r in matching]
    complete = (
        len(matching) == len(ids)
        and set(keys) == ids
        and len(keys) == len(set(keys))
        and all(r['status'] == 'pass' for r in matching)
    )
    size = sum(r['complete_bytes'] for r in matching) if complete else None
    raw = sum(s['pilot_identity']['raw_bytes'] for s in samples if s['split'] == 'evaluation')
    rms = (
        math.sqrt(
            sum(
                r['independent_audit']['rms_error'] ** 2 * r['independent_audit']['visible_samples']
                for r in matching
            )
            / sum(r['independent_audit']['visible_samples'] for r in matching)
        )
        if complete
        else None
    )
    return dict(
        method=method,
        profile=profile,
        epsilon_ratio=ratio,
        complete_bytes=size,
        raw_bytes=raw,
        raw_to_complete_ratio=raw / size if size else None,
        rms_error=rms,
        max_error=max(r['independent_audit']['max_error'] for r in matching) if complete else None,
        total_cpu_seconds=sum(r['cpu_seconds'] for r in matching) if complete else None,
        total_process_wall_seconds=sum(r['process_wall_seconds'] for r in matching)
        if complete
        else None,
        passing_clips=sum(r['status'] == 'pass' for r in matching),
        expected_clips=len(ids),
        comparison_complete=complete,
    )


def validate_author(path):
    from benchmarks import bbsolver_reference

    entry = json.loads(path.read_text())
    if (
        entry.get('status') != 'complete'
        or entry.get('source_unchanged') is not True
        or entry.get('author_commit') != bbsolver_reference.AUTHOR_COMMIT
        or entry.get('profile') != BBSOLVER_PROFILE
        or not isinstance(entry.get('decoder_files_sha256'), dict)
        or not entry['decoder_files_sha256']
        or not check_author_files(entry)
    ):
        raise ValueError('Pinned bbsolver author manifest/dependencies differ')
    source_index = Path(entry['source_file_hashes'])
    if base.sha(source_index) != entry['source_file_hashes_sha256']:
        raise ValueError('Author source index differs')
    source = source_index.parent / 'source'
    hashes = json.loads(source_index.read_text())
    current = {
        str(p.relative_to(source)): base.sha(p) for p in sorted(source.rglob('*')) if p.is_file()
    }
    if current != hashes or base.sha(entry['replay_source']) != entry['replay_source_sha256']:
        raise ValueError('Original author source or our replay source differs')
    for key in ('author_build_provenance', 'replay_build_provenance'):
        if json.loads(Path(entry[key]).read_text()).get('status') != 'complete':
            raise ValueError('Incomplete author/replay build')
    return entry


def source_snapshot(path, sources):
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, digest in sorted(sources.items()):
            if base.sha(ROOT / name) != digest:
                raise ValueError('Source changed before snapshot')
            archive.write(ROOT / name, name)


def run(args):
    runtime.install_limits(limits=LIMITS)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Knot study output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(args.pilot_protocol.read_text())
    frozen = validate_recipe(recipe)
    if tuple(importlib.import_module('benchmarks.knot_allocation').PROFILES) != NATIVE_PROFILES:
        raise ValueError('Native allocation profile list differs')
    if base.sha(args.data_manifest) != recipe['data_manifest_sha256']:
        raise ValueError('Prepared data manifest differs from frozen pilot')
    from benchmarks.cloth_mesh import _prepared_record, validate_manifest

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    data_rows = {s['id']: s for s in data['samples']}
    if set(data_rows) != {s['sample_id'] for s in frozen}:
        raise ValueError('Pilot/data clip coverage differs')
    samples = []
    for item in frozen:
        if data_rows[item['sample_id']] != item['source_sample']:
            raise ValueError('Frozen original source metadata differs')
        record = _prepared_record(item['source_sample'])
        if record['initial_bbox_diagonal'] != item['initial_bbox_diagonal']:
            raise ValueError('Original whole-clip error normalization differs')
        x, clock, ids = pilot_arrays(item)
        samples.append(
            dict(
                id=item['sample_id'],
                split=item['split'],
                pilot_sample=item,
                initial_bbox_diagonal=item['initial_bbox_diagonal'],
                pilot_identity=pilot_identity(x, clock, ids),
                prepared_sha256=prepared_hashes(item),
            )
        )
    author = validate_author(args.bbsolver_author)
    sources = source_hashes()
    source_snapshot(out / 'measured-source.zip', sources)
    base.dump(out / 'source-sha256.json', sources)
    base.dump(out / 'author-manifest.json', author)
    dependencies = {
        str(args.data_manifest): base.sha(args.data_manifest),
        str(args.pilot_protocol): base.sha(args.pilot_protocol),
        str(args.bbsolver_author): base.sha(args.bbsolver_author),
        author['source_file_hashes']: base.sha(author['source_file_hashes']),
        author['author_build_provenance']: base.sha(author['author_build_provenance']),
        author['replay_build_provenance']: base.sha(author['replay_build_provenance']),
        str(out / 'measured-source.zip'): base.sha(out / 'measured-source.zip'),
        str(out / 'source-sha256.json'): base.sha(out / 'source-sha256.json'),
        str(out / 'author-manifest.json'): base.sha(out / 'author-manifest.json'),
    }
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'numba', 'zstandard')}
    protocol = dict(
        schema=1,
        pilot_recipe=recipe,
        pilot_protocol_sha256=base.sha(args.pilot_protocol),
        samples=samples,
        source_sha256=sources,
        measured_source_zip_sha256=base.sha(out / 'measured-source.zip'),
        evidence_sha256=dependencies,
        author=author,
        limits=LIMITS,
        runtime_versions=versions,
        profiles={'native': list(NATIVE_PROFILES), 'bbsolver': [BBSOLVER_PROFILE]},
        expected_rows=168,
        expected_native_rows=147,
        expected_bbsolver_rows=21,
        comparison_scope='Same frozen selected original8tracks and contiguous64originalframes; no complete-field extrapolation',
        selection_rule='All predeclared profiles; no calibration tuning or failure-based profile exclusion',
        grammar_scope='Native profiles share a fixed quantized polynomial grammar; authored temporal Bezier grammar is separate',
        byte_scope='Complete packet including keys/controls, all modes/handles, exact shared clock, original track IDs, entropy header; no topology because this is a track pilot',
        count_scope='Native control vectors include polynomial parameters; author key vectors exclude separately counted ease/tangent scalars',
        error_contract='Fresh replay; original float32 XYZ max Euclidean error at every selected original timestamp <= epsilon; author scalar tolerance epsilon/sqrt3',
    )
    base.dump(out / 'protocol.json', protocol)
    rows = []
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=base.identity(protocol),
        rows=rows,
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - started
        report['complete_archive_bytes'] = sum(r.get('complete_bytes') or 0 for r in rows)
        report['aggregates'] = [
            aggregate(rows, samples, m, p, ratio)
            for m, profiles in protocol['profiles'].items()
            for p in profiles
            for ratio in RATIOS
        ]
        base.dump(out / 'report.json', report)

    checkpoint()
    try:
        tasks = plan(samples)
        if len(tasks) != 168:
            raise ValueError('Frozen pilot trial count differs')
        for method, profile, sample, ratio in tasks:
            if time.monotonic() - started + 90 > LIMITS['study_wall_seconds']:
                raise TimeoutError('Cumulative knot-study wall deadline')
            if (
                sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
                + LIMITS['trial_disk_reserve_bytes']
                > LIMITS['study_disk_cap_bytes']
            ):
                raise MemoryError('Knot-study disk reserve exhausted')
            if source_hashes() != sources or not check_author_files(author):
                raise ValueError('Frozen source/decoder dependency changed')
            with base.LOCK.open('a') as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() - started + 90 > LIMITS['study_wall_seconds']:
                            raise TimeoutError('Shared heavy-job lock deadline')
                        time.sleep(0.2)
                row = runtime.run_trial(
                    out,
                    len(rows),
                    method,
                    profile,
                    sample,
                    ratio,
                    dict(author=author),
                    sources,
                    root=ROOT,
                    limits=LIMITS,
                    worker_module='benchmarks.round2_knots',
                    contract_id=KNOT_PILOT_CONTRACT,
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
        report['source_unchanged'] = source_hashes() == sources
        report['binary_unchanged'] = check_author_files(author)
        report['evidence_unchanged'] = all(
            base.sha(path) == expected for path, expected in dependencies.items()
        )
        report['prepared_unchanged'] = all(
            prepared_hashes(s['pilot_sample']) == s['prepared_sha256'] for s in samples
        )
        report['author_source_unchanged'] = validate_author(args.bbsolver_author) == author
        if not all(
            report[k]
            for k in (
                'source_unchanged',
                'binary_unchanged',
                'evidence_unchanged',
                'prepared_unchanged',
                'author_source_unchanged',
            )
        ):
            raise ValueError('Final source/data/dependency identity changed')
        report['status'] = 'complete'
        report['all_trials_passed'] = len(rows) == 168 and all(r['status'] == 'pass' for r in rows)
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    for name in ('pilot-protocol', 'data-manifest', 'bbsolver-author', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(value is None for key, value in vars(args).items() if key != 'worker'):
        parser.error(
            'Provide frozen pilot protocol, data manifest, bbsolver author manifest and fresh output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
