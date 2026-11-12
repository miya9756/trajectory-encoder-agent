"""Bounded, calibration-frozen component studies on the existing cloth split.

Each mode owns a fresh protocol, source snapshot, archive witnesses and costs.
Packing compares two fixed native layouts. Pilot allocation calibrates a finite
path budget. SPERR calibrates identity/Morton ordering around a lattice model.
Models compares legacy/bitplane storage for the two established MDZ predictors.
These are already-seen development clips, not unseen-data evaluations.
"""

from __future__ import annotations
import argparse
import fcntl
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import zipfile
from benchmarks import trajectory_baselines as base
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import KNOT_PILOT_CONTRACT, MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.0001, 0.0005, 0.001)
CALIBRATION_RATIO = 0.0005
K_PATHS = (1, 4, 8)
MODES = ('packing', 'pilot', 'sperr', 'models')
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    concurrent_effective_address_space_bytes=(384 + 768 + 768) << 20,
    study_wall_seconds=1800,
    study_disk_cap_bytes=768 << 20,
)
PILOT_LIMITS = dict(
    LIMITS,
    max_work_bytes=64 << 20,
    author_child_address_space_bytes=0,
    concurrent_effective_address_space_bytes=(384 + 768) << 20,
)


def limits_for(mode):
    if mode not in MODES:
        raise ValueError('Unknown component-study mode')
    return dict(PILOT_LIMITS if mode == 'pilot' else LIMITS)


def definitions(mode):
    """Finite predeclared interfaces; order is also the calibration tie-break."""
    if mode == 'packing':
        return {
            'native-auto': {'auto': dict(kind='packing', storage_layout='auto')},
            'native-bitplanes': {
                'auto-bitplanes': dict(kind='packing', storage_layout='auto-bitplanes')
            },
        }
    if mode == 'pilot':
        return {
            'native-dp': {'dp-mixed': dict(kind='pilot-control', native_profile='dp-mixed')},
            'native-greedy': {
                'greedy-mixed': dict(kind='pilot-control', native_profile='greedy-mixed')
            },
            'path-rerank': {f'k{k}': dict(kind='pilot-rerank', k_paths=k) for k in K_PATHS},
        }
    if mode == 'sperr':
        return {
            'sperr-direct': {'planes-tn': dict(kind='sperr-direct')},
            'sperr-lattice': {
                name: dict(kind='sperr-lattice', ordering_profile=name)
                for name in ('none', 'morton')
            },
        }
    if mode == 'models':
        return {
            'mdz-lattice-legacy': {
                'lattice': dict(kind='mdz-model', model_profile='lattice', model_storage='legacy')
            },
            'mdz-lattice-bitplanes': {
                'lattice': dict(
                    kind='mdz-model', model_profile='lattice', model_storage='auto-bitplanes'
                )
            },
            'combined-legacy': {
                'morton-lattice': dict(
                    kind='mdz-combined', model_profile='morton-lattice', model_storage='legacy'
                )
            },
            'combined-bitplanes': {
                'morton-lattice': dict(
                    kind='mdz-combined',
                    model_profile='morton-lattice',
                    model_storage='auto-bitplanes',
                )
            },
        }
    raise ValueError('Unknown component-study mode')


def source_hashes():
    paths = []
    for package in ('trajectory_common', 'trajectory_codec', 'trajectory_agent', 'benchmarks'):
        paths.extend(sorted((ROOT / package).glob('*.py')))
    if len(paths) > 256 or sum(p.stat().st_size for p in paths) > 8 << 20:
        raise MemoryError('Measured source inventory exceeds its bounded scope')
    return {str(p.relative_to(ROOT)): runtime.sha(p) for p in paths}


def snapshot(path, sources):
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, digest in sorted(sources.items()):
            if runtime.sha(ROOT / name) != digest:
                raise ValueError('Source changed before snapshot')
            archive.write(ROOT / name, name)


def unchanged(files):
    return all(Path(p).is_file() and runtime.sha(p) == h for p, h in files.items())


def prepare_samples(manifest, pilot_recipe=None):
    from benchmarks.cloth_mesh import validate_manifest, _prepared_record

    validate_manifest(manifest)
    pilots = {}
    if pilot_recipe is not None:
        from benchmarks.round2_knots import validate_recipe

        pilots = {row['sample_id']: row for row in validate_recipe(pilot_recipe)}
        if set(pilots) != {row['id'] for row in manifest['samples']}:
            raise ValueError('Pilot and full-field clip identities differ')
    result = []
    for row in manifest['samples']:
        checked = _prepared_record(row)
        if checked['shape'][1] != 240:
            raise ValueError('Expected every original 240-frame clip')
        sample = dict(
            row,
            initial_bbox_diagonal=checked['initial_bbox_diagonal'],
            raw_geometry_bytes=checked['raw_geometry_bytes'],
        )
        if pilot_recipe is not None:
            from benchmarks.round2_knots import pilot_arrays, pilot_identity

            item = pilots[row['id']]
            if (
                item['source_sample'] != row
                or item['initial_bbox_diagonal'] != checked['initial_bbox_diagonal']
            ):
                raise ValueError('Frozen pilot source/normalization differs')
            x, clock, ids = pilot_arrays(item)
            sample.update(pilot_sample=item, pilot_identity=pilot_identity(x, clock, ids))
        result.append(sample)
    return result


def calibration_plan(samples, config):
    return [
        (method, profile, sample, CALIBRATION_RATIO)
        for method, profiles in config.items()
        for profile in profiles
        for sample in samples
        if sample['split'] == 'calibration'
    ]


def select_profiles(rows, samples, config):
    ids = [s['id'] for s in samples if s['split'] == 'calibration']
    return {
        method: base.select_profile(rows, method, ids, tuple(profiles))
        for method, profiles in config.items()
    }


def evaluation_plan(samples, selections):
    return [
        (method, selection['profile'], sample, ratio)
        for method, selection in selections.items()
        if selection['status'] == 'selected'
        for sample in samples
        if sample['split'] == 'evaluation'
        for ratio in RATIOS
    ]


def aggregate(rows, samples, method, profile, ratio, *, pilot=False):
    """Complete-case rates and costs; no partial archive or unknown-cost credit."""
    expected = {s['id']: s for s in samples if s['split'] == 'evaluation'}
    group = [
        r
        for r in rows
        if r['method'] == method
        and r['profile'] == profile
        and r['split'] == 'evaluation'
        and r['epsilon_ratio'] == ratio
    ]
    keys = [r['sample_id'] for r in group]
    complete = (
        bool(expected)
        and len(group) == len(expected)
        and len(set(keys)) == len(keys)
        and set(keys) == set(expected)
        and all(
            r['status'] == 'pass'
            and type(r.get('complete_bytes')) is int
            and r['complete_bytes'] > 0
            for r in group
        )
    )
    raw = sum(
        s['pilot_identity']['raw_bytes'] if pilot else s['raw_geometry_bytes']
        for s in expected.values()
    )
    size = sum(r['complete_bytes'] for r in group) if complete else None
    weights = sum(r['independent_audit']['visible_samples'] for r in group) if complete else 0
    rms = (
        math.sqrt(
            sum(
                r['independent_audit']['visible_samples']
                * (
                    r['independent_audit']['rms_error']
                    / expected[r['sample_id']]['initial_bbox_diagonal']
                )
                ** 2
                for r in group
            )
            / weights
        )
        if weights
        else None
    )
    known = [r['cpu_seconds'] for r in group if r.get('cpu_seconds') is not None]
    rss = [
        r['max_individual_process_rss_mib']
        for r in group
        if r.get('max_individual_process_rss_mib') is not None
    ]
    return dict(
        method=method,
        profile=profile,
        epsilon_ratio=ratio,
        comparison_complete=complete,
        complete_bytes=size,
        raw_bytes=raw,
        raw_to_complete_ratio=raw / size if size else None,
        rms_percent_D0=100 * rms if rms is not None else None,
        max_over_epsilon=max(r['independent_audit']['max_error'] / r['epsilon'] for r in group)
        if complete
        else None,
        passing_clips=sum(r['status'] == 'pass' for r in group),
        expected_clips=len(expected),
        attempts=len(group),
        failed_attempts=sum(r['status'] != 'pass' for r in group),
        known_cpu_seconds=sum(known),
        unknown_cpu_attempts=len(group) - len(known),
        total_cpu_seconds=sum(known) if len(known) == len(group) and group else None,
        total_process_wall_seconds=sum(r['process_wall_seconds'] for r in group),
        known_max_individual_process_rss_mib=max(rss) if rss else None,
        unknown_rss_attempts=len(group) - len(rss),
        max_individual_process_rss_mib=max(rss) if rss and len(rss) == len(group) else None,
        observation_scope='frozen 8-track/64-frame pilot only'
        if pilot
        else 'all original full-field float32 vertices and times',
    )


def audit_record(X, clock, record, epsilon, *, faces=None, ids=None):
    """Independent, bounded-block audit after source-free complete decoding."""
    import numpy as np

    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or X.shape[2] != 3
        or not X.shape[0]
        or not X.shape[1]
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or clock.dtype != np.float64
        or clock.shape != (X.shape[1],)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
    ):
        raise ValueError('Invalid independent source/clock/error contract')
    y = record.positions
    if (
        not isinstance(y, np.ndarray)
        or y.shape != X.shape
        or y.dtype != np.float32
        or record.times.dtype != np.float64
        or record.times.shape != clock.shape
        or record.times.tobytes() != clock.tobytes()
    ):
        raise ValueError('Independent decoder changed source dtype, shape or exact clock')
    if faces is not None and (
        not isinstance(record.triangles, np.ndarray)
        or record.triangles.shape != faces.shape
        or record.triangles.dtype != np.uint32
        or not np.array_equal(record.triangles, faces)
    ):
        raise ValueError('Independent decoder changed original triangle/vertex identities')
    if ids is not None:
        decoded_ids = getattr(record, 'track_ids', getattr(record, 'original_track_ids', None))
        if (
            not isinstance(decoded_ids, np.ndarray)
            or decoded_ids.dtype != np.uint32
            or decoded_ids.shape != ids.shape
            or decoded_ids.tobytes() != ids.tobytes()
        ):
            raise ValueError('Independent decoder changed original pilot IDs')
    maximum = 0.0
    squared = 0.0
    count = 0
    for first in range(0, len(X), 128):
        block = y[first : first + 128]
        if not np.all(np.isfinite(block)) or not np.all(np.isfinite(X[first : first + 128])):
            raise ValueError(
                'Independent decoder removed observations or returned nonfinite coordinates'
            )
        errors = np.linalg.norm(
            block.astype(np.float64) - X[first : first + 128].astype(np.float64), axis=2
        )
        maximum = max(maximum, float(errors.max()))
        squared += float(np.sum(errors * errors))
        count += errors.size
    if not math.isfinite(maximum) or maximum > epsilon:
        raise ValueError('Independent original-float32 Euclidean audit failed')
    return dict(
        max_error=maximum,
        rms_error=math.sqrt(squared / count),
        visible_samples=count,
        full_coverage=True,
        exact_original_timestamps=True,
        exact_original_identities=True,
        audit_passed=True,
    )


def sperr_author(binary_path, manifest_path):
    from trajectory_codec.author import reference_sperr as sperr_reference

    binary = Path(binary_path).resolve(strict=True)
    path = Path(manifest_path).resolve(strict=True)
    author = json.loads(path.read_text())
    if (
        author.get('status') not in (None, 'complete')
        or author.get('author_commit') != sperr_reference.AUTHOR_COMMIT
        or author.get('binary_sha256') != runtime.sha(binary)
        or author.get('profiles') != list(sperr_reference.PROFILES)
    ):
        raise ValueError('Pinned SPERR author manifest/executable differs')
    files = dict(author.get('decoder_files_sha256', {}))
    files[str(binary)] = author['binary_sha256']
    files[str(path)] = runtime.sha(path)
    if not unchanged(files):
        raise ValueError('SPERR decoder dependency differs')
    return dict(
        binary=str(binary),
        binary_sha256=author['binary_sha256'],
        author_commit=author['author_commit'],
        decoder_files_sha256=files,
    )


def mdz_author(binary_path, manifest_path):
    from trajectory_codec.author import reference_mdz as mdz_reference

    binary = Path(binary_path).resolve(strict=True)
    path = Path(manifest_path).resolve(strict=True)
    author = json.loads(path.read_text())
    if (
        author.get('status') not in ('ready-frozen', 'complete')
        or author.get('author_commit') != mdz_reference.AUTHOR_COMMIT
        or author.get('binary_sha256') != runtime.sha(binary)
        or author.get('profiles') != list(mdz_reference.PROFILES)
    ):
        raise ValueError('Pinned MDZ author manifest/executable differs')
    files = dict(author.get('decoder_files_sha256') or {})
    files[str(binary)] = author['binary_sha256']
    files[str(path)] = runtime.sha(path)
    if not unchanged(files):
        raise ValueError('MDZ decoder dependency differs')
    return dict(
        binary=str(binary),
        binary_sha256=author['binary_sha256'],
        author_commit=author['author_commit'],
        decoder_files_sha256=files,
    )


def packet_check(blob, metrics):
    if (
        not isinstance(blob, bytes)
        or not 0 < len(blob) <= 64 << 20
        or type(metrics.get('complete_bytes')) is not int
        or metrics['complete_bytes'] != len(blob)
        or not metrics.get('audit_passed')
        or not metrics.get('full_coverage')
    ):
        raise ValueError('Component returned an incomplete or unaudited archive')


def worker(path):
    if path.stat().st_size > 1 << 20:
        raise MemoryError('Worker request exceeds bounded metadata size')
    q = json.loads(path.read_text())
    mode = q['mode']
    p = limits_for(mode)
    runtime.install_limits(True, limits=p)
    import numpy as np
    from benchmarks.cloth_mesh import _prepared_record

    sample = q['sample']
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    phase = 'preflight'
    try:
        before = source_hashes()
        if before != q['source_sha256'] or not unchanged(q['evidence_sha256']):
            raise ValueError('Frozen source/evidence/decoder changed')
        checked = _prepared_record(sample)
        if checked['initial_bbox_diagonal'] != sample['initial_bbox_diagonal']:
            raise ValueError('Original D0 changed')
        if (
            q['definition'] != definitions(mode).get(q['method'], {}).get(q['profile'])
            or q['epsilon_ratio']
            not in ((CALIBRATION_RATIO,) if sample['split'] == 'calibration' else RATIOS)
            or q['epsilon'] != sample['initial_bbox_diagonal'] * q['epsilon_ratio']
        ):
            raise ValueError('Worker request differs from frozen component/quality plan')
        config = q['definition']
        kwargs = dict(max_work_bytes=p['max_work_bytes'])
        if mode == 'pilot':
            from benchmarks.round2_knots import pilot_arrays, pilot_identity

            x, clock, ids = pilot_arrays(sample['pilot_sample'])
            faces = None
            if pilot_identity(x, clock, ids) != sample['pilot_identity']:
                raise ValueError('Frozen pilot vectors/clock/IDs changed')
        else:
            x = np.load(sample['positions_path'], mmap_mode='r', allow_pickle=False)
            clock = np.load(sample['times_path'], allow_pickle=False)
            faces = np.load(sample['triangles_path'], allow_pickle=False)
            ids = None
        phase = 'encode-decode-audit'
        if config['kind'] == 'packing':
            from trajectory_agent import mesh
            from trajectory_codec.mesh import mesh_archive

            blob, metrics = mesh.encode_candidate(
                x,
                clock,
                faces,
                q['epsilon'],
                'greedy-mixed',
                {'storage_layout': config['storage_layout']},
                batch_tracks=128,
                **kwargs,
            )
            packet_check(blob, metrics)
            decoded = mesh_archive.unpack_mesh(blob, threads=1, **kwargs)
        elif config['kind'] in ('pilot-control', 'pilot-rerank'):
            name = (
                'benchmarks.knot_allocation'
                if config['kind'] == 'pilot-control'
                else 'benchmarks.knot_paths'
            )
            module = importlib.import_module(name)
            options = (
                {'profile': config['native_profile']}
                if config['kind'] == 'pilot-control'
                else {'profile': 'entropy-rerank', 'k_paths': config['k_paths']}
            )
            blob, metrics = module.encode_candidate(
                x, clock, ids, q['epsilon'], wall_seconds=86, **kwargs, **options
            )
            packet_check(blob, metrics)
            decoded = module.decode_archive(blob, **kwargs)
        elif config['kind'] in ('sperr-direct', 'sperr-lattice'):
            name = (
                'trajectory_codec.author.reference_sperr'
                if config['kind'] == 'sperr-direct'
                else 'trajectory_codec.author.reference_sperr_models'
            )
            module = importlib.import_module(name)
            author = q['author']
            options = (
                {'profile': 'planes-tn'}
                if config['kind'] == 'sperr-direct'
                else {'profile': 'lattice', 'ordering_profile': config['ordering_profile']}
            )
            blob, metrics = module.encode_candidate(
                x,
                clock,
                faces,
                q['epsilon'],
                binary=author['binary'],
                author_commit=author['author_commit'],
                wall_seconds=86,
                **kwargs,
                **options,
            )
            packet_check(blob, metrics)
            remaining = 88 - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('No budget remains for independent complete-archive replay')
            decoded = module.decode_archive(
                blob, binary=author['binary'], wall_seconds=remaining, **kwargs
            )
        elif config['kind'] in ('mdz-model', 'mdz-combined'):
            name = (
                'trajectory_codec.author.reference_mdz_models'
                if config['kind'] == 'mdz-model'
                else 'trajectory_codec.author.reference_mdz_ordered_models'
            )
            module = importlib.import_module(name)
            author = q['author']
            blob, metrics = module.encode_candidate(
                x,
                clock,
                faces,
                q['epsilon'],
                binary=author['binary'],
                profile=config['model_profile'],
                model_storage=config['model_storage'],
                author_commit=author['author_commit'],
                wall_seconds=86,
                **kwargs,
            )
            packet_check(blob, metrics)
            remaining = 88 - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('No budget remains for independent complete-archive replay')
            decoded = module.decode_archive(
                blob, binary=author['binary'], wall_seconds=remaining, **kwargs
            )
        else:
            raise ValueError('Unknown frozen component definition')
        audit = audit_record(x, clock, decoded, q['epsilon'], faces=faces, ids=ids)
        if source_hashes() != before or not unchanged(q['evidence_sha256']):
            raise ValueError('Source/evidence/decoder changed during trial')
        _prepared_record(sample)
        phase = 'artifact'
        target = folder / 'native.component'
        target.write_bytes(blob)
        result = dict(
            status='pass',
            complete_bytes=len(blob),
            archive_path=str(target),
            archive_sha256=runtime.sha(target),
            metrics=metrics,
            independent_audit=audit,
            elapsed_seconds=time.monotonic() - started,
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
    result = runtime.record_worker_result(
        result, contract_id=KNOT_PILOT_CONTRACT if mode == 'pilot' else MESH_CONTRACT, phase=phase
    )
    runtime.dump(folder / 'result.json', result)
    return 0 if result['status'] == 'pass' else 2


def run(args):
    mode = args.mode
    p = limits_for(mode)
    runtime.install_limits(limits=p)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Component-study output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    evidence = {str(manifest_path): runtime.sha(manifest_path)}
    recipe = None
    author = None
    if mode == 'pilot':
        if args.pilot_protocol is None:
            raise ValueError('Pilot mode requires the original frozen pilot recipe')
        recipe_path = args.pilot_protocol.resolve(strict=True)
        recipe = json.loads(recipe_path.read_text())
        if recipe.get('data_manifest_sha256') != runtime.sha(manifest_path):
            raise ValueError('Pilot uses another data manifest')
        evidence[str(recipe_path)] = runtime.sha(recipe_path)
    if mode == 'sperr':
        if args.sperr_binary is None or args.sperr_author is None:
            raise ValueError('SPERR mode requires a pinned binary and author manifest')
        author = sperr_author(args.sperr_binary, args.sperr_author)
        evidence.update(author['decoder_files_sha256'])
    if mode == 'models':
        if args.mdz_binary is None or args.mdz_author is None:
            raise ValueError('Models mode requires a pinned MDZ binary and author manifest')
        author = mdz_author(args.mdz_binary, args.mdz_author)
        evidence.update(author['decoder_files_sha256'])
    samples = prepare_samples(manifest, recipe)
    config = definitions(mode)
    sources = source_hashes()
    snapshot(out / 'measured-source.zip', sources)
    runtime.dump(out / 'source-sha256.json', sources)
    protocol = dict(
        schema=1,
        mode=mode,
        samples=samples,
        definitions=config,
        limits=p,
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        dataset_repository=manifest['repository'],
        dataset_revision=manifest['revision'],
        author=author,
        calibration_epsilon_ratio=CALIBRATION_RATIO,
        evaluation_epsilon_ratios=list(RATIOS),
        native_batch_tracks=128,
        selection_rule='all three calibration clips must pass; minimize pooled complete bytes; ties keep declared profile order; freeze before evaluation',
        error_contract='maximum Euclidean error at every declared original float32 observation; exact float64 clock and original identities; no coverage loss',
        normalization='epsilon=ratio*initial complete-mesh bbox diagonal; no coordinate rescaling or pilot-window normalization',
        byte_scope='complete pilot packet with clock/IDs only'
        if mode == 'pilot'
        else 'complete field archive including clocks, one topology, all predictor/permutation/stream/framing bytes',
        evidence_scope='existing already-seen three calibration and six evaluation cloth clips; pilot ratios are not whole-field ratios',
        runtime_versions={
            name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl')
        },
    )
    runtime.dump(out / 'protocol.json', protocol)
    evidence = dict(evidence)
    evidence[str(out / 'protocol.json')] = runtime.sha(out / 'protocol.json')
    evidence[str(out / 'measured-source.zip')] = runtime.sha(out / 'measured-source.zip')
    rows = []
    selections = {}
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=runtime.identity(protocol),
        rows=rows,
        selections=selections,
        skipped_evaluation={},
        expected_calibration_rows=len(calibration_plan(samples, config)),
        maximum_evaluation_rows=len(config) * 18,
    )

    def checkpoint():
        report.update(
            elapsed_seconds=time.monotonic() - started,
            complete_archive_bytes=sum(r.get('complete_bytes') or 0 for r in rows),
        )
        report['aggregates'] = [
            aggregate(
                rows,
                samples,
                method,
                selections.get(method, {}).get('profile'),
                ratio,
                pilot=mode == 'pilot',
            )
            for method in config
            for ratio in RATIOS
        ]
        runtime.dump(out / 'report.json', report)

    def perform(method, profile, sample, ratio):
        if source_hashes() != sources or not unchanged(evidence):
            raise ValueError('Frozen source/data/config/dependency changed')
        if (
            sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
            + p['trial_disk_reserve_bytes']
            > p['study_disk_cap_bytes']
        ):
            raise MemoryError('Study disk reserve exhausted')
        with runtime.LOCK.open('a') as lock:
            while True:
                if time.monotonic() - started + p['trial_wall_seconds'] > p['study_wall_seconds']:
                    raise TimeoutError('Component-study cumulative wall budget exhausted')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            entry = dict(
                mode=mode,
                definition=config[method][profile],
                evidence_sha256=evidence,
                author=author,
            )
            row = runtime.run_trial(
                out,
                len(rows),
                method,
                profile,
                sample,
                ratio,
                entry,
                sources,
                root=ROOT,
                worker_module='benchmarks.component_study',
                limits=p,
                contract_id=KNOT_PILOT_CONTRACT if mode == 'pilot' else MESH_CONTRACT,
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

    checkpoint()
    try:
        for task in calibration_plan(samples, config):
            perform(*task)
        selections.update(select_profiles(rows, samples, config))
        runtime.dump(out / 'calibration-selection.json', selections)
        report['selection_sha256'] = runtime.sha(out / 'calibration-selection.json')
        evidence[str(out / 'calibration-selection.json')] = report['selection_sha256']
        checkpoint()
        for method, selection in selections.items():
            if selection['status'] != 'selected':
                report['skipped_evaluation'][method] = 18
        for task in evaluation_plan(samples, selections):
            perform(*task)
        report.update(
            source_unchanged=source_hashes() == sources, evidence_unchanged=unchanged(evidence)
        )
        if not report['source_unchanged'] or not report['evidence_unchanged']:
            raise ValueError('Final source/evidence identity changed')
        report['status'] = 'complete'
        report['all_evaluation_passed'] = all(
            aggregate(rows, samples, m, s['profile'], r, pilot=mode == 'pilot')[
                'comparison_complete'
            ]
            for m, s in selections.items()
            for r in RATIOS
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--data-manifest', type=Path)
    parser.add_argument('--pilot-protocol', type=Path)
    parser.add_argument('--sperr-binary', type=Path)
    parser.add_argument('--sperr-author', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--mdz-binary', type=Path)
    parser.add_argument('--mdz-author', type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(getattr(args, name) is None for name in ('mode', 'data_manifest', 'output_dir')):
        parser.error('Provide mode, data manifest and a fresh output directory')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
