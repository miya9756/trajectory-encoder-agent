"""Bounded, predeclared shared-temporal-knot test on unseen complete fields.

Four temporal arms share grouping, quantization, integer storage, field/mesh
framing and a decoder. Direct MDZ and the shipped live four-way MDZ selector
remain complete-codec controls. Source arrays enter each decoder worker only
after its warmup and all three timed replays have finished.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks import unified
from trajectory_common import experiment_runtime as rt
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.0001, 0.0005, 0.001)
ENCODE_REPEATS = 1
DECODE_REPEATS = 3
FIELD_COUNT = 4
SHARED_SAMPLE_EVALUATIONS = 2_000_000_000
WARMUP_WALL_SECONDS = 60
TEMPORAL_OPTIONS = dict(
    group_size=32,
    max_span=16,
    quantization_ratio=0.5,
    threads=1,
    max_work_bytes=256 << 20,
    wall_seconds=88,
)
LIMITS = dict(
    unified.LIMITS,
    trial_wall_seconds=120,
    trial_cpu_upper_bound_seconds=120,
    study_wall_seconds=3600,
    study_disk_cap_bytes=2 << 30,
    trial_disk_reserve_bytes=272 << 20,
)
TEMPORAL_METHODS = ('independent-greedy', 'independent-dp', 'shared-additive', 'shared-entropy')


def read(path, maximum=64 << 20):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= maximum:
        raise ValueError('Need bounded regular shared-knot metadata')
    return json.loads(path.read_text())


def definitions():
    old = unified.definitions()
    return {
        'independent-greedy': dict(
            module='trajectory_codec.native.shared_temporal',
            family='independent',
            allocator='greedy-mixed',
            options=dict(TEMPORAL_OPTIONS),
        ),
        'independent-dp': dict(
            module='trajectory_codec.native.shared_temporal',
            family='independent',
            allocator='dp-mixed',
            options=dict(TEMPORAL_OPTIONS),
        ),
        'shared-additive': dict(
            module='trajectory_codec.native.shared_temporal',
            family='shared',
            allocator='additive',
            options=dict(
                TEMPORAL_OPTIONS, k_paths=8, max_sample_evaluations=SHARED_SAMPLE_EVALUATIONS
            ),
        ),
        'shared-entropy': dict(
            module='trajectory_codec.native.shared_temporal',
            family='shared',
            allocator='entropy',
            options=dict(
                TEMPORAL_OPTIONS, k_paths=8, max_sample_evaluations=SHARED_SAMPLE_EVALUATIONS
            ),
        ),
        'mdz': copy.deepcopy(old['mdz']),
        'selector-four': copy.deepcopy(old['selector-four']),
    }


def finite_plan(samples, methods=None):
    """Two reversed field pairs per bound, without inspecting codec outcomes."""
    methods = definitions() if methods is None else methods
    if (
        len(samples) != FIELD_COUNT
        or len({s['id'] for s in samples}) != FIELD_COUNT
        or any(s.get('split') != 'evaluation' for s in samples)
        or set(methods) != set(definitions())
    ):
        raise ValueError('Need four distinct complete evaluation fields and all six fixed arms')
    names = list(methods)
    plan = []
    for index, sample in enumerate(samples):
        for bound, ratio in enumerate(RATIOS):
            rotation = (3 * (index // 2) + bound) % len(names)
            order = names[rotation:] + names[:rotation]
            if index % 2:
                order.reverse()
            plan.extend((sample, ratio, method) for method in order)
    return plan


def prepared_evidence(samples):
    """Hash exact prepared arrays without importing or materializing NumPy."""
    files = {}
    for sample in samples:
        original = [
            Path(sample[name]) for name in ('positions_path', 'times_path', 'triangles_path')
        ]
        if any(path.is_symlink() for path in original):
            raise ValueError('Prepared files must be regular canonical witnesses')
        paths = [path.resolve(strict=True) for path in original]
        if len({p.parent for p in paths}) != 1:
            raise ValueError('One prepared field needs one canonical directory')
        entries = sample.get('prepared_files')
        if not isinstance(entries, dict) or set(entries) != {p.name for p in paths}:
            raise ValueError('Need exactly three prepared-file identities per field')
        for path in paths:
            identity = entries[path.name]
            if (
                path.is_symlink()
                or not path.is_file()
                or not 0 < path.stat().st_size <= 64 << 20
                or identity.get('bytes') != path.stat().st_size
                or identity.get('sha256') != rt.sha(path)
            ):
                raise ValueError('Prepared complete field changed: ' + str(path))
            files[str(path)] = identity['sha256']
    return files


def validate_manifest(manifest, holdout_receipt_sha256, *, holdout_receipt=None):
    if (
        manifest.get('schema') != 1
        or manifest.get('status') != 'frozen'
        or manifest.get('holdout_receipt_sha256') != holdout_receipt_sha256
    ):
        raise ValueError('Need a frozen manifest bound to the passing unseen-field audit')
    samples = manifest.get('samples')
    if not isinstance(samples, list):
        raise ValueError('Missing complete held-out field list')
    finite_plan(samples)
    for sample in samples:
        shape = sample.get('shape')
        diagonal = sample.get('initial_bbox_diagonal')
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or shape[2] != 3
            or any(type(n) is not int or n <= 0 for n in shape)
            or shape[0] > 8192
            or shape[1] > 512
            or math.prod(shape[:2]) > 1_048_576
            or sample.get('dtype') not in ('<f4', 'float32')
            or isinstance(diagonal, bool)
            or not isinstance(diagonal, (int, float))
            or not math.isfinite(diagonal)
            or diagonal <= 0
            or sample.get('corpus') not in ('cloth', 'dt4d')
        ):
            raise ValueError('Field exceeds fixed full-observation dtype/shape/normalization scope')
        # This identity is retained verbatim in the protocol for independent
        # audit against the original-source exclusion receipt.
        identity = sample.get('source_identity', sample.get('sourceidentity'))
        if not isinstance(identity, dict) or not identity:
            raise ValueError('Missing original unseen-source identity')
    files = prepared_evidence(samples)
    if holdout_receipt is not None:
        selected = holdout_receipt.get('selected')
        if (
            holdout_receipt.get('status') != 'pass'
            or not isinstance(selected, list)
            or len(selected) != FIELD_COUNT
            or {row.get('id') for row in selected} != {s['id'] for s in samples}
            or holdout_receipt.get('compression_results_used_for_selection') is not False
            or holdout_receipt.get('geometry_arrays_loaded') is not False
        ):
            raise ValueError(
                'Holdout audit does not certify this pre-result original-source selection'
            )
        chosen = {row['id']: row for row in selected}
        for sample in samples:
            identity = sample.get('source_identity', sample.get('sourceidentity'))
            original = chosen[sample['id']]
            if (
                identity.get('id') != sample['id']
                or identity.get('path') != original.get('path')
                or identity.get('sha256') != original.get('source_sha256')
                or sample['shape'] != original.get('shape')
                or sample['dtype'] != original.get('dtype')
                or sample.get('all_vertices_and_frames_retained') is not True
                or original.get('all_vertices_and_frames_retained') is not True
            ):
                raise ValueError('Prepared field differs from the unseen original-source witness')
            path = Path(identity['path'])
            if path.is_symlink() or not path.is_file() or rt.sha(path) != identity['sha256']:
                raise ValueError('Original unseen source changed')
            files[str(path.resolve())] = identity['sha256']
    return samples, files


def validate_round_plan(plan, manifest):
    """The protocol cannot quietly change a pre-coordinate finite experiment."""
    p = plan.get('temporal_profile', {})
    r = plan.get('resources', {})
    if (
        plan.get('schema') != 1
        or plan.get('status') != 'frozen-before-holdout-coordinate-decoding-and-compression'
        or plan.get('selected_ids') != [s['id'] for s in manifest['samples']]
        or plan.get('methods') != list(definitions())
        or plan.get('epsilon_ratios') != list(RATIOS)
        or plan.get('expected_cases') != FIELD_COUNT * len(RATIOS) * len(definitions())
        or plan.get('encode_repeats') != ENCODE_REPEATS
        or plan.get('source_free_decode_repeats') != DECODE_REPEATS
        or p.get('group_size') != 32
        or p.get('max_span') != 16
        or p.get('quantization_ratio') != 0.5
        or p.get('entropy_paths') != 8
        or r.get('one_cpu') is not True
        or r.get('numerical_threads') != 1
        or r.get('phase_cpu_seconds') != LIMITS['trial_cpu_upper_bound_seconds']
        or r.get('phase_wall_seconds') != LIMITS['trial_wall_seconds']
        or r.get('study_wall_seconds') != LIMITS['study_wall_seconds']
        or r.get('study_disk_bytes') != LIMITS['study_disk_cap_bytes']
        or r.get('study_reserved_workspace_bytes') != LIMITS['trial_disk_reserve_bytes']
        or r.get('worker_address_space_bytes') != LIMITS['worker_hard_address_space_bytes']
        or r.get('controller_soft_address_space_bytes') != LIMITS['parent_soft_address_space_bytes']
        or r.get('author_child_address_space_bytes') != LIMITS['author_child_address_space_bytes']
        or r.get('work_bytes') != LIMITS['max_work_bytes']
    ):
        raise ValueError('Study differs from its frozen pre-coordinate plan')


def validate_budget_supplement(budget, manifest, round_plan_sha256):
    if (
        budget.get('schema') != 1
        or budget.get('status') != 'frozen-before-holdout-compression'
        or budget.get('round_plan_sha256') != round_plan_sha256
        or budget.get('holdout_plan_sha256') != manifest.get('holdout_plan_sha256')
        or budget.get('max_sample_evaluations') != SHARED_SAMPLE_EVALUATIONS
        or budget.get('max_candidate_evaluations') != 20_000_000
        or budget.get('warmup_helper_wall_seconds') != WARMUP_WALL_SECONDS
        or budget.get('library_wall_seconds') != TEMPORAL_OPTIONS['wall_seconds']
        or budget.get('phase_cpu_seconds') != LIMITS['trial_cpu_upper_bound_seconds']
        or budget.get('phase_wall_seconds') != LIMITS['trial_wall_seconds']
        or budget.get('work_bytes') != LIMITS['max_work_bytes']
        or budget.get('worker_address_space_bytes') != LIMITS['worker_hard_address_space_bytes']
        or budget.get('one_cpu') is not True
        or budget.get('numerical_threads') != 1
    ):
        raise ValueError(
            'Admission/warmup profile differs from its premeasurement budget supplement'
        )
    bounds = budget.get('bounds')
    if (
        not isinstance(bounds, list)
        or len(bounds) != FIELD_COUNT
        or {(r.get('id'), tuple(r.get('shape', []))) for r in bounds}
        != {(s['id'], tuple(s['shape'])) for s in manifest['samples']}
    ):
        raise ValueError('Admission-work bound inventory differs from the complete held-out fields')
    for bound in bounds:
        values = [
            bound.get(name)
            for name in (
                'all_track_admission_probe_upper_bound',
                'all_track_admission_sample_visit_upper_bound',
                'eight_rank_selected_path_regeneration_sample_visit_upper_bound',
            )
        ]
        if (
            any(type(value) is not int or value <= 0 for value in values)
            or values[0] > 20_000_000
            or sum(values[1:]) > SHARED_SAMPLE_EVALUATIONS
        ):
            raise ValueError('Frozen whole-field work bound exceeds the admitted profile')


def load_source(sample):
    """Only worker source preflight/post-timing audit may load original arrays."""
    import numpy as np

    prepared_evidence([sample])
    x, clock, faces = [
        np.load(sample[key], allow_pickle=False)
        for key in ('positions_path', 'times_path', 'triangles_path')
    ]
    if (
        x.dtype != np.float32
        or list(x.shape) != sample['shape']
        or not x.flags.c_contiguous
        or clock.dtype != np.float64
        or clock.shape != (x.shape[1],)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
        or faces.dtype != np.uint32
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not 1 <= len(faces) <= 16384
        or int(faces.max()) >= len(x)
        or np.any(faces[:, 0] == faces[:, 1])
        or np.any(faces[:, 0] == faces[:, 2])
        or np.any(faces[:, 1] == faces[:, 2])
    ):
        raise ValueError('Prepared field changed original array identity')
    for first in range(0, len(x), 128):
        if not np.all(np.isfinite(x[first : first + 128])):
            raise ValueError('Shared-knot mesh requires every original observed XYZ sample')
    initial = x[:, 0].astype(np.float64)
    diagonal = float(np.hypot.reduce(initial.max(axis=0) - initial.min(axis=0)))
    if diagonal != sample['initial_bbox_diagonal']:
        raise ValueError('Original initial-frame normalization changed')
    if x.nbytes + clock.nbytes + faces.nbytes != sample.get('raw_geometry_bytes'):
        raise ValueError('Complete raw geometry accounting changed')
    return x, clock, faces


def audit_source(source, record, epsilon):
    from benchmarks.component_study import audit_record

    x, clock, faces = source
    quality = audit_record(x, clock, record, epsilon, faces=faces)
    return dict(quality, decoded_sha256=unified.decoded_digest(record))


def encode_call(definition, authors, source, epsilon):
    x, clock, faces = source
    if definition.get('module') != 'trajectory_codec.native.shared_temporal':
        return unified.encode_call(definition, authors, x, clock, faces, epsilon)
    from trajectory_codec.native import shared_temporal

    options = dict(definition['options'])
    if definition['family'] == 'independent':
        field, metrics = shared_temporal.encode_independent(
            x, clock, epsilon, method=definition['allocator'], **options
        )
    else:
        field, metrics = shared_temporal.encode(
            x, clock, epsilon, policy=definition['allocator'], **options
        )
    blob = shared_temporal.pack_mesh(field, faces, max_work_bytes=LIMITS['max_work_bytes'])
    return blob, dict(
        metrics,
        inner_field_bytes=len(field),
        complete_bytes=len(blob),
        raw_coordinate_bytes=int(x.nbytes),
        raw_geometry_bytes=int(x.nbytes + clock.nbytes + faces.nbytes),
        byte_scope='Complete grouped temporal mesh, including clock, grouping, model, topology and headers',
    )


def decode_call(definition, authors, blob):
    if definition.get('module') == 'trajectory_codec.native.shared_temporal':
        from trajectory_codec.native.shared_temporal import decode_mesh

        return decode_mesh(blob, max_work_bytes=LIMITS['max_work_bytes'], threads=1)
    return unified.decode_call(definition, authors, blob)


def verified_encode(encode, decode, audit, *, timer=time.perf_counter):
    """Admit fresh complete packets only after the common outer source audit.

    New library encoders can return private fitting diagnostics instead of
    pretending that an unverified mesh has already passed a complete audit.
    Existing reference public encoders retain their internal work in this same
    timed boundary. No producer acceptance flag can replace this fresh decode.
    """
    began = timer()
    blob, metrics = encode()
    if (
        not isinstance(blob, bytes)
        or not 0 < len(blob) <= 64 << 20
        or not isinstance(metrics, dict)
        or type(metrics.get('complete_bytes')) is not int
        or metrics['complete_bytes'] != len(blob)
    ):
        raise ValueError('Producer did not return one complete bounded packet')
    record = decode(blob)
    quality = audit(record)
    if quality.get('audit_passed') is not True or quality.get('full_coverage') is not True:
        raise ValueError('Fresh complete-source audit did not certify acceptance')
    metrics = dict(
        metrics,
        audit_passed=True,
        full_coverage=True,
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
    )
    seconds = timer() - began
    del record
    return blob, metrics, quality, seconds


def warmup_worker():
    """One tiny common native/shared warmup, charged to every encoder phase."""
    rt.install_limits(True, limits=LIMITS)
    import numpy as np
    from trajectory_codec.native import shared_temporal

    clock = np.arange(12, dtype=np.float64)
    x = np.zeros((4, len(clock), 3), np.float32)
    for row in range(len(x)):
        x[row, :, 0] = row + clock * 0.005
        x[row, :, 1] = row * 0.1 + clock * clock * 0.0001
    options = dict(TEMPORAL_OPTIONS)
    for method in ('greedy-mixed', 'dp-mixed'):
        blob, _ = shared_temporal.encode_independent(x, clock, 0.001, method=method, **options)
        shared_temporal.decode(blob, max_work_bytes=LIMITS['max_work_bytes'], threads=1)
    for policy in ('additive', 'entropy'):
        blob, _ = shared_temporal.encode(x, clock, 0.001, policy=policy, k_paths=8, **options)
        shared_temporal.decode(blob, max_work_bytes=LIMITS['max_work_bytes'], threads=1)
    from trajectory_codec.native import _temporal_kernels

    threads = 1
    if _temporal_kernels.NUMBA_AVAILABLE:
        import numba

        threads = numba.get_num_threads()
    print(
        json.dumps(
            dict(
                status='pass',
                numba_threads=threads,
                scope='Tiny independent/shared synthetic warmup only',
                **rt.worker_usage(),
            )
        ),
        flush=True,
    )
    return 0


def common_warmup(path):
    path = Path(path)
    began = time.monotonic()
    try:
        with path.open('w') as log:
            result = subprocess.run(
                [sys.executable, '-m', 'benchmarks.shared_knots_study', '--warmup-worker'],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=WARMUP_WALL_SECONDS,
                check=False,
            )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('Common shared-knot warmup exceeded 60 seconds') from error
    if result.returncode != 0 or not 0 < path.stat().st_size <= 1 << 20:
        raise RuntimeError('Common shared-knot warmup exited abnormally')
    observed = json.loads(path.read_text().splitlines()[-1])
    if observed.get('status') != 'pass' or observed.get('numba_threads') != 1:
        raise ValueError('Common warmup did not confirm one numerical thread')
    return dict(seconds=time.monotonic() - began, process_returncode=0, observed=observed)


def encode_phase(q, folder):
    warm = common_warmup(folder / 'warmup-process.log')
    source = load_source(q['sample'])
    blob, metrics, quality, seconds = verified_encode(
        lambda: encode_call(q['definition'], q['authors'], source, q['epsilon']),
        lambda packet: decode_call(q['definition'], q['authors'], packet),
        lambda record: audit_source(source, record, q['epsilon']),
    )
    target = folder / 'archive.bin'
    target.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    repetition = dict(
        verified_encode_seconds=seconds,
        complete_bytes=len(blob),
        archive_sha256=digest,
        audit=quality,
        selected_label=metrics.get('selected_label'),
        candidate_attempts=len(metrics.get('candidates', [])),
    )
    return dict(
        status='pass',
        complete_bytes=len(blob),
        archive_path=str(target),
        archive_sha256=digest,
        encode_decoded_sha256=quality['decoded_sha256'],
        metrics=metrics,
        independent_audit=quality,
        encode_repetitions=[repetition],
        encode_seconds=unified.summary([seconds]),
        warmup_seconds=warm['seconds'],
        warmup_report=warm,
        stable_packet_hashes=True,
        stable_complete_bytes=True,
    )


def accepted_packet(q):
    path = Path(q['archive_path'])
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= 64 << 20
        or path.stat().st_size != q['complete_bytes']
        or rt.sha(path) != q['archive_sha256']
    ):
        raise ValueError('Accepted complete archive changed')
    return path.read_bytes()


def decode_phase(q):
    blob = accepted_packet(q)
    # Only blob and a fixed decoder enter the timed function; no original
    # numerical array is loaded in this process until all four calls finish.
    record, repetitions, warm = unified.timed_decodes(
        blob,
        lambda packet: decode_call(q['definition'], q['authors'], packet),
        repeats=DECODE_REPEATS,
    )
    decoded_sha256 = unified.decoded_digest(record)
    if decoded_sha256 != q['encode_decoded_sha256']:
        raise ValueError('Source-free decoder changed the accepted encoded output')
    source = load_source(q['sample'])
    quality = audit_source(source, record, q['epsilon'])
    return dict(
        status='pass',
        complete_bytes=len(blob),
        archive_sha256=q['archive_sha256'],
        decoded_sha256=decoded_sha256,
        independent_audit=quality,
        decode_repetitions=repetitions,
        decode_seconds=unified.summary([r['decode_seconds'] for r in repetitions]),
        warmup_seconds=warm['seconds'],
        warmup_decoded_sha256=warm['decoded_sha256'],
        source_loaded_after_all_decode_timers=True,
        matches_encoded_output=True,
    )


def worker(path):
    rt.install_limits(True, limits=LIMITS)
    q = read(path, 4 << 20)
    folder = Path(q['trial_dir'])
    began = time.monotonic()
    result = {}
    phase = 'preflight'
    try:
        if (
            q.get('definition') != definitions().get(q.get('method'))
            or q.get('phase') not in ('encode', 'decode')
            or q.get('epsilon_ratio') not in RATIOS
            or q.get('epsilon') != q['epsilon_ratio'] * q['sample']['initial_bbox_diagonal']
        ):
            raise ValueError('Worker request differs from the frozen profile or hard ceiling')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Frozen source/input/configuration/decoder changed')
        setup = time.perf_counter()
        importlib.import_module(q['definition']['module'])
        setup_seconds = time.perf_counter() - setup
        phase = q['phase']
        result = encode_phase(q, folder) if phase == 'encode' else decode_phase(q)
        result['setup_seconds'] = setup_seconds
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Source/input/configuration changed during worker execution')
        result.update(source_unchanged=True, evidence_unchanged=True)
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            partial_result=result,
        )
    result.update(elapsed_seconds=time.monotonic() - began, phase=phase)
    rt.dump(
        folder / 'result.json',
        rt.record_worker_result(result, contract_id=MESH_CONTRACT, phase=phase),
    )
    return 0 if result['status'] == 'pass' else 2


def merge_case(encoding, decoding):
    row = unified.merge_case(encoding, decoding)
    if row['status'] == 'pass':
        if (
            encoding['archive_sha256'] != decoding.get('archive_sha256')
            or encoding['complete_bytes'] != decoding.get('complete_bytes')
            or encoding['encode_decoded_sha256'] != decoding.get('decoded_sha256')
            or decoding.get('source_loaded_after_all_decode_timers') is not True
        ):
            row.update(
                status='failed',
                complete_bytes=None,
                failure_phase='decode-witness',
                error='Complete archive/output/timing identity changed',
            )
        row.update(
            encode_decoded_sha256=encoding['encode_decoded_sha256'],
            decoded_sha256=decoding.get('decoded_sha256'),
            warmup_decoded_sha256=decoding.get('warmup_decoded_sha256'),
        )
    return row


def run(args):
    rt.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    began = time.monotonic()
    manifest_path = args.manifest.resolve(strict=True)
    receipt_path = args.holdout_receipt.resolve(strict=True)
    review_path = args.preparation_review.resolve(strict=True)
    plan_path = args.round_plan.resolve(strict=True)
    budget_path = args.premeasurement_budget.resolve(strict=True)
    methods_path = args.methods.resolve(strict=True)
    receipt = read(receipt_path)
    if receipt.get('status') != 'pass':
        raise ValueError('A passing original-source unseen-field audit is required')
    manifest = read(manifest_path)
    samples, evidence = validate_manifest(manifest, rt.sha(receipt_path), holdout_receipt=receipt)
    review = read(review_path)
    if (
        review.get('status') != 'pass'
        or review.get('manifest_sha256') != rt.sha(manifest_path)
        or review.get('holdout_receipt_sha256') != rt.sha(receipt_path)
    ):
        raise ValueError(
            'Prepared arrays lack an independently passing review bound to this manifest'
        )
    if manifest.get('round_plan_sha256') != rt.sha(plan_path):
        raise ValueError('Manifest changed the pre-coordinate round-plan identity')
    validate_round_plan(read(plan_path), manifest)
    validate_budget_supplement(read(budget_path), manifest, rt.sha(plan_path))
    methods = definitions()
    authors, author_files = unified.validate_authors(read(methods_path), methods)
    evidence.update(author_files)
    for path in (manifest_path, receipt_path, review_path, plan_path, budget_path, methods_path):
        evidence[str(path)] = rt.sha(path)
    finite = finite_plan(samples, methods)
    expected = FIELD_COUNT * len(RATIOS) * len(methods)
    if len(finite) != expected:
        raise ValueError('Finite shared-knot case inventory changed')
    if args.check_only:
        result = dict(
            status='pass',
            phase='metadata-and-author-preflight-only',
            samples=[s['id'] for s in samples],
            methods=methods,
            expected_cases=expected,
            limits=LIMITS,
            evidence_sha256=evidence,
            source_sha256=unified.source_hashes(),
            numerical_fits_run=False,
            original_arrays_loaded=False,
        )
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Shared-knot study requires a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sources = unified.source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        study='shared-knots-unseen',
        samples=samples,
        methods=methods,
        authors=authors,
        limits=LIMITS,
        source_sha256=sources,
        measured_source_zip_sha256=rt.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        ratios=list(RATIOS),
        repeats=ENCODE_REPEATS,
        decode_repeats=DECODE_REPEATS,
        expected_cases=expected,
        holdout_manifest_sha256=rt.sha(manifest_path),
        holdout_receipt_sha256=rt.sha(receipt_path),
        preparation_review_sha256=rt.sha(review_path),
        round_plan_sha256=rt.sha(plan_path),
        premeasurement_budget_sha256=rt.sha(budget_path),
        source_exclusion_scope=manifest.get('source_exclusion_scope'),
        scope='Four unseen complete fixed-topology fields; every original vertex/frame, clock, dtype and face retained',
        temporal_control_contract='Fixed original-row groups32, span16 candidate family, quantization ratio0.5, absolute integer controls and Zstd3; allocation provenance stays outside decode metadata',
        experimental_guarantee='Hard source-dtype samplewise Euclidean epsilon. Shared additive DP is exact only on admitted group arcs; finite actual-packet entropy reranking has no entropy-global guarantee',
        method_order='Two field pairs per ceiling; pair rotations0/3 plus bound index; second field reverses first order',
        timing_contract='One public encoding plus fresh full decode/source audit; identical excluded dedicated tiny native/shared warmup charged to phase resources; isolated1warm+3timed source-free decodes; originals load only after all timers',
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
    )
    rt.dump(out / 'protocol.json', protocol)
    evidence = dict(
        evidence,
        **{
            str(out / name): rt.sha(out / name) for name in ('protocol.json', 'measured-source.zip')
        },
    )
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=rt.identity(protocol),
        rows=[],
        expected_cases=expected,
    )

    def checkpoint():
        report.update(
            finished_cases=len(report['rows']),
            failed_cases=sum(row['status'] != 'pass' for row in report['rows']),
            elapsed_seconds=time.monotonic() - began,
        )
        rt.dump(out / 'report.json', report)

    def check(reserve=120):
        if time.monotonic() - began + reserve > LIMITS['study_wall_seconds']:
            raise TimeoutError('Shared-knot study cumulative wall deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen source/input/configuration/decoder drift')
        used = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if used + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Shared-knot study disk reserve exhausted')

    def phase(index, sample, ratio, method, name, extra=None):
        check()
        entry = dict(
            phase=name, definition=methods[method], authors=authors, evidence_sha256=evidence
        )
        if extra:
            entry.update(extra)
        return rt.run_trial(
            out,
            index,
            method,
            name,
            sample,
            ratio,
            entry,
            sources,
            root=ROOT,
            worker_module='benchmarks.shared_knots_study',
            limits=LIMITS,
            contract_id=MESH_CONTRACT,
        )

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
            for index, (sample, ratio, method) in enumerate(finite):
                a = phase(2 * index, sample, ratio, method, 'encode')
                b = None
                if a['status'] == 'pass':
                    b = phase(
                        2 * index + 1,
                        sample,
                        ratio,
                        method,
                        'decode',
                        {
                            key: a[key]
                            for key in (
                                'archive_path',
                                'archive_sha256',
                                'complete_bytes',
                                'encode_decoded_sha256',
                            )
                        },
                    )
                row = merge_case(a, b)
                row['corpus'] = sample['corpus']
                report['rows'].append(row)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=expected,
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
        check(0)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--warmup-worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--holdout-receipt', type=Path)
    parser.add_argument('--preparation-review', type=Path)
    parser.add_argument('--round-plan', type=Path)
    parser.add_argument('--premeasurement-budget', type=Path)
    parser.add_argument('--methods', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.warmup_worker:
        return warmup_worker()
    if args.worker:
        return worker(args.worker)
    required = (
        'manifest',
        'holdout_receipt',
        'preparation_review',
        'round_plan',
        'premeasurement_budget',
        'methods',
    )
    if (
        any(getattr(args, key) is None for key in required)
        or not args.check_only
        and args.output_dir is None
    ):
        parser.error(
            'Need frozen unseen manifest/audit, pinned methods and a fresh output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
