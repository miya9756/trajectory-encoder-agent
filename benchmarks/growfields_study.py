"""Matched native/author timing on every observed baked GrowFields position.

Births and gaps retain their exact original mask, rows, clock and organ labels.
Native methods keep their existing 128-track mask/clock packets and add one
compressed explicit-ID/organ sidepacket. Author methods use the topology-free
observed transport. Browser delivery is a separate format/objective.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import time

from benchmarks import growfields_bake, matched_study, unified
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import POINTS_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)
EPSILON = 0.5
SOURCE_NAMES = ('X.npy', 'times.npy', 'valid.npy', 'organ_ids.npy', 'provenance.json')


def definitions():
    result = {
        label: dict(module='native-observed', profile=method, options=dict(options))
        for label, method, options in growfields_bake.PROFILES
    }
    for name in ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece'):
        old = unified.definitions()[name]
        result[name] = dict(
            module='trajectory_codec.author.reference_observed', author=name, profile=old['profile']
        )
    return result


def check_files(sample):
    if set(sample['source_files']) != set(SOURCE_NAMES):
        raise ValueError('GrowFields source inventory differs')
    for item in sample['source_files'].values():
        path = Path(item['path'])
        if (
            path.is_symlink()
            or not path.is_file()
            or not 0 < path.stat().st_size <= 64 << 20
            or path.stat().st_size != item['bytes']
            or runtime.sha(path) != item['sha256']
        ):
            raise ValueError('Original GrowFields bake or identity sidecar changed')


def load_source(sample):
    """Only used before encoding or after every source-free decode timer."""
    import numpy as np
    from trajectory_codec import api

    check_files(sample)
    a = {
        name: np.load(sample['source_files'][name]['path'], allow_pickle=False)
        for name in SOURCE_NAMES
        if name.endswith('.npy')
    }
    x, clock, valid = a['X.npy'], a['times.npy'], a['valid.npy']
    labels = a['organ_ids.npy']
    if (
        list(x.shape) != sample['shape']
        or x.dtype != np.float32
        or not x.flags.c_contiguous
        or clock.dtype != np.float64
        or valid.dtype != np.bool_
        or labels.shape != (len(x),)
        or labels.dtype.kind not in 'iu'
        or np.any(labels < 0)
        or np.any(labels > np.iinfo(np.uint32).max)
    ):
        raise ValueError('GrowFields source dtype/shape/identity differs')
    api._inputs(x, clock, valid)
    if int(valid.sum()) != sample['visible_positions']:
        raise ValueError('GrowFields observed coverage differs')
    return x, clock, valid, np.arange(len(x), dtype='<u4'), np.asarray(labels, dtype='<u4')


def prepare_sample(report, data_dir):
    """Reuse the exact saved bake inventory and absolute original error bound."""
    if (
        report.get('status') != 'complete'
        or report.get('source_code_unchanged') is not True
        or report.get('source_code_sha256') != report.get('source_code_end_sha256')
        or report.get('metrics', {}).get('epsilon') != EPSILON
        or report.get('source_dtype') != 'float32'
        or report.get('profiles')
        != [
            dict(label=label, method=method, options=options)
            for label, method, options in growfields_bake.PROFILES
        ]
        or [(c['label'], c['method'], c['options']) for c in report['candidates']]
        != list(growfields_bake.PROFILES)
        or any(
            c.get('passed') is not True
            or c.get('full_coverage') is not True
            or c.get('visible_positions') != report['visible_positions']
            for c in report['candidates']
        )
    ):
        raise ValueError('Need the complete original eight-profile GrowFields bake study')
    files = {
        name: dict(report['source_files'][name], path=str((data_dir / name).resolve(strict=True)))
        for name in SOURCE_NAMES
    }
    sample = dict(
        id='growfields-local-bake',
        split='evaluation',
        shape=report['data_shape'],
        source_files=files,
        visible_positions=report['visible_positions'],
        total_positions=report['total_positions'],
        raw_geometry_bytes=report['raw']['total_bytes'],
        raw_visible_bytes=report['raw']['visible_only_packed_total_bytes'],
    )
    x, _, valid, _, _ = load_source(sample)
    import numpy as np

    first = x[:, 0][valid[:, 0]].astype(np.float64)
    if not len(first):
        raise ValueError('GrowFields first frame has no observed geometry')
    d0 = float(np.linalg.norm(first.max(axis=0) - first.min(axis=0)))
    if not math.isfinite(d0) or d0 <= 0 or (EPSILON / d0) * d0 != EPSILON:
        raise ValueError('Cannot carry the exact absolute tolerance through the common supervisor')
    sample['initial_bbox_diagonal'] = d0
    sample['absolute_epsilon'] = EPSILON
    groups = {}
    runs = 0
    for mask in valid:
        edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            key = int(start), int(stop)
            groups[key] = groups.get(key, 0) + 1
            runs += 1
    context = [
        dict(start=start, stop=stop, tracks=count)
        for (start, stop), count in sorted(groups.items())
    ]
    if sum((g['stop'] - g['start']) * g['tracks'] for g in context) != sample['visible_positions']:
        raise ValueError('GrowFields visibility interval accounting differs')
    sample['visibility_context'] = dict(
        contiguous_runs=runs, interval_groups=len(context), groups=context
    )
    return sample


def audit_record(x, clock, valid, ids, labels, record, epsilon):
    import numpy as np
    from trajectory_codec import api

    if (
        record.positions.shape != x.shape
        or record.positions.dtype != x.dtype
        or record.times.dtype != clock.dtype
        or not np.array_equal(record.times, clock)
        or record.valid.dtype != valid.dtype
        or not np.array_equal(record.valid, valid)
        or record.track_ids.dtype != ids.dtype
        or not np.array_equal(record.track_ids, ids)
        or record.organ_labels.dtype != labels.dtype
        or not np.array_equal(record.organ_labels, labels)
        or not np.isnan(record.positions[~valid]).all()
    ):
        raise ValueError(
            'Decoded observed positions changed dtype, IDs, clock, visibility or organ labels'
        )
    quality = api.audit(x, record.positions, valid, epsilon)
    if not quality['passed']:
        raise ValueError('Decoded observed source error exceeds the original absolute tolerance')
    return dict(
        quality,
        audit_passed=True,
        full_coverage=True,
        exact_original_timestamps=True,
        exact_original_identities=True,
        exact_original_visibility=True,
        exact_original_organ_labels=True,
        source_dtype=str(x.dtype),
        hidden_samples_are_nan=True,
    )


def decoded_digest(record):
    import numpy as np

    digest = hashlib.sha256()
    for name in ('positions', 'times', 'valid', 'track_ids', 'organ_labels'):
        value = getattr(record, name)
        if not isinstance(value, np.ndarray):
            raise ValueError('Observed decoder returned non-array identity')
        digest.update(
            json.dumps([name, list(value.shape), value.dtype.str], separators=(',', ':')).encode()
        )
        for first in range(0, len(value), 128):
            digest.update(np.ascontiguousarray(value[first : first + 128]).tobytes())
    return digest.hexdigest()


def decode_native(blob, *, max_work_bytes=256 << 20):
    """Compatibility entry point; shared product framing owns native decoding."""
    from trajectory_codec.observed_archive import decode_archive

    return decode_archive(blob, max_work_bytes=max_work_bytes)


def encode_native(definition, x, clock, valid, ids, labels, epsilon):
    """Keep the original unwrapped 128-track transport and strict controls."""
    from trajectory_codec.observed_archive import encode_candidate

    return encode_candidate(
        x,
        clock,
        valid,
        epsilon,
        method=definition['profile'],
        options=definition['options'],
        track_ids=ids,
        organ_labels=labels,
        batch_tracks=128,
        max_work_bytes=LIMITS['max_work_bytes'],
    )


def encode_call(definition, authors, source, epsilon):
    x, clock, valid, ids, labels = source
    if definition['module'] == 'native-observed':
        return encode_native(definition, x, clock, valid, ids, labels, epsilon)
    module = importlib.import_module(definition['module'])
    author = authors[definition['author']]
    return module.encode_candidate(
        x,
        clock,
        valid,
        epsilon,
        method=definition['author'],
        binary=author['binary'],
        profile=definition['profile'],
        track_ids=ids,
        organ_labels=labels,
        max_work_bytes=LIMITS['max_work_bytes'],
        wall_seconds=86,
    )


def decode_call(definition, authors, blob):
    if definition['module'] == 'native-observed':
        return decode_native(blob, max_work_bytes=LIMITS['max_work_bytes'])
    module = importlib.import_module(definition['module'])
    return module.decode_archive(
        blob,
        binary=authors[definition['author']]['binary'],
        max_work_bytes=LIMITS['max_work_bytes'],
        wall_seconds=86,
    )


def worker(request_path):
    runtime.install_limits(True, limits=LIMITS)
    if request_path.stat().st_size > 1 << 20:
        raise MemoryError('GrowFields worker request exceeds bounded metadata')
    q = matched_study.read(request_path)
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    phase = 'preflight'
    result = {}
    try:
        if (
            q['definition'] != definitions().get(q['method'])
            or q['epsilon'] != EPSILON
            or q['sample'].get('absolute_epsilon') != EPSILON
            or q['epsilon_ratio'] * q['sample']['initial_bbox_diagonal'] != EPSILON
        ):
            raise ValueError('GrowFields request changed profile or original absolute tolerance')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Frozen source/configuration/decoder changed')
        setup = time.perf_counter()
        if q['definition']['module'] == 'native-observed':
            importlib.import_module('trajectory_codec.api')
        else:
            importlib.import_module(q['definition']['module'])
        setup_seconds = time.perf_counter() - setup
        decode = lambda blob: decode_call(q['definition'], q['authors'], blob)
        if q['phase'] == 'encode':
            phase = 'common-warmup'
            warm = time.perf_counter()
            warmup = unified.common_warmup(folder / 'warmup-process.log')
            warm_seconds = time.perf_counter() - warm
            phase = 'source-preflight'
            source = load_source(q['sample'])
            audit = lambda record: audit_record(*source, record, EPSILON)
            reps = []
            target = folder / 'archive.bin'
            first_metrics = None
            for repeat in range(unified.REPEATS):
                phase = f'verified-encode-{repeat}'
                gc.collect()
                blob, metrics, quality, seconds = unified.verified_encode(
                    lambda: encode_call(q['definition'], q['authors'], source, EPSILON),
                    decode,
                    audit,
                )
                digest = hashlib.sha256(blob).hexdigest()
                reps.append(
                    dict(
                        verified_encode_seconds=seconds,
                        complete_bytes=len(blob),
                        archive_sha256=digest,
                        audit=quality,
                        selected_label=metrics.get('selected_label'),
                        candidate_attempts=len(metrics.get('candidates', [])),
                    )
                )
                if repeat == 0:
                    target.write_bytes(blob)
                    first_metrics = metrics
                del blob
                result = dict(
                    encode_repetitions=list(reps),
                    setup_seconds=setup_seconds,
                    warmup_seconds=warm_seconds,
                    warmup_report=warmup,
                )
                runtime.dump(folder / 'progress.json', result)
            check_files(q['sample'])
            result.update(
                status='pass',
                complete_bytes=target.stat().st_size,
                archive_path=str(target),
                archive_sha256=runtime.sha(target),
                metrics=first_metrics,
                independent_audit=reps[0]['audit'],
                encode_seconds=unified.summary([r['verified_encode_seconds'] for r in reps]),
                stable_packet_hashes=len({r['archive_sha256'] for r in reps}) == 1,
                stable_complete_bytes=len({r['complete_bytes'] for r in reps}) == 1,
            )
        elif q['phase'] == 'decode':
            phase = 'archive-preflight'
            path = Path(q['archive_path'])
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size > 64 << 20
                or runtime.sha(path) != q['archive_sha256']
            ):
                raise ValueError('Stored complete GrowFields archive changed')
            blob = path.read_bytes()
            phase = 'source-free-decode'
            restored, reps, warmup = unified.timed_decodes(blob, decode, fingerprint=decoded_digest)
            phase = 'post-timing-source-audit'
            source = load_source(q['sample'])
            quality = audit_record(*source, restored, EPSILON)
            result = dict(
                status='pass',
                complete_bytes=len(blob),
                archive_sha256=q['archive_sha256'],
                independent_audit=quality,
                decode_repetitions=reps,
                decode_seconds=unified.summary([r['decode_seconds'] for r in reps]),
                setup_seconds=setup_seconds,
                warmup_seconds=warmup['seconds'],
                warmup_decoded_sha256=warmup['decoded_sha256'],
                source_loaded_after_all_decode_timers=True,
            )
        else:
            raise ValueError('Unknown GrowFields timing phase')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Frozen source/configuration/decoder changed during measurement')
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            partial_result=result,
        )
    result.update(elapsed_seconds=time.monotonic() - started, phase=phase)
    runtime.dump(
        folder / 'result.json',
        runtime.record_worker_result(result, contract_id=POINTS_CONTRACT, phase=phase),
    )
    return 0 if result['status'] == 'pass' else 2


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    reference_path = args.reference_report.resolve(strict=True)
    methods_path = args.methods.resolve(strict=True)
    previous = matched_study.read(reference_path)
    sample = prepare_sample(previous, args.data_dir.resolve(strict=True))
    methods = definitions()
    authors, evidence = unified.validate_authors(matched_study.read(methods_path), methods)
    evidence.update({str(path): runtime.sha(path) for path in (reference_path, methods_path)})
    evidence.update({item['path']: item['sha256'] for item in sample['source_files'].values()})
    ratio = EPSILON / sample['initial_bbox_diagonal']
    protocol = dict(
        samples=[sample],
        methods=methods,
        authors=authors,
        corpus='growfields',
        absolute_epsilon=EPSILON,
        ratios=[ratio],
        diagnostic_subset=False,
        normalization='Original absolute epsilon=0.5 source units (~mm); epsilon_ratio is 0.5/observed-first-frame-D0 solely for the existing supervisor and does not change the error ceiling',
        observation_contract='Every original observed float32 baked XYZ, explicit uint32 row IDs, exact original float64 clock, boolean visibility/births/gaps and uint32 organ labels; hidden positions NaN; no dropped tracks/samples',
        byte_scope='Complete native/observed-author archive including exact identities, masks, clock, organ labels, routes, streams and framing; installed decoder software excluded and fingerprinted; browser delivery separate',
        timing_contract=dict(
            encode='Externally timed whole public candidate encoder plus common fresh complete decode and source-dtype original-observed-position audit; includes internal acceptance and every subprocess; source loading/hash checks and common tiny warmup excluded',
            decode='Separate source-free worker; archive resident; one untimed full decode then three timed complete decodes; original arrays first loaded after all decode timers; audit excluded',
            internal_phase_times='Diagnostics only',
            pooling='Per-case median of three repetitions; descriptive ranges are not confidence intervals',
            startup='Imports, dedicated-child common warmup, worker CPU/wall reported separately; JIT cache shared on disk',
            input='Source arrays loaded into memory outside encode timing, never memory mapped',
        ),
        scope='One previously used local official-model GrowFields bake; all eight original native profiles plus five pinned author cores, no retuning or paper-checkpoint claim',
        method_order='Original eight-profile order followed by MDZ/HRTC/PFPL/SPERR/MixPiece; one field cannot counterbalance method position; warmup and repeated timing boundaries are uniform',
        native_transport='Existing 128-track packets own masks and clock; one compressed explicit row-ID and organ-label sidepacket; uncompressed outer framing. No duplicate global clock/mask added.',
        reference_timing_used=False,
        reference_report_sha256=runtime.sha(reference_path),
        coordinate_unit=previous['coordinate_unit'],
        time_unit=previous['time_unit'],
        raw=previous['raw'],
        visible_positions=previous['visible_positions'],
        total_positions=previous['total_positions'],
        data_shape=previous['data_shape'],
        visibility_context=sample['visibility_context'],
        browser_objective='Separate existing browser demo; these native timings and bytes do not refresh browser delivery',
    )
    return matched_study.run_cases(
        args.output_dir,
        protocol,
        [(sample, ratio, method) for method in methods],
        worker_module='benchmarks.growfields_study',
        evidence=evidence,
        started=started,
        contract_id=POINTS_CONTRACT,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('worker', 'reference-report', 'methods', 'data-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, name) is None
        for name in ('reference_report', 'methods', 'data_dir', 'output_dir')
    ):
        parser.error(
            'Provide original report, pinned methods, data directory and a new output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
