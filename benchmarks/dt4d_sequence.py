"""Matched whole-file versus 64-frame indexed-container DT4D experiment.

Both alternatives use the real ``compress_file`` wrapper, so file hashing,
window I/O, final publication, full index/clock/topology and mandatory audits are
charged. These encoding times have a different boundary from the unified
in-memory API study. Decoder and frame-seek timers load no original arrays.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from benchmarks import dt4d_data, dt4d_study, unified
from trajectory_common import experiment_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS)
MAX_ARCHIVE_BYTES = 64 << 20


def definitions():
    common = dict(module='trajectory_agent.mesh_sequence', codec='mdz-selector')
    return {
        'sequence-whole': dict(common, block_frames='complete-source-T'),
        'sequence-b64': dict(common, block_frames=64),
    }


def query_frames(frames):
    if type(frames) is not int or not 60 <= frames <= 240:
        raise ValueError('Frame-query recipe requires the frozen full-source clock')
    return [0, frames // 4, frames // 2, (3 * frames) // 4, frames - 1]


check_primary = dt4d_study.check_primary


def full_decode(path, sample, binary):
    """Reconstruct the complete field with retained output charged to workspace."""
    import numpy as np
    from trajectory_agent.mesh_sequence import decode_mesh_block
    from trajectory_codec.mesh.mesh_sequence import MeshSequenceReader

    shape = tuple(sample['shape'])
    retained = shape[0] * shape[1] * shape[2] * 4 + shape[1] * 8 + sample['faces'] * 12
    remaining = LIMITS['max_work_bytes'] - retained
    if remaining < 1 << 20:
        raise MemoryError('Full reconstruction exceeds the shared output/work budget')
    positions = np.empty(shape, dtype=np.float32)

    def decode(packet, **options):
        return decode_mesh_block(packet, binary=binary, **options)

    with MeshSequenceReader(
        path, max_work_bytes=remaining, max_total_bytes=MAX_ARCHIVE_BYTES, wall_seconds=86
    ) as reader:
        if reader.metadata['shape'] != list(shape) or reader.metadata['dtype'] != '<f4':
            raise ValueError('Sequence changed the complete source shape/dtype')
        clock = reader.times.copy()
        faces = reader.triangles.copy()
        for block in range(reader.block_count):
            info = reader.block_info(block)
            record = reader.decode_block(block, decode)
            positions[:, info.start : info.stop] = record.positions
            del record
    return SimpleNamespace(positions=positions, times=clock, triangles=faces)


def frame_decode(path, index, binary, *, retained_bytes=0):
    from trajectory_agent.mesh_sequence import decode_mesh_block
    from trajectory_codec.mesh.mesh_sequence import MeshSequenceReader

    def decode(packet, **options):
        return decode_mesh_block(packet, binary=binary, **options)

    with MeshSequenceReader(
        path,
        max_work_bytes=LIMITS['max_work_bytes'] - retained_bytes,
        max_total_bytes=MAX_ARCHIVE_BYTES,
        wall_seconds=86,
    ) as reader:
        return reader.frame(index, decode)


def frame_digest(value):
    import numpy as np

    if (
        value.dtype != np.float32
        or value.ndim != 2
        or value.shape[1] != 3
        or not np.all(np.isfinite(value))
    ):
        raise ValueError('Frame decoder changed source dtype/coverage')
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def source_arrays(sample):
    import numpy as np

    dt4d_data.validate_prepared_sample(sample)
    return tuple(
        np.load(sample[key], allow_pickle=False)
        for key in ('positions_path', 'times_path', 'triangles_path')
    )


def worker(request_path):
    runtime.install_limits(True, limits=LIMITS)
    if request_path.stat().st_size > 1 << 20:
        raise MemoryError('Sequence worker request exceeds metadata cap')
    q = json.loads(request_path.read_text())
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    phase = 'preflight'
    result = {}
    try:
        if (
            q.get('definition') != definitions().get(q.get('method'))
            or q.get('epsilon_ratio') not in unified.RATIOS
            or q.get('epsilon') != q['sample']['initial_bbox_diagonal'] * q['epsilon_ratio']
        ):
            raise ValueError('Sequence request changed the frozen method or whole-source epsilon')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Frozen sequence numerical source/configuration changed')
        setup = time.perf_counter()
        from trajectory_agent.mesh_sequence import compress_file
        from benchmarks.component_study import audit_record
        import numpy as np

        setup_seconds = time.perf_counter() - setup
        binary = q['authors']['mdz']['binary']
        sample = q['sample']
        if q['phase'] == 'encode':
            phase = 'common-warmup'
            warmup_report = unified.common_warmup(folder / 'warmup-process.log')
            phase = 'source-preflight'
            x, clock, faces = source_arrays(sample)
            frames = sample['shape'][1]
            block_frames = frames if q['definition']['block_frames'] == 'complete-source-T' else 64
            reps = []
            first_metrics = None
            target = folder / 'archive.bin'
            for repeat in range(unified.REPEATS):
                path = target if repeat == 0 else folder / f'repeat-{repeat}.mseq'
                gc.collect()
                phase = f'verified-file-encode-{repeat}'
                tick = time.perf_counter()
                metrics = compress_file(
                    sample['positions_path'],
                    path,
                    triangles=sample['triangles_path'],
                    times=sample['times_path'],
                    epsilon=q['epsilon'],
                    codec='mdz-selector',
                    binary=binary,
                    block_frames=block_frames,
                    max_work_bytes=LIMITS['max_work_bytes'],
                    max_total_bytes=MAX_ARCHIVE_BYTES,
                    wall_seconds=86,
                )
                restored = full_decode(path, sample, binary)
                quality = audit_record(x, clock, restored, q['epsilon'], faces=faces)
                seconds = time.perf_counter() - tick
                size = path.stat().st_size
                digest = runtime.sha(path)
                reps.append(
                    dict(
                        verified_encode_seconds=seconds,
                        complete_bytes=size,
                        archive_sha256=digest,
                        audit=quality,
                        outer_candidate_rows=metrics['selection']['outer_candidate_rows'],
                    )
                )
                if repeat == 0:
                    first_metrics = metrics
                else:
                    path.unlink()
                del restored
                runtime.dump(folder / 'progress.json', dict(encode_repetitions=reps))
            dt4d_data.validate_prepared_sample(sample)
            result = dict(
                status='pass',
                complete_bytes=target.stat().st_size,
                archive_path=str(target),
                archive_sha256=runtime.sha(target),
                metrics=first_metrics,
                independent_audit=reps[0]['audit'],
                encode_repetitions=reps,
                encode_seconds=unified.summary([r['verified_encode_seconds'] for r in reps]),
                stable_packet_hashes=len({r['archive_sha256'] for r in reps}) == 1,
                stable_complete_bytes=len({r['complete_bytes'] for r in reps}) == 1,
                setup_seconds=setup_seconds,
                warmup_seconds=warmup_report['seconds'],
                warmup_report=warmup_report,
            )
        elif q['phase'] == 'decode':
            phase = 'archive-preflight'
            path = Path(q['archive_path'])
            if (
                not path.is_file()
                or path.stat().st_size > MAX_ARCHIVE_BYTES
                or runtime.sha(path) != q['archive_sha256']
            ):
                raise ValueError('Complete stored sequence archive changed')
            # The closure receives only file path, shape metadata and decoder.
            # No original position/clock/topology NPY is opened before timers.
            phase = 'source-free-decode'
            restored, reps, warm = unified.timed_decodes(
                path, lambda p: full_decode(p, sample, binary)
            )
            expected_frames = {
                index: frame_digest(restored.positions[:, index])
                for index in query_frames(sample['shape'][1])
            }
            del restored
            seeks = []
            for index in query_frames(sample['shape'][1]):
                expected = expected_frames[index]
                warm_tick = time.perf_counter()
                value = frame_decode(path, index, binary)
                warm_seconds = time.perf_counter() - warm_tick
                if frame_digest(value) != expected:
                    raise ValueError('Indexed frame differs from complete reconstruction')
                del value
                observations = []
                for _ in range(unified.REPEATS):
                    gc.collect()
                    tick = time.perf_counter()
                    value = frame_decode(path, index, binary)
                    seconds = time.perf_counter() - tick
                    digest = frame_digest(value)
                    if digest != expected:
                        raise ValueError(
                            'Repeated indexed frame changed from complete reconstruction'
                        )
                    observations.append(dict(frame_seconds=seconds, frame_sha256=digest))
                    del value
                seeks.append(
                    dict(
                        frame=index,
                        untimed_warmup_seconds=warm_seconds,
                        repetitions=observations,
                        expected_full_decode_frame_sha256=expected,
                    )
                )
            phase = 'post-seek-untimed-audit-decode'
            tick = time.perf_counter()
            restored = full_decode(path, sample, binary)
            audit_decode_seconds = time.perf_counter() - tick
            audit_decode_digest = unified.decoded_digest(restored)
            if audit_decode_digest != warm['decoded_sha256']:
                raise ValueError('Post-seek audit decode changed from timed full reconstructions')
            phase = 'post-timing-source-audit'
            x, clock, faces = source_arrays(sample)
            quality = audit_record(x, clock, restored, q['epsilon'], faces=faces)
            result = dict(
                status='pass',
                complete_bytes=path.stat().st_size,
                archive_sha256=q['archive_sha256'],
                independent_audit=quality,
                decode_repetitions=reps,
                decode_seconds=unified.summary([r['decode_seconds'] for r in reps]),
                setup_seconds=setup_seconds,
                warmup_seconds=warm['seconds'],
                warmup_decoded_sha256=warm['decoded_sha256'],
                source_loaded_after_all_decode_timers=True,
                frame_queries=seeks,
                extra_audit_decode=dict(
                    seconds=audit_decode_seconds,
                    decoded_sha256=audit_decode_digest,
                    scope='One untimed full reconstruction after all frame queries; original arrays load afterward; charged to whole worker phase only',
                ),
                frame_timing_scope='Fresh reader/index plus one original indexed frame; no full reconstruction retained during seeking; warm complete decode and per-query untimed warmup; no original arrays loaded until all timers finish',
            )
        else:
            raise ValueError('Unknown sequence timing phase')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Frozen sequence source/configuration changed during measurement')
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            partial_result=result,
        )
    result.update(elapsed_seconds=time.monotonic() - started, phase=phase)
    runtime.dump(folder / 'result.json', runtime.record_worker_result(result, phase=phase))
    return 0 if result['status'] == 'pass' else 2


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Sequence experiment requires a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_manifest.resolve(strict=True)
    manifest = dt4d_data.read_json(manifest_path)
    plan_path = Path(manifest['frozen_plan_path']).resolve(strict=True)
    plan = dt4d_data.validate_plan(plan_path, manifest['frozen_plan_sha256'])
    dt4d_study.frozen_methods(plan)
    methods_path = args.methods.resolve(strict=True)
    if runtime.sha(methods_path) != plan['author_config']['sha256']:
        raise ValueError('Sequence experiment changed the predeclared author configuration')
    authors, evidence = unified.validate_authors(
        dt4d_data.read_json(methods_path), {'selector-four': plan['methods']['selector-four']}
    )
    samples = dt4d_data.prepare_samples(manifest)
    methods = definitions()
    sources = unified.source_hashes()
    evidence.update(
        {str(path): runtime.sha(path) for path in (manifest_path, plan_path, methods_path)}
    )
    primary_sha = None
    if args.primary_study is not None:
        path = args.primary_study.resolve(strict=True) / 'report.json'
        primary = dt4d_study.read_report(path)
        check_primary(
            primary, plan, samples, runtime.sha(manifest_path), sources, unified.hardware(), authors
        )
        primary_sha = runtime.sha(path)
        evidence[str(path)] = primary_sha
    finite = [(s, r, m) for s in samples for r in unified.RATIOS for m in methods]
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= len(finite):
            raise ValueError('Sequence diagnostic case limit outside finite plan')
        finite = finite[: args.case_limit]
    # Alternate which block policy runs first at each clip/bound.
    ordered = []
    for index in range(0, len(finite), 2):
        block = finite[index : index + 2]
        ordered.extend(block if (index // 2) % 2 == 0 else block[::-1])
    finite = ordered
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        samples=samples,
        methods=methods,
        authors=authors,
        limits=LIMITS,
        repeats=unified.REPEATS,
        ratios=list(unified.RATIOS),
        source_sha256=sources,
        data_manifest_sha256=runtime.sha(manifest_path),
        methods_config_sha256=runtime.sha(methods_path),
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        primary_report_sha256=primary_sha,
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
        diagnostic_subset=args.case_limit is not None or args.primary_study is None,
        normalization='epsilon=ratio*complete original first-frame D0, fixed for every block; no per-block normalization',
        observation_contract='All original float32 XYZ/vertex IDs, exact float64 frame-index clock and original fixed topology',
        byte_scope='Entire real indexed-container file, including every outer/index/global clock/topology/header/hash and nested codec payload',
        timing_contract=dict(
            encode='Real compress_file return including source hashes, window I/O, staged publication and internal full-source audits, followed by common fresh complete file decode/original-source audit; differs from unified in-memory API boundary',
            decode='Separate worker; fresh reader/index plus complete file reconstruction; one untimed complete decode then3timed complete decodes; source arrays loaded after full and indexed-frame timers',
            frame='Fresh reader/index plus one original indexed frame; no full field retained; five fixed quartile/end queries with one untimed per-query warmup then3timed repetitions; complete decoded frame hashes verify every result',
            post_seek_audit_decode='One extra untimed full decode after all seeks, digest-checked against the original source-free full reconstructions, then original arrays load for audit; included in whole worker resource costs only',
            pooling='Sum of per-case medians; local observed min/max envelopes, not confidence intervals',
        ),
        frame_queries={s['id']: query_frames(s['shape'][1]) for s in samples},
        max_archive_bytes=MAX_ARCHIVE_BYTES,
        scope='18 frozen clip/bound pairs, two real container block policies=36complete cases; no profile/coverage changes; no expected byte or decoded equality between different fits',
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
            failed_cases=sum(r['status'] != 'pass' for r in report['rows']),
        )
        runtime.dump(out / 'report.json', report)

    def phase_run(index, method, sample, ratio, phase, extra=None):
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Sequence experiment cumulative deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Frozen sequence source/evidence changed')
        if (
            dt4d_data.disk_bytes(out) + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Sequence experiment disk reserve exhausted')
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
            worker_module='benchmarks.dt4d_sequence',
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
                    raise TimeoutError('Sequence experiment heavy-job lock deadline')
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
                if decoding is not None and decoding.get('status') == 'pass':
                    row['frame_queries'] = decoding['frame_queries']
                    row['extra_audit_decode'] = decoding['extra_audit_decode']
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
            raise ValueError('Final frozen sequence source/evidence changed')
        report.update(
            status='complete',
            all_cases_passed=all(r['status'] == 'pass' for r in report['rows']),
            source_unchanged=True,
            evidence_unchanged=True,
        )
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report['status'] == 'complete' and report.get('all_cases_passed') else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('worker', 'data-manifest', 'methods', 'primary-study', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--case-limit', type=int)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if any(getattr(args, n) is None for n in ('data_manifest', 'methods', 'output_dir')):
        parser.error('Need prepared data, pinned methods and new output paths')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
