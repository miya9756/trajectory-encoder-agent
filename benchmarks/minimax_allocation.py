"""Bounded LS versus coordinate-minimax proposal study on original windows.

Allocation, quantization and the packet grammar stay fixed. The two LP arms
enlarge the admitted-arc catalogue under identical effort caps. A complete-byte
incumbent keeps an LP proposal from increasing the accepted packet size; the
raw proposal, attempted work and any truncation remain separate evidence.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from benchmarks import knot_allocation as native
from benchmarks import round2_knots as old
from benchmarks import unified
from trajectory_common import experiment_runtime as rt
from trajectory_common.contracts import KNOT_PILOT_CONTRACT, attach_trial_result

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ('ls-dp', 'scan-lp', 'incumbent-lp')
RATIOS = (0.0001, 0.0005, 0.001)
DECODE_REPEATS = 3
LP_OPTIONS = dict(
    lp_candidate_budget=256, lp_solver_call_budget=768, lp_time_limit=0.1, lp_wall_time=10.0
)
TEMPORAL_OPTIONS = dict(
    max_span=64,
    max_run_samples=64,
    threads=1,
    chunk_tracks=8,
    quantization_ratio=0.5,
    max_candidate_evaluations=16128,
    max_sample_evaluations=365568,
)
LIMITS = dict(
    rt.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    max_work_bytes=64 << 20,
    study_wall_seconds=900,
    study_disk_cap_bytes=1 << 30,
    trial_disk_reserve_bytes=96 << 20,
    trial_wall_seconds=60,
    trial_cpu_upper_bound_seconds=60,
    concurrent_effective_address_space_bytes=(384 + 768) << 20,
)
DECODE_WALL_SECONDS = 30


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 32 << 20:
        raise ValueError('Need bounded regular experiment metadata')
    return json.loads(path.read_text())


def source_hashes():
    return unified.source_hashes()


def prepare_samples(recipe):
    result = []
    evidence = {}
    for item in old.validate_recipe(recipe):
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


def _frame(arrays, metadata, clock, ids):
    from trajectory_codec import container

    framed = dict(arrays, times=clock, track_ids=ids)
    blob = container.pack(framed, metadata, compression='zstd', level=3)
    if not 0 < len(blob) <= native.MAX_PACKET_BYTES:
        raise MemoryError('Minimax pilot packet exceeds byte cap')
    return blob


def _packet_metrics(blob, arrays, restored, quality, tracks):
    import numpy as np
    from trajectory_codec import container

    segments = len(arrays['ends'])
    controls = len(arrays['controls'])
    width = arrays['controls'].dtype.itemsize
    info = container.packet_info(blob)
    return dict(
        complete_bytes=len(blob),
        archive_sha256=hashlib.sha256(blob).hexdigest(),
        decoded_sha256=fingerprint(restored),
        preentropy_bytes=info['uncompressed_payload_bytes'],
        additive_arc_bytes=int(5 * segments + (controls - tracks) * 3 * width),
        temporal_payload_bytes=int(sum(a.nbytes for a in arrays.values())),
        segments=int(segments),
        stored_control_vectors=int(controls),
        parameter_scalars=int(controls * 3),
        integer_width=int(width),
        degree_histogram={str(d): int(np.count_nonzero(arrays['degrees'] == d)) for d in range(4)},
        header_bytes=info['header_bytes'],
        compressed_payload_bytes=info['payload_bytes'],
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        audit_passed=True,
        full_coverage=True,
    )


def encode_candidate(
    X, times, original_track_ids, epsilon, *, profile, max_work_bytes=64 << 20, wall_seconds=40
):
    """Return accepted bytes, diagnostics and bounded packet witnesses.

    Each call fits its own LS incumbent once. LP uses that exact core witness,
    not a separately recomputed baseline. Both raw and incumbent packets receive
    fresh decoded-source audits; ties retain the exact LS packet. Disk I/O is
    outside this measured public boundary and all witness bytes are bounded.
    """
    import numpy as np
    from trajectory_codec.native import temporal

    budget = native._Budget(wall_seconds)
    clock, ids = native._inputs(X, times, original_track_ids, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError('Unknown fixed minimax allocation policy')
    epsilon = float(epsilon)
    setup = native._quantization(X, epsilon)
    temporal._threads(1)
    options = dict(TEMPORAL_OPTIONS, max_work_bytes=max_work_bytes)
    if profile == 'ls-dp':
        baseline, details = temporal.encode(
            X, clock, np.ones(X.shape[:2], bool), epsilon, method='dp-mixed', **options
        )
        proposed = baseline
    else:
        from trajectory_codec.native import temporal_lp

        proposed, details, baseline = temporal_lp.encode_with_baseline(
            X,
            clock,
            np.ones(X.shape[:2], bool),
            epsilon,
            lp_strategy='scan' if profile == 'scan-lp' else 'incumbent',
            **LP_OPTIONS,
            **options,
        )
    if (
        details.get('format') != 'polynomial-runs'
        or details.get('q') != setup[3]
        or details.get('origin') != setup[2].tolist()
        or baseline['controls'].dtype != setup[5]
        or proposed['controls'].dtype != setup[5]
        or set(proposed) != set(native.PAYLOAD_NAMES)
        or set(baseline) != set(native.PAYLOAD_NAMES)
    ):
        raise ValueError('Fitting left the fixed quantized pilot grammar')
    budget.check()
    metadata = native._metadata(X.shape, setup[2], setup[3], 'dp-mixed')
    baseline_blob = _frame(baseline, metadata, clock, ids)
    baseline_restored = native.decode_archive(baseline_blob, max_work_bytes=max_work_bytes)
    baseline_audit = old.replay_audit(X, clock, ids, baseline_restored, epsilon)
    baseline_metrics = _packet_metrics(
        baseline_blob, baseline, baseline_restored, baseline_audit, len(X)
    )
    if proposed is baseline:
        proposal_blob = baseline_blob
        proposal_metrics = dict(baseline_metrics)
        proposal_audit = baseline_audit
    else:
        proposal_blob = _frame(proposed, metadata, clock, ids)
        proposal_restored = native.decode_archive(proposal_blob, max_work_bytes=max_work_bytes)
        proposal_audit = old.replay_audit(X, clock, ids, proposal_restored, epsilon)
        proposal_metrics = _packet_metrics(
            proposal_blob, proposed, proposal_restored, proposal_audit, len(X)
        )
    if proposal_metrics['additive_arc_bytes'] > baseline_metrics['additive_arc_bytes']:
        raise ValueError('LP union lost the additive LS incumbent')
    improve = len(proposal_blob) < len(baseline_blob)
    blob = proposal_blob if improve else baseline_blob
    metrics = dict(proposal_metrics if improve else baseline_metrics)
    metrics.update(
        method='same-grammar bounded coefficient-proposal comparison',
        profile=profile,
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        raw_coordinate_bytes=int(X.nbytes),
        exact_identity_bytes=int(clock.nbytes + ids.nbytes),
        visible_samples=int(X.shape[0] * X.shape[1]),
        epsilon=epsilon,
        raw_fallback=False,
        baseline=baseline_metrics,
        raw_proposal=proposal_metrics,
        selected='proposal' if improve else 'ls-incumbent',
        raw_proposal_audit=proposal_audit,
        baseline_audit=baseline_audit,
        lp=details.get('lp'),
        options=dict(
            temporal=TEMPORAL_OPTIONS,
            lp=dict(LP_OPTIONS, strategy='scan' if profile == 'scan-lp' else 'incumbent')
            if profile != 'ls-dp'
            else None,
            compression='zstd',
            level=3,
            decoder_metadata='identical dp-mixed profile for every arm',
        ),
        count_scope='All polynomial control vectors, including initial endpoints and interior handles',
        optimality_scope='Exact additive path over admitted LS/LP union; no complete coefficient or entropy-global claim',
    )
    budget.check()
    metrics.update(
        elapsed_seconds=time.monotonic() - budget.started,
        cpu_seconds=time.process_time() - budget.start_cpu,
    )
    return blob, metrics, dict(baseline=baseline_blob, raw_proposal=proposal_blob)


def warm_native():
    """Identical tiny LS/JIT warmup; lazy SciPy import stays in LP timing."""
    import numpy as np

    clock = np.arange(5, dtype=np.float64)
    x = np.zeros((1, 5, 3), np.float32)
    x[0, :, 0] = [0.0, 0.25, 0.5, 0.75, 1.0]
    start = time.perf_counter()
    native.encode_candidate(
        x,
        clock,
        np.array([0], np.uint32),
        0.01,
        profile='dp-mixed',
        max_work_bytes=LIMITS['max_work_bytes'],
        wall_seconds=45,
    )
    return time.perf_counter() - start


def encode_worker(q, folder):
    x, clock, ids = load_source(q['sample'])
    warmup = warm_native()
    started = time.perf_counter()
    remaining = 56 - (time.monotonic() - q['worker_started'])
    if remaining <= 0:
        raise TimeoutError('No policy budget remains after source checks and common warmup')
    try:
        blob, metrics, witnesses = encode_candidate(
            x,
            clock,
            ids,
            q['epsilon'],
            profile=q['profile'],
            max_work_bytes=LIMITS['max_work_bytes'],
            wall_seconds=min(40.0, remaining),
        )
    except Exception as error:
        error.minimax_attempt = dict(
            profile=q['profile'],
            warmup_seconds=warmup,
            attempted_encode_seconds=time.perf_counter() - started,
        )
        raise
    restored = native.decode_archive(blob, max_work_bytes=LIMITS['max_work_bytes'])
    quality = old.replay_audit(x, clock, ids, restored, q['epsilon'])
    seconds = time.perf_counter() - started
    target = folder / 'accepted.trc'
    target.write_bytes(blob)
    saved = {}
    for name, packet in witnesses.items():
        path = folder / (name + '.trc')
        path.write_bytes(packet)
        saved[name] = dict(
            archive_path=str(path),
            complete_bytes=len(packet),
            archive_sha256=hashlib.sha256(packet).hexdigest(),
        )
    row = dict(
        status='pass',
        profile=q['profile'],
        complete_bytes=len(blob),
        archive_path=str(target),
        archive_sha256=hashlib.sha256(blob).hexdigest(),
        encode_decoded_sha256=fingerprint(restored),
        metrics=metrics,
        witnesses=saved,
        independent_audit=quality,
        verified_encode_seconds=seconds,
        warmup_seconds=warmup,
        source_load_and_hash_seconds_excluded=True,
    )
    return attach_trial_result(
        row, contract_id=KNOT_PILOT_CONTRACT, origin='policy-worker', phase='verified-encode'
    )


def decode_worker(q, folder):
    entries = q['accepted']
    blobs = []
    for entry in entries:
        path = Path(entry['archive_path'])
        if (
            entry['profile'] not in PROFILES
            or path.is_symlink()
            or not path.is_file()
            or not 0 < path.stat().st_size <= native.MAX_PACKET_BYTES
            or path.stat().st_size != entry['complete_bytes']
            or rt.sha(path) != entry['archive_sha256']
        ):
            raise ValueError('First accepted policy packet changed')
        blobs.append(path.read_bytes())
    reserve = 2 * sum(map(len, blobs)) + (8 << 20)
    work = LIMITS['max_work_bytes'] - reserve
    if work < 8 << 20:
        raise MemoryError('Decoder retained packet workspace exhausted')
    rows = []
    records = []
    # No source coordinate array enters this process before all timers finish.
    for entry, blob in zip(entries, blobs):
        row = dict(profile=entry['profile'], complete_bytes=None)
        try:
            restored, repetitions, warmup = unified.timed_decodes(
                blob,
                lambda b: native.decode_archive(b, max_work_bytes=work),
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
                error_type=type(error).__name__,
                error=str(error),
                complete_bytes=None,
            )
        rows.append(row)
    x, clock, ids = load_source(q['sample'])
    for index, restored in records:
        try:
            rows[index]['independent_audit'] = old.replay_audit(
                x, clock, ids, restored, q['epsilon']
            )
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
    if q.get('phase') == 'decode':
        rt.install_limits(
            True, limits=dict(LIMITS, trial_cpu_upper_bound_seconds=DECODE_WALL_SECONDS)
        )
    try:
        if (
            q['phase'] not in ('encode', 'decode')
            or q['epsilon_ratio'] not in RATIOS
            or q['epsilon'] != q['epsilon_ratio'] * q['sample']['initial_bbox_diagonal']
            or source_hashes() != q['source_sha256']
            or not unified.unchanged(q['evidence_sha256'])
            or q['phase'] == 'encode'
            and q['profile'] not in PROFILES
        ):
            raise ValueError('Measured request, source or original inputs changed')
        q['worker_started'] = started
        result = encode_worker(q, folder) if q['phase'] == 'encode' else decode_worker(q, folder)
        if source_hashes() != q['source_sha256'] or not unified.unchanged(q['evidence_sha256']):
            raise ValueError('Measured source or original inputs changed during worker')
        result.update(source_unchanged=True, evidence_unchanged=True)
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
        )
        if hasattr(error, 'lp_state'):
            result['lp_state'] = error.lp_state
        if hasattr(error, 'minimax_attempt'):
            result['attempt'] = error.minimax_attempt
    result.update(elapsed_seconds=time.monotonic() - started, resources=rt.worker_usage())
    rt.dump(folder / 'result.json', result)
    return 0 if result['status'] in ('pass', 'complete') else 2


def merge_point(encoders, decoder, sample, ratio):
    enc = {
        g['profile']: g
        for g in encoders
        if g.get('status') == 'pass' and g.get('process_returncode') == 0
    }
    dec = (
        {r['profile']: r for r in decoder.get('candidates', [])}
        if decoder.get('status') == 'complete' and decoder.get('process_returncode') == 0
        else {}
    )
    rows = []
    for profile in PROFILES:
        a = enc.get(profile)
        b = dec.get(profile)
        passed = (
            a is not None
            and b is not None
            and b['status'] == 'pass'
            and isinstance(a.get('archive_sha256'), str)
            and a['archive_sha256'] == b.get('archive_sha256')
            and isinstance(a.get('encode_decoded_sha256'), str)
            and a['encode_decoded_sha256'] == b.get('decoded_sha256')
            and a['complete_bytes'] == b.get('complete_bytes')
        )
        row = dict(
            profile=profile,
            sample_id=sample['id'],
            split='evaluation',
            epsilon_ratio=ratio,
            epsilon=ratio * sample['initial_bbox_diagonal'],
            status='pass' if passed else 'failed',
            complete_bytes=a['complete_bytes'] if passed else None,
            encoding=a,
            decoding=b,
            verified_encode_seconds=a.get('verified_encode_seconds') if passed else None,
            decode_seconds=b.get('decode_seconds') if passed else None,
            independent_audit=b.get('independent_audit') if passed else None,
            source_loaded_after_all_decode_timers=decoder.get(
                'source_loaded_after_all_decode_timers'
            )
            if passed
            else None,
            full_coverage=True if passed else None,
        )
        if not passed:
            row['failure_phase'] = 'encoding' if a is None else 'source-free-decode'
            row['error'] = 'Policy lacks matched accepted encoder and source-free replay witnesses'
        row['resource_measurement_missing_reason'] = (
            'Encoding and decoder process resource receipts remain separate nested records'
        )
        row = attach_trial_result(
            row,
            contract_id=KNOT_PILOT_CONTRACT,
            origin='matched-policy-merge',
            phase='source-free-acceptance',
        )
        rows.append(row)
    return rows


def run(args):
    import os

    rt.install_limits(limits=LIMITS, parent_cpu_seconds=180)
    started = time.monotonic()
    recipe_path = args.pilot_recipe.resolve(strict=True)
    recipe = read(recipe_path)
    samples, evidence = prepare_samples(recipe)
    evidence[str(recipe_path)] = rt.sha(recipe_path)
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Need a fresh minimax study output directory')
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sources = source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        samples=samples,
        pilot_recipe_sha256=rt.sha(recipe_path),
        source_sha256=sources,
        measured_source_zip_sha256=rt.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        limits=LIMITS,
        ratios=list(RATIOS),
        profiles=list(PROFILES),
        lp_options=LP_OPTIONS,
        temporal_options=TEMPORAL_OPTIONS,
        decode_repeats=DECODE_REPEATS,
        expected_points=18,
        expected_hard_bound_rows=54,
        expected_worker_groups=72,
        decode_wall_seconds=DECODE_WALL_SECONDS,
        source_scope='Six development-known cloth windows, each eight original tracks and 64 original consecutive frames; no whole-field extrapolation',
        byte_scope='Identical dp-mixed decoder metadata, exact float64 clock and uint32 track IDs, native .5 quantization ratio, fixed polynomial grammar, common Zstd3',
        timing_contract='Each policy computes its own LS incumbent once; all LP, both packet fits/framing/audits and final common decode/source audit charged; identical tiny LS JIT warmup excluded but charged to worker resources; lazy SciPy first-import stays in LP timing; one verified encoding per policy; separate source-free one warmup plus three timed decodes before all source-array loading',
        selection_scope='Raw admitted-LP-union packet versus exactly retained accepted LS packet; accept raw only on strictly fewer complete bytes; all attempted work and raw witnesses retained',
        objective_scope='Maximum original-float32 Euclidean error for acceptance; coordinate-minimax LP proposes quantized handles; additive DP exact only over admitted LS/LP union',
        guided_prefilter='A run whose retained LS additive arc cost is at most 5+2*D*integer_width cannot be strictly improved by a path using any new degree>=2 LP arc; retain its baseline path without building its LS catalogue or proposing LP handles',
        policy_wall_seconds=40,
        plan=[
            dict(sample_id=s['id'], epsilon_ratio=e, phases=[*PROFILES, 'decode'])
            for s in samples
            for e in RATIOS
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
            finished_points=len(report['rows']) // 3,
            finished_rows=len(report['rows']),
            failed_rows=sum(r['status'] != 'pass' for r in report['rows']),
            elapsed_seconds=time.monotonic() - started,
        )
        rt.dump(out / 'report.json', report)

    def check(reserve=60):
        if time.monotonic() - started + reserve > LIMITS['study_wall_seconds']:
            raise TimeoutError('Minimax study deadline reached')
        if source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Measured snapshot or original inputs changed')
        if (
            sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Minimax study disk reserve exhausted')

    def group(sample, ratio, profile=None, accepted=None):
        phase = 'decode' if profile is None else 'encode'
        wall = DECODE_WALL_SECONDS if phase == 'decode' else LIMITS['trial_wall_seconds']
        check(wall)
        folder = (
            out
            / 'trials'
            / f'{len(report["groups"]):03d}-{sample["id"]}-{ratio:g}-{profile or "decode"}'
        )
        folder.mkdir(parents=True)
        q = dict(
            phase=phase,
            profile=profile,
            sample=sample,
            epsilon_ratio=ratio,
            epsilon=ratio * sample['initial_bbox_diagonal'],
            source_sha256=sources,
            evidence_sha256=evidence,
            trial_dir=str(folder),
            accepted=accepted or [],
        )
        rt.dump(folder / 'request.json', q)
        scratch = folder / 'scratch'
        scratch.mkdir()
        began = time.monotonic()
        execution = rt.execute_worker(
            folder,
            root=ROOT,
            worker_module='benchmarks.minimax_allocation',
            wall_seconds=wall,
            scratch=scratch,
        )
        result_path = folder / 'result.json'
        row = (
            read(result_path)
            if result_path.is_file()
            else dict(status='failed', error='Worker exited without result')
        )
        if execution['timed_out'] or execution['returncode'] != 0:
            row = dict(
                status='budget_failure' if execution['timed_out'] else 'failed',
                complete_bytes=None,
                producer_snapshot=row,
                error='Worker timed out' if execution['timed_out'] else 'Abnormal worker exit',
                resources=dict(
                    cpu_seconds=None,
                    max_individual_process_rss_mib=None,
                    missing_reason='Final resources unknown after abnormal worker exit',
                ),
            )
        row.update(
            phase=phase,
            profile=profile,
            sample_id=sample['id'],
            epsilon_ratio=ratio,
            process_returncode=execution['returncode'],
            supervisor_timeout=execution['timed_out'],
            process_wall_seconds=time.monotonic() - began,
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
                    encoded = [group(sample, ratio, profile) for profile in PROFILES]
                    accepted = [
                        r for r in encoded if r['status'] == 'pass' and r['process_returncode'] == 0
                    ]
                    decoder = group(sample, ratio, accepted=accepted)
                    report['rows'].extend(merge_point(encoded, decoder, sample, ratio))
                    checkpoint()
                    print(
                        json.dumps(
                            dict(
                                point=report['finished_points'],
                                expected=18,
                                sample=sample['id'],
                                epsilon_ratio=ratio,
                                passed=sum(r['status'] == 'pass' for r in report['rows'][-3:]),
                            )
                        ),
                        flush=True,
                    )
        check(0)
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
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.output_dir is None:
        parser.error('Need a fresh output directory')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
