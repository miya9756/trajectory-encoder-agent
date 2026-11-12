"""Post-hoc lossless transport study on the same accepted GrowFields witnesses.

No fitting or quantization is repeated. Every first accepted archive receives
the same optional envelope. Wrapper time is NOT whole encoder time. Whole
decoder timings are paired and source-free; both results are audited afterward.
"""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
from benchmarks import growfields_study as grow, unified
from trajectory_common import experiment_runtime as rt
from trajectory_common.contracts import POINTS_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(unified.LIMITS, study_wall_seconds=600)


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError('Need bounded regular metadata')
    return json.loads(path.read_text())


def worker(path):
    rt.install_limits(True, limits=LIMITS)
    from trajectory_codec import archive_envelope as envelope
    from trajectory_agent.archive import decode_archive

    q = read(path)
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    try:
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Measured code/input/dependency changed')
        source = q['accepted_witness']
        target = Path(source['archive_path'])
        if (
            target.is_symlink()
            or target.stat().st_size != source['complete_bytes']
            or rt.sha(target) != source['archive_sha256']
            or target.stat().st_size > 64 << 20
        ):
            raise ValueError('First accepted witness changed')
        plain = target.read_bytes()
        pack_times = []
        hashes = []
        compact = None
        for repeat in range(unified.REPEATS):
            pack_work = (
                LIMITS['max_work_bytes'] - len(plain) - (len(compact) if compact is not None else 0)
            )
            stamp = time.perf_counter()
            compact = envelope.compact(plain, max_work_bytes=pack_work)
            pack_times.append(time.perf_counter() - stamp)
            hashes.append(hashlib.sha256(compact).hexdigest())
            restored = envelope.unwrap(
                compact, max_work_bytes=LIMITS['max_work_bytes'] - len(plain) - len(compact)
            )
            if restored != plain:
                raise ValueError('Envelope did not recover exact accepted bytes')
            del restored
        if len(set(hashes)) != 1:
            raise ValueError('Lossless envelope is not deterministic')
        # Reserve both retained records, later source/audit arrays and framing.
        # Inner decoders then share the remaining case-wide workspace.
        shape = q['sample']['shape']
        retained_reserve = (
            math.prod(shape) * 4 * 12
            + math.prod(shape[:2]) * 4
            + 2 * (len(plain) + len(compact))
            + (8 << 20)
        )
        decode_work = LIMITS['max_work_bytes'] - retained_reserve
        if decode_work < 1 << 20:
            raise MemoryError('Paired transport records exceed common workspace')
        binaries = {name: a['binary'] for name, a in q['authors'].items()}
        decode = lambda blob: decode_archive(
            blob, decoder_binaries=binaries, max_work_bytes=decode_work, wall_seconds=86, threads=1
        )
        records = {}
        timings = {}
        repetitions = {}
        digests = {}
        warmups = {}
        order = ('plain', 'compact') if q['pair_index'] % 2 == 0 else ('compact', 'plain')
        for mode in order:
            records[mode], repetitions[mode], warmups[mode] = unified.timed_decodes(
                plain if mode == 'plain' else compact, decode, fingerprint=grow.decoded_digest
            )
            timings[mode] = unified.summary([r['decode_seconds'] for r in repetitions[mode]])
            digests[mode] = grow.decoded_digest(records[mode])
        if digests['plain'] != digests['compact']:
            raise ValueError('Envelope changed decoded source observations')
        # Original arrays enter only after BOTH modes' untimed and timed decodes.
        original = grow.load_source(q['sample'])
        audits = {
            mode: grow.audit_record(*original, record, 0.5) for mode, record in records.items()
        }
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Measured code/input/dependency changed during trial')
        packet = folder / 'compact.trc'
        packet.write_bytes(compact)
        result = dict(
            status='pass',
            complete_bytes=len(compact),
            plain_bytes=len(plain),
            compact_bytes=len(compact),
            saved_bytes=len(plain) - len(compact),
            original_archive_sha256=source['archive_sha256'],
            archive_sha256=hashes[0],
            archive_path=str(packet),
            full_coverage=True,
            audit_passed=True,
            independent_audit=audits['compact'],
            paired_audits=audits,
            decoded_bitwise_equal=True,
            decoded_sha256=digests,
            wrapper_seconds=unified.summary(pack_times),
            decode_seconds=timings,
            retained_workspace_reserve_bytes=retained_reserve,
            inner_decode_work_bytes=decode_work,
            decode_repetitions=repetitions,
            warmups=warmups,
            pair_order=list(order),
            source_loaded_after_all_decode_timers=True,
            timing_scope='Wrapper-only packing and whole source-free decoder; no whole-encoder timing claim',
        )
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
        )
    result['elapsed_seconds'] = time.monotonic() - started
    rt.dump(
        folder / 'result.json',
        rt.record_worker_result(result, contract_id=POINTS_CONTRACT, phase='transport'),
    )
    return 0 if result['status'] == 'pass' else 2


def run(args):
    rt.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    ref = args.reference_study.resolve(strict=True)
    report = read(ref / 'report.json')
    p = report['protocol']
    if (
        report.get('status') != 'complete'
        or report.get('all_cases_passed') is not True
        or report.get('expected_cases') != 13
        or len(report['rows']) != 13
        or report.get('protocol_sha256') != rt.identity(p)
        or p.get('absolute_epsilon') != 0.5
        or p.get('methods') != grow.definitions()
        or len(p.get('samples', [])) != 1
        or len({r['method'] for r in report['rows']}) != 13
        or {r['method'] for r in report['rows']} != set(grow.definitions())
        or not report.get('source_unchanged')
        or not report.get('evidence_unchanged')
    ):
        raise ValueError('Need the exact complete 13-case accepted GrowFields study')
    if (
        p['samples'][0]['shape'] != p.get('data_shape')
        or p['samples'][0].get('absolute_epsilon') != 0.5
        or p['samples'][0]['visible_positions'] != p.get('visible_positions')
    ):
        raise ValueError('Accepted-study complete source scope differs')
    config_path = args.methods.resolve(strict=True)
    if p['evidence_sha256'].get(str(config_path)) != rt.sha(config_path):
        raise ValueError('Use the pinned accepted-study author configuration')
    methods = p['methods']
    authors, evidence = unified.validate_authors(read(config_path), methods)
    if authors != p['authors']:
        raise ValueError('Accepted-study author dependencies changed')
    evidence[str(config_path)] = rt.sha(config_path)
    sample = p['samples'][0]
    grow.check_files(sample)
    evidence.update({v['path']: v['sha256'] for v in sample['source_files'].values()})
    evidence.update(
        {
            str(ref / name): rt.sha(ref / name)
            for name in ('report.json', 'protocol.json', 'measured-source.zip')
        }
    )
    if (
        read(ref / 'protocol.json') != p
        or rt.sha(ref / 'measured-source.zip') != p['measured_source_zip_sha256']
    ):
        raise ValueError('Accepted-study protocol or source snapshot changed')
    for row in report['rows']:
        first = row['encode_repetitions'][0]
        if (
            row['status'] != 'pass'
            or row['complete_bytes'] != first['complete_bytes']
            or row['archive_sha256'] != first['archive_sha256']
        ):
            raise ValueError('Not a first accepted packet witness')
        evidence[row['archive_path']] = row['archive_sha256']
    sources = unified.source_hashes()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Need fresh framing-study output')
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        source_sha256=sources,
        authors=authors,
        limits=LIMITS,
        source_reference_report_sha256=rt.sha(ref / 'report.json'),
        samples=[sample],
        input_archive_sha256={r['method']: r['archive_sha256'] for r in report['rows']},
        evidence_sha256=evidence,
        hardware=unified.hardware(),
        measured_source_zip_sha256=rt.sha(out / 'measured-source.zip'),
        scope='Post-hoc fixed-witness lossless transport comparison; same13 accepted GrowFields archives, no refitting',
        plan=[r['method'] for r in report['rows']],
        epsilon=0.5,
        repeats=3,
        timing_contract='Wrapper-only pack time; separate source-free whole decoder plain/compact with alternating mode order, 1warm+3timed each; source loaded after BOTH modes; no full-encoder speed claim',
        selection_scope='Postprocess accepted artifacts only; existing MDZ inner-byte pruning/selection unchanged; no compact-size optimum claim',
    )
    rt.dump(out / 'protocol.json', protocol)
    evidence = dict(
        evidence,
        **{str(out / n): rt.sha(out / n) for n in ('protocol.json', 'measured-source.zip')},
    )
    result = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=rt.identity(protocol),
        rows=[],
        expected_cases=13,
    )

    def checkpoint():
        result.update(
            finished_cases=len(result['rows']),
            failed_cases=sum(r['status'] != 'pass' for r in result['rows']),
            elapsed_seconds=time.monotonic() - started,
        )
        rt.dump(out / 'report.json', result)

    def check():
        if time.monotonic() - started + 90 > LIMITS['study_wall_seconds']:
            raise TimeoutError('Framing study deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Measured source or input changed')
        if (
            sum(x.stat().st_size for x in out.rglob('*') if x.is_file())
            + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Framing study disk reserve exhausted')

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
            for i, row in enumerate(report['rows']):
                check()
                entry = dict(
                    accepted_witness={
                        k: row[k] for k in ('archive_path', 'archive_sha256', 'complete_bytes')
                    },
                    authors=authors,
                    evidence_sha256=evidence,
                    pair_index=i,
                )
                measured = rt.run_trial(
                    out,
                    i,
                    row['method'],
                    'transport',
                    sample,
                    0.5 / sample['initial_bbox_diagonal'],
                    entry,
                    sources,
                    root=ROOT,
                    worker_module='benchmarks.framing_study',
                    limits=LIMITS,
                    contract_id=POINTS_CONTRACT,
                )
                result['rows'].append(measured)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            method=row['method'],
                            status=measured['status'],
                            plain=measured.get('plain_bytes'),
                            compact=measured.get('compact_bytes'),
                        )
                    ),
                    flush=True,
                )
        check()
        result.update(
            status='complete',
            source_unchanged=True,
            evidence_unchanged=True,
            all_cases_passed=all(r['status'] == 'pass' for r in result['rows']),
        )
        checkpoint()
    except Exception as error:
        result.update(status='incomplete', error_type=type(error).__name__, error=str(error))
        checkpoint()
    return 0 if result.get('all_cases_passed') and result['status'] == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('worker', 'reference-study', 'output-dir', 'methods'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.reference_study is None or args.output_dir is None or args.methods is None:
        parser.error(
            'Need accepted reference study, pinned author configuration and fresh output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
