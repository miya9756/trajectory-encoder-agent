"""Bounded RD extension of the matched three-dataset catalogue.

Historical mesh anchors are not fitted again. Two new mesh ceilings and five
GrowFields ceilings each use one verified encode, followed by isolated warmup
and three source-free decodes. GrowFields additionally receives the same
lossless compact envelope for every accepted plain candidate; both transports
finish all decoder timers before original source arrays are loaded.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib
import math
import os
from pathlib import Path
import time

from benchmarks import growfields_study as grow, matched_study, unified
from trajectory_common import experiment_runtime as rt
from trajectory_common.contracts import MESH_CONTRACT, POINTS_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
MESH_RATIOS = (0.0002, 0.00075)
GROW_EPSILONS = (0.125, 0.25, 0.5, 1.0, 2.0)
ENCODE_REPEATS = 1
DECODE_REPEATS = 3
STUDY_SECONDS = dict(cloth=1500, dt4d=1500, growfields=900)
BASE_LIMITS = dict(unified.LIMITS)


def limits(corpus):
    if corpus not in STUDY_SECONDS:
        raise ValueError('Unknown RD corpus')
    return dict(BASE_LIMITS, study_wall_seconds=STUDY_SECONDS[corpus])


def read(path, maximum=64 << 20):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= maximum:
        raise ValueError('Need bounded regular RD metadata')
    import json

    return json.loads(path.read_text())


def definitions(corpus):
    return grow.definitions() if corpus == 'growfields' else unified.definitions()


def load_source(corpus, sample):
    if corpus == 'growfields':
        return grow.load_source(sample)
    import numpy as np

    if corpus == 'cloth':
        from benchmarks.cloth_mesh import _prepared_record

        checked = _prepared_record(sample)
    elif corpus == 'dt4d':
        from benchmarks.dt4d_data import validate_prepared_sample

        checked = validate_prepared_sample(sample)
    else:
        raise ValueError('Unknown RD corpus')
    if checked['initial_bbox_diagonal'] != sample['initial_bbox_diagonal']:
        raise ValueError('Original full-field normalization changed')
    return tuple(
        np.load(sample[name], allow_pickle=False)
        for name in ('positions_path', 'times_path', 'triangles_path')
    )


def audit_source(corpus, source, record, epsilon):
    if corpus == 'growfields':
        quality = grow.audit_record(*source, record, epsilon)
        digest = grow.decoded_digest(record)
    else:
        from benchmarks.component_study import audit_record

        x, clock, faces = source
        quality = audit_record(x, clock, record, epsilon, faces=faces)
        digest = unified.decoded_digest(record)
    return dict(quality, decoded_sha256=digest)


def encode_call(corpus, definition, authors, source, epsilon):
    if corpus == 'growfields':
        return grow.encode_call(definition, authors, source, epsilon)
    return unified.encode_call(definition, authors, *source, epsilon)


def decode_call(corpus, definition, authors, blob, work=256 << 20):
    if corpus == 'growfields':
        from trajectory_agent.archive import decode_archive

        return decode_archive(
            blob,
            decoder_binaries={k: a['binary'] for k, a in authors.items()},
            max_work_bytes=work,
            wall_seconds=86,
            threads=1,
        )
    # Mesh helpers retain the original 256 MiB per-engine work boundary.
    if work != BASE_LIMITS['max_work_bytes']:
        raise ValueError('Mesh RD decoder workspace differs from its frozen profile')
    return unified.decode_call(definition, authors, blob)


def packet(path, size, digest):
    path = Path(path)
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= 64 << 20
        or path.stat().st_size != size
        or rt.sha(path) != digest
    ):
        raise ValueError('Stored accepted RD packet changed')
    return path.read_bytes()


def make_compact(plain, folder):
    """Wrapper-only timing; neither a refit nor whole encoder latency."""
    from trajectory_codec import archive_envelope as envelope

    began = time.perf_counter()
    compact = envelope.compact(plain, max_work_bytes=BASE_LIMITS['max_work_bytes'] - len(plain))
    seconds = time.perf_counter() - began
    inner = envelope.unwrap(
        compact, max_work_bytes=BASE_LIMITS['max_work_bytes'] - len(plain) - len(compact)
    )
    if inner != plain:
        raise ValueError('Compact RD transport changed accepted inner bytes')
    target = folder / 'compact.trc'
    target.write_bytes(compact)
    return dict(
        status='pass',
        complete_bytes=len(compact),
        archive_path=str(target),
        archive_sha256=hashlib.sha256(compact).hexdigest(),
        original_archive_sha256=hashlib.sha256(plain).hexdigest(),
        wrapper_seconds=unified.summary([seconds]),
        exact_inner_bytes=True,
        timing_scope='One wrapper-only pack; excluded from verified plain encoding',
    )


def encode_phase(q, folder):
    corpus = q['corpus']
    warm = time.perf_counter()
    warmup = unified.common_warmup(folder / 'warmup-process.log')
    warm_seconds = time.perf_counter() - warm
    source = load_source(corpus, q['sample'])
    decode = lambda blob: decode_call(corpus, q['definition'], q['authors'], blob)
    audit = lambda record: audit_source(corpus, source, record, q['epsilon'])
    blob, metrics, quality, seconds = unified.verified_encode(
        lambda: encode_call(corpus, q['definition'], q['authors'], source, q['epsilon']),
        decode,
        audit,
    )
    target = folder / 'archive.bin'
    target.write_bytes(blob)
    repetition = dict(
        verified_encode_seconds=seconds,
        complete_bytes=len(blob),
        archive_sha256=hashlib.sha256(blob).hexdigest(),
        audit=quality,
        selected_label=metrics.get('selected_label'),
        candidate_attempts=len(metrics.get('candidates', [])),
    )
    result = dict(
        status='pass',
        complete_bytes=len(blob),
        archive_path=str(target),
        archive_sha256=repetition['archive_sha256'],
        encode_decoded_sha256=quality['decoded_sha256'],
        metrics=metrics,
        independent_audit=quality,
        encode_repetitions=[repetition],
        encode_seconds=unified.summary([seconds]),
        stable_packet_hashes=True,
        stable_complete_bytes=True,
        warmup_seconds=warm_seconds,
        warmup_report=warmup,
    )
    rt.dump(folder / 'progress.json', result)
    if corpus == 'growfields':
        try:
            result['compact'] = make_compact(blob, folder)
        except Exception as error:
            result['compact'] = dict(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
    return result


def decode_phase(q):
    corpus = q['corpus']
    plain = packet(q['archive_path'], q['complete_bytes'], q['archive_sha256'])
    modes = dict(plain=plain)
    compact_info = q.get('compact')
    compact_setup_error = None
    if corpus == 'growfields' and compact_info and compact_info.get('status') == 'pass':
        try:
            compact = packet(
                compact_info['archive_path'],
                compact_info['complete_bytes'],
                compact_info['archive_sha256'],
            )
            from trajectory_codec import archive_envelope as envelope

            inner = envelope.unwrap(
                compact, max_work_bytes=BASE_LIMITS['max_work_bytes'] - len(plain) - len(compact)
            )
            if inner != plain or compact_info['original_archive_sha256'] != q['archive_sha256']:
                raise ValueError('Compact packet does not preserve its accepted plain witness')
            del inner
            modes['compact'] = compact
        except Exception as error:
            compact_setup_error = dict(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
    if corpus == 'growfields':
        shape = q['sample']['shape']
        reserve = (
            math.prod(shape) * 4 * 12
            + math.prod(shape[:2]) * 4
            + 2 * sum(map(len, modes.values()))
            + (8 << 20)
        )
        work = BASE_LIMITS['max_work_bytes'] - reserve
        if work < 1 << 20:
            raise MemoryError('Paired RD decode workspace exhausted')
        order = ('plain', 'compact') if q['pair_index'] % 2 == 0 else ('compact', 'plain')
        order = [m for m in order if m in modes]
        fingerprint = grow.decoded_digest
    else:
        reserve = 0
        work = BASE_LIMITS['max_work_bytes']
        order = ['plain']
        fingerprint = unified.decoded_digest
    decode = lambda blob: decode_call(corpus, q['definition'], q['authors'], blob, work)
    records = {}
    results = {}
    # Original source arrays are first loaded AFTER every transport's timers.
    for mode in order:
        try:
            record, repetitions, warmup = unified.timed_decodes(
                modes[mode], decode, repeats=DECODE_REPEATS, fingerprint=fingerprint
            )
            digest = fingerprint(record)
            if digest != q['encode_decoded_sha256']:
                raise ValueError('Isolated RD decoder changed the accepted encoded output')
            records[mode] = record
            results[mode] = dict(
                status='pass',
                complete_bytes=len(modes[mode]),
                archive_sha256=hashlib.sha256(modes[mode]).hexdigest(),
                decoded_sha256=digest,
                decode_repetitions=repetitions,
                decode_seconds=unified.summary([r['decode_seconds'] for r in repetitions]),
                warmup_seconds=warmup['seconds'],
                warmup_decoded_sha256=warmup['decoded_sha256'],
                matches_encoded_output=True,
            )
        except Exception as error:
            results[mode] = dict(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
    source = load_source(corpus, q['sample'])
    for mode, record in records.items():
        try:
            results[mode]['independent_audit'] = audit_source(corpus, source, record, q['epsilon'])
            results[mode]['source_loaded_after_all_decode_timers'] = True
        except Exception as error:
            results[mode].update(
                status='failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error),
            )
    result = results['plain']
    result.update(
        retained_workspace_reserve_bytes=reserve, inner_decode_work_bytes=work, pair_order=order
    )
    if corpus == 'growfields':
        if 'compact' in results:
            both_pass = result['status'] == 'pass' and results['compact']['status'] == 'pass'
            result['compact'] = dict(
                results['compact'],
                decoded_bitwise_equal=result.get('decoded_sha256')
                == results['compact'].get('decoded_sha256')
                if both_pass
                else None,
                exact_inner_bytes=True,
            )
        else:
            result['compact'] = compact_setup_error or dict(
                compact_info or {}, status='failed', complete_bytes=None
            )
    return result


def worker(path):
    rt.install_limits(True, limits=BASE_LIMITS)
    q = read(path, maximum=2 << 20)
    folder = Path(q['trial_dir'])
    began = time.monotonic()
    result = {}
    phase = 'preflight'
    corpus = q['corpus']
    try:
        if (
            corpus not in STUDY_SECONDS
            or q['definition'] != definitions(corpus).get(q['method'])
            or q['phase'] not in ('encode', 'decode')
            or q['epsilon'] != q['epsilon_ratio'] * q['sample']['initial_bbox_diagonal']
            or corpus != 'growfields'
            and q['epsilon_ratio'] not in MESH_RATIOS
            or corpus == 'growfields'
            and q['epsilon'] not in GROW_EPSILONS
        ):
            raise ValueError('RD request differs from its fixed profile or tolerance grid')
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Measured source/input/dependency changed')
        setup = time.perf_counter()
        importlib.import_module(
            'trajectory_codec.api'
            if q['definition']['module'] == 'native-observed'
            else q['definition']['module']
        )
        setup_seconds = time.perf_counter() - setup
        phase = q['phase']
        result = encode_phase(q, folder) if phase == 'encode' else decode_phase(q)
        result['setup_seconds'] = setup_seconds
        if unified.source_hashes() != q['source_sha256'] or not unified.unchanged(
            q['evidence_sha256']
        ):
            raise ValueError('Measured source/input/dependency changed during RD worker')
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
    contract = POINTS_CONTRACT if corpus == 'growfields' else MESH_CONTRACT
    rt.dump(
        folder / 'result.json', rt.record_worker_result(result, contract_id=contract, phase=phase)
    )
    return 0 if result['status'] == 'pass' else 2


def merge_case(encoding, decoding, corpus):
    row = unified.merge_case(encoding, decoding)
    if row['status'] == 'pass':
        if (
            encoding['archive_sha256'] != decoding.get('archive_sha256')
            or encoding['encode_decoded_sha256'] != decoding.get('decoded_sha256')
            or encoding['complete_bytes'] != decoding.get('complete_bytes')
        ):
            row.update(
                status='failed',
                complete_bytes=None,
                failure_phase='decode-witness',
                error='Accepted RD archive/output identity changed',
            )
        row['encode_decoded_sha256'] = encoding['encode_decoded_sha256']
        row['decoded_sha256'] = decoding.get('decoded_sha256')
        row['warmup_decoded_sha256'] = decoding.get('warmup_decoded_sha256')
    if corpus == 'growfields':
        a = encoding.get('compact', {})
        b = decoding.get('compact', {}) if decoding else {}
        normal_decode = (
            decoding is not None
            and decoding.get('process_returncode') in (0, 2)
            and not decoding.get('supervisor_timeout')
        )
        passed = (
            encoding.get('status') == 'pass'
            and normal_decode
            and a.get('status') == 'pass'
            and b.get('status') == 'pass'
            and a.get('complete_bytes') == b.get('complete_bytes')
            and a.get('archive_sha256') == b.get('archive_sha256')
            and a.get('original_archive_sha256') == row.get('archive_sha256')
            and b.get('matches_encoded_output') is True
            and b.get('exact_inner_bytes') is True
            and b.get('source_loaded_after_all_decode_timers') is True
        )
        compact = dict(a, **b)
        compact.update(
            status='pass' if passed else 'failed',
            complete_bytes=a.get('complete_bytes') if passed else None,
            encoding=a,
            decoding=b,
        )
        row['compact'] = compact
    return row


def prepare_reference(path, corpus, methods_path):
    reference = read(path / 'report.json')
    p = reference['protocol']
    if (
        p.get('corpus') != corpus
        or read(path / 'protocol.json') != p
        or rt.sha(path / 'measured-source.zip') != p['measured_source_zip_sha256']
        or reference.get('protocol_sha256') != rt.identity(p)
    ):
        raise ValueError('Original matched study/protocol/source snapshot changed')
    methods = definitions(corpus)
    if corpus == 'growfields':
        if (
            reference.get('status') != 'complete'
            or reference.get('all_cases_passed') is not True
            or not reference.get('source_unchanged')
            or not reference.get('evidence_unchanged')
            or len(reference.get('rows', [])) != 13
            or p.get('methods') != methods
            or len(p.get('samples', [])) != 1
            or p.get('absolute_epsilon') != 0.5
            or {r['method'] for r in reference['rows']} != set(methods)
            or any(r['status'] != 'pass' or r['epsilon'] != 0.5 for r in reference['rows'])
        ):
            raise ValueError('Need original complete thirteen-method GrowFields scope')
        samples = p['samples']
        grow.check_files(samples[0])
    else:
        _, samples = matched_study.check_reference(reference, rt.sha(methods_path))
    authors, evidence = unified.validate_authors(read(methods_path), methods)
    if authors != p['authors']:
        raise ValueError('RD sweep changed authored profiles/dependencies')
    evidence[str(methods_path)] = rt.sha(methods_path)
    for name in ('report.json', 'protocol.json', 'measured-source.zip'):
        evidence[str(path / name)] = rt.sha(path / name)
    if corpus == 'growfields':
        evidence.update({v['path']: v['sha256'] for v in samples[0]['source_files'].values()})
    else:
        evidence.update(matched_study.prepared_evidence(samples))
    return reference, methods, authors, samples, evidence


def finite_plan(corpus, samples, methods):
    if corpus != 'growfields':
        return matched_study.balanced_plan(samples, methods, MESH_RATIOS)
    if len(samples) != 1:
        raise ValueError('One complete original GrowFields bake is required')
    result = []
    sample = samples[0]
    names = list(methods)
    for index, epsilon in enumerate(GROW_EPSILONS):
        ratio = epsilon / sample['initial_bbox_diagonal']
        if ratio * sample['initial_bbox_diagonal'] != epsilon:
            raise ValueError('Absolute GrowFields ceiling cannot be carried exactly')
        rotation = 3 * index % len(names)
        order = names[rotation:] + names[:rotation]
        if index % 2:
            order.reverse()
        result.extend((sample, ratio, name) for name in order)
    return result


def run(args):
    corpus = args.corpus
    policy = limits(corpus)
    rt.install_limits(limits=policy, parent_cpu_seconds=300)
    began = time.monotonic()
    reference_path = args.reference_study.resolve(strict=True)
    methods_path = args.methods.resolve(strict=True)
    reference, methods, authors, samples, evidence = prepare_reference(
        reference_path, corpus, methods_path
    )
    hardware = unified.hardware()
    if hardware != reference['protocol']['hardware']:
        raise ValueError('Recorded runtime/hardware differs from the historical RD anchors')
    if args.parity_receipt is not None:
        parity = args.parity_receipt.resolve(strict=True)
        if read(parity).get('status') != 'pass':
            raise ValueError('RD parity receipt is not passing')
        evidence[str(parity)] = rt.sha(parity)
    if args.runtime_parity_receipt is not None:
        runtime_parity = args.runtime_parity_receipt.resolve(strict=True)
        observed = read(runtime_parity)
        if observed.get('status') != 'pass' or observed.get('current') != hardware:
            raise ValueError('Runtime parity receipt differs from this bounded process')
        evidence[str(runtime_parity)] = rt.sha(runtime_parity)
    finite = finite_plan(corpus, samples, methods)
    expected = 65 if corpus == 'growfields' else 144
    if len(finite) != expected:
        raise ValueError('RD finite case count differs')
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('RD sweep needs a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sources = unified.source_hashes()
    from benchmarks.component_study import snapshot

    snapshot(out / 'measured-source.zip', sources)
    ratios = sorted({r for _, r, _ in finite})
    protocol = dict(
        schema=1,
        corpus=corpus,
        samples=samples,
        methods=methods,
        authors=authors,
        limits=policy,
        repeats=ENCODE_REPEATS,
        decode_repeats=DECODE_REPEATS,
        ratios=ratios,
        absolute_epsilons=list(GROW_EPSILONS) if corpus == 'growfields' else None,
        compact_transport=corpus == 'growfields',
        source_sha256=sources,
        source_parity_receipt_sha256=rt.sha(args.parity_receipt)
        if args.parity_receipt is not None
        else None,
        runtime_parity_receipt_sha256=rt.sha(args.runtime_parity_receipt)
        if args.runtime_parity_receipt is not None
        else None,
        measured_source_zip_sha256=rt.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=hardware,
        reference_report_sha256=rt.sha(reference_path / 'report.json'),
        reference_protocol_sha256=reference['protocol_sha256'],
        expected_cases=expected,
        scope='Full original development-known fields; new RD points, no profile retuning or source subsampling',
        historical_mesh_anchors=list(unified.RATIOS) if corpus != 'growfields' else None,
        method_order='Mesh paired reversal via balanced_plan; GrowFields rotations3*i with alternate reversal, one field cannot fully counterbalance positions',
        timing_contract='One verified public encode with fresh decode/source audit and output fingerprint; identical excluded dedicated native warmup charged to phase; separate1warm+3timed sourcefree decodes; Grow BOTH plain/compact modes finish all timers before source arrays load; wrapper-only pack excluded from whole encoder E',
        compact_scope='Same envelope for every accepted Grow plain witness; exact unwrapping and bitwise decoded fields; not a compact-aware shipped selector'
        if corpus == 'growfields'
        else None,
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in finite],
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
        expected_cases=expected,
    )

    def checkpoint():
        report.update(
            finished_cases=len(report['rows']),
            failed_cases=sum(r['status'] != 'pass' for r in report['rows']),
            elapsed_seconds=time.monotonic() - began,
            failed_compact_cases=sum(
                r.get('compact', {}).get('status') != 'pass' for r in report['rows']
            )
            if corpus == 'growfields'
            else 0,
        )
        rt.dump(out / 'report.json', report)

    def check(reserve=90):
        if time.monotonic() - began + reserve > policy['study_wall_seconds']:
            raise TimeoutError('RD study cumulative wall deadline')
        if unified.source_hashes() != sources or not unified.unchanged(evidence):
            raise ValueError('Measured source/input/dependency drift')
        if (
            sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            + policy['trial_disk_reserve_bytes']
            > policy['study_disk_cap_bytes']
        ):
            raise MemoryError('RD study disk reserve exhausted')

    contract = POINTS_CONTRACT if corpus == 'growfields' else MESH_CONTRACT

    def phase(index, sample, ratio, method, name, extra=None):
        check()
        entry = dict(
            corpus=corpus,
            phase=name,
            definition=methods[method],
            authors=authors,
            evidence_sha256=evidence,
            pair_index=index // 2,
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
            worker_module='benchmarks.rd_sweep',
            limits=policy,
            contract_id=contract,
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
                            k: a[k]
                            for k in (
                                'archive_path',
                                'archive_sha256',
                                'complete_bytes',
                                'encode_decoded_sha256',
                                'compact',
                            )
                            if k in a
                        },
                    )
                row = merge_case(a, b, corpus)
                report['rows'].append(row)
                checkpoint()
                import json

                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=expected,
                            corpus=corpus,
                            sample=sample['id'],
                            epsilon=row['epsilon'],
                            method=method,
                            status=row['status'],
                            bytes=row['complete_bytes'],
                            compact=row.get('compact', {}).get('complete_bytes'),
                        )
                    ),
                    flush=True,
                )
        check(0)
        report.update(
            status='complete',
            source_unchanged=True,
            evidence_unchanged=True,
            all_cases_passed=all(r['status'] == 'pass' for r in report['rows'])
            and (
                corpus != 'growfields'
                or all(r.get('compact', {}).get('status') == 'pass' for r in report['rows'])
            ),
        )
        checkpoint()
    except Exception as error:
        report.update(status='incomplete', error_type=type(error).__name__, error=str(error))
        checkpoint()
    return 0 if report.get('all_cases_passed') and report['status'] == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--corpus', choices=tuple(STUDY_SECONDS))
    parser.add_argument('--reference-study', type=Path)
    parser.add_argument('--methods', type=Path)
    parser.add_argument('--parity-receipt', type=Path)
    parser.add_argument('--runtime-parity-receipt', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(
        getattr(args, n) is None for n in ('corpus', 'reference_study', 'methods', 'output_dir')
    ):
        parser.error(
            'Need corpus, original matched reference study, pinned methods and a fresh output directory'
        )
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
