"""Uniform, bounded size/RD and accepted-encode/isolated-decode measurements.

No codec phase timer is used as the public encoding latency. Every encoder is
timed through a common complete decode and original-source audit. Decoder timing
has a separate process and sees no source arrays until its timed calls finish.
The frozen profiles are imported from previous calibration, never retuned here.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.0001, 0.0005, 0.001)
REPEATS = 3
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    concurrent_effective_address_space_bytes=(384 + 768 + 768) << 20,
    trial_cpu_upper_bound_seconds=90,
    trial_wall_seconds=90,
    study_wall_seconds=2700,
    study_disk_cap_bytes=1024 << 20,
    trial_disk_reserve_bytes=272 << 20,
)


def definitions():
    return {
        'mdz': dict(
            module='trajectory_codec.author.reference_mdz', author='mdz', profile='adp-full'
        ),
        'hrtc': dict(
            module='trajectory_codec.author.reference_hrtc', author='hrtc', profile='qp25'
        ),
        'pfpl': dict(
            module='trajectory_codec.author.reference_pfpl', author='pfpl', profile='abs-serial'
        ),
        'sperr': dict(
            module='trajectory_codec.author.reference_sperr', author='sperr', profile='planes-tn'
        ),
        'mixpiece': dict(
            module='trajectory_codec.author.reference_mixpiece',
            author='mixpiece',
            profile='flat-nt',
        ),
        'native-auto': dict(
            module='trajectory_agent.mesh',
            profile='greedy-mixed',
            options=dict(storage_layout='auto'),
        ),
        'native-bitplanes': dict(
            module='trajectory_agent.mesh',
            profile='greedy-mixed',
            options=dict(storage_layout='auto-bitplanes'),
        ),
        'mdz-lattice': dict(
            module='trajectory_codec.author.reference_mdz_models',
            author='mdz',
            profile='lattice',
            options=dict(model_storage='auto-bitplanes'),
        ),
        'mdz-morton': dict(
            module='trajectory_codec.author.reference_mdz_ordered', author='mdz', profile='morton'
        ),
        'mdz-combined': dict(
            module='trajectory_codec.author.reference_mdz_ordered_models',
            author='mdz',
            profile='morton-lattice',
            options=dict(model_storage='auto-bitplanes'),
        ),
        'sperr-lattice': dict(
            module='trajectory_codec.author.reference_sperr_models',
            author='sperr',
            profile='lattice',
            options=dict(ordering_profile='morton'),
        ),
        'selector-four': dict(
            module='trajectory_codec.author.reference_mdz_pipeline',
            author='mdz',
            profile='four-members',
            options=dict(
                model_profile='lattice',
                ordering_profile='morton',
                combined_profile='morton-lattice',
                model_storage='auto-bitplanes',
            ),
        ),
    }


def summary(values):
    if not values or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
        for x in values
    ):
        raise ValueError('Timing samples must be finite nonnegative values')
    return dict(
        median=statistics.median(values),
        minimum=min(values),
        maximum=max(values),
        samples=list(values),
    )


def source_hashes():
    from benchmarks.component_study import source_hashes as collect

    return collect()


def unchanged(files):
    return all(Path(p).is_file() and runtime.sha(p) == digest for p, digest in files.items())


def verified_encode(encode, decode, audit, *, timer=time.perf_counter):
    """The common timed boundary includes all work required for acceptance."""
    started = timer()
    blob, metrics = encode()
    from benchmarks.component_study import packet_check

    packet_check(blob, metrics)
    restored = decode(blob)
    quality = audit(restored)
    seconds = timer() - started
    del restored
    return blob, metrics, quality, seconds


def decoded_digest(record):
    """Bounded source-free identity of every decoded array, outside timing."""
    import numpy as np

    digest = hashlib.sha256()
    for name in ('positions', 'times', 'triangles'):
        value = getattr(record, name)
        if not isinstance(value, np.ndarray):
            raise ValueError('Decoder returned non-array geometry')
        digest.update(
            json.dumps([name, list(value.shape), value.dtype.str], separators=(',', ':')).encode()
        )
        if value.ndim == 0:
            digest.update(value.tobytes())
        else:
            for first in range(0, len(value), 128):
                digest.update(np.ascontiguousarray(value[first : first + 128]).tobytes())
    return digest.hexdigest()


def timed_decodes(
    blob, decode, *, repeats=REPEATS, timer=time.perf_counter, fingerprint=decoded_digest
):
    """Only blob/decoder enter this function; no source or audit callback."""
    warm = timer()
    restored = decode(blob)
    warm_seconds = timer() - warm
    warm_digest = fingerprint(restored)
    del restored
    durations = []
    for _ in range(repeats):
        gc.collect()
        started = timer()
        restored = decode(blob)
        seconds = timer() - started
        digest = fingerprint(restored)
        durations.append(dict(decode_seconds=seconds, decoded_sha256=digest))
        if digest != warm_digest:
            raise ValueError('Repeated decoder geometry changed after uniform warmup')
        if len(durations) != repeats:
            del restored
    return restored, durations, dict(seconds=warm_seconds, decoded_sha256=warm_digest)


def _author(definition, authors):
    return authors.get(definition.get('author'), {})


def encode_call(definition, authors, x, clock, faces, epsilon):
    module = importlib.import_module(definition['module'])
    work = LIMITS['max_work_bytes']
    options = dict(definition.get('options', {}))
    if definition['module'] == 'trajectory_agent.mesh':
        return module.encode_candidate(
            x,
            clock,
            faces,
            epsilon,
            definition['profile'],
            options,
            batch_tracks=128,
            max_work_bytes=work,
        )
    author = _author(definition, authors)
    common = dict(binary=author['binary'], max_work_bytes=work, wall_seconds=86)
    if definition['module'] == 'trajectory_codec.author.reference_mdz_pipeline':
        return module.encode_candidate(x, clock, faces, epsilon, **common, **options)
    return module.encode_candidate(
        x,
        clock,
        faces,
        epsilon,
        profile=definition['profile'],
        author_commit=author['author_commit'],
        **common,
        **options,
    )


def decode_call(definition, authors, blob):
    if definition['module'] == 'trajectory_agent.mesh':
        from trajectory_codec.mesh import mesh_archive

        return mesh_archive.unpack_mesh(blob, threads=1, max_work_bytes=LIMITS['max_work_bytes'])
    module = importlib.import_module(definition['module'])
    return module.decode_archive(
        blob,
        binary=_author(definition, authors)['binary'],
        max_work_bytes=LIMITS['max_work_bytes'],
        wall_seconds=86,
    )


def load_source(sample):
    """Called after decoder timing, never by the source-free decode helper."""
    import numpy as np
    from benchmarks.cloth_mesh import _prepared_record

    checked = _prepared_record(sample)
    if checked['initial_bbox_diagonal'] != sample['initial_bbox_diagonal']:
        raise ValueError('Original complete-mesh D0 changed')
    return (
        np.load(sample['positions_path'], allow_pickle=False),
        np.load(sample['times_path'], allow_pickle=False),
        np.load(sample['triangles_path'], allow_pickle=False),
    )


def _tiny_native_warmup():
    """Execute only in the dedicated helper, never in an author worker."""
    from benchmarks.cloth_mesh import _warmup
    from trajectory_agent import mesh

    x, clock, faces = _warmup()
    mesh.encode_candidate(
        x,
        clock,
        faces,
        0.001,
        'greedy-mixed',
        dict(storage_layout='auto-bitplanes'),
        batch_tracks=128,
        max_work_bytes=LIMITS['max_work_bytes'],
    )
    from trajectory_codec.native import _temporal_kernels

    layer = None
    threads = 1
    if _temporal_kernels.NUMBA_AVAILABLE:
        import numba

        layer = numba.threading_layer()
        threads = numba.get_num_threads()
    return dict(
        status='pass', numba_threading_layer=layer, numba_threads=threads, **runtime.worker_usage()
    )


def common_warmup(log_path):
    """Seed the common disk cache without starting parent Numba threads.

    The helper inherits affinity, thread environment and the 768 MiB hard cap.
    It remains in the worker's process group for whole-group supervision. Its
    normal exit is mandatory; a timeout is a failed phase, never a warmup pass.
    """
    log_path = Path(log_path)
    started = time.monotonic()
    try:
        with log_path.open('w') as log:
            completed = subprocess.run(
                [sys.executable, '-m', 'benchmarks.unified', '--warmup-worker'],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=30,
                check=False,
            )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('Common native warmup helper exceeded 30 seconds') from error
    if completed.returncode != 0:
        raise RuntimeError(
            'Common native warmup helper exited abnormally: ' + str(completed.returncode)
        )
    if log_path.stat().st_size > 1 << 20:
        raise MemoryError('Warmup helper log exceeds 1 MiB')
    lines = log_path.read_text().splitlines()
    observed = json.loads(lines[-1]) if lines else None
    if (
        not isinstance(observed, dict)
        or observed.get('status') != 'pass'
        or observed.get('numba_threads') != 1
    ):
        raise ValueError('Warmup helper did not confirm one-thread successful execution')
    return dict(
        seconds=time.monotonic() - started,
        process_returncode=completed.returncode,
        observed=observed,
    )


def worker(request_path):
    runtime.install_limits(True, limits=LIMITS)
    if request_path.stat().st_size > 1 << 20:
        raise MemoryError('Worker request metadata exceeds 1 MiB')
    q = json.loads(request_path.read_text())
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    phase = 'preflight'
    result = {}
    try:
        if (
            q['definition'] != definitions().get(q['method'])
            or q['epsilon_ratio'] not in RATIOS
            or q['epsilon'] != q['sample']['initial_bbox_diagonal'] * q['epsilon_ratio']
        ):
            raise ValueError('Request differs from frozen method or tolerance')
        if source_hashes() != q['source_sha256'] or not unchanged(q['evidence_sha256']):
            raise ValueError('Frozen source/configuration/decoder changed')
        setup = time.perf_counter()
        importlib.import_module(q['definition']['module'])
        import numpy as np

        setup_seconds = time.perf_counter() - setup
        decode = lambda blob: decode_call(q['definition'], q['authors'], blob)
        from benchmarks.component_study import audit_record

        if q['phase'] == 'encode':
            phase = 'common-warmup'
            warm = time.perf_counter()
            warmup_report = common_warmup(folder / 'warmup-process.log')
            warm_seconds = time.perf_counter() - warm
            phase = 'source-preflight'
            x, clock, faces = load_source(q['sample'])
            audit = lambda record: audit_record(x, clock, record, q['epsilon'], faces=faces)
            reps = []
            first_metrics = None
            target = folder / 'archive.bin'
            for repeat in range(REPEATS):
                phase = f'verified-encode-{repeat}'
                gc.collect()
                blob, metrics, quality, seconds = verified_encode(
                    lambda: encode_call(
                        q['definition'], q['authors'], x, clock, faces, q['epsilon']
                    ),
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
                    warmup_report=warmup_report,
                )
                runtime.dump(folder / 'progress.json', result)
            # Detect source-file changes after the final accepted observation audit.
            from benchmarks.cloth_mesh import _prepared_record

            _prepared_record(q['sample'])
            result = dict(
                status='pass',
                complete_bytes=target.stat().st_size,
                archive_path=str(target),
                archive_sha256=runtime.sha(target),
                metrics=first_metrics,
                independent_audit=reps[0]['audit'],
                encode_repetitions=reps,
                encode_seconds=summary([r['verified_encode_seconds'] for r in reps]),
                stable_packet_hashes=len({r['archive_sha256'] for r in reps}) == 1,
                stable_complete_bytes=len({r['complete_bytes'] for r in reps}) == 1,
                setup_seconds=setup_seconds,
                warmup_seconds=warm_seconds,
                warmup_report=warmup_report,
            )
        elif q['phase'] == 'decode':
            phase = 'archive-preflight'
            path = Path(q['archive_path'])
            if (
                not path.is_file()
                or path.stat().st_size > 64 << 20
                or runtime.sha(path) != q['archive_sha256']
            ):
                raise ValueError('Stored complete archive changed')
            blob = path.read_bytes()
            phase = 'source-free-decode'
            # Source file paths are merely metadata until after all decoder timers.
            restored, reps, warmup = timed_decodes(blob, decode)
            phase = 'post-timing-source-audit'
            x, clock, faces = load_source(q['sample'])
            quality = audit_record(x, clock, restored, q['epsilon'], faces=faces)
            result = dict(
                status='pass',
                complete_bytes=len(blob),
                archive_sha256=q['archive_sha256'],
                independent_audit=quality,
                decode_repetitions=reps,
                decode_seconds=summary([r['decode_seconds'] for r in reps]),
                setup_seconds=setup_seconds,
                warmup_seconds=warmup['seconds'],
                warmup_decoded_sha256=warmup['decoded_sha256'],
                source_loaded_after_all_decode_timers=True,
            )
        else:
            raise ValueError('Unknown timing phase')
        if source_hashes() != q['source_sha256'] or not unchanged(q['evidence_sha256']):
            raise ValueError('Source/configuration/decoder changed during measurement')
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
        runtime.record_worker_result(result, contract_id=MESH_CONTRACT, phase=phase),
    )
    return 0 if result['status'] == 'pass' else 2


def validate_authors(config, methods):
    authors = config.get('authors')
    evidence = config.get('calibration_evidence_sha256')
    if not isinstance(authors, dict) or not isinstance(evidence, dict) or not evidence:
        raise ValueError('Pinned author identities and previous calibration evidence required')
    required = {d['author'] for d in methods.values() if 'author' in d}
    checked = {}
    files = dict(evidence)
    for family in sorted(required):
        item = authors[family]
        module = importlib.import_module(definitions()[family]['module'])
        if item.get('author_commit') != module.AUTHOR_COMMIT:
            raise ValueError('Author commit differs: ' + family)
        binary = Path(item['binary']).resolve(strict=True)
        if (
            not binary.is_file()
            or not os.access(binary, os.X_OK)
            or not 0 < binary.stat().st_size <= 64 << 20
        ):
            raise ValueError('Expected bounded executable: ' + family)
        deps = dict(item.get('decoder_files_sha256', {}))
        if str(binary) not in deps or deps[str(binary)] != runtime.sha(binary):
            raise ValueError('Unpinned executable: ' + family)
        if not unchanged(deps):
            raise ValueError('Author runtime dependency changed: ' + family)
        files.update(deps)
        checked[family] = dict(item, binary=str(binary))
    if not unchanged(files):
        raise ValueError('Previous calibration evidence changed')
    return checked, files


def _process_record(row):
    fields = (
        'status',
        'cpu_seconds',
        'max_individual_process_rss_mib',
        'process_wall_seconds',
        'process_returncode',
        'supervisor_timeout',
        'resource_measurement_missing_reason',
        'error_type',
        'error',
        'trial_id',
        'setup_seconds',
        'warmup_seconds',
        'warmup_report',
        'elapsed_seconds',
    )
    return {key: row.get(key) for key in fields if key in row}


def merge_case(encoding, decoding):
    """A failed timing/audit phase cannot contribute partial storage or latency."""
    keys = ('method', 'sample_id', 'epsilon_ratio', 'epsilon')
    row = {key: encoding[key] for key in keys}
    passed = (
        encoding.get('status') == 'pass'
        and decoding is not None
        and decoding.get('status') == 'pass'
    )
    row.update(
        status='pass' if passed else 'failed',
        complete_bytes=encoding['complete_bytes'] if passed else None,
        encode_process=_process_record(encoding),
        decode_process=_process_record(decoding) if decoding else None,
        encode_repetitions=encoding.get('encode_repetitions', []),
        decode_repetitions=decoding.get('decode_repetitions', []) if decoding else [],
    )
    for key in (
        'archive_path',
        'archive_sha256',
        'metrics',
        'stable_packet_hashes',
        'stable_complete_bytes',
        'encode_seconds',
    ):
        if key in encoding:
            row[key] = encoding[key]
    if passed:
        row.update(
            independent_audit=decoding['independent_audit'],
            decode_seconds=decoding['decode_seconds'],
            source_loaded_after_all_decode_timers=decoding.get(
                'source_loaded_after_all_decode_timers'
            ),
        )
        for key in ('selected_label', 'candidates'):
            if key in encoding.get('metrics', {}):
                row[key] = encoding['metrics'][key]
    else:
        row['failure_phase'] = 'encode' if encoding.get('status') != 'pass' else 'decode'
    return row


def hardware():
    model = None
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                model = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_model=model,
        affinity=sorted(os.sched_getaffinity(0)),
        thread_environment={
            name: os.environ.get(name)
            for name in (
                'OPENBLAS_NUM_THREADS',
                'OMP_NUM_THREADS',
                'MKL_NUM_THREADS',
                'NUMBA_NUM_THREADS',
                'NUMEXPR_NUM_THREADS',
                'OMP_THREAD_LIMIT',
                'NUMBA_THREADING_LAYER',
            )
        },
        runtime_versions={
            name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl')
        },
    )


def run(args):
    runtime.install_limits(limits=LIMITS, parent_cpu_seconds=300)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Unified study requires a new/empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.component_study import prepare_samples, snapshot

    manifest_path = args.data_manifest.resolve(strict=True)
    config_path = args.methods.resolve(strict=True)
    config = json.loads(config_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    methods = definitions()
    if args.methods_include:
        names = args.methods_include.split(',')
        if not names or len(names) != len(set(names)) or any(name not in methods for name in names):
            raise ValueError('Unknown/duplicate requested method')
        methods = {name: methods[name] for name in names}
    authors, evidence = validate_authors(config, methods)
    evidence.update(
        {str(manifest_path): runtime.sha(manifest_path), str(config_path): runtime.sha(config_path)}
    )
    samples = prepare_samples(manifest)
    sources = source_hashes()
    plan = [
        (sample, ratio, name)
        for sample in samples
        if sample['split'] == 'evaluation'
        for ratio in RATIOS
        for name in methods
    ]
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= len(plan):
            raise ValueError('Diagnostic case limit outside plan')
        plan = plan[: args.case_limit]
    # Rotate order per clip/bound to avoid always timing one engine first/last.
    ordered = []
    for i in range(0, len(plan), len(methods)):
        block = plan[i : i + len(methods)]
        rotation = (i // len(methods)) % len(block)
        ordered.extend(block[rotation:] + block[:rotation])
    plan = ordered
    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        samples=samples,
        methods=methods,
        authors=authors,
        limits=LIMITS,
        repeats=REPEATS,
        ratios=list(RATIOS),
        data_manifest_sha256=runtime.sha(manifest_path),
        methods_config_sha256=runtime.sha(config_path),
        source_sha256=sources,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
        evidence_sha256=evidence,
        hardware=hardware(),
        planned_cases=[dict(sample_id=s['id'], epsilon_ratio=r, method=m) for s, r, m in plan],
        diagnostic_subset=bool(args.methods_include or args.case_limit),
        normalization='epsilon=ratio*complete initial-mesh bbox diagonal D0, original coordinate units',
        observation_contract='Every original float32 XYZ/time/vertex; exact float64 clock and lossless original topology; strict coverage',
        byte_scope='Complete decodable archive, including clocks/topology/predictors/permutations/streams/settings/framing',
        timing_contract=dict(
            encode='Externally timed public encoder return plus common fresh decode and source-dtype original-position audit; includes all internal search/verification and failed portfolio attempts; file loading/hash checks and tiny common warmup excluded',
            decode='Separate worker, archive resident in memory, one unmeasured full decode then three timed complete decodes; source arrays first loaded after all decode timers; audit excluded',
            internal_phase_times='Diagnostics only; not used for comparisons',
            pooling='Sum of per-case medians; repetition totals/ranges are descriptive, not confidence intervals',
            startup='Imports/runtime setup, dedicated-child common warmup and whole worker CPU/wall reported separately; common warmup helper must exit normally within 30 seconds and records actual Numba threading layer; JIT cache shared on disk',
            input='Source arrays loaded fully into memory outside encoder timers, not memory mapped; complete source file hashes checked outside timers',
        ),
        scope='Existing already-seen 3 calibration / 6 evaluation cloth clips; fixed previous profiles, no retuning; this run evaluates the six complete fields only',
        selection='Four-member live MDZ portfolio: direct, lattice, Morton, Morton+lattice; no precomputed native witness, no replayed costs',
    )
    runtime.dump(out / 'protocol.json', protocol)
    evidence = dict(evidence)
    evidence[str(out / 'protocol.json')] = runtime.sha(out / 'protocol.json')
    evidence[str(out / 'measured-source.zip')] = runtime.sha(out / 'measured-source.zip')
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=runtime.identity(protocol),
        rows=[],
        expected_cases=len(plan),
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - started
        report['finished_cases'] = len(report['rows'])
        report['failed_cases'] = sum(r['status'] != 'pass' for r in report['rows'])
        runtime.dump(out / 'report.json', report)

    def phase_run(index, method, sample, ratio, phase, extra=None):
        if time.monotonic() - started + LIMITS['trial_wall_seconds'] > LIMITS['study_wall_seconds']:
            raise TimeoutError('Unified study cumulative wall deadline')
        if not unchanged(evidence) or source_hashes() != sources:
            raise ValueError('Frozen source/configuration/dependency changed')
        disk = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if disk + LIMITS['trial_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Unified study disk reserve exhausted')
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
            worker_module='benchmarks.unified',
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
                    raise TimeoutError('Heavy-job lock deadline')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for index, (sample, ratio, method) in enumerate(plan):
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
                row = merge_case(encoding, decoding)
                report['rows'].append(row)
                checkpoint()
                print(
                    json.dumps(
                        dict(
                            case=len(report['rows']),
                            expected=len(plan),
                            method=method,
                            sample=sample['id'],
                            ratio=ratio,
                            status=row['status'],
                            bytes=row['complete_bytes'],
                            encode=row.get('encode_seconds', {}).get('median'),
                            decode=row.get('decode_seconds', {}).get('median'),
                        )
                    ),
                    flush=True,
                )
        if source_hashes() != sources or not unchanged(evidence):
            raise ValueError('Final frozen source/configuration changed')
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
    for name in ('worker', 'data-manifest', 'methods', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--methods-include')
    parser.add_argument('--case-limit', type=int)
    parser.add_argument('--warmup-worker', action='store_true')
    args = parser.parse_args(argv)
    if args.warmup_worker:
        runtime.install_limits(True, limits=LIMITS)
        print(json.dumps(_tiny_native_warmup()), flush=True)
        return 0
    if args.worker:
        return worker(args.worker)
    if any(getattr(args, name) is None for name in ('data_manifest', 'methods', 'output_dir')):
        parser.error('Provide data manifest, pinned methods configuration and new output directory')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
