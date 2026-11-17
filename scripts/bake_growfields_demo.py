"""Bake the GrowFields browser demo: measured codec choice, .btrj bundles and report.json.

This is the only caller of ``browser_codec.pack_browser_archive`` outside tests;
``build_growfields_demo.py`` then assembles the page from its outputs.

The distortion reference is the neural model's baked float32 positions, not
unobserved botanical ground truth. Browser and native containers count their
own complete bytes, and optional comparison-reference delivery stays separate.
"""

from __future__ import annotations
import argparse, hashlib, json, math, os, resource, signal, struct, subprocess, sys, tempfile, time
from pathlib import Path

# Run from the repository root: python scripts/bake_growfields_demo.py ...
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROFILES = (
    ('lossless', 'raw-zstd', {}),
    ('delta', 'delta', {}),
    ('delta2', 'delta2', {}),
    ('temporal', 'greedy-mixed', {'storage_layout': 'auto'}),
    ('grouped-motion', 'grouped-sparse', {'storage_layout': 'auto', 'ordering_mode': 'motion'}),
    ('grouped-plas', 'grouped-sparse', {'storage_layout': 'auto', 'ordering_mode': 'plas'}),
    ('affine', 'affine-field', {}),
    ('rigid', 'rigid-groups', {}),
)
MAGIC = b'TRCSTREAM1\n'
U64 = struct.Struct('<Q')


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def native_archive(packets, shape, dtype, batch_tracks):
    header = json.dumps(
        dict(version=1, shape=list(shape), dtype=dtype, batch_tracks=batch_tracks),
        separators=(',', ':'),
    ).encode()
    return MAGIC + U64.pack(len(header)) + header + b''.join(U64.pack(len(p)) + p for p in packets)


def source_code_hashes(root):
    from trajectory_agent.selection import _source_fingerprints

    result = _source_fingerprints()
    for name in (
        'trajectory_agent/browser_codec.py',
        'trajectory_agent/web/growfields/codec.js',
        'scripts/bake_growfields_demo.py',
    ):
        result[name] = fingerprint(root / name)
    return result


def audit_js(bundle, source, times, valid, organ_ids, root, output_dir, epsilon):
    """Run the actual browser decoder, then audit its entire saved output fresh."""
    import numpy as np
    from trajectory_codec import api

    node = __import__('shutil').which('node')
    if not node:
        raise RuntimeError('Node is required to audit the browser decoder')
    script = r'''
import fs from 'node:fs';
const dir=process.argv[1],source=fs.readFileSync(process.argv[2],'utf8');
const {decodeBrowser}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const b=fs.readFileSync(dir+'/input.btrj');
const d=await decodeBrowser(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
for(const [name,array] of [['positions.f32',d.positions],['times.f64',d.times],['valid.u8',d.valid],['organs.i32',d.organIds]])fs.writeFileSync(dir+'/'+name,Buffer.from(array.buffer,array.byteOffset,array.byteLength));
console.log(JSON.stringify({shape:d.shape,compressed_bytes:d.compressedBytes,packet_methods:d.packetMethods,full_coverage:d.metadata.full_coverage}));
'''
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='growfields-js-audit-') as name:
        d = Path(name)
        (d / 'input.btrj').write_bytes(bundle)
        r = subprocess.run(
            [
                node,
                '--jitless',
                '--no-expose-wasm',
                '--max-old-space-size=256',
                '--input-type=module',
                '-e',
                script,
                str(d),
                str(root / 'trajectory_agent/web/growfields/codec.js'),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env=dict(os.environ, NODE_NO_WARNINGS='1'),
        )
        if r.returncode:
            raise ValueError('Browser JS decoder failed: ' + r.stderr[-500:])
        meta = json.loads(r.stdout)
        positions = np.fromfile(d / 'positions.f32', dtype='<f4').reshape(meta['shape'])
        vv = np.fromfile(d / 'valid.u8', dtype='u1').astype(bool).reshape(valid.shape)
        tt = np.fromfile(d / 'times.f64', dtype='<f8')
        org = np.fromfile(d / 'organs.i32', dtype='<i4')
        if (
            positions.shape != source.shape
            or not np.array_equal(vv, valid)
            or not np.array_equal(tt, times)
            or not np.array_equal(org, organ_ids)
            or not np.isnan(positions[~valid]).all()
        ):
            raise ValueError('Browser JS changed source identity, masks, timestamps or organs')
        measured = api.audit(source, positions, valid, epsilon)
        if not measured['passed']:
            raise ValueError('Browser JS source-sample error exceeds epsilon')
        return dict(
            measured,
            seconds=time.perf_counter() - started,
            all_tracks_and_sample_times_preserved=True,
            original_organ_labels_preserved=True,
            decoder='same codec.js ES module with real DecompressionStream(gzip)',
            shape=list(positions.shape),
            browser_bytes=len(bundle),
            dtype='float32',
        )


def run(args):
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_agent.browser_codec import pack_browser_archive, SUPPORTED_METHODS

    root = Path.cwd()
    directory = args.data_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        name: directory / name
        for name in ('X.npy', 'times.npy', 'valid.npy', 'organ_ids.npy', 'provenance.json')
    }
    identities = {
        name: dict(path=str(p), sha256=fingerprint(p), bytes=p.stat().st_size)
        for name, p in paths.items()
    }
    X = np.load(paths['X.npy'], allow_pickle=False, mmap_mode='r')
    times = np.load(paths['times.npy'], allow_pickle=False)
    valid = np.load(paths['valid.npy'], allow_pickle=False, mmap_mode='r')
    organs = np.load(paths['organ_ids.npy'], allow_pickle=False)
    if (
        X.ndim != 3
        or X.shape[2] != 3
        or X.dtype != np.float32
        or not 1 <= X.shape[1] <= 4096
        or X.nbytes > 64 << 20
        or valid.shape != X.shape[:2]
        or valid.dtype != bool
        or organs.shape != (len(X),)
        or organs.dtype.kind not in 'iu'
    ):
        raise ValueError(
            'Expected a bounded float32 XYZ bake with boolean visibility and organ IDs'
        )
    if np.any(organs < 0) or np.any(organs > np.iinfo(np.uint32).max):
        raise ValueError('Organ labels exceed static uint32 storage')
    api._inputs(X, times, valid)
    provenance = json.loads(paths['provenance.json'].read_text())
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    raw_bytes = int(X.nbytes + valid.nbytes + times.nbytes + organs.size * 4)
    raw_visible_bytes = int(valid.sum()) * 3 * 4 + int(
        valid.nbytes + times.nbytes + organs.size * 4
    )
    labels_bytes = int(organs.size * 4)
    before = source_code_hashes(root)
    started = time.perf_counter()
    report = dict(
        schema=1,
        status='running',
        sequence_name='maize_control_plant2 — local GrowFields rollout',
        description='Actual baked particles from the official shared GrowFields model locally trained on released plant data.',
        training_status='Short locally trained model, not a released paper checkpoint or reproduction of paper accuracy.',
        coordinate_unit='source units (~mm)',
        time_unit='day',
        up_axis='z',
        provenance_note='Compression is audited against this model bake; neural reconstruction error against real plants is separate.',
        measurement_note='One timed pass; all finite candidates encode the same full field. No tracks, timestamps or organs are dropped.',
        data_shape=list(X.shape),
        visible_positions=int(valid.sum()),
        total_positions=int(valid.size),
        source_dtype='float32',
        source_files=identities,
        provenance=provenance,
        raw=dict(
            dense_coordinate_bytes=int(X.nbytes),
            visibility_bytes=int(valid.nbytes),
            timestamp_bytes=int(times.nbytes),
            static_organ_bytes=labels_bytes,
            total_bytes=raw_bytes,
            visible_only_packed_total_bytes=raw_visible_bytes,
        ),
        resource_controls=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            threads=1,
            blas_threads=1,
            hard_address_space_bytes=2 << 30,
            packet_work_bytes=256 << 20,
            cpu_seconds=args.cpu_seconds,
            wall_seconds=args.wall_seconds,
            batch_tracks=args.batch_tracks,
        ),
        profiles=[dict(label=l, method=m, options=o) for l, m, o in PROFILES],
        candidates=[],
        source_code_sha256=before,
        selection_scope='Measured finite full-field candidates, not a global compression optimum',
        browser_scope='Gzip canonical integer deltas or spline controls; same numerical records as native codec, with genuine JS reconstruction.',
        reference_scope='Optional raw browser reference is separate comparison delivery, excluded from standalone compressed-payload savings.',
    )

    def save():
        report['elapsed_seconds'] = time.perf_counter() - started
        report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    save()
    states = {}
    browser_meta = dict(
        coordinate_unit=report['coordinate_unit'],
        time_unit=report['time_unit'],
        up_axis=report['up_axis'],
        training_status=report['training_status'],
        source_reference='local official-model bake',
        organ_identity='one stable organ label per source particle',
    )
    for label, method, options in PROFILES:
        row = dict(
            label=label,
            method=method,
            options=options,
            passed=True,
            packets=0,
            encode_seconds=0.0,
            decode_seconds=0.0,
            audit_seconds=0.0,
            browser_export_seconds=0.0,
            max_error=0.0,
            squared_error_sum=0.0,
            visible_positions=0,
            full_coverage=True,
            native_archive_bytes=None,
            native_with_static_labels_bytes=None,
            browser_bytes=None,
        )
        packets = []
        try:
            for first in range(0, len(X), args.batch_tracks):
                x = np.asarray(X[first : first + args.batch_tracks])
                v = np.asarray(valid[first : first + args.batch_tracks])
                stamp = time.perf_counter()
                p = api.encode(
                    x,
                    times,
                    v,
                    args.epsilon,
                    method=method,
                    threads=1,
                    max_work_bytes=256 << 20,
                    verify=False,
                    **options,
                )
                row['encode_seconds'] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                d = api.decode(p, threads=1, max_work_bytes=256 << 20)
                row['decode_seconds'] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                if (
                    d.positions.dtype != x.dtype
                    or not np.array_equal(d.times, times)
                    or not np.array_equal(d.valid, v)
                    or d.retained_tracks is not None
                    or not np.isnan(d.positions[~v]).all()
                ):
                    raise ValueError('Native packet source identity/coverage audit failed')
                audit = api.audit(x, d.positions, v, args.epsilon)
                if not audit['passed']:
                    raise ValueError('Native packet original-sample error exceeds epsilon')
                row['audit_seconds'] += time.perf_counter() - stamp
                row['max_error'] = max(row['max_error'], audit['max_error'])
                row['squared_error_sum'] += audit['rms_error'] ** 2 * audit['visible_samples']
                row['visible_positions'] += audit['visible_samples']
                row['packets'] += 1
                packets.append(p)
            native = native_archive(packets, X.shape, X.dtype.str, args.batch_tracks)
            row['native_archive_bytes'] = len(native)
            row['native_with_static_labels_bytes'] = len(native) + labels_bytes
            row['native_packet_bytes'] = sum(map(len, packets))
            row['rms_error'] = math.sqrt(
                row['squared_error_sum'] / max(1, row['visible_positions'])
            )
            browser = None
            if all(
                container.packet_info(p)['metadata']['method'] in SUPPORTED_METHODS for p in packets
            ):
                stamp = time.perf_counter()
                browser = pack_browser_archive(packets, organ_ids=organs, metadata=browser_meta)
                row['browser_export_seconds'] = time.perf_counter() - stamp
                row['browser_bytes'] = len(browser)
            states[label] = dict(native=native, browser=browser, packets=packets)
        except TimeoutError:
            raise
        except (ValueError, MemoryError, TypeError, OverflowError) as exc:
            row['passed'] = False
            row['failure'] = dict(type=type(exc).__name__, message=str(exc)[:500])
            row['rms_error'] = None
        report['candidates'].append(row)
        save()
        print(
            label,
            'PASS' if row['passed'] else 'FAIL',
            row['native_with_static_labels_bytes'],
            row['browser_bytes'],
            round(row['encode_seconds'], 3),
            flush=True,
        )
    eligible = [r for r in report['candidates'] if r['passed'] and r['browser_bytes'] is not None]
    if not eligible:
        raise ValueError('No complete browser-compatible candidate passed')
    winner = min(eligible, key=lambda r: r['browser_bytes'])
    state = states[winner['label']]
    native_winner = min(
        (r for r in report['candidates'] if r['passed']),
        key=lambda r: r['native_with_static_labels_bytes'],
    )
    raw_state = states.get('lossless')
    if raw_state is None or raw_state['browser'] is None:
        raise ValueError('Lossless browser reference did not complete')
    (out / 'growth.btrj').write_bytes(state['browser'])
    (out / 'reference.btrj').write_bytes(raw_state['browser'])
    (out / 'selected.trc').write_bytes(state['native'])
    (out / 'organ_ids.u32').write_bytes(np.asarray(organs, dtype='<u4').tobytes())
    browser_audit = audit_js(state['browser'], X, times, valid, organs, root, out, args.epsilon)
    if source_code_hashes(root) != before:
        raise ValueError('Encoder/decoder source changed during the study')
    if any(fingerprint(p) != identities[name]['sha256'] for name, p in paths.items()):
        raise ValueError('Bake files changed during the study')
    report.update(
        status='complete',
        source_code_end_sha256=source_code_hashes(root),
        source_code_unchanged=True,
        browser_selected_label=winner['label'],
        native_best_label=native_winner['label'],
        browser_audit=browser_audit,
        metrics=dict(
            raw_bytes=raw_bytes,
            raw_coordinate_bytes=int(X.nbytes),
            visible_only_raw_bytes=raw_visible_bytes,
            native_bytes=winner['native_with_static_labels_bytes'],
            native_archive_bytes=winner['native_archive_bytes'],
            static_organ_bytes=labels_bytes,
            browser_bytes=winner['browser_bytes'],
            reference_bytes=len(raw_state['browser']),
            lossless_native_bytes=next(
                r['native_with_static_labels_bytes']
                for r in report['candidates']
                if r['label'] == 'lossless'
            ),
            epsilon=args.epsilon,
            max_error=browser_audit['max_error'],
            rms_error=browser_audit['rms_error'],
            full_coverage=True,
            audit_passed=True,
            method=winner['method'],
            label=winner['label'],
            encode_seconds=winner['encode_seconds'],
            browser_export_seconds=winner['browser_export_seconds'],
            raw_to_native_ratio=raw_bytes / winner['native_with_static_labels_bytes'],
            raw_to_browser_ratio=raw_bytes / winner['browser_bytes'],
            all_family_best_native_bytes=native_winner['native_with_static_labels_bytes'],
            all_family_best_method=native_winner['method'],
            all_family_best_label=native_winner['label'],
        ),
        output_sha256={
            name: fingerprint(out / name)
            for name in ('growth.btrj', 'reference.btrj', 'selected.trc', 'organ_ids.u32')
        },
    )
    save()
    print('COMPLETE', json.dumps(report['metrics']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--epsilon', type=float, default=0.5)
    p.add_argument('--batch-tracks', type=int, default=128)
    p.add_argument('--cpu-seconds', type=int, default=300)
    p.add_argument('--wall-seconds', type=int, default=360)
    a = p.parse_args()
    if (
        not 0 < a.epsilon < 1e10
        or not 1 <= a.batch_tracks <= 128
        or not 1 <= a.cpu_seconds <= 600
        or not 1 <= a.wall_seconds <= 900
    ):
        p.error('Invalid error/resource limits')
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'NUMBA_NUM_THREADS',
    ):
        os.environ[key] = '1'
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {14 if 14 in allowed else allowed[0]})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_seconds, a.cpu_seconds + 5))

    def expired(signum, frame):
        raise TimeoutError('GrowFields codec study deadline exhausted')

    signal.signal(signal.SIGALRM, expired)
    signal.signal(signal.SIGXCPU, expired)
    signal.alarm(a.wall_seconds)
    try:
        run(a)
    except (ValueError, MemoryError, TimeoutError, OSError) as exc:
        print('growfields_bake: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
