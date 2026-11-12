"""Frozen, resource-capped comparison of grouped trajectory compression.

Run from a checkout. Prepared real datasets stay local. Every packet is freshly
reconstructed and checked at retained original samples; coverage loss is never
counted as reconstruction success for the dropped source observations.
"""

from __future__ import annotations
import argparse, hashlib, json, os, resource, signal, time, sys, importlib.metadata
from pathlib import Path

PROFILES = {
    'ablation': (
        ('delta', 'delta', {}),
        ('sparse', 'greedy-mixed', {}),
        ('sparse-layout', 'greedy-mixed', {'storage_layout': 'auto'}),
        ('grouped-motion', 'grouped-sparse', {'storage_layout': 'auto', 'ordering_mode': 'motion'}),
        ('grouped-plas', 'grouped-sparse', {'storage_layout': 'auto', 'ordering_mode': 'plas'}),
        ('rigid-motion', 'rigid-groups', {'ordering': 'motion'}),
        ('rigid-plas', 'rigid-groups', {'ordering': 'plas'}),
    ),
    'quality': (
        ('delta', 'delta', {}),
        ('old-auto', 'auto-spatiotemporal', {}),
        ('new-auto', 'auto-grouped', {}),
        ('grouped-plas', 'grouped-sparse', {'storage_layout': 'auto', 'ordering_mode': 'plas'}),
        (
            'drop5-plas',
            'grouped-sparse',
            {'storage_layout': 'auto', 'ordering_mode': 'plas', 'drop_fraction': 0.05},
        ),
    ),
}


def hashes():
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path('trajectory_codec').rglob('*.py'))
    }


def run(args):
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.native import hybrid_common as common
    from benchmarks.spatiotemporal.datasets import load_cases, Case

    config = dict(
        schema=1,
        split=args.split,
        profile=args.profile,
        profiles=PROFILES[args.profile],
        batch_tracks=args.batch_tracks,
        error_budgets='0.5 pixel / 0.01 meter; synthetic 0.005 units',
        code_sha256=hashes(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_manifest_sha256=hashlib.sha256(
            (args.data_dir / 'manifest.json').read_bytes()
        ).hexdigest(),
    )
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    report = dict(
        schema=1,
        status='running',
        frozen_config=config,
        frozen_config_sha256=digest,
        environment=dict(
            python=sys.version,
            packages={
                n: importlib.metadata.version(n)
                for n in ('numpy', 'numba', 'zstandard', 'threadpoolctl')
            },
            cpu_model=next(
                (
                    line.split(':', 1)[1].strip()
                    for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')
                ),
                'unknown',
            ),
        ),
        resource_controls=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            threads=1,
            blas_threads=1,
            hard_address_space_bytes=2 << 30,
            cpu_seconds=args.cpu_seconds,
            wall_seconds=args.wall_seconds,
            packet_work_bytes=256 << 20,
        ),
        rows=[],
        single_timed_pass=True,
        time_scope='Encode includes configured search/internal checks; fresh decode/audit/loading and warmup separate.',
        quality_scope='No samples dropped in strict rows. Drop5 rows constrain error only on retained original samples.',
        holdout_scope='Re-evaluation of the previous frozen holdout; not newly unseen data.',
    )

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    save()
    warm = time.perf_counter()
    t = np.arange(10, dtype=np.float64)
    x = np.zeros((8, 10, 3), np.float32)
    v = np.ones((8, 10), bool)
    for method, options in [
        ('greedy-mixed', {'storage_layout': 'auto'}),
        ('grouped-sparse', {'ordering_mode': 'plas', 'storage_layout': 'auto'}),
        ('rigid-groups', {'group_counts': (1,)}),
        ('auto-spatiotemporal', {}),
    ]:
        b = api.encode(x, t, v, 0.005, method=method, threads=1, **options)
        api.decode(b)
    report['warmup_seconds'] = time.perf_counter() - warm
    if args.split == 'synthetic':
        rng = np.random.default_rng(441)
        T = 80
        M = 128
        t = np.cumsum(rng.uniform(0.8, 1.2, T))
        u = (t - t[0]) / (t[-1] - t[0])
        seed = rng.uniform(-2, 2, (M, 3))
        cases = []
        for label, groups, deform in [
            ('rigid', 1, False),
            ('three-rigid-groups', 3, False),
            ('rigid-plus-sparse-deformation', 1, True),
            ('independent-noise', 1, 'noise'),
        ]:
            group = np.arange(M) % groups
            x = np.empty((M, T, 3), np.float64)
            for k in range(groups):
                a = (k + 1) * u * 0.8
                c = np.cos(a)
                s = np.sin(a)
                R = np.zeros((T, 3, 3))
                R[:, 0, 0] = c
                R[:, 0, 1] = -s
                R[:, 1, 0] = s
                R[:, 1, 1] = c
                R[:, 2, 2] = 1
                ids = np.flatnonzero(group == k)
                x[ids] = np.einsum('tij,nj->nti', R, seed[ids]) + np.c_[
                    u * (k + 1), 0.2 * u * u, np.sin(u * 2)
                ][:, None, :].transpose(1, 0, 2)
            if deform is True:
                x[:, :, 0] += rng.uniform(-0.03, 0.03, (M, 1)) * u[None, :] ** 3
            if deform == 'noise':
                x += rng.normal(0, 0.08, x.shape)
            v = np.ones((M, T), bool)
            v[::7, 20:30] = False
            v[0] = False
            x = x.astype(np.float32)
            x[~v] = np.nan
            cases.append(
                Case(
                    'synthetic-' + label,
                    x,
                    t.copy(),
                    v,
                    'units',
                    (0.001, 0.005, 0.01),
                    'synthetic',
                    'synthetic',
                    {'generator_seed': 441, 'case': label},
                )
            )
    else:
        cases = load_cases(args.data_dir, args.split)
    started = time.perf_counter()
    for ci, case in enumerate(cases):
        if args.max_cases and ci >= args.max_cases:
            break
        for label, method, options in PROFILES[args.profile]:
            row = dict(
                case=case.name,
                dataset=case.dataset,
                units=case.units,
                shape=list(case.X.shape),
                epsilon=float(case.tolerances[1]),
                label=label,
                method=method,
                options=options,
                packets=0,
                encoded_bytes=0,
                encode_seconds=0.0,
                decode_seconds=0.0,
                source_visible_samples=int(case.valid.sum()),
                retained_visible_samples=0,
                source_nonempty_tracks=int(case.valid.any(axis=1).sum()),
                retained_nonempty_tracks=0,
                max_error=0.0,
                squared_error_sum=0.0,
                selected_codecs={},
                selected_models={},
                top_level_temporal_control_vectors=0,
                top_level_temporal_packets=0,
                zero_residual_tracks=0,
                full_coverage=True,
                passed=True,
            )
            for first in range(0, len(case.X), args.batch_tracks):
                if time.perf_counter() - started > args.wall_seconds:
                    raise TimeoutError('Benchmark wall budget exhausted')
                x = case.X[first : first + args.batch_tracks]
                v = case.valid[first : first + args.batch_tracks]
                t = case.times
                stamp = time.perf_counter()
                b = api.encode(
                    x, t, v, row['epsilon'], method=method, threads=1, verify=False, **options
                )
                row['encode_seconds'] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                d = api.decode(b, threads=1)
                row['decode_seconds'] += time.perf_counter() - stamp
                kept = np.ones(len(x), bool) if d.retained_tracks is None else d.retained_tracks
                expected = v & kept[:, None]
                assert np.array_equal(d.times, t) and np.array_equal(d.valid, expected)
                assert np.all(np.isnan(d.positions[~expected]))
                a = api.audit(x, d.positions, expected, row['epsilon'])
                assert a['passed']
                assert np.count_nonzero(~kept) <= int(
                    np.floor(options.get('drop_fraction', 0) * v.any(axis=1).sum())
                )
                row['retained_visible_samples'] += int(expected.sum())
                row['retained_nonempty_tracks'] += int((expected.any(axis=1)).sum())
                row['max_error'] = max(row['max_error'], a['max_error'])
                row['squared_error_sum'] += a['rms_error'] ** 2 * a['visible_samples']
                row['full_coverage'] &= bool(np.all(kept))
                row['encoded_bytes'] += len(b)
                row['packets'] += 1
                aa, mm = container.unpack(b, max_bytes=256 << 20)
                if mm['method'] == 'coverage-subset':
                    aa, mm = container.unpack(aa['inner_packet'].tobytes(), max_bytes=256 << 20)
                name = mm['method']
                row['selected_codecs'][name] = row['selected_codecs'].get(name, 0) + 1
                det = mm['details']
                if det.get('format') == 'polynomial-runs':
                    spec = det.get('storage_layout', {})
                    row['top_level_temporal_control_vectors'] += spec.get(
                        'controls_shape', aa['controls'].shape
                    )[0]
                    row['top_level_temporal_packets'] += 1
                for name, count in det.get('stats', {}).get('selected', {}).items():
                    row['selected_models'][name] = row['selected_models'].get(name, 0) + count
                row['zero_residual_tracks'] += det.get('stats', {}).get('zero_tracks', 0)
            row['rms_error'] = float(
                np.sqrt(row['squared_error_sum'] / max(1, row['retained_visible_samples']))
            )
            row['track_coverage'] = row['retained_nonempty_tracks'] / max(
                1, row['source_nonempty_tracks']
            )
            row['sample_coverage'] = row['retained_visible_samples'] / max(
                1, row['source_visible_samples']
            )
            report['rows'].append(row)
            save()
            print(
                case.dataset,
                label,
                row['encoded_bytes'],
                round(row['encode_seconds'], 3),
                round(row['track_coverage'], 4),
                flush=True,
            )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    report.update(
        status='complete',
        all_retained_audits_passed=True,
        total_wall_seconds=time.perf_counter() - started,
        process_peak_rss_bytes=usage.ru_maxrss * 1024,
        total_cpu_seconds=usage.ru_utime + usage.ru_stime,
        code_end_sha256=hashes(),
    )
    report['code_unchanged'] = report['code_end_sha256'] == config['code_sha256']
    assert report['code_unchanged']
    save()
    print('COMPLETE', report['total_wall_seconds'], report['process_peak_rss_bytes'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=('calibration', 'heldout', 'synthetic'), required=True)
    p.add_argument('--profile', choices=PROFILES, default='quality')
    p.add_argument(
        '--cpu', type=int, default=None, help='one allowed CPU for affinity; default first allowed'
    )
    p.add_argument('--batch-tracks', type=int, default=128)
    p.add_argument('--max-cases', type=int, default=0)
    p.add_argument('--cpu-seconds', type=int, default=900)
    p.add_argument('--wall-seconds', type=int, default=950)
    a = p.parse_args()
    if (
        not 1 <= a.batch_tracks <= 256
        or not 1 <= a.cpu_seconds <= 1800
        or not 1 <= a.wall_seconds <= 1800
    ):
        raise ValueError('Invalid benchmark resource bounds')
    for k in (
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'OMP_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'NUMBA_NUM_THREADS',
    ):
        os.environ[k] = '1'
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[0] if a.cpu is None else a.cpu
    if cpu not in allowed:
        raise ValueError('Requested CPU is not in the allowed affinity set')
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_seconds, a.cpu_seconds + 5))
    signal.alarm(a.wall_seconds)
    run(a)


if __name__ == '__main__':
    main()
