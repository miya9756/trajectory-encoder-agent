"""Short bounded CPU training of the official GrowFields shared SIREN, then particle baking.

This is a locally trained reduced demo, not the paper checkpoint or paper-quality reproduction.
All sampled surface particles are seeded once at each organ's first observation.
"""

from __future__ import annotations
import os, resource, signal, time, sys, json, hashlib, re, argparse, subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--source', type=Path, required=True, help='Local GrowFields source checkout'
    )
    parser.add_argument(
        '--data',
        type=Path,
        required=True,
        help='Directory containing the nine selected maize_control_plant2 PLY scans',
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Fresh output directory for model, baked arrays and provenance',
    )
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--cpu-seconds', type=int, default=500)
    parser.add_argument('--wall-seconds', type=int, default=600)
    args = parser.parse_args()
    if (
        not 1 <= args.steps <= 5000
        or not 1 <= args.cpu_seconds <= 600
        or not 1 <= args.wall_seconds <= 630
    ):
        parser.error('Invalid bounded training request')
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['GROWFIELDS_DETERMINISTIC'] = '1'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, args.cpu_seconds))

    def deadline(signum, frame):
        raise TimeoutError('Training/bake wall budget exhausted')

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.wall_seconds)
    started = time.perf_counter()
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(args.source))
    from growfields.models.siren_dynamics import train_shared_continuous
    from growfields.models.integration import _integrate_segment

    print('Loaded official trainer', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'provenance.json').exists():
        raise ValueError('Use a fresh output directory')
    files = sorted(args.data.glob('*_maize_control_plant2_D*.ply'))
    if len(files) != 9:
        raise ValueError('Expected nine source scans')
    kind = {'double': '<f8', 'float': '<f4', 'int': '<i4', 'uchar': 'u1'}
    frames = []
    source_records = []
    for path in files:
        with path.open('rb') as f:
            props = []
            count = None
            for _ in range(64):
                line = f.readline().decode('ascii').strip()
                if line.startswith('element vertex '):
                    count = int(line.split()[-1])
                elif line.startswith('property '):
                    _, typ, name = line.split()
                    props.append((name, kind[typ]))
                elif line == 'end_header':
                    break
            else:
                raise ValueError('PLY header too long')
            if count != 10000:
                raise ValueError('Unexpected source count')
            a = np.fromfile(f, dtype=np.dtype(props), count=count)
            if len(a) != count or f.read(1):
                raise ValueError('PLY shape differs')
        xyz = np.column_stack([a[k] for k in ('x', 'y', 'z')])
        day = int(re.search(r'_D(\d+)\.ply$', path.name)[1])
        frames.append(dict(day=day, xyz=xyz, labels=a['organ_label'], tips=a['is_leaf_tip']))
        source_records.append(
            dict(
                filename=path.name,
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    frames.sort(key=lambda f: f['day'])
    organs = sorted(set(np.concatenate([f['labels'] for f in frames]).tolist()))
    rng = np.random.default_rng(20261102)
    organ_data = {}
    transforms = {}
    seed_infos = []
    all_seeds = []
    all_labels = []
    for oid in organs:
        observed = [f for f in frames if np.any(f['labels'] == oid)]
        world = [f['xyz'][f['labels'] == oid] for f in observed]
        center = world[0].mean(0)
        _, _, vt = np.linalg.svd(world[0] - center, full_matrices=False)
        # One fixed, deterministic birth-frame basis, not framewise matching.
        for row in range(3):
            pivot = np.argmax(np.abs(vt[row]))
            vt[row] *= 1 if vt[row, pivot] >= 0 else -1
        if np.linalg.det(vt) < 0:
            vt[-1] *= -1
        canonical = [(x - center) @ vt.T for x in world]
        concat = np.concatenate(canonical)
        minimum = concat.min(0)
        scale = float(np.max(concat.max(0) - minimum))
        if not scale > 0:
            raise ValueError('Degenerate organ')
        clouds = [
            torch.from_numpy(np.ascontiguousarray((x - minimum) / scale * 2 - 1, dtype=np.float32))[
                None
            ]
            for x in canonical
        ]
        days = [f['day'] for f in observed]
        if len(days) < 2:
            raise ValueError('Short observed organ cannot train')
        organ_data[oid] = dict(
            clouds=clouds,
            min_xyz=torch.tensor(minimum, dtype=torch.float32).view(1, 1, 3),
            scale=torch.tensor(scale, dtype=torch.float32).view(1, 1, 1),
            frame_days=days,
            full_day_range=(days[0], days[-1]),
        )
        count = min(512, len(world[0]))
        local_tip = np.flatnonzero(observed[0]['tips'][observed[0]['labels'] == oid] > 0)
        chosen = rng.choice(len(world[0]), count, replace=False)
        if len(local_tip) and local_tip[0] not in chosen:
            chosen[0] = local_tip[0]
        # Chosen is unique: replacing only a value with a previously absent tip.
        seed = (canonical[0][chosen] - minimum) / scale * 2 - 1
        offset = sum(len(x) for x in all_seeds)
        all_seeds.append(seed)
        all_labels.append(np.full(count, oid, np.int32))
        tip_row = (
            offset + int(np.flatnonzero(chosen == local_tip[0])[0]) if len(local_tip) else None
        )
        seed_infos.append(
            dict(
                organ=oid,
                row_start=offset,
                row_stop=offset + count,
                first_day=days[0],
                last_day=days[-1],
                birth_scan_points=len(world[0]),
                seed_scan_rows=chosen.tolist(),
                seeded_tip_row=tip_row,
            )
        )
        transforms[oid] = dict(center=center, rotation=vt, minimum=minimum, scale=scale)
    model_kwargs = dict(
        embed_dim=8,
        h_f=96,
        h_layers=2,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
        conditioning='concat',
    )
    train_kwargs = dict(
        n_steps=args.steps,
        lr=1e-4,
        lr_embed=1e-3,
        n_samples=768,
        organs_per_step=3,
        embed_reg_lambda=1e-4,
        use_multistep_loss=True,
        use_odeint=False,
        train_integration_steps=1,
        device='cpu',
        verbose=False,
        log_interval=100,
        use_wandb=False,
        **model_kwargs,
    )
    print(
        'TRAIN',
        json.dumps(
            dict(
                organs=organs, tracks=sum(map(len, all_seeds)), steps=args.steps, model=model_kwargs
            )
        ),
        flush=True,
    )
    torch.manual_seed(20261102)
    np.random.seed(20261102)
    train_start = time.perf_counter()
    model, loss_logs = train_shared_continuous(organ_data, **train_kwargs)
    train_seconds = time.perf_counter() - train_start
    print(
        'TRAINED',
        train_seconds,
        'loss first/last',
        loss_logs['total'][0],
        loss_logs['total'][-1],
        flush=True,
    )
    torch.save(
        dict(
            state_dict=model.state_dict(),
            model_kwargs=model_kwargs,
            organ_id_remap=model.organ_id_remap,
        ),
        args.output / 'local_growfields_state.pt',
    )
    times = np.linspace(0.0, 8.0, 97, dtype=np.float64)
    M = sum(map(len, all_seeds))
    X = np.full((M, len(times), 3), np.nan, np.float32)
    valid = np.zeros((M, len(times)), bool)
    organ_ids = np.concatenate(all_labels)
    with torch.no_grad():
        for info, seeds in zip(seed_infos, all_seeds):
            oid = info['organ']
            norm = transforms[oid]
            born = info['first_day']
            last = info['last_day']
            first_index = int(np.flatnonzero(times >= born)[0])
            last_index = int(np.flatnonzero(times <= last)[-1])
            span = last - born
            x = torch.tensor(seeds, dtype=torch.float32)

            def get_t_norm(index):
                return float((times[index] - born) / span)

            def get_dt(index):
                return float((times[index + 1] - times[index]) / span)

            for index in range(first_index, last_index + 1):
                if index > first_index:
                    x, _ = _integrate_segment(
                        model,
                        x,
                        index - 1,
                        index,
                        get_t_norm,
                        get_dt,
                        use_odeint=False,
                        use_adjoint=False,
                        organ_id=oid,
                        n_substeps=1,
                    )
                canonical = (x.numpy() + 1) * norm['scale'] / 2 + norm['minimum']
                world = canonical @ norm['rotation'] + norm['center']
                if not np.isfinite(world).all():
                    raise ValueError('Nonfinite neural bake')
                X[info['row_start'] : info['row_stop'], index] = world.astype(np.float32)
                valid[info['row_start'] : info['row_stop'], index] = True
    print('BAKED', X.shape, 'visible', int(valid.sum()), flush=True)
    fits = []
    tips = []
    for info, seeds in zip(seed_infos, all_seeds):
        oid = info['organ']
        norm = transforms[oid]
        birth_world = (seeds + 1) * norm['scale'] / 2 + norm['minimum']
        birth_world = birth_world @ norm['rotation'] + norm['center']
        for f in frames:
            if not info['first_day'] <= f['day'] <= info['last_day']:
                continue
            gt = f['xyz'][f['labels'] == oid]
            index = int(np.argmin(np.abs(times - f['day'])))
            pred = X[info['row_start'] : info['row_stop'], index].astype(np.float64)
            tree = cKDTree(gt)

            def cd(points):
                return float(
                    np.mean(tree.query(points, k=1)[0] ** 2)
                    + np.mean(cKDTree(points).query(gt, k=1)[0] ** 2)
                )

            fits.append(
                dict(
                    organ=oid,
                    day=f['day'],
                    static_birth_chamfer_sum_sq=cd(birth_world),
                    learned_chamfer_sum_sq=cd(pred),
                )
            )
            target_tip = f['xyz'][(f['labels'] == oid) & (f['tips'] > 0)]
            if len(target_tip) and info['seeded_tip_row'] is not None:
                p = X[info['seeded_tip_row'], index].astype(np.float64)
                seed_local = info['seeded_tip_row'] - info['row_start']
                tips.append(
                    dict(
                        organ=oid,
                        day=f['day'],
                        static_birth_tip_error=float(
                            np.linalg.norm(birth_world[seed_local] - target_tip[0])
                        ),
                        learned_tip_error=float(np.linalg.norm(p - target_tip[0])),
                    )
                )
    for name, array in [
        ('X.npy', X),
        ('times.npy', times),
        ('valid.npy', valid),
        ('organ_ids.npy', organ_ids),
    ]:
        np.save(args.output / name, array, allow_pickle=False)
    resource_info = resource.getrusage(resource.RUSAGE_SELF)
    codefiles = [
        'growfields/models/siren.py',
        'growfields/models/siren_dynamics.py',
        'growfields/models/integration.py',
        'growfields/utils/metrics.py',
        'growfields/pipeline/config.py',
    ]
    commit = subprocess.check_output(
        ['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True
    ).strip()
    report = dict(
        schema=1,
        status='complete',
        demo_kind='short locally trained reduced GrowFields shared-SIREN model; not an author checkpoint or paper-quality reproduction',
        sequence='maize_control_plant2',
        source_repository=str(args.source),
        source_commit=commit,
        trainer_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
        official_code_sha256={
            n: hashlib.sha256((args.source / n).read_bytes()).hexdigest() for n in codefiles
        },
        trainer='growfields.models.siren_dynamics.train_shared_continuous',
        integrator='growfields.models.integration._integrate_segment, fixed Euler',
        model_kwargs=model_kwargs,
        training_kwargs=train_kwargs,
        random_seed=20261102,
        training_seconds=train_seconds,
        total_seconds=time.perf_counter() - started,
        loss_first=loss_logs['total'][0],
        loss_last=loss_logs['total'][-1],
        loss_last100_mean=float(np.mean(loss_logs['total'][-100:])),
        shape=list(X.shape),
        visible_positions=int(valid.sum()),
        births=seed_infos,
        coordinate_units='original dataset coordinate units; consistent with mm but not explicitly calibrated in PLY metadata',
        unit_evidence={
            'url': 'https://www.research-collection.ethz.ch/server/api/core/bitstreams/f9202885-a045-4c43-bc5d-765ace0c563f/content',
            'archive_member': 'v2/README.md',
            'quote': 'Point coordinates, in the units of the original dataset. … the scale is consistent with millimetres.',
        },
        preprocessing='fixed per-organ PCA at first observation (same rigid basis for all days), then all-day per-organ bounding-box min/scalar normalization; differs from published framewise canonicalization pipeline',
        resource_controls=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),
            hard_address_space_bytes=4 << 30,
            cpu_seconds_limit=args.cpu_seconds,
            wall_seconds_limit=args.wall_seconds,
            device='cpu',
            peak_rss_bytes=resource_info.ru_maxrss * 1024,
            process_cpu_seconds=resource_info.ru_utime + resource_info.ru_stime,
        ),
        source_files=source_records,
        fit_quality=dict(
            scope='training-scans only; no held-out or paper-comparable reconstruction claim',
            mean_static_birth_chamfer_sum_sq=float(
                np.mean([f['static_birth_chamfer_sum_sq'] for f in fits])
            ),
            mean_learned_chamfer_sum_sq=float(np.mean([f['learned_chamfer_sum_sq'] for f in fits])),
            mean_static_birth_tip_error=float(np.mean([f['static_birth_tip_error'] for f in tips])),
            mean_learned_tip_error=float(np.mean([f['learned_tip_error'] for f in tips])),
            per_organ_day=fits,
            tip_errors=tips,
        ),
        artifact_sha256={
            n: hashlib.sha256((args.output / n).read_bytes()).hexdigest()
            for n in (
                'X.npy',
                'times.npy',
                'valid.npy',
                'organ_ids.npy',
                'local_growfields_state.pt',
            )
        },
    )
    report['normalization_transforms'] = {
        str(oid): {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in transform.items()}
        for oid, transform in transforms.items()
    }
    (args.output / 'provenance.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n'
    )
    (args.output / 'losses.json').write_text(json.dumps(loss_logs, allow_nan=False) + '\n')
    print(
        'COMPLETE',
        json.dumps(
            {
                k: report[k]
                for k in (
                    'shape',
                    'visible_positions',
                    'training_seconds',
                    'total_seconds',
                    'fit_quality',
                    'resource_controls',
                )
            }
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
