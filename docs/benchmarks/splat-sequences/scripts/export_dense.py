#!/usr/bin/env python
"""Export the dense per-frame attributes of one trained spline-field Gaussian scene of time_interpolate.

Runs in the old project's env (Gaussians4D) and only reads the old repository, the experiment folder and
the dataset's small JSON/listing files: no image is opened and no Scene is built. Gaussians are evaluated
in chunks over all frames and every attribute is written as a C-order track-major float32 .npy:

  times.npy        (F,)        float64 frame times, as the training loaders compute them
  position.npy     (N, F, 3)   xyz + d_position
  rotation.npy     (N, F, 4)   normalize(_rotation + d_rotation), (w, x, y, z), the witness
  rotvec.npy       (N, F, 3)   the same rotation as a rotation vector, unwrapped over time per track
  scale.npy        (N, F, 3)   get_scaling + d_scale            (only if the model deforms scale)
  sh.npy           (N, F, 16, 3) get_features + d_shs           (only with --with-sh and if deformed)
  manifest.json    sources, hashes, settings, checks and timings

Usage: python export_dense.py --repo R --experiment E --dataset D --kind {dnerf,neu3d,hyper} --out O
"""

import argparse, hashlib, json, math, os, platform, subprocess, sys, time

import numpy as np

HOST_BUFFER_BYTES = 512 << 20
GPU_BLOCK_BYTES = 12 << 30  # the A6000 has 48 GB; one block of Gaussians x all frames stays on the GPU


def sha256_file(path, block=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def frame_times(dataset, kind):
    """Frame times exactly as the old loaders compute them, plus which of them the model trained on."""
    if kind == 'dnerf':
        split = {}
        for s in ('train', 'val', 'test'):
            p = os.path.join(dataset, f'transforms_{s}.json')
            if os.path.exists(p):
                split[s] = {float(fr['time']) for fr in json.load(open(p))['frames']}
        times = np.array(sorted(set().union(*split.values())), np.float64)
        trained = np.isin(times, sorted(split['train']))
        rule = 'union of frame["time"] in transforms_{train,val,test}.json'
    elif kind == 'neu3d':
        counts = 300
        cams = sorted(d for d in os.listdir(dataset) if d.startswith('cam') and os.path.isdir(os.path.join(dataset, d)))
        for c in cams:
            n = len(os.listdir(os.path.join(dataset, c, 'images')))
            if n < counts:
                raise SystemExit(f'{c} has {n} frames, fewer than {counts}')
        times = np.arange(counts, dtype=np.float64) / counts
        trained = np.ones(counts, bool)
        rule = 'f_idx / 300 for f_idx in 0..299 (Neural3DLoader.load_camera_infos)'
    elif kind == 'hyper':
        if os.path.basename(os.path.dirname(dataset.rstrip('/'))) != 'interp':
            raise SystemExit('only the interp split is supported')
        meta = json.load(open(os.path.join(dataset, 'metadata.json')))
        ids = json.load(open(os.path.join(dataset, 'dataset.json')))['ids']
        selected = ids[::4] + ids[2::4]
        max_time = max(meta[i]['time_id'] for i in selected)
        all_ids = sorted({meta[i]['time_id'] for i in ids if meta[i]['time_id'] <= max_time})
        times = np.array(all_ids, np.float64) / max_time
        sel = {meta[i]['time_id'] for i in selected}
        trained = np.array([t in sel for t in all_ids])
        rule = ('time_id / max(time_id of ids[::4] + ids[2::4]) for every time_id of dataset.json ids '
                'up to that maximum (readNerfiesCameras, interp)')
    else:
        raise SystemExit(kind)
    if len(np.unique(times)) != len(times) or times.min() < 0 or times.max() > 1:
        raise SystemExit('frame times must be distinct and within [0, 1]')
    return times, trained, rule


def rotvec_unwrapped(q, prev):
    """Unit quaternions (n, 4) as (w, x, y, z) -> rotation vectors (n, 3) in float64, choosing for each track
    the representative a * (theta + 2 pi k) closest to the previous frame's vector (None for the first frame)."""
    q = q.astype(np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(q[:, :1] < 0, -q, q)
    w, v = q[:, 0], q[:, 1:]
    s = np.linalg.norm(v, axis=1)
    theta = 2.0 * np.arctan2(s, w)  # in [0, pi] since w >= 0
    small = s <= 1e-12
    axis = v / np.where(small, 1.0, s)[:, None]
    r = axis * theta[:, None]
    r[small] = 2.0 * v[small] / w[small, None]
    if prev is None:
        return r
    k = np.rint(((axis * prev).sum(1) - theta) / (2.0 * math.pi))
    k[small] = 0.0
    out = axis * (theta + 2.0 * math.pi * k)[:, None]
    out[small] = r[small]
    return out


class NpyWriter:
    """Sequential .npy writer with a running SHA-256 of the complete file."""

    def __init__(self, path, shape):
        self.path, self.shape = path, shape
        self.f = open(path, 'wb')
        self.h = hashlib.sha256()
        header = {'descr': '<f4', 'fortran_order': False, 'shape': tuple(shape)}
        import io
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, header)
        self._write(buf.getvalue())
        self.rows = 0

    def _write(self, data):
        self.f.write(data)
        self.h.update(data)

    def write_rows(self, array):
        a = np.ascontiguousarray(array, dtype='<f4')
        assert a.shape[1:] == tuple(self.shape[1:])
        self._write(a.tobytes())
        self.rows += a.shape[0]

    def close(self):
        assert self.rows == self.shape[0], (self.path, self.rows, self.shape)
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        return dict(file=os.path.basename(self.path), shape=list(self.shape), dtype='float32',
                    bytes=os.path.getsize(self.path), sha256=self.h.hexdigest())


class ChunkGaussian:
    """The only field get_deformation reads from a Gaussian model."""

    def __init__(self, xyz):
        self._xyz = xyz

    @property
    def get_xyz(self):
        return self._xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--experiment', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--kind', required=True, choices=['dnerf', 'neu3d', 'hyper'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--with-sh', action='store_true')
    a = ap.parse_args()

    started = time.time()
    repo, exp, out = map(os.path.abspath, (a.repo, a.experiment, a.out))
    if os.path.exists(os.path.join(out, 'manifest.json')):
        raise SystemExit(f'{out} already has a manifest; refusing to overwrite')
    os.makedirs(out, exist_ok=True)

    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    import yaml
    hp_path = os.path.join(exp, 'hyperparameters.yaml')
    hp = yaml.safe_load(open(hp_path))
    iters = sorted(int(d.split('_')[-1]) for d in os.listdir(os.path.join(exp, 'deformation')) if d.startswith('iteration_'))
    iteration = iters[-1]
    ply = os.path.join(exp, 'point_cloud', f'iteration_{iteration}', 'point_cloud.ply')
    ckpt = os.path.join(exp, 'deformation', f'iteration_{iteration}', 'ckpt.pth')
    # The repository's config files changed after some runs (hand1-dense-v2 lost deform_scale), so the model is
    # built from the DeformationModelParams saved beside the experiment; the strict weight load checks it.
    saved = {k: v for k, v in hp['DeformationModelParams'].items() if k != 'deform_config_path'}
    repo_cfg = os.path.join(repo, hp['DeformationModelParams']['deform_config_path'])
    repo_cfg_values = yaml.safe_load(open(repo_cfg)) if os.path.exists(repo_cfg) else {}
    differs_from_repo = sorted(k for k, v in repo_cfg_values.items() if saved.get(k) != v)
    missing_in_repo = sorted(k for k in saved if k not in repo_cfg_values)
    cfg = os.path.join(out, 'deform_config.saved.yaml')
    with open(cfg, 'w') as f:
        yaml.safe_dump(saved, f, sort_keys=True)
    cfg_rel = cfg

    times, trained, time_rule = frame_times(a.dataset, a.kind)
    np.save(os.path.join(out, 'times.npy'), times)

    sys.path.insert(0, repo)
    os.chdir(repo)
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, DeformationModelParams, DeformationOptimizationParams
    from gaussians.abs_gaussian_model import GaussianModel
    from deformation_fields.spline_mlp import SplineFieldMLP
    from deformation_fields.spline_grid import SplineFieldGrid

    p = ArgumentParser()
    g_mp, _, d_mp, d_op = ModelParams(p), PipelineParams(p), DeformationModelParams(p), DeformationOptimizationParams(p)
    args = p.parse_args(['-s', a.dataset, '-m', exp, '--deform_config_path', cfg_rel])
    mp, dmp, dop = g_mp.extract(args), d_mp.extract(args), d_op.extract(args)

    gs = GaussianModel(sh_degree=3)
    gs.load_ply(ply)
    n = int(gs.get_xyz.shape[0])
    name = dmp.model_name
    state = torch.load(ckpt, map_location='cpu')
    if name in ('sf_resfields', 'sf_mlp'):
        deform = SplineFieldMLP(exp, dmp, dop, num_time_intervals=dmp.num_time_intervals)
    elif name in ('sf_tri_axes', 'sf_tri_planes'):
        # The trained bounds are buffers of the checkpoint; load_weights replaces these placeholders.
        deform = SplineFieldGrid(exp, dmp, dop, num_time_intervals=dmp.num_time_intervals,
                                 xyz_min=np.full(3, -1.0, np.float32), xyz_max=np.full(3, 1.0, np.float32))
    else:
        raise SystemExit(f'unsupported model {name}')
    deform.load_weights(iteration)
    aabb = {k: v.tolist() for k, v in state.items() if k.endswith('aabb_min') or k.endswith('aabb_max')}
    if name.startswith('sf_tri'):
        live = {k: v.detach().cpu().tolist() for k, v in deform.motion_network.state_dict().items() if k in aabb}
        if not aabb or live != aabb:
            raise SystemExit('grid bounds were not restored from the checkpoint')
    del state

    flags = dict(cal_perturb_loss=False, cal_knn_velocity_loss=False, cal_knn_rot_velocity_loss=False,
                 perturb_vel_loss=False, cal_acceleration_loss=False)
    deformed = dict(position=bool(dmp.deform_position), rotation=bool(dmp.deform_rotation),
                    scale=bool(dmp.deform_scale), opacity=bool(dmp.deform_opacity), sh=bool(dmp.deform_shs))
    if deformed['opacity']:
        raise SystemExit('opacity deformation is not exported yet')
    if not (deformed['position'] and deformed['rotation']):
        raise SystemExit('expected position and rotation deformation')
    F = len(times)
    dims = dict(position=3, rotation=4, rotvec=3)
    if deformed['scale']:
        dims['scale'] = 3
    if deformed['sh'] and a.with_sh:
        dims['sh'] = 48
    per_track = F * sum(dims.values()) * 4
    chunk = max(1, min(n, HOST_BUFFER_BYTES // per_track))
    writers = {k: NpyWriter(os.path.join(out, f'{k}.npy'),
                            (n, F, 16, 3) if k == 'sh' else (n, F, d)) for k, d in dims.items()}

    xyz_all = gs.get_xyz.detach()
    rot_all = gs._rotation.detach()
    scale_all = gs.get_scaling.detach()
    feat_all = gs.get_features.detach() if 'sh' in dims else None

    def evaluate(sl, t):
        d = deform.get_deformation(ChunkGaussian(xyz_all[sl]), float(t), None, **flags)
        res = dict(position=xyz_all[sl] + d['d_position'],
                   rotation=gs.rotation_activation(rot_all[sl] + d['d_rotation']))
        if 'scale' in dims:
            res['scale'] = scale_all[sl] + d['d_scale']
        if 'sh' in dims:
            res['sh'] = feat_all[sl] + d['d_shs']
        return res

    first_frame = np.empty((n, 3), np.float32)
    last_frame = np.empty((n, 3), np.float32)
    rv_max_jump = 0.0
    t_eval = 0.0
    gpu_per_track = F * sum(d for k, d in dims.items() if k != 'rotvec') * 4
    block = max(1, min(n, GPU_BLOCK_BYTES // gpu_per_track))
    with torch.no_grad():
        for bs in range(0, n, block):
            be = min(n, bs + block)
            # One network call per frame for a whole block of Gaussians, frame-major on the GPU.
            gbufs = {k: torch.empty((F, be - bs, 16, 3) if k == 'sh' else (F, be - bs, d), device='cuda')
                     for k, d in dims.items() if k != 'rotvec'}
            t1 = time.time()
            for k, t in enumerate(times):
                for key, val in evaluate(slice(bs, be), t).items():
                    gbufs[key][k] = val.reshape(gbufs[key][k].shape)
            torch.cuda.synchronize()
            t_eval += time.time() - t1
            # Bounded host memory: copy, unwrap and write track-major rows one host chunk at a time.
            for s in range(bs, be, chunk):
                e = min(be, s + chunk)
                fm = {key: g[:, s - bs:e - bs].cpu().numpy() for key, g in gbufs.items()}
                rv = np.empty((F, e - s, 3), np.float32)
                prev = None
                for k in range(F):
                    r = rotvec_unwrapped(fm['rotation'][k], prev)
                    if prev is not None:
                        rv_max_jump = max(rv_max_jump, float(np.linalg.norm(r - prev, axis=1).max()))
                    rv[k] = r
                    prev = r
                fm['rotvec'] = rv
                first_frame[s:e] = fm['position'][0]
                last_frame[s:e] = fm['position'][F - 1]
                for key, w in writers.items():
                    w.write_rows(fm[key].swapaxes(0, 1))
                del fm, rv
                print(json.dumps(dict(phase='export', tracks=e, of=n)), flush=True)
            del gbufs
            torch.cuda.empty_cache()

        # Chunking must not change a Gaussian's result: recompute the first and last frame for all Gaussians.
        check = {0: first_frame, F - 1: last_frame}
        chunk_diff = 0.0
        for k, kept in check.items():
            full = evaluate(slice(None), times[k])['position'].cpu().numpy()
            chunk_diff = max(chunk_diff, float(np.abs(full - kept).max()))
        torch.cuda.synchronize()

    arrays = {k: w.close() for k, w in writers.items()}
    if chunk_diff > 1e-5:
        raise SystemExit(f'chunked and full evaluation differ by {chunk_diff}')

    lo, hi = first_frame.min(0), first_frame.max(0)
    q01, q99 = np.quantile(first_frame, 0.01, axis=0), np.quantile(first_frame, 0.99, axis=0)
    scales0 = scale_all.max(dim=1).values.cpu().numpy()

    def git(*cmd):
        return subprocess.run(['git', '-C', repo, *cmd], capture_output=True, text=True).stdout.rstrip('\n')

    manifest = dict(
        schema=1,
        scene=os.path.basename(exp.rstrip('/')),
        kind=a.kind,
        model=name,
        iteration=iteration,
        num_time_intervals=int(dmp.num_time_intervals),
        gaussians=n,
        frames=F,
        deformed=deformed,
        exported=sorted(dims),
        sh_deformed_but_not_exported=deformed['sh'] and 'sh' not in dims,
        times=dict(file='times.npy', rule=time_rule, trained_frames=int(trained.sum()),
                   trained_mask=trained.astype(int).tolist(), sha256=sha256_file(os.path.join(out, 'times.npy'))),
        arrays=arrays,
        conventions=dict(rotation='unit quaternion (w, x, y, z) = normalize(_rotation + d_rotation)',
                         rotvec='log map of rotation, representative a*(theta + 2*pi*k) nearest the previous frame',
                         position='get_xyz + d_position, model coordinates',
                         order='rows in point_cloud.ply order; every Gaussian kept, no floater pruning'),
        first_frame=dict(bbox_min=lo.tolist(), bbox_max=hi.tolist(), diagonal=float(np.linalg.norm(hi - lo)),
                         q01=q01.tolist(), q99=q99.tolist(), robust_diagonal=float(np.linalg.norm(q99 - q01))),
        canonical_max_scale=dict(median=float(np.median(scales0)), p99=float(np.quantile(scales0, 0.99))),
        checks=dict(chunked_vs_full_max_abs_position=chunk_diff, rotvec_max_step=rv_max_jump,
                    grid_bounds_from_checkpoint=aabb if name.startswith('sf_tri') else None),
        sources=dict(
            experiment=exp, dataset=os.path.abspath(a.dataset),
            point_cloud=dict(path=ply, sha256=sha256_file(ply)),
            checkpoint=dict(path=ckpt, sha256=sha256_file(ckpt)),
            deform_config=dict(path=cfg, sha256=sha256_file(cfg), built_from='hyperparameters.yaml DeformationModelParams',
                               repo_file=repo_cfg, repo_file_sha256=sha256_file(repo_cfg) if os.path.exists(repo_cfg) else None,
                               repo_file_values_that_differ=differs_from_repo,
                               keys_absent_from_repo_file=missing_in_repo),
            hyperparameters=dict(path=hp_path, sha256=sha256_file(hp_path)),
            repo=dict(path=repo, commit=git('rev-parse', 'HEAD'), dirty_files=git('status', '--porcelain').splitlines()),
            export_script=dict(path=os.path.abspath(__file__), sha256=sha256_file(os.path.abspath(__file__))),
        ),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         gpu=torch.cuda.get_device_name(0), host=platform.node()),
        cost=dict(seconds=round(time.time() - started, 2), eval_seconds=round(t_eval, 2), chunk_tracks=chunk,
                  gpu_block_tracks=block,
                  gpu_peak_mib=int(torch.cuda.max_memory_allocated() >> 20)),
    )
    tmp = os.path.join(out, 'manifest.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, os.path.join(out, 'manifest.json'))
    print(json.dumps(dict(status='complete', out=out, gaussians=n, frames=F, seconds=manifest['cost']['seconds'],
                          eval_seconds=manifest['cost']['eval_seconds'])), flush=True)


if __name__ == '__main__':
    main()
