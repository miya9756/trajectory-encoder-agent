#!/usr/bin/env python
"""Bounds of half a pixel: the position bound projects to 0.5 px at the moving Gaussians, seen by the test camera.

The owner's choice (22 December), replacing 0.0005 x the first-frame 1%-99% diagonal: that rule let a far background
and floaters loosen the bound to 18-46 px on the Neu3D window scenes while D-NeRF sat at 0.25-0.49 px.

    eps_pos = 0.5 x median depth of the moving Gaussians / f_px

- the camera is the scene's first held-out camera (views.json, from scene_views.py); f_px = (H / 2) / tan(fovY / 2)
  with H the height the scene was trained at: 800 for D-NeRF, half the camera's image height for HyperNeRF interp,
  1014 for Neu3D;
- depth is a Gaussian's first-frame position along the camera's viewing axis (Gaussians behind the camera ignored);
- a Gaussian moves when its position leaves the half-bound ball around its first-frame position, the position part
  of the .tgs static rule; since that depends on eps_pos the bound is solved as a fixed point, starting from the old
  bound;
- the rotation bound keeps its rule, clip(eps_pos / (3 x p99 canonical max scale), 0.001, 0.05) rad, and a scale
  field's bound is eps_pos / 3, so a 3-sigma edge moves by at most eps_pos.

The Neu3D tri-plane scenes are measured on their pruned copies: exports-pruned-open (the room box open at the back,
prune_box.py --open-back) where it exists, else exports-pruned. An open-back copy's cache is bounds/<key>.open.npz.

Usage:
    python pixel_bounds.py measure EXPORT_DIR CACHE.npz     one pass over position.npy
    python pixel_bounds.py solve > bounds_px.json           every scene, from the caches
"""

import glob, json, math, os, sys

import numpy as np

ROOT = '/media/disk1/experiments/siggraph25-tea'
PIXELS = 0.5
CHUNK = 2048
ROT_CLIP = (0.001, 0.05)


def source_dir(key):
    for pruned in ('exports-pruned-open', 'exports-pruned'):
        path = os.path.join(ROOT, pruned, key)
        if os.path.isdir(path):
            return path
    return os.path.join(ROOT, 'exports', key)


def cache_path(key, src=None):
    src = src or source_dir(key)
    suffix = '.open' if '/exports-pruned-open/' in src else ''
    return os.path.join(ROOT, 'bounds', key + suffix + '.npz')


def measure(export, cache):
    pos = np.load(os.path.join(export, 'position.npy'), mmap_mode='r')
    n = pos.shape[0]
    d_max = np.empty(n, np.float32)
    p0 = np.empty((n, 3), np.float32)
    for a in range(0, n, CHUNK):
        c = np.asarray(pos[a:a + CHUNK], np.float64)
        p0[a:a + CHUNK] = c[:, 0]
        d_max[a:a + CHUNK] = np.linalg.norm(c - c[:, :1], axis=2).max(1)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, d_max=d_max, p0=p0, export=os.path.abspath(export), frames=pos.shape[1])


def height(key, manifest):
    kind = key.split('__')[0]
    if kind == 'dnerf':
        return 800.0
    if kind == 'neu3d':
        return 1014.0
    ds = manifest['sources']['dataset']
    first = json.load(open(os.path.join(ds, 'dataset.json')))['ids'][2::4][0]
    return json.load(open(os.path.join(ds, 'camera', first + '.json')))['image_size'][1] * 0.5


def solve():
    import sys as _s
    _s.path.insert(0, '/media/disk2/repos/trajectory-encoder-agent-splats')
    from trajectory_codec.splats import ply

    views = json.load(open(os.path.join(ROOT, 'views.json')))
    old = {j['id'].rsplit('/', 1)[0]: j['epsilon'] for j in json.load(open(os.path.join(ROOT, 'compress_jobs.json')))
           if j['id'].endswith('/position')}
    out = {}
    for manifest_path in sorted(glob.glob(os.path.join(ROOT, 'exports', '*', '*', 'manifest.json'))):
        group, scene = manifest_path.split('/')[-3:-1]
        key = group + '/' + scene
        src = source_dir(key)
        manifest = json.load(open(os.path.join(src, 'manifest.json')))
        c = np.load(cache_path(key, src))
        if os.path.abspath(str(c['export'])) != os.path.abspath(src):
            raise ValueError('%s: the cache measured %s, not %s' % (key, c['export'], src))
        d_max, p0 = c['d_max'].astype(np.float64), c['p0'].astype(np.float64)
        v = views[key]
        eye = np.asarray(v['eye'], np.float64)
        fwd = np.asarray(v['target'], np.float64) - eye
        fwd /= np.linalg.norm(fwd)
        h = height(key, manifest)
        f_px = (h / 2) / math.tan(math.radians(v['fovY']) / 2)
        depth = (p0 - eye) @ fwd
        eps = old[key]
        for iteration in range(1, 51):
            moving = d_max > eps / 2
            sel = moving & (depth > 0)
            if not sel.any():
                sel = depth > 0
            new = PIXELS * float(np.median(depth[sel])) / f_px
            done = abs(new - eps) <= 1e-9 * eps
            eps = new
            if done:
                break
        else:
            raise ValueError('%s: the bound did not settle' % key)
        moving = d_max > eps / 2
        cloud = ply.read(manifest['sources']['point_cloud']['path'])
        p99 = float(np.quantile(np.exp(cloud['scale'].astype(np.float64)).max(1), 0.99))
        rot = float(np.clip(eps / (3 * p99), *ROT_CLIP))
        epsilon = dict(position=eps, rotvec=rot)
        if os.path.exists(os.path.join(src, 'scale.npy')):
            epsilon['scale'] = eps / 3
        out[key] = dict(
            epsilon=epsilon, source=src, rows=int(len(d_max)), moving_rows=int(moving.sum()),
            median_moving_depth=float(np.median(depth[moving & (depth > 0)])) if (moving & (depth > 0)).any() else None,
            f_px=f_px, height=h, fov_y_degrees=v['fovY'], camera=v['source'], iterations=iteration,
            p99_canonical_max_scale=p99,
            old=dict(position=old[key], pixels=old[key] / eps * PIXELS),
        )
    json.dump(dict(rule='eps_pos = %.1f px x median moving depth / f_px at the first held-out camera' % PIXELS,
                   scenes=out), sys.stdout, indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'measure':
        measure(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'solve':
        solve()
    else:
        raise SystemExit(__doc__)
