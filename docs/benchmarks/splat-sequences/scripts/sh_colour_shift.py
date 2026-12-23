#!/usr/bin/env python
"""How far the displayed colour of a .tgs file with a moving base colour departs from the trained model's, and why.

The file moves the SH DC within its bound and holds SH degrees 1 to 3 at their time mean, coded in the palette (a
k-means codebook every .tgs file uses for those degrees). For every Gaussian and frame four displayed colours are
formed, each clamped to [0, 1] as a renderer shows it:
  model    the model's SH at that frame (sh.npy of the export the file was encoded from);
  held     the model's DC at that frame, degrees 1 to 3 at their exact time mean;
  bounded  the file's decoded DC, degrees 1 to 3 at their exact time mean;
  file     the file's decoded DC and its palette entry: what the viewer shows.
and four shifts in 1/255, each the largest over the three channels: hold (model - held: what holding degrees 1 to 3
still costs), dc (held - bounded: the base colour's bound), palette (bounded - file: the palette's coding, which the
files of scenes with fixed SH have as well) and total (model - file). Each is measured in two sets of directions: the
worst of 64 directions on a Fibonacci sphere, and the direction from the scene's opening camera (views.json, the
viewer's first view) to the Gaussian at that frame. Reported over all Gaussian-frame samples (median, p90, p99, max),
for the worst direction also over Gaussians (each Gaussian's largest shift), and the share of samples above 4, 8 and
16 /255. Opacity is not weighed in: a faint Gaussian counts as much as an opaque one.

Two passes, so that sh.npy (up to 53 GB) is read once and in order: the file's DC is decoded block by block into a
frame-major scratch array beside the file (frames, Gaussians, 3; deleted at the end), then the model and the positions
are read a chunk of Gaussians at a time with every frame.

Usage: python sh_colour_shift.py TGS EXPORT_DIR [TEA_DIR]
"""
import json, os, sys, time

import numpy as np

tgs, export = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else '/media/disk2/repos/trajectory-encoder-agent-splats')
from trajectory_codec.splats import archive  # noqa: E402

exec(open(os.path.join(os.path.dirname(__file__), 'sh_motion.py')).read().split('rng = np.random')[0])  # basis()
SH_C0 = 0.28209479177387814
CHUNK_BYTES = 12 << 20  # of sh.npy per chunk of Gaussians
BINS = np.linspace(0, 256, 256 * 40 + 1)  # 1/40 of a level

k = np.arange(64) + 0.5
phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / 64
dirs = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
Y = basis(dirs).astype(np.float32)  # [64, 16]
assert abs(Y[0, 0] - SH_C0) < 1e-6

started = time.time()
blob = open(tgs, 'rb').read()
index, start = archive.read(blob)
if 'dc' not in index['epsilon']:
    raise SystemExit('the file has no dc field')
ref = archive.reference(blob, index, start)
order, S, n, F = ref['order'], index['static_rows'], index['rows'], index['frames']
back = np.argsort(order)
a = ref['attributes']
sh = np.load(os.path.join(export, 'sh.npy'), mmap_mode='r')
K = sh.shape[2]
if sh.shape != (n, F, K, 3) or a['rest'].shape[1:] != (3, K - 1):
    raise SystemExit('the export and the file differ: %s vs %s' % (sh.shape, (n, F) + a['rest'].shape[1:]))
YR = np.ascontiguousarray(Y[:, 1:K].T)  # [K - 1, 64]
held = a['rest'][back].astype(np.float32) @ YR  # [n, 3, 64]: the held part of the file's colour, every frame

# Pass 1: the file's DC, frame-major, original order.
scratch = tgs + '.dc-frames.tmp.npy'
dcf = np.lib.format.open_memmap(scratch, mode='w+', dtype=np.float32, shape=(F, n, 3))
try:
    for block, decoded in archive.iter_blocks(blob, index, start):
        t0, t1 = block['start'], block['stop']
        slab = np.empty((t1 - t0, n, 3), np.float32)
        slab[:, order[S:]] = decoded['dc'].transpose(1, 0, 2)
        if S:
            slab[:, order[:S]] = ref['static_dc'][None]
        dcf[t0:t1] = slab
    dcf.flush()
    decoded_seconds = time.time() - started

    # Pass 2: the model and the positions a chunk of Gaussians at a time, every frame.
    position = np.load(os.path.join(export, 'position.npy'), mmap_mode='r')
    key = os.path.basename(os.path.dirname(os.path.abspath(tgs))) + '/' + os.path.basename(tgs)[:-4]
    views = os.environ.get('SHIFT_VIEWS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'views.json')
    eye = np.asarray(json.load(open(views))[key]['eye'], np.float64)
    NAMES = ('hold', 'dc', 'palette', 'total')
    hist = {(w, m): np.zeros(len(BINS) - 1, np.int64) for w in ('worst', 'camera') for m in NAMES}
    top = {k_: 0.0 for k_ in hist}
    row_max = {m: np.zeros(n, np.float32) for m in ('hold', 'total')}
    dc_err = 0.0
    step = max(1, CHUNK_BYTES // (F * K * 3 * 4))

    def add(where, name, shift, r0=None):
        hist[where, name] += np.histogram(np.minimum(shift, 255.999), BINS)[0]
        top[where, name] = max(top[where, name], float(shift.max()))
        if r0 is not None and name in row_max:
            row_max[name][r0:r0 + len(shift)] = shift.max(1)

    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        src = np.asarray(sh[r0:r1], np.float32)  # [k, F, K, 3]
        dec = np.asarray(dcf[:, r0:r1], np.float32).transpose(1, 0, 2)  # [k, F, 3]
        dc_err = max(dc_err, float(np.linalg.norm(dec.astype(np.float64) - src[:, :, 0], axis=-1).max()))
        mean = src[:, :, 1:, :].astype(np.float64).mean(1).astype(np.float32)  # [k, K - 1, 3]
        palette = a['rest'][back[r0:r1]].astype(np.float32)  # [k, 3, K - 1]
        # The worst of 64 directions: [k, F, 3, 64].
        rest_model = np.swapaxes(src[:, :, 1:, :], 2, 3) @ YR
        rest_mean = (np.swapaxes(mean, 1, 2) @ YR)[:, None]  # [k, 1, 3, 64]
        rest_file = held[r0:r1, None]
        dcm, dcd = SH_C0 * src[:, :, 0, :, None] + 0.5, SH_C0 * dec[..., None] + 0.5
        colours = dict(model=np.clip(rest_model + dcm, 0, 1), held=np.clip(rest_mean + dcm, 0, 1),
                       bounded=np.clip(rest_mean + dcd, 0, 1), file=np.clip(rest_file + dcd, 0, 1))
        del rest_model
        for name, (x, y) in dict(hold=('model', 'held'), dc=('held', 'bounded'), palette=('bounded', 'file'),
                                 total=('model', 'file')).items():
            add('worst', name, np.abs(colours[x] - colours[y]).max(axis=(2, 3)) * 255, r0)
        del colours
        # From the opening camera: one direction per Gaussian and frame.
        d = np.asarray(position[r0:r1], np.float64) - eye
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        Yc = basis(d.reshape(-1, 3)).reshape(r1 - r0, F, 16)[:, :, :K].astype(np.float32)  # [k, F, K]
        rm = np.einsum('kfc,kfch->kfh', Yc[:, :, 1:], src[:, :, 1:, :])
        rmean = np.einsum('kfc,kch->kfh', Yc[:, :, 1:], mean)
        rfile = np.einsum('kfc,khc->kfh', Yc[:, :, 1:], palette)
        dcm, dcd = SH_C0 * src[:, :, 0, :] + 0.5, SH_C0 * dec + 0.5
        colours = dict(model=np.clip(rm + dcm, 0, 1), held=np.clip(rmean + dcm, 0, 1),
                       bounded=np.clip(rmean + dcd, 0, 1), file=np.clip(rfile + dcd, 0, 1))
        for name, (x, y) in dict(hold=('model', 'held'), dc=('held', 'bounded'), palette=('bounded', 'file'),
                                 total=('model', 'file')).items():
            add('camera', name, np.abs(colours[x] - colours[y]).max(axis=2) * 255)
finally:
    del dcf
    os.remove(scratch)


def quantile(h, q):
    c = np.cumsum(h)
    return round(float(BINS[np.searchsorted(c, q * c[-1]) + 1]), 3)


samples = int(hist['worst', 'total'].sum())
assert samples == n * F and all(int(h.sum()) == samples for h in hist.values())
if os.environ.get('SHIFT_ROWS'):
    np.savez(os.environ['SHIFT_ROWS'], **row_max)
summary = lambda h, t: dict(median=quantile(h, 0.5), p90=quantile(h, 0.9), p99=quantile(h, 0.99), max=round(t, 3),
                            above={str(v): round(float(h[BINS[:-1] >= v].sum() / samples), 5) for v in (4, 8, 16)})
out = dict(
    file=os.path.abspath(tgs), export=os.path.abspath(export), key=key, eye=eye.tolist(), rows=int(n), frames=int(F),
    samples=samples, rule='SH DC moving within epsilon.dc, SH degrees 1-3 held at the time mean in a palette',
    epsilon_dc=index['epsilon']['dc'], dc_max_error=dc_err, dc_within_bound=dc_err <= index['epsilon']['dc'],
    shift_255={w: {m: summary(hist[w, m], top[w, m]) for m in NAMES} for w in ('worst', 'camera')},
    gaussian_worst_shift_255={m: {q: round(float(np.quantile(row_max[m], x)), 3) for q, x in
                                  (('median', 0.5), ('p90', 0.9), ('p99', 0.99))} for m in row_max},
    directions=dict(worst='64 on a Fibonacci sphere', camera='from views.json eye to the Gaussian'),
    opacity_weighted=False, seconds=round(time.time() - started, 1), decode_seconds=round(decoded_seconds, 1),
)
print(json.dumps(out))
