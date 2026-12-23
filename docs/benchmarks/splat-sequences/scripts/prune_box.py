#!/usr/bin/env python
"""A pruned copy of an exported scene: only the Gaussians that stay inside a room box at every frame.

The user asked for the floaters of the Neu3D scenes to be pruned with a box around the room. The box of a scene is
derived from its canonical Gaussians, not chosen by hand:

- the band: Gaussians whose canonical centre lies at 7 < z < 30 with opacity > 0.3 (z = 7 is the near plane of the
  time_interpolate renderer's floater box for these scenes, which dropped 0 < z < 7);
- per axis, the 0.5% and 99.5% quantiles of the band, widened by 2% of their range; z_min stays 7.

A row is kept when its position lies strictly inside the box at every frame.

With --open-back the box has no back face (z_max = infinity): the owner found a dark, see-through smudge on
sear_steak's blinds (22 December). The blinds are semi-transparent in the trained scene and Gaussians behind them,
which the back face cut, fill in their colour; hiding the back-face rows alone in the unpruned scene made the whole
smudge, hiding the near and side rows changed nothing there. Open-back copies go to exports-pruned-open/. The copy holds position.npy, rotvec.npy,
times.npy (and scale.npy and sh.npy, the SH over time, when present) of the kept rows in their original order, the PLY's vertices of the same rows,
kept_rows.npy (the original row of every kept row) and pruning.json, which accounts for the dropped rows and samples
separately. The original export is not changed.

Usage: python prune_box.py [--open-back] EXPORT_DIR OUTPUT_DIR
"""

import hashlib, json, os, sys

import numpy as np

sys.path.insert(0, '/media/disk2/repos/trajectory-encoder-agent-splats')
from trajectory_codec.splats import ply as plyfile  # noqa: E402

CHUNK = 2048
BAND = (7.0, 30.0)
OPACITY = 0.3
QUANTILES = (0.005, 0.995)
PAD = 0.02
FIELDS = ('position', 'rotvec', 'scale', 'sh')
PLY_TYPES = dict(char=1, uchar=1, int8=1, uint8=1, short=2, ushort=2, int16=2, uint16=2, int=4, uint=4, int32=4,
                 uint32=4, float=4, float32=4, double=8, float64=8)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def room_box(cloud):
    x = cloud['xyz'].astype(np.float64)
    a = 1 / (1 + np.exp(-cloud['opacity'].astype(np.float64)))
    band = (x[:, 2] > BAND[0]) & (x[:, 2] < BAND[1]) & (a > OPACITY)
    lo, hi = np.quantile(x[band], QUANTILES[0], 0), np.quantile(x[band], QUANTILES[1], 0)
    pad = PAD * (hi - lo)
    lo, hi = lo - pad, hi + pad
    lo[2] = BAND[0]
    return lo, hi, int(band.sum())


def kept_rows(position, lo, hi):
    n = position.shape[0]
    keep = np.zeros(n, bool)
    for a in range(0, n, CHUNK):
        c = np.asarray(position[a:a + CHUNK], np.float64)
        keep[a:a + CHUNK] = np.all((c > lo) & (c < hi), axis=(1, 2))
    return keep


def copy_rows(source, target, rows):
    src = np.load(source, mmap_mode='r')
    out = np.lib.format.open_memmap(target, mode='w+', dtype=src.dtype, shape=(len(rows),) + src.shape[1:])
    for a in range(0, len(rows), CHUNK):
        out[a:a + CHUNK] = src[rows[a:a + CHUNK]]
    out.flush()
    del out


def subset_ply(source, target, rows):
    """The vertices ``rows`` of a binary little-endian PLY with one vertex element of fixed-size records."""
    with open(source, 'rb') as f:
        header = []
        while True:
            line = f.readline()
            header.append(line)
            if line.strip() == b'end_header':
                break
        text = b''.join(header).decode('ascii')
        if 'format binary_little_endian 1.0' not in text:
            raise ValueError('not a binary little-endian PLY')
        elements = [l for l in text.splitlines() if l.startswith('element ')]
        if len(elements) != 1 or not elements[0].startswith('element vertex '):
            raise ValueError('expected one vertex element')
        count = int(elements[0].split()[2])
        size = sum(PLY_TYPES[l.split()[1]] for l in text.splitlines() if l.startswith('property '))
        if any(l.startswith('property list') for l in text.splitlines()):
            raise ValueError('list properties are not supported')
        body = np.frombuffer(f.read(count * size), np.uint8).reshape(count, size)
    new_header = text.replace(elements[0], 'element vertex %d' % len(rows)).encode('ascii')
    with open(target, 'wb') as f:
        f.write(new_header)
        f.write(np.ascontiguousarray(body[rows]).tobytes())


def main(export, output, open_back=False):
    export, output = os.path.abspath(export), os.path.abspath(output)
    manifest = json.load(open(os.path.join(export, 'manifest.json')))
    ply_path = manifest['sources']['point_cloud']['path']
    cloud = plyfile.read(ply_path)
    lo, hi, band = room_box(cloud)
    if open_back:
        hi[2] = np.inf
    position = np.load(os.path.join(export, 'position.npy'), mmap_mode='r')
    n, frames = position.shape[:2]
    if len(cloud['xyz']) != n:
        raise ValueError('the PLY and the export differ in rows')
    keep = kept_rows(position, lo, hi)
    rows = np.flatnonzero(keep)
    os.makedirs(output, exist_ok=False)
    for field in FIELDS:
        path = os.path.join(export, field + '.npy')
        if os.path.exists(path):
            copy_rows(path, os.path.join(output, field + '.npy'), rows)
    np.save(os.path.join(output, 'times.npy'), np.load(os.path.join(export, 'times.npy')))
    np.save(os.path.join(output, 'kept_rows.npy'), rows.astype(np.uint32))
    subset_ply(ply_path, os.path.join(output, 'point_cloud.ply'), rows)
    check = plyfile.read(os.path.join(output, 'point_cloud.ply'))
    if not np.array_equal(check['xyz'], cloud['xyz'][rows]):
        raise ValueError('the pruned PLY does not hold the kept rows')
    record = dict(
        rule='keep a row whose position lies strictly inside the room box at every frame'
             + (' (the box open at the back: no z maximum)' if open_back else ''),
        box=dict(min=lo.tolist(), max=[v if np.isfinite(v) else None for v in hi.tolist()], band_z=list(BAND), band_opacity=OPACITY, quantiles=list(QUANTILES),
                 pad=PAD, band_rows=band),
        rows=dict(source=int(n), kept=int(len(rows)), dropped=int(n - len(rows))),
        samples=dict(source=int(n * frames), kept=int(len(rows) * frames), dropped=int((n - len(rows)) * frames)),
        frames=int(frames),
        source=dict(export=export, ply=ply_path, ply_sha256=sha256(ply_path),
                    position_sha256=sha256(os.path.join(export, 'position.npy'))),
        reason='user request: prune the large floaters with a box around the room (Neu3D)'
               + ('; then: open its back face, which cut the Gaussians behind the blinds' if open_back else ''),
    )
    json.dump(record, open(os.path.join(output, 'pruning.json'), 'w'), indent=1)
    pruned = dict(manifest)
    pruned['sources'] = dict(manifest['sources'], point_cloud=dict(manifest['sources']['point_cloud'],
                                                                    path=os.path.join(output, 'point_cloud.ply')))
    pruned['pruning'] = 'pruning.json'
    json.dump(pruned, open(os.path.join(output, 'manifest.json'), 'w'), indent=1)
    print(json.dumps(dict(output=output, **record['rows'], box_min=record['box']['min'], box_max=record['box']['max'])))


if __name__ == '__main__':
    args = sys.argv[1:]
    open_back = '--open-back' in args
    main(*[a for a in args if a != '--open-back'], open_back=open_back)
