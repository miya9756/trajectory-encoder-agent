#!/usr/bin/env python3
"""Pack GrowFields dense-interpolation PLYs into compact per-plant binaries for the web page.

Input : <interp_root>/<sequence>/predicted/<sequence>_D<day>_F<idx>.ply  (written by
        growfields/scripts/generate_interpolation.py)
Output: <out_dir>/<sequence>.bin.gz  +  <out_dir>/garden.json

Per plant the binary is, little endian:
    static  : N x 4 uint8   (organ slot | leaf-tip flag << 7, birth frame, last frame or 255, random)
    frames  : F x N x 4 uint16, x y z temporally delta-coded (frame 0 raw, then differences
              mod 65536) and quantised to the plant's bounding box, w = octahedral normal
              (2 x 8 bit). Stored as two byte planes, all low bytes then all high bytes,
              which is what lets gzip find the redundancy.
"""
import gzip
import json
import os
import re
import sys

import numpy as np
from plyfile import PlyData


def oct_encode(n):
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    n = n / np.maximum(np.abs(n).sum(axis=1, keepdims=True), 1e-9)
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    neg = z < 0
    ox = np.where(neg, (1 - np.abs(y)) * np.where(x >= 0, 1.0, -1.0), x)
    oy = np.where(neg, (1 - np.abs(x)) * np.where(y >= 0, 1.0, -1.0), y)
    u = np.clip(np.round((ox * 0.5 + 0.5) * 255), 0, 255).astype(np.uint16)
    v = np.clip(np.round((oy * 0.5 + 0.5) * 255), 0, 255).astype(np.uint16)
    return u * 256 + v


def load_frames(pred_dir):
    files = []
    for fn in os.listdir(pred_dir):
        m = re.match(r".*_D([0-9.]+)_F(\d+)\.ply$", fn)
        if m:
            files.append((int(m.group(2)), float(m.group(1)), fn))
    files.sort()
    frames = []
    for idx, day, fn in files:
        v = PlyData.read(os.path.join(pred_dir, fn))["vertex"].data
        names = v.dtype.names
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        if "nx" in names:
            nrm = np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(np.float64)
        else:
            nrm = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(xyz), 1))
        lab = np.asarray(v["organ_label"]).astype(np.int64)
        tip = np.asarray(v["is_leaf_tip"]).astype(np.uint8) if "is_leaf_tip" in names else np.zeros(len(xyz), np.uint8)
        frames.append(dict(day=day, xyz=xyz, nrm=nrm, lab=lab, tip=tip))
    return frames


def pack_plant(seq, pred_dir, out_dir, n_interp, rng):
    frames = load_frames(pred_dir)
    F = len(frames)
    if F < 2:
        raise RuntimeError(f"{seq}: only {F} frames")
    organ_ids = sorted({int(l) for fr in frames for l in np.unique(fr["lab"])})
    step = n_interp + 1

    organs = []
    for oid in organ_ids:
        present = [i for i, fr in enumerate(frames) if np.any(fr["lab"] == oid)]
        counts = {int((frames[i]["lab"] == oid).sum()) for i in present}
        if len(counts) != 1:
            # leaf-tip marker points can be appended on some frames; keep the common prefix
            n = min(counts)
        else:
            n = counts.pop()
        organs.append(dict(id=oid, birth=present[0], last=present[-1], n=n))

    N = sum(o["n"] for o in organs)
    pos = np.zeros((F, N, 3), np.float64)
    nrm = np.zeros((F, N, 3), np.float64)
    static = np.zeros((N, 4), np.uint8)

    # stem reference per frame, used to find where a new leaf attaches
    off = 0
    for slot, o in enumerate(organs):
        n, b, last = o["n"], o["birth"], o["last"]
        sl = slice(off, off + n)
        tipflag = np.zeros(n, np.uint8)
        for i in range(b, last + 1):
            fr = frames[i]
            m = np.nonzero(fr["lab"] == o["id"])[0][:n]
            if len(m) < n:  # organ missing on an in-between frame: hold the previous one
                pos[i, sl] = pos[i - 1, sl]
                nrm[i, sl] = nrm[i - 1, sl]
                continue
            pos[i, sl] = fr["xyz"][m]
            nrm[i, sl] = fr["nrm"][m]
            tipflag |= fr["tip"][m]
        for i in range(last + 1, F):
            pos[i, sl] = pos[last, sl]
            nrm[i, sl] = nrm[last, sl]
        if b > 0:
            # sprout: before its first scan the organ is collapsed onto its attachment point
            birth_pts = pos[b, sl]
            stem = frames[b]["xyz"][frames[b]["lab"] == organ_ids[0]]
            if o["id"] != organ_ids[0] and len(stem) > 0:
                sub = stem[:: max(1, len(stem) // 400)]
                d = ((birth_pts[:, None, :] - sub[None, :, :]) ** 2).sum(-1).min(1)
                k = max(3, n // 20)
                anchor = birth_pts[np.argsort(d)[:k]].mean(0)
            else:
                anchor = birth_pts[np.argsort(birth_pts[:, 2])[: max(3, n // 20)]].mean(0)
            g0 = max(0, b - step)
            for i in range(0, b):
                s = 0.0 if i <= g0 else (i - g0) / float(b - g0)
                s = s * s * (3 - 2 * s)
                pos[i, sl] = anchor + s * (birth_pts - anchor)
                nrm[i, sl] = nrm[b, sl]
        static[sl, 0] = slot | (tipflag << 7)
        static[sl, 1] = min(b, 254)
        static[sl, 2] = last if last < F - 1 else 255
        static[sl, 3] = rng.integers(0, 256, n)
        o["death"] = int(last) if last < F - 1 else None
        o["slot"] = slot
        o["offset"] = off
        off += n

    bmin = pos.reshape(-1, 3).min(0)
    bmax = pos.reshape(-1, 3).max(0)
    ext = np.maximum(bmax - bmin, 1e-9)
    q = np.round((pos - bmin) / ext * 65535).astype(np.uint16)
    rec = np.zeros((F, N, 4), np.uint16)
    rec[..., :3] = q
    for i in range(F):
        rec[i, :, 3] = oct_encode(nrm[i])
    # temporal delta on xyz only (normals stay raw: their packed value does not delta well)
    delta = rec.copy()
    delta[1:, :, :3] = rec[1:, :, :3] - rec[:-1, :, :3]
    planes = delta.astype("<u2").reshape(-1).view(np.uint8).reshape(-1, 2)
    blob = static.tobytes() + planes[:, 0].tobytes() + planes[:, 1].tobytes()
    path = os.path.join(out_dir, f"{seq}.bin.gz")
    with open(path, "wb") as fh:
        fh.write(gzip.compress(blob, compresslevel=9, mtime=0))

    days = [fr["day"] for fr in frames]
    # height of the tallest living point per frame, so the page can pin a label above the plant
    top = []
    for i in range(F):
        zs = [pos[i, o["offset"]:o["offset"] + o["n"], 2].max() for o in organs if o["birth"] <= i and (o["death"] is None or i <= o["death"])]
        top.append(round(float(max(zs) - bmin[2]), 2) if zs else 0.0)
    stem_pts = pos[-1, : organs[0]["n"]]
    return dict(
        name=seq,
        file=f"{seq}.bin.gz",
        bytes=os.path.getsize(path),
        raw_bytes=len(blob),
        n_points=int(N),
        n_frames=int(F),
        n_interp=int(n_interp),
        days=[round(d, 3) for d in days],
        scan_days=[round(days[i], 3) for i in range(0, F, step)],
        top=top,
        bbox_min=[float(x) for x in bmin],
        bbox_ext=[float(x) for x in ext],
        stem_base=[float(x) for x in stem_pts[np.argsort(stem_pts[:, 2])[: max(3, len(stem_pts) // 20)]].mean(0)],
        stem_top=[float(x) for x in stem_pts[np.argsort(-stem_pts[:, 2])[: max(3, len(stem_pts) // 20)]].mean(0)],
        stem_pca=[float(x) for x in np.linalg.svd(stem_pts - stem_pts.mean(0), full_matrices=False)[2][0]],
        organs=[dict(id=o["id"], slot=o["slot"], n=o["n"], offset=o["offset"], birth=o["birth"], death=o["death"]) for o in organs],
    )


def main():
    interp_root, out_dir, n_interp = sys.argv[1], sys.argv[2], int(sys.argv[3])
    extra = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7)
    plants = []
    for seq in sorted(os.listdir(interp_root)):
        pred = os.path.join(interp_root, seq, "predicted")
        if not os.path.isdir(pred):
            continue
        meta = pack_plant(seq, pred, out_dir, n_interp, rng)
        meta.update(extra.get(seq, {}))
        plants.append(meta)
        print(f"{seq}: {meta['n_points']} pts x {meta['n_frames']} frames, {len(meta['organs'])} organs, "
              f"{meta['raw_bytes']/1e6:.2f} MB -> {meta['bytes']/1e6:.2f} MB gz; bbox ext {np.round(meta['bbox_ext'],1)}; "
              f"stem pca {np.round(meta['stem_pca'],2)}")
    json.dump(dict(plants=plants, **extra.get("_garden", {})), open(os.path.join(out_dir, "garden.json"), "w"), indent=1)
    print("total", sum(p["bytes"] for p in plants) / 1e6, "MB")


if __name__ == "__main__":
    main()
