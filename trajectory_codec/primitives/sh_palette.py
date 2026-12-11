"""A k-means palette for the SH appearance codes of a primitive set.

Every primitive's SH residual is replaced by the nearest of ``k`` entries. The
distances are taken in the units the viewer dequantizes to (code times the
degree's scale over its largest code), so every degree counts by its real
magnitude; the entries are rounded back to codes. The palette is fitted on the
primitives in their source order, so it does not depend on how a candidate
later orders them, and every candidate of one selection shares it.

The arithmetic is that of ``viewer/compress_4ever.py`` in the 4EVER repository,
so both write the same palette. Deadlines are checked between bounded chunks.
"""

from __future__ import annotations

import time

# Elements of one chunk of the distance matrix: rows x entries.
DISTANCE_ELEMENTS = 1 << 26
MAX_ENTRIES = 1 << 16


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('SH palette deadline exhausted')


def chunk_rows(k):
    return max(256, DISTANCE_ELEMENTS // k)


def workspace_bytes(n, coefficients, k):
    """Bytes the fit holds beyond its input codes.

    The float codes twice (the degrees are joined into one copy), labels and the
    float64 weights of one sum, three distance matrices of one chunk, the sums
    and two copies of the centres.
    """
    k = min(k, n)
    distances = chunk_rows(k) * k * 4 * 3  # product, scaled product and difference, float32
    sums = k * (coefficients + 2) * 8
    return n * coefficients * 4 * 2 + n * 8 * 2 + distances + sums + k * coefficients * 4 * 2


def kmeans(x, k, iters, *, seed=0, deadline=None, progress=None):
    """Lloyd iterations from k distinct random points, in chunks of bounded memory."""
    import numpy as np

    chunk = chunk_rows(k)
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    labels = np.empty(len(x), np.int64)
    for it in range(iters + 1):
        norms = (centers * centers).sum(1)
        for s in range(0, len(x), chunk):
            _check(deadline)
            labels[s : s + chunk] = (norms[None, :] - 2.0 * x[s : s + chunk] @ centers.T).argmin(1)
        if it == iters:
            return centers, labels
        count = np.bincount(labels, minlength=k)
        sums = np.stack(
            [np.bincount(labels, weights=x[:, j], minlength=k) for j in range(x.shape[1])], 1
        )
        empty = count == 0
        centers[~empty] = (sums[~empty] / count[~empty, None]).astype(centers.dtype)
        if empty.any():  # re-seed empty clusters at random primitives
            centers[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
        if progress is not None:
            progress(
                dict(
                    stage='sh-palette',
                    iteration=it + 1,
                    iterations=iters,
                    reseeded=int(empty.sum()),
                )
            )


def steps(levels, sh_scales):
    """The dequantization step of each SH degree."""
    return [sh_scales[li] / ((1 << (bits - 1)) - 1) for li, (_, bits, _) in enumerate(levels)]


def fit(sh, levels, sh_scales, k, iters, *, deadline=None, progress=None):
    """``(palette, labels)``: int8 codes per entry and coefficient, one label per primitive."""
    import numpy as np

    if type(k) is not int or not 1 <= k <= MAX_ENTRIES:
        raise ValueError('The palette holds 1 to %d entries' % MAX_ENTRIES)
    if type(iters) is not int or not 0 <= iters <= 64:
        raise ValueError('k-means iterations must be an integer from 0 to 64')
    step = steps(levels, sh_scales)
    x = np.concatenate([v.astype(np.float32) * step[li] for li, v in enumerate(sh)], 1)
    centers, labels = kmeans(x, min(k, len(x)), iters, deadline=deadline, progress=progress)
    codes, s = [], 0
    for li, (degree, bits, _) in enumerate(levels):
        count = 3 * (2 * degree + 1)
        q = (1 << (bits - 1)) - 1
        codes.append(np.clip(np.round(centers[:, s : s + count] / step[li]), -q, q).astype(np.int8))
        s += count
    return np.concatenate(codes, 1), labels


def expand(palette, labels, levels):
    """The SH codes per degree that ``labels`` select from ``palette``."""
    rows = palette[labels]
    out, s = [], 0
    for degree, _, _ in levels:
        out.append(rows[:, s : s + 3 * (2 * degree + 1)])
        s += 3 * (2 * degree + 1)
    return out
