"""Blocks of primitives keyed by the segments in which they are visible.

Time is cut into segments of ``segment_frames`` frames. A primitive is visible
while dt^2 < 0.99 m44 (``shaders/ellipsoid/slice.frag`` of the 4EVER viewer);
it is stored once, in a block keyed by the first and last segment of that span
(padded by half a frame), and blocks under ``MIN_BLOCK`` primitives merge into
a later-ending block of the same first segment. A player starting at segment
``s`` needs every block with ``first <= s <= last``, then the blocks that begin
in each new segment.

This is the grouping ``trajectory_codec.visibility`` makes for observed rows,
by interval, at the coarser grain of segments.
"""

from __future__ import annotations

MIN_BLOCK = 4096
MAX_SEGMENT_FRAMES = 1 << 16
MAX_SEGMENTS = 1 << 10


def frame_count(h):
    return int(round((h['time_range'][1] - h['time_range'][0]) * h['fps'])) + 1


def segments(f, h, segment_frames):
    """``(first, last, frames, n_segments)``: the segments each primitive is visible in."""
    import numpy as np

    from trajectory_codec.primitives.fever4d import visible_spans

    if type(segment_frames) is not int or not 1 <= segment_frames <= MAX_SEGMENT_FRAMES:
        raise ValueError('segment_frames must be an integer from 1 to %d' % MAX_SEGMENT_FRAMES)
    frames = frame_count(h)
    if not 1 <= frames <= MAX_SEGMENTS * MAX_SEGMENT_FRAMES:
        raise ValueError('The scene clock gives an unsupported frame count')
    n_segments = (frames + segment_frames - 1) // segment_frames
    if n_segments > MAX_SEGMENTS:
        raise ValueError('More than %d streaming segments; use longer segments' % MAX_SEGMENTS)
    birth, death = visible_spans(f, h['temporal_range'])
    margin = 0.5 / max(frames - 1, 1)  # half a frame: the GPU's float32 cutoff vs float64 here
    first = np.floor(
        np.clip((birth - margin) * (frames - 1), 0, frames - 1) / segment_frames
    ).astype(np.int64)
    last = np.floor(
        np.clip((death + margin) * (frames - 1), 0, frames - 1) / segment_frames
    ).astype(np.int64)
    first, last = first.clip(0, n_segments - 1), last.clip(0, n_segments - 1)
    return first, np.maximum(last, first), frames, n_segments


def segment_blocks(f, h, segment_frames):
    """``([(first segment, last segment, primitive indices)], frames, n_segments)``.

    Every primitive is in exactly one block.
    """
    import numpy as np

    first, last, frames, n_segments = segments(f, h, segment_frames)
    key = first * n_segments + last
    # Primitives of each (first, last) pair in ascending source order: a stable
    # sort gives what a scan per pair would, in one pass.
    order = np.argsort(key, kind='stable')
    present, starts = np.unique(key[order], return_index=True)
    stops = list(starts[1:]) + [len(order)]
    members = {int(k): order[a:b] for k, a, b in zip(present, starts, stops)}
    blocks = []
    for i in range(n_segments):
        groups, pending = [], []
        for j in range(i, n_segments):  # ascending last segment: merging only lengthens residency
            idx = members.get(i * n_segments + j)
            if idx is not None:
                pending.append(idx)
            if pending and sum(len(p) for p in pending) >= MIN_BLOCK:
                groups.append([j, np.concatenate(pending)])
                pending = []
        if pending:  # the remainder joins the last block and extends its span
            j = int(last[np.concatenate(pending)].max())
            if groups:
                groups[-1] = [max(groups[-1][0], j), np.concatenate([groups[-1][1]] + pending)]
            else:
                groups.append([j, np.concatenate(pending)])
        for j, idx in sorted(groups, key=lambda g: -g[0]):  # longest-living first
            blocks.append((i, int(j), idx))
    return blocks, frames, n_segments
