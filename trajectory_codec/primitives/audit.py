"""The acceptance of a decoded primitive archive against its source.

Every primitive is checked, paired with its source row through the permutation
the encoder wrote (not by sorting the fields, which can pair two primitives
that share every non-SH field the wrong way round). The decoded set is first
packed into the ``.4ever`` bytes the viewer reads and parsed again, so the audit
covers the whole path to the renderer:

- the header is identical, and so is every non-SH field of every primitive;
- with a position bound, the spatial means are exactly the ones the encoder
  assigned, and each lies within its bound of the source mean (unchanged, or
  moved by at most its limit in Euclidean distance); their error is reported;
- the SH codes are identical (exact mode) or are exactly the palette entry the
  encoder assigned (palette mode); their error against the source is measured
  in the viewer's units and reported, not bounded;
- every primitive lies in a block that starts in the segment where the
  primitive becomes visible and lasts at least until it disappears, so a player
  that starts at any segment holds every primitive visible there.

Any failure raises ``ValueError``; a passing audit returns its measurements.
The primitives are unpacked and compared in bounded slices of rows, so the
audit holds the decoded set, its ``.4ever`` bytes and one slice at a time.
"""

from __future__ import annotations

from trajectory_codec.primitives.fever4d import FIELD_NAMES


def _block_bounds(blocks, n):
    """The first and last segment of the block each archive row belongs to."""
    import numpy as np

    counts = np.array([count for _, _, count in blocks], np.int64)
    if counts.sum() != n or (counts.size and counts.min() < 0):
        raise ValueError('The blocks of the archive do not hold every primitive once')
    first = np.repeat(np.array([b[0] for b in blocks], np.int64), counts)
    last = np.repeat(np.array([b[1] for b in blocks], np.int64), counts)
    return first, last


def audit(prepared, record, permutation):
    """Measurements of a passing audit of ``record`` against ``prepared``; ValueError otherwise."""
    import numpy as np

    from trajectory_codec.primitives import bounded_positions, fever4d
    from trajectory_codec.primitives.lifespan_blocks import segments
    from trajectory_codec.primitives.sh_palette import expand, steps
    from trajectory_codec.primitives.stream_archive import to_4ever

    h, source = prepared.h, prepared.fields
    n, levels = h['n'], h['levels']
    permutation = np.asarray(permutation)
    if (
        permutation.shape != (n,)
        or not np.array_equal(np.sort(permutation), np.arange(n))
        or record.count != n
    ):
        raise ValueError('The decoded archive does not hold every source primitive once')
    packed = to_4ever(record)
    h2, splat, motion, sh_words = fever4d.parse(packed)
    if h2['header'] != h['header']:
        raise ValueError('The decoded .4ever header differs from the source')
    block_first, block_last = _block_bounds(record.metadata['blocks'], n)
    step = steps(levels, h['sh_scales'])
    squares = [0.0] * len(levels)
    max_abs = [0.0] * len(levels)
    largest = [0.0] * len(levels)
    worst = 0.0
    bound = prepared.position_bound
    moved = dict(count=0, total=0.0, largest=0.0, largest_ratio=0.0)
    chunk = fever4d.UNPACK_ROWS
    for start in range(0, n, chunk):
        rows = slice(start, min(n, start + chunk))
        index = permutation[rows]
        decoded = fever4d.unpack_fields(
            splat[rows], motion[rows], [w[rows] for w in sh_words], h2['levels']
        )
        for name in FIELD_NAMES:
            if not np.array_equal(decoded[name], source[name][index]):
                raise ValueError('Decoded field %s differs from the source' % name)
        if bound is not None:
            original_pos = prepared.source_pos[index]
            limit = bounded_positions.limits(source['scale'][index], *bound)
            if not np.all(bounded_positions.within(original_pos, decoded['pos'], limit)):
                raise ValueError('A decoded centre lies outside the position bound')
            changed = np.any(decoded['pos'] != original_pos, 1)
            error = np.where(changed, bounded_positions.errors(original_pos, decoded['pos']), 0.0)
            moved['count'] += int(changed.sum())
            moved['total'] += float(error.sum())
            if changed.any():
                moved['largest'] = max(moved['largest'], float(error.max()))
                ratio = error[changed] / np.where(limit[changed] > 0, limit[changed], 1.0)
                moved['largest_ratio'] = max(moved['largest_ratio'], float(ratio.max()))
        original = [v[index] for v in source['sh']]
        expected = (
            original
            if prepared.palette is None
            else expand(prepared.palette, prepared.labels[index], levels)
        )
        if not all(np.array_equal(a, b) for a, b in zip(expected, decoded['sh'])):
            raise ValueError('Decoded SH codes differ from what the encoder assigned')
        # The error of the SH codes in the viewer's units, against the source.
        per_primitive = 0.0
        for li, (a, b) in enumerate(zip(original, decoded['sh'])):
            err = (a.astype(np.float64) - b) * step[li]
            squared = err * err
            squares[li] += float(squared.sum())
            max_abs[li] = max(max_abs[li], float(np.abs(err).max()))
            largest[li] = max(largest[li], float(np.abs(a).max() * step[li]))
            per_primitive = per_primitive + squared.sum(1)
        if levels:
            worst = max(worst, float(np.max(per_primitive)))
        first, last, _, _ = segments(decoded, h, prepared.segment_frames)
        if np.any(first != block_first[rows]) or np.any(last > block_last[rows]):
            raise ValueError('A primitive lies outside the segments of its block')
    degrees = [
        dict(
            degree=degree,
            rms=float(np.sqrt(squares[li] / (n * 3 * (2 * degree + 1)))) if n else 0.0,
            max_abs=max_abs[li],
            largest_source_coefficient=largest[li],
        )
        for li, (degree, _, _) in enumerate(levels)
    ]
    positions = None
    if bound is not None:
        positions = dict(
            bound=bound[0],
            unit=bound[1],
            moved_primitives=moved['count'],
            max_error=moved['largest'],
            mean_error=moved['total'] / n if n else 0.0,
            max_error_over_limit=moved['largest_ratio'],
            checked_against='source spatial means; the archive holds exactly the assigned ones',
        )
    return dict(
        primitives=n,
        header_identical=True,
        exact_fields=[name for name in FIELD_NAMES if bound is None or name != 'pos'],
        positions=positions,
        sh_mode=prepared.sh_mode,
        sh_codes='identical to the source'
        if prepared.palette is None
        else 'identical to the assigned palette entries',
        sh_error=dict(degrees=degrees, max_primitive_l2=float(np.sqrt(worst))),
        streaming_blocks=len(record.metadata['blocks']),
        paired_by='encoder permutation',
    )
