"""The native point-field stream: packets of a chosen method, each audited as written.

A stream file is ``TRCSTREAM1\\n``, an 8-byte length, a JSON identity (shape,
dtype, batch length) and one length-prefixed packet per batch of tracks. Every
packet is decoded again and checked against its source batch with the same
``audit_packet`` test the pilot applied, before the next batch is read. The
command line (``trajectory compress``) and :func:`trajectory_agent.compress`
both write streams through :func:`write_stream`, so they write the same bytes.
"""

from __future__ import annotations

import json


def write_stream(
    write,
    batches,
    *,
    shape,
    dtype,
    times,
    epsilon,
    method,
    options,
    batch_tracks,
    threads,
    max_work_bytes,
    drop_fraction,
    progress=None,
):
    """Encode, decode and audit each ``(x, mask)`` batch; return the stream's statistics.

    ``write`` receives the bytes in order. ``batches`` yields consecutive
    batches of ``batch_tracks`` tracks (the last may be shorter). ``progress``,
    when given, is called with the number of tracks written so far.
    """
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.cli import ARCHIVE_MAGIC, U64
    from .selection import audit_packet

    tracks = int(shape[0])
    stats = dict(
        status='complete',
        method=method,
        options=dict(options),
        tracks=tracks,
        source_visible_samples=0,
        retained_visible_samples=0,
        source_nonempty_tracks=0,
        retained_nonempty_tracks=0,
        packets=0,
        max_error=0.0,
        epsilon=epsilon,
        selected_codecs={},
        all_retained_audits_passed=True,
        full_coverage=True,
        error_scope='original-visible-sample-times',
    )
    identity = json.dumps(
        dict(version=1, shape=[int(n) for n in shape], dtype=dtype.str, batch_tracks=batch_tracks),
        separators=(',', ':'),
    ).encode()
    write(ARCHIVE_MAGIC)
    write(U64.pack(len(identity)))
    write(identity)
    done = 0
    for x, mask in batches:
        opts = dict(options)
        if not np.any(mask):
            opts.pop('drop_fraction', None)
        packet = api.encode(
            x,
            times,
            mask,
            epsilon,
            method,
            threads=threads,
            max_work_bytes=max_work_bytes,
            verify=True,
            **opts,
        )
        record = api.decode(packet, threads=threads, max_work_bytes=max_work_bytes)
        # The same complete check the pilot applied to its tiles.
        try:
            kept, covered, quality = audit_packet(x, times, mask, record, epsilon, drop_fraction)
        except ValueError as error:
            raise ValueError('Final packet audit failed: ' + str(error)) from error
        stats['max_error'] = max(stats['max_error'], quality['max_error'])
        stats['source_visible_samples'] += int(mask.sum())
        stats['retained_visible_samples'] += int(covered.sum())
        stats['source_nonempty_tracks'] += int(mask.any(axis=1).sum())
        stats['retained_nonempty_tracks'] += int(covered.any(axis=1).sum())
        stats['full_coverage'] &= bool(np.all(kept))
        stats['packets'] += 1
        actual = container.packet_info(packet)['metadata']['method']
        stats['selected_codecs'][actual] = stats['selected_codecs'].get(actual, 0) + 1
        write(U64.pack(len(packet)))
        write(packet)
        done += len(x)
        if progress is not None:
            progress(done)
    if done != tracks:
        raise ValueError('The batches do not cover every track of the stream')
    stats.update(
        track_coverage=stats['retained_nonempty_tracks'] / stats['source_nonempty_tracks']
        if stats['source_nonempty_tracks']
        else 1.0,
        sample_coverage=stats['retained_visible_samples'] / stats['source_visible_samples']
        if stats['source_visible_samples']
        else 1.0,
    )
    if not stats['full_coverage']:
        stats['error_scope'] = 'retained-original-visible-sample-times'
    return stats
