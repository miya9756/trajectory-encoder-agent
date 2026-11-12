#!/usr/bin/env python3
"""Audit a native mesh against its source and export an offline comparison.

The portable MVIEW includes dense original/decoded display positions. Its bytes
are separate from the native compressed archive. Third-party data exports belong
outside the source repository; the synthetic example is safe for fixtures.
"""

from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'


def export(
    source,
    archive,
    output,
    epsilon,
    *,
    name='Fixed mesh',
    method='audited native mesh',
    units='world units',
    up_axis='y',
):
    import numpy as np
    from build_mesh_demo import pack_mesh_view, mesh_view_info
    from trajectory_codec import api
    from trajectory_codec.mesh import mesh_archive

    if output.exists() and any(output.iterdir()):
        raise ValueError('Export directory must be new or empty')
    if isinstance(epsilon, bool) or not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if source.stat().st_size > 32 << 20 or archive.stat().st_size > 32 << 20:
        raise MemoryError('Source or archive exceeds bounded demo-export input')
    x = np.load(source, allow_pickle=False, mmap_mode='r')
    d = mesh_archive.unpack_mesh(archive.read_bytes())
    if x.shape != d.positions.shape or x.dtype != d.positions.dtype:
        raise ValueError('Source identity differs from native mesh')
    valid = np.ones(x.shape[:2], bool)
    quality = api.audit(x, d.positions, valid, epsilon)
    if not quality['passed']:
        raise ValueError('Native source-sample error exceeds supplied epsilon')
    payload = pack_mesh_view(
        x.transpose(1, 0, 2),
        d.positions.transpose(1, 0, 2),
        d.times,
        d.triangles,
        metadata=dict(
            name=name,
            coordinate_unit=units,
            up_axis=up_axis,
            error_scope='original vertex samples; display export separate',
        ),
    )
    info = mesh_view_info(payload)
    raw = int(x.nbytes + d.times.nbytes + d.triangles.nbytes)
    row = dict(
        id='mesh',
        name=name,
        file='mesh.mview',
        epsilon=float(epsilon),
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        raw_bytes=raw,
        raw_coordinate_bytes=int(x.nbytes),
        native_bytes=archive.stat().st_size,
        method=method,
        split='user export',
        byte_scope='complete geometry archive: XYZ, times, fixed faces and metadata; other attributes excluded',
        preview_bytes=len(payload),
        display_audit=info.get('display_audit', {}),
    )
    report = dict(
        schema=1,
        title=name,
        description='All source vertex positions audited against the native decode; timestamps and fixed faces come from the native archive.',
        coordinate_unit=units,
        time_unit='seconds',
        up_axis=up_axis,
        sequences=[row],
    )
    output.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    mesh_archive._publish_arrays(
        [
            (output / 'mesh.mview', lambda handle: handle.write(payload)),
            (output / 'player.json', lambda handle: handle.write(encoded)),
        ]
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--epsilon', type=float, required=True)
    p.add_argument('--name', default='Fixed mesh')
    p.add_argument('--method', default='audited native mesh')
    p.add_argument('--coordinate-unit', default='world units')
    p.add_argument('--up-axis', choices=('y', 'z'), default='y')
    a = p.parse_args()
    from trajectory_codec.cli import set_limits

    set_limits(1, 2048, 120)
    try:
        print(
            json.dumps(
                export(
                    a.source,
                    a.archive,
                    a.output_dir,
                    a.epsilon,
                    name=a.name,
                    method=a.method,
                    units=a.coordinate_unit,
                    up_axis=a.up_axis,
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, MemoryError) as error:
        p.exit(2, str(error) + '\n')


if __name__ == '__main__':
    main()
