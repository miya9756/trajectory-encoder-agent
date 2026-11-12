"""Prepare complete DeformingThings4D fields from a pre-geometry frozen recipe.

The .anime source stores float32 base coordinates, fixed int32 triangles and
float32 displacements relative to that base. Preparation preserves every source
vertex/frame, uses float32 addition, and declares a canonical frame-index clock.
Importing this module does not import a numerical library or read geometry.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import shutil
import signal
import struct

from trajectory_common import experiment_runtime as runtime

PREPARATION_DISK_BYTES = 256 << 20
PREPARATION_LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    study_disk_cap_bytes=PREPARATION_DISK_BYTES,
    study_wall_seconds=90,
)
MAX_METADATA_BYTES = 2 << 20


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError('Need bounded regular frozen metadata')
    return json.loads(path.read_text())


def eligible(row, rule):
    return (
        rule['min_frames'] <= row['frames'] <= rule['max_frames']
        and 1 <= row['vertices'] <= rule['max_vertices']
        and 1 <= row['triangles'] <= rule['max_triangles']
        and row['vertices'] * row['frames'] <= rule['max_vertex_frames']
        and row.get('exact_size') is True
    )


def validate_plan(plan_path, expected_sha256):
    """Recompute the name/header-only recipe before any coordinate is decoded."""
    path = Path(plan_path).resolve(strict=True)
    if runtime.sha(path) != expected_sha256:
        raise ValueError('Frozen pre-geometry plan SHA-256 changed')
    plan = read_json(path)
    if plan.get('status') != 'frozen-before-geometry-decoding':
        raise ValueError('Need a pre-geometry frozen plan')
    inventory = plan['header_inventory']
    inventory_path = Path(inventory['path'])
    if runtime.sha(inventory_path) != inventory['sha256']:
        raise ValueError('Frozen header inventory changed')
    records = read_json(inventory_path)['records']
    if len(records) != inventory['records']:
        raise ValueError('Header inventory count changed')
    rule = plan['recipe']['eligibility']
    mapping = plan['recipe']['animal_species_from_prefix']
    selected = []
    for group in ('animals', 'humanoids'):
        strata = {}
        for row in records:
            if row['group'] != group or not eligible(row, rule):
                continue
            prefix = row['id'].split('_', 1)[0]
            key = mapping[prefix] if group == 'animals' else prefix
            strata.setdefault(key, []).append(row)
        if len(strata) < 3:
            raise ValueError('Frozen metadata does not supply three eligible strata')
        for key in sorted(strata)[:3]:
            row = min(strata[key], key=lambda value: value['id'])
            selected.append(dict(row, stratum=key))
    if len(plan['selected']) != 6:
        raise ValueError('Need exactly the six declared complete fields')
    for row, frozen in zip(selected, plan['selected']):
        if any(frozen.get(key) != value for key, value in row.items()):
            raise ValueError('Selected fields differ from the frozen lexical recipe')
        source = Path(frozen['path'])
        if (
            source.is_symlink()
            or not source.is_file()
            or runtime.sha(source) != frozen['source_sha256']
        ):
            raise ValueError('Original animation identity changed')
        with source.open('rb') as stream:
            header = struct.unpack('<iii', stream.read(12))
        if header != (row['frames'], row['vertices'], row['triangles']):
            raise ValueError('Original complete animation header changed')
        expected = 12 + row['frames'] * row['vertices'] * 12 + row['triangles'] * 12
        if source.stat().st_size != expected or expected != row['source_bytes']:
            raise ValueError('Original animation length changed')
    return plan


def disk_bytes(directory):
    return sum(path.stat().st_size for path in Path(directory).rglob('*') if path.is_file())


def prepare(plan_path, output_dir, *, expected_sha256):
    plan = validate_plan(plan_path, expected_sha256)
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Preparation requires a new/empty output directory')
    predicted = sum(
        row['frames'] * row['vertices'] * 12 + row['triangles'] * 12 + row['frames'] * 8 + 4096
        for row in plan['selected']
    ) + (2 << 20)
    if predicted > PREPARATION_DISK_BYTES:
        raise MemoryError('Complete prepared data exceeds the declared disk cap')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plan_path, out / 'frozen-plan.json')
    from numpy.lib.format import open_memmap
    import numpy as np

    samples = []
    for row in plan['selected']:
        folder = out / row['id']
        folder.mkdir()
        frames, vertices, triangles = row['frames'], row['vertices'], row['triangles']
        with Path(row['path']).open('rb') as stream:
            stream.seek(12)
            base = np.fromfile(stream, dtype='<f4', count=vertices * 3).reshape(vertices, 3)
            faces = np.fromfile(stream, dtype='<i4', count=triangles * 3).reshape(triangles, 3)
            if not np.all(np.isfinite(base)) or np.any(faces < 0) or np.any(faces >= vertices):
                raise ValueError('Source geometry violates finite indexed-mesh input contract')
            positions = open_memmap(
                folder / 'X.npy', mode='w+', dtype=np.float32, shape=(vertices, frames, 3)
            )
            positions[:, 0] = base
            for frame in range(1, frames):
                offset = np.fromfile(stream, dtype='<f4', count=vertices * 3).reshape(vertices, 3)
                if not np.all(np.isfinite(offset)):
                    raise ValueError('Source displacement is nonfinite')
                positions[:, frame] = np.add(base, offset, dtype=np.float32)
                if not np.all(np.isfinite(positions[:, frame])):
                    raise ValueError('Prepared complete positions overflow source float32')
            if stream.tell() != row['source_bytes']:
                raise ValueError('Source reader did not consume the exact complete animation')
            positions.flush()
            del positions
        if runtime.sha(row['path']) != row['source_sha256']:
            raise ValueError('Original animation changed during preparation')
        np.save(folder / 'times.npy', np.arange(frames, dtype=np.float64), allow_pickle=False)
        np.save(folder / 'triangles.npy', faces.astype(np.uint32), allow_pickle=False)
        files = {
            name: dict(sha256=runtime.sha(folder / name), bytes=(folder / name).stat().st_size)
            for name in ('X.npy', 'times.npy', 'triangles.npy')
        }
        initial = base.astype(np.float64)
        diagonal = float(np.hypot.reduce(initial.max(axis=0) - initial.min(axis=0)))
        if not math.isfinite(diagonal) or diagonal <= 0:
            raise ValueError('Complete first-frame D0 must be finite and positive')
        sample = dict(
            id=row['id'],
            scenario='DT4D ' + row['group'] + '/' + row['stratum'],
            split='evaluation',
            source_anime_path=row['path'],
            source_anime_sha256=row['source_sha256'],
            source_header=dict(frames=frames, vertices=vertices, triangles=triangles),
            all_vertices_and_frames_retained=True,
            shape=[vertices, frames, 3],
            faces=triangles,
            positions_path=str(folder / 'X.npy'),
            times_path=str(folder / 'times.npy'),
            triangles_path=str(folder / 'triangles.npy'),
            prepared_files=files,
            initial_bbox_diagonal=diagonal,
            raw_geometry_bytes=vertices * frames * 12 + frames * 8 + triangles * 12,
            clock_semantics='Canonical float64 source-frame indices; original anime has no timestamps/fps',
        )
        validate_prepared_sample(sample)
        samples.append(sample)
        if disk_bytes(out) > PREPARATION_DISK_BYTES:
            raise MemoryError('Prepared data exceeds the declared 256 MiB disk cap')
        print(
            json.dumps(
                dict(sample=row['id'], status='prepared', shape=sample['shape'], D0=diagonal)
            ),
            flush=True,
        )
    manifest = dict(
        schema=1,
        status='complete',
        dataset=plan['dataset'],
        frozen_plan_path=str(out / 'frozen-plan.json'),
        frozen_plan_sha256=expected_sha256,
        all_vertices_and_frames_retained=True,
        layout='N,T,3',
        samples=samples,
        preparation_source_sha256=runtime.sha(__file__),
        numpy_version=np.__version__,
        preparation='Float32 base plus independent float32 frame offsets; original index order; no transform or subsampling',
        clock='Canonical float64 frame index; physical fps is not provided by source format',
    )
    runtime.dump(out / 'manifest.json', manifest)
    if disk_bytes(out) > PREPARATION_DISK_BYTES:
        raise MemoryError('Final preparation metadata exceeds the declared disk cap')
    return manifest


def validate_prepared_sample(row):
    """Hash/shape/source-clock checks usable by the unchanged timed worker."""
    import numpy as np

    expected_shape = row['shape']
    if (
        len(expected_shape) != 3
        or expected_shape[2] != 3
        or row.get('all_vertices_and_frames_retained') is not True
        or not 1 <= expected_shape[0] <= 8192
        or not 60 <= expected_shape[1] <= 240
        or expected_shape[0] * expected_shape[1] > 1048576
        or not 1 <= row['faces'] <= 16384
    ):
        raise ValueError('Prepared field changed complete frozen scope')
    paths = {
        name: Path(row[key])
        for name, key in (
            ('X.npy', 'positions_path'),
            ('times.npy', 'times_path'),
            ('triangles.npy', 'triangles_path'),
        )
    }
    for name, path in paths.items():
        if (
            path.is_symlink()
            or not path.is_file()
            or runtime.sha(path) != row['prepared_files'][name]['sha256']
        ):
            raise ValueError('Prepared original-source identity changed')
    x = np.load(paths['X.npy'], mmap_mode='r', allow_pickle=False)
    clock = np.load(paths['times.npy'], mmap_mode='r', allow_pickle=False)
    faces = np.load(paths['triangles.npy'], mmap_mode='r', allow_pickle=False)
    if x.shape != tuple(expected_shape) or x.dtype != np.float32:
        raise ValueError('Prepared float32 XYZ shape/dtype changed')
    if (
        clock.dtype != np.float64
        or clock.shape != (x.shape[1],)
        or clock.tobytes() != np.arange(x.shape[1], dtype=np.float64).tobytes()
        or faces.dtype != np.uint32
        or faces.shape != (row['faces'], 3)
        or np.any(faces >= len(x))
    ):
        raise ValueError('Prepared complete topology/frame-index clock changed')
    for first in range(0, len(x), 128):
        if not np.all(np.isfinite(x[first : first + 128])):
            raise ValueError('Prepared original float32 coordinates are nonfinite')
    initial = x[:, 0].astype(np.float64)
    diagonal = float(np.hypot.reduce(initial.max(axis=0) - initial.min(axis=0)))
    if not math.isfinite(diagonal) or diagonal <= 0 or diagonal != row['initial_bbox_diagonal']:
        raise ValueError('Complete first-frame D0 changed')
    return dict(
        shape=list(x.shape),
        initial_bbox_diagonal=diagonal,
        raw_geometry_bytes=int(x.nbytes + clock.nbytes + faces.nbytes),
    )


def prepare_samples(manifest):
    if (
        manifest.get('status') != 'complete'
        or manifest.get('dataset', {}).get('name') != 'DeformingThings4D'
        or len(manifest.get('samples', [])) != 6
    ):
        raise ValueError('Need the complete six-field fresh manifest')
    plan = validate_plan(manifest['frozen_plan_path'], manifest['frozen_plan_sha256'])
    if [row['id'] for row in manifest['samples']] != [row['id'] for row in plan['selected']]:
        raise ValueError('Prepared manifest changed the pre-geometry selection')
    for row, source in zip(manifest['samples'], plan['selected']):
        if (
            row.get('source_anime_sha256') != source['source_sha256']
            or row['shape'] != [source['vertices'], source['frames'], 3]
            or row['faces'] != source['triangles']
        ):
            raise ValueError('Prepared field changed original source dimensions/identity')
        checked = validate_prepared_sample(row)
        if row['raw_geometry_bytes'] != checked['raw_geometry_bytes']:
            raise ValueError('Prepared complete raw geometry size changed')
    return manifest['samples']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-plan', type=Path, required=True)
    parser.add_argument('--expected-plan-sha256', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    runtime.install_limits(limits=PREPARATION_LIMITS, parent_cpu_seconds=60)
    cap = min(384 << 20, resource.getrlimit(resource.RLIMIT_AS)[0])
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    signal.alarm(90)
    result = prepare(args.frozen_plan, args.output_dir, expected_sha256=args.expected_plan_sha256)
    print(
        json.dumps(
            dict(
                status=result['status'],
                fields=len(result['samples']),
                manifest=str(args.output_dir.resolve() / 'manifest.json'),
            )
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
