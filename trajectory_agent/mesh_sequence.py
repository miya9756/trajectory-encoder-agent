"""Bounded temporal blocks, seeking and file I/O for fixed-topology meshes.

Use ``compress``, ``inspect``, ``frame`` or ``decode``. Every original vertex and
frame is retained. Optional author codecs require their pinned local binary.
Process limits are installed before numerical imports by the CLI; library
callers supply equivalent limits themselves.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import stat
import tempfile
import time

from trajectory_common.archive_registry import decoder_route

CODECS = (
    'temporal',
    'delta',
    'mesh-graph',
    'mesh-balanced',
    'mdz',
    'mdz-joint',
    'mdz-selector',
    'pfpl',
)


class _Publications:
    """Roll back only links owned by this action if any finalization fails."""

    def __init__(self):
        self.links = []

    def __enter__(self):
        return self

    def publish(self, source, target):
        if target.exists() or target.is_symlink():
            raise ValueError('Sequence output must be new')
        identity = source.stat()
        self.links.append((target, identity.st_dev, identity.st_ino))
        os.link(source, target)

    def __exit__(self, kind, error, traceback):
        if kind is not None:
            for target, device, inode in reversed(self.links):
                try:
                    current = target.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == (
                    device,
                    inode,
                ):
                    target.unlink()


def _remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError('Mesh sequence whole-action deadline exhausted')
    return value


def _sha(path, deadline):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            _remaining(deadline)
            block = handle.read(1 << 20)
            if not block:
                return result.hexdigest()
            result.update(block)


def decode_mesh_block(blob, *, binary=None, max_work_bytes=256 << 20, wall_seconds=600):
    """Decode the explicit native/MDZ/PFPL formats offered by this CLI.

    A fixed whitelist prevents archive metadata from naming importable code.
    Author adapters independently verify the decoder identity in the payload.
    """
    from trajectory_codec import container

    metadata = container.packet_info(blob)['metadata']
    if not isinstance(metadata, dict) or not isinstance(metadata.get('kind'), str):
        raise ValueError('Mesh block must identify its decoder kind')
    route = decoder_route(metadata, scope='mesh-sequence-block')
    if route.family is not None and binary is None:
        raise ValueError(
            'This mesh block requires the pinned ' + route.family.upper() + ' decoder binary'
        )
    module = importlib.import_module(route.module)
    decoder = getattr(module, route.entrypoint)
    # The indexed reader already reserves the live packet/global arrays. Keep
    # its admitted inner workspace rather than charging archive framing again.
    if route.family is None:
        return decoder(blob, max_work_bytes=max_work_bytes, threads=1)
    return decoder(blob, binary=binary, max_work_bytes=max_work_bytes, wall_seconds=wall_seconds)


def block_codec(codec, *, binary=None):
    """Return encoder/decoder callbacks with explicit frozen policy settings."""
    if codec not in CODECS:
        raise ValueError('Unknown mesh sequence codec')
    if codec.startswith('mdz') or codec == 'pfpl':
        if binary is None:
            raise ValueError('Selected codec requires a pinned author binary')
        binary = Path(binary).resolve(strict=True)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError('Expected an executable author binary')

    def encode(X, times, faces, epsilon, *, max_work_bytes, wall_seconds):
        if codec in ('temporal', 'delta', 'mesh-graph', 'mesh-balanced'):
            from trajectory_agent import mesh

            if codec == 'mesh-balanced':
                return mesh.select_mesh_encoder(
                    X,
                    times,
                    faces,
                    epsilon,
                    profile='balanced',
                    max_work_bytes=max_work_bytes,
                    wall_seconds=wall_seconds,
                )
            method = 'greedy-mixed' if codec == 'temporal' else codec
            options = {'storage_layout': 'auto-bitplanes'} if codec == 'temporal' else {}
            return mesh.encode_candidate(
                X, times, faces, epsilon, method, options, max_work_bytes=max_work_bytes
            )
        if codec == 'mdz-selector':
            from trajectory_codec.author import reference_mdz_pipeline as mdz_pipeline

            return mdz_pipeline.encode_candidate(
                X,
                times,
                faces,
                epsilon,
                binary=binary,
                model_profile='lattice',
                ordering_profile='morton',
                combined_profile='morton-lattice',
                model_storage='auto-bitplanes',
                max_work_bytes=max_work_bytes,
                wall_seconds=wall_seconds,
            )
        if codec == 'mdz-joint':
            from trajectory_codec.author import reference_mdz_ordered_models as mdz_ordered_models

            return mdz_ordered_models.encode_candidate(
                X,
                times,
                faces,
                epsilon,
                binary=binary,
                profile='morton-lattice',
                model_storage='auto-bitplanes',
                max_work_bytes=max_work_bytes,
                wall_seconds=wall_seconds,
            )
        if codec == 'mdz':
            from trajectory_codec.author import reference_mdz as mdz_reference

            return mdz_reference.encode_candidate(
                X,
                times,
                faces,
                epsilon,
                binary=binary,
                profile='adp-full',
                max_work_bytes=max_work_bytes,
                wall_seconds=wall_seconds,
            )
        from trajectory_codec.author import reference_pfpl as pfpl_reference

        return pfpl_reference.encode_candidate(
            X,
            times,
            faces,
            epsilon,
            binary=binary,
            profile='abs-serial',
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
        )

    def decode(blob, *, max_work_bytes, wall_seconds):
        return decode_mesh_block(
            blob, binary=binary, max_work_bytes=max_work_bytes, wall_seconds=wall_seconds
        )

    return encode, decode


def compress_file(
    input,
    output,
    *,
    triangles,
    times=None,
    epsilon,
    codec='temporal',
    binary=None,
    block_frames=64,
    max_work_bytes=256 << 20,
    max_total_bytes=768 << 20,
    wall_seconds=600,
    trace_path=None,
    summary_path=None,
):
    """Stream one source window at a time and publish only a fully audited file.

    Core workspace includes source windows and caller-provided clock/topology.
    Whole-file hashes use a 1 MiB buffer before/after block residency. The
    optional compact trace is capped at 8 MiB and never enters archive storage.
    """
    import numpy as np
    from trajectory_common.npy_io import NpyPositionSource, NpyReader
    from trajectory_codec.mesh import mesh_sequence as archive

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or wall_seconds <= 0
    ):
        raise ValueError('wall_seconds must be finite and positive')
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    started = time.monotonic()
    deadline = started + wall_seconds
    encoder, decoder = block_codec(codec, binary=binary)
    paths = {
        'positions': Path(input).resolve(strict=True),
        'triangles': Path(triangles).resolve(strict=True),
    }
    if times is not None:
        paths['times'] = Path(times).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink() or output.resolve() in paths.values():
        raise ValueError('Sequence output must be new and distinct from inputs')
    if (
        type(max_work_bytes) is not int
        or not 1 << 20 <= max_work_bytes <= archive.DEFAULT_WORK_BYTES
    ):
        raise ValueError('Require workspace from 1 to 256 MiB')
    if type(block_frames) is not int or not 1 <= block_frames <= archive.MAX_BLOCK_FRAMES:
        raise ValueError('Invalid temporal block length')
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_output = None if summary_path is None else Path(summary_path).absolute()
    if summary_output is not None:
        if (
            summary_output.exists()
            or summary_output.is_symlink()
            or summary_output.resolve() in paths.values()
            or summary_output.resolve() == output.resolve()
            or trace_path is not None
            and summary_output.resolve() == Path(trace_path).resolve()
        ):
            raise ValueError('Summary must be new and distinct from inputs/archive/trace')
        summary_output.parent.mkdir(parents=True, exist_ok=True)
    trace_bytes = 0
    trace_complete = True
    executed = 0
    selected = {}
    outer_candidate_rows = 0
    with ExitStack() as stack:
        publications = stack.enter_context(_Publications())
        source = stack.enter_context(NpyPositionSource(paths['positions']))
        face_source = stack.enter_context(NpyReader(paths['triangles']))
        n, t, _ = source.shape
        archive._shape(source.shape, source.dtype.str, block_frames)
        if (codec.startswith('mdz') or codec == 'pfpl') and source.dtype != np.dtype('float32'):
            raise ValueError('Author sequence policies require original float32 positions')
        if (
            len(face_source.shape) != 2
            or face_source.shape[1] != 3
            or not 1 <= face_source.shape[0] <= archive.MAX_FACES
            or face_source.dtype.kind not in 'iu'
            or face_source.dtype.itemsize > 8
        ):
            raise ValueError('Triangles must be a bounded integer (faces,3) NPY array')
        # Header-only preflight precedes loading even bounded global metadata.
        # The core separately charges canonical/serialization/packet copies.
        source_bytes = n * min(t, block_frames) * 3 * source.dtype.itemsize
        face_bytes = math.prod(face_source.shape) * face_source.dtype.itemsize
        if source_bytes + t * 8 + face_bytes + (1 << 20) > max_work_bytes:
            raise MemoryError('NPY metadata/source window exceed workspace before loading')
        faces = face_source.read(face_source.remaining).reshape(face_source.shape)
        if 'times' in paths:
            clock_source = stack.enter_context(NpyReader(paths['times']))
            if clock_source.shape != (t,) or clock_source.dtype != np.dtype('float64'):
                raise ValueError('Clock NPY must be a float64 vector matching original frames')
            clock = clock_source.read(t)
        else:
            clock_source = None
            clock = np.arange(t, dtype='<f8')
        readers = {'positions': source, 'triangles': face_source}
        if clock_source is not None:
            readers['times'] = clock_source
        identities = {key: value.fingerprint(deadline=deadline) for key, value in readers.items()}
        trace = None
        if trace_path is not None:
            path = Path(trace_path).absolute()
            if path.resolve() in paths.values() or path.resolve() == output.resolve():
                raise ValueError('Trace must be distinct from inputs and archive')
            trace = stack.enter_context(path.open('x', encoding='utf8'))

        def encode(X, clock, faces, epsilon, **options):
            nonlocal executed, trace_bytes, trace_complete, outer_candidate_rows
            begin = time.monotonic()
            blob, metrics = encoder(X, clock, faces, epsilon, **options)
            label = str(
                metrics.get('selected_label', metrics.get('selected', {}).get('label', codec))
            )
            if len(label) > 128:
                raise ValueError('Unbounded selection label')
            selected[label] = selected.get(label, 0) + 1
            candidates = metrics.get('candidates')
            attempts = len(candidates) if isinstance(candidates, list) else 1
            outer_candidate_rows += attempts
            if trace is not None:
                row = dict(
                    block=executed,
                    first_frame=executed * block_frames,
                    frames=X.shape[1],
                    selected=label,
                    complete_payload_bytes=len(blob),
                    outer_candidate_rows=attempts,
                    seconds=time.monotonic() - begin,
                    status='public-candidate-audited; final sequence acceptance pending',
                )
                line = json.dumps(row, sort_keys=True, allow_nan=False) + '\n'
                size = len(line.encode())
                if trace_bytes + size <= 8 << 20:
                    trace.write(line)
                    trace.flush()
                    trace_bytes += size
                else:
                    trace_complete = False
            executed += 1
            return blob, metrics

        def blocks():
            # No generator-local reference retains the previous source window.
            for start in range(0, t, block_frames):
                yield source.read_frames(
                    start,
                    min(t, start + block_frames),
                    max_work_bytes=max_work_bytes - clock.nbytes - faces.nbytes,
                    deadline=deadline,
                )

        with tempfile.TemporaryDirectory(
            prefix='.' + output.name + '-', dir=output.parent
        ) as staging:
            staged = Path(staging) / 'audited.mseq'
            result = archive.write_sequence(
                staged,
                blocks(),
                clock,
                faces,
                shape=source.shape,
                dtype=source.dtype,
                epsilon=epsilon,
                encode_block=encode,
                decode_block=decoder,
                block_frames=block_frames,
                max_work_bytes=max_work_bytes,
                max_total_bytes=max_total_bytes,
                deadline=deadline,
            )
            for reader in readers.values():
                reader.unchanged()
            digest = _sha(staged, deadline)
            for key, reader in readers.items():
                final = reader.fingerprint(deadline=deadline)
                if final['sha256'] != identities[key]['sha256']:
                    raise ValueError(
                        'Original source bytes changed during sequence encoding: ' + key
                    )
            result.update(
                codec=codec,
                block_frames=block_frames,
                source_files=identities,
                archive_sha256=digest,
                seconds_including_io=time.monotonic() - started,
                selection=dict(
                    encoded_blocks=executed,
                    outer_candidate_rows=outer_candidate_rows,
                    selected_counts=selected,
                    trace_bytes=trace_bytes,
                    trace_complete=trace_complete,
                ),
            )
            summary_temporary = None
            if summary_output is not None:
                raw = (
                    json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
                ).encode()
                with tempfile.NamedTemporaryFile(
                    prefix='.sequence-summary-', dir=summary_output.parent, delete=False
                ) as handle:
                    summary_temporary = Path(handle.name)
                    stack.callback(summary_temporary.unlink, missing_ok=True)
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(summary_temporary, 0o644)
            _remaining(deadline)
            publications.publish(staged, output)
            if summary_temporary is not None:
                publications.publish(summary_temporary, summary_output)
            _remaining(deadline)
        return result


def decode_file(
    input,
    output,
    *,
    binary=None,
    max_work_bytes=256 << 20,
    max_total_bytes=768 << 20,
    max_output_bytes=1 << 30,
    wall_seconds=600,
):
    """Scatter decoded time blocks into a C-order NPY, with bounded output size."""
    import numpy as np
    from trajectory_codec.mesh.mesh_sequence import MeshSequenceReader
    from trajectory_codec.mesh.mesh_archive import _publish_arrays

    output = Path(output).absolute()
    with MeshSequenceReader(
        input,
        max_work_bytes=max_work_bytes,
        max_total_bytes=max_total_bytes,
        wall_seconds=wall_seconds,
    ) as reader:
        metadata = reader.metadata
        n, t, d = metadata['shape']
        dtype = np.dtype(metadata['dtype'])
        total = n * t * d * dtype.itemsize + reader.times.nbytes + reader.triangles.nbytes + 4096
        if type(max_output_bytes) is not int or max_output_bytes < total:
            raise MemoryError('Complete decoded outputs exceed declared disk cap')

        def decode(packet, **options):
            return decode_mesh_block(packet, binary=binary, **options)

        def positions(handle):
            np.lib.format.write_array_header_2_0(
                handle, dict(descr=dtype.str, fortran_order=False, shape=(n, t, d))
            )
            offset = handle.tell()
            handle.truncate(offset + n * t * d * dtype.itemsize)
            for block in range(reader.block_count):
                info = reader.block_info(block)
                record = reader.decode_block(block, decode)
                for row in range(n):
                    handle.seek(offset + (row * t + info.start) * d * dtype.itemsize)
                    handle.write(memoryview(np.ascontiguousarray(record.positions[row])).cast('B'))
                record = None

        sides = [output.with_suffix('.times.npy'), output.with_suffix('.triangles.npy')]
        _publish_arrays(
            [
                (output, positions),
                (sides[0], lambda f: np.save(f, reader.times, allow_pickle=False)),
                (sides[1], lambda f: np.save(f, reader.triangles, allow_pickle=False)),
            ]
        )
        return dict(
            shape=[n, t, d],
            dtype=dtype.str,
            blocks=reader.block_count,
            output=str(output),
            original_source_error_audited=False,
            validation='Payload integrity, dtype, clock, topology and full frame coverage',
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('compress', 'inspect', 'frame', 'decode'):
        s = sub.add_parser(name)
        s.add_argument('input', type=Path)
        s.add_argument('--memory-mib', type=int, default=768)
        s.add_argument('--work-mib', type=int, default=256)
        s.add_argument('--cpu-seconds', type=int, default=600)
        s.add_argument('--wall-seconds', type=float, default=600)
        s.add_argument('--archive-limit-mib', type=int, default=768)
        if name != 'inspect':
            s.add_argument('-o', '--output', type=Path, required=True)
            s.add_argument('--binary', type=Path)
        if name == 'compress':
            s.add_argument('--triangles', type=Path, required=True)
            s.add_argument('--times', type=Path)
            s.add_argument('--epsilon', type=float, required=True)
            s.add_argument('--codec', choices=CODECS, default='temporal')
            s.add_argument('--block-frames', type=int, default=64)
            s.add_argument('--output-dir', type=Path)
        if name == 'frame':
            group = s.add_mutually_exclusive_group(required=True)
            group.add_argument('--index', type=int)
            group.add_argument('--time', type=float)
        if name == 'decode':
            s.add_argument('--output-limit-mib', type=int, default=1024)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    run = None
    owned_run = False
    try:
        if (
            not 1 <= args.work_mib <= min(256, args.memory_mib)
            or args.cpu_seconds < 1
            or not math.isfinite(args.wall_seconds)
            or args.wall_seconds <= 0
            or args.archive_limit_mib < 1
        ):
            raise ValueError('Invalid work, memory, CPU, wall or disk budget')
        from trajectory_codec.cli import set_limits

        set_limits(1, args.memory_mib, args.cpu_seconds)

        def timeout(signum, frame):
            raise TimeoutError('Mesh sequence whole-action wall limit exhausted')

        signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
        limits = dict(
            max_work_bytes=args.work_mib << 20,
            max_total_bytes=args.archive_limit_mib << 20,
            wall_seconds=args.wall_seconds,
        )
        if args.command == 'compress':
            run = (args.output_dir or args.output.with_suffix('.run')).absolute()
            inputs = [args.input.resolve(), args.triangles.resolve()]
            if args.times:
                inputs.append(args.times.resolve())
            if (
                run.is_symlink()
                or run.exists()
                and (not run.is_dir() or any(run.iterdir()))
                or any(run.resolve() == path or run.resolve() in path.parents for path in inputs)
                or args.output.absolute().resolve() == run.resolve()
                or args.output.absolute().resolve().parent == run.resolve()
            ):
                raise ValueError('Run directory must be fresh and distinct from inputs/archive')
            run.mkdir(parents=True, exist_ok=True)
            owned_run = True
            result = compress_file(
                args.input,
                args.output,
                triangles=args.triangles,
                times=args.times,
                epsilon=args.epsilon,
                codec=args.codec,
                binary=args.binary,
                block_frames=args.block_frames,
                trace_path=run / 'blocks.jsonl',
                summary_path=run / 'summary.json',
                **limits,
            )
        elif args.command == 'decode':
            result = decode_file(
                args.input,
                args.output,
                binary=args.binary,
                max_output_bytes=args.output_limit_mib << 20,
                **limits,
            )
        else:
            from trajectory_codec.mesh.mesh_sequence import MeshSequenceReader

            with MeshSequenceReader(args.input, **limits) as reader:
                if args.command == 'inspect':
                    result = dict(
                        reader.metadata,
                        blocks=reader.block_count,
                        complete_bytes=args.input.stat().st_size,
                        integrity='metadata verified; payload checksums verified when read',
                    )
                else:
                    import numpy as np
                    from trajectory_codec.mesh.mesh_archive import _publish_arrays

                    def decode(blob, **options):
                        return decode_mesh_block(blob, binary=args.binary, **options)

                    if args.index is not None:
                        positions = reader.frame(args.index, decode)
                        clock = float(reader.times[args.index])
                        interpolated = False
                    else:
                        left, right, _ = reader.find_time(args.time)
                        positions = reader.sample(args.time, decode)
                        clock = float(reader.times[left]) if left == right else args.time
                        interpolated = left != right
                    _publish_arrays(
                        [
                            (args.output, lambda f: np.save(f, positions, allow_pickle=False)),
                            (
                                args.output.with_suffix('.times.npy'),
                                lambda f: np.save(
                                    f, np.array([clock], dtype='<f8'), allow_pickle=False
                                ),
                            ),
                            (
                                args.output.with_suffix('.triangles.npy'),
                                lambda f: np.save(f, reader.triangles, allow_pickle=False),
                            ),
                        ]
                    )
                    result = dict(
                        output=str(args.output),
                        time=clock,
                        interpolated=interpolated,
                        scope='Original-sample error bound; interpolated-time accuracy is uncertified',
                    )
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, MemoryError, RuntimeError, TimeoutError) as error:
        failure = dict(status='failed', error_type=type(error).__name__, error=str(error))
        if owned_run:
            (run / 'failure.json').write_text(json.dumps(failure, indent=2, sort_keys=True) + '\n')
        print(json.dumps(failure), file=__import__('sys').stderr)
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    raise SystemExit(main())
