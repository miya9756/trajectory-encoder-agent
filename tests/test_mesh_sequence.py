"""Indexed time-block ownership, fresh acceptance and bounded seek contracts."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
import weakref
from unittest.mock import patch
import zlib

import numpy as np
from trajectory_codec import api, container
from trajectory_codec.mesh import mesh_archive, mesh_sequence as sequence
from trajectory_codec.field import Field


def fixture(dtype=np.float32, frames=10):
    clock = np.r_[-0.0, np.cumsum(np.linspace(0.01, 0.21, max(0, frames - 1)))].astype('<f8')
    seed = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype)
    x = (
        seed[:, None, :]
        + np.stack([clock * 0.03, clock**2 * 0.02, np.sin(clock) * 0.01], axis=1)[None]
    ).astype(dtype)
    return x, clock, np.array([[0, 1, 2], [0, 2, 3]], '<u4')


class NativeCallbacks:
    """Real existing complete mesh packets; no source retained by the decoder."""

    def __init__(self):
        self.encoded = []
        self.decoded = []
        self.last_decoded = None

    def encode(self, x, times, faces, epsilon, **options):
        self.encoded.append(
            dict(shape=x.shape, work=options['max_work_bytes'], wall=options['wall_seconds'])
        )
        packet = api.encode(
            x,
            times,
            np.ones(x.shape[:2], bool),
            epsilon,
            'raw-zstd',
            threads=1,
            max_work_bytes=options['max_work_bytes'],
        )
        native = mesh_archive.native_archive(
            [packet], x.shape, x.dtype.str, len(x), max_work_bytes=options['max_work_bytes']
        )
        blob = mesh_archive.pack_mesh(native, faces, max_work_bytes=options['max_work_bytes'])
        # This intentionally does not assert acceptance: the sequence writer
        # must independently decode and audit the complete payload anyway.
        return blob, dict(audit_passed=False)

    def decode(self, packet, **options):
        self.decoded.append(
            dict(bytes=len(packet), work=options['max_work_bytes'], wall=options['wall_seconds'])
        )
        record = mesh_archive.unpack_mesh(
            packet, max_work_bytes=options['max_work_bytes'], threads=1
        )
        self.last_decoded = weakref.ref(record.positions)
        return record


class MeshSequenceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='mesh sequence ')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.number = 0
        self.x, self.times, self.faces = fixture()
        self.callbacks = NativeCallbacks()

    def path(self):
        self.number += 1
        return self.folder / f'sequence{self.number}.mseq'

    def write(self, *, x=None, times=None, faces=None, block_frames=3, blocks=None, **options):
        x = self.x if x is None else x
        times = self.times if times is None else times
        faces = self.faces if faces is None else faces
        output = self.path()
        if blocks is None:
            blocks = (
                x[:, first : first + block_frames, :].copy()
                for first in range(0, x.shape[1], block_frames)
            )
        arguments = dict(
            shape=x.shape,
            dtype=x.dtype,
            epsilon=0.001,
            encode_block=self.callbacks.encode,
            decode_block=self.callbacks.decode,
            block_frames=block_frames,
            max_work_bytes=64 << 20,
        )
        arguments.update(options)
        result = sequence.write_sequence(output, blocks, times, faces, **arguments)
        return output, result

    def test_original_triangle_dtype_is_preserved_and_uint32_header_is_unchanged(self):
        plain, _ = self.write()
        with sequence.MeshSequenceReader(plain, max_work_bytes=64 << 20) as reader:
            self.assertNotIn('topology_dtype', reader.metadata)
            self.assertEqual(reader.triangles.dtype, np.dtype('<u4'))
        for dtype in ('<i8', '<u2', '<i4'):
            with self.subTest(dtype=dtype):
                path, _ = self.write(faces=self.faces.astype(dtype))
                with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
                    self.assertEqual(reader.metadata['topology_dtype'], dtype)
                    self.assertEqual(reader.triangles.dtype, np.dtype(dtype))
                    np.testing.assert_array_equal(reader.triangles, self.faces)
                    verified = reader.verify_all(self.callbacks.decode)
                    self.assertEqual(verified['blocks_verified'], reader.block_count)

    def changed(
        self, path, *, metadata=None, index=None, clock=None, topology=None, prefix=None, tail=b''
    ):
        """Rebuild checksummed side-info so semantic tamper reaches validation."""
        raw = path.read_bytes()
        fields = list(sequence.PREFIX.unpack_from(raw))
        _, hs, cs, fs, isz, _, _ = fields
        cursor = sequence.PREFIX.size
        header = json.loads(raw[cursor : cursor + hs])
        cursor += hs
        clock_raw = raw[cursor : cursor + cs]
        cursor += cs
        topo = raw[cursor : cursor + fs]
        cursor += fs
        idx = bytearray(raw[cursor : cursor + isz])
        cursor += isz
        payload = raw[cursor:]
        if metadata:
            metadata(header)
        if clock:
            clock_raw = clock(clock_raw)
        if topology:
            topo = topology(topo)
        new_header = sequence._encode_header(header)
        shift = len(new_header) - hs + len(clock_raw) - cs + len(topo) - fs
        for block in range(isz // sequence.INDEX.size):
            values = list(sequence.INDEX.unpack_from(idx, block * sequence.INDEX.size))
            values[2] += shift
            if index:
                index(block, values)
            sequence.INDEX.pack_into(idx, block * sequence.INDEX.size, *values)
        parts = new_header + clock_raw + topo + idx
        size = sequence.PREFIX.size + len(parts) + len(payload) + len(tail)
        fields = [
            sequence.MAGIC,
            len(new_header),
            len(clock_raw),
            len(topo),
            len(idx),
            size,
            hashlib.sha256(parts).digest(),
        ]
        if prefix:
            prefix(fields)
        output = self.path()
        output.write_bytes(sequence.PREFIX.pack(*fields) + parts + payload + tail)
        return output

    def test_complete_roundtrip_ownership_boundaries_dtype_clock_and_singleton_tail(self):
        for dtype in (np.float32, np.float64):
            x, t, f = fixture(dtype)
            path, result = self.write(x=x, times=t, faces=f)
            self.assertEqual(result['block_count'], 4)
            self.assertEqual(result['visible_samples'], 40)
            self.assertEqual(result['boundary_frame_audits'], 7)
            self.assertEqual(result['max_error'], 0.0)
            self.assertEqual(result['rms_error'], 0.0)
            self.assertEqual(result['complete_bytes'], path.stat().st_size)
            with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
                self.assertEqual(
                    reader.metadata['source']
                    if 'source' in reader.metadata
                    else reader.metadata['dtype'],
                    x.dtype.str,
                )
                self.assertEqual(reader.times.tobytes(), t.tobytes())
                np.testing.assert_array_equal(reader.triangles, f)
                self.assertFalse(reader.times.flags.writeable)
                self.assertFalse(reader.triangles.flags.writeable)
                self.assertEqual(
                    [(reader.block_info(i).start, reader.block_info(i).stop) for i in range(4)],
                    [(0, 3), (3, 6), (6, 9), (9, 10)],
                )
                for frame in (0, 2, 3, 8, 9):
                    np.testing.assert_array_equal(
                        reader.frame(frame, self.callbacks.decode), x[:, frame, :]
                    )
                    self.assertEqual(reader.find_frame(frame), frame // 3)
                self.assertEqual(reader.verify_all(self.callbacks.decode)['blocks_verified'], 4)
                for bad in (-1, 10, True):
                    with self.assertRaises(ValueError):
                        reader.frame(bad, self.callbacks.decode)

    def test_seek_reads_only_metadata_and_requested_payload(self):
        path, _ = self.write()
        reads = []
        original = sequence.MeshSequenceReader._read

        def observed(reader, size):
            reads.append((reader._handle.tell(), size))
            return original(reader, size)

        with patch.object(sequence.MeshSequenceReader, '_read', observed), patch.object(
            Path, 'read_bytes', side_effect=AssertionError('no whole-file read')
        ):
            with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
                info = reader.block_info(2)
                before = len(reads)
                np.testing.assert_array_equal(
                    reader.frame(7, self.callbacks.decode), self.x[:, 7, :]
                )
                self.assertEqual(reads[before:], [(info.offset, info.length)])
                self.assertLess(sum(size for _, size in reads), path.stat().st_size)

    def test_linear_seek_across_block_boundary_retains_only_one_frame(self):
        path, _ = self.write()
        last = []
        work = []

        def decoded(packet, **options):
            if last:
                self.assertIsNone(last[-1]())
            record = self.callbacks.decode(packet, **options)
            last.append(weakref.ref(record.positions))
            work.append(options['max_work_bytes'])
            return record

        with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
            when = (self.times[2] + self.times[3]) * 0.5
            actual = reader.sample(when, decoded)
            expected = (
                0.5 * self.x[:, 2, :].astype(float) + 0.5 * self.x[:, 3, :].astype(float)
            ).astype(self.x.dtype)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(len(last), 2)
            self.assertIsNone(last[-1]())
            # Packet lengths can differ; retained first-frame reservation is
            # checked exactly against each block's independent packet length.
            first = reader.block_info(0)
            second = reader.block_info(1)
            self.assertEqual(
                work[1] - work[0], first.length - second.length - self.x[:, 0, :].nbytes
            )
            for frame in (0, 3, 9):
                np.testing.assert_array_equal(
                    reader.sample(float(self.times[frame]), decoded), self.x[:, frame, :]
                )
            for bad in (-1.0, float(self.times[-1] + 1), float('nan'), True):
                with self.assertRaises(ValueError):
                    reader.find_time(bad)

    def test_extreme_finite_clock_and_position_interpolation_avoids_overflow(self):
        clock = np.array([-1e308, 0.0, 1e308])
        x = np.zeros((4, 3, 3), np.float64)
        x[:, 0, :] = -1e308
        x[:, 2, :] = 1e308
        path, _ = self.write(x=x, times=clock, block_frames=1)
        with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
            np.testing.assert_array_equal(
                reader.sample(-5e307, self.callbacks.decode), np.full((4, 3), -5e307)
            )
            np.testing.assert_array_equal(
                reader.sample(5e307, self.callbacks.decode), np.full((4, 3), 5e307)
            )
        # Difference across opposite endpoints itself overflows, even though
        # the middle seek time and convex result are finite.
        clock = np.array([-1e308, 1e308])
        x = np.array([[-1e308, 1e308]] * 12).reshape(4, 2, 3)
        path, _ = self.write(x=x, times=clock, block_frames=1)
        with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
            self.assertEqual(reader.find_time(0.0), (0, 1, 0.5))
            self.assertTrue(np.isfinite(reader.sample(0.0, self.callbacks.decode)).all())

    def test_fresh_original_source_audit_cannot_be_bypassed_by_metrics(self):
        def shifted(packet, **options):
            r = self.callbacks.decode(packet, **options)
            return Field(r.positions + 0.01, r.times, triangles=r.triangles, metadata=r.metadata)

        output = self.path()
        with self.assertRaisesRegex(ValueError, 'source-position audit'):
            sequence.write_sequence(
                output,
                (
                    self.x[:, :3].copy(),
                    self.x[:, 3:6].copy(),
                    self.x[:, 6:9].copy(),
                    self.x[:, 9:].copy(),
                ),
                self.times,
                self.faces,
                shape=self.x.shape,
                dtype=self.x.dtype,
                epsilon=0.001,
                encode_block=self.callbacks.encode,
                decode_block=shifted,
                block_frames=3,
                max_work_bytes=64 << 20,
            )
        self.assertFalse(output.exists())
        self.assertEqual(list(self.folder.glob('*.partial')), [])

    def test_callback_global_identity_mutation_cannot_publish(self):
        before = sequence._hash_array(self.faces)
        # The same element bytes under another dtype/shape are another identity.
        self.assertNotEqual(before, sequence._hash_array(self.faces.view('u1')))
        self.assertNotEqual(before, sequence._hash_array(self.faces.reshape(-1)))
        for kind in ('clock', 'faces'):
            mutated = False

            def encoder(x, times, faces, epsilon, **options):
                nonlocal mutated
                if not mutated:
                    if kind == 'clock':
                        owner = times
                        while isinstance(owner.base, np.ndarray):
                            owner = owner.base
                        owner.flags.writeable = True
                        owner[0] = 0.001
                    else:
                        faces.flags.writeable = True
                        faces[:] = faces[::-1]
                    mutated = True
                return self.callbacks.encode(x, times, faces, epsilon, **options)

            with self.subTest(kind=kind), self.assertRaisesRegex(
                ValueError, 'clock/topology identity'
            ):
                self.write(encode_block=encoder)
            self.assertEqual(list(self.folder.glob('*.partial')), [])
        self.assertEqual(list(self.folder.glob('*.mseq')), [])
        np.testing.assert_array_equal(self.faces, np.array([[0, 1, 2], [0, 2, 3]], '<u4'))

    def test_decoded_identity_mismatch_rejected_on_write_and_seek(self):
        path, _ = self.write()
        for kind in ('dtype', 'clock', 'faces', 'shape', 'nonfinite'):

            def wrong(packet, **options):
                r = self.callbacks.decode(packet, **options)
                x = r.positions.copy()
                t = r.times.copy()
                f = r.triangles.copy()
                if kind == 'dtype':
                    x = x.astype(np.float64)
                elif kind == 'clock':
                    t[0] = 0.0  # lose exact original negative-zero bit
                elif kind == 'faces':
                    f = f[::-1].copy()
                elif kind == 'shape':
                    x = x[:-1]
                else:
                    x[0, 0, 0] = np.nan
                return Field(x, t, triangles=f, metadata=r.metadata)

            with self.subTest(kind=kind), sequence.MeshSequenceReader(
                path, max_work_bytes=64 << 20
            ) as reader:
                with self.assertRaises(ValueError):
                    reader.decode_block(0, wrong)

    def test_semantic_index_tamper_and_strict_metadata_reject_after_valid_checksum(self):
        path, _ = self.write()
        changes = [
            lambda i, v: v.__setitem__(0, v[0] + 1) if i == 1 else None,
            lambda i, v: v.__setitem__(1, v[1] + 1) if i == 0 else None,
            lambda i, v: v.__setitem__(2, v[2] - 1) if i == 1 else None,
            lambda i, v: v.__setitem__(2, v[2] + 1) if i == 1 else None,
            lambda i, v: v.__setitem__(3, sequence.MAX_BLOCK_BYTES + 1) if i == 0 else None,
            lambda i, v: v.__setitem__(2, 2**64 - 1) if i == 0 else None,
        ]
        for change in changes:
            with self.subTest(index=change), self.assertRaises(ValueError):
                sequence.MeshSequenceReader(self.changed(path, index=change))
        for change in (
            dict(schema=True),
            dict(full_coverage=1),
            dict(block_count=True),
            dict(vertex_ids='sorted'),
            dict(dtype='<f2'),
        ):
            with self.subTest(metadata=change), self.assertRaises((ValueError, MemoryError)):
                sequence.MeshSequenceReader(self.changed(path, metadata=lambda m: m.update(change)))
        with self.assertRaises(ValueError):
            sequence.MeshSequenceReader(self.changed(path, tail=b'bad'))

    def test_checksums_truncation_global_clock_and_other_block_corruption(self):
        path, _ = self.write()
        raw = path.read_bytes()
        for broken in (raw[:-1], raw + b'x', raw[: sequence.PREFIX.size - 1]):
            p = self.path()
            p.write_bytes(broken)
            with self.assertRaises(ValueError):
                sequence.MeshSequenceReader(p)
        fields = list(sequence.PREFIX.unpack_from(raw))
        fields[-1] = b'0' * 32
        p = self.path()
        p.write_bytes(sequence.PREFIX.pack(*fields) + raw[sequence.PREFIX.size :])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            sequence.MeshSequenceReader(p)

        def bad_clock(value):
            a = np.frombuffer(value, '<f8').copy()
            a[3] = a[2]
            return a.tobytes()

        with self.assertRaisesRegex(ValueError, 'clock'):
            sequence.MeshSequenceReader(self.changed(path, clock=bad_clock))
        with sequence.MeshSequenceReader(path) as reader:
            info = reader.block_info(2)
        corrupted = bytearray(raw)
        corrupted[info.offset + info.length - 1] ^= 1
        p = self.path()
        p.write_bytes(corrupted)
        with sequence.MeshSequenceReader(p, max_work_bytes=64 << 20) as reader:
            np.testing.assert_array_equal(reader.frame(0, self.callbacks.decode), self.x[:, 0, :])
            with self.assertRaisesRegex(ValueError, 'block checksum'):
                reader.verify_all(self.callbacks.decode)

    def test_topology_raw_shape_and_zstd_decompression_bombs_rejected(self):
        path, _ = self.write()

        def replace_faces(packet):
            return container.pack(
                {'triangles': np.zeros((3, 3), '<u4')},
                dict(schema=1, vertices=4),
                compression='zstd',
            )

        with self.assertRaisesRegex(ValueError, 'topology'):
            sequence.MeshSequenceReader(self.changed(path, topology=replace_faces))

        def bomb(packet):
            # Keep a small declared descriptor but give Zstd a larger content
            # size, with checksums recalculated at both framing layers.
            import zstandard

            magic, hs, _ = container.PREFIX.unpack_from(packet)
            header = packet[container.PREFIX.size : container.PREFIX.size + hs]
            payload = zstandard.ZstdCompressor().compress(b'\0' * (2 << 20))
            crc = zlib.crc32(payload, zlib.crc32(header))
            return container.PREFIX.pack(magic, len(header), crc) + header + payload

        with self.assertRaisesRegex(ValueError, 'content size'):
            sequence.MeshSequenceReader(self.changed(path, topology=bomb))

    def test_prefix_caps_precede_json_or_large_side_information_reads(self):
        path, _ = self.write()
        raw = path.read_bytes()
        fields = list(sequence.PREFIX.unpack_from(raw))
        for field, value in (
            (1, sequence.MAX_HEADER_BYTES + 1),
            (2, sequence.MAX_FRAMES * 8 + 8),
            (3, sequence.MAX_TOPOLOGY_BYTES + 1),
            (4, sequence.MAX_INDEX_BYTES + sequence.INDEX.size),
        ):
            values = fields.copy()
            values[field] = value
            p = self.path()
            p.write_bytes(sequence.PREFIX.pack(*values) + raw[sequence.PREFIX.size :])
            with patch.object(
                sequence.json,
                'loads',
                side_effect=AssertionError('must reject before JSON allocation'),
            ):
                with self.assertRaises(ValueError):
                    sequence.MeshSequenceReader(p)

    def test_caps_deadline_missing_extra_blocks_and_callback_failure_never_publish(self):
        for options in (
            dict(block_frames=0),
            dict(block_frames=4097),
            dict(max_work_bytes=1 << 20),
            dict(max_total_bytes=100),
            dict(deadline=1e-12),
        ):
            with self.subTest(options=options), self.assertRaises(
                (ValueError, MemoryError, TimeoutError)
            ):
                self.write(**options)
        with self.assertRaises(ValueError):
            self.write(blocks=[])
        complete = [self.x[:, start : start + 3].copy() for start in range(0, 10, 3)]
        with self.assertRaises(ValueError):
            self.write(blocks=complete + [self.x[:, :1].copy()])
        with self.assertRaises(MemoryError):
            sequence._shape([8192, 4096, 3], '<f4', 4096)
        with self.assertRaises(MemoryError):
            sequence._shape([4, sequence.MAX_FRAMES, 3], '<f4', 1)

        def failure(*args, **options):
            raise RuntimeError('callback failure')

        with self.assertRaisesRegex(RuntimeError, 'callback failure'):
            self.write(encode_block=failure)
        self.assertEqual(list(self.folder.glob('*.partial')), [])

    def test_source_window_preflight_rejects_before_entering_generator(self):
        entered = []

        def blocks():
            entered.append(True)
            raise AssertionError('marginal request must reject before source allocation')
            yield None

        metadata = sequence._metadata(self.x.shape, self.x.dtype.str, 3, 0.001, len(self.faces))
        header = sequence._encode_header(metadata)
        topology = container.pack(
            {'triangles': self.faces}, dict(schema=1, vertices=len(self.x)), compression='zstd'
        )
        persistent = (
            sequence._persistent(
                len(header),
                self.times.nbytes,
                len(topology),
                4 * sequence.INDEX.size,
                self.faces.nbytes,
                self.faces.nbytes,
            )
            + sequence._SOURCE_IO_RESERVE
        )
        maximum_source = len(self.x) * 3 * 3 * self.x.dtype.itemsize
        marginal = persistent + maximum_source + sequence._AUDIT_RESERVE - 1
        with self.assertRaisesRegex(MemoryError, 'source window'):
            self.write(blocks=blocks(), max_work_bytes=marginal)
        self.assertEqual(entered, [])
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_timeout_immediately_after_link_creation_rolls_back_owned_output(self):
        real_link = os.link

        def linked_then_interrupted(source, target):
            real_link(source, target)
            raise TimeoutError('deadline after successful link syscall')

        with patch.object(sequence.os, 'link', side_effect=linked_then_interrupted):
            with self.assertRaisesRegex(TimeoutError, 'successful link'):
                self.write()
        self.assertEqual(list(self.folder.glob('*.mseq')), [])
        self.assertEqual(list(self.folder.glob('*.partial')), [])

    def test_existing_output_and_publication_race_preserve_other_owner(self):
        output = self.path()
        output.write_bytes(b'original')
        with self.assertRaises(ValueError):
            sequence.write_sequence(
                output,
                [],
                self.times,
                self.faces,
                shape=self.x.shape,
                dtype=self.x.dtype,
                epsilon=0.001,
                encode_block=self.callbacks.encode,
                decode_block=self.callbacks.decode,
                block_frames=3,
            )
        self.assertEqual(output.read_bytes(), b'original')
        real_link = os.link

        def race(source, target):
            Path(target).write_bytes(b'other owner')
            return real_link(source, target)

        with patch.object(sequence.os, 'link', side_effect=race):
            with self.assertRaises(FileExistsError):
                self.write()
        self.assertTrue(any(p.read_bytes() == b'other owner' for p in self.folder.glob('*.mseq')))
        self.assertEqual(list(self.folder.glob('*.partial')), [])

    def test_writer_and_cross_block_reader_work_reserves_and_source_release(self):
        source_refs = []

        def blocks():
            for first in range(0, 10, 3):
                if source_refs:
                    self.assertIsNone(source_refs[-1]())
                block = self.x[:, first : first + 3].copy()
                source_refs.append(weakref.ref(block))
                yield block
                block = None

        path, result = self.write(blocks=blocks())
        self.assertIsNone(source_refs[-1]())
        with sequence.MeshSequenceReader(path, max_work_bytes=64 << 20) as reader:
            for i, (encoded, decoded) in enumerate(
                zip(self.callbacks.encoded, self.callbacks.decoded)
            ):
                local = self.x[:, reader.block_info(i).start : reader.block_info(i).stop].nbytes
                self.assertLess(encoded['work'], (64 << 20) - local)
                self.assertEqual(decoded['work'], encoded['work'] - reader.block_info(i).length)
        self.assertEqual(result['fresh_block_decodes'], 4)


if __name__ == '__main__':
    unittest.main()
