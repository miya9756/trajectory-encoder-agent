"""``trajectory_agent.decode``: every format by its magic, from bytes or a path."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from trajectory_agent import compress, decode, player_fields, tiled_field
from trajectory_agent.archive import decode_archive
from trajectory_common.budget import Budget
from tests.test_entry import example, worst
from tests.test_mdz_models import fixture as mesh_fixture
from tests.test_tiled_field import field as point_field

ROOT = Path(__file__).resolve().parents[1]


class EveryFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.valid = point_field()
        cls.mesh, cls.clock, cls.faces = mesh_fixture()
        tiles = dict(
            valid=cls.valid, tile_tracks=64, candidates=['native-delta'], scope='observed-field'
        )
        cls.files = dict(
            stream=compress(cls.x, epsilon=0.01, valid=cls.valid, profile='quick').data,
            archive=compress(cls.mesh, epsilon=0.005, triangles=cls.faces, times=cls.clock).data,
            tiled=compress(cls.x, epsilon=0.01, **tiles).data,
            sequence=compress(
                cls.mesh, epsilon=0.005, triangles=cls.faces, times=cls.clock, block_frames=4
            ).data,
        )
        position, rotvec, _, times, ply = example('make_splat_example').scene(300, 20)
        cls.position = position
        cls.files['splats'] = compress(
            position,
            rotvec=rotvec,
            ply=ply,
            times=times,
            epsilon=dict(position=0.002, rotvec=0.004),
            allow_reorder=True,
            profile='fast',
            palette_entries=32,
            kmeans_iters=1,
        ).data

    def check(self, name, record):
        if name in ('stream', 'tiled'):
            self.assertLessEqual(worst(self.x, record.positions, self.valid), 0.01)
            self.assertTrue(np.array_equal(record.valid, self.valid))
        elif name == 'splats':
            self.assertLessEqual(worst(self.position, record.position), 0.002)
        else:
            self.assertLessEqual(worst(self.mesh, record.positions), 0.005)
            self.assertTrue(np.array_equal(record.triangles, self.faces))
            self.assertTrue(np.array_equal(record.times, self.clock))

    def test_bytes_and_paths_decode_to_the_same_record(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, data in self.files.items():
                with self.subTest(format=name):
                    path = Path(folder) / name
                    path.write_bytes(data)
                    from_bytes, from_path = decode(data), decode(path)
                    self.check(name, from_bytes)
                    self.check(name, from_path)
                    first = getattr(from_bytes, 'positions', getattr(from_bytes, 'position', None))
                    second = getattr(from_path, 'positions', getattr(from_path, 'position', None))
                    self.assertEqual(first.tobytes(), second.tobytes())

    def test_a_stream_keeps_its_methods_and_no_coverage_members(self):
        record = decode(self.files['stream'])
        self.assertEqual(record.scope, 'points')
        self.assertEqual(sum(record.metadata['methods'].values()), 3)
        self.assertIsNone(record.retained_tracks)

    def test_sources_unknown_bytes_and_truncations_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'source scene'):
            decode(b'4EVER\0\0\0' + bytes(64))
        with self.assertRaises(ValueError):
            decode(b'not an archive at all')
        for name in ('stream', 'tiled', 'sequence'):
            with self.subTest(format=name), self.assertRaises((ValueError, MemoryError)):
                decode(self.files[name][:-7])
        with self.assertRaises(TypeError):
            decode(12)
        with self.assertRaises(ValueError):
            decode(self.files['archive'], decoders={'unknown': '/bin/true'})

    def test_an_expired_budget_stops_before_decoding(self):
        late = Budget(256 << 20, time.monotonic() - 1, 1)
        for name in ('stream', 'archive', 'tiled'):
            with self.subTest(format=name), self.assertRaises(TimeoutError):
                decode(self.files[name], budget=late)


class TiledContainers(unittest.TestCase):
    """The decoder registry routes a tiled container, so every reader opens it."""

    def setUp(self):
        self.x, self.valid = point_field()
        self.blob = compress(
            self.x,
            epsilon=0.01,
            valid=self.valid,
            tile_tracks=64,
            candidates=['native-delta'],
            scope='observed-field',
        ).data

    def test_the_common_decoder_and_the_player_open_a_tiled_field(self):
        record = decode_archive(self.blob)
        self.assertLessEqual(worst(self.x, record.positions, self.valid), 0.01)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tiled.trc'
            path.write_bytes(self.blob)
            index = player_fields.open_archive(path)
            self.assertIsInstance(index, player_fields.FieldArchive)

    def test_the_decode_command_writes_a_tiled_field(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'tiled.trc').write_bytes(self.blob)
            result = subprocess.run(
                [sys.executable, '-m', 'trajectory_agent', 'decode', 'tiled.trc']
                + ['--output-dir', 'decoded'],
                cwd=folder,
                env=dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1'),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            positions = np.load(folder / 'decoded' / 'X.npy')
            self.assertLessEqual(worst(self.x, positions, self.valid), 0.01)
            metadata = json.loads((folder / 'decoded' / 'metadata.json').read_text())
            self.assertEqual(metadata['decoded_metadata']['kind'], tiled_field.KIND)

    def test_the_tiles_share_one_deadline(self):
        with self.assertRaises(TimeoutError):
            tiled_field.decode_tiled_field(self.blob, deadline=time.monotonic() - 1)


if __name__ == '__main__':
    unittest.main()
