"""The single decoded record and the single resource budget."""

import subprocess
import sys
import time
import unittest

from trajectory_codec.field import Field
from trajectory_common import budget
from trajectory_common.budget import Budget


class FieldTests(unittest.TestCase):
    def test_scope_follows_the_members_that_are_set(self):
        self.assertEqual(Field('x', 't', 'v').scope, 'points')
        self.assertEqual(Field('x', 't', triangles='f').scope, 'mesh')
        self.assertEqual(Field('x', 't', 'v', track_ids='i').scope, 'observed')

    def test_absent_members_are_none_and_metadata_is_not_shared(self):
        a, b = Field('x', 't'), Field('x', 't')
        for name in ('valid', 'triangles', 'track_ids', 'labels', 'retained_tracks'):
            self.assertIsNone(getattr(a, name))
        self.assertIsNot(a.metadata, b.metadata)
        with self.assertRaises(AttributeError):
            a.positions = 'y'

    def test_every_decoder_family_returns_the_same_record_type(self):
        import numpy as np
        from trajectory_agent import archive
        from trajectory_codec import api, observed_archive
        from trajectory_codec.mesh import mesh_archive

        x = np.linspace(0, 1, 4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3)
        clock = np.arange(5, dtype=np.float64)
        mask = np.ones((4, 5), bool)
        faces = np.array([[0, 1, 2], [1, 2, 3]], np.uint32)
        packet = api.encode(x, clock, mask, 0.01, 'delta')
        mesh = mesh_archive.pack_mesh(
            mesh_archive.native_archive([packet], x.shape, '<f4', 4), faces
        )
        observed, _ = observed_archive.encode_candidate(
            x, clock, mask, 0.01, method='delta', track_ids=np.arange(4, dtype=np.uint32)
        )
        scopes = [type(archive.decode_archive(b)) for b in (packet, mesh, observed)]
        self.assertEqual(scopes, [Field] * 3)
        self.assertEqual(
            [archive.decode_archive(b).scope for b in (packet, mesh, observed)],
            ['points', 'mesh', 'observed'],
        )

    def test_modules_import_no_numerical_package(self):
        code = (
            'import sys, trajectory_codec.field, trajectory_common.budget;'
            "assert 'numpy' not in sys.modules"
        )
        subprocess.run([sys.executable, '-c', code], check=True, timeout=10)


class BudgetTests(unittest.TestCase):
    def test_one_set_of_workspace_bounds(self):
        self.assertEqual(budget.work_bytes(budget.MIN_WORK_BYTES), 1 << 20)
        self.assertEqual(budget.work_bytes(budget.MAX_WORK_BYTES), 8 << 30)
        for bad in (0, (1 << 20) - 1, (8 << 30) + 1, True, 1.5e8, None, '1'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                budget.work_bytes(bad)

    def test_public_entry_points_share_the_bounds(self):
        from trajectory_agent import archive
        from trajectory_codec.mesh import mesh_identity

        self.assertIs(mesh_identity.work_bytes, budget.work_bytes)
        for bad in (0, (8 << 30) + 1, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                archive.decode_archive(b'', max_work_bytes=bad)

    def test_start_validates_and_deadline_expires(self):
        self.assertIsNone(Budget.start().remaining())
        self.assertGreater(Budget.start(wall=5).remaining(), 4)
        expired = Budget(deadline=time.monotonic() - 1)
        with self.assertRaises(TimeoutError):
            expired.remaining()
        for options in (dict(wall=0), dict(wall=float('inf')), dict(wall=True), dict(threads=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Budget.start(**options)

    def test_reserve_charges_retained_bytes(self):
        base = Budget.start(64 << 20)
        self.assertEqual(base.reserve(16 << 20).work_bytes, 48 << 20)
        self.assertEqual(base.reserve(0), base)
        with self.assertRaises(MemoryError):
            base.reserve(64 << 20)
        with self.assertRaises(ValueError):
            base.reserve(-1)


if __name__ == '__main__':
    unittest.main()
