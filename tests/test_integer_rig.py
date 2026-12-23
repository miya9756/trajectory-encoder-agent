"""Integer rig: exact arithmetic, frozen identity, layering and MDZ composition.

The composition tests use the test-only transparent MDZ transport; its raw
bytes are not compression measurements.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.test_integer_basis import AnyBoundMdz
from tests.test_mdz_models import TransparentMdz, fixture
from trajectory_codec import api, container
from trajectory_codec.author import reference_mdz_models as ref
from trajectory_codec.author import reference_mdz_pipeline as pipeline
from trajectory_codec.native import integer_basis as basis
from trajectory_codec.native import integer_rig as rig
from trajectory_codec.native import layered_base as layered
from trajectory_codec.native.temporal_layout import _bitplanes

EPSILON = 0.005
WORK = 256 << 20


def jointed_fixture(vertices=96):
    """Two rigid halves turning about different axes, with a blended seam."""
    rng = np.random.default_rng(11)
    rest = rng.uniform(-1, 1, (vertices, 3))
    clock = np.linspace(0.0, 1.0, 9)
    x = np.empty((vertices, 9, 3))
    for frame, s in enumerate(clock):
        a, b = 0.9 * s, -0.6 * s
        left = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        right = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        share = np.clip(rest[:, :1] * 4 + 0.5, 0, 1)
        x[:, frame] = (1 - share) * (rest @ left.T) + share * (rest @ right.T + [0.2 * s, 0, 0])
    return x.astype(np.float32), clock


def exact(arrays, step, vertex, frame, axis):
    """The decoder's value from arbitrary-precision integers and scalar doubles."""
    total = 0.0
    for slot in range(rig.INFLUENCES):
        b = int(arrays['bone'][vertex, slot])
        w, x, y, z = (int(v) for v in arrays['rotation'][b, frame])
        rows = (
            (w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z),
        )
        offset = [int(arrays['rest'][vertex, j]) - int(arrays['centre'][b, j]) for j in range(3)]
        turned = sum(rows[axis][j] * offset[j] for j in range(3))
        assert abs(turned) < 1 << 62
        placed = float(turned) / float(w * w + x * x + y * y + z * z)
        placed = placed + float(
            int(arrays['centre'][b, axis]) + int(arrays['translation'][b, frame, axis])
        )
        total = total + float(int(arrays['weight'][vertex, slot])) * placed
    return total * (step / 255.0)


class IntegerRigModel(unittest.TestCase):
    def setUp(self):
        self.x, self.clock = jointed_fixture()

    def model(self, profile='rig16', epsilon=EPSILON):
        blob = rig.fit_model(self.x, profile, epsilon)
        return blob, rig.decode_model(blob, self.x.shape, profile, WORK)

    def test_prediction_matches_arbitrary_precision_integers(self):
        _, (arrays, step) = self.model()
        predicted = rig.predict(arrays, step)
        for vertex, frame, axis in ((0, 0, 0), (3, 4, 1), (95, 8, 2), (17, 2, 0), (50, 7, 1)):
            self.assertEqual(
                predicted[vertex, frame, axis], exact(arrays, step, vertex, frame, axis)
            )

    def test_stored_rotations_are_integers_and_weights_are_convex(self):
        _, (arrays, step) = self.model()
        self.assertEqual(step, EPSILON * rig.STEP)
        self.assertEqual(arrays['rotation'].dtype, np.int64)
        self.assertTrue(np.all(arrays['weight'] >= 0))
        np.testing.assert_array_equal(arrays['weight'].sum(axis=1), 255)
        self.assertTrue(np.all(np.diff(arrays['weight'][:, :3], axis=1) <= 0))
        matrix, norm = rig.rotation_integers(arrays['rotation'])
        turn = matrix / norm[:, :, None, None]
        identity = np.einsum('btij,btkj->btik', turn, turn)
        np.testing.assert_allclose(identity, np.broadcast_to(np.eye(3), identity.shape), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(turn), 1.0, atol=1e-12)

    def test_base_follows_a_jointed_motion(self):
        _, (arrays, step) = self.model()
        error = np.sqrt(((self.x - rig.predict(arrays, step)) ** 2).sum(axis=-1))
        still = np.sqrt(((self.x - self.x[:, :1]) ** 2).sum(axis=-1))
        self.assertGreater(still.max(), 0.5)
        self.assertLess(error.max(), 8 * EPSILON)

    def test_bones_are_fitted_on_a_part_of_a_large_field(self):
        cases = ((96, 16), (511, 32), (1024, 32), (1535, 64), (2048, 64), (8192, 64))
        self.assertEqual([rig.fit_stride(n, bones) for n, bones in cases], [1, 1, 2, 2, 4, 4])
        # More bones need more vertices to be fitted on.
        self.assertEqual([rig.fit_stride(n, 128) for n in (1023, 2048, 4096)], [1, 2, 4])
        x, _ = jointed_fixture(2300)
        with mock.patch.object(rig, '_fit_vertices', wraps=rig._fit_vertices) as fit:
            blob = rig.fit_model(x, 'rig16', EPSILON)
        self.assertEqual(fit.call_count, 1)
        part, bones = fit.call_args[0]
        self.assertEqual(bones, 16)
        np.testing.assert_array_equal(part, x[::4].astype(np.float64))
        self.assertEqual(blob, rig.fit_model(x.copy(), 'rig16', EPSILON))
        arrays, step = rig.decode_model(blob, x.shape, 'rig16', WORK)
        # Every vertex has its own rest position, bones and weights.
        self.assertEqual(arrays['weight'].shape, (2300, rig.INFLUENCES))
        self.assertTrue((arrays['weight'].sum(axis=1) == 255).all())
        error = np.sqrt(((x - rig.predict(arrays, step)) ** 2).sum(axis=-1))
        # The fit on all vertices is closer, by less than a factor of two here.
        with mock.patch.object(rig, 'FIT_STRIDE', 1):
            full = rig.fit_model(x, 'rig16', EPSILON)
        self.assertNotEqual(full, blob)
        arrays, step = rig.decode_model(full, x.shape, 'rig16', WORK)
        closer = np.sqrt(((x - rig.predict(arrays, step)) ** 2).sum(axis=-1))
        self.assertLess(np.sqrt((closer**2).mean()), np.sqrt((error**2).mean()))
        self.assertLess(np.sqrt((error**2).mean()), 2 * np.sqrt((closer**2).mean()))
        # The worst single vertex follows the linear-algebra library: 1.48 times
        # the full fit's with NumPy 1.24, 2.01 times with NumPy 2.2 and 2.5.
        self.assertLess(error.max(), 3 * closer.max())

    def test_bones_are_limited_by_the_field_and_precision_follows_tolerance(self):
        blob, (arrays, _) = self.model('rig128')
        self.assertEqual(arrays['centre'].shape, (96 // rig.MIN_VERTICES_PER_BONE, 3))
        self.assertLess(len(rig.fit_model(self.x, 'rig128', 100 * EPSILON)), len(blob))
        few = self.x[:12]
        small = rig.fit_model(few, 'rig16', EPSILON)
        arrays, step = rig.decode_model(small, few.shape, 'rig16', WORK)
        self.assertEqual(len(arrays['centre']), 1)
        np.testing.assert_array_equal(arrays['weight'], [[255, 0, 0, 0]] * 12)
        self.assertTrue(np.all(np.isfinite(rig.predict(arrays, step))))

    def test_fit_is_deterministic_and_decoding_needs_no_source(self):
        first, (arrays, step) = self.model()
        self.assertEqual(first, rig.fit_model(self.x.copy(), 'rig16', EPSILON))
        kept = rig.predict(arrays, step)
        self.x.fill(np.nan)
        again, step = rig.decode_model(first, self.x.shape, 'rig16', WORK)
        np.testing.assert_array_equal(rig.predict(again, step), kept)

    def test_identity_shape_and_range_are_enforced(self):
        blob, _ = self.model()
        with self.assertRaises(ValueError):
            rig.decode_model(blob, self.x.shape, 'rig32', WORK)
        with self.assertRaises(ValueError):
            rig.decode_model(blob, (97, 9, 3), 'rig16', WORK)
        with self.assertRaises(ValueError):
            rig.decode_model(blob[:-3], self.x.shape, 'rig16', WORK)
        arrays, metadata = container.unpack(blob)
        for change in (dict(bones=3), dict(step=-1.0), dict(max_offset=1 << 40)):
            forged = container.pack(arrays, dict(metadata, **change), compression='zstd')
            with self.assertRaises(ValueError):
                rig.decode_model(forged, self.x.shape, 'rig16', WORK)
        bones = metadata['bones']

        def planes(values):
            return _bitplanes(np.asarray(values, '<i4').reshape(-1, 1))

        stray = arrays['bone'].copy()
        stray[0, 0] = bones
        heavy = arrays['weight'].copy()
        heavy[:, 0] = 200
        far = np.zeros(3 * 96, '<i4')
        far[0] = rig.MAX_OFFSET * 4
        for change in (
            dict(bone=stray),
            dict(weight=heavy),
            dict(rotation=planes(np.zeros(bones * 9 * 4))),
            dict(rotation=planes(np.full(bones * 9 * 4, rig.MAX_QUATERNION + 1))),
            dict(rest=planes(far)),
        ):
            forged = container.pack(dict(arrays, **change), metadata)
            with self.assertRaises(ValueError):
                rig.decode_model(forged, self.x.shape, 'rig16', WORK)

    def test_inputs_and_workspace_are_checked_before_fitting(self):
        with self.assertRaises(ValueError):
            rig.fit_model(self.x.astype(np.float64), 'rig16', EPSILON)
        with self.assertRaises(ValueError):
            rig.fit_model(self.x, 'rig16', 0.0)
        with self.assertRaises(ValueError):
            rig.fit_model(self.x, 'basis16', EPSILON)
        broken = self.x.copy()
        broken[1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            rig.fit_model(broken, 'rig16', EPSILON)
        with self.assertRaises(MemoryError):
            rig.fit_model(self.x, 'rig16', EPSILON, max_work_bytes=1 << 20)
        with self.assertRaises(ValueError):
            rig.fit_model(self.x * np.float32(1e9), 'rig16', EPSILON)


class LayeredBase(unittest.TestCase):
    def setUp(self):
        self.x, self.clock = jointed_fixture()
        self.profile = 'rig16-basis64'

    def test_linear_base_is_fitted_to_what_the_decoded_rig_leaves(self):
        blob = layered.fit_model(self.x, self.profile, EPSILON)
        parts, metadata = container.unpack(blob)
        self.assertEqual(metadata['kind'], layered.MODEL_KIND)
        first = parts['rig'].tobytes()
        self.assertEqual(first, rig.fit_model(self.x, 'rig16', EPSILON))
        arrays, step = rig.decode_model(first, self.x.shape, 'rig16', WORK)
        bottom = rig.predict(arrays, step)
        left = (self.x.astype(np.float64) - bottom).astype(np.float32)
        second = basis.fit_model(left, 'basis64', EPSILON)
        self.assertEqual(parts['basis'].tobytes(), second)
        curves, scale = basis.decode_model(second, self.x.shape, 'basis64', WORK)
        decoded = layered.decode_model(blob, self.x.shape, self.profile, WORK)
        np.testing.assert_array_equal(
            layered.predict(*decoded), bottom + basis.predict(curves, scale)
        )
        self.assertEqual(layered.counts(decoded[0]), (12, 27))

    def test_rig_alone_passes_through_and_layering_gets_closer(self):
        alone = layered.fit_model(self.x, 'rig16', EPSILON)
        self.assertEqual(alone, rig.fit_model(self.x, 'rig16', EPSILON))
        arrays, step = layered.decode_model(alone, self.x.shape, 'rig16', WORK)
        self.assertEqual(layered.counts(arrays), (12, 0))
        both = layered.decode_model(
            layered.fit_model(self.x, self.profile, EPSILON), self.x.shape, self.profile, WORK
        )

        def rms(base):
            return float(np.sqrt(((self.x - base) ** 2).mean()))

        self.assertLess(rms(layered.predict(*both)), rms(layered.predict(arrays, step)))

    def test_identity_is_enforced(self):
        blob = layered.fit_model(self.x, self.profile, EPSILON)
        parts, metadata = container.unpack(blob)
        for profile in ('rig32-basis64', 'rig16', 'basis64'):
            with self.assertRaises(ValueError):
                layered.decode_model(blob, self.x.shape, profile, WORK)
        with self.assertRaises(ValueError):
            layered.decode_model(blob, (97, 9, 3), self.profile, WORK)
        swapped = container.pack(
            dict(rig=parts['basis'], basis=parts['rig']), metadata, compression='none'
        )
        with self.assertRaises(ValueError):
            layered.decode_model(swapped, self.x.shape, self.profile, WORK)
        squeezed = container.pack(parts, metadata, compression='zstd')
        with self.assertRaises(ValueError):
            layered.decode_model(squeezed, self.x.shape, self.profile, WORK)
        with self.assertRaises(ValueError):
            layered.fit_model(self.x, 'rig16-basis16', EPSILON)


class IntegerRigWithMdz(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='integer rig test ')
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'test-only author transport'
        self.binary.write_bytes(b'transparent mock only')
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def test_composition_roundtrips_and_residual_uses_the_decoded_base(self):
        for profile in ('rig16', 'rig64-basis64'):
            with self.subTest(profile=profile):
                engine = TransparentMdz()
                with mock.patch.object(ref.mdz, '_run', side_effect=engine):
                    blob, row = ref.encode_candidate(
                        self.x, self.clock, self.faces, EPSILON, binary=self.binary, profile=profile
                    )
                    decoded = ref.decode_archive(blob, binary=self.binary)
                everywhere = np.ones(self.x.shape[:2], bool)
                self.assertTrue(api.audit(self.x, decoded.positions, everywhere, EPSILON)['passed'])
                np.testing.assert_array_equal(decoded.times, self.clock)
                np.testing.assert_array_equal(decoded.triangles, self.faces)
                arrays, metadata = container.unpack(blob)
                self.assertEqual(metadata['profile'], profile)
                model = layered.decode_model(arrays['model'].tobytes(), self.x.shape, profile, WORK)
                expected = (self.x.astype(np.float64) - layered.predict(*model)).astype(np.float32)
                for axis, plane in enumerate(engine.planes):
                    np.testing.assert_array_equal(plane, expected[:, :, axis].T)
                self.assertTrue(row['audit_passed'] and row['full_coverage'])
                self.assertEqual(row['complete_bytes'], len(blob))
                self.assertEqual(row['model_storage'], 'integer-zstd')
                self.assertEqual(row['options']['bone_count'], 1)

    def test_selector_tries_the_rig_only_when_asked(self):
        def run(**options):
            with mock.patch.object(ref.mdz, '_run', side_effect=AnyBoundMdz()):
                blob, decision = pipeline.encode_candidate(
                    self.x, self.clock, self.faces, EPSILON, binary=self.binary, **options
                )
                decoded = pipeline.decode_archive(blob, binary=self.binary)
            everywhere = np.ones(self.x.shape[:2], bool)
            self.assertTrue(api.audit(self.x, decoded.positions, everywhere, EPSILON)['passed'])
            return [row['label'] for row in decision['candidates']]

        self.assertEqual(run(), ['MDZ'])
        self.assertEqual(run(rig_profile='rig16-basis64'), ['MDZ', 'rig'])
        self.assertEqual(run(basis_profile='basis16', rig_profile='rig16'), ['MDZ', 'basis', 'rig'])
        with self.assertRaises(ValueError):
            run(rig_profile='rig7')

    def test_triangle_storage_reaches_every_member_and_triangles_come_back_exactly(self):
        from trajectory_codec.mesh import topology_packet

        def run(**options):
            with mock.patch.object(ref.mdz, '_run', side_effect=AnyBoundMdz()), mock.patch.object(
                topology_packet, 'pack', wraps=topology_packet.pack
            ) as pack:
                blob, decision = pipeline.encode_candidate(
                    self.x,
                    self.clock,
                    self.faces,
                    EPSILON,
                    binary=self.binary,
                    basis_profile='basis16',
                    **options,
                )
                decoded = pipeline.decode_archive(blob, binary=self.binary)
            self.assertEqual(decoded.triangles.dtype, self.faces.dtype)
            self.assertEqual(decoded.triangles.tobytes(), self.faces.tobytes())
            return blob, {call.kwargs['storage'] for call in pack.call_args_list}

        default, used = run()
        self.assertEqual(used, {'legacy'})
        legacy, _ = run(topology_storage='legacy')
        self.assertEqual(default, legacy)
        compact, used = run(topology_storage='compact')
        self.assertEqual(used, {'compact'})
        # Ten triangles are too few to gain; the compact packet is never larger.
        self.assertLessEqual(len(compact), len(legacy))
        with self.assertRaises(ValueError):
            run(topology_storage='smallest')


if __name__ == '__main__':
    unittest.main()
