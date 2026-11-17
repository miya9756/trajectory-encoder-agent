"""Integer linear base: exact arithmetic, frozen identity and MDZ composition.

The composition tests use the test-only transparent MDZ transport; its raw
bytes are not compression measurements.
"""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.test_mdz_models import TransparentMdz, fixture
from trajectory_codec import api, container
from trajectory_codec.author import reference_mdz_models as ref
from trajectory_codec.author import reference_mdz_pipeline as pipeline
from trajectory_codec.native import integer_basis as basis

EPSILON = 0.005


def moving_fixture():
    """More vertices and frames than the rank, with several independent motions."""
    rng = np.random.default_rng(7)
    rest = rng.uniform(-1, 1, (40, 3))
    clock = np.linspace(0.0, 1.0, 9)
    modes = rng.normal(size=(5, 40, 3)) * [[[0.3]], [[0.1]], [[0.03]], [[0.01]], [[0.003]]]
    phase = np.stack([np.sin((k + 1) * 2.0 * clock) for k in range(5)])
    x = rest[:, None, :] + np.einsum('kt,knd->ntd', phase, modes)
    return x.astype(np.float32), clock


class AnyBoundMdz:
    """Transparent transport for direct MDZ and corrections alike."""

    def __call__(self, command, directory, budget, file_limit):
        args = list(map(str, command))
        budget.remaining()
        if args[1] == 'encode':
            t, n = map(int, args[4:6])
            raw = Path(args[2]).read_bytes()
            Path(args[3]).write_bytes(b'TESTMDZ1' + struct.pack('<QQ', t, n) + raw)
        else:
            Path(args[3]).write_bytes(Path(args[2]).read_bytes()[24:])
        return 0.001


class IntegerBasisModel(unittest.TestCase):
    def setUp(self):
        self.x, self.clock = moving_fixture()

    def model(self, profile='basis16', epsilon=EPSILON):
        blob = basis.fit_model(self.x, profile, epsilon)
        return blob, basis.decode_model(blob, self.x.shape, profile, 256 << 20)

    def test_prediction_matches_arbitrary_precision_integers(self):
        _, (arrays, step) = self.model()
        predicted = basis.predict(arrays, step)
        bits = [int(b) for b in arrays['bits']]
        top = max(bits)
        scale = step * 2.0**-top
        for n, t, d in ((0, 0, 0), (3, 4, 1), (39, 8, 2), (17, 2, 0)):
            total = sum(
                int(arrays['weights'][n, k]) * (int(arrays['curves'][k, t, d]) << (top - bits[k]))
                for k in range(len(bits))
            )
            self.assertLess(abs(total), 1 << 53)
            expected = float(total) * scale + float(arrays['centre'][t, d])
            self.assertEqual(predicted[n, t, d], expected)

    def test_the_product_equals_the_integer_one_up_to_its_bound(self):
        rng = np.random.default_rng(11)
        for n, t, rank, extreme in ((70, 9, 64, False), (9, 3, 512, True), (300, 4, 512, False)):
            bits = np.full(rank, basis.MAX_BITS, 'u1') if extreme else rng.integers(0, 21, rank)
            bits = bits.astype('u1')
            limit = (np.int64(1) << bits.astype(np.int64))[:, None, None]
            curves = rng.integers(-limit, limit + 1, (rank, t, 3)).astype(np.int64)
            weights = rng.integers(-basis.MAX_WEIGHT, basis.MAX_WEIGHT + 1, (n, rank))
            if extreme:
                # Every term at its largest: the sum is exactly 2**53.
                curves[:] = limit
                weights[:] = basis.MAX_WEIGHT
                weights[1] = -basis.MAX_WEIGHT
            arrays = dict(
                curves=curves,
                bits=bits,
                weights=weights.astype('<i4'),
                centre=rng.normal(size=(t, 3)).astype('<f4'),
            )
            step = 0.00037
            top = int(bits.max())
            aligned = (curves << (top - bits.astype(np.int64))[:, None, None]).reshape(rank, -1)
            product = weights.astype(np.int64) @ aligned
            expected = product.astype(np.float64) * (step * 2.0**-top) + arrays['centre'].astype(
                np.float64
            ).reshape(1, -1)
            with self.subTest(rank=rank, extreme=extreme):
                self.assertLessEqual(int(np.abs(product).max()), 1 << 53)
                if extreme:
                    self.assertEqual(int(product[0, 0]), 1 << 53)
                predicted = basis.predict(arrays, step)
                self.assertEqual(predicted.tobytes(), expected.reshape(n, t, 3).tobytes())
        # Arrays outside the bound, which no decoded model holds, keep the integer product.
        arrays = dict(
            curves=np.full((1, 2, 3), 1 << 31, np.int64),
            bits=np.zeros(1, 'u1'),
            weights=np.full((3, 1), (1 << 31) - 1, '<i4'),
            centre=np.zeros((2, 3), '<f4'),
        )
        self.assertEqual(basis.predict(arrays, 1.0)[0, 0, 0], float(((1 << 31) - 1) * (1 << 31)))

    def test_base_is_close_when_the_rank_covers_the_motion(self):
        _, (arrays, step) = self.model()
        error = np.sqrt(((self.x - basis.predict(arrays, step)) ** 2).sum(axis=-1)).max()
        # Five modes fit in rank 16; what remains is integer rounding only.
        self.assertLess(error, 16 * EPSILON)

    def test_rank_is_limited_by_the_field_and_precision_follows_tolerance(self):
        blob, (arrays, step) = self.model('basis64')
        self.assertEqual(arrays['weights'].shape, (40, 27))
        self.assertEqual(step, EPSILON * basis.COEFFICIENT_STEP)
        coarse = basis.fit_model(self.x, 'basis64', 100 * EPSILON)
        self.assertLess(len(coarse), len(blob))

    def test_fit_is_deterministic_and_decoding_needs_no_source(self):
        first, (arrays, step) = self.model()
        self.assertEqual(first, basis.fit_model(self.x.copy(), 'basis16', EPSILON))
        kept = basis.predict(arrays, step)
        self.x.fill(np.nan)
        again, step = basis.decode_model(first, self.x.shape, 'basis16', 256 << 20)
        np.testing.assert_array_equal(basis.predict(again, step), kept)

    def test_identity_shape_and_range_are_enforced(self):
        blob, _ = self.model()
        with self.assertRaises(ValueError):
            basis.decode_model(blob, self.x.shape, 'basis32', 256 << 20)
        with self.assertRaises(ValueError):
            basis.decode_model(blob, (41, 9, 3), 'basis16', 256 << 20)
        with self.assertRaises(ValueError):
            basis.decode_model(blob[:-3], self.x.shape, 'basis16', 256 << 20)
        arrays, metadata = container.unpack(blob)
        for change in (dict(rank=3), dict(coefficient_step=-1.0), dict(max_weight=1 << 40)):
            forged = container.pack(arrays, dict(metadata, **change), compression='zstd')
            with self.assertRaises(ValueError):
                basis.decode_model(forged, self.x.shape, 'basis16', 256 << 20)
        from trajectory_codec.native.temporal_layout import _bitplanes

        huge = np.zeros((16 * 40, 1), '<i4')
        huge[0] = basis.MAX_WEIGHT + 1
        forged = container.pack(dict(arrays, weights=_bitplanes(huge)), metadata)
        with self.assertRaises(ValueError):
            basis.decode_model(forged, self.x.shape, 'basis16', 256 << 20)

    def test_inputs_and_workspace_are_checked_before_fitting(self):
        with self.assertRaises(ValueError):
            basis.fit_model(self.x.astype(np.float64), 'basis16', EPSILON)
        with self.assertRaises(ValueError):
            basis.fit_model(self.x, 'basis16', 0.0)
        with self.assertRaises(ValueError):
            basis.fit_model(self.x, 'lattice', EPSILON)
        broken = self.x.copy()
        broken[1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            basis.fit_model(broken, 'basis16', EPSILON)
        with self.assertRaises(MemoryError):
            basis.fit_model(self.x, 'basis16', EPSILON, max_work_bytes=1 << 20)


class IntegerBasisWithMdz(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='integer basis test ')
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'test-only author transport'
        self.binary.write_bytes(b'transparent mock only')
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def test_composition_roundtrips_and_residual_uses_the_decoded_base(self):
        for profile in basis.PROFILES:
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
                model, step = basis.decode_model(
                    arrays['model'].tobytes(), self.x.shape, profile, 256 << 20
                )
                expected = (self.x.astype(np.float64) - basis.predict(model, step)).astype(
                    np.float32
                )
                for axis, plane in enumerate(engine.planes):
                    np.testing.assert_array_equal(plane, expected[:, :, axis].T)
                self.assertTrue(row['audit_passed'] and row['full_coverage'])
                self.assertEqual(row['complete_bytes'], len(blob))
                self.assertEqual(row['model_storage'], 'integer-zstd')

    def test_selector_tries_the_base_only_when_asked(self):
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
        self.assertEqual(run(basis_profile='basis16'), ['MDZ', 'basis'])
        with self.assertRaises(ValueError):
            run(basis_profile='lattice64')


if __name__ == '__main__':
    unittest.main()
