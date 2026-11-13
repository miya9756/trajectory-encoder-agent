"""Lossless model layouts leave MDZ correction streams and geometry unchanged.

The transport is a transparent test-only fixture, not an author compression
measurement. Real-engine rate comparisons require separately frozen evidence.
"""

from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from trajectory_codec.author import (
    reference_mdz_models as direct,
    reference_mdz_ordered_models as ordered,
)
from tests.test_mdz_models import fixture, TransparentMdz
from trajectory_codec import api, container
from trajectory_codec.native import motion_model


def components(blob, combined=False):
    arrays, metadata = container.unpack(blob)
    permutation = None
    if combined:
        permutation = arrays['permutation'].tobytes()
        arrays, metadata = container.unpack(arrays['inner'].tobytes())
    model = arrays['model'].tobytes()
    residual = arrays['residual'].tobytes()
    return model, residual, metadata, permutation


class MdzModelLayoutContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='mdz model lossless layouts ')
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / 'transparent author transport'
        self.binary.write_bytes(b'test-only transparent MDZ model layout transport')
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def encode(self, module=direct, *, mode=None, profile='lattice', source=None):
        source = self.x if source is None else source
        options = {} if mode is None else dict(model_storage=mode)
        engine = TransparentMdz()
        with mock.patch.object(direct.mdz, '_run', side_effect=engine):
            blob, metrics = module.encode_candidate(
                source,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                profile='morton-lattice' if module is ordered else profile,
                **options,
            )
        return blob, metrics, engine

    def assert_same_numerical_model_and_correction(
        self, old, new, shape, profile, *, combined=False
    ):
        old_model, old_residual, old_meta, old_order = components(old, combined)
        new_model, new_residual, new_meta, new_order = components(new, combined)
        self.assertEqual(old_meta, new_meta)
        self.assertEqual(old_order, new_order)
        self.assertEqual(old_residual, new_residual)
        self.assertLessEqual(len(new_model), len(old_model))
        self.assertLessEqual(len(new), len(old))
        old_arrays, old_features = motion_model.decode_model(old_model, shape, profile, 256 << 20)
        new_arrays, new_features = motion_model.decode_model(new_model, shape, profile, 256 << 20)
        self.assertEqual(set(old_arrays), set(new_arrays))
        for name in old_arrays:
            self.assertEqual(old_arrays[name].dtype, new_arrays[name].dtype)
            self.assertEqual(old_arrays[name].shape, new_arrays[name].shape)
            self.assertEqual(old_arrays[name].tobytes(), new_arrays[name].tobytes())
        self.assertEqual(old_features.tobytes(), new_features.tobytes())
        self.assertEqual(
            motion_model.predict(old_arrays, old_features).tobytes(),
            motion_model.predict(new_arrays, new_features).tobytes(),
        )

    def test_default_and_explicit_legacy_keep_exact_packets_and_two_argument_fit(self):
        for module in (direct, ordered):
            original = direct._fit_model
            calls = []

            def fit(x, profile):
                calls.append(profile)
                return original(x, profile)

            with mock.patch.object(direct, '_fit_model', side_effect=fit):
                first, row, _ = self.encode(module)
                explicit, other, _ = self.encode(module, mode='legacy')
            with self.subTest(module=module.__name__):
                self.assertEqual(first, explicit)
                self.assertEqual(calls, ['lattice', 'lattice'])
                self.assertEqual(row['model_storage_requested'], 'legacy')
                self.assertEqual(row['model_storage'], 'legacy')
                self.assertEqual(other['model_schema'], 1)

    def test_direct_all_profiles_keep_exact_float_words_and_residual_packets(self):
        for profile in motion_model.PROFILES:  # float layouts; integer bases have one storage
            old, _, old_engine = self.encode(profile=profile, mode='legacy')
            new, row, new_engine = self.encode(profile=profile, mode='auto-bitplanes')
            with self.subTest(profile=profile):
                self.assert_same_numerical_model_and_correction(old, new, self.x.shape, profile)
                for a, b in zip(old_engine.planes, new_engine.planes):
                    self.assertEqual(a.tobytes(), b.tobytes())
                self.assertEqual(row['model_storage_requested'], 'auto-bitplanes')
                self.assertIn(row['model_storage'], ('legacy', 'byte-shuffle', 'zigzag-bitplanes'))
                model = components(new)[0]
                identity = container.packet_info(model)['metadata']
                self.assertEqual(row['model_schema'], identity['schema'])
                self.assertEqual(
                    row['model_storage'], identity.get('lossless_layout', {}).get('name', 'legacy')
                )
                self.assertEqual(row['model_bytes'], len(model))
                self.assertEqual(row['complete_bytes'], len(new))
                self.assertTrue(row['audit_passed'] and row['full_coverage'])

    def test_morton_propagates_optin_and_keeps_permutation_correction_and_original_ids(self):
        old, _, _ = self.encode(ordered, mode='legacy')
        # The outer public wrapper owns acceptance; inspect option forwarding
        # at the private payload boundary without suppressing its final audit.
        real = direct._encode_payload
        with mock.patch.object(direct, '_encode_payload', wraps=real) as encode:
            new, row, engine = self.encode(ordered, mode='auto-bitplanes')
        self.assertEqual(encode.call_args.kwargs['model_storage'], 'auto-bitplanes')
        self.assert_same_numerical_model_and_correction(
            old, new, self.x.shape, 'lattice', combined=True
        )
        with mock.patch.object(direct.mdz, '_run', side_effect=engine):
            old_record = ordered.decode_archive(old, binary=self.binary)
            record = ordered.decode_archive(new, binary=self.binary)
        self.assertEqual(record.positions.tobytes(), old_record.positions.tobytes())
        self.assertEqual(record.times.tobytes(), self.clock.tobytes())
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        self.assertEqual(row['model_storage'], row['inner_metrics']['model_storage'])
        self.assertEqual(row['model_schema'], row['inner_metrics']['model_schema'])
        self.assertEqual(
            row['complete_bytes'],
            row['inner_complete_bytes'] + row['permutation_bytes'] + row['outer_header_bytes'],
        )
        self.assertTrue(row['normal_metrics']['max_error'] <= 0.005)

    def test_actual_schema2_model_winner_roundtrips_both_complete_wrappers(self):
        rng = np.random.default_rng(81350)
        seed = rng.uniform(0.5, 1, (512, 3)).astype(np.float32)
        self.clock = np.linspace(0, 1, 64, dtype=np.float64)
        source = (
            seed[:, None, :]
            + self.clock[None, :, None] * [0.03, -0.02, 0.01]
            + seed[:, None, 0, None] * self.clock[None, :, None] ** 2 * [0.002, 0.003, -0.001]
        ).astype(np.float32)
        for module in (direct, ordered):
            old, _, _ = self.encode(module, mode='legacy', source=source)
            new, row, engine = self.encode(module, mode='auto-bitplanes', source=source)
            with self.subTest(module=module.__name__):
                self.assert_same_numerical_model_and_correction(
                    old, new, source.shape, 'lattice', combined=module is ordered
                )
                self.assertEqual(row['model_schema'], 2)
                self.assertIn(row['model_storage'], ('byte-shuffle', 'zigzag-bitplanes'))
                self.assertLess(len(new), len(old))
                with mock.patch.object(direct.mdz, '_run', side_effect=engine):
                    restored = module.decode_archive(new, binary=self.binary)
                self.assertEqual(restored.times.tobytes(), self.clock.tobytes())
                self.assertEqual(restored.triangles.tobytes(), self.faces.tobytes())
                self.assertTrue(
                    api.audit(source, restored.positions, np.ones(source.shape[:2], bool), 0.005)[
                        'passed'
                    ]
                )

    def test_legacy_ordered_call_does_not_introduce_new_inner_option(self):
        # The outer public wrapper owns acceptance; inspect option forwarding
        # at the private payload boundary without suppressing its final audit.
        real = direct._encode_payload
        with mock.patch.object(direct, '_encode_payload', wraps=real) as encode:
            self.encode(ordered, mode='legacy')
        self.assertNotIn('model_storage', encode.call_args.kwargs)

    def test_fresh_decode_uses_packet_layout_without_source_fitting_or_encode_options(self):
        for module in (direct, ordered):
            blob, row, engine = self.encode(module, mode='auto-bitplanes')
            expected = self.x.copy()
            with (
                mock.patch.object(
                    direct, '_fit_model', side_effect=AssertionError('decoder cannot refit')
                ),
                mock.patch.object(
                    motion_model, 'fit_model', side_effect=AssertionError('decoder cannot refit')
                ),
            ):
                with mock.patch.object(direct.mdz, '_run', side_effect=engine):
                    record = module.decode_archive(blob, binary=self.binary)
            self.assertTrue(
                api.audit(expected, record.positions, np.ones(expected.shape[:2], bool), 0.005)[
                    'passed'
                ]
            )
            self.assertEqual(row['model_storage_requested'], 'auto-bitplanes')

    def test_invalid_storage_rejects_before_fitting_or_author_execution(self):
        for module in (direct, ordered):
            for storage in ('other', None, 1, True):
                with self.subTest(module=module.__name__, storage=storage):
                    with (
                        mock.patch.object(
                            direct, '_fit_model', side_effect=AssertionError('must preflight')
                        ),
                        mock.patch.object(
                            direct.mdz, '_run', side_effect=AssertionError('must preflight')
                        ),
                    ):
                        with self.assertRaisesRegex(ValueError, 'storage'):
                            self.encode(
                                module, mode=storage
                            ) if storage is not None else module.encode_candidate(
                                self.x,
                                self.clock,
                                self.faces,
                                0.005,
                                binary=self.binary,
                                profile='morton-lattice' if module is ordered else 'lattice',
                                model_storage=None,
                            )


if __name__ == '__main__':
    unittest.main()
