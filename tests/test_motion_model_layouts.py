"""Lossless model words retain every IEEE bit and decoded predictor value."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import container
from trajectory_codec.native import motion_model as model


def field(n=37, t=19):
    rng = np.random.default_rng(328521)
    seed = rng.normal(size=(n, 3)).astype(np.float32)
    seed[0, 0] = np.float32(-0.0)
    clock = np.linspace(0, 1, t)
    x = (
        seed[:, None, :].astype(float)
        + clock[None, :, None] * np.array([0.2, -0.1, 0.05])
        + clock[None, :, None] ** 2 * seed[:, None, :].astype(float) * 0.03
    ).astype(np.float32)
    x[:, 0, :] = seed
    return x


class MotionModelLayoutContracts(unittest.TestCase):
    def assert_float_bits(self, left, right):
        self.assertEqual(set(left), set(right))
        for key in left:
            self.assertEqual(left[key].dtype, right[key].dtype, key)
            self.assertEqual(left[key].shape, right[key].shape, key)
            self.assertEqual(left[key].tobytes(), right[key].tobytes(), key)

    def canonical(self, x, profile):
        blob = model.fit_model(x, profile)
        a, m = container.unpack(blob)
        self.assertEqual(m['schema'], 1)
        self.assertEqual(m['kind'], 'mdz-shared-motion-model')
        return blob, a, m

    def test_default_is_legacy_and_opt_in_compares_complete_packets_all_profiles(self):
        x = field()
        for profile in model.PROFILES:
            with self.subTest(profile=profile):
                default, canonical, meta = self.canonical(x, profile)
                legacy = model.fit_model(x, profile, storage='legacy')
                self.assertEqual(default, legacy)
                with mock.patch.object(model, '_pack_layout', wraps=model._pack_layout) as pack:
                    selected = model.fit_model(x, profile, storage='auto-bitplanes')
                self.assertEqual(
                    [c.args[2] for c in pack.call_args_list], list(model.LOSSLESS_LAYOUTS)
                )
                candidates = [legacy] + [
                    model._pack_layout(canonical, meta, name) for name in model.LOSSLESS_LAYOUTS
                ]
                self.assertEqual(selected, min(candidates, key=len))
                self.assertLessEqual(len(selected), len(legacy))
                expected, features = model.decode_model(legacy, x.shape, profile, 64 << 20)
                with mock.patch.object(
                    model, 'fit_model', side_effect=AssertionError('source-free model decoder')
                ):
                    actual, actual_features = model.decode_model(
                        selected, x.shape, profile, 64 << 20
                    )
                self.assert_float_bits(expected, actual)
                np.testing.assert_array_equal(features, actual_features)
                np.testing.assert_array_equal(
                    model.predict(expected, features), model.predict(actual, actual_features)
                )

    def test_each_new_layout_restores_all_float_arrays_and_negative_zero_bitwise(self):
        x = field()
        for profile in model.PROFILES:
            legacy, canonical, metadata = self.canonical(x, profile)
            self.assertTrue(np.signbit(canonical['seed'][0, 0]))
            expected, features = model.decode_model(legacy, x.shape, profile, 64 << 20)
            for name in model.LOSSLESS_LAYOUTS:
                with self.subTest(profile=profile, layout=name):
                    packet = model._pack_layout(canonical, metadata, name)
                    info = container.packet_info(packet)
                    self.assertEqual(info['metadata']['schema'], 2)
                    self.assertEqual(info['metadata']['kind'], 'shared-motion-model')
                    self.assertEqual(info['metadata']['lossless_layout']['name'], name)
                    actual, af = model.decode_model(packet, x.shape, profile, 64 << 20)
                    self.assert_float_bits(expected, actual)
                    self.assertTrue(np.signbit(actual['seed'][0, 0]))
                    np.testing.assert_array_equal(af, features)
                    np.testing.assert_array_equal(
                        model.predict(actual, af), model.predict(expected, features)
                    )

    def test_extreme_finite_float_words_and_subnormals_survive_layout(self):
        x = field()
        _, arrays, metadata = self.canonical(x, 'lattice')
        floats = np.array(
            [
                0.0,
                -0.0,
                np.nextafter(0.0, 1.0),
                np.nextafter(0.0, -1.0),
                np.finfo(np.float64).tiny,
                -np.finfo(np.float64).tiny,
                np.finfo(np.float64).max,
                -np.finfo(np.float64).max,
            ]
        )
        arrays['curves'] = arrays['curves'].copy()
        arrays['curves'][0, 1 : 1 + len(floats), 0] = floats
        for name in model.LOSSLESS_LAYOUTS:
            packet = model._pack_layout(arrays, metadata, name)
            restored, _ = model.decode_model(packet, x.shape, 'lattice', 64 << 20)
            self.assert_float_bits(arrays, restored)

    def test_fit_once_and_legacy_wins_equal_packet_ties(self):
        x = field()
        original_fit = model._lowrank_curves
        with mock.patch.object(model, '_lowrank_curves', wraps=original_fit) as fit:
            packet = model.fit_model(x, 'lowrank4', storage='auto-bitplanes')
        self.assertEqual(fit.call_count, 1)
        legacy = model.fit_model(x, 'lowrank4')
        with mock.patch.object(model, '_pack_layout', return_value=legacy):
            self.assertEqual(model.fit_model(x, 'lowrank4', storage='auto-bitplanes'), legacy)
        self.assertLessEqual(len(packet), len(legacy))

    def test_workspace_and_bad_storage_fail_before_fit_or_transform(self):
        x = field()
        with mock.patch.object(
            model, '_lowrank_curves', side_effect=AssertionError('fit before preflight')
        ):
            with self.assertRaises(MemoryError):
                model.fit_model(x, 'lowrank4', storage='auto-bitplanes', max_work_bytes=1 << 20)
            for storage in ('unknown', True, None):
                with self.assertRaises(ValueError):
                    model.fit_model(x, 'lowrank4', storage=storage)
            # Legacy fitting fits this declared numerical budget; opt-in must
            # additionally reserve old/best packets and bounded packing scratch.
            work = model.workspace_bound(list(x.shape))
            with self.assertRaises(MemoryError):
                model.fit_model(x, 'lowrank4', storage='auto-bitplanes', max_work_bytes=work)
        _, a, m = self.canonical(x, 'lattice')
        for name in model.LOSSLESS_LAYOUTS:
            packet = model._pack_layout(a, m, name)
            with mock.patch.object(
                model, '_restore_layout', side_effect=AssertionError('restore before preflight')
            ):
                with self.assertRaises(MemoryError):
                    model.decode_model(packet, x.shape, 'lattice', 1 << 20)

    def test_schema_layout_descriptor_and_canonical_shapes_are_checked_before_unpack(self):
        x = field()
        _, a, m = self.canonical(x, 'lattice')
        packet = model._pack_layout(a, m, 'zigzag-bitplanes')
        stored, metadata = container.unpack(packet)
        corruptions = []
        for key, value in (
            ('schema', True),
            ('schema', 1),
            ('kind', 'mdz-shared-motion-model'),
            ('shape', [len(x), len(x[0]), 2]),
            ('basis_count', True),
        ):
            corruptions.append((stored, dict(metadata, **{key: value})))
        for key, value in (
            ('v', True),
            ('v', 2),
            ('name', 'unknown'),
            ('array_order', 'F'),
            ('byteorder', 'big'),
            ('block_values', True),
            ('block_values', 4096.0),
            ('block_values', 8192),
            ('padding', 'ignored'),
            ('extra', 1),
        ):
            meta = copy.deepcopy(metadata)
            meta['lossless_layout'][key] = value
            corruptions.append((stored, meta))
        wrong = dict(stored)
        wrong['curves'] = wrong['curves'][:-1]
        corruptions.append((wrong, metadata))
        wrong = dict(stored)
        wrong['seed'] = wrong['seed'].astype(np.uint16)
        corruptions.append((wrong, metadata))
        wrong = dict(stored, unknown=np.array([0], np.uint8))
        corruptions.append((wrong, metadata))
        for arrays, meta in corruptions:
            blob = container.pack(arrays, meta, compression='zstd')
            with self.subTest(meta=meta), mock.patch.object(
                container, 'unpack', side_effect=AssertionError('decompressed before validation')
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    model.decode_model(blob, x.shape, 'lattice', 64 << 20)

    def test_tail_padding_nonfinite_curves_and_normalization_invariants(self):
        x = field()
        _, a, m = self.canonical(x, 'lattice')
        blob = model._pack_layout(a, m, 'zigzag-bitplanes')
        stored, metadata = container.unpack(blob)
        bad = dict(stored)
        bad['magnitude'] = bad['magnitude'].copy()
        bad['magnitude'][-1] |= np.uint8(128)
        with self.assertRaisesRegex(ValueError, 'padding'):
            model.decode_model(container.pack(bad, metadata), x.shape, 'lattice', 64 << 20)
        for name in model.LOSSLESS_LAYOUTS:
            for key, change in (
                ('seed', lambda z: z.__setitem__((0, 0), np.nan)),
                ('curves', lambda z: z.__setitem__((0, 1, 0), np.inf)),
                ('curves', lambda z: z.__setitem__((0, 0, 0), 0.125)),
                ('low', lambda z: z.__setitem__(0, z[0] + 0.1)),
            ):
                altered = {k: v.copy() for k, v in a.items()}
                change(altered[key])
                with self.subTest(layout=name, key=key), self.assertRaises(ValueError):
                    model.decode_model(
                        model._pack_layout(altered, m, name), x.shape, 'lattice', 64 << 20
                    )

    def test_bitmap_scratch_is_bounded_for_multi_block_models(self):
        x = field(1701, 17)
        _, a, m = self.canonical(x, 'lattice')
        original = np.unpackbits
        calls = []

        def bounded(values, *args, **kwargs):
            self.assertLessEqual(values.size, 32768)
            calls.append(values.shape)
            return original(values, *args, **kwargs)

        with mock.patch.object(np, 'unpackbits', side_effect=bounded):
            packet = model._pack_layout(a, m, 'zigzag-bitplanes')
            decoded, _ = model.decode_model(packet, x.shape, 'lattice', 64 << 20)
        self.assert_float_bits(a, decoded)
        self.assertGreater(len(calls), 5)


if __name__ == '__main__':
    unittest.main()
