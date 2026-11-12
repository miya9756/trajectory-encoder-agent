"""Observed-reference framing/coverage and native CLI ordering contracts."""

from __future__ import annotations
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_codec.author import reference_observed as codec
from trajectory_codec import container


class ObservedReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'author'
        self.binary.write_bytes(b'pinned native driver')
        self.binary.chmod(0o755)
        self.times = np.linspace(0.0, 2.0, 33, dtype=np.float64) ** 1.2
        self.X = (np.arange(6 * 33 * 3).reshape(6, 33, 3) / 30).astype(np.float32)
        self.valid = np.ones((6, 33), bool)
        self.valid[2:4, :2] = False  # Common birth interval.
        self.valid[4, 2:5] = False  # Multiple true runs on one row.
        self.valid[5] = False
        self.valid[5, 4] = True  # Exact singleton fallback.
        self.X[~self.valid] = np.nan
        self.ids = np.array([42, 8, 10, 16, 900, 21], np.int64)
        self.labels = np.array([1, 1, 2, 2, 3, 3], np.int16)
        self.commands = []
        self.method = 'pfpl'

    def fake_run(self, command, directory, budget, file_limit):
        """Lossless stand-ins retain the real author native framing and I/O."""
        self.commands.append(command)
        method = self.method
        if method == 'hrtc':
            source, target = map(Path, command[-2:])
            target.write_bytes(source.read_bytes())
            return 0.001
        if method == 'sperr':
            source, target = Path(command[1]), Path(command[-1])
            if '-c' in command:
                dims = command.index('--dims')
                header = b'\x00\x20' + struct.pack('<II', *command[dims + 1 : dims + 3])
                target.write_bytes(header + source.read_bytes())
            else:
                target.write_bytes(source.read_bytes()[10:])
            return 0.001
        source, target = Path(command[2]), Path(command[3])
        if command[1] == 'encode':
            raw = source.read_bytes()
            if method == 'pfpl':
                payload = struct.pack('<qfIH', len(raw), float(command[4]), 0, len(raw)) + raw
            elif method == 'mixpiece':
                n, t, scalar, profile = command[4:]
                layout = 0 if profile == 'flat-nt' else 1
                self.assertEqual(layout, 0)
                payload = (
                    struct.pack('>8siidBi', b'MIXP0001', n, t, float(scalar), layout, 1)
                    + struct.pack('>i', len(raw))
                    + raw
                )
            else:
                payload = raw
            target.write_bytes(payload)
        else:
            raw = source.read_bytes()
            if method == 'pfpl':
                raw = raw[18:]
            elif method == 'mixpiece':
                raw = raw[codec._method(method, 'flat-nt').NATIVE_HEADER.size + 4 :]
            target.write_bytes(raw)
        return 0.001

    def encode(self, method='pfpl', **kwargs):
        self.method = method
        profiles = dict(
            mdz='adp-batch10', hrtc='qp10', pfpl='abs-serial', sperr='planes-tn', mixpiece='flat-nt'
        )
        with mock.patch.object(codec, '_run', side_effect=self.fake_run), mock.patch(
            'trajectory_codec.author.reference_mixpiece._dependencies',
            return_value={'driver.jar': 'a' * 64},
        ):
            return codec.encode_candidate(
                self.X,
                self.times,
                self.valid,
                0.001,
                method=method,
                binary=self.binary,
                profile=profiles[method],
                track_ids=self.ids,
                organ_labels=self.labels,
                **kwargs,
            )

    def test_all_author_cli_layouts_preserve_births_gaps_ids_and_labels(self):
        for method in codec.METHODS:
            with self.subTest(method=method):
                self.commands = []
                blob, metrics = self.encode(method)
                self.assertTrue(metrics['audit_passed'])
                self.assertTrue(metrics['full_coverage'])
                self.assertEqual(metrics['max_error'], 0.0)
                self.assertEqual(metrics['visible_samples'], self.valid.sum())
                self.assertEqual(metrics['complete_bytes'], len(blob))
                self.assertGreater(metrics['exact_fallback_observations'], 0)
                self.assertGreater(len(blob), metrics['author_stream_bytes'])
                self.assertTrue(self.commands)
                with mock.patch.object(codec, '_run', side_effect=self.fake_run), mock.patch(
                    'trajectory_codec.author.reference_mixpiece._dependencies',
                    return_value={'driver.jar': 'a' * 64},
                ):
                    restored = codec.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(restored.positions[self.valid], self.X[self.valid])
                self.assertTrue(np.isnan(restored.positions[~self.valid]).all())
                np.testing.assert_array_equal(restored.valid, self.valid)
                np.testing.assert_array_equal(restored.times, self.times)
                np.testing.assert_array_equal(restored.track_ids, self.ids)
                np.testing.assert_array_equal(restored.organ_labels, self.labels)
                self.assertEqual(restored.organ_labels.dtype, self.labels.dtype)

    def test_visibility_ownership_omissions_duplicates_and_hidden_fills_reject_before_author(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        identity, side_metadata = container.unpack(arrays['identity'].tobytes())
        mutations = []
        groups = copy.deepcopy(metadata['groups'])
        groups[0]['route_start'] += 1
        mutations.append((arrays, dict(metadata, groups=groups)))
        routes = identity['routes'].copy()
        routes[1] = routes[0]
        changed = dict(identity, routes=routes)
        side = container.pack(changed, side_metadata)
        mutations.append((dict(arrays, identity=np.frombuffer(side, np.uint8)), metadata))
        mask = identity['valid'].copy()
        mask[0, 0] = False
        side = container.pack(dict(identity, valid=mask), side_metadata)
        mutations.append((dict(arrays, identity=np.frombuffer(side, np.uint8)), metadata))
        for aa, mm in mutations:
            with self.subTest(metadata=mm['groups'][0]), mock.patch.object(codec, '_run') as run:
                with self.assertRaises(ValueError):
                    codec.decode_archive(
                        container.pack(aa, mm, compression='none'), binary=self.binary
                    )
                run.assert_not_called()

    def test_changed_method_native_tolerance_binary_or_inflated_shape_reject(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        for key, value in [
            ('shape', [999999, 7, 3]),
            ('profile', 'invented'),
            ('epsilon', -1),
            ('author_commit', 'a' * 40),
            ('binary_sha256', 'b' * 64),
        ]:
            with self.subTest(key=key), mock.patch.object(codec, '_run') as run:
                with self.assertRaises((ValueError, MemoryError)):
                    codec.decode_archive(
                        container.pack(arrays, dict(metadata, **{key: value}), compression='none'),
                        binary=self.binary,
                    )
                run.assert_not_called()
        group = next(i for i, g in enumerate(metadata['groups']) if g['storage'] == 'author')
        name = f'g{group:04d}_s0'
        stream = bytearray(arrays[name].tobytes())
        stream[0] ^= 1
        with mock.patch.object(codec, '_run') as run:
            with self.assertRaises(ValueError):
                codec.decode_archive(
                    container.pack(
                        dict(arrays, **{name: np.frombuffer(stream, np.uint8)}),
                        metadata,
                        compression='none',
                    ),
                    binary=self.binary,
                )
            run.assert_not_called()

    def test_fresh_source_error_is_authoritative_and_no_failure_fallback(self):
        original = self.fake_run

        def corrupt(command, directory, budget, file_limit):
            original(command, directory, budget, file_limit)
            if command[1] == 'decode':
                path = Path(command[3])
                path.write_bytes((np.fromfile(path, dtype='<f4') + 0.1).astype('<f4').tobytes())

        self.method = 'pfpl'
        with mock.patch.object(codec, '_run', side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, 'Euclidean error'):
                codec.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    0.001,
                    method='pfpl',
                    binary=self.binary,
                    profile='abs-serial',
                )
        with mock.patch.object(codec, '_run', side_effect=RuntimeError('native failure')):
            with self.assertRaisesRegex(RuntimeError, 'native failure'):
                codec.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    0.001,
                    method='pfpl',
                    binary=self.binary,
                    profile='abs-serial',
                )

    def test_invalid_input_fixed_caps_and_single_global_budget(self):
        with mock.patch.object(codec, '_run') as run:
            for kwargs in (
                dict(max_work_bytes=1 << 20),
                dict(max_work_bytes=512 << 20),
                dict(wall_seconds=0),
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    codec.encode_candidate(
                        self.X,
                        self.times,
                        self.valid,
                        0.001,
                        method='pfpl',
                        binary=self.binary,
                        profile='abs-serial',
                        **kwargs,
                    )
            bad = self.X.copy()
            bad[0, 0] = np.nan
            with self.assertRaises(ValueError):
                codec.encode_candidate(
                    bad,
                    self.times,
                    self.valid,
                    0.001,
                    method='pfpl',
                    binary=self.binary,
                    profile='abs-serial',
                )
            run.assert_not_called()
        with mock.patch.object(codec, 'MAX_GROUPS', 1):
            with self.assertRaisesRegex(ValueError, 'groups exceed'):
                self.encode()
        with mock.patch.object(codec, 'MAX_ROUTES', 1):
            with self.assertRaisesRegex(ValueError, 'routes exceed'):
                self.encode()
        budgets = []

        def watch(command, directory, budget, file_limit):
            budgets.append(budget)
            return self.fake_run(command, directory, budget, file_limit)

        with mock.patch.object(codec, '_run', side_effect=watch):
            codec.encode_candidate(
                self.X,
                self.times,
                self.valid,
                0.001,
                method='pfpl',
                binary=self.binary,
                profile='abs-serial',
            )
        self.assertTrue(budgets)
        self.assertEqual(len({id(b) for b in budgets}), 1)

    def test_empty_visibility_and_singletons_need_no_native_command(self):
        for visible in (False, True):
            X = np.array([[[2.0, 3.0, 4.0]]], np.float32)
            mask = np.array([[visible]], bool)
            with mock.patch.object(codec, '_run') as run:
                blob, metrics = codec.encode_candidate(
                    X,
                    np.array([9.0], np.float64),
                    mask,
                    0.01,
                    method='pfpl',
                    binary=self.binary,
                    profile='abs-serial',
                )
                restored = codec.decode_archive(blob, binary=self.binary)
                run.assert_not_called()
            self.assertEqual(metrics['exact_fallback_observations'], int(visible))
            np.testing.assert_array_equal(restored.valid, mask)
            if visible:
                np.testing.assert_array_equal(restored.positions, X)
            else:
                self.assertTrue(np.isnan(restored.positions).all())

    def test_common_native_size_floor_is_fixed_before_calling_any_engine(self):
        for shape, storage in [
            ((2, 31), 'raw'),
            ((2, 32), 'author'),
            ((8, 8), 'author'),
            ((1, 100), 'raw'),
        ]:
            with self.subTest(shape=shape):
                groups, _ = codec._groups(np.ones(shape, bool))
                self.assertEqual(groups[0]['storage'], storage)


if __name__ == '__main__':
    unittest.main()
