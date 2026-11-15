"""Synthetic observed spatial composition contracts; no external author fits."""

from __future__ import annotations
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from trajectory_codec import container
from trajectory_codec.author import reference_observed as base
from trajectory_codec.author import reference_observed_mdz as codec


class ObservedMdzSpatialContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'mdz'
        self.binary.write_bytes(b'pinned fake MDZ transport')
        self.binary.chmod(0o755)
        rng = np.random.default_rng(41)
        self.times = (np.arange(48, dtype=np.float64) / 47) ** 1.3
        self.times[0] = -0.0
        t = np.linspace(0, 1, 48)
        seed = rng.normal(size=(14, 3))
        velocity = rng.normal(size=(14, 3)) * 0.2
        self.X = (
            seed[:, None, :]
            + velocity[:, None, :] * t[None, :, None]
            + 0.05 * t[None, :, None] ** 2
        ).astype(np.float32)
        for row, s in zip(range(8, 12), (3, 1, 4, 2)):
            self.X[row, :, 0] = s * (1 - 2 * t)
            self.X[row, :, 1:] = 0.0
        self.valid = np.ones((14, 48), bool)
        self.valid[4:8, :4] = False
        self.valid[8:12, 16:24] = False
        self.valid[12:] = False
        self.valid[12, 17] = True
        self.X[~self.valid] = np.nan
        self.ids = np.arange(14, dtype=np.uint64) + (1 << 63)
        self.labels = np.arange(14, dtype=np.int16) - 7
        self.commands = []
        self.budgets = []

    def fake_run(self, command, directory, budget, file_limit):
        self.commands.append(command)
        self.budgets.append(budget)
        self.assertEqual(budget.label, base._runtime.policy.label)
        source, target = Path(command[2]), Path(command[3])
        target.write_bytes(source.read_bytes())
        return 0.0001

    def encode(self, profile='morton-lattice', **kw):
        with mock.patch.object(base, '_run', side_effect=self.fake_run):
            return codec.encode_candidate(
                self.X,
                self.times,
                self.valid,
                0.001,
                binary=self.binary,
                profile=profile,
                track_ids=self.ids,
                organ_labels=self.labels,
                **kw,
            )

    def decode(self, blob, **kw):
        with mock.patch.object(base, '_run', side_effect=self.fake_run):
            return codec.decode_archive(blob, binary=self.binary, **kw)

    def test_all_profiles_restore_exact_clock_mask_ids_labels_and_hidden_nan(self):
        for profile in codec.PROFILES:
            with self.subTest(profile=profile):
                blob, metrics = self.encode(profile)
                record = self.decode(blob)
                self.assertEqual(record.positions.dtype, self.X.dtype)
                if codec._parts(profile)[1] in (None, 'lattice', 'basis64', 'rig64-basis64'):
                    np.testing.assert_array_equal(
                        record.positions[self.valid], self.X[self.valid]
                    )
                else:
                    # A coarser base leaves a float32 correction that need not
                    # add back exactly; the codec reserves this formation error.
                    np.testing.assert_allclose(
                        record.positions[self.valid], self.X[self.valid], rtol=0, atol=1e-6
                    )
                self.assertTrue(np.isnan(record.positions[~self.valid]).all())
                self.assertEqual(record.times.tobytes(), self.times.tobytes())
                self.assertEqual(record.track_ids.dtype, self.ids.dtype)
                self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
                self.assertEqual(record.labels.dtype, self.labels.dtype)
                self.assertEqual(record.labels.tobytes(), self.labels.tobytes())
                np.testing.assert_array_equal(record.valid, self.valid)
                self.assertEqual(metrics['complete_bytes'], len(blob))
                self.assertTrue(metrics['audit_passed'])
                self.assertGreater(metrics['exact_fallback_observations'], 0)
                self.assertGreater(len(blob), metrics['author_stream_bytes'])
                self.assertEqual(metrics['model_bytes'] > 0, codec._parts(profile)[1] is not None)
                self.assertEqual(metrics['order_packet_bytes'] > 0, 'morton' in profile)
                self.assertEqual(record.metadata['kind'], codec.KIND)
                self.assertEqual(record.metadata['inner_profile'], 'adp-batch10')
                self.assertEqual(record.metadata['adaptive_policy'], codec.ADAPTIVE_POLICY)
                self.assertEqual(metrics['effective_inner_profile'], 'adp-batch10')

    def test_permutations_are_interval_local_for_the_same_multirun_rows(self):
        blob, _ = self.encode('morton-lattice')
        state = codec._unpack(blob, 256 << 20)
        groups = state['prepared'][1]['groups']
        identity = state['prepared'][2]
        found = []
        for g in groups:
            rows = identity['routes'][g['route_start'] : g['route_start'] + g['rows']]
            if np.array_equal(rows, np.arange(8, 12)):
                found.append(state['order'][g['route_start'] : g['route_start'] + g['rows']])
        self.assertEqual(len(found), 2)
        self.assertFalse(np.array_equal(*found))
        record = self.decode(blob)
        np.testing.assert_array_equal(record.positions[self.valid], self.X[self.valid])

    def test_all_hidden_or_small_preserves_direct_packet_verbatim_without_model_or_author(self):
        for hidden in (False, True):
            X = np.arange(2 * 7 * 3, dtype=np.float32).reshape(2, 7, 3)
            valid = np.full((2, 7), not hidden, bool)
            X[~valid] = np.nan
            times = np.arange(7, dtype=np.float64)
            with mock.patch.object(base, '_run') as run, mock.patch(
                'trajectory_codec.native.motion_model.fit_model'
            ) as fit:
                direct, _ = base.encode_candidate(
                    X, times, valid, 0.001, method='mdz', binary=self.binary, profile='adp-full'
                )
                for profile in codec.PROFILES:
                    blob, metrics = codec.encode_candidate(
                        X, times, valid, 0.001, binary=self.binary, profile=profile
                    )
                    self.assertEqual(blob, direct)
                    self.assertEqual(metrics['effective_profile'], 'direct-exact-observed')
                    self.assertIsNotNone(metrics['fallback_reason'])
                    self.assertEqual(metrics['model_bytes'], 0)
                    restored = codec.decode_archive(blob, binary=self.binary)
                    np.testing.assert_array_equal(restored.valid, valid)
                run.assert_not_called()
                fit.assert_not_called()

    def test_no_labels_and_default_ids_are_preserved(self):
        with mock.patch.object(base, '_run', side_effect=self.fake_run):
            blob, _ = codec.encode_candidate(
                self.X, self.times, self.valid, 0.001, binary=self.binary, profile='lattice'
            )
            record = codec.decode_archive(blob, binary=self.binary)
        self.assertIsNone(record.labels)
        np.testing.assert_array_equal(record.track_ids, np.arange(len(self.X), dtype=np.uint32))

    def test_shared_budget_spans_model_encode_and_fresh_decode(self):
        self.encode()
        self.assertTrue(self.commands)
        self.assertEqual(len({id(b) for b in self.budgets}), 1)
        self.assertEqual(self.budgets[0].cpu_seconds, 90)

    def test_failure_is_not_rescued_by_a_smaller_scope_or_raw_fallback(self):
        with mock.patch.object(base, '_run', side_effect=RuntimeError('author failed')):
            with self.assertRaisesRegex(RuntimeError, 'author failed'):
                codec.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    0.001,
                    binary=self.binary,
                    profile='morton-lattice',
                )
        original = self.fake_run

        def corrupt(command, directory, budget, limit):
            original(command, directory, budget, limit)
            if command[1] == 'decode':
                p = Path(command[3])
                a = np.fromfile(p, dtype='<f4')
                p.write_bytes((a + 0.1).astype('<f4').tobytes())

        with mock.patch.object(base, '_run', side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, 'Euclidean audit'):
                codec.encode_candidate(
                    self.X, self.times, self.valid, 0.001, binary=self.binary, profile='lattice'
                )

    def test_bad_profile_dtype_visibility_work_and_deadline_fail_before_author(self):
        with mock.patch.object(base, '_run') as run:
            for change in (
                dict(profile='auto'),
                dict(max_work_bytes=1 << 20),
                dict(max_work_bytes=512 << 20),
                dict(wall_seconds=0),
            ):
                options = dict(profile='morton', binary=self.binary)
                options.update(change)
                with self.assertRaises((ValueError, MemoryError)):
                    codec.encode_candidate(self.X, self.times, self.valid, 0.001, **options)
            with self.assertRaisesRegex(ValueError, 'float32'):
                codec.encode_candidate(
                    self.X.astype(np.float64),
                    self.times,
                    self.valid,
                    0.001,
                    binary=self.binary,
                    profile='morton',
                )
            changed = self.X.copy()
            changed[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, 'finite'):
                codec.encode_candidate(
                    changed, self.times, self.valid, 0.001, binary=self.binary, profile='morton'
                )
            run.assert_not_called()

    def test_outer90_or120_second_allowance_is_clamped_for_common_facade(self):
        from trajectory_agent.archive import decode_archive

        for wall in (90, 120):
            blob, metrics = self.encode('morton', wall_seconds=wall)
            self.assertEqual(metrics['resource_limits']['candidate_wall_seconds'], 88.0)
            self.assertEqual(metrics['resource_limits']['requested_wall_seconds'], wall)
            with mock.patch.object(base, '_run', side_effect=self.fake_run):
                restored = decode_archive(
                    blob, decoder_binaries={'mdz': self.binary}, wall_seconds=wall
                )
            np.testing.assert_array_equal(restored.positions[self.valid], self.X[self.valid])
        self.assertEqual(codec._wall(90), 88.0)
        self.assertEqual(codec._wall(0.125), 0.125)

    def test_mutated_model_permutation_route_and_binary_reject_before_author(self):
        blob, _ = self.encode()
        arrays, meta = container.unpack(blob)
        mutations = []
        mutations.append(
            container.pack(arrays, dict(meta, binary_sha256='a' * 64), compression='none')
        )
        mutations.append(container.pack(arrays, dict(meta, epsilon=-1.0), compression='none'))
        mutations.append(container.pack(arrays, dict(meta, profile='invented'), compression='none'))
        order, om = container.unpack(arrays['orders'].tobytes())
        changed = order['permutation'].copy()
        changed[1] = changed[0]
        order_blob = container.pack(dict(permutation=changed), om, compression='zstd')
        mutations.append(
            container.pack(
                dict(arrays, orders=np.frombuffer(order_blob, np.uint8)), meta, compression='none'
            )
        )
        name = next(n for n in arrays if n.endswith('_model'))
        model, mm = container.unpack(arrays[name].tobytes())
        model_blob = container.pack(model, dict(mm, shape=[99, 2, 3]), compression='zstd')
        mutations.append(
            container.pack(
                dict(arrays, **{name: np.frombuffer(model_blob, np.uint8)}),
                meta,
                compression='none',
            )
        )
        inner, im = container.unpack(arrays['inner'].tobytes())
        changed = copy.deepcopy(im)
        changed['groups'][0]['route_start'] += 1
        inner_blob = container.pack(inner, changed, compression='none')
        mutations.append(
            container.pack(
                dict(arrays, inner=np.frombuffer(inner_blob, np.uint8)), meta, compression='none'
            )
        )
        for broken in mutations:
            with mock.patch.object(base, '_run') as run:
                with self.assertRaises((ValueError, MemoryError)):
                    codec.decode_archive(broken, binary=self.binary)
                run.assert_not_called()

    def test_integer_bases_decode_identically_and_reject_a_changed_model(self):
        for profile in codec.BASES + tuple('morton-' + name for name in codec.BASES):
            with self.subTest(profile=profile):
                blob, metrics = self.encode(profile)
                first, second = self.decode(blob), self.decode(blob)
                self.assertEqual(
                    first.positions[self.valid].tobytes(), second.positions[self.valid].tobytes()
                )
                arrays, meta = container.unpack(blob)
                names = sorted(n for n in arrays if n.endswith('_model'))
                self.assertEqual(sum(arrays[n].nbytes for n in names), metrics['model_bytes'])
                # A model of another profile, and a truncated one, are both refused.
                other = 'rig64-basis64' if 'rig' not in profile else 'basis64'
                swapped, _ = self.encode(other)
                foreign = container.unpack(swapped)[0][names[0]]
                for payload in (foreign, arrays[names[0]][:-1]):
                    broken = container.pack(
                        dict(arrays, **{names[0]: payload}), meta, compression='none'
                    )
                    with mock.patch.object(base, '_run') as run:
                        with self.assertRaises((ValueError, MemoryError)):
                            codec.decode_archive(broken, binary=self.binary)
                        run.assert_not_called()

    def test_declared_model_cap_preflights_before_fit(self):
        with mock.patch.object(codec, 'MAX_MODEL_RAW_BYTES', 1), mock.patch(
            'trajectory_codec.native.motion_model.fit_model'
        ) as fit:
            with self.assertRaisesRegex(MemoryError, 'model extent'):
                self.encode('lattice')
            fit.assert_not_called()

    def test_float32_formation_reserves_next_binade_and_fails_if_exhausted(self):
        X = np.full((2, 32, 3), np.nextafter(np.float32(2), np.float32(0)), np.float32)
        predictor = X.astype(np.float64)
        residual = np.zeros_like(X)
        reserve = codec._formation_reserve(X, predictor, residual, 0.001)
        self.assertGreaterEqual(reserve, np.sqrt(3) * float(np.spacing(np.float32(2))))
        with self.assertRaisesRegex(ValueError, 'exhausts'):
            codec._formation_reserve(X, predictor, residual, 1e-12)
        self.assertLess(codec._residual_epsilon(0.001, reserve, True), 0.001)

    def test_unsafe_explicit_full_is_rejected_fieldwide_before_any_author_command(self):
        # The first canonical group is safeT48; a later authoredT16 still
        # rejects the entire explicitfull request before that first command.
        with mock.patch.object(base, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'unsafe adaptive probe'):
                base.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    0.001,
                    method='mdz',
                    binary=self.binary,
                    profile='adp-full',
                )
            run.assert_not_called()
        self.assertEqual(base.safe_mdz_profile(self.valid), 'adp-batch10')

    def test_full_probe_boundary11_and18_reject19_safe_and_raw_groups_ignored(self):
        for frames in (11, 18, 19):
            X = np.arange(8 * frames * 3, dtype=np.float32).reshape(8, frames, 3) / 20
            valid = np.ones(X.shape[:2], bool)
            clock = np.arange(frames, dtype=np.float64)
            with mock.patch.object(base, '_run', side_effect=self.fake_run) as run:
                if frames < 19:
                    with self.assertRaisesRegex(ValueError, 'unsafe adaptive probe'):
                        base.encode_candidate(
                            X,
                            clock,
                            valid,
                            0.001,
                            method='mdz',
                            binary=self.binary,
                            profile='adp-full',
                        )
                    run.assert_not_called()
                else:
                    blob, _ = base.encode_candidate(
                        X, clock, valid, 0.001, method='mdz', binary=self.binary, profile='adp-full'
                    )
                    self.assertGreater(len(blob), 0)
                    self.assertTrue(run.called)
            self.assertEqual(
                base.safe_mdz_profile(valid), 'adp-batch10' if frames < 19 else 'adp-full'
            )
        for frames in (11, 18):
            valid = np.ones((2, frames), bool)
            self.assertEqual(base.safe_mdz_profile(valid), 'adp-full')  # exact smallgroup, no probe

    def test_private_native_group_cannot_bypass_guard(self):
        X = np.zeros((8, 13, 3), np.float32)
        with mock.patch.object(base, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'unsafe adaptive probe'):
                base._native_group(
                    X,
                    'mdz',
                    'adp-full',
                    0.1,
                    base._method('mdz', 'adp-full'),
                    self.binary,
                    base._runtime.budget(88),
                    1 << 20,
                )
            run.assert_not_called()

    def test_mesh_payload_full_probe_guard_precedes_any_author_command(self):
        from trajectory_codec.author import reference_mdz

        X = np.zeros((8, 13, 3), np.float32)
        clock = np.arange(13, dtype=np.float64)
        faces = np.array([[0, 1, 2]], np.uint32)
        with mock.patch.object(reference_mdz, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'unsafe adaptive probe'):
                reference_mdz._encode_payload(
                    X, clock, faces, 0.1, binary=self.binary, profile='adp-full'
                )
            run.assert_not_called()

    def test_retired_v1_spatial_kind_is_rejected(self):
        X = np.nan_to_num(self.X, nan=0.0)
        valid = np.ones(X.shape[:2], bool)
        with mock.patch.object(base, '_run', side_effect=self.fake_run):
            blob, _ = codec.encode_candidate(
                X, self.times, valid, 0.001, binary=self.binary, profile='morton-lattice'
            )
        arrays, meta = container.unpack(blob)
        retired = dict(meta, kind='observed-mdz-spatial-reference')
        old_blob = container.pack(arrays, retired, compression='none')
        with mock.patch.object(base, '_run', side_effect=self.fake_run):
            with self.assertRaises(ValueError):
                codec.decode_archive(old_blob, binary=self.binary)
        from trajectory_agent import archive

        with self.assertRaises(ValueError):
            archive.decode_archive(old_blob, decoder_binaries=dict(mdz=self.binary))

    def test_v2_cannot_claim_full_when_canonical_field_requires_batch10(self):
        blob, _ = self.encode()
        arrays, meta = container.unpack(blob)
        with mock.patch.object(base, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'identity differs|safe field policy'):
                codec.decode_archive(
                    container.pack(
                        arrays, dict(meta, inner_profile='adp-full'), compression='none'
                    ),
                    binary=self.binary,
                )
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
