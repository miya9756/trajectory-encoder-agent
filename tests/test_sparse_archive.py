"""An exact base with sparse corrections: bound by construction, exact side information."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import observed, staged_mesh
from trajectory_agent.archive import decode_archive
from trajectory_codec import container, sparse_archive as sparse
from trajectory_codec.integer_planes import planes

EPSILON = 0.004


def field(n=120, frames=40, seed=0, noise=0.0005):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, frames)
    rest = rng.normal(size=(n, 3))
    x = rest[:, None, :] * (1 + 0.3 * np.sin(5 * t)[None, :, None])
    x = x + np.stack([np.sin(3 * t), t, 0 * t], 1)[None] + noise * rng.normal(size=(n, frames, 3))
    return x.astype(np.float32), np.linspace(1.0, 2.5, frames)


def worst(x, y, valid):
    return float(np.hypot.reduce(x[valid].astype(np.float64) - y[valid], axis=1).max())


class SparseStageArchives(unittest.TestCase):
    def setUp(self):
        self.x, self.times = field(noise=0.004)
        self.valid = np.ones(self.x.shape[:2], bool)
        self.valid[:30, :11] = False  # late births
        self.valid[40:55, 28:] = False  # early retirement
        self.valid[60, 5:9] = False  # a gap: two intervals of one row
        self.valid[61] = False  # never observed
        self.x[~self.valid] = np.nan
        self.ids = (np.arange(len(self.x), dtype=np.uint64) * 5 + 2**63)[::-1].copy()
        self.labels = (np.arange(len(self.x)) % 4 - 1).astype(np.int8)

    def encode(self, **options):
        return sparse.encode_candidate(
            self.x,
            self.times,
            self.valid,
            EPSILON,
            track_ids=self.ids,
            organ_labels=self.labels,
            **options,
        )

    def test_observed_fields_round_trip_through_the_public_decoder(self):
        for order in sparse.ORDERS:
            for base in ('basis16', 'basis64', 'rig16', 'rig16-basis64'):
                with self.subTest(order=order, base=base):
                    blob, metrics = self.encode(order=order, base=base)
                    self.assertEqual(blob, self.encode(order=order, base=base)[0])
                    record = decode_archive(blob)
                    self.assertEqual(record.scope, 'observed')
                    self.assertEqual(record.positions.dtype, np.float32)
                    self.assertLessEqual(worst(self.x, record.positions, self.valid), EPSILON)
                    self.assertTrue(np.isnan(record.positions[~self.valid]).all())
                    np.testing.assert_array_equal(record.valid, self.valid)
                    self.assertEqual(record.times.tobytes(), self.times.tobytes())
                    self.assertEqual(record.track_ids.dtype, self.ids.dtype)
                    self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
                    self.assertEqual(record.labels.tobytes(), self.labels.tobytes())
                    again = sparse.decode_archive(blob)
                    self.assertEqual(again.positions.tobytes(), record.positions.tobytes())
                    self.assertEqual(metrics['complete_bytes'], len(blob))
                    self.assertFalse(metrics['external_decoder_required'])
                    self.assertEqual(metrics['order_packet_bytes'] > 0, order == 'morton')
                    self.assertGreater(metrics['visibility_groups'], 3)
                    self.assertGreater(metrics['exact_fallback_observations'], 0)

    def test_a_mesh_keeps_its_triangles_and_decodes_to_a_mesh_record(self):
        x, times = field(seed=3)
        faces = np.array([[i, i + 1, i + 2] for i in range(len(x) - 2)], np.int32)[::-1].copy()
        blob, metrics = sparse.encode_candidate(
            x, times, None, EPSILON, base='basis16', triangles=faces
        )
        record = decode_archive(blob)
        self.assertEqual(record.scope, 'mesh')
        self.assertIsNone(record.valid)
        self.assertEqual(record.triangles.dtype, faces.dtype)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertLessEqual(worst(x, record.positions, np.ones(x.shape[:2], bool)), EPSILON)
        self.assertGreater(metrics['topology_bytes'], 0)
        with self.assertRaises(ValueError):
            sparse.encode_candidate(
                self.x, self.times, self.valid, EPSILON, base='basis16', triangles=faces
            )

    def test_the_cost_follows_the_samples_the_base_misses(self):
        smooth, times = field(noise=0.0)
        rough, _ = field(noise=0.05)
        _, calm = sparse.encode_candidate(smooth, times, None, EPSILON, base='basis16')
        blob, wild = sparse.encode_candidate(rough, times, None, EPSILON, base='basis16')
        self.assertLess(calm['corrected_fraction'], 0.02)
        self.assertGreater(wild['corrected_fraction'], 0.5)
        self.assertGreater(wild['correction_bytes'], 20 * calm['correction_bytes'])
        # Even where almost every sample needs a correction the bound holds.
        record = decode_archive(blob)
        self.assertLessEqual(
            worst(rough, record.positions, np.ones(rough.shape[:2], bool)), EPSILON
        )
        self.assertLessEqual(wild['max_error'], EPSILON)

    def test_corrections_are_minimal_and_reach_the_bound_from_any_base(self):
        rng = np.random.default_rng(4)
        part = rng.normal(size=(50, 20, 3)).astype(np.float32)
        prediction = part.astype(np.float64) + rng.normal(scale=0.003, size=part.shape)
        step = sparse._step(EPSILON)
        k = sparse._corrections(part, prediction, EPSILON, step)
        formed = sparse._formed(prediction, k, step)
        self.assertLessEqual(np.hypot.reduce(part - formed, axis=-1).max(), EPSILON)
        untouched = (k == 0).all(axis=-1)
        inside = np.hypot.reduce(part - sparse._formed(prediction, 0 * k, step), axis=-1) <= EPSILON
        np.testing.assert_array_equal(untouched, inside)
        # Most corrected samples move in one coordinate only.
        moved = (k != 0).sum(axis=-1)[~untouched]
        self.assertGreater((moved == 1).mean(), 0.5)

    def test_the_coefficient_step_is_chosen_by_measured_bytes(self):
        from trajectory_codec.native import integer_basis

        x, times = field(n=400, frames=60, noise=0.0002)
        sizes = {}
        for factors in ((1.0,), sparse.COEFFICIENT_FACTORS):
            with mock.patch.object(sparse, 'COEFFICIENT_FACTORS', factors):
                blob, metrics = sparse.encode_candidate(x, times, None, 0.02, base='basis64')
            record = decode_archive(blob)
            self.assertLessEqual(worst(x, record.positions, np.ones(x.shape[:2], bool)), 0.02)
            sizes[len(factors)] = (len(blob), metrics['model_bytes'])
        # A loose tolerance on a smooth field: a coarser base is smaller overall.
        self.assertLess(sizes[len(sparse.COEFFICIENT_FACTORS)][0], sizes[1][0])
        self.assertLess(sizes[len(sparse.COEFFICIENT_FACTORS)][1], sizes[1][1])
        # One fit serves every step, and the finest is the model it always gave.
        models = integer_basis.fit_models(x, 'basis64', 0.02, (1.0, 2.0, 4.0))
        self.assertEqual(models[0], integer_basis.fit_model(x, 'basis64', 0.02))
        self.assertGreater(len(models[0]), len(models[2]))
        for bad in ((), (0.5,), (True,), ('2',)):
            with self.assertRaises(ValueError):
                integer_basis.fit_models(x, 'basis64', 0.02, bad)

    def test_inputs_are_checked(self):
        x, times = field()
        for bad in (
            dict(X=x.astype(np.float64)),
            dict(order='random'),
            dict(base='lattice'),
            dict(base='basis7'),
            dict(epsilon=0.0),
            dict(times=times[::-1].copy()),
            dict(track_ids=np.zeros(len(x), np.int32)),
            dict(organ_labels=np.zeros(len(x), np.float32)),
        ):
            arguments = dict(X=x, times=times, valid=None, epsilon=EPSILON)
            arguments.update(bad)
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                sparse.encode_candidate(
                    arguments.pop('X'),
                    arguments.pop('times'),
                    arguments.pop('valid'),
                    arguments.pop('epsilon'),
                    **arguments,
                )
        with self.assertRaises(MemoryError):
            sparse.encode_candidate(x, times, None, EPSILON, max_work_bytes=8 << 20)

    def test_changed_archives_are_refused(self):
        blob, _ = self.encode(order='morton', base='basis16')
        arrays, meta = container.unpack(blob)

        def repack(changed=arrays, metadata=meta, compression='none'):
            return container.pack(changed, metadata, compression=compression)

        groups = copy.deepcopy(meta['groups'])
        groups[0]['rows'] += 1
        corrections, cm = container.unpack(arrays['corrections'].tobytes())

        def corrected(**changes):
            packet = container.pack(dict(corrections, **changes), cm, level=19)
            return repack(dict(arrays, corrections=np.frombuffer(packet, np.uint8)))

        count = cm['count']
        self.assertGreater(count, 2)
        models = sorted(name for name in arrays if name.endswith('_model'))
        mutations = [
            repack(metadata=dict(meta, epsilon=meta['epsilon'] * 2)),
            repack(metadata=dict(meta, step=meta['step'] * 2)),
            repack(metadata=dict(meta, base='basis32')),
            repack(metadata=dict(meta, order='given')),
            repack(metadata=dict(meta, groups=groups)),
            repack(metadata=dict(meta, triangles=dict(faces=3, dtype='<i4'))),
            repack(metadata=dict(meta, extra=1)),
            repack(compression='zstd'),
            repack({k: v for k, v in arrays.items() if k != 'orders'}),
            repack(dict(arrays, more=arrays['identity'])),
            repack(dict(arrays, **{models[0]: arrays[models[1]]})),
            corrected(cells=planes(np.full(count, 10**7))),
            corrected(cells=planes(np.zeros(count, np.int64))),
            corrected(
                kx=planes(np.zeros(count)), ky=planes(np.zeros(count)), kz=planes(np.zeros(count))
            ),
            corrected(kx=planes(np.zeros(count - 1))),
            corrected(kx=planes(np.full(count, sparse.MAX_CORRECTION + 1))),
            bytearray(blob),
        ]
        for index, broken in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises((ValueError, MemoryError)):
                    sparse.decode_archive(broken)
        with self.assertRaises(MemoryError):
            sparse.decode_archive(blob, max_work_bytes=4 << 20)
        with self.assertRaises(ValueError):
            sparse.decode_archive(blob, threads=2)

    def test_the_selectors_run_sparse_rows_without_any_decoder_binary(self):
        labels = ['native-delta', 'basis16+sparse', 'morton+basis16+sparse', 'mdz']
        with mock.patch.object(observed, 'source_fingerprints', return_value={'test': 'stable'}):
            blob, plan = observed.select_field_encoder(
                self.x,
                self.times,
                self.valid,
                EPSILON,
                track_ids=self.ids,
                organ_labels=self.labels,
                candidates=labels,
            )[:2]
        rows = {row['label']: row for row in plan['candidates']}
        self.assertEqual(rows['mdz']['status'], 'skipped')
        self.assertEqual(rows['basis16+sparse']['status'], 'pass')
        self.assertIn(plan['selected']['label'], ('basis16+sparse', 'morton+basis16+sparse'))
        self.assertEqual(container.packet_info(blob)['metadata']['kind'], sparse.KIND)
        x, times = field(seed=5)
        faces = np.array([[i, i + 1, i + 2] for i in range(len(x) - 2)], np.uint32)
        blob, plan = staged_mesh.select_staged_mesh(
            x, times, faces, EPSILON, candidates=['basis16+sparse', 'rig16+sparse', 'mdz']
        )
        self.assertEqual(plan['candidates'][2]['status'], 'skipped')
        self.assertIn(plan['selected']['residual'], ('sparse',))
        record = decode_archive(blob)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())

    def test_a_workspace_above_the_base_models_cap_changes_nothing(self):
        # The base models admit 256 MiB; a larger budget once failed every sparse row.
        def select(work, **options):
            with mock.patch.object(
                observed, 'source_fingerprints', return_value={'test': 'stable'}
            ):
                return observed.select_field_encoder(
                    self.x,
                    self.times,
                    self.valid,
                    EPSILON,
                    track_ids=self.ids,
                    candidates=['basis+sparse', 'rig16+sparse'],
                    max_work_bytes=work,
                    **options,
                )

        blob, plan = select(256 << 20)
        for work in (512 << 20, 2 << 30):
            with self.subTest(work_mib=work >> 20):
                larger, larger_plan = select(work)
                self.assertEqual(larger, blob)
                self.assertEqual([r['status'] for r in larger_plan['candidates']], ['pass'] * 2)
                self.assertEqual(
                    decode_archive(larger, max_work_bytes=work).positions.shape, self.x.shape
                )

    def test_the_fast_profile_is_one_self_contained_row(self):
        def select(**options):
            with mock.patch.object(
                observed, 'source_fingerprints', return_value={'test': 'stable'}
            ):
                return observed.select_field_encoder(
                    self.x,
                    self.times,
                    self.valid,
                    EPSILON,
                    track_ids=self.ids,
                    organ_labels=self.labels,
                    **options,
                )[:2]

        blob, plan = select(profile='fast')
        self.assertEqual([row['label'] for row in plan['candidates']], ['basis+sparse'])
        self.assertEqual(plan['selected']['label'], 'basis+sparse')
        self.assertEqual(blob, select(candidates=['basis+sparse'])[0])
        self.assertGreaterEqual(len(blob), len(select()[0]))
        record = decode_archive(blob)
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
        visible = self.valid
        error = np.hypot.reduce(record.positions.astype(np.float64) - self.x, axis=2)
        self.assertLessEqual(float(error[visible].max()), EPSILON)

    def test_a_point_field_selection_fits_a_shared_rig_once(self):
        x, times = field(seed=7)
        valid = np.ones(x.shape[:2], bool)

        def select(labels):
            with mock.patch.object(
                observed, 'source_fingerprints', return_value={'test': 'stable'}
            ):
                return observed.select_field_encoder(x, times, valid, EPSILON, candidates=labels)

        blob, plan = select(['rig16+sparse', 'rig16+basis64+sparse'])[:2]
        shared = plan['shared_work']
        self.assertEqual((shared['base_model_executions'], shared['base_model_cache_hits']), (1, 1))
        # The cache changes time only: each row alone gives the same bytes.
        for row in plan['candidates']:
            alone, single = select([row['label']])[:2]
            self.assertNotIn('shared_work', single)
            self.assertEqual(single['candidates'][0]['complete_bytes'], row['complete_bytes'])
            if row['label'] == plan['selected']['label']:
                self.assertEqual(alone, blob)
        # Rows in different orders see different rows first and share nothing.
        self.assertNotIn('shared_work', select(['rig16+sparse', 'morton+rig16+sparse'])[1])


if __name__ == '__main__':
    unittest.main()
