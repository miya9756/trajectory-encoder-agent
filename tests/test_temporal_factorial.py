"""Controlled sparsity/packing effects with gaps and exact outer identities."""

import copy
import unittest
from unittest import mock

import numpy as np

from benchmarks import temporal_factorial as study
from trajectory_codec import api, container
from trajectory_codec.native import temporal


def fixture(tracks=6):
    times = np.linspace(0, 1, 11, dtype=np.float64) ** 1.4
    source = np.array(
        [
            np.column_stack((times + i * 0.3, times**2 - i * 0.1, 0.03 * np.sin(times * 5 + i)))
            for i in range(tracks)
        ],
        np.float32,
    )
    valid = np.ones(source.shape[:2], bool)
    valid[0, 3:6] = False
    valid[1] = False
    valid[2] = False
    valid[2, 4] = True
    source[~valid] = np.nan
    return source, times, valid


class TemporalFactorialContracts(unittest.TestCase):
    def test_off_stores_every_observed_endpoint_and_native_quantization(self):
        x, clock, mask = fixture()
        arrays, details = study._adjacent(x, clock, mask, 0.01, 64 << 20)
        sparse, native = temporal.encode(
            x,
            clock,
            mask,
            0.01,
            'greedy-mixed',
            threads=1,
            quantization_ratio=0.5,
            max_work_bytes=64 << 20,
        )
        self.assertEqual(details['q'], native['q'])
        self.assertEqual(details['origin'], native['origin'])
        self.assertEqual(arrays['controls'].dtype, sparse['controls'].dtype)
        self.assertEqual(len(arrays['controls']), int(mask.sum()))
        self.assertTrue(np.all(arrays['degrees'] == 1))
        decoded = temporal.decode(arrays, details, clock, mask).astype(x.dtype)
        canonical = (
            np.rint((x.astype(float) - details['origin']) / details['q']) * details['q']
            + details['origin']
        ).astype(x.dtype)
        self.assertEqual(decoded[mask].tobytes(), canonical[mask].tobytes())

    def test_four_cells_preserve_identities_and_spatial_toggle_geometry(self):
        x, clock, mask = fixture()
        ids = np.array([2**32 - 1, 2, 9, 13, 17, 4], np.uint32)
        labels = np.array([3, 3, 8, 8, 10, 11], np.uint16)
        faces = np.array([[0, 1, 2], [2, 3, 5]], np.uint32)
        records = {}
        metrics = {}
        for cell in study.CELLS:
            blob, metrics[cell] = study.encode_archive(
                x,
                clock,
                mask,
                0.01,
                cell,
                track_ids=ids,
                organ_labels=labels,
                triangles=faces,
                max_work_bytes=64 << 20,
            )
            record = study.decode_archive(blob, max_work_bytes=64 << 20)
            records[cell] = record
            for actual, original in (
                (record.track_ids, ids),
                (record.organ_labels, labels),
                (record.triangles, faces),
                (record.times, clock),
                (record.valid, mask),
            ):
                self.assertEqual(actual.dtype, original.dtype)
                self.assertEqual(actual.tobytes(), original.tobytes())
            self.assertTrue(np.all(np.isnan(record.positions[~mask])))
            self.assertTrue(api.audit(x, record.positions, mask, 0.01)['passed'])
            self.assertEqual(metrics[cell]['complete_bytes'], len(blob))
        for temporal_switch in ('T0', 'T1'):
            a, b = temporal_switch + 'S0', temporal_switch + 'S1'
            self.assertEqual(records[a].positions.tobytes(), records[b].positions.tobytes())
            self.assertEqual(metrics[a]['decoded_sha256'], metrics[b]['decoded_sha256'])
            for key in ('q', 'origin', 'integer_dtype'):
                self.assertEqual(
                    metrics[a]['packet_parameters'][0][key], metrics[b]['packet_parameters'][0][key]
                )
        self.assertEqual(metrics['T0S0']['stored_control_vectors'], int(mask.sum()))
        self.assertLess(metrics['T1S0']['stored_control_vectors'], int(mask.sum()))

    def test_source_motion_permutation_does_not_use_complexity_or_refit(self):
        x, clock, mask = fixture()
        from trajectory_codec.native import ordering

        with mock.patch.object(ordering, 'order', wraps=ordering.order) as order:
            study.encode_packet(x, clock, mask, 0.01, 'T1S1', max_work_bytes=64 << 20)
        self.assertIsNone(order.call_args.kwargs['complexity'])
        self.assertEqual(order.call_args.kwargs['mode'], 'motion')

    def test_multiple_packets_cover_every_original_row(self):
        x, clock, mask = fixture(129)
        blob, metrics = study.encode_archive(x, clock, mask, 0.01, 'T0S1', max_work_bytes=64 << 20)
        record = study.decode_archive(blob, max_work_bytes=64 << 20)
        self.assertEqual(len(metrics['packet_parameters']), 2)
        self.assertEqual(record.positions.shape, x.shape)
        self.assertTrue(api.audit(x, record.positions, mask, 0.01)['passed'])
        self.assertEqual(record.track_ids.tolist(), list(range(129)))

    def test_bad_index_and_side_visibility_rejected(self):
        x, clock, mask = fixture()
        blob, _ = study.encode_archive(x, clock, mask, 0.01, 'T0S0', max_work_bytes=64 << 20)
        arrays, metadata = container.unpack(blob)
        bad = copy.deepcopy(arrays)
        bad['offsets'][-1] += 1
        with self.assertRaises(ValueError):
            study.decode_archive(container.pack(bad, metadata, compression='none'))
        side, identity = container.unpack(arrays['identity'].tobytes())
        side['valid'] = side['valid'].copy()
        side['valid'][0, 0] = False
        arrays['identity'] = np.frombuffer(container.pack(side, identity), np.uint8)
        with self.assertRaises(ValueError):
            study.decode_archive(container.pack(arrays, metadata, compression='none'))

    def test_budget_and_unrepresentable_coordinates_fail_no_fallback(self):
        x, clock, mask = fixture()
        with self.assertRaises(MemoryError):
            study._adjacent(x, clock, mask, 0.01, 1024)
        x[0, 0] = np.finfo(np.float32).max
        with self.assertRaises(ValueError):
            study.encode_packet(x, clock, mask, 0.01, 'T0S0', max_work_bytes=64 << 20)

    def test_paired_quantization_and_geometry_mismatches_are_visible(self):
        rows = [
            dict(
                dataset='example',
                cell=cell,
                status='pass',
                decoded_sha256=cell[:2],
                packet_parameters=[dict(q=0.01, origin=[1.0, 2.0, 3.0], integer_dtype='<i4')],
            )
            for cell in study.CELLS
        ]
        cases = [dict(dataset='example')]
        spatial, quantization = study.paired_checks(rows, cases)
        self.assertTrue(all(r['bitwise_decoded_equal'] for r in spatial))
        self.assertTrue(quantization[0]['canonical_quantization_equal'])
        rows[0]['packet_parameters'][0]['q'] = 0.02
        self.assertFalse(study.paired_checks(rows, cases)[1][0]['canonical_quantization_equal'])
        rows[1]['decoded_sha256'] = 'different'
        self.assertFalse(study.paired_checks(rows, cases)[0][0]['bitwise_decoded_equal'])


if __name__ == '__main__':
    unittest.main()
