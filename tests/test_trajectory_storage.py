"""Small header-only inventory and extrapolation contract checks."""

import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from benchmarks.trajectory_storage import (
    array_header,
    archive_framing_bytes,
    inspect_source,
    select_files,
    stratified_files,
    estimate_dataset,
    numeric_field,
)


class StorageInventoryTests(unittest.TestCase):
    def test_numeric_header_does_not_need_array_body(self):
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            stream, dict(descr='<f8', fortran_order=False, shape=(3, 5, 2))
        )
        stream.seek(0)
        header = array_header(stream)
        self.assertEqual(header['raw_array_bytes'], 3 * 5 * 2 * 8)
        self.assertEqual(header['shape'], [3, 5, 2])

    def test_zip_inventory_never_unpickles_ancillary_object_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.npz'
            np.savez_compressed(
                path,
                tracks_XYZ=np.zeros((7, 9, 3), np.float64),
                visibility=np.ones((7, 9), bool),
                images_jpeg_bytes=np.array([{'not_numeric': True}], dtype=object),
            )
            result = inspect_source(path, 'adt')
            self.assertEqual(result['shape'], [9, 7, 3])
            self.assertEqual(result['coordinates_bytes'], 9 * 7 * 3 * 8)
            self.assertTrue(result['ancillary_members']['images_jpeg_bytes']['object_dtype'])
            X, valid = numeric_field(path, 'adt')
            self.assertEqual(X.dtype, np.float64)
            self.assertEqual(X.shape, (9, 7, 3))
            self.assertTrue(valid.all())

    def test_kubric_third_channel_is_visibility_not_coordinate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.npy'
            raw = np.zeros((4, 5, 3), np.float32)
            raw[..., -1] = 1
            np.save(path, raw)
            result = inspect_source(path, 'kubric')
            self.assertEqual(result['shape'], [4, 5, 2])
            self.assertEqual(result['coordinates_bytes'], 4 * 5 * 2 * 4)
            self.assertEqual(result['stored_visibility_channel_bytes'], 4 * 5 * 4)

    def test_filename_selection_is_permutation_invariant(self):
        records = [dict(filename=f'{i}.npz') for i in range(17)]
        selected = select_files(records, 'test', 8)
        self.assertEqual(selected, select_files(records[::-1], 'test', 8))
        self.assertEqual(len({r['filename'] for r in selected}), 8)
        self.assertEqual(len(select_files(records, 'test', 99)), 17)

    def test_extrapolation_is_pooled_and_envelope_is_not_confidence_interval(self):
        common = dict(
            status='selected',
            sampled_tracks=2,
            sampled_dense_positions=10,
            sampled_visible_positions=8,
            method='delta',
        )
        rows = [
            dict(common, pilot_coordinates_bytes=100, selected_packet_bytes=50),
            dict(common, pilot_coordinates_bytes=300, selected_packet_bytes=90),
            dict(status='failed'),
        ]
        value = estimate_dataset(dict(coordinates_bytes=4000, direct_source_files=20), rows)
        self.assertEqual(value['estimated_packet_bytes'], 1400)
        self.assertEqual(value['observed_ratio_envelope_packet_bytes'], [1200, 2000])
        self.assertEqual(value['failed_files'], 1)
        self.assertFalse(value['envelope_is_confidence_interval'])

    def test_object_coordinates_are_rejected_without_unpickling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.npy'
            np.save(path, np.zeros((4, 5, 3), dtype=object))
            with self.assertRaises(ValueError):
                inspect_source(path, 'kubric')

    def test_broken_ancillary_member_is_recorded_without_discarding_numeric_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.npz'
            np.savez(
                path, tracks_XYZ=np.zeros((7, 9, 3), np.float64), visibility=np.ones((7, 9), bool)
            )
            with zipfile.ZipFile(path, 'a') as archive:
                archive.writestr('images_jpeg_bytes.npy', b'broken ancillary header')
            result = inspect_source(path, 'adt')
            self.assertEqual(result['coordinates_bytes'], 7 * 9 * 3 * 8)
            self.assertIn('header_failure', result['ancillary_members']['images_jpeg_bytes'])

    def test_broken_required_numeric_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.npz'
            np.savez(path, visibility=np.ones((7, 9), bool))
            with zipfile.ZipFile(path, 'a') as archive:
                archive.writestr('tracks_XYZ.npy', b'broken numeric header')
            with self.assertRaisesRegex(ValueError, 'unreadable required numeric header'):
                inspect_source(path, 'adt')

    def test_direct_and_additional_nested_sources_are_both_sampled(self):
        rows = [dict(filename=f'{i}.npz', stratum='direct') for i in range(8)]
        rows += [dict(filename=f'tmp/{i}.npz', stratum='nested-only') for i in range(100)]
        selected = stratified_files(rows, 'adt', 8)
        self.assertEqual(sum(r['stratum'] == 'direct' for r in selected), 2)
        self.assertEqual(sum(r['stratum'] == 'nested-only' for r in selected), 6)

    def test_stratum_estimates_use_population_coordinate_weights(self):
        common = dict(
            status='selected',
            sampled_tracks=2,
            sampled_dense_positions=10,
            sampled_visible_positions=8,
            method='delta',
            pilot_coordinates_bytes=100,
        )
        rows = [
            dict(common, stratum='direct', selected_packet_bytes=50),
            dict(common, stratum='nested-only', selected_packet_bytes=10),
        ]
        summary = dict(
            strata={
                'direct': dict(source_files=8, coordinates_bytes=1000),
                'nested-only': dict(source_files=100, coordinates_bytes=10000),
            }
        )
        result = estimate_dataset(summary, rows)
        self.assertEqual(result['estimated_packet_bytes'], 1500)
        self.assertEqual(result['observed_ratio_envelope_packet_bytes'], [1500, 1500])

    def test_archive_framing_matches_actual_magic_identity_and_partial_batch_prefixes(self):
        import json
        from trajectory_codec.cli import ARCHIVE_MAGIC, U64

        shape = [257, 51, 3]
        identity = json.dumps(
            dict(version=1, shape=shape, dtype='<f8', batch_tracks=128), separators=(',', ':')
        ).encode()
        expected = len(ARCHIVE_MAGIC + U64.pack(len(identity)) + identity + U64.pack(0) * 3)
        self.assertEqual(archive_framing_bytes(shape, '<f8'), expected)

    def test_archive_estimate_adds_framing_to_point_and_envelope(self):
        row = dict(
            status='selected',
            sampled_tracks=2,
            sampled_dense_positions=10,
            sampled_visible_positions=8,
            method='delta',
            pilot_coordinates_bytes=100,
            selected_packet_bytes=20,
        )
        value = estimate_dataset(
            dict(coordinates_bytes=1000, direct_source_files=5, archive_framing_bytes=77), [row]
        )
        self.assertEqual(value['estimated_packet_bytes'], 200)
        self.assertEqual(value['estimated_archive_bytes'], 277)
        self.assertEqual(value['observed_ratio_envelope_archive_bytes'], [277, 277])


if __name__ == '__main__':
    unittest.main()
