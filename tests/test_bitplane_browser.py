"""Native bit planes export to unchanged BTRJ and real JS spline playback."""

import base64
import hashlib
from pathlib import Path
import unittest

import numpy as np

from tests import test_browser_codec as fixtures
from trajectory_agent import browser_codec
from trajectory_codec import api, container


@unittest.skipUnless(
    Path(fixtures.NODE).is_file(), 'Node is required for browser cross-runtime checks'
)
class BitplaneBrowserContracts(unittest.TestCase):
    def check_playback(self, packet, source_valid, clock):
        decoded = api.decode(packet, threads=1, max_work_bytes=64 << 20)
        tracks, _, dimensions = decoded.positions.shape
        ids = np.arange(tracks, dtype=np.int64) + 4093
        organs = np.arange(tracks, dtype=np.int32) % 4
        bundle = browser_codec.pack_browser_archive(
            [packet], original_ids=ids, organ_ids=organs, max_work_bytes=64 << 20
        )
        info = browser_codec.browser_bundle_info(bundle)
        self.assertEqual(info['native_packet_sha256'], [hashlib.sha256(packet).hexdigest()])
        self.assertEqual(info['native_packet_bytes'], len(packet))
        self.assertEqual(info['packets'][0]['mode'], 'polynomial-runs')
        # The bridge sends sparse canonical controls, never a dense spline bake.
        self.assertFalse(any(a['name'].endswith('/values') for a in info['arrays']))
        queries = [float(clock[0] - 0.01), *map(float, clock), float(clock[-1] + 0.01)]
        for left, right in zip(clock[:-1], clock[1:]):
            queries.extend(float(left + (right - left) * u) for u in (0.17, 0.5, 0.83))
        got = fixtures.js_decode(bundle, queries)
        self.assertNotIn('error', got, got)
        self.assertTrue(got['reused'])
        self.assertEqual(got['interpolation']['kind'], 'stored-spline')
        np.testing.assert_array_equal(got['times'], clock)
        np.testing.assert_array_equal(got['ids'], ids)
        np.testing.assert_array_equal(got['organs'], organs)
        np.testing.assert_array_equal(
            np.array(got['valid'], bool).reshape(source_valid.shape), source_valid
        )
        dense = np.frombuffer(base64.b64decode(got['positions']), dtype='<f4').reshape(
            decoded.positions.shape
        )
        expected_dense = decoded.positions.astype(np.float32)
        np.testing.assert_array_equal(dense[source_valid], expected_dense[source_valid])
        self.assertTrue(np.isnan(dense[~source_valid]).all())
        nonlinear = False
        for time, sample in zip(queries, got['samples']):
            # Different polynomial evaluation: Python de Casteljau versus JS
            # Bernstein basis, both from the actual stored native controls.
            expected, mask = fixtures.reference_sample(packet, time)
            actual = np.array(
                [np.nan if x is None else x for x in sample['positions']], np.float32
            ).reshape(tracks, dimensions)
            active = mask.astype(bool)
            np.testing.assert_array_equal(sample['valid'], mask)
            np.testing.assert_allclose(actual[active], expected[active], rtol=2e-7, atol=2e-6)
            self.assertTrue(np.isnan(actual[~active]).all())
            exact = np.flatnonzero(clock == time)
            if exact.size:
                k = int(exact[0])
                np.testing.assert_array_equal(
                    actual[source_valid[:, k]], expected_dense[source_valid[:, k], k]
                )
            elif clock[0] < time < clock[-1] and np.any(active):
                lower = int(np.searchsorted(clock, time)) - 1
                u = (time - clock[lower]) / (clock[lower + 1] - clock[lower])
                linear = (1 - u) * expected_dense[:, lower] + u * expected_dense[:, lower + 1]
                nonlinear |= bool(np.any(np.abs(actual[active] - linear[active]) > 1e-4))
        return nonlinear

    def test_explicit_and_automatic_bitplanes_export_both_source_dtypes_with_gaps(self):
        for dtype in (np.float32, np.float64):
            x, clock, valid = fixtures.fixture(dtype)
            for method in ('greedy-mixed', 'grouped-sparse'):
                options = (
                    {'ordering_mode': 'plas', 'plas_passes': 1}
                    if method == 'grouped-sparse'
                    else {}
                )
                ordinary = api.encode(
                    x,
                    clock,
                    valid,
                    0.015,
                    method,
                    storage_layout='absolute',
                    max_work_bytes=64 << 20,
                    threads=1,
                    **options,
                )
                expected_arrays, expected_details, _, _ = browser_codec._canonical_packet(
                    ordinary, 64 << 20
                )
                for name in ('zigzag-bitplanes', 'delta-zigzag-bitplanes', 'auto-bitplanes'):
                    with self.subTest(dtype=dtype, method=method, layout=name):
                        packet = api.encode(
                            x,
                            clock,
                            valid,
                            0.015,
                            method,
                            storage_layout=name,
                            max_work_bytes=64 << 20,
                            threads=1,
                            **options,
                        )
                        _, native_meta = container.unpack(packet)
                        if name != 'auto-bitplanes':
                            self.assertEqual(native_meta['details']['storage_layout']['v'], 2)
                            self.assertEqual(native_meta['details']['storage_layout']['name'], name)
                        # This independently binds the browser's canonical integer
                        # records to the old absolute witness before JS playback.
                        actual_arrays, actual_details, _, _ = browser_codec._canonical_packet(
                            packet, 64 << 20
                        )
                        self.assertEqual(actual_details, expected_details)
                        self.assertEqual(set(actual_arrays), set(expected_arrays))
                        for key in expected_arrays:
                            self.assertEqual(
                                actual_arrays[key].dtype, expected_arrays[key].dtype, key
                            )
                            np.testing.assert_array_equal(
                                actual_arrays[key], expected_arrays[key], err_msg=key
                            )
                        if name == 'auto-bitplanes':
                            old = api.encode(
                                x,
                                clock,
                                valid,
                                0.015,
                                method,
                                storage_layout='auto',
                                max_work_bytes=64 << 20,
                                threads=1,
                                **options,
                            )
                            self.assertLessEqual(len(packet), len(old))
                        self.assertTrue(
                            self.check_playback(packet, valid, clock),
                            'Fractional samples must distinguish stored splines from frame-linear interpolation',
                        )


if __name__ == '__main__':
    unittest.main()
