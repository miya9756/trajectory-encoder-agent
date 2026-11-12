"""Experimental bit-plane layouts compete on complete packets through public APIs."""

import unittest
from unittest import mock
import numpy as np
from trajectory_codec import api, container
from trajectory_agent.selection import select_encoder


class BitplaneAPI(unittest.TestCase):
    def fixture(self, dtype):
        t = np.arange(41, dtype=np.float64) ** 1.1 / 40
        seed = np.arange(12 * 3, dtype=float).reshape(12, 1, 3) * 0.01
        x = (
            seed + np.sin(t[None, :, None] * np.array([7.0, 13.0, 23.0])[None, None, :]) * 0.03
        ).astype(dtype)
        valid = np.ones(x.shape[:2], bool)
        valid[0, 4:8] = False
        valid[1] = False
        valid[2] = False
        valid[2, 10] = True
        x[~valid] = np.nan
        return x, t, valid

    def test_extended_auto_retains_exact_original_witness_and_decoded_positions(self):
        for dtype in ('float32', 'float64'):
            x, t, v = self.fixture(dtype)
            for method in ('greedy-mixed', 'grouped-sparse'):
                with self.subTest(dtype=dtype, method=method):
                    old = api.encode(
                        x, t, v, 0.001, method, storage_layout='auto', max_work_bytes=64 << 20
                    )
                    new = api.encode(
                        x,
                        t,
                        v,
                        0.001,
                        method,
                        storage_layout='auto-bitplanes',
                        max_work_bytes=64 << 20,
                    )
                    self.assertLessEqual(len(new), len(old))
                    a = api.decode(old, max_work_bytes=64 << 20)
                    b = api.decode(new, max_work_bytes=64 << 20)
                    np.testing.assert_array_equal(a.positions, b.positions)
                    np.testing.assert_array_equal(b.valid, v)
                    np.testing.assert_array_equal(b.times, t)
                    for layout in ('zigzag-bitplanes', 'delta-zigzag-bitplanes'):
                        packet = api.encode(
                            x, t, v, 0.001, method, storage_layout=layout, max_work_bytes=64 << 20
                        )
                        restored = api.decode(packet, max_work_bytes=64 << 20)
                        np.testing.assert_array_equal(a.positions, restored.positions)
                        self.assertEqual(
                            container.packet_info(packet)['metadata']['details']['storage_layout'][
                                'name'
                            ],
                            layout,
                        )

    def test_streaming_cli_exposes_experimental_layouts(self):
        from trajectory_codec.cli import parser

        for layout in ('auto-bitplanes', 'zigzag-bitplanes', 'delta-zigzag-bitplanes'):
            a = parser().parse_args(
                [
                    'encode',
                    'source.npy',
                    '-o',
                    'result.trc',
                    '--epsilon',
                    '.01',
                    '--method',
                    'greedy-mixed',
                    '--storage-layout',
                    layout,
                ]
            )
            self.assertEqual(a.storage_layout, layout)

    def test_selector_cache_does_not_merge_old_and_extended_layout_searches(self):
        x, t, v = self.fixture('float32')
        module = api._backend('greedy-mixed')
        original = module.encode
        calls = []

        def measured(*a, **kw):
            calls.append(1)
            return original(*a, **kw)

        with mock.patch.object(module, 'encode', side_effect=measured):
            plan = select_encoder(
                x,
                t,
                v,
                0.001,
                pilot_tracks=12,
                tile_tracks=12,
                max_work_bytes=64 << 20,
                candidates=[
                    dict(label='old', method='greedy-mixed', options={'storage_layout': 'auto'}),
                    dict(
                        label='new',
                        method='greedy-mixed',
                        options={'storage_layout': 'auto-bitplanes'},
                    ),
                ],
            )
        self.assertEqual(len(calls), 2)
        rows = {r['label']: r for r in plan['candidates']}
        self.assertTrue(rows['new']['passed'])
        self.assertLessEqual(
            rows['new']['complete_packet_bytes'], rows['old']['complete_packet_bytes']
        )
        self.assertTrue(plan['search']['released'])
        self.assertEqual(plan['search']['cache_live_bytes_after_release'], 0)


if __name__ == '__main__':
    unittest.main()
