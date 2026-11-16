"""Spatial tiling of a point field larger than one bounded selection."""

import unittest
from unittest import mock

import numpy as np

from trajectory_agent import observed, tiled_field


def field(n=300, frames=12, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.uniform(-1, 1, (n, 1, 3))
    t = np.linspace(0, 1, frames)[None, :, None]
    x = (start + 0.3 * np.sin(3 * t + start) + 0.001 * rng.standard_normal((n, frames, 3))).astype(
        np.float32
    )
    valid = np.ones((n, frames), bool)
    valid[::7, :3] = False
    valid[5] = False
    x[~valid] = np.nan
    return x, valid


class TiledFieldTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            observed, 'source_fingerprints', return_value={'test': 'stable'}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.x, self.valid = field()
        self.times = np.linspace(2.0, 3.0, 12)
        self.ids = (np.arange(300, dtype=np.uint64) * 3 + 2**40)[::-1].copy()
        self.labels = (np.arange(300) % 5).astype(np.int16)
        self.options = dict(
            track_ids=self.ids,
            organ_labels=self.labels,
            tile_tracks=64,
            candidates=['native-delta', 'native-temporal'],
            max_work_bytes=512 << 20,
            tile_work_bytes=128 << 20,
        )

    def encode(self, **changes):
        return tiled_field.select_tiled_field(
            self.x, self.times, self.valid, 0.01, **dict(self.options, **changes)
        )

    def test_tiles_partition_rows_and_are_spatially_compact(self):
        tiles = tiled_field.plan_tiles(self.x, self.valid, 64)
        self.assertEqual(len(tiles), 5)
        self.assertEqual(sorted(np.concatenate(tiles).tolist()), list(range(300)))
        self.assertTrue(all(np.all(np.diff(rows) > 0) for rows in tiles))
        first = np.where(self.valid[:, :1, None], self.x[:, :1], self.x[:, 3:4])[:, 0]
        seen = self.valid.any(axis=1)
        spread = np.mean([np.ptp(first[r[seen[r]]], axis=0).mean() for r in tiles])
        self.assertLess(spread, 0.8 * np.ptp(first[seen], axis=0).mean())
        # The never-observed row has no position and goes to the last tile.
        self.assertIn(5, tiles[-1])

    def test_given_order_cuts_contiguous_rows_and_round_trips(self):
        tiles = tiled_field.plan_tiles(self.x, self.valid, 64, 'given')
        self.assertEqual(np.concatenate(tiles).tolist(), list(range(300)))
        blob, plan = self.encode(order='given')
        self.assertEqual(plan['order'], tiled_field.ORDERS['given'])
        record = tiled_field.decode_tiled_field(blob, max_work_bytes=512 << 20)
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
        np.testing.assert_array_equal(record.valid, self.valid)
        with self.assertRaises(ValueError):
            tiled_field.plan_tiles(self.x, self.valid, 64, 'random')

    def test_roundtrip_keeps_identity_and_counts_every_byte(self):
        blob, plan = self.encode()
        self.assertEqual(plan['status'], 'selected')
        self.assertEqual(len(plan['tiles']), 5)
        self.assertEqual(
            plan['complete_bytes'],
            plan['tile_archive_bytes'] + plan['row_placement_bytes'] + plan['framing_bytes'],
        )
        self.assertEqual(len(blob), plan['complete_bytes'])
        self.assertGreater(plan['row_placement_bytes'], 0)
        self.assertLessEqual(plan['independent_audit']['max_error'], 0.01)
        self.assertEqual(plan['independent_audit']['visible_samples'], int(self.valid.sum()))
        record = tiled_field.decode_tiled_field(blob, tile_work_bytes=128 << 20)
        self.assertEqual(record.positions.dtype, np.float32)
        np.testing.assert_array_equal(record.valid, self.valid)
        np.testing.assert_array_equal(record.track_ids, self.ids)
        self.assertEqual(record.track_ids.dtype, self.ids.dtype)
        np.testing.assert_array_equal(record.labels, self.labels)
        self.assertEqual(record.times.tobytes(), self.times.tobytes())
        self.assertTrue(np.isnan(record.positions[~self.valid]).all())
        error = np.linalg.norm(
            record.positions[self.valid].astype(np.float64) - self.x[self.valid], axis=1
        )
        self.assertLessEqual(error.max(), 0.01)

    def test_each_tile_keeps_its_own_winner(self):
        _, plan = self.encode()
        for row in plan['tiles']:
            sizes = {k: v for k, v in row['candidates'].items() if isinstance(v, int)}
            self.assertEqual(row['complete_bytes'], min(sizes.values()))
        self.assertEqual(sum(plan['winners'].values()), 5)

    def test_defaults_infer_visibility_clock_and_row_identities(self):
        blob, _ = tiled_field.select_tiled_field(
            self.x,
            epsilon=0.01,
            tile_tracks=128,
            candidates=['native-delta'],
            tile_work_bytes=128 << 20,
        )
        record = tiled_field.decode_tiled_field(blob, tile_work_bytes=128 << 20)
        np.testing.assert_array_equal(record.track_ids, np.arange(300, dtype=np.uint32))
        np.testing.assert_array_equal(record.valid, self.valid)
        self.assertIsNone(record.labels)

    def test_default_identities_are_stored_once_with_compact_storage(self):
        options = dict(
            epsilon=0.01, tile_tracks=64, candidates=['basis16+sparse'], tile_work_bytes=128 << 20
        )
        x = np.nan_to_num(self.x)
        full = np.ones(x.shape[:2], bool)
        kept, before = tiled_field.select_tiled_field(
            x, valid=full, identity_storage='legacy', **options
        )
        # Compact storage is the default.
        blob, plan = tiled_field.select_tiled_field(x, valid=full, **options)
        self.assertEqual(plan['identities'], 'stored once, as the row placement')
        self.assertEqual(before['identities'], 'stored in every tile')
        self.assertLessEqual(plan['row_placement_bytes'], before['row_placement_bytes'])
        self.assertLess(plan['tile_archive_bytes'], before['tile_archive_bytes'])
        for archive in (kept, blob):
            record = tiled_field.decode_tiled_field(archive, tile_work_bytes=128 << 20)
            np.testing.assert_array_equal(record.track_ids, np.arange(300, dtype=np.uint32))
            self.assertEqual(record.track_ids.dtype, np.dtype('<u4'))
        for rows, tile in tiled_field.iter_tiles(blob, tile_work_bytes=128 << 20):
            np.testing.assert_array_equal(tile.track_ids, rows)
        # Identities the caller supplies stay in the tiles, compactly.
        _, own = tiled_field.select_tiled_field(
            x, valid=full, track_ids=self.ids, identity_storage='compact', **options
        )
        self.assertEqual(own['identities'], 'stored in every tile')
        # The marker is part of the checked identity of the archive.
        from trajectory_codec import container

        arrays, stored = container.unpack(blob, max_bytes=len(blob))
        for identities in ('rows', None):
            meta = dict(stored, identities=identities)
            changed = container.pack(arrays, meta, compression='none')
            with self.assertRaises(ValueError):
                tiled_field.decode_tiled_field(changed, tile_work_bytes=128 << 20)
        meta = {k: v for k, v in stored.items() if k != 'identities'}
        plain = tiled_field.decode_tiled_field(
            container.pack(arrays, meta, compression='none'), tile_work_bytes=128 << 20
        )
        self.assertFalse(np.array_equal(plain.track_ids, np.arange(300)))

    def test_the_row_placement_reads_either_way(self):
        from trajectory_codec import container

        rng = np.random.default_rng(4)
        # Rows of three tiles interleaved at random: no run for either packet to use.
        owner = rng.integers(0, 3, size=2000)
        tiles = [np.flatnonzero(owner.reshape(-1) == index) for index in range(3)]
        counts = [len(rows) for rows in tiles]
        first = tiled_field._rows_packet(tiles)
        compact = tiled_field._rows_packet(tiles, compact=True)
        self.assertLess(len(compact), len(first))
        for packet in (first, compact):
            rows = tiled_field._tile_rows(packet, [2000, 5, 3], counts)
            for a, b in zip(rows, tiles, strict=True):
                np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            tiled_field._tile_rows(compact, [2000, 5, 3], counts[::-1])
        with self.assertRaises(ValueError):
            tiled_field._tile_rows(compact, [2000, 5, 3], counts[:2])
        arrays, meta = container.unpack(compact, max_bytes=1 << 20)
        with self.assertRaises(ValueError):
            tiled_field._tile_rows(
                container.pack(arrays, dict(meta, coding='other'), compression='zstd'),
                [2000, 5, 3],
                counts,
            )

    def test_a_failed_tile_fails_the_field_and_keeps_the_plan(self):
        real = observed.select_field_encoder
        calls = []

        def second_fails(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise observed.FieldSelectionFailure('no winner', dict(candidates=[]))
            return real(*args, **kwargs)

        with mock.patch.object(observed, 'select_field_encoder', second_fails):
            with self.assertRaises(observed.FieldSelectionFailure) as caught:
                self.encode()
        plan = caught.exception.plan
        self.assertEqual(plan['status'], 'failed')
        self.assertEqual([r['status'] for r in plan['tiles']], ['selected', 'failed'])
        self.assertNotIn('complete_bytes', plan)

    def test_limits_are_not_raised(self):
        with self.assertRaises(ValueError):
            self.encode(tile_tracks=8193)
        with self.assertRaises(ValueError):
            self.encode(tile_work_bytes=(256 << 20) + 1)
        with self.assertRaises(observed.FieldSelectionFailure) as caught:
            self.encode(max_work_bytes=128 << 20)
        self.assertEqual(caught.exception.plan['error_type'], 'MemoryError')
        self.assertEqual(tiled_field.tile_tracks_for(150), 3495)
        self.assertEqual(tiled_field.tile_tracks_for(4096), 128)

    def test_changed_archives_are_rejected(self):
        blob, _ = self.encode()
        with self.assertRaises(ValueError):
            tiled_field.decode_tiled_field(blob[:-1], tile_work_bytes=128 << 20)
        with self.assertRaises(MemoryError):
            tiled_field.decode_tiled_field(
                blob, max_work_bytes=130 << 20, tile_work_bytes=128 << 20
            )
        from trajectory_codec import container

        arrays, header = container.unpack(blob)
        meta = dict(header['metadata'] if 'metadata' in header else header)
        arrays = dict(arrays)
        missing = {k: v for k, v in arrays.items() if k != 'tile0004'}
        with self.assertRaises(ValueError):
            tiled_field.decode_tiled_field(
                container.pack(missing, meta, compression='none'), tile_work_bytes=128 << 20
            )
        # Two tiles claiming the same rows are not a partition of the field.
        tiles = tiled_field.plan_tiles(self.x, self.valid, 64)
        arrays['rows'] = np.frombuffer(tiled_field._rows_packet([tiles[1]] + tiles[1:]), np.uint8)
        with self.assertRaises(ValueError):
            tiled_field.decode_tiled_field(
                container.pack(arrays, meta, compression='none'), tile_work_bytes=128 << 20
            )


if __name__ == '__main__':
    unittest.main()
