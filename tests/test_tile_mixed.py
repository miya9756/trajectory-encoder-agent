import unittest

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import (
    affine_field,
    hybrid_common as common,
    rigid_groups,
    tile_mixed,
)

BUDGET = 256 << 20


def field(tracks=96):
    rng = np.random.default_rng(11)
    clock = np.arange(20, dtype=np.float64)
    seed = rng.normal(size=(tracks, 3))
    x = seed[:, None] * (1 + 0.05 * np.sin(0.3 * clock))[None, :, None]
    x += 0.02 * np.cos(0.2 * clock[None, :, None] + seed[:, None])
    valid = np.ones(x.shape[:2], bool)
    valid[:9, :4] = False
    x = x.astype(np.float32)
    return x, clock, valid


def worst(x, restored, valid):
    d = restored[valid].astype(np.float64) - x[valid].astype(np.float64)
    return float(np.hypot.reduce(d, axis=1).max())


class TileMixedTest(unittest.TestCase):
    def test_packet_round_trip_keeps_the_tolerance_and_hidden_samples(self):
        x, clock, valid = field()
        blob = api.encode(x, clock, valid, 0.01, method='tile-mixed', block_size=32)
        record = api.decode(blob)
        self.assertEqual(record.positions.dtype, x.dtype)
        self.assertLessEqual(worst(x, record.positions, valid), 0.01)
        self.assertTrue(np.isnan(record.positions[~valid]).all())
        details = container.packet_info(blob)['metadata']['details']
        self.assertEqual(details['families'], list(tile_mixed.FAMILIES))
        self.assertEqual(sum(details['stats']['selected'].values()), 3)
        self.assertEqual(details['stats']['failed'], {})

    def test_never_larger_than_a_family_alone_in_the_same_container(self):
        x, clock, valid = field()
        every = common.score(*tile_mixed.encode(x, clock, valid, 0.01, block_size=32))
        for name in tile_mixed.FAMILIES:
            alone, details = tile_mixed.encode(
                x, clock, valid, 0.01, block_size=32, families=(name,)
            )
            self.assertEqual(details['families'], [name])
            self.assertEqual(details['stats']['selected'], {name: 3})
            # The full list holds one more name per extra family in its header.
            self.assertLessEqual(every, common.score(alone, details) + 96)
            restored = tile_mixed.decode(alone, details, clock, valid)
            self.assertLessEqual(worst(x, restored.astype(x.dtype), valid), 0.01)

    def test_tiles_of_different_families_decode_through_their_own_backend(self):
        x, clock, valid = field(64)
        order = common.spatial_order(x, valid)
        affine = affine_field.encode(x, clock, valid, 0.01, block_size=32)
        rigid = rigid_groups.encode(x, clock, valid, 0.01, block_size=32, order=order)
        blocks = []
        for index, (arrays, details) in enumerate((affine, rigid)):
            stored, tiles = common.unpack_blocks(arrays, details, BUDGET)
            np.testing.assert_array_equal(stored, order)
            blocks.append(bytes(tiles[index]))
        arrays, details = common.pack_blocks(blocks, order, x.shape, 'tile-mixed', block_size=32)
        arrays['family'] = np.asarray([0, 1], np.uint8)
        details['families'] = ['affine-field', 'rigid-groups']
        restored = tile_mixed.decode(arrays, details, clock, valid)
        self.assertLessEqual(worst(x, restored.astype(x.dtype), valid), 0.01)
        # A tile handed to the wrong backend is rejected, not misread.
        swapped = dict(arrays, family=np.asarray([1, 0], np.uint8))
        with self.assertRaises(ValueError):
            tile_mixed.decode(swapped, details, clock, valid)

    def test_forged_family_records_are_rejected(self):
        x, clock, valid = field()
        arrays, details = tile_mixed.encode(x, clock, valid, 0.01, block_size=32)
        cases = (
            (dict(arrays, family=np.asarray([0, 0, 9], np.uint8)), details),
            (dict(arrays, family=arrays['family'][:2]), details),
            (dict(arrays, family=arrays['family'].astype(np.int64)), details),
            (arrays, dict(details, families=['affine-field', 'os.system'])),
            (arrays, dict(details, families=['affine-field', 'affine-field'])),
            (arrays, dict(details, families=[])),
            (arrays, dict(details, method='affine-field')),
        )
        for forged_arrays, forged_details in cases:
            with self.assertRaises(ValueError):
                tile_mixed.decode(forged_arrays, forged_details, clock, valid)

    def test_options_are_checked(self):
        x, clock, valid = field()
        with self.assertRaises(TypeError):
            tile_mixed.encode(x, clock, valid, 0.01, surprise=1)
        for families in ((), ('affine-field', 'affine-field'), ('mdz',)):
            with self.assertRaises(ValueError):
                tile_mixed.encode(x, clock, valid, 0.01, families=families)
        with self.assertRaises(ValueError):
            tile_mixed.encode(x, clock, valid, 0.0)
        with self.assertRaises(ValueError):
            tile_mixed.encode(x, clock, valid, 0.01, block_size=512)

    def test_encoding_is_deterministic(self):
        x, clock, valid = field()
        first = api.encode(x, clock, valid, 0.01, method='tile-mixed', block_size=32)
        self.assertEqual(
            first, api.encode(x, clock, valid, 0.01, method='tile-mixed', block_size=32)
        )


if __name__ == '__main__':
    unittest.main()
