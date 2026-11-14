import unittest

import numpy as np

from trajectory_codec.native import hybrid_common as common, stages


def field():
    rng = np.random.default_rng(3)
    clock = np.arange(24, dtype=np.float64)
    seed = rng.normal(size=(40, 3))
    x = seed[:, None] + 0.2 * np.sin(0.2 * clock)[None, :, None] * seed[:, None]
    valid = np.ones(x.shape[:2], bool)
    valid[:5, :3] = False
    x = x.astype(np.float32)
    x[~valid] = np.nan
    return x, clock, valid


def seed_only(x, valid):
    return np.broadcast_to(common.seeds(x, valid).astype(np.float64)[:, None], x.shape).copy()


class StagesTest(unittest.TestCase):
    def test_reread_returns_the_serialized_model(self):
        arrays = dict(a=np.arange(6, dtype='<i4').reshape(2, 3), b=np.float64([0.5]))
        again, details = stages.reread(arrays, dict(v=1, name='m'), 1 << 20)
        self.assertEqual(details, dict(v=1, name='m'))
        self.assertEqual(sorted(again), ['a', 'b'])
        for name in arrays:
            self.assertEqual(again[name].dtype, arrays[name].dtype)
            np.testing.assert_array_equal(again[name], arrays[name])

    def test_correct_then_restore_meets_the_tolerance(self):
        x, clock, valid = field()
        predictor = seed_only(x, valid)
        for key, summary in (('residual_blob', True), ('residual', False)):
            arrays, details = {}, dict(v=1)
            _, rd = stages.correct(
                x, predictor, clock, valid, 0.01, arrays, details,
                threads=1, budget=64 << 20, methods=('delta', 'greedy-mixed'),
                key=key, summary=summary,
            )  # fmt: skip
            self.assertEqual(sorted(arrays), [key])
            self.assertEqual(arrays[key].dtype, np.uint8)
            expected = dict(v=1)
            if summary:
                expected.update(
                    active_tracks=rd['active_tracks'],
                    zero_tracks=rd['zero_tracks'],
                    residual_mode=rd['mode'],
                )
            self.assertEqual(details, expected)
            restored, again = stages.restore(
                arrays, predictor, clock, valid, threads=1, budget=64 << 20, key=key
            )
            self.assertEqual(again, rd)
            self.assertTrue(stages.within(x, restored, valid, 0.01))
            self.assertTrue(np.isnan(restored[~valid]).all())
            self.assertFalse(stages.within(x, predictor, valid, 0.01))

    def test_within_rejects_nonfinite_and_ignores_hidden_samples(self):
        x, _, valid = field()
        exact = x.astype(np.float64)
        self.assertTrue(stages.within(x, exact, valid, 1e-9))
        broken = exact.copy()
        broken[10, 4, 1] = np.inf
        self.assertFalse(stages.within(x, broken, valid, 1.0))
        hidden = exact.copy()
        hidden[0, 0] = 1e6
        self.assertTrue(stages.within(x, hidden, valid, 1e-9))

    def test_restore_rejects_a_malformed_component(self):
        x, clock, valid = field()
        for bad in (np.zeros(4, np.float32), np.zeros((2, 2), np.uint8)):
            with self.assertRaisesRegex(ValueError, 'Malformed nested component'):
                stages.restore(dict(residual_blob=bad), seed_only(x, valid), clock, valid,
                               threads=1, budget=64 << 20)  # fmt: skip
        with self.assertRaisesRegex(ValueError, 'Malformed nested component'):
            stages.restore({}, seed_only(x, valid), clock, valid, threads=1, budget=64 << 20)

    def test_decode_tiles_visits_every_tile_in_stored_order(self):
        x, _, valid = field()
        order = np.random.default_rng(1).permutation(len(x)).astype(np.int32)
        blocks = [
            common.serialize_component(dict(ids=ids.astype('<i4')), dict(v=1, first=int(ids[0])))
            for ids in stages.tiles(order, 16)
        ]
        self.assertEqual([len(ids) for ids in stages.tiles(order, 16)], [16, 16, 8])
        arrays, details = common.pack_blocks(blocks, order, x.shape, 'test', block_size=16)
        seen = []

        def tile(a, d, ids, mask):
            np.testing.assert_array_equal(a['ids'], ids)
            np.testing.assert_array_equal(mask, valid[ids])
            self.assertEqual(d['first'], int(ids[0]))
            seen.append(len(ids))
            return np.where(mask[..., None], x[ids].astype(np.float64), np.nan)

        result = stages.decode_tiles(arrays, details, valid, tile, 64 << 20)
        self.assertEqual(seen, [16, 16, 8])
        np.testing.assert_array_equal(result, x.astype(np.float64))


if __name__ == '__main__':
    unittest.main()
