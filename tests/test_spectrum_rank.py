"""The rank of the linear base, computed from the spectrum and stored in the model."""

import copy
import math
import unittest
from unittest import mock

import numpy as np

from tests.test_sparse_archive import field, worst
from trajectory_agent.archive import decode_archive
from trajectory_codec import container, sparse_archive as sparse
from trajectory_codec.native import integer_basis, spectrum_rank

EPSILON = 0.004
FACTORS = sparse.COEFFICIENT_FACTORS


def low_rank(rank, n=300, frames=60, seed=3, noise=0.0):
    """A field that is exactly ``rank`` curves, and optionally noise on top."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, frames)
    curves = np.stack(
        [np.sin((k + 1) * 2.1 * t[:, None] + rng.uniform(0, 6, 3)) for k in range(rank)]
    )
    weights = rng.normal(size=(n, rank)) / (1 + np.arange(rank)) ** 0.5
    x = np.einsum('nk,ktc->ntc', weights, curves) + rng.normal(size=(1, frames, 3))
    return (x + noise * rng.normal(size=x.shape)).astype(np.float32)


def parts(x, epsilon):
    """What ``choose`` is given by the model fit, formed the same way."""
    n, t, _ = x.shape
    a = x.reshape(n, 3 * t).astype(np.float64)
    a -= a.mean(axis=0).astype('<f4')
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    top = min(spectrum_rank.MAX_RANK, n, 3 * t)
    projected = u[:, :top] * singular[:top]
    with np.errstate(divide='ignore'):
        wanted = np.ceil(np.log2(np.abs(projected).max(axis=0) / (0.5 * epsilon)))
    bits = np.clip(np.where(np.isfinite(wanted), wanted, 0), 0, 20).astype('u1')
    curves = np.rint(vt[:top] * (2.0 ** bits.astype(np.float64))[:, None]).astype('<i4')
    return a, projected, curves, bits


def every_estimate(a, projected, curves, bits, epsilon, step):
    """The estimate at every rank and step, with nothing skipped."""
    n, t = a.shape[0], a.shape[1] // 3
    decoded = curves / (2.0 ** bits.astype(np.float64))[:, None]
    grid = [r for r in spectrum_rank.GRID if r <= projected.shape[1]]
    best = None
    for factor in FACTORS:
        size = factor * epsilon
        weights = np.rint(projected / size)
        for rank in grid:
            model = sum(
                spectrum_rank._entropy_bits(c.astype(np.int64)) for c in weights[:, :rank].T
            ) + sum(
                spectrum_rank._entropy_bits(
                    np.diff(row.reshape(t, 3), axis=0, prepend=0).astype(np.int64)
                )
                for row in curves[:rank]
            )
            residual = (a - (weights[:, :rank] * size) @ decoded[:rank]).reshape(n, t, 3)
            outside = np.sqrt((residual * residual).sum(axis=2)) > epsilon
            total = (
                model
                + spectrum_rank._binary_bits(int(outside.sum()), n * t)
                + spectrum_rank._entropy_bits(np.rint(residual[outside] / step).astype(np.int64))
            )
            if best is None or total < best[0]:
                best = (total, rank)
    return best


class ComputedRank(unittest.TestCase):
    def test_the_grid_ends_where_integer_products_stay_exact(self):
        self.assertEqual(list(spectrum_rank.GRID), sorted(set(spectrum_rank.GRID)))
        self.assertEqual(spectrum_rank.MAX_RANK, spectrum_rank.GRID[-1])
        bound = spectrum_rank.MAX_RANK * integer_basis.MAX_WEIGHT * (1 << integer_basis.MAX_BITS)
        self.assertLessEqual(bound, 1 << 53)
        self.assertEqual(integer_basis._top((9000, 100, 3)), 300)
        self.assertEqual(integer_basis._top((5, 100, 3)), 5)

    def test_the_rank_follows_the_field_and_the_tolerance(self):
        step = sparse._step(EPSILON)
        chosen = {}
        for true in (4, 12, 32):
            x = low_rank(true)
            rank, record = spectrum_rank.choose(
                *parts(x, EPSILON), EPSILON, FACTORS, step, max_model_bytes=2 << 20
            )
            chosen[true] = rank
            # Curves beyond the true rank only cost model bits.
            self.assertLessEqual(rank, true)
            self.assertEqual(record['rank'], rank)
            self.assertLess(record['estimated_corrected_fraction'], 0.5)
        self.assertLess(chosen[4], chosen[12])
        self.assertLess(chosen[12], chosen[32])
        # A looser tolerance never asks for a higher rank on the same field.
        x = low_rank(32)
        ranks = [
            spectrum_rank.choose(
                *parts(x, e), e, FACTORS, sparse._step(e), max_model_bytes=2 << 20
            )[0]
            for e in (0.001, 0.1, 1.0, 10.0)
        ]
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertLess(ranks[-1], ranks[0])

    def test_stopping_early_changes_no_result(self):
        for seed, noise in ((1, 0.0), (2, 0.003), (5, 0.02)):
            x = low_rank(24, n=200, frames=40, seed=seed, noise=noise)
            given = parts(x, EPSILON)
            step = sparse._step(EPSILON)
            rank, record = spectrum_rank.choose(
                *given, EPSILON, FACTORS, step, max_model_bytes=2 << 20
            )
            total, expected = every_estimate(*given, EPSILON, step)
            self.assertEqual(rank, expected)
            self.assertAlmostEqual(record['estimated_bytes'] * 8, total, places=6)
            self.assertLess(record['estimates'], len(FACTORS) * record['ranks_offered'])

    def test_corrections_are_counted_as_the_plain_formulas_count_them(self):
        rng = np.random.default_rng(8)
        n, t = 2500, 7
        for scale, step in ((1.0, 0.004), (0.004, 0.004), (0.0005, 0.004), (30.0, 0.0001)):
            residual = rng.normal(size=(n, 3 * t)) * scale
            # Samples whose norm is the tolerance exactly, and its neighbours.
            residual[:3, :3] = [[EPSILON, 0, 0], [np.nextafter(EPSILON, 1), 0, 0], [0, -EPSILON, 0]]
            kept = residual.copy()
            block = residual.reshape(n, t, 3)
            outside = np.sqrt((block * block).sum(axis=2)) > EPSILON
            values = np.rint(block[outside] / step).astype(np.int64)
            expected = int(outside.sum()), spectrum_rank._entropy_bits(values)
            buffer = np.empty((n, t), bool)
            limit = spectrum_rank._square_limit(EPSILON)
            for bins in (spectrum_rank._BINS, 8):
                # A histogram too narrow for the field counts the values themselves.
                with self.subTest(scale=scale, bins=bins), mock.patch.object(
                    spectrum_rank, '_BINS', bins
                ):
                    self.assertEqual(
                        spectrum_rank._correction_bits(residual, t, limit, step, buffer), expected
                    )
                    np.testing.assert_array_equal(buffer, outside)
                    np.testing.assert_array_equal(residual, kept)
        self.assertEqual(
            spectrum_rank._correction_bits(
                np.zeros((5, 6)), 2, limit, 0.004, np.empty((5, 2), bool)
            ),
            (0, 0.0),
        )

    def test_the_squared_limit_decides_as_the_root_does(self):
        rng = np.random.default_rng(9)
        for epsilon in [EPSILON, 0.125, 2.0, 1e-200, 1e200, *rng.uniform(1e-6, 10, 200)]:
            limit = spectrum_rank._square_limit(float(epsilon))
            self.assertLessEqual(math.sqrt(limit), epsilon)
            self.assertGreater(math.sqrt(math.nextafter(limit, math.inf)), epsilon)

    def test_a_model_cap_removes_ranks_or_fails(self):
        x = low_rank(32)
        given = parts(x, EPSILON)
        step = sparse._step(EPSILON)
        free, record = spectrum_rank.choose(*given, EPSILON, FACTORS, step, max_model_bytes=2 << 20)
        cap = int(record['estimated_model_bytes'] / 2)
        capped, smaller = spectrum_rank.choose(*given, EPSILON, FACTORS, step, max_model_bytes=cap)
        self.assertLess(capped, free)
        self.assertLessEqual(smaller['estimated_model_bytes'], cap)
        with self.assertRaises(MemoryError):
            spectrum_rank.choose(*given, EPSILON, FACTORS, step, max_model_bytes=1)

    def test_the_model_stores_its_rank_and_the_decoder_checks_it(self):
        x = low_rank(12)
        step = sparse._step(EPSILON)
        record = {}
        models = integer_basis.fit_models(
            x, 'basis', EPSILON, FACTORS, correction_step=step, record=record
        )
        self.assertEqual(len(models), len(FACTORS))
        self.assertEqual(
            models,
            integer_basis.fit_models(x, 'basis', EPSILON, FACTORS, correction_step=step),
        )
        rank = record['rank']
        for model in models:
            arrays, size = integer_basis.decode_model(model, x.shape, 'basis', 64 << 20)
            self.assertEqual(arrays['curves'].shape, (rank, x.shape[1], 3))
            self.assertEqual(arrays['weights'].shape, (len(x), rank))
            self.assertEqual(container.packet_info(model)['metadata']['rank'], rank)
            self.assertTrue(np.isfinite(integer_basis.predict(arrays, size)).all())
        # The model is not a fixed profile, and a fixed profile is not this one.
        with self.assertRaises(ValueError):
            integer_basis.decode_model(models[0], x.shape, 'basis16', 64 << 20)
        fixed = integer_basis.fit_model(x, 'basis16', EPSILON)
        with self.assertRaises(ValueError):
            integer_basis.decode_model(fixed, x.shape, 'basis', 64 << 20)
        arrays, metadata = container.unpack(models[0])
        for bad in (0, -1, True, 1.0, '4', None, min(len(x), 3 * x.shape[1], 512) + 1, rank + 1):
            changed = copy.deepcopy(metadata)
            changed['rank'] = bad
            with self.subTest(rank=bad), self.assertRaises(ValueError):
                integer_basis.decode_model(
                    container.pack(arrays, changed, compression='zstd', level=19),
                    x.shape,
                    'basis',
                    64 << 20,
                )
        # The correction step belongs to the computed profile and to no other.
        with self.assertRaises(ValueError):
            integer_basis.fit_models(x, 'basis', EPSILON, FACTORS)
        with self.assertRaises(ValueError):
            integer_basis.fit_models(x, 'basis64', EPSILON, FACTORS, correction_step=step)
        for bad in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                integer_basis.fit_models(x, 'basis', EPSILON, FACTORS, correction_step=bad)

    def test_archives_round_trip_with_a_rank_for_every_group(self):
        x, times = field(noise=0.004)
        valid = np.ones(x.shape[:2], bool)
        valid[:30, :11] = False
        valid[40:55, 28:] = False
        valid[61] = False
        x[~valid] = np.nan
        ids = np.arange(len(x), dtype=np.uint32)[::-1].copy()
        for order in sparse.ORDERS:
            with self.subTest(order=order):
                blob, metrics = sparse.encode_candidate(
                    x, times, valid, EPSILON, order=order, base='basis', track_ids=ids
                )
                again = sparse.encode_candidate(
                    x, times, valid, EPSILON, order=order, base='basis', track_ids=ids
                )[0]
                self.assertEqual(blob, again)
                record = decode_archive(blob)
                self.assertLessEqual(worst(x, record.positions, valid), EPSILON)
                self.assertTrue(np.isnan(record.positions[~valid]).all())
                self.assertEqual(record.track_ids.tobytes(), ids.tobytes())
                info = container.packet_info(blob)['metadata']
                coded = [g for g in info['groups'] if g['storage'] == 'sparse']
                self.assertEqual(info['base'], 'basis')
                self.assertEqual(len(metrics['base_ranks']), len(coded))
                self.assertGreater(len(coded), 1)
                for rank, group in zip(metrics['base_ranks'], coded):
                    self.assertLessEqual(
                        rank, min(group['rows'], 3 * (group['stop'] - group['start']))
                    )
        # A mesh is one group, and its triangles come back as they were.
        x, times = field(seed=5)
        faces = np.array([[i, i + 1, i + 2] for i in range(len(x) - 2)], np.uint32)
        everywhere = np.ones(x.shape[:2], bool)
        blob, metrics = sparse.encode_candidate(
            x, times, everywhere, EPSILON, base='basis', triangles=faces
        )
        self.assertEqual(len(metrics['base_ranks']), 1)
        record = decode_archive(blob)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertLessEqual(worst(x, record.positions, everywhere), EPSILON)
        # Fixed profiles report no computed rank.
        self.assertEqual(
            sparse.encode_candidate(x, times, everywhere, EPSILON, base='basis16')[1]['base_ranks'],
            [],
        )


if __name__ == '__main__':
    unittest.main()
