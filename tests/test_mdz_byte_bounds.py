"""Exact mandatory-byte pruning; transparent streams are not rate evidence.

These tests launch no author executable. All lower bounds are independently
derived from serialized packet contents, without estimating header sizes or
assuming that a raw mock stream represents real MDZ compression.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_codec.author import reference_mdz as mdz
from trajectory_codec.author import reference_mdz_models as model
from trajectory_codec.author import reference_mdz_ordered as ordered
from trajectory_codec.author import reference_mdz_ordered_models as joint
from tests.test_mdz_models import fixture
from tests.test_mdz_reference import TransparentAuthor
from trajectory_codec import container
from trajectory_codec.native import ordering
from trajectory_common.reference_encoding import DominatedPayload, EncodingWork


class BoundAuthor(TransparentAuthor):
    """The existing transparent transport, with either original/residual bound."""

    def __call__(self, command, directory, budget, file_limit):
        budget.remaining()
        return super().__call__(command, directory, budget, file_limit)

    def assert_encode(self, args, directory):
        epsilon = float(args[6])
        accepted = (
            math.nextafter(0.005 / math.sqrt(3), 0),
            math.nextafter(0.005 * model.RESIDUAL_FRACTION / math.sqrt(3), 0),
        )
        if epsilon not in accepted:
            raise AssertionError("Original/residual error bounds must remain unchanged")
        # Reuse all dimension/profile/transport checks in the reference fixture.
        checked = list(args)
        checked[6] = format(accepted[0], '.17g')
        return super().assert_encode(checked, directory)


class ExactByteBoundContracts(unittest.TestCase):
    CASES = (
        (mdz, 'adp-full', 0),
        (model, 'translation', 1),
        (ordered, 'morton', 1),
        (joint, 'morton-lattice', 2),
    )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='exact byte bounds ')
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'transparent author only'
        self.binary.write_bytes(b'not an executable codec')
        self.binary.chmod(0o755)
        self.X, self.clock, self.faces = fixture()
        self.permutation = np.array([8, 1, 10, 3, 6, 5, 0, 7, 4, 9, 2, 11], np.int32)

    def build(self, module, profile, *, engine=None, **options):
        engine = engine or BoundAuthor()
        with patch.object(mdz, '_run', side_effect=engine), patch.object(
            ordering, 'order', return_value=(self.permutation, {'mode': 'morton'})
        ):
            return module._encode_payload(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                profile=profile,
                **options,
            )

    def parts(self, blob):
        """Read actual mandatory bytes; omitted wrapper headers only weaken LB."""
        arrays, _ = container.unpack(blob)
        prefix = 0
        if 'permutation' in arrays:
            prefix += arrays['permutation'].nbytes
            arrays, _ = container.unpack(arrays['inner'].tobytes())
        if 'model' in arrays:
            prefix += arrays['model'].nbytes
            arrays, _ = container.unpack(arrays['residual'].tobytes())
        fixed = arrays['topology'].nbytes + arrays['times'].nbytes
        streams = [arrays[f'stream{axis}'].nbytes for axis in range(3)]
        return prefix, fixed, streams

    def test_helper_uses_integer_bounds_including_ties_and_counts_only_stops(self):
        work = EncodingWork((0, 0, 0), 0, 256 << 20)
        work.check_bound(0, 1, 'empty prefix')
        work.check_bound(7, 8, 'strictly smaller')
        work.check_bound(100, None, 'unbounded')
        self.assertEqual(work.snapshot()['byte_bound_stops'], 0)
        for lower, limit in ((7, 7), (9, 8)):
            with self.subTest(lower=lower, limit=limit), self.assertRaises(
                DominatedPayload
            ) as caught:
                work.check_bound(lower, limit, 'completed immutable bytes')
            value = caught.exception
            self.assertEqual(
                (value.lower_bound, value.byte_limit, value.stage),
                (lower, limit, 'completed immutable bytes'),
            )
        self.assertEqual(work.snapshot()['byte_bound_stops'], 2)
        translated = value.prepend(13, 'outer wrapper')
        self.assertIsNot(translated, value)
        self.assertEqual((translated.lower_bound, translated.byte_limit), (22, 21))
        self.assertEqual(translated.stage, 'outer wrapper / completed immutable bytes')
        self.assertEqual(work.snapshot()['byte_bound_stops'], 2)

    def test_helper_rejects_noninteger_floors_ceilings_and_empty_stages(self):
        work = EncodingWork((0, 0, 0), 0, 256 << 20)
        for lower in (-1, True, 1.0, None, '1', np.int64(1)):
            with self.subTest(lower=lower), self.assertRaises(ValueError):
                work.check_bound(lower, None, 'invalid floor')
        for limit in (0, -1, True, 1.0, '1', np.int64(1)):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                work.check_bound(0, limit, 'invalid ceiling')
        for stage in ('', None, 7):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                work.check_bound(0, None, stage)
        self.assertEqual(work.snapshot()['byte_bound_stops'], 0)

    def test_exact_known_floors_stop_before_the_next_axis_in_every_wrapper(self):
        for module, profile, depth in self.CASES:
            baseline, _ = self.build(module, profile)
            prefix, fixed, streams = self.parts(baseline)
            self.assertLess(prefix + fixed + sum(streams), len(baseline))
            for completed in range(4):
                with self.subTest(module=module.__name__, completed=completed):
                    limit = prefix + fixed + sum(streams[:completed])
                    context = EncodingWork((0, 0, 0), 0, 256 << 20)
                    author = BoundAuthor()
                    with self.assertRaises(DominatedPayload) as caught:
                        self.build(
                            module, profile, engine=author, _context=context, _max_bytes=limit
                        )
                    bound = caught.exception
                    # Nested wrappers translate the stop back to the complete
                    # candidate's byte domain, not the residual's local ceiling.
                    self.assertEqual((bound.lower_bound, bound.byte_limit), (limit, limit))
                    self.assertGreaterEqual(bound.stage.count(' / '), depth)
                    self.assertEqual(len(author.calls), completed)
                    self.assertTrue(all(call[1] == 'encode' for call in author.calls))
                    counters = context.snapshot()
                    self.assertEqual(counters['byte_bound_stops'], 1)
                    self.assertEqual(counters['author_encode_streams'], completed)
                    self.assertEqual(counters['source_position_audits'], 0)
                    self.assertEqual(counters['normal_diagnostic_audits'], 0)

    def test_floor_above_ceiling_is_reported_without_faking_exact_size(self):
        blob, _ = self.build(mdz, 'adp-full')
        _, fixed, streams = self.parts(blob)
        author = BoundAuthor()
        with self.assertRaises(DominatedPayload) as caught:
            self.build(mdz, 'adp-full', engine=author, _max_bytes=fixed + 1)
        self.assertEqual(caught.exception.byte_limit, fixed + 1)
        self.assertEqual(caught.exception.lower_bound, fixed + streams[0])
        self.assertEqual(len(author.calls), 1)

    def test_wrapper_prefix_alone_stops_before_residual_or_predictor_work(self):
        shared, _ = self.build(model, 'translation')
        shared_arrays, _ = container.unpack(shared)
        combined, _ = self.build(joint, 'morton-lattice')
        outer, _ = container.unpack(combined)
        inner, _ = container.unpack(outer['inner'].tobytes())
        permutation_bytes = self.permutation.nbytes
        cases = (
            (model, 'translation', shared_arrays['model'].nbytes, model, '_decode_model'),
            (ordered, 'morton', permutation_bytes, mdz, '_encode_payload'),
            (joint, 'morton-lattice', permutation_bytes, model, '_encode_payload'),
            (
                joint,
                'morton-lattice',
                permutation_bytes + inner['model'].nbytes,
                model,
                '_decode_model',
            ),
        )
        for module, profile, limit, nested, operation in cases:
            context = EncodingWork((0, 0, 0), 0, 256 << 20)
            author = BoundAuthor()
            with self.subTest(module=module.__name__, limit=limit), patch.object(
                nested, operation, side_effect=AssertionError('prefix already dominates')
            ):
                with self.assertRaises(DominatedPayload) as caught:
                    self.build(module, profile, engine=author, _max_bytes=limit, _context=context)
            self.assertEqual(
                (caught.exception.lower_bound, caught.exception.byte_limit), (limit, limit)
            )
            self.assertEqual(author.calls, [])
            self.assertEqual(context.snapshot()['byte_bound_stops'], 1)

    def test_valid_loose_bound_and_explicit_none_preserve_every_packet(self):
        original = (self.X.copy(), self.clock.copy(), self.faces.copy())
        for module, profile, _ in self.CASES:
            with self.subTest(module=module.__name__):
                baseline, before = self.build(module, profile)
                explicit, _ = self.build(module, profile, _max_bytes=None)
                author = BoundAuthor()
                context = EncodingWork((0, 0, 0), 0, 256 << 20)
                bounded, after = self.build(
                    module, profile, engine=author, _max_bytes=len(baseline) + 1, _context=context
                )
                self.assertEqual(baseline, explicit)
                self.assertEqual(baseline, bounded)
                self.assertEqual(before['complete_bytes'], after['complete_bytes'])
                self.assertFalse(after['audit_passed'])
                self.assertEqual(after['audit_status'], 'unverified-payload')
                self.assertEqual(context.snapshot()['byte_bound_stops'], 0)
                self.assertEqual(len(author.calls), 3)
        for actual, expected in zip((self.X, self.clock, self.faces), original):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_private_ceilings_reject_before_fitting_ordering_or_author(self):
        for module, profile, _ in self.CASES:
            for limit in (0, -1, True, 1.0, '100', np.int64(100)):
                with self.subTest(module=module.__name__, limit=limit), patch.object(
                    model, '_fit_model', side_effect=AssertionError('must reject before fit')
                ), patch.object(
                    ordering, 'order', side_effect=AssertionError('must reject before order')
                ), patch.object(
                    mdz, '_run', side_effect=AssertionError('must reject before author')
                ):
                    with self.assertRaises(ValueError):
                        module._encode_payload(
                            self.X,
                            self.clock,
                            self.faces,
                            0.005,
                            binary=self.binary,
                            profile=profile,
                            _max_bytes=limit,
                        )

    def test_dominance_and_author_failures_clean_all_owned_temporaries(self):
        real_temporary = tempfile.TemporaryDirectory
        paths = []

        def tracked(*args, **options):
            options['dir'] = self.temp.name
            result = real_temporary(*args, **options)
            paths.append(Path(result.name))
            return result

        for module, profile, _ in self.CASES:
            baseline, _ = self.build(module, profile)
            prefix, fixed, streams = self.parts(baseline)
            with self.subTest(module=module.__name__), patch.object(
                mdz.tempfile, 'TemporaryDirectory', side_effect=tracked
            ):
                with self.assertRaises(DominatedPayload):
                    self.build(module, profile, _max_bytes=prefix + fixed + streams[0])
            self.assertTrue(paths)
            self.assertTrue(all(not path.exists() for path in paths))
        for error in (RuntimeError('author rejected'), TimeoutError('original deadline')):

            def rejected(command, directory, budget, file_limit):
                Path(command[3]).write_bytes(b'partial unusable bytes')
                raise error

            with self.subTest(error=type(error).__name__), patch.object(
                mdz.tempfile, 'TemporaryDirectory', side_effect=tracked
            ):
                with self.assertRaises(type(error)) as caught:
                    self.build(mdz, 'adp-full', engine=rejected, _max_bytes=1 << 20)
            self.assertNotIsInstance(caught.exception, DominatedPayload)
            self.assertTrue(all(not path.exists() for path in paths))
        self.assertEqual(set(Path(self.temp.name).iterdir()), {self.binary})


if __name__ == '__main__':
    unittest.main()
