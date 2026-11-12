"""Witness reuse, strict keys, resource accounting and visible nested failures."""

import unittest
from unittest import mock
import numpy as np
from trajectory_codec import api, search
from trajectory_agent import selection


def source(dtype=np.float32):
    t = np.array([0.0, 0.1, 0.25, 0.5, 0.7, 1.0], np.float64)
    x = np.stack([np.column_stack((t, t * t)) + i for i in range(4)]).astype(dtype)
    v = np.ones(x.shape[:2], bool)
    v[0, 2] = False
    x[~v] = np.nan
    return x, t, v


class SearchDedupContracts(unittest.TestCase):
    def test_direct_leaf_has_no_search_hash_and_matches_packet(self):
        x, t, v = source()
        with mock.patch.object(
            search, 'request_key', side_effect=AssertionError('unexpected hash')
        ):
            expected = api.encode(x, t, v, 0.01, method='delta')
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            actual = api.encode(x, t, v, 0.01, method='delta')
            again = api.encode(x, t, v, 0.01, method='delta')
            self.assertEqual(actual, expected)
            self.assertEqual(again, expected)
            self.assertEqual(session.report()['cache_hits'], 1)
            self.assertEqual(session.report()['nodes'][-1]['reused_from'], 1)
        self.assertFalse(session.cache)
        self.assertIsNone(search.current_session())

    def test_mutable_inputs_and_exact_resource_dtype_options_are_keys(self):
        x, t, v = source()
        original = api.baselines.encode
        with mock.patch.object(api.baselines, 'encode', wraps=original) as producer:
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                first = api.encode(x, t, v, 0.01, method='delta')
                api.encode(x, t, v, 0.01, method='delta')
                x[1, 0, 0] += 0.25
                second = api.encode(x, t, v, 0.01, method='delta')
                api.encode(x, t, v, 0.02, method='delta')
                api.encode(x, t, v, 0.01, method='delta', max_work_bytes=32 << 20)
                api.encode(x.astype(np.float64), t, v, 0.01, method='delta')
            self.assertNotEqual(first, second)
            self.assertEqual(producer.call_count, 5)

    def test_mutable_float_convertible_object_clock_bypasses_pointer_hashes(self):
        class Stamp:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value

        x, t, v = source()
        clock = np.array([Stamp(float(value)) for value in t], dtype=object)
        original = api.baselines.encode
        with mock.patch.object(api.baselines, 'encode', wraps=original) as producer:
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                first = api.encode(x, clock, v, 0.01, method='delta')
                self.assertEqual(first, api.encode(x, clock, v, 0.01, method='delta'))
                clock[1].value += 0.01
                changed = api.encode(x, clock, v, 0.01, method='delta')
                self.assertNotEqual(first, changed)
                np.testing.assert_array_equal(
                    api.decode(changed).times, np.array([float(value) for value in clock])
                )
                self.assertEqual(producer.call_count, 3)
                self.assertEqual(session.report()['cache_hits'], 0)
                self.assertFalse(session.cache)

    def test_wide_noncontiguous_dtype_bypasses_before_nditer(self):
        # 4096 buffered 1 MiB items would exceed the key scratch allowance.
        wide = np.empty((1, 8, 2), dtype='V1048576')[:, ::2]
        t = np.arange(4, dtype=np.float64)
        v = np.ones((1, 4), bool)
        self.assertFalse(wide.flags.c_contiguous)
        with mock.patch.object(
            np, 'nditer', side_effect=AssertionError('wide buffer before dtype validation')
        ):
            self.assertIsNone(
                search.request_key(wide, t, v, 0.01, 'delta', {}, 1, 64 << 20, 'identity', ())
            )
            with self.assertRaises(ValueError) as direct:
                api.encode(wide, t, v, 0.01, method='delta')
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                with self.assertRaises(type(direct.exception)):
                    api.encode(wide, t, v, 0.01, method='delta')
                self.assertEqual(session.report()['cache_hits'], 0)

    def test_wide_float_clock_keeps_legacy_conversion_without_cache(self):
        if np.dtype(np.longdouble).itemsize <= 8:
            self.skipTest('no wide float dtype on this platform')
        x, t, v = source()
        clock = t.astype(np.longdouble)
        expected = api.encode(x, clock, v, 0.01, method='delta')
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            self.assertEqual(api.encode(x, clock, v, 0.01, method='delta'), expected)
            self.assertEqual(api.encode(x, clock, v, 0.01, method='delta'), expected)
            self.assertEqual(session.report()['cache_hits'], 0)
            self.assertFalse(session.cache)

    def test_unverified_result_requires_upgrade_or_outer_audit(self):
        x, t, v = source()
        original = api.baselines.encode
        with mock.patch.object(api.baselines, 'encode', wraps=original) as producer:
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                first = api.encode(x, t, v, 0.01, method='delta', verify=False)
                self.assertFalse(session.cache)
                second = api.encode(x, t, v, 0.01, method='delta', verify=True)
                api.encode(x, t, v, 0.01, method='delta', verify=False)
                self.assertEqual(first, second)
                self.assertEqual(producer.call_count, 2)
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                packet = api.encode(x, t, v, 0.01, method='delta', verify=False)
                d = api.decode(packet)
                self.assertTrue(api.audit(x, d.positions, v, 0.01)['passed'])
                session.accept_packet(packet)
                api.encode(x, t, v, 0.01, method='delta', verify=True)
                self.assertEqual(session.report()['cache_hits'], 1)

    def test_boolean_option_does_not_alias_a_valid_numeric_option(self):
        x, t, v = source()
        backend = api._backend('greedy-mixed')
        original = backend.encode

        def strict(*args, **kwargs):
            if type(kwargs.get('quantization_ratio')) is bool:
                raise ValueError('bool rejected')
            return original(*args, **kwargs)

        with mock.patch.object(backend, 'encode', side_effect=strict):
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                api.encode(x, t, v, 0.01, method='greedy-mixed', quantization_ratio=1.0)
                with self.assertRaisesRegex(ValueError, 'bool rejected'):
                    api.encode(x, t, v, 0.01, method='greedy-mixed', quantization_ratio=True)
                self.assertEqual(session.report()['failed_leaf_trials'], 1)

    def test_nonboolean_verify_is_not_a_validation_bypass(self):
        x, t, v = source()
        with search.SearchSession(max_work_bytes=64 << 20):
            api.encode(x, t, v, 0.01, method='delta')
            with self.assertRaises(ValueError):
                api.encode(x, t, v, 0.01, method='delta', verify=np.array([True, False]))

    def test_source_mutation_during_production_is_not_cached(self):
        x, t, v = source()
        original = api.baselines.encode

        def mutate(*args, **kwargs):
            args[0][1, 0, 0] += 0.25
            return original(*args, **kwargs)

        with mock.patch.object(api.baselines, 'encode', side_effect=mutate):
            with search.SearchSession(max_work_bytes=64 << 20) as session:
                api.encode(x, t, v, 0.01, method='delta')
                self.assertFalse(session.cache)
                self.assertTrue(session.report()['nodes'][-1]['input_or_producer_changed'])

    def test_absolute_and_auto_layout_do_not_alias(self):
        x, t, v = source()
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            for layout in ('absolute', 'auto'):
                api.encode(x, t, v, 0.01, method='greedy-mixed', storage_layout=layout)
            self.assertEqual(session.report()['executed_leaf_trials'], 2)
            self.assertEqual(session.report()['cache_hits'], 0)

    def test_tiny_cache_and_truncated_ledger_recompute_without_byte_changes(self):
        x, t, v = source()
        expected = api.encode(x, t, v, 0.01, method='delta')
        with search.SearchSession(max_work_bytes=64 << 20, cache_bytes=1, max_nodes=1) as session:
            for _ in range(3):
                self.assertEqual(api.encode(x, t, v, 0.01, method='delta'), expected)
            result = session.report()
            self.assertEqual(result['executed_leaf_trials'], 3)
            self.assertFalse(result['ledger_complete'])
            self.assertEqual(result['log_nodes_dropped'], 2)
            self.assertLessEqual(result['cache_peak_bytes'], 1)

    def test_default_options_and_explicit_defaults_share_success(self):
        x, t, v = source()
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            first = api.encode(x, t, v, 0.01, method='greedy-mixed')
            self.assertEqual(
                first,
                api.encode(
                    x, t, v, 0.01, method='greedy-mixed', quantization_ratio=1.0, max_span=64
                ),
            )
            self.assertEqual(session.report()['cache_hits'], 1)

    def test_failed_leaf_trace_is_visible_and_timeout_propagates(self):
        x, t, v = source()
        original = api.baselines.encode

        def fail(*args, **kwargs):
            if kwargs.get('method') == 'field-predict':
                raise ValueError('controlled unavailable family')
            return original(*args, **kwargs)

        with mock.patch.object(api.baselines, 'encode', side_effect=fail):
            with search.SearchSession(max_work_bytes=64 << 20, max_nodes=2) as session:
                packet = api.encode(
                    x,
                    t,
                    v,
                    0.01,
                    method='auto-spatiotemporal',
                    candidates=('delta', 'field-predict'),
                )
                self.assertTrue(api.audit(x, api.decode(packet).positions, v, 0.01)['passed'])
                report = session.report()
                self.assertEqual(report['failed_leaf_trials'], 1)
                self.assertEqual(report['failures_by_method']['field-predict'], 1)
        with mock.patch.object(api.baselines, 'encode', side_effect=TimeoutError('deadline')):
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                api.encode(x, t, v, 0.01, method='auto-spatiotemporal', candidates=('delta',))
        self.assertIsNone(search.current_session())

    def test_execution_limit_excludes_hits_and_aborts_selection(self):
        x, t, v = source()
        with search.SearchSession(max_work_bytes=64 << 20, max_leaf_trials=1) as session:
            api.encode(x, t, v, 0.01, method='delta')
            api.encode(x, t, v, 0.01, method='delta')
            with self.assertRaises(search.SearchLimitExceeded):
                api.encode(x, t, v, 0.01, method='raw-zstd')
            self.assertEqual(session.report()['executed_leaf_trials'], 1)
            self.assertEqual(session.report()['cache_hits'], 1)
        with self.assertRaises(search.SearchLimitExceeded) as caught:
            selection.select_encoder(
                x, t, v, 0.01, candidates=['delta', 'raw-zstd'], search_max_leaf_trials=1
            )
        self.assertIsNone(caught.exception.plan['selected'])
        self.assertEqual(caught.exception.plan['status'], 'budget-exhausted')
        self.assertTrue(caught.exception.plan['search']['released'])

    def test_selection_dedup_preserves_outer_fresh_audits_and_bytes(self):
        x, t, v = source()
        candidates = [
            dict(method='greedy-mixed', options={'storage_layout': 'auto'}),
            dict(method='auto-grouped', options={'max_trials': 2}),
        ]
        plan = selection.select_encoder(
            x, t, v, 0.01, candidates=candidates, pilot_tracks=4, tile_tracks=4
        )
        self.assertGreater(plan['search']['cache_hits'], 0)
        self.assertTrue(plan['search']['released'])
        self.assertEqual(plan['search']['cache_live_bytes_after_release'], 0)
        for row in plan['candidates']:
            self.assertTrue(row['passed'])
            self.assertTrue(row['tiles'][0]['passed'])
            self.assertIn('trial_result', row)

    def test_escaped_unicode_and_large_integer_options_bypass_before_json_scratch(self):
        x, t, v = source()
        large = [
            {'ignored': '\U0001f600' * 16384},
            {'ignored': [1 << 4095] * 128},
            {'\U0001f600' * 3000: True},
        ]
        for options in large:
            with self.subTest(kind=type(next(iter(options.values()))).__name__):
                with mock.patch.object(
                    search.json, 'dumps', side_effect=AssertionError('unbounded key serialization')
                ):
                    key = search.request_key(
                        x, t, v, 0.01, 'delta', options, 1, 64 << 20, 'identity', ()
                    )
                    self.assertIsNone(key)
                expected = api.encode(x, t, v, 0.01, method='delta', **options)
                with search.SearchSession(max_work_bytes=64 << 20) as session:
                    self.assertEqual(api.encode(x, t, v, 0.01, method='delta', **options), expected)
                    self.assertEqual(session.report()['cache_hits'], 0)
                    self.assertFalse(session.cache)

    def test_cyclic_custom_options_bypass_cache_without_changing_legacy_acceptance(self):
        x, t, v = source()
        cycle = []
        cycle.append(cycle)
        expected = api.encode(x, t, v, 0.01, method='delta', ignored=cycle)
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            self.assertEqual(api.encode(x, t, v, 0.01, method='delta', ignored=cycle), expected)
            self.assertEqual(session.report()['cache_hits'], 0)

    def test_no_room_preflight_preserves_original_call_and_eviction(self):
        x, t, v = source()
        need = api.workspace_bound(list(x.shape), 'delta')
        expected = api.encode(x, t, v, 0.01, method='delta', max_work_bytes=need)
        with search.SearchSession(max_work_bytes=64 << 20) as session:
            api.encode(x, t, v, 0.01, method='delta')
            actual = api.encode(x, t, v, 0.01, method='delta', max_work_bytes=need)
            self.assertEqual(actual, expected)
            self.assertEqual(session.cache_bytes + session.ledger_bytes, 0)
        with mock.patch.object(
            search, 'request_key', side_effect=AssertionError('hash before allocation guard')
        ):
            with search.SearchSession(max_work_bytes=64 << 20):
                with self.assertRaises(MemoryError):
                    api.encode(x, t, v, 0.01, method='delta', max_work_bytes=1 << 20)


if __name__ == '__main__':
    unittest.main()
