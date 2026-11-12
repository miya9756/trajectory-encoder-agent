"""Metadata-only safety policy; never execute the unsafe authored probe."""

import subprocess
import sys
import unittest
from unittest import mock
import numpy as np
from trajectory_common import mdz_policy
from trajectory_common.observed_policies import candidate_description
from trajectory_agent import observed
from trajectory_codec.author import reference_observed


class MdzSafetyPolicyTests(unittest.TestCase):
    def test_shared_policy_discovery_does_not_import_numerical_packages(self):
        subprocess.run(
            [
                sys.executable,
                '-c',
                "import sys;import trajectory_common.mdz_policy,trajectory_common.observed_policies;assert not any(name in sys.modules for name in ('numpy','scipy','numba'))",
            ],
            check=True,
            capture_output=True,
            timeout=5,
        )

    def test_exact_unsafe_probe_interval_uses_existing_batch10(self):
        for frames in range(11, 19):
            with self.subTest(frames=frames):
                self.assertTrue(mdz_policy.unsafe_full_probe(frames))
                self.assertEqual(mdz_policy.effective_profile([frames]), 'adp-batch10')
        for frames in (1, 2, 9, 10, 19, 20, 200):
            with self.subTest(frames=frames):
                self.assertFalse(mdz_policy.unsafe_full_probe(frames))
                self.assertEqual(mdz_policy.effective_profile([frames]), 'adp-full')
        self.assertEqual(mdz_policy.effective_profile([]), 'adp-full')

    def test_metadata_is_finite_bounded_and_validated_after_unsafe_group(self):
        for value in (True, 0, -1, 3.5, '13'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mdz_policy.unsafe_full_probe(value)
        with self.assertRaises(ValueError):
            mdz_policy.effective_profile([13, False])
        with self.assertRaises(ValueError):
            mdz_policy.effective_profile([20] * 513)
        self.assertEqual(mdz_policy.effective_profile([20] * 512), 'adp-full')

    def test_actual_visible_group_lengths_and_exact_fallback_eligibility(self):
        for frames in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
            mask = np.ones((8, frames), bool)
            expected = 'adp-batch10' if 11 <= frames <= 18 else 'adp-full'
            with self.subTest(frames=frames):
                self.assertEqual(reference_observed.safe_mdz_profile(mask), expected)
        # An eligible20-frame group coexists with an unsafe-length RAW group:
        # three rows x13frames is below the fixed64-sample author threshold.
        mask = np.zeros((11, 30), bool)
        mask[:8, :20] = True
        mask[8:, 5:18] = True
        self.assertEqual(reference_observed.safe_mdz_profile(mask), 'adp-full')
        # The same interval becomes author-eligible with six rows. One physical
        # batch10 profile is chosen for ALL authored groups of the field.
        mask = np.zeros((14, 30), bool)
        mask[:8, :20] = True
        mask[8:, 5:18] = True
        self.assertEqual(reference_observed.safe_mdz_profile(mask), 'adp-batch10')
        mask = np.zeros((8, 50), bool)
        mask[:, :19] = True
        mask[:, 26:39] = True
        self.assertEqual(reference_observed.safe_mdz_profile(mask), 'adp-batch10')
        self.assertEqual(reference_observed.safe_mdz_profile(np.zeros((8, 13), bool)), 'adp-full')
        self.assertEqual(reference_observed.safe_mdz_profile(np.ones((4, 13), bool)), 'adp-full')

    def test_selector_resolves_logical_profile_before_any_author_call(self):
        definition = candidate_description('mdz')
        self.assertEqual(definition['profile'], 'adp-safe')
        for frames, physical in ((13, 'adp-batch10'), (20, 'adp-full')):
            x = np.zeros((8, frames, 3), np.float32)
            mask = np.ones((8, frames), bool)
            source, _ = observed._prepare(x, None, mask, 0.01, None, None, 128 << 20)
            with mock.patch.object(
                reference_observed,
                'encode_candidate',
                return_value=(b'complete', {'complete_bytes': 8}),
            ) as encode:
                blob, metrics = observed._encode_inner(
                    definition, source, 0.01, {'mdz': 'unused'}, 128, 64 << 20, 20.0
                )
            self.assertEqual(blob, b'complete')
            self.assertEqual(encode.call_args.kwargs['profile'], physical)
            self.assertEqual(metrics['requested_profile'], 'adp-safe')
            self.assertEqual(metrics['effective_profile'], physical)
            self.assertTrue(metrics['profile_selection_reason'])


if __name__ == '__main__':
    unittest.main()
