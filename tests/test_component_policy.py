"""Default finite policies use measured reversible packing without extra tools."""

import types, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from trajectory_agent import selection, mesh
from trajectory_common import capabilities
from trajectory_codec.author import reference_mdz_pipeline as mdz_pipeline


class ComponentPolicyTests(unittest.TestCase):
    def test_native_policy_counts_stay_fixed_and_packing_is_shared(self):
        for profile, count in [('quick', 3), ('balanced', 5), ('thorough', 9)]:
            rows = selection.recommend_candidates({}, profile)
            self.assertEqual(len(rows), count)
            for row in rows:
                if row['method'] in ('greedy-mixed', 'grouped-sparse'):
                    self.assertEqual(row['options']['storage_layout'], 'auto-bitplanes')
        for row in mesh.CANDIDATES:
            if row['method'] in ('greedy-mixed', 'grouped-sparse'):
                self.assertEqual(row['options']['storage_layout'], 'auto-bitplanes')
        self.assertEqual(
            capabilities.describe_capability('reference/mdz-portfolio')['options']['model_storage'][
                'default'
            ],
            'auto-bitplanes',
        )

    def test_model_storage_is_forwarded_only_to_model_capable_members(self):
        x = np.zeros((3, 2, 3), np.float32)
        t = np.arange(2, dtype=np.float64)
        f = np.array([[0, 1, 2]], np.uint32)
        calls = []

        def module(name):
            def encode(*a, **kw):
                calls.append((name, kw))
                return b'x' * 20, dict(
                    complete_bytes=20,
                    audit_passed=True,
                    full_coverage=True,
                    max_error=0.0,
                    rms_error=0.0,
                )

            return types.SimpleNamespace(
                PROFILES=('lattice', 'morton', 'morton-lattice'), encode_candidate=encode
            )

        with patch.object(
            mdz_pipeline.mdz, '_binary', return_value=(Path('/fake'), 'a' * 64)
        ), patch.object(mdz_pipeline.importlib, 'import_module', side_effect=module):
            # Mock public members exercise eager-path option forwarding only.
            # The private bounded path has real transport coverage in
            # test_selector_dominance and test_mdz_byte_bounds.
            _, r = mdz_pipeline.encode_candidate(
                x,
                t,
                f,
                0.01,
                binary='/fake',
                model_profile='lattice',
                ordering_profile='morton',
                combined_profile='morton-lattice',
                normal_diagnostics=False,
                prune_dominated=False,
            )
        self.assertEqual(r['model_storage'], 'auto-bitplanes')
        for name, kw in calls:
            if name in (
                'trajectory_codec.author.reference_mdz_models',
                'trajectory_codec.author.reference_mdz_ordered_models',
            ):
                self.assertEqual(kw['model_storage'], 'auto-bitplanes')
            else:
                self.assertNotIn('model_storage', kw)


if __name__ == '__main__':
    unittest.main()
