"""Discovery and execution share one immutable metadata-only mesh policy."""

import unittest

from trajectory_common import capabilities, mesh_policies


class MeshPoliciesTests(unittest.TestCase):
    def test_profiles_and_rows_match_discovery_and_runtime(self):
        from trajectory_agent import mesh

        self.assertIs(mesh.PROFILES, mesh_policies.PROFILES)
        self.assertEqual(mesh.CANDIDATES, mesh_policies.candidate_descriptions())
        for profile, labels in mesh_policies.PROFILES.items():
            card = capabilities.describe_capability('mesh/' + profile)
            rows = [
                r
                for label in labels
                for r in mesh_policies.candidate_descriptions()
                if r['label'] == label
            ]
            self.assertEqual(
                [{k: r[k] for k in ('label', 'method', 'options')} for r in card['members']], rows
            )

    def test_caller_mutation_cannot_change_static_policy(self):
        first = mesh_policies.candidate_descriptions()
        first[3]['options']['storage_layout'] = 'changed'
        first.append(dict(label='invented'))
        self.assertEqual(
            mesh_policies.candidate_descriptions()[3]['options']['storage_layout'], 'auto-bitplanes'
        )
        self.assertEqual(len(mesh_policies.candidate_descriptions()), 11)
        with self.assertRaises(TypeError):
            mesh_policies.PROFILES['quick'] = ()
        with self.assertRaises(TypeError):
            mesh_policies.CANDIDATES[3]['options']['storage_layout'] = 'changed'


if __name__ == '__main__':
    unittest.main()
