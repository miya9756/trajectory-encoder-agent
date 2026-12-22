"""Discovery and execution share one immutable metadata-only catalogue."""

import subprocess
import sys
import unittest

from trajectory_common import capabilities, catalogue


def plain(rows):
    return [{k: r[k] for k in ('label', 'method', 'options')} for r in rows]


class CatalogueTests(unittest.TestCase):
    def test_import_loads_no_numerical_package(self):
        code = (
            'import sys, trajectory_common.catalogue;'
            "assert not any(x in sys.modules for x in ('numpy', 'trajectory_codec'))"
        )
        subprocess.run([sys.executable, '-c', code], check=True, timeout=10)

    def test_every_scope_has_bounded_unique_rows_and_valid_profiles(self):
        self.assertEqual(set(catalogue.CANDIDATES), set(catalogue.SCOPES))
        for scope in catalogue.SCOPES:
            rows = catalogue.candidates(scope)
            labels = [r['label'] for r in rows]
            self.assertEqual(len(set(labels)), len(labels))
            for row in rows:
                self.assertIn(
                    row['engine'],
                    (
                        'native',
                        'mesh-graph',
                        'author',
                        'mdz-spatial',
                        'hevc',
                        'staged',
                        'sparse',
                        'primitives',
                        'splats',
                    ),
                )
                self.assertIsInstance(row['options'], dict)
            for name, members in catalogue.PROFILES[scope].items():
                self.assertLessEqual(len(members), catalogue.MAX_CANDIDATES)
                self.assertTrue(set(members) <= set(labels))
                self.assertEqual(
                    [r['label'] for r in catalogue.profile(scope, name)], list(members)
                )
        for bad in (('volume', 'quick'), ('mesh', 'missing')):
            with self.assertRaises(ValueError):
                catalogue.profile(*bad)
        # The sparse profiles are their with-sparse parents without the rows
        # that need an installed program.
        for scope, name, parent in (
            ('observed-field', 'sparse', 'with-sparse'),
            ('observed-field', 'sparse-rig', 'with-sparse-rig'),
            ('mesh-staged', 'sparse-thorough', 'with-sparse'),
        ):
            rows = catalogue.profile(scope, name)
            parent = catalogue.profile(scope, parent)
            self.assertTrue(rows and all('family' not in row for row in rows))
            self.assertEqual(
                [row['label'] for row in parent if 'family' not in row],
                [row['label'] for row in rows],
            )
        # The staged default is two of those rows, the single path first.
        thorough = catalogue.PROFILES['mesh-staged']['sparse-thorough']
        default = catalogue.PROFILES['mesh-staged']['sparse']
        self.assertEqual(default, ('basis+sparse', 'rig32+basis64+sparse'))
        self.assertEqual(default, thorough[:2])
        self.assertEqual(default[:1], catalogue.PROFILES['mesh-staged']['fast'])
        # Every scope has a default, and the staged and observed ones are self-contained.
        self.assertEqual(set(catalogue.DEFAULT_PROFILES), set(catalogue.SCOPES))
        for scope, name in catalogue.DEFAULT_PROFILES.items():
            self.assertIn(name, catalogue.PROFILES[scope])
        for scope, name in (
            ('observed-field', catalogue.DEFAULT_PROFILES['observed-field']),
            ('observed-field', catalogue.TILED_MESH_PROFILE),
            ('mesh-staged', catalogue.DEFAULT_PROFILES['mesh-staged']),
        ):
            self.assertTrue(all('family' not in row for row in catalogue.profile(scope, name)))
        # The fast profiles are one self-contained row, a member of the default.
        for scope in ('observed-field', 'mesh-staged'):
            self.assertEqual(catalogue.PROFILES[scope]['fast'], (catalogue.FAST_PATH,))
            self.assertIn(
                catalogue.FAST_PATH, catalogue.PROFILES[scope][catalogue.DEFAULT_PROFILES[scope]]
            )
            self.assertNotIn('family', catalogue.candidate(scope, catalogue.FAST_PATH))
        with self.assertRaises(ValueError):
            catalogue.candidate('mesh', 'native-delta')

    def test_mesh_profiles_and_rows_match_discovery_and_runtime(self):
        from trajectory_agent import mesh

        self.assertIs(mesh.PROFILES, catalogue.PROFILES['mesh'])
        self.assertEqual(mesh.CANDIDATES, plain(catalogue.candidates('mesh')))
        for profile in catalogue.PROFILES['mesh']:
            card = capabilities.describe_capability('mesh/' + profile)
            self.assertEqual(plain(card['members']), plain(catalogue.profile('mesh', profile)))

    def test_points_and_observed_selectors_read_the_same_rows(self):
        from trajectory_agent import observed, selection

        for profile in catalogue.PROFILES['trajectory']:
            expected = plain(catalogue.profile('trajectory', profile))
            self.assertEqual(selection.recommend_candidates({}, profile), expected)
            card = capabilities.describe_capability('trajectory/' + profile)
            self.assertEqual(plain(card['members']), expected)
        self.assertIs(observed.PROFILES, catalogue.PROFILES['observed-field'])
        self.assertEqual(
            observed.candidate_description('mdz'), catalogue.candidate('observed-field', 'mdz')
        )

    def test_a_mesh_label_means_its_catalogue_options(self):
        import numpy as np
        from trajectory_agent import mesh

        rng = np.random.default_rng(3)
        x = np.cumsum(rng.normal(0, 0.01, (12, 24, 3)), axis=1).astype(np.float32)
        clock = np.arange(24, dtype=np.float64)
        faces = np.array([[0, 1, 2], [2, 3, 4], [5, 6, 7]], np.uint32)
        row = catalogue.candidate('mesh', 'temporal')
        by_label, _ = mesh.encode_candidate(x, clock, faces, 0.01, 'temporal')
        explicit, _ = mesh.encode_candidate(x, clock, faces, 0.01, row['method'], row['options'])
        self.assertEqual(by_label, explicit)

    def test_caller_mutation_cannot_change_static_policy(self):
        first = catalogue.candidates('mesh')
        first[3]['options']['storage_layout'] = 'changed'
        first.append(dict(label='invented'))
        self.assertEqual(
            catalogue.candidates('mesh')[3]['options']['storage_layout'], 'auto-bitplanes'
        )
        self.assertEqual(len(catalogue.candidates('mesh')), 11)
        with self.assertRaises(TypeError):
            catalogue.PROFILES['mesh']['quick'] = ()
        with self.assertRaises(TypeError):
            catalogue.CANDIDATES['mesh'][3]['options']['storage_layout'] = 'changed'


if __name__ == '__main__':
    unittest.main()
