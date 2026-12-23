"""Discovery remains lightweight and does not promote experimental encoders."""

from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from trajectory_common import capabilities as c
from trajectory_common.contracts import (
    CONTRACTS,
    POINTS_CONTRACT,
    MESH_CONTRACT,
)

ROOT = Path(__file__).resolve().parents[1]


class CapabilityContracts(unittest.TestCase):
    def discovery(self, *args, expected=0):
        # -S prevents an environment's sitecustomize/.pth files from hiding a
        # numerical import before this guard is installed.
        # Install limits after exec. Python preexec_fn is unsafe after another
        # test has initialized a numerical runtime with native worker threads.
        script = '''
import contextlib,io,json,os,resource,sys
if hasattr(os,'sched_getaffinity'):
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for what,requested in ((resource.RLIMIT_AS,128<<20),(resource.RLIMIT_CPU,10)):
 _,hard=resource.getrlimit(what)
 value=requested if hard==resource.RLIM_INFINITY else min(requested,hard)
 resource.setrlimit(what,(value,value))
class NoNumerics:
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'numpy','scipy','numba','threadpoolctl','zstandard','trajectory_codec','benchmarks'}:
   raise AssertionError('Discovery imported a numerical/backend module: '+fullname)
sys.meta_path.insert(0,NoNumerics())
from trajectory_agent.cli import main
raise SystemExit(main(sys.argv[1:]))
'''
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run(
            [sys.executable, '-S', '-c', script, 'capabilities', *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stderr + result.stdout)
        return json.loads(result.stdout) if result.returncode == 0 else result

    def test_metadata_cli_imports_no_numerical_or_backend_libraries(self):
        result = self.discovery('--scope', 'reference')
        self.assertEqual(result['catalogue_version'], 20)
        self.assertGreater(result['count'], 0)
        self.assertTrue(all(card['scope'] == 'reference' for card in result['capabilities']))
        detailed = self.discovery('--describe', 'reference/sperr')['capability']
        self.assertEqual(detailed['author_commit'], '9a16ab0ea3af8f4d534634a51d51d65acb9fcb37')
        self.assertTrue(detailed['decoder']['external'])

    def test_observed_portfolio_reuses_static_policies_and_declares_visibility(self):
        from trajectory_common import catalogue

        PROFILES = catalogue.PROFILES['observed-field']

        def candidate_descriptions():
            return catalogue.candidates('observed-field')

        result = self.discovery('--scope', 'observed-field', '--visibility', 'gaps')
        self.assertEqual(
            [x['id'] for x in result['capabilities']],
            ['observed-field/portfolio', 'observed-field/tiled', 'observed-field/base-sparse'],
        )
        tiled = c.describe_capability('observed-field/tiled')
        self.assertEqual(tiled['options']['profile']['default'], 'sparse')
        self.assertEqual(tiled['options']['identity_storage']['default'], 'compact')
        self.assertEqual(tiled['limits']['max_tile_work_bytes'], 256 << 20)
        self.assertEqual(tiled['profile_members'], {k: list(v) for k, v in PROFILES.items()})
        card = c.describe_capability('observed-field/portfolio')
        self.assertEqual(card['profile_members'], {k: list(v) for k, v in PROFILES.items()})
        self.assertEqual(
            [x['label'] for x in card['candidate_descriptions']],
            [x['label'] for x in candidate_descriptions()],
        )
        self.assertEqual(len(PROFILES['balanced']), 10)
        self.assertEqual(card['options']['objective']['default'], 'plain')
        self.assertEqual(card['supports']['visibility'], ['complete', 'gaps'])
        self.assertEqual(card['limits']['max_track_time_slots'], 1048576)
        self.assertFalse(card['decoder']['source_required'])
        self.assertEqual(
            c.describe_capability('reference/mdz-observed-spatial')['supports']['dtypes'],
            ['float32'],
        )
        card['profile_members']['balanced'].clear()
        self.assertEqual(
            len(c.describe_capability('observed-field/portfolio')['profile_members']['balanced']),
            10,
        )

    def test_mdz_performance_options_preserve_mandatory_position_acceptance(self):
        direct = c.describe_capability('reference/mdz')
        self.assertTrue(direct['options']['normal_diagnostics']['default'])
        for name in ('mdz-models', 'mdz-ordered', 'mdz-ordered-models', 'mdz-portfolio'):
            card = c.describe_capability('reference/' + name)
            self.assertIn('normal_diagnostics', card['options']['optional'])
            self.assertTrue(card['options']['normal_diagnostics']['default'])
            self.assertIn('mandatory', card['validation']['position_acceptance'])
            self.assertEqual(card['default_profiles'], [])
        portfolio = self.discovery('--describe', 'reference/mdz-portfolio')['capability']
        self.assertTrue(portfolio['options']['reuse_work']['default'])
        self.assertEqual(portfolio['options']['reuse_work']['maximum_cache_bytes'], 32 << 20)
        self.assertIn('max_work_bytes', portfolio['options']['reuse_work']['note'])

    def test_sequence_discovery_is_static_and_preserves_existing_profiles(self):
        result = self.discovery('--scope', 'mesh-sequence')
        self.assertEqual(result['count'], 1)
        detail = self.discovery('--describe', 'mesh-sequence/indexed')['capability']
        self.assertEqual(detail['contract_id'], MESH_CONTRACT)
        self.assertEqual(detail['default_profiles'], [])
        self.assertEqual(detail['limits']['max_frames'], 1048576)
        self.assertEqual(detail['limits']['global_clock_bytes_at_most'], 8 << 20)
        self.assertFalse(detail['decoder']['source_required'])

    def test_public_native_registry_parity_and_intentional_library_boundary(self):
        from trajectory_codec import api
        from trajectory_agent import selection

        self.assertEqual(c.PUBLIC_TRAJECTORY_METHODS, api.METHODS)
        all_cards = {x['id'] for x in c.list_capabilities(scope='trajectory')}
        self.assertEqual(
            all_cards, {'trajectory/' + m for m in api.METHODS + c.LIBRARY_ONLY_METHODS}
        )
        for method in c.LIBRARY_ONLY_METHODS:
            detail = c.describe_capability('trajectory/' + method)
            self.assertEqual(detail['maturity'], 'experimental')
            self.assertEqual(detail['selectable_in'], [])
            self.assertEqual(detail['default_profiles'], [])
            with self.assertRaises(ValueError):
                selection._candidates([method], {}, 'quick', 0.0)

    def test_scoped_profiles_match_current_members_and_options(self):
        from trajectory_agent.selection import recommend_candidates
        from trajectory_agent import mesh

        from trajectory_common import catalogue

        registry = c.profiles()
        self.assertEqual(
            set(registry),
            {
                scope + '/' + name
                for scope, names in catalogue.PROFILES.items()
                if scope in c.SCOPES
                for name in names
            },
        )
        for name in ('quick', 'balanced', 'thorough'):
            profile = registry['trajectory/' + name]
            expected = recommend_candidates({}, name)
            self.assertEqual(
                [{k: r[k] for k in ('label', 'method', 'options')} for r in profile['members']],
                expected,
            )
            # Coherence may reorder trials, but does not change membership.
            keyed = lambda rows: sorted(
                json.dumps([r['method'], r['options']], sort_keys=True) for r in rows
            )
            self.assertEqual(
                keyed(profile['members']),
                keyed(recommend_candidates({'net_displacement_coherence': 1.0}, name)),
            )
            profile = registry['mesh/' + name]
            expected = [
                row
                for label in mesh.PROFILES[name]
                for row in mesh.CANDIDATES
                if row['label'] == label
            ]
            self.assertEqual(
                [{k: r[k] for k in ('label', 'method', 'options')} for r in profile['members']],
                expected,
            )
            self.assertEqual(profile['candidate_count'], len(mesh.PROFILES[name]))
        self.assertEqual(registry['trajectory/balanced']['candidate_count'], 5)
        self.assertEqual(registry['mesh/balanced']['candidate_count'], 7)

    def test_every_selector_profile_is_described_by_scope_and_name(self):
        from trajectory_common import catalogue

        for scope in ('observed-field', 'mesh-staged', 'primitives', 'splats'):
            listed = self.discovery('--scope', scope)
            self.assertEqual(
                [p['id'] for p in listed['profiles']],
                [scope + '/' + name for name in catalogue.PROFILES[scope]],
            )
            defaults = []
            for name in catalogue.PROFILES[scope]:
                detail = self.discovery('--describe', scope + '/' + name)['capability']
                self.assertEqual(detail['kind'], 'profile')
                self.assertEqual(
                    [
                        {k: v for k, v in m.items() if k != 'capability_id'}
                        for m in detail['members']
                    ],
                    catalogue.profile(scope, name),
                )
                self.assertEqual(detail['candidate_count'], len(catalogue.PROFILES[scope][name]))
                card = c.describe_capability(detail['members'][0]['capability_id'])
                self.assertEqual(card['scope'], scope)
                self.assertEqual(detail['selector'], card['entrypoint'])
                for documentation in detail['docs']:
                    path, _, anchor = documentation.partition('#')
                    self.assertTrue((ROOT / path).is_file(), documentation)
                    if anchor:
                        self.assertIn('id="' + anchor + '"', (ROOT / path).read_text())
                if detail['selector_default']:
                    defaults.append(name)
            self.assertEqual(defaults, [catalogue.DEFAULT_PROFILES[scope]])
        for scope in ('trajectory', 'mesh'):
            defaults = [k for k, v in c.profiles(scope).items() if v['selector_default']]
            self.assertEqual(defaults, [scope + '/' + catalogue.DEFAULT_PROFILES[scope]])

    def test_shared_temporal_experiment_is_discoverable_without_profile_promotion(self):
        detail = self.discovery('--describe', 'pilot/shared-temporal-knots')['capability']
        self.assertEqual(detail['scope'], 'pilot')
        self.assertEqual(detail['maturity'], 'experimental')
        self.assertEqual(detail['selectable_in'], [])
        self.assertEqual(detail['default_profiles'], [])
        self.assertEqual(detail['limits']['max_group_size'], 32)
        self.assertEqual(detail['limits']['threads'], 1)
        self.assertFalse(detail['decoder']['external'])
        self.assertEqual(detail['supports']['visibility'], ['complete'])

    def test_no_reference_or_pilot_is_promoted_into_existing_profiles(self):
        for profile in c.profiles().values():
            for member in profile['members']:
                detail = c.describe_capability(member['capability_id'])
                self.assertIn(
                    detail['scope'],
                    ('trajectory', 'mesh', 'observed-field', 'mesh-staged', 'primitives', 'splats'),
                )
                self.assertNotEqual(detail['maturity'], 'reference-only')
        for card in c.list_capabilities(scope='reference') + c.list_capabilities(scope='pilot'):
            detail = c.describe_capability(card['id'])
            self.assertEqual(detail['default_profiles'], [])
            self.assertTrue(set(detail['selectable_in']).issubset({'observed-field/portfolio'}))

    def test_conservative_compatibility_filters_and_cli_profiles(self):
        self.assertEqual(
            [row['id'] for row in c.list_capabilities(scope='reference', dtype='float64')],
            [
                'reference/hevc',
                'reference/hevc-mesh',
                'reference/hevc-native',
                'reference/hevc-native-mesh',
            ],
        )
        self.assertEqual(c.list_capabilities(scope='mesh', visibility='gaps'), [])
        self.assertEqual(c.list_capabilities(topology='changing'), [])
        two_dimensional_pilots = c.list_capabilities(scope='pilot', dimensions=2)
        self.assertEqual([x['id'] for x in two_dimensional_pilots], ['pilot/temporal-refinement'])
        refinement = c.describe_capability(two_dimensional_pilots[0]['id'])
        self.assertEqual(refinement['contract_id'], POINTS_CONTRACT)
        self.assertEqual(refinement['selectable_in'], [])
        self.assertEqual(refinement['limits']['max_tracks'], 8)
        self.assertEqual(refinement['limits']['max_frames'], 64)
        found = c.list_capabilities(
            dimensions=2, dtype='float64', visibility='gaps', topology='none'
        )
        self.assertTrue(found)
        self.assertTrue(
            all(x['scope'] == 'trajectory' or x['id'] == 'pilot/temporal-refinement' for x in found)
        )
        from trajectory_common import catalogue

        result = self.discovery('--visibility', 'gaps')
        self.assertEqual(
            {p['id'] for p in result['profiles']},
            {'trajectory/quick', 'trajectory/balanced', 'trajectory/thorough'}
            | {'observed-field/' + name for name in catalogue.PROFILES['observed-field']},
        )
        self.assertEqual(self.discovery('--maturity', 'reference-only')['profiles'], [])
        self.discovery('--describe', 'reference/pfpl', '--dtype', 'float64', expected=2)
        self.discovery('--describe', 'mesh/balanced', '--visibility', 'gaps', expected=2)
        self.discovery('--describe', 'trajectory/balanced', '--visibility', 'gaps')

    def test_every_card_is_descriptive_bounded_and_contract_bound(self):
        cards = c.list_capabilities()
        self.assertEqual(len(cards), len({x['id'] for x in cards}))
        for compact in cards:
            self.assertEqual(
                set(compact), {'id', 'family', 'scope', 'maturity', 'contract_id', 'supports'}
            )
            detail = c.describe_capability(compact['id'])
            self.assertIn(detail['contract_id'], CONTRACTS)
            self.assertTrue(
                detail['limits']['workspace_preflight_required']
                if 'workspace_preflight_required' in detail['limits']
                else detail['limits']['process_limits_required']
            )
            self.assertFalse(detail['decoder']['source_required'])
            self.assertEqual(detail['dependencies']['availability'], 'not-probed')
            for documentation in detail['docs']:
                path, _, anchor = documentation.partition('#')
                self.assertTrue((ROOT / path).is_file(), documentation)
                if anchor:
                    self.assertIn('id="' + anchor + '"', (ROOT / path).read_text(), documentation)
            self.assertEqual(json.loads(json.dumps(detail)), detail)
        self.assertEqual(c.describe_capability('trajectory/delta')['contract_id'], POINTS_CONTRACT)
        self.assertEqual(c.describe_capability('mesh/mesh-graph')['contract_id'], MESH_CONTRACT)

    def test_author_constants_match_without_running_an_author_encoder(self):
        import importlib

        for name in ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece'):
            module = importlib.import_module('trajectory_codec.author.reference_' + name)
            card = c.describe_capability('reference/' + name)
            self.assertEqual(card['author_commit'], module.AUTHOR_COMMIT)
            self.assertEqual(card['profiles'], list(module.PROFILES))

    def test_descriptors_are_fresh_and_unknown_requests_fail(self):
        first = c.describe_capability('trajectory/delta')
        first['supports']['dtypes'].clear()
        self.assertEqual(
            c.describe_capability('trajectory/delta')['supports']['dtypes'], ['float32', 'float64']
        )
        cards = c.list_capabilities()
        cards[0]['supports']['dimensions'].clear()
        self.assertEqual(c.list_capabilities()[0]['supports']['dimensions'], [2, 3])
        profile = c.profiles()
        profile['trajectory/quick']['members'].clear()
        self.assertEqual(c.profiles()['trajectory/quick']['candidate_count'], 3)
        for args in (
            {'scope': 'global'},
            {'dtype': 'int32'},
            {'dimensions': True},
            {'visibility': 'unknown'},
        ):
            with self.assertRaises(ValueError):
                c.list_capabilities(**args)
        for identifier in ('delta', 'reference/not-a-codec', None):
            with self.assertRaises(ValueError):
                c.describe_capability(identifier)
        self.discovery('--describe', 'reference/not-a-codec', expected=2)

    def test_existing_cli_profile_aliases_are_unchanged(self):
        from trajectory_agent.cli import parser

        for name in ('quick', 'balanced', 'thorough'):
            args = parser().parse_args(
                ['select', 'source.npy', '--epsilon', '0.1', '--profile', name]
            )
            self.assertEqual(args.profile, name)
            self.assertEqual(args.pilot_tracks, 256)
            self.assertEqual(args.tile_tracks, 128)

    def test_mesh_batch_limit_matches_runtime_boundary(self):
        import numpy as np
        from trajectory_agent import mesh

        for card in c.list_capabilities(scope='mesh'):
            detail = c.describe_capability(card['id'])
            self.assertEqual(detail['options']['common']['batch_tracks']['maximum'], 256)
        x = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]], dtype=np.float32)
        clock = np.array([0.0], np.float64)
        faces = np.array([[0, 1, 2]], np.uint32)
        mesh._inputs(x, clock, faces, 0.01, 256, 64 << 20)
        with self.assertRaisesRegex(ValueError, 'batch_tracks'):
            mesh._inputs(x, clock, faces, 0.01, 257, 64 << 20)


if __name__ == '__main__':
    unittest.main()
