"""Staged mesh pipelines on the one search loop; the MDZ transport is a stand-in."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests.test_integer_basis import AnyBoundMdz
from tests.test_mdz_models import fixture
from trajectory_agent import candidates as adapter
from trajectory_agent import staged_mesh as staged
from trajectory_agent.archive import decode_archive
from trajectory_codec import api
from trajectory_codec.author import reference_mdz as mdz
from trajectory_codec.author import reference_mdz_pipeline as nested
from trajectory_common import catalogue

EPSILON = 0.005


class StagedMeshSelection(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='staged mesh test ')
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'test-only author transport'
        self.binary.write_bytes(b'transparent mock only')
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()
        self.binaries = dict(mdz=str(self.binary))

    def select(self, **options):
        # These tests are about the MDZ pipelines; the default profile has none.
        options.setdefault('profile', 'six')
        with mock.patch.object(mdz, '_run', side_effect=AnyBoundMdz()):
            blob, plan = staged.select_staged_mesh(
                self.x, self.clock, self.faces, EPSILON, decoder_binaries=self.binaries, **options
            )
            record = decode_archive(blob, decoder_binaries=self.binaries)
        return blob, plan, record

    def test_rows_are_the_product_of_the_stage_axes(self):
        rows = catalogue.candidates('mesh-staged')
        # Every order meets every base stack; the sparse stage needs an exact
        # base, and only it admits the base whose rank is computed for it.
        expected = [
            (order, list(bases), residual)
            for residual in catalogue.STAGE_RESIDUALS
            for bases in catalogue.STAGE_BASES + catalogue.STAGE_COMPUTED_BASES
            for order in catalogue.STAGE_ORDERS
            if bases
            in (catalogue.STAGE_BASES if residual == 'mdz' else catalogue.STAGE_EXACT_BASES)
        ]
        self.assertEqual([(r['order'], r['bases'], r['residual']) for r in rows], expected)
        self.assertEqual(len({r['label'] for r in rows}), len(rows))
        self.assertEqual(len(rows), 26 + 22 + 2)
        for row in rows:
            self.assertEqual(row['engine'], 'staged')
            self.assertEqual('family' in row, row['residual'] == 'mdz')
            self.assertEqual(
                row['label'], catalogue.stage_label(row['order'], row['bases'], row['residual'])
            )
        self.assertEqual(catalogue.candidate('mesh-staged', 'mdz')['bases'], [])
        row = catalogue.candidate('mesh-staged', 'morton+rig64+basis64+mdz')
        self.assertEqual((row['order'], row['bases']), ('morton', ['rig64', 'basis64']))
        self.assertIs(staged.PROFILES, catalogue.PROFILES['mesh-staged'])

    def test_a_path_maps_to_one_composition_and_profile(self):
        member = lambda label: adapter.staged_member(catalogue.candidate('mesh-staged', label))
        self.assertEqual(member('mdz'), ('reference_mdz', 'adp-full'))
        self.assertEqual(member('morton+mdz'), ('reference_mdz_ordered', 'morton'))
        self.assertEqual(member('lattice+mdz'), ('reference_mdz_models', 'lattice'))
        self.assertEqual(member('rig32+basis64+mdz'), ('reference_mdz_models', 'rig32-basis64'))
        self.assertEqual(
            member('morton+rig64+basis64+mdz'),
            ('reference_mdz_ordered_models', 'morton-rig64-basis64'),
        )
        with self.assertRaises(ValueError):
            adapter.staged_member(dict(order='given', bases=[], residual='unknown'))

    def test_every_pipeline_is_measured_and_the_smallest_audited_one_wins(self):
        blob, plan, record = self.select()
        rows = plan['candidates']
        self.assertEqual([r['label'] for r in rows], list(staged.PROFILES['six']))
        self.assertTrue(all(r['status'] == 'pass' for r in rows))
        smallest = min(rows, key=lambda r: r['complete_bytes'])
        self.assertEqual(plan['selected']['label'], smallest['label'])
        self.assertEqual(len(blob), smallest['complete_bytes'])
        self.assertEqual(plan['status'], 'selected')
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        self.assertEqual(record.times.tobytes(), self.clock.tobytes())
        everywhere = np.ones(self.x.shape[:2], bool)
        self.assertTrue(api.audit(self.x, record.positions, everywhere, EPSILON)['passed'])
        self.assertIsNotNone(plan['selected']['normal_metrics'])

    def test_legacy_triangles_reproduce_the_nested_selector_byte_for_byte(self):
        blob, plan, _ = self.select(topology_storage='legacy')
        with mock.patch.object(mdz, '_run', side_effect=AnyBoundMdz()):
            expected, decision = nested.encode_candidate(
                self.x,
                self.clock,
                self.faces,
                EPSILON,
                binary=self.binary,
                model_profile='lattice',
                ordering_profile='morton',
                combined_profile='morton-lattice',
                basis_profile='basis64',
                rig_profile='rig64-basis64',
                prune_dominated=False,
            )
        self.assertEqual(blob, expected)
        self.assertEqual(
            [r['complete_bytes'] for r in plan['candidates']],
            [r['complete_bytes'] for r in decision['candidates']],
        )

    def test_explicit_dense_pipelines_run_and_bad_lists_are_refused(self):
        labels = ['basis16+mdz', 'morton+basis16+mdz', 'rig16+mdz', 'morton+rig16+basis64+mdz']
        blob, plan, record = self.select(candidates=labels)
        self.assertEqual([r['label'] for r in plan['candidates']], labels)
        self.assertTrue(all(r['status'] == 'pass' for r in plan['candidates']))
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        for bad in (
            [],
            ['mdz', 'mdz'],
            ['rig7+mdz'],
            [label for label in catalogue.PROFILES['mesh-staged']['six']] * 3,
        ):
            with self.assertRaises(ValueError):
                self.select(candidates=bad)
        for bad in (dict(profile='seven'), dict(topology_storage='smallest'), dict(wall_seconds=0)):
            with self.assertRaises(ValueError):
                self.select(**bad)

    def test_shared_work_changes_time_only_and_a_rig_is_fitted_once(self):
        from trajectory_codec.native import integer_rig

        labels = ['rig16+mdz', 'rig16+basis64+mdz', 'morton+mdz', 'morton+lattice+mdz']
        with mock.patch.object(integer_rig, 'fit_model', wraps=integer_rig.fit_model) as fit:
            blob, plan, _ = self.select(candidates=labels)
        self.assertEqual(fit.call_count, 1)
        shared = plan['shared_work']
        self.assertEqual((shared['base_model_executions'], shared['base_model_cache_hits']), (1, 1))
        self.assertEqual((shared['order_executions'], shared['order_cache_hits']), (1, 1))
        # Each pipeline alone, without any cache, gives the same bytes.
        sizes = []
        for label in labels:
            row = catalogue.candidate('mesh-staged', label)
            with mock.patch.object(mdz, '_run', side_effect=AnyBoundMdz()):
                alone, _ = adapter.encode(
                    row,
                    staged.Field(self.x, self.clock, triangles=self.faces),
                    EPSILON,
                    binaries=self.binaries,
                )
            sizes.append(len(alone))
            if label == plan['selected']['label']:
                self.assertEqual(alone, blob)
        self.assertEqual([r['complete_bytes'] for r in plan['candidates']], sizes)

    def test_a_missing_decoder_or_a_float64_source_is_skipped_not_replaced(self):
        with self.assertRaises(staged.StagedSelectionFailure) as failure:
            staged.select_staged_mesh(self.x, self.clock, self.faces, EPSILON, profile='six')
        rows = failure.exception.plan['candidates']
        self.assertEqual({r['status'] for r in rows}, {'skipped'})
        self.assertEqual({r['skip_reason'] for r in rows}, {'missing_dependency'})
        with self.assertRaises(staged.StagedSelectionFailure) as failure:
            staged.select_staged_mesh(
                self.x.astype(np.float64),
                self.clock,
                self.faces,
                EPSILON,
                decoder_binaries=self.binaries,
                profile='six',
            )
        self.assertEqual(
            {r['skip_reason'] for r in failure.exception.plan['candidates']}, {'incompatible_dtype'}
        )

    def test_the_default_profile_needs_no_decoder_binary(self):
        self.assertEqual(staged.DEFAULT_PROFILE, 'sparse')
        blob, plan = staged.select_staged_mesh(self.x, self.clock, self.faces, EPSILON)
        self.assertEqual(plan['profile'], 'sparse')
        self.assertEqual([r['label'] for r in plan['candidates']], list(staged.PROFILES['sparse']))
        self.assertTrue(all(r['status'] == 'pass' for r in plan['candidates']))
        self.assertEqual(plan['provided_decoder_families'], [])
        record = decode_archive(blob)
        everywhere = np.ones(self.x.shape[:2], bool)
        self.assertTrue(api.audit(self.x, record.positions, everywhere, EPSILON)['passed'])
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())

    def test_the_fast_profile_is_the_one_path_and_never_beats_the_default(self):
        default, _ = staged.select_staged_mesh(self.x, self.clock, self.faces, EPSILON)
        blob, plan = staged.select_staged_mesh(
            self.x, self.clock, self.faces, EPSILON, profile='fast'
        )
        self.assertEqual([r['label'] for r in plan['candidates']], [catalogue.FAST_PATH])
        self.assertEqual(plan['selected']['label'], catalogue.FAST_PATH)
        named, _ = staged.select_staged_mesh(
            self.x, self.clock, self.faces, EPSILON, candidates=[catalogue.FAST_PATH]
        )
        self.assertEqual(blob, named)
        self.assertGreaterEqual(len(blob), len(default))
        record = decode_archive(blob)
        everywhere = np.ones(self.x.shape[:2], bool)
        self.assertTrue(api.audit(self.x, record.positions, everywhere, EPSILON)['passed'])
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())

    def test_a_failing_pipeline_is_recorded_and_the_search_goes_on(self):
        calls = []

        def flaky(row, *args, **kwargs):
            calls.append(row['label'])
            if row['label'] == 'lattice+mdz':
                raise RuntimeError('this pipeline breaks')
            return original(row, *args, **kwargs)

        original = adapter.encode
        with mock.patch.object(adapter, 'encode', side_effect=flaky):
            _, plan, _ = self.select()
        self.assertEqual(calls, list(staged.PROFILES['six']))
        row = plan['candidates'][1]
        self.assertEqual((row['status'], row['complete_bytes']), ('failed', None))
        self.assertNotEqual(plan['selected']['label'], 'lattice+mdz')

    def test_a_passed_deadline_leaves_no_winner(self):
        with mock.patch.object(mdz, '_run', side_effect=AnyBoundMdz()):
            with self.assertRaises(staged.StagedSelectionTimeout) as stopped:
                staged.select_staged_mesh(
                    self.x,
                    self.clock,
                    self.faces,
                    EPSILON,
                    decoder_binaries=self.binaries,
                    wall_seconds=1e-9,
                )
        self.assertEqual(stopped.exception.plan['status'], 'timed-out')
        self.assertIsNone(stopped.exception.plan['selected'])

    def test_the_mesh_command_runs_pipelines_and_publishes_the_audited_winner(self):
        import io
        import json
        import sys

        from trajectory_agent import mesh

        folder = Path(self.temp.name)
        for name, array in (('x', self.x), ('t', self.clock), ('f', self.faces)):
            np.save(folder / (name + '.npy'), array)

        def run(output, *extra):
            args = ['compress', str(folder / 'x.npy'), '--triangles', str(folder / 'f.npy')]
            args += ['--times', str(folder / 't.npy'), '--epsilon', str(EPSILON)]
            args += ['-o', str(folder / output), '--wall-seconds', '120', *extra]
            with mock.patch('trajectory_codec.cli.set_limits'), mock.patch.object(
                mdz, '_run', side_effect=AnyBoundMdz()
            ), mock.patch.object(sys, 'stdout', io.StringIO()), mock.patch.object(
                sys, 'stderr', io.StringIO()
            ):
                return mesh.main(args)

        decoder = 'mdz=' + str(self.binary)
        self.assertEqual(run('a.trc', '--pipelines', 'six', '--decoder', decoder), 0)
        decision = json.loads((folder / 'a.run' / 'decision.json').read_text())
        self.assertEqual(decision['scope'], 'staged-mesh')
        self.assertEqual(len(decision['candidates']), 6)
        blob = (folder / 'a.trc').read_bytes()
        self.assertEqual(len(blob), decision['selected']['complete_bytes'])
        with mock.patch.object(mdz, '_run', side_effect=AnyBoundMdz()):
            record = decode_archive(blob, decoder_binaries=self.binaries)
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        # The decoder belongs to the pipelines, and the pipelines need it.
        self.assertEqual(run('b.trc', '--pipelines', 'six'), 2)
        self.assertEqual(run('c.trc', '--decoder', decoder), 2)
        self.assertFalse((folder / 'b.trc').exists() or (folder / 'c.trc').exists())
        # The sparse profile has no author row: it runs, and decodes, with no program at all.
        self.assertEqual(run('d.trc', '--pipelines', 'sparse', '--decoder', decoder), 2)
        self.assertEqual(run('e.trc', '--pipelines', 'sparse'), 0)
        decision = json.loads((folder / 'e.run' / 'decision.json').read_text())
        self.assertEqual(
            [row['status'] for row in decision['candidates']], ['pass'] * 2, decision['candidates']
        )
        record = decode_archive((folder / 'e.trc').read_bytes())
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        # The thorough list holds those two rows and two more, so it is never larger.
        self.assertEqual(run('h.trc', '--pipelines', 'sparse-thorough'), 0)
        thorough = json.loads((folder / 'h.run' / 'decision.json').read_text())
        self.assertEqual(
            [row['label'] for row in thorough['candidates']],
            list(staged.PROFILES['sparse-thorough']),
        )
        self.assertEqual([row['status'] for row in thorough['candidates']], ['pass'] * 4)
        self.assertLessEqual((folder / 'h.trc').stat().st_size, (folder / 'e.trc').stat().st_size)
        # It is what the command measures when nothing is named.
        self.assertEqual(run('f.trc'), 0)
        self.assertEqual((folder / 'f.trc').read_bytes(), (folder / 'e.trc').read_bytes())
        self.assertEqual(run('g.trc', '--profile', 'balanced', '--pipelines', 'sparse'), 2)
        self.assertLessEqual(
            float(np.hypot.reduce(record.positions.astype(np.float64) - self.x, axis=2).max()),
            EPSILON,
        )


if __name__ == '__main__':
    unittest.main()
