"""Selection in the primitives scope, its plan and the ``trajectory`` command line."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from trajectory_agent import candidates as adapter
from trajectory_agent.main import compress_scope, route
from trajectory_agent.primitives import (
    PrimitiveSelectionFailure,
    PrimitiveSelectionTimeout,
    select_primitive_encoder,
)
from trajectory_codec.primitives import stream_archive
from trajectory_common import capabilities, catalogue
from trajectory_common.archive_registry import decoder_route

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'primitive_example_selector', ROOT / 'scripts' / 'make_primitive_example.py'
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)
QUICK = dict(palette_size=64, kmeans_iters=1, segment_frames=10)


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = example.scene(9000)

    def test_reordering_needs_explicit_permission(self):
        with self.assertRaises(PermissionError):
            select_primitive_encoder(self.source, **QUICK)
        with self.assertRaises(PermissionError):
            select_primitive_encoder(self.source, allow_reorder='yes', **QUICK)

    def test_thorough_measures_both_orders_and_keeps_the_smallest_audited_archive(self):
        progress = []
        blob, plan = select_primitive_encoder(
            self.source,
            allow_reorder=True,
            profile='thorough',
            progress=progress.append,
            **QUICK,
        )
        rows = plan['candidates']
        self.assertEqual([row['label'] for row in rows], ['morton', 'morton+plas'])
        self.assertTrue(all(row['status'] == 'pass' for row in rows))
        smallest = min(rows, key=lambda row: row['complete_bytes'])
        self.assertEqual(plan['selected']['label'], smallest['label'])
        self.assertEqual(plan['selected']['complete_bytes'], len(blob))
        self.assertEqual(plan['status'], 'selected')
        self.assertTrue(plan['source_code_unchanged'])
        self.assertEqual(plan['contract_id'], 'primitives-fever4d-exact-geometry-v1')
        self.assertEqual(plan['shared']['palette_entries'], 64)
        self.assertIn('shared', {snapshot['stage'] for snapshot in progress})
        json.dumps(plan, allow_nan=False)
        record = stream_archive.decode_archive(blob)
        self.assertEqual(record.count, 9000)

    def test_a_position_bound_selects_under_its_own_contract(self):
        blob, plan = select_primitive_encoder(
            self.source,
            allow_reorder=True,
            position_bound=0.25,
            position_bound_unit='smallest-axis',
            **QUICK,
        )
        self.assertEqual(plan['contract_id'], 'primitives-fever4d-bounded-centres-v1')
        self.assertEqual(plan['options']['position_bound'], 0.25)
        self.assertEqual(plan['options']['position_bound_unit'], 'smallest-axis')
        self.assertIn('within 0.25 times the smallest', plan['contract']['geometry'])
        positions = plan['selected']['audit']['positions']
        self.assertGreater(positions['moved_primitives'], 0)
        self.assertLessEqual(positions['max_error_over_limit'], 1.0)
        json.dumps(plan, allow_nan=False)
        _, exact = select_primitive_encoder(self.source, allow_reorder=True, **QUICK)
        self.assertIsNone(exact['options']['position_bound'])
        self.assertIsNone(exact['selected']['audit']['positions'])
        self.assertLess(len(blob), exact['selected']['complete_bytes'])
        with self.assertRaises(ValueError):
            select_primitive_encoder(
                self.source, allow_reorder=True, position_bound=float('nan'), **QUICK
            )

    def test_failed_candidates_are_evidence_and_never_win(self):
        original = adapter.encode

        def broken(row, *args, **kwargs):
            if row['label'] == 'morton':
                return b'4EVS\0\0\0\0broken', dict(permutation=None)
            return original(row, *args, **kwargs)

        adapter.encode = broken
        try:
            with self.assertRaises(PrimitiveSelectionFailure) as caught:
                select_primitive_encoder(self.source, allow_reorder=True, **QUICK)
        finally:
            adapter.encode = original
        plan = caught.exception.plan
        self.assertEqual(plan['status'], 'failed')
        self.assertEqual(plan['candidates'][0]['status'], 'failed')
        self.assertIsNone(plan['selected'])

    def test_limits_are_checked_before_work_and_a_deadline_returns_the_plan(self):
        with self.assertRaises(MemoryError):
            select_primitive_encoder(
                self.source, allow_reorder=True, max_work_bytes=1 << 20, **QUICK
            )
        with self.assertRaises(PrimitiveSelectionTimeout) as caught:
            select_primitive_encoder(self.source, allow_reorder=True, wall_seconds=0.001, **QUICK)
        self.assertEqual(caught.exception.plan['status'], 'timed-out')
        with self.assertRaises(ValueError):
            select_primitive_encoder(self.source, allow_reorder=True, candidates=['delta'])
        with self.assertRaises(ValueError):
            select_primitive_encoder(b'not a scene', allow_reorder=True, **QUICK)


class Tables(unittest.TestCase):
    def test_scope_appears_in_every_static_table(self):
        self.assertEqual(catalogue.DEFAULT_PROFILES['primitives'], 'fast')
        self.assertEqual(catalogue.PROFILES['primitives']['fast'], ('morton',))
        card = capabilities.describe_capability('primitives/stream-4evs')
        self.assertEqual(card['profile_members']['thorough'], ['morton', 'morton+plas'])
        route_ = decoder_route(dict(kind=stream_archive.KIND))
        self.assertEqual(
            (route_.module, route_.entrypoint, route_.record_scope),
            ('trajectory_codec.primitives.stream_archive', 'decode_archive', 'primitives'),
        )

    def test_files_choose_the_workflow_by_their_magic(self):
        with tempfile.TemporaryDirectory() as name:
            scene = Path(name) / 'scene.4ever'
            scene.write_bytes(b'4EVER\0\0\0' + bytes(64))
            archive = Path(name) / 'scene.4evs'
            archive.write_bytes(b'4EVS\0\0\0\0' + bytes(64))
            self.assertEqual(compress_scope([str(scene), '-o', 'x.4evs'])[0], 'primitives')
            self.assertEqual(route(['compress', str(scene)])[0], 'trajectory_agent.primitives_cli')
            for command in ('decode', 'inspect'):
                for path in (scene, archive):
                    self.assertEqual(
                        route([command, str(path)])[0], 'trajectory_agent.primitives_cli'
                    )


def trajectory(*arguments):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return subprocess.run(
        [sys.executable, '-m', 'trajectory_agent', *map(str, arguments)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


class CommandLine(unittest.TestCase):
    def test_compress_decode_and_inspect(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            made = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / 'scripts/make_primitive_example.py'),
                    '--output-dir',
                    str(work / 'example'),
                    '--primitives',
                    '6000',
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(made.returncode, 0, made.stderr)
            scene = work / 'example' / 'scene.4ever'
            quick = ['--palette-size', '64', '--kmeans-iters', '1', '--segment-frames', '10']

            refused = trajectory('compress', scene, '-o', work / 'refused.4evs', *quick)
            self.assertEqual(refused.returncode, 1)
            self.assertIn('allow reordering', refused.stderr)
            self.assertFalse((work / 'refused.4evs').exists())

            done = trajectory(
                'compress', scene, '--allow-reorder', '-o', work / 'scene.4evs', *quick
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            summary = json.loads(done.stdout)
            self.assertEqual(summary['status'], 'pass')
            self.assertEqual(summary['primitives'], 6000)
            run = work / 'scene.4evs.run'
            plan = json.loads((run / 'decision.json').read_text())
            self.assertEqual(plan['selected']['label'], 'morton')
            self.assertTrue((run / 'summary.json').is_file())

            again = trajectory(
                'compress', scene, '--allow-reorder', '-o', work / 'scene.4evs', *quick
            )
            self.assertEqual(again.returncode, 1)
            self.assertIn('must be new', again.stderr)

            unit_alone = trajectory(
                'compress',
                scene,
                '--allow-reorder',
                '--position-bound-unit',
                'scene',
                '-o',
                work / 'unit.4evs',
                *quick,
            )
            self.assertEqual(unit_alone.returncode, 1)
            self.assertIn('needs --position-bound', unit_alone.stderr)
            bounded = trajectory(
                'compress',
                scene,
                '--allow-reorder',
                '--position-bound',
                '0.002',
                '-o',
                work / 'bounded.4evs',
                *quick,
            )
            self.assertEqual(bounded.returncode, 0, bounded.stderr)
            summary = json.loads(bounded.stdout)
            self.assertEqual(summary['contract_id'], 'primitives-fever4d-bounded-centres-v1')
            self.assertEqual(summary['positions']['unit'], 'scene')
            self.assertLessEqual(summary['positions']['max_error'], 0.002)

            decoded = trajectory('decode', work / 'scene.4evs', '-o', work / 'decoded.4ever')
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            self.assertEqual((work / 'decoded.4ever').stat().st_size, scene.stat().st_size)
            for path, kind in ((work / 'scene.4evs', '4evs'), (work / 'decoded.4ever', '4ever')):
                shown = trajectory('inspect', path)
                self.assertEqual(shown.returncode, 0, shown.stderr)
                self.assertEqual(json.loads(shown.stdout)['format'], kind)


if __name__ == '__main__':
    unittest.main()
