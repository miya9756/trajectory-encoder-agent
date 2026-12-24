"""``trajectory_agent.compress``: one call for every scope, the same bytes as the command line."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

import trajectory_agent
from trajectory_agent import decode, compress, entry, observed, staged_mesh
from trajectory_agent.main import compress_scope
from trajectory_common.budget import Budget
from tests.test_mdz_models import fixture as mesh_fixture
from tests.test_tiled_field import field as point_field

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    spec = importlib.util.spec_from_file_location(
        'entry_' + name, ROOT / 'scripts' / (name + '.py')
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worst(x, y, valid=None):
    """The largest Euclidean error over the visible samples."""
    distance = np.sqrt(((x.astype(np.float64) - y.astype(np.float64)) ** 2).sum(axis=-1))
    return float(distance[valid].max() if valid is not None else distance.max())


def has_webp():
    try:
        from PIL import features
    except ImportError:
        return False
    return bool(features.check('webp'))


class ScopeOfInputs(unittest.TestCase):
    def test_the_scope_is_chosen_as_the_command_line_chooses_it(self):
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder) / 'scene.4ever'
            scene.write_bytes(b'4EVER\0\0\0' + bytes(8))
            cases = [
                (dict(), [], 'trajectory'),
                (dict(triangles=1), ['--triangles', 'f.npy'], 'mesh'),
                (
                    dict(triangles=1, block_frames=8),
                    ['--triangles', 'f', '--block-frames', '8'],
                    'mesh-sequence',
                ),
                (dict(codec='temporal'), ['--codec', 'temporal'], 'mesh-sequence'),
                (dict(track_ids=1), ['--track-ids', 'i.npy'], 'observed-field'),
                (dict(labels=1), ['--organ-labels', 'l.npy'], 'observed-field'),
                (dict(decoders=1), ['--decoder', 'mdz=/bin/x'], 'observed-field'),
                (dict(candidates=1), ['--candidate', 'basis+sparse'], 'observed-field'),
                (dict(ply=1), ['--ply', 'p.ply'], 'splats'),
                (dict(triangles=1, ply=1), ['--triangles', 'f', '--ply', 'p'], 'splats'),
            ]
            for inputs, flags, scope in cases:
                with self.subTest(scope=scope, flags=flags):
                    self.assertEqual(entry.scope_of(np.zeros(1), **inputs), scope)
                    self.assertEqual(compress_scope(['x.npy'] + flags)[0], scope)
            self.assertEqual(entry.scope_of(str(scene)), 'primitives')
            self.assertEqual(entry.scope_of(scene.read_bytes()), 'primitives')
            self.assertEqual(compress_scope([str(scene)])[0], 'primitives')

    def test_the_package_exports_the_calls_without_loading_numerics(self):
        code = (
            'import sys, trajectory_agent\n'
            'assert callable(trajectory_agent.compress) and callable(trajectory_agent.decode)\n'
            "assert not any(n in sys.modules for n in ('numpy', 'scipy', 'zstandard'))\n"
        )
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIs(trajectory_agent.Result, entry.Result)


class PointFields(unittest.TestCase):
    def setUp(self):
        self.x, self.valid = point_field()

    def test_the_stream_has_the_bytes_of_the_command_line(self):
        result = compress(self.x, epsilon=0.01, valid=self.valid, profile='quick')
        self.assertEqual((result.scope, result.format), ('trajectory', 'trc-stream'))
        self.assertEqual(result.selector, 'trajectory_agent.selection.select_encoder')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.save(folder / 'x.npy', self.x)
            np.save(folder / 'v.npy', self.valid)
            env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            args = ['x.npy', '--valid', 'v.npy', '--epsilon', '0.01', '--profile', 'quick']
            run = subprocess.run(
                [sys.executable, '-m', 'trajectory_agent', 'compress', *args]
                + ['-o', 'cli.trc', '--output-dir', 'run'],
                cwd=folder,
                env=dict(env, PYTHONPATH=str(ROOT)),
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((folder / 'cli.trc').read_bytes(), result.data)
            summary = json.loads((folder / 'run' / 'summary.json').read_text())
            self.assertEqual(summary['max_error'], result.max_error)
            self.assertEqual(summary['method'], result.audit['method'])
        record = decode(result.data)
        self.assertLessEqual(worst(self.x, record.positions, self.valid), 0.01)
        self.assertTrue(np.array_equal(record.valid, self.valid))

    def test_a_deadline_ends_the_stream(self):
        late = Budget(256 << 20, time.monotonic() - 1, 1)
        with self.assertRaises(TimeoutError):
            compress(self.x, epsilon=0.01, valid=self.valid, profile='quick', budget=late)


class ObservedFields(unittest.TestCase):
    def setUp(self):
        self.x, self.valid = point_field()
        self.ids = (np.arange(len(self.x), dtype=np.uint64) * 3 + 7)[::-1].copy()

    def check(self, result, record):
        self.assertEqual(result.scope, 'observed-field')
        self.assertEqual(result.size, len(result.data))
        self.assertLessEqual(result.max_error, 0.01)
        self.assertLessEqual(worst(self.x, record.positions, self.valid), 0.01)
        self.assertTrue(np.array_equal(record.track_ids, self.ids))
        self.assertTrue(np.array_equal(record.valid, self.valid))

    def test_the_whole_field_is_one_selection(self):
        result = compress(self.x, epsilon=0.01, valid=self.valid, track_ids=self.ids)
        self.assertEqual(result.selector, 'trajectory_agent.observed.select_field_encoder')
        self.assertEqual(result.winner, result.plan['selected']['label'])
        self.assertEqual(result.audit, result.plan['selected']['independent_audit'])
        self.check(result, decode(result.data))

    def test_tile_options_or_a_large_field_choose_the_tiled_selector(self):
        options = dict(valid=self.valid, track_ids=self.ids, candidates=['native-delta'])
        result = compress(self.x, epsilon=0.01, tile_tracks=64, **options)
        self.assertEqual(result.selector, 'trajectory_agent.tiled_field.select_tiled_field')
        self.assertEqual(result.winner, 'native-delta x5')
        self.check(result, decode(result.data))
        with mock.patch.object(observed, 'MAX_TRACKS', 299):
            large = compress(self.x, epsilon=0.01, **options)
        self.assertEqual(large.selector, result.selector)
        whole = compress(self.x, epsilon=0.01, tiled=False, **options)
        self.assertEqual(whole.selector, 'trajectory_agent.observed.select_field_encoder')

    def test_the_budget_reaches_the_selector(self):
        budget = Budget.start(512 << 20, wall=60)
        original, calls = observed.select_field_encoder, []

        def select_field_encoder(*args, **options):
            calls.append(options)
            return original(*args, **options)

        with mock.patch.object(observed, 'select_field_encoder', select_field_encoder):
            result = compress(
                self.x, epsilon=0.01, valid=self.valid, track_ids=self.ids, budget=budget
            )
        (options,) = calls
        self.assertEqual(options['max_work_bytes'], 512 << 20)
        self.assertLessEqual(options['wall_seconds'], 60)
        # A larger workspace than the default changes nothing.
        default = compress(self.x, epsilon=0.01, valid=self.valid, track_ids=self.ids)
        self.assertEqual(result.data, default.data)


class Meshes(unittest.TestCase):
    def setUp(self):
        self.x, self.clock, self.faces = mesh_fixture()

    def check(self, result, epsilon=0.005):
        record = decode(result.data)
        self.assertLessEqual(result.max_error, epsilon)
        self.assertLessEqual(worst(self.x, record.positions), epsilon)
        self.assertTrue(np.array_equal(record.triangles, self.faces))
        self.assertTrue(np.array_equal(record.times, self.clock))
        return record

    def test_a_staged_profile_a_native_profile_and_the_tiles(self):
        options = dict(epsilon=0.005, triangles=self.faces, times=self.clock)
        staged = compress(self.x, **options)
        self.assertEqual(staged.selector, 'trajectory_agent.staged_mesh.select_staged_mesh')
        direct, _ = staged_mesh.select_staged_mesh(self.x, self.clock, self.faces, 0.005)
        self.assertEqual(staged.data, direct)
        self.check(staged)
        native = compress(self.x, profile='quick', **options)
        self.assertEqual(native.selector, 'trajectory_agent.mesh.select_mesh_encoder')
        self.check(native)
        tiled = compress(self.x, tile_tracks=6, candidates=['native-delta'], **options)
        self.assertEqual(tiled.selector, 'trajectory_agent.tiled_mesh.select_tiled_mesh')
        self.assertEqual(tiled.winner, 'native-delta x2')
        self.check(tiled)

    def test_a_long_sequence_is_written_in_blocks(self):
        result = compress(
            self.x, epsilon=0.005, triangles=self.faces, times=self.clock, block_frames=4
        )
        self.assertEqual((result.scope, result.format), ('mesh-sequence', 'mseq'))
        self.assertEqual(result.data[:8], b'MSEQ0001')
        self.assertEqual(result.winner, 'temporal x2')
        self.check(result)
        with tempfile.TemporaryDirectory() as folder:
            path = result.save(Path(folder) / 'sequence.mseq')
            self.assertEqual(path.read_bytes(), result.data)
            with self.assertRaises(FileExistsError):
                result.save(path)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ['sequence.mseq'])


class Budgets(unittest.TestCase):
    """A budget is a ceiling: above a selector's maximum it runs as that maximum."""

    def same_under(self, run, budgets=((256 << 20, 600), (1 << 30, 3600))):
        results = [run(Budget.start(work, wall=wall)) for work, wall in budgets]
        self.assertEqual(len({result.data for result in results}), 1)
        return results

    def test_every_scope_gives_the_same_file_under_a_small_and_a_large_budget(self):
        x, valid = point_field()
        ids = np.arange(len(x), dtype=np.uint64)
        fast = dict(epsilon=0.01, valid=valid, track_ids=ids, candidates=['native-delta'])
        # A whole field selects for at most two minutes.
        for result in self.same_under(lambda budget: compress(x, budget=budget, **fast)):
            self.assertLessEqual(result.limits['wall_seconds'], observed.MAX_WALL_SECONDS)
        # Tiles share the field's workspace: half for one tile, up to its cap.
        small, large = self.same_under(
            lambda budget: compress(x, tile_tracks=64, budget=budget, **fast)
        )
        self.assertEqual(small.plan['tile_work_bytes'], 128 << 20)
        self.assertEqual(large.plan['tile_work_bytes'], 256 << 20)
        mesh, clock, faces = mesh_fixture()
        options = dict(epsilon=0.005, triangles=faces, times=clock)
        self.same_under(
            lambda budget: compress(
                mesh, tile_tracks=6, candidates=['native-delta'], budget=budget, **options
            )
        )
        # The indexed sequence admits at most 256 MiB, and runs as that.
        for result in self.same_under(
            lambda budget: compress(mesh, block_frames=4, budget=budget, **options)
        ):
            self.assertEqual(result.limits['max_work_bytes'], 256 << 20)
        position, rotvec, _, times, ply = example('make_splat_example').scene(300, 20)
        self.same_under(
            lambda budget: compress(
                position,
                rotvec=rotvec,
                ply=ply,
                times=times,
                epsilon=dict(position=0.002, rotvec=0.004),
                allow_reorder=True,
                profile='fast',
                palette_entries=32,
                kmeans_iters=1,
                budget=budget,
            )
        )

    def test_without_a_budget_the_selector_keeps_its_defaults(self):
        x, valid = point_field()
        result = compress(x, epsilon=0.01, valid=valid, candidates=['native-delta'])
        self.assertEqual(result.limits, {})


class Scenes(unittest.TestCase):
    def test_a_gaussian_scene_reports_one_error_per_field(self):
        position, rotvec, _, times, ply = example('make_splat_example').scene(600, 64)
        epsilon = dict(position=0.002, rotvec=0.004)
        options = dict(profile='fast', palette_entries=32, kmeans_iters=1)
        with self.assertRaises(PermissionError):
            compress(position, rotvec=rotvec, ply=ply, epsilon=epsilon, **options)
        result = compress(
            position,
            rotvec=rotvec,
            ply=ply,
            times=times,
            epsilon=epsilon,
            allow_reorder=True,
            **options,
        )
        self.assertEqual(
            (result.scope, result.format, result.winner), ('splats', 'tgs', 'blocks30')
        )
        self.assertEqual(set(result.max_error), {'position', 'rotvec'})
        self.assertLessEqual(result.max_error['position'], 0.002)
        record = decode(result.data)
        self.assertLessEqual(worst(position, record.position), 0.002)

    @unittest.skipUnless(has_webp(), 'needs Pillow with WebP')
    def test_a_4ever_scene_from_bytes_or_a_path(self):
        source = example('make_primitive_example').scene(9000)
        options = dict(allow_reorder=True, palette_size=64, kmeans_iters=1, segment_frames=10)
        result = compress(source, **options)
        self.assertEqual(
            (result.scope, result.format, result.max_error), ('primitives', '4evs', None)
        )
        self.assertTrue(result.audit['header_identical'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scene.4ever'
            path.write_bytes(source)
            self.assertEqual(compress(path, **options).data, result.data)
        self.assertEqual(decode(result.data).count, 9000)
        with self.assertRaises(ValueError):
            compress(source, epsilon=0.1, **options)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.x, self.clock, self.faces = mesh_fixture()

    def test_an_option_the_selector_does_not_take_is_named_with_those_it_does(self):
        with self.assertRaises(TypeError) as caught:
            compress(self.x, epsilon=0.005, triangles=self.faces, pilot_tracks=8)
        message = str(caught.exception)
        self.assertIn('select_staged_mesh, which takes no pilot_tracks', message)
        self.assertIn('candidates, topology_storage', message)

    def test_inputs_of_another_scope_and_bad_bounds_are_refused(self):
        with self.assertRaises(TypeError):
            compress(self.x, epsilon=0.005, scope='trajectory', triangles=self.faces)
        with self.assertRaises(ValueError):
            compress(self.x, epsilon=0.005, triangles=self.faces, allow_reorder=True)
        for bound in (None, 0, -1, float('nan'), True):
            with self.subTest(epsilon=bound), self.assertRaises(ValueError):
                compress(self.x, epsilon=bound, triangles=self.faces)
        with self.assertRaises(ValueError):
            compress(self.x, epsilon=0.002, rotvec=self.x, ply={})
        with self.assertRaises(ValueError):
            compress(self.x, epsilon=0.005, scope='points')
        with self.assertRaises(TypeError):
            compress(self.x, epsilon=0.005, triangles=self.faces, budget=dict(work=1))


if __name__ == '__main__':
    unittest.main()
