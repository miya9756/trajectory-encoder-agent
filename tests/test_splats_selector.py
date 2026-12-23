"""Selection in the splats scope, its plan, the ``trajectory`` command line and the viewer's decoder."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from trajectory_agent import splats
from trajectory_agent.main import compress_scope, route
from trajectory_agent.splats import (
    SplatSelectionFailure,
    SplatSelectionTimeout,
    block_ranges,
    palette_size,
    select_splat_encoder,
)
from trajectory_codec.splats import archive, container
from trajectory_common import capabilities, catalogue
from trajectory_common.archive_registry import decoder_route

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'splat_example_selector', ROOT / 'scripts' / 'make_splat_example.py'
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)
EPSILON = dict(position=0.002, rotvec=0.004)
QUICK = dict(palette_entries=32, kmeans_iters=1)


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.position, cls.rotvec, _, cls.times, cls.ply = example.scene(600, 64)

    def select(self, **options):
        for key, value in QUICK.items():
            options.setdefault(key, value)
        return select_splat_encoder(
            self.position, self.rotvec, self.ply, dict(EPSILON), allow_reorder=True, **options
        )

    def test_reordering_needs_explicit_permission(self):
        for allow in (False, 'yes', 1):
            with self.assertRaises(PermissionError):
                select_splat_encoder(
                    self.position, self.rotvec, self.ply, dict(EPSILON), allow_reorder=allow
                )

    def test_balanced_measures_both_block_lengths_and_keeps_the_smallest(self):
        progress = []
        blob, plan = self.select(progress=progress.append)
        rows = plan['candidates']
        self.assertEqual([row['label'] for row in rows], ['blocks30', 'blocks60'])
        self.assertTrue(all(row['status'] == 'pass' for row in rows))
        smallest = min(rows, key=lambda row: row['complete_bytes'])
        self.assertEqual(plan['selected'], smallest['label'])
        self.assertEqual(plan['complete_bytes'], len(blob))
        self.assertEqual(plan['status'], 'selected')
        self.assertEqual([r['blocks'] for r in rows], [3, 2])
        self.assertTrue(any(s.get('stage') == 'field' for s in progress))
        index, _ = archive.read(blob)
        self.assertEqual(
            [[b['start'], b['stop']] for b in index['blocks']],
            [list(r) for r in block_ranges(64, int(smallest['label'][6:]))],
        )

    def test_failed_candidates_are_evidence_and_never_win(self):
        original = splats._field

        def broken(X, name, start, stop, *args, **kwargs):
            if stop - start < 30:
                raise ValueError('a broken field')
            return original(X, name, start, stop, *args, **kwargs)

        splats._field = broken
        try:
            blob, plan = self.select()
        finally:
            splats._field = original
        self.assertEqual(plan['candidates'][0]['status'], 'failed')
        self.assertEqual(plan['selected'], 'blocks60')
        self.assertEqual(plan['complete_bytes'], len(blob))
        splats._field = lambda *a, **k: (_ for _ in ()).throw(ValueError('always broken'))
        try:
            with self.assertRaises(SplatSelectionFailure) as caught:
                self.select(profile='fast')
        finally:
            splats._field = original
        self.assertEqual(caught.exception.plan['status'], 'failed')
        self.assertIsNone(caught.exception.plan['selected'])

    def test_limits_are_checked_before_work_and_a_deadline_returns_the_plan(self):
        with self.assertRaises(ValueError):
            self.select(max_work_bytes=1)
        with self.assertRaises(SplatSelectionTimeout) as caught:
            self.select(wall_seconds=0.001)
        self.assertEqual(caught.exception.plan['status'], 'timed-out')
        with self.assertRaises(ValueError):
            self.select(candidates=['delta'])
        with self.assertRaises(ValueError):
            select_splat_encoder(
                self.position, self.rotvec[:, :10], self.ply, dict(EPSILON), allow_reorder=True
            )
        with self.assertRaises(ValueError):
            select_splat_encoder(
                self.position,
                self.rotvec,
                self.ply,
                dict(position=0.0, rotvec=0.1),
                allow_reorder=True,
            )

    def test_the_default_palette_grows_with_the_rows(self):
        self.assertEqual(
            [palette_size(n) for n in (10, 6000, 29000, 64000, 200000)],
            [256, 256, 1024, 2048, 4096],
        )


class Tables(unittest.TestCase):
    def test_scope_appears_in_every_static_table(self):
        self.assertEqual(catalogue.DEFAULT_PROFILES['splats'], 'balanced')
        self.assertEqual(catalogue.PROFILES['splats']['fast'], ('blocks30',))
        self.assertEqual(
            catalogue.PROFILES['splats']['thorough'], ('blocks15', 'blocks30', 'blocks60')
        )
        card = capabilities.describe_capability('splats/sequence-tgs')
        self.assertEqual(card['profile_members']['balanced'], ['blocks30', 'blocks60'])
        self.assertEqual(card['contract_id'], 'splats-gaussian-sequence-bounded-motion-v1')
        found = capabilities.list_capabilities(scope='splats')
        self.assertEqual([x['id'] for x in found], ['splats/sequence-tgs'])
        route_ = decoder_route(dict(kind=container.KIND))
        self.assertEqual(
            (route_.module, route_.entrypoint, route_.record_scope),
            ('trajectory_codec.splats.archive', 'decode_archive', 'splats'),
        )

    def test_files_choose_the_workflow_by_their_magic(self):
        with tempfile.TemporaryDirectory() as name:
            scene = Path(name) / 'scene.tgs'
            scene.write_bytes(container.MAGIC + bytes(64))
            self.assertEqual(compress_scope(['fields', '--ply', 'x.ply'])[0], 'splats')
            self.assertEqual(
                route(['compress', 'fields', '--ply', 'x.ply'])[0], 'trajectory_agent.splats_cli'
            )
            for command in ('decode', 'inspect'):
                self.assertEqual(route([command, str(scene)])[0], 'trajectory_agent.splats_cli')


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
            example.write(work / 'example', rows=500, frames=16)
            fields, ply = work / 'example' / 'fields', work / 'example' / 'point_cloud.ply'
            common = ['--epsilon-position', '0.002', '--epsilon-rotvec', '0.004']
            common += ['--palette-size', '32', '--kmeans-iters', '1', '--profile', 'fast']

            refused = trajectory('compress', fields, '--ply', ply, '-o', work / 'no.tgs', *common)
            self.assertEqual(refused.returncode, 1)
            self.assertFalse((work / 'no.tgs').exists())

            done = trajectory(
                'compress',
                fields,
                '--ply',
                ply,
                '--allow-reorder',
                '-o',
                work / 'scene.tgs',
                *common,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            summary = json.loads(done.stdout)
            self.assertEqual(summary['status'], 'pass')
            self.assertEqual(summary['rows'], 500)
            plan = json.loads((work / 'scene.tgs.run' / 'decision.json').read_text())
            self.assertEqual(plan['selected'], 'blocks30')

            shown = trajectory('inspect', work / 'scene.tgs')
            self.assertEqual(shown.returncode, 0, shown.stderr)
            described = json.loads(shown.stdout)
            self.assertEqual(described['storage']['total'], (work / 'scene.tgs').stat().st_size)

            decoded = trajectory('decode', work / 'scene.tgs', '-o', work / 'decoded')
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            position = np.load(work / 'decoded' / 'position.npy')
            source = np.load(fields / 'position.npy')
            self.assertLessEqual(
                float(np.linalg.norm(position.astype(np.float64) - source, axis=-1).max()), 0.002
            )
            again = trajectory('decode', work / 'scene.tgs', '-o', work / 'decoded')
            self.assertNotEqual(again.returncode, 0)

    def test_a_scale_field_needs_its_bound_and_decodes_to_scale_npy(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            example.write(work / 'example', rows=400, frames=12, scale=True)
            fields, ply = work / 'example' / 'fields', work / 'example' / 'point_cloud.ply'
            common = ['--ply', ply, '--allow-reorder', '--epsilon-position', '0.002']
            common += ['--epsilon-rotvec', '0.004', '--palette-size', '32', '--profile', 'fast']
            missing = trajectory('compress', fields, '-o', work / 'no.tgs', *common)
            self.assertEqual(missing.returncode, 1)
            self.assertIn('--epsilon-scale', missing.stderr)
            done = trajectory(
                'compress', fields, '-o', work / 'scene.tgs', '--epsilon-scale', '0.0005', *common
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(json.loads(done.stdout)['scale']['passed'])
            decoded = trajectory('decode', work / 'scene.tgs', '-o', work / 'decoded')
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            scale = np.load(work / 'decoded' / 'scale.npy')
            source = np.load(fields / 'scale.npy')
            self.assertLessEqual(
                float(np.linalg.norm(scale.astype(np.float64) - source, axis=-1).max()), 0.0005
            )

    def test_sh_over_time_moves_the_dc_holds_the_rest_and_decodes_to_dc_npy(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            example.write(work / 'example', rows=400, frames=12, sh=True)
            fields, ply = work / 'example' / 'fields', work / 'example' / 'point_cloud.ply'
            common = ['--ply', ply, '--allow-reorder', '--epsilon-position', '0.002']
            common += ['--epsilon-rotvec', '0.004', '--palette-size', '32', '--profile', 'fast']
            missing = trajectory('compress', fields, '-o', work / 'no.tgs', *common)
            self.assertEqual(missing.returncode, 1)
            self.assertIn('--epsilon-dc', missing.stderr)
            done = trajectory(
                'compress', fields, '-o', work / 'scene.tgs', '--epsilon-dc', '0.02', *common
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            summary = json.loads(done.stdout)
            self.assertTrue(summary['dc']['passed'])
            sh = np.load(fields / 'sh.npy')
            mean = sh[:, :, 1:, :].astype(np.float64).mean(axis=1)
            away = np.abs(sh[:, :, 1:, :] - mean[:, None])
            self.assertAlmostEqual(summary['sh_held']['rest_max_departure'], float(away.max()), 6)
            decoded = trajectory('decode', work / 'scene.tgs', '-o', work / 'decoded')
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            dc = np.load(work / 'decoded' / 'dc.npy')
            self.assertLessEqual(
                float(np.linalg.norm(dc.astype(np.float64) - sh[:, :, 0, :], axis=-1).max()), 0.02
            )
            self.assertNotIn('dc', np.load(work / 'decoded' / 'appearance.npz').files)


VIEWER = os.environ.get('TEA_SPLAT_VIEWER_DIR')
CHECK = r"""
import fs from 'node:fs';
const [viewer, file, dir] = process.argv.slice(2);
const { decodeTile, evalAll, fieldTiles } = await import(viewer + '/src/tea.js');
const buf = new Uint8Array(fs.readFileSync(file));
const len = new DataView(buf.buffer).getUint32(12, true);
const index = JSON.parse(new TextDecoder().decode(buf.subarray(16, 16 + len)));
const data = 16 + len, parts = Object.fromEntries(index.parts.map((p) => [p.name, p]));
const M = index.rows - index.static_rows;
let words = 0, differing = 0;
index.blocks.forEach((block, b) => {
  for (const name of Object.keys(index.epsilon)) {
    const p = parts[block[name]], T = block.stop - block.start;
    const tiles = fieldTiles(buf.subarray(data + p.offset, data + p.offset + p.length), name, block.start, block.stop, M, index.epsilon[name]);
    const expect = new Uint32Array(fs.readFileSync(`${dir}/${b}.${name}.f32`).buffer.slice(0));
    let row = 0;
    for (const tile of tiles) {
      const got = new Uint32Array(evalAll(decodeTile(tile.bytes, tile.count, T, index.epsilon[name])).buffer);
      const want = expect.subarray(row * T * 3, (row + tile.count) * T * 3);
      for (let i = 0; i < got.length; i++) if (got[i] !== want[i]) differing++;
      words += got.length; row += tile.count;
    }
  }
});
console.log(JSON.stringify({ words, differing }));
"""


@unittest.skipUnless(
    VIEWER and shutil.which('node'), 'TEA_SPLAT_VIEWER_DIR and node name the viewer'
)
class ViewerDecoder(unittest.TestCase):
    def test_the_viewer_forms_every_sample_bit_for_bit(self):
        position, rotvec, _, _, ply = example.scene(15000, 20)
        sh = example.sh_field(ply, 20)
        blob, _ = select_splat_encoder(
            position,
            rotvec,
            ply,
            dict(EPSILON, scale=0.0005, dc=0.02),
            scale=example.scale_field(ply, 20),
            dc=np.ascontiguousarray(sh[:, :, 0, :]),
            rest=sh[:, :, 1:, :].mean(axis=1).transpose(0, 2, 1).astype(np.float32),
            allow_reorder=True,
            profile='fast',
            **QUICK,
        )
        index, start = archive.read(blob)
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            (work / 'scene.tgs').write_bytes(blob)
            expected = 0
            for b, (block, decoded) in enumerate(archive.iter_blocks(blob, index, start)):
                for field, values in decoded.items():
                    values.astype('<f4').tofile(work / ('%d.%s.f32' % (b, field)))
                    expected += values.size
            (work / 'check.mjs').write_text(CHECK)
            run = subprocess.run(
                [
                    'node',
                    str(work / 'check.mjs'),
                    str(Path(VIEWER).resolve()),
                    str(work / 'scene.tgs'),
                    str(work),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(run.stdout)
            self.assertEqual(result, dict(words=expected, differing=0))


if __name__ == '__main__':
    unittest.main()
