"""File pipeline, C-order reconstruction and executable sequence CLI."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_agent import mesh_sequence as agent
from trajectory_codec.mesh.mesh_sequence import MeshSequenceReader

ROOT = Path(__file__).resolve().parents[1]


class MeshSequenceFileContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
        self.clock = np.r_[-0.0, np.cumsum(np.linspace(0.03, 0.08, 16))]
        self.faces = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
        self.X = np.stack(
            [vertices + np.array([t, t * t, 0.2 * t], np.float32) for t in self.clock], axis=1
        )
        self.input = self.root / 'X.npy'
        self.times = self.root / 'times.npy'
        self.triangles = self.root / 'faces.npy'
        np.save(self.input, self.X)
        np.save(self.times, self.clock)
        np.save(self.triangles, self.faces)
        self.output = self.root / 'sequence.mseq'

    def encode(self, **options):
        return agent.compress_file(
            self.input,
            self.output,
            triangles=self.triangles,
            times=self.times,
            epsilon=0.005,
            codec='delta',
            block_frames=8,
            **options,
        )

    def test_stream_file_and_scattered_decode_preserve_every_axis_clock_and_face(self):
        trace = self.root / 'trace.jsonl'
        result = self.encode(trace_path=trace)
        self.assertEqual(result['block_count'], 3)
        self.assertEqual(result['visible_samples'], 4 * 17)
        self.assertTrue(result['audit_passed'] and result['full_coverage'])
        self.assertEqual(result['complete_bytes'], self.output.stat().st_size)
        self.assertEqual(result['selection']['encoded_blocks'], 3)
        self.assertEqual(len(trace.read_text().splitlines()), 3)
        restored = self.root / 'restored.npy'
        agent.decode_file(self.output, restored)
        y = np.load(restored, allow_pickle=False)
        self.assertEqual(y.shape, self.X.shape)
        self.assertEqual(y.dtype, self.X.dtype)
        self.assertLessEqual(
            np.linalg.norm(y.astype(float) - self.X.astype(float), axis=2).max(), 0.005
        )
        self.assertEqual(
            np.load(restored.with_suffix('.times.npy')).tobytes(), self.clock.tobytes()
        )
        np.testing.assert_array_equal(np.load(restored.with_suffix('.triangles.npy')), self.faces)
        with MeshSequenceReader(self.output) as reader:
            for index in (0, 7, 8, 15, 16):
                np.testing.assert_array_equal(
                    reader.frame(index, agent.decode_mesh_block), y[:, index]
                )
            value = (self.clock[7] + self.clock[8]) / 2
            midpoint = reader.sample(value, agent.decode_mesh_block)
            expected = ((y[:, 7].astype(float) + y[:, 8].astype(float)) / 2).astype(y.dtype)
            np.testing.assert_array_equal(midpoint, expected)

    def test_float64_temporal_blocks_use_exact_source_dtype(self):
        self.X = self.X.astype(np.float64)
        np.save(self.input, self.X)
        result = agent.compress_file(
            self.input,
            self.output,
            triangles=self.triangles,
            times=self.times,
            epsilon=0.005,
            codec='temporal',
            block_frames=8,
        )
        self.assertEqual(result['source_dtype'], '<f8')
        with MeshSequenceReader(self.output) as reader:
            record = reader.decode_block(1, agent.decode_mesh_block)
            self.assertEqual(record.positions.dtype, self.X.dtype)
            self.assertLessEqual(
                np.linalg.norm(record.positions - self.X[:, 8:16], axis=2).max(), 0.005
            )

    def test_source_file_mutation_prevents_outer_publication(self):
        encode, decode = agent.block_codec('delta')

        def changed(X, clock, faces, epsilon, **options):
            result = encode(X, clock, faces, epsilon, **options)
            # The final input-file check must catch a mutation even after the
            # only source window has been read and fully audited in memory.
            with self.input.open('r+b') as handle:
                handle.seek(-4, 2)
                handle.write(np.array([123.0], np.float32).tobytes())
            return result

        from trajectory_common.npy_io import NpyReader

        # Full before/after hashes must also catch a write whose stat changes
        # are hidden by coarse timestamp granularity.
        with patch.object(agent, 'block_codec', return_value=(changed, decode)), patch.object(
            NpyReader, 'unchanged', return_value=None
        ):
            with self.assertRaisesRegex(ValueError, 'changed'):
                agent.compress_file(
                    self.input,
                    self.output,
                    triangles=self.triangles,
                    times=self.times,
                    epsilon=0.005,
                    codec='delta',
                    block_frames=17,
                )
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('.sequence.mseq-*')))

    def test_work_preflight_does_not_load_metadata_payload(self):
        from trajectory_common.npy_io import NpyReader

        with patch.object(
            NpyReader, 'read', side_effect=AssertionError('No payload before preflight')
        ):
            with self.assertRaises(MemoryError):
                self.encode(max_work_bytes=1 << 20)
        self.assertFalse(self.output.exists())

    def test_output_and_trace_collision_preserve_sources(self):
        before = self.input.read_bytes()
        for output, trace in (
            (self.input, None),
            (self.output, self.input),
            (self.output, self.output),
        ):
            with self.subTest(output=output, trace=trace), self.assertRaises(ValueError):
                agent.compress_file(
                    self.input,
                    output,
                    triangles=self.triangles,
                    times=self.times,
                    epsilon=0.005,
                    codec='delta',
                    trace_path=trace,
                )
        self.assertEqual(before, self.input.read_bytes())
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b'other owner')
        with self.assertRaises(ValueError):
            self.encode()
        self.assertEqual(self.output.read_bytes(), b'other owner')

    def test_decoded_disk_cap_precedes_writes(self):
        self.encode()
        out = self.root / 'too-large.npy'
        with self.assertRaises(MemoryError):
            agent.decode_file(self.output, out, max_output_bytes=1)
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob('.mesh-*')))

    def test_archive_and_summary_publication_roll_back_owned_links(self):
        summary = self.root / 'report.json'
        link = agent.os.link

        def raced(source, target):
            if Path(target) == summary:
                summary.write_bytes(b'other owner')
                raise FileExistsError('summary raced with another writer')
            return link(source, target)

        with patch.object(agent.os, 'link', side_effect=raced), self.assertRaises(FileExistsError):
            self.encode(summary_path=summary)
        self.assertFalse(self.output.exists())
        self.assertEqual(summary.read_bytes(), b'other owner')
        self.assertFalse(list(self.root.glob('.sequence.mseq-*')))
        self.assertFalse(list(self.root.glob('.sequence-summary-*')))

    def test_timeout_immediately_after_outer_link_creation_is_rolled_back(self):
        link = agent.os.link

        def interrupted(source, target):
            result = link(source, target)
            if Path(target) == self.output:
                raise TimeoutError('interrupted just after link creation')
            return result

        with patch.object(agent.os, 'link', side_effect=interrupted), self.assertRaises(
            TimeoutError
        ):
            self.encode()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('.sequence.mseq-*')))

    def test_invalid_block_plan_and_epsilon_reject_before_hashing_inputs(self):
        from trajectory_common.npy_io import NpyReader

        with patch.object(
            NpyReader, 'fingerprint', side_effect=AssertionError('No hash of invalid plan')
        ):
            for epsilon in (0.0, float('nan'), True):
                with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                    agent.compress_file(
                        self.input,
                        self.output,
                        triangles=self.triangles,
                        epsilon=epsilon,
                        codec='delta',
                    )
            np.save(self.input, np.zeros((4, 16385, 3), np.float32))
            with self.assertRaisesRegex((ValueError, MemoryError), 'block'):
                agent.compress_file(
                    self.input,
                    self.output,
                    triangles=self.triangles,
                    epsilon=0.005,
                    codec='delta',
                    block_frames=1,
                )

    def test_unknown_decoder_kind_and_missing_binary_are_explicit(self):
        from trajectory_codec import container

        packet = container.pack({}, dict(kind='untrusted.python.module'))
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            agent.decode_mesh_block(packet)
        for policy in ('mdz', 'mdz-joint', 'mdz-selector', 'pfpl'):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, 'binary'):
                agent.block_codec(policy)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, '-m', 'trajectory_agent.mesh_sequence', *map(str, args)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )

    def test_cli_inspect_frame_and_full_decode(self):
        self.encode()
        inspect = self.cli('inspect', self.output)
        self.assertEqual(inspect.returncode, 0, inspect.stderr)
        self.assertEqual(json.loads(inspect.stdout)['blocks'], 3)
        frame = self.root / 'frame.npy'
        command = self.cli('frame', self.output, '--index', 8, '-o', frame)
        self.assertEqual(command.returncode, 0, command.stderr)
        self.assertFalse(json.loads(command.stdout)['interpolated'])
        self.assertEqual(np.load(frame).shape, (4, 3))
        self.assertEqual(
            np.load(frame.with_suffix('.times.npy')).tobytes(), self.clock[8:9].tobytes()
        )
        full = self.root / 'cli.npy'
        command = self.cli('decode', self.output, '-o', full)
        self.assertEqual(command.returncode, 0, command.stderr)
        self.assertEqual(np.load(full).shape, self.X.shape)

    def test_cli_compress_summary_and_failure_are_retained(self):
        command = self.cli(
            'compress',
            self.input,
            '--triangles',
            self.triangles,
            '--times',
            self.times,
            '--codec',
            'delta',
            '--block-frames',
            8,
            '--epsilon',
            0.005,
            '-o',
            self.output,
        )
        self.assertEqual(command.returncode, 0, command.stderr)
        run = self.output.with_suffix('.run')
        self.assertTrue((run / 'summary.json').is_file())
        self.assertEqual(json.loads(command.stdout)['block_count'], 3)
        bad = self.root / 'bad.mseq'
        command = self.cli(
            'compress',
            self.input,
            '--triangles',
            self.triangles,
            '--codec',
            'delta',
            '--work-mib',
            1,
            '--epsilon',
            0.005,
            '-o',
            bad,
        )
        self.assertEqual(command.returncode, 1, command.stdout)
        self.assertFalse(bad.exists())
        self.assertTrue((bad.with_suffix('.run') / 'failure.json').is_file())


if __name__ == '__main__':
    unittest.main()
