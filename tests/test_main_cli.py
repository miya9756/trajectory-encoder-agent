"""The single command line routes every request to its workflow."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from trajectory_agent import main

ROOT = Path(__file__).resolve().parents[1]


class RouteTests(unittest.TestCase):
    def test_compress_scope_is_explicit_or_read_from_the_inputs(self):
        cases = [
            (['x.npy', '--epsilon', '0.1'], 'trajectory_agent.cli'),
            (['x.npy', '--triangles', 'f.npy'], 'trajectory_agent.mesh'),
            (
                ['x.npy', '--triangles', 'f.npy', '--block-frames', '64'],
                'trajectory_agent.mesh_sequence',
            ),
            (['x.npy', '--triangles=f.npy', '--codec=temporal'], 'trajectory_agent.mesh_sequence'),
            (['x.npy', '--track-ids', 'i.npy'], 'trajectory_agent.observed_cli'),
            (['x.npy', '--decoder', 'mdz=/bin/true'], 'trajectory_agent.observed_cli'),
            (['x.npy', '--scope', 'observed-field'], 'trajectory_agent.observed_cli'),
            (['x.npy', '--scope=mesh', '--triangles', 'f.npy'], 'trajectory_agent.mesh'),
        ]
        for arguments, module in cases:
            with self.subTest(arguments=arguments):
                got, rest = main.route(['compress'] + arguments)
                self.assertEqual(got, module)
                self.assertEqual(rest[0], 'compress')
                self.assertFalse(any(a.startswith('--scope') for a in rest))
        with self.assertRaises(ValueError):
            main.route(['compress', 'x.npy', '--scope', 'volume'])

    def test_decode_and_inspect_follow_the_file_magic(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {
                'a.mseq': (b'MSEQ0001' + b'\0' * 8, 'trajectory_agent.mesh_sequence'),
                'b.trc': (b'TRCSTREAM1\n' + b'{}', 'trajectory_codec.cli'),
                'c.trc': (b'TRCODEC1' + b'\0' * 8, 'trajectory_agent.archive_cli'),
                'd.trc': (b'TRCENV01' + b'\0' * 8, 'trajectory_agent.archive_cli'),
            }
            for name, (raw, module) in files.items():
                path = folder / name
                path.write_bytes(raw)
                with self.subTest(name=name):
                    self.assertEqual(main.route(['decode', str(path), '-o', 'out'])[0], module)
            self.assertEqual(
                main.route(['inspect', str(folder / 'a.mseq')])[0], 'trajectory_agent.mesh_sequence'
            )
            self.assertEqual(main.route(['inspect', 'x.npy'])[0], 'trajectory_agent.cli')

    def test_fixed_commands_and_unknown_ones(self):
        self.assertEqual(
            main.route(['capabilities', '--scope', 'mesh']),
            ('trajectory_agent.cli', ['capabilities', '--scope', 'mesh']),
        )
        self.assertEqual(main.route(['player', 'serve'])[0], 'trajectory_agent.player')
        self.assertEqual(main.route(['compact', 'a.trc'])[0], 'trajectory_agent.archive_cli')
        self.assertEqual(main.route(['frame', 'a.mseq'])[0], 'trajectory_agent.mesh_sequence')
        self.assertEqual(main.route([]), (None, []))
        with self.assertRaises(ValueError):
            main.route(['encode'])
        self.assertEqual(main.main(['encode']), 2)

    def test_one_console_entry_and_a_numerics_free_front_door(self):
        scripts = (ROOT / 'pyproject.toml').read_text().split('[project.scripts]')[1].split('[')[0]
        self.assertEqual(scripts.strip(), 'trajectory = "trajectory_agent.main:main"')
        code = (
            'import sys, trajectory_agent.main as m;'
            "assert m.main(['capabilities', '--scope', 'mesh']) in (0, None);"
            "assert 'numpy' not in sys.modules"
        )
        done = subprocess.run(
            [sys.executable, '-c', code], capture_output=True, text=True, timeout=20, cwd=ROOT
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('mesh/', done.stdout)


if __name__ == '__main__':
    unittest.main()
