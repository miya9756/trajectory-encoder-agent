"""Tiny raw-archive CLI transactions; no fitter, JIT or author executable."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import archive_cli
from trajectory_codec import api, archive_envelope, container, observed_archive


class ArchiveCLIContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.clock = np.array([0.0, 0.1, 0.3, 0.8, 1.0], np.float64)
        self.X = (np.arange(4 * 5 * 3).reshape(4, 5, 3) / 20).astype(np.float32)
        self.mask = np.ones((4, 5), bool)
        self.mask[1, :2] = False
        self.mask[2, 2:4] = False
        self.ids = np.array([40, 3, 17, 2], np.uint32)
        self.labels = np.array([1, 1, 2, 2], np.uint32)
        self.source = self.folder / 'input.trc'
        self.source.write_bytes(api.encode(self.X, self.clock, self.mask, 0.01, method='raw'))

    def cli(self, *args, success=True):
        result = subprocess.run(
            [
                sys.executable,
                '-m',
                'trajectory_agent.archive_cli',
                *map(str, args),
                '--wall-seconds',
                '5',
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr + '\n' + result.stdout)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse(list(self.folder.glob('.trajectory-archive-*')))
        return result

    def test_decode_raw_writes_only_existing_fields_and_explicit_no_source_audit(self):
        target = self.folder / 'decoded'
        summary = self.cli('decode', self.source, '--output-dir', target)
        self.assertEqual(
            set(p.name for p in target.iterdir()),
            {'X.npy', 'times.npy', 'valid.npy', 'metadata.json'},
        )
        x = np.load(target / 'X.npy', allow_pickle=False)
        np.testing.assert_array_equal(x[self.mask], self.X[self.mask])
        self.assertTrue(np.isnan(x[~self.mask]).all())
        np.testing.assert_array_equal(np.load(target / 'times.npy', allow_pickle=False), self.clock)
        np.testing.assert_array_equal(np.load(target / 'valid.npy', allow_pickle=False), self.mask)
        metadata = json.loads((target / 'metadata.json').read_text())
        self.assertFalse(metadata['original_source_error_reaudited'])
        self.assertFalse(summary['original_source_error_reaudited'])
        self.assertNotIn('full_coverage', metadata)
        self.assertEqual(metadata['actual_worker_limits']['stage'], 'before-numerical-imports')
        self.assertLessEqual(metadata['actual_worker_limits']['address_space_bytes'][1], 768 << 20)
        self.assertEqual(len(metadata['actual_worker_limits']['affinity']), 1)
        self.assertEqual(
            set(metadata['actual_worker_limits']['thread_environment'].values()), {'1'}
        )
        for field in metadata['decoded_fields'].values():
            path = target / field['file']
            self.assertEqual(path.stat().st_size, field['file_bytes'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), field['sha256'])
        self.assertFalse(list(self.folder.glob('.trajectory-archive-*')))

    def test_compact_exact_bytes_and_observed_decode_retains_ids_organs_gaps(self):
        blob, _ = observed_archive.encode_candidate(
            self.X,
            self.clock,
            self.mask,
            0.01,
            method='raw',
            track_ids=self.ids,
            organ_labels=self.labels,
        )
        self.source.write_bytes(blob)
        target = self.folder / 'compact.trc'
        summary = self.cli('compact', self.source, '-o', target)
        self.assertEqual(archive_envelope.unwrap(target.read_bytes()), blob)
        self.assertTrue(summary['exact_inner_bytes_preserved'])
        self.assertFalse(summary['original_source_error_reaudited'])
        self.assertEqual(summary['inner_sha256'], hashlib.sha256(blob).hexdigest())
        decoded = self.folder / 'observed'
        self.cli('decode', target, '--output-dir', decoded)
        np.testing.assert_array_equal(
            np.load(decoded / 'track_ids.npy', allow_pickle=False), self.ids
        )
        np.testing.assert_array_equal(
            np.load(decoded / 'organ_labels.npy', allow_pickle=False), self.labels
        )
        np.testing.assert_array_equal(np.load(decoded / 'valid.npy', allow_pickle=False), self.mask)
        self.assertFalse((decoded / 'triangles.npy').exists())
        self.assertEqual(self.source.read_bytes(), blob)

    def test_existing_outputs_symlinks_and_input_collision_never_clobber(self):
        directory = self.folder / 'existing'
        directory.mkdir()
        marker = directory / 'keep'
        marker.write_bytes(b'untouched')
        self.cli('decode', self.source, '--output-dir', directory, success=False)
        self.assertEqual(marker.read_bytes(), b'untouched')
        original = self.source.read_bytes()
        self.cli('compact', self.source, '-o', self.source, success=False)
        self.assertEqual(self.source.read_bytes(), original)
        output = self.folder / 'existing.trc'
        output.write_bytes(b'keep')
        self.cli('compact', self.source, '-o', output, success=False)
        self.assertEqual(output.read_bytes(), b'keep')
        link = self.folder / 'link.trc'
        link.symlink_to(self.source)
        self.cli('decode', link, '--output-dir', self.folder / 'symlink-input', success=False)
        broken = self.folder / 'broken'
        broken.symlink_to(self.folder / 'missing')
        self.cli('decode', self.source, '--output-dir', broken, success=False)
        self.assertTrue(broken.is_symlink())

    def test_worker_errors_missing_dependencies_and_tiny_budget_clean_all_partials(self):
        for index, raw in enumerate(
            (
                b'not an archive',
                b'TRCSTREAM1\nold stream',
                b'MSEQ0001indexed',
                b'BTRJ0001browser',
                container.pack({}, dict(schema=1, kind='mdz-mesh-reference'), compression='none'),
            )
        ):
            source = self.folder / f'bad{index}.trc'
            source.write_bytes(raw)
            target = self.folder / f'failed{index}'
            failed = self.cli('decode', source, '--output-dir', target, success=False)
            if raw.startswith(b'TRCSTREAM1'):
                self.assertIn('trajectory-codec decode', failed.stderr)
            elif raw.startswith(b'MSEQ0001'):
                self.assertIn('trajectory-mesh-sequence decode', failed.stderr)
            self.assertFalse(target.exists())
        target = self.folder / 'budget'
        self.cli('decode', self.source, '--output-dir', target, '--work-mib', '1', success=False)
        self.assertFalse(target.exists())

    def test_oversized_sparse_input_and_expired_deadline_publish_nothing(self):
        large = self.folder / 'large.trc'
        with large.open('wb') as handle:
            handle.truncate((64 << 20) + 1)
        target = self.folder / 'large-output'
        self.cli('decode', large, '--output-dir', target, success=False)
        self.assertFalse(target.exists())
        result = subprocess.run(
            [
                sys.executable,
                '-m',
                'trajectory_agent.archive_cli',
                'decode',
                str(self.source),
                '--output-dir',
                str(self.folder / 'timed-out'),
                '--wall-seconds',
                '.00001',
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.folder / 'timed-out').exists())
        self.assertFalse(list(self.folder.glob('.trajectory-archive-*')))

    def test_parser_rejects_nonfinite_or_raised_caps_and_duplicate_decoder_family(self):
        for flag, value in (
            ('--wall-seconds', 'nan'),
            ('--wall-seconds', 'inf'),
            ('--wall-seconds', '91'),
            ('--memory-mib', '769'),
            ('--cpu-seconds', '91'),
            ('--work-mib', '257'),
            ('--disk-mib', '257'),
            ('--decoder', 'unknown=/path'),
        ):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    archive_cli.parser().parse_args(
                        [
                            'decode',
                            str(self.source),
                            '--output-dir',
                            str(self.folder / 'invalid'),
                            flag,
                            value,
                        ]
                    )
        failed = self.cli(
            'decode',
            self.source,
            '--output-dir',
            self.folder / 'duplicate',
            '--decoder',
            f'mdz={self.source}',
            '--decoder',
            f'mdz={self.source}',
            success=False,
        )
        self.assertIn('supplied only once', failed.stderr)

    def test_atomic_directory_publication_refuses_a_racing_existing_empty_directory(self):
        staged = self.folder / 'staged'
        staged.mkdir()
        (staged / 'data').write_bytes(b'new')
        target = self.folder / 'racing'
        target.mkdir()
        with self.assertRaises(FileExistsError):
            archive_cli._publish_directory(staged, target)
        self.assertTrue(staged.is_dir())
        self.assertEqual(list(target.iterdir()), [])

    def test_live_disk_monitor_tolerates_disappearing_scratch_but_final_check_is_strict(self):
        scratch = self.folder / 'scratch'
        scratch.mkdir()
        vanished = scratch / 'ephemeral'
        vanished.write_bytes(b'temporary')
        original = Path.lstat

        def disappearing(path, *args, **kwargs):
            if path == vanished:
                raise FileNotFoundError('Author scratch disappeared')
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, 'lstat', new=disappearing):
            self.assertEqual(archive_cli._directory_bytes(scratch, live=True), 0)
            with self.assertRaises(FileNotFoundError):
                archive_cli._directory_bytes(scratch)
        (scratch / 'unsafe').symlink_to(self.source)
        with self.assertRaises(ValueError):
            archive_cli._directory_bytes(scratch, live=True)

    def test_streamed_npy_writer_preserves_noncontiguous_dtype_and_values(self):
        value = np.arange(60, dtype='>f8').reshape(3, 4, 5).transpose(1, 0, 2)
        path = self.folder / 'exact.npy'
        descriptor = archive_cli._array(path, value, archive_cli._Disk(1 << 20))
        restored = np.load(path, allow_pickle=False)
        self.assertEqual(restored.dtype, value.dtype)
        np.testing.assert_array_equal(restored, value)
        self.assertEqual(descriptor['file_bytes'], path.stat().st_size)

    def test_cli_import_stays_stdlib_only_and_console_entry_is_registered(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                'import sys; import trajectory_agent.archive_cli; assert "numpy" not in sys.modules; assert "scipy" not in sys.modules',
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        root = Path(__file__).resolve().parents[1]
        self.assertIn(
            'trajectory-archive = "trajectory_agent.archive_cli:main"',
            (root / 'pyproject.toml').read_text(),
        )


if __name__ == '__main__':
    unittest.main()
