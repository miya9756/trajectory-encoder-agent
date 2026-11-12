"""Bounded metadata helpers; no codecs, source fields or GPU work."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from trajectory_common import source_inventory, study_runtime as runtime


class StudyRuntimeTests(unittest.TestCase):
    def test_import_does_not_load_numerical_or_author_backends(self):
        code = "import sys;import trajectory_common.study_runtime,trajectory_common.source_inventory,trajectory_common.mesh_policies;assert not any(x in sys.modules for x in ('numpy','scipy','numba','torch','trajectory_codec'))"
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=5)

    def test_cleanup_race_tolerated_but_permission_links_and_extent_not_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'stable').write_bytes(b'abc')

            def walk(path, **kwargs):
                self.assertFalse(kwargs['followlinks'])
                yield str(root), ['vanished'], ['stable', 'vanished-file']
                kwargs['onerror'](FileNotFoundError('Concurrent scratch cleanup'))

            with mock.patch.object(runtime.os, 'walk', side_effect=walk):
                self.assertEqual(runtime.disk_bytes(root), 3)
                self.assertEqual(runtime.disk_inventory(root), dict(bytes=3, entries=3))

            def denied(path, **kwargs):
                kwargs['onerror'](PermissionError('Unexpected denial'))
                yield from ()

            with mock.patch.object(runtime.os, 'walk', side_effect=denied), self.assertRaises(
                PermissionError
            ):
                runtime.disk_bytes(root)
            (root / 'link').symlink_to(root / 'stable')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                runtime.disk_bytes(root)
            (root / 'link').unlink()
            (root / 'another').write_bytes(b'four')
            with self.assertRaises(MemoryError):
                runtime.disk_bytes(root, max_entries=1)
            (root / 'nested' / 'deep').mkdir(parents=True)
            with self.assertRaisesRegex(MemoryError, 'depth'):
                runtime.disk_bytes(root, max_depth=1)

    def test_protocol_and_added_module_cannot_be_reblessed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / 'original'
            (original / 'package').mkdir(parents=True)
            (original / 'package' / '__init__.py').write_text('# initial\n')
            measured = root / 'measured'
            measured.mkdir()
            shutil.copytree(original, measured / 'runtime')
            options = dict(packages=('package',))
            protocol = dict(
                original_product=str(original),
                source_sha256=source_inventory.source_fingerprints(original, **options),
            )
            for name, key in (
                ('manifest.json', 'manifest_sha256'),
                ('measured-source.zip', 'source_zip_sha256'),
            ):
                (measured / name).write_bytes(b'frozen')
                protocol[key] = runtime.sha(measured / name)
            runtime.dump(measured / 'protocol.json', protocol)
            initial = runtime.sha(measured / 'protocol.json')
            runtime.verify_study_binding(
                protocol, measured, protocol_sha256=initial, source_options=options
            )
            (original / 'package' / 'added.py').write_text('new source\n')
            with self.assertRaisesRegex(ValueError, 'Original runtime'):
                runtime.verify_study_binding(
                    protocol, measured, protocol_sha256=initial, source_options=options
                )
            (original / 'package' / 'added.py').unlink()
            runtime.dump(measured / 'protocol.json', dict(protocol, edited=True))
            with self.assertRaisesRegex(ValueError, 'Initially pinned protocol'):
                runtime.verify_study_binding(
                    protocol, measured, protocol_sha256=initial, source_options=options
                )

    def test_json_and_pin_extent_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'value.json'
            runtime.dump(path, {'value': 1})
            self.assertEqual(runtime.load(path), {'value': 1})
            pin = runtime.pin(path)
            runtime.verify_files([pin])
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Pinned file changed'):
                runtime.verify_files([pin])
            with mock.patch.object(runtime, 'MAX_JSON', 1), self.assertRaises(MemoryError):
                runtime.load(path)

    def test_disk_inventory_preserves_byte_api_and_error_policies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'nested').mkdir()
            (root / 'nested/x').write_bytes(b'ab')
            (root / 'y').write_bytes(b'c')
            self.assertEqual(runtime.disk_inventory(root), dict(bytes=3, entries=3))
            self.assertEqual(runtime.disk_bytes(root), runtime.disk_inventory(root)['bytes'])
            self.assertEqual(runtime.disk_bytes(root / 'missing'), 0)
            self.assertEqual(runtime.disk_inventory(root / 'missing'), dict(bytes=0, entries=0))
            for options, error in (
                (dict(max_entries=1), MemoryError),
                (dict(max_depth=0), ValueError),
                (dict(max_entries=True), ValueError),
            ):
                for helper in (runtime.disk_bytes, runtime.disk_inventory):
                    with self.assertRaises(error):
                        helper(root, **options)
            (root / 'linked').symlink_to(root / 'y')
            for helper in (runtime.disk_bytes, runtime.disk_inventory):
                with self.assertRaisesRegex(ValueError, 'symlink'):
                    helper(root)

    def test_new_hevc_controllers_share_neutral_helpers_and_keep_case_policies(self):
        from benchmarks import hevc_native8_study as native, hevc_coarse_study as coarse

        for module in (native, coarse):
            for helper in (
                'sha',
                'load',
                'dump',
                'pin',
                'verify_files',
                'disk_bytes',
                'environment',
            ):
                self.assertIs(getattr(module, helper), getattr(runtime, helper))
        self.assertNotIn('benchmarks/hevc_native8_study.py', coarse.SOURCE_OPTIONS['files'])
        self.assertEqual(len(native.CRFS), 6)
        self.assertEqual(len(coarse.RATIOS), 8)


if __name__ == '__main__':
    unittest.main()
