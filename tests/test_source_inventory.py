"""Metadata-only source membership, extent and shared-builder regressions."""

import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

from trajectory_common import source_inventory as inventory


class SourceInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'source'
        self.root.mkdir()
        for package in inventory.PRODUCT_PACKAGES:
            folder = self.root / package
            folder.mkdir()
            (folder / '__init__.py').write_text('# source\n')

    def test_recursive_stable_inventory_has_headroom_and_tracks_new_modules(self):
        folder = self.root / 'trajectory_codec'
        for index in range(140):
            (folder / ('module_%03d.py' % index)).write_text('VALUE=1\n')
        before = inventory.source_fingerprints(self.root)
        nested = folder / 'future' / 'backend'
        nested.mkdir(parents=True)
        (nested / 'helper.py').write_text('VALUE=2\n')
        (nested / 'ignored.txt').write_text('not executable source')
        cache = folder / '__pycache__'
        cache.mkdir()
        (cache / 'ignored.py').write_text('not imported source')
        after = inventory.source_fingerprints(self.root)
        self.assertEqual(len(before), 143)
        self.assertEqual(set(after) - set(before), {'trajectory_codec/future/backend/helper.py'})
        self.assertEqual(list(after), sorted(after))
        self.assertEqual(
            after['trajectory_codec/future/backend/helper.py'],
            hashlib.sha256(b'VALUE=2\n').hexdigest(),
        )

    def test_snapshot_rejects_added_removed_and_changed_nested_modules(self):
        frozen = self.root.parent / 'frozen'
        shutil.copytree(self.root, frozen)
        expected = inventory.source_fingerprints(self.root)
        inventory.verify_source_snapshot(self.root, frozen, expected)
        addition = self.root / 'trajectory_agent' / 'new.py'
        addition.write_text('new\n')
        with self.assertRaisesRegex(ValueError, 'Original runtime'):
            inventory.verify_source_snapshot(self.root, frozen, expected)
        addition.unlink()
        (frozen / 'trajectory_codec' / '__init__.py').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'Frozen runtime'):
            inventory.verify_source_snapshot(self.root, frozen, expected)

    def test_per_file_total_file_count_and_depth_limits(self):
        for limits in (
            inventory.SourceInventoryLimits(max_file_bytes=1),
            inventory.SourceInventoryLimits(max_total_bytes=10),
            inventory.SourceInventoryLimits(max_files=2),
            inventory.SourceInventoryLimits(max_entries=2),
        ):
            with self.subTest(limits=limits), self.assertRaises(MemoryError):
                inventory.source_fingerprints(self.root, limits=limits)
        deep = self.root / 'trajectory_agent' / 'a' / 'b'
        deep.mkdir(parents=True)
        with self.assertRaisesRegex(MemoryError, 'depth'):
            inventory.source_paths(self.root, limits=inventory.SourceInventoryLimits(max_depth=1))
        with self.assertRaises(ValueError):
            inventory.SourceInventoryLimits(max_files=True)

    def test_symlinks_paths_missing_sources_and_io_fail_closed(self):
        with self.assertRaises(ValueError):
            inventory.source_paths(self.root, files=('../escape.py',))
        with self.assertRaises(ValueError):
            inventory.source_paths(self.root, packages=('missing',))
        link = self.root / 'trajectory_agent' / 'linked.py'
        link.symlink_to(self.root / 'trajectory_codec' / '__init__.py')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            inventory.source_paths(self.root)
        link.unlink()

        def broken(*args, **kwargs):
            kwargs['onerror'](PermissionError('source unreadable'))
            yield from ()

        with mock.patch.object(inventory.os, 'walk', side_effect=broken), self.assertRaises(
            PermissionError
        ):
            inventory.source_paths(self.root)

    def test_explicit_study_modules_and_assets_are_part_of_identity(self):
        (self.root / 'benchmarks').mkdir()
        (self.root / 'benchmarks' / 'case.py').write_text('CASE=1\n')
        (self.root / 'LICENSES').mkdir()
        (self.root / 'LICENSES' / 'notice.txt').write_text('notice')
        result = inventory.source_fingerprints(
            self.root, files=('benchmarks/case.py',), asset_directories=('LICENSES',)
        )
        self.assertIn('benchmarks/case.py', result)
        self.assertIn('LICENSES/notice.txt', result)

    def test_import_receipt_checks_frozen_module_membership_and_bytes(self):
        path = self.root / 'trajectory_codec' / '__init__.py'
        expected = inventory.source_fingerprints(self.root)
        module = SimpleNamespace(__file__=str(path))
        with mock.patch.dict(sys.modules, {'inventory_fixture.module': module}):
            receipt = inventory.imported_source_receipt(
                self.root, expected, prefixes=('inventory_fixture',)
            )
            self.assertEqual(receipt, {'inventory_fixture.module': 'trajectory_codec/__init__.py'})
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                inventory.imported_source_receipt(
                    self.root, expected, prefixes=('inventory_fixture',)
                )

    def test_agent_fingerprint_builders_delegate_to_one_recursive_inventory(self):
        from trajectory_agent import mesh, observed, selection

        with mock.patch.object(
            inventory, 'source_fingerprints', return_value={'shared': 'pin'}
        ) as shared:
            for builder in (
                mesh._source_fingerprints,
                observed.source_fingerprints,
                selection._source_fingerprints,
            ):
                self.assertEqual(builder(), {'shared': 'pin'})
            self.assertEqual(shared.call_count, 3)
            roots = {call.args[0] for call in shared.call_args_list}
            self.assertEqual(len(roots), 1)


if __name__ == '__main__':
    unittest.main()
