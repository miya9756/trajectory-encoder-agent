"""Native-depth HEVC contracts without running any installed video/GPU tool."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from trajectory_agent import archive, observed
from trajectory_codec import container
from trajectory_codec.observed_archive import ObservedRecord
from trajectory_codec.mesh.mesh_archive import MeshRecord
from trajectory_common import archive_registry as routes, capabilities, observed_policies

ROOT = Path(__file__).resolve().parents[1]
KINDS = (('hevc-native-observed-field-v1', 'observed'), ('hevc-native-mesh-v1', 'mesh'))


class NativeHEVCIntegration(unittest.TestCase):
    def test_native_video_kinds_have_fixed_routes_and_no_narrow_scope_promotion(self):
        for kind, scope in KINDS:
            route = routes.decoder_route(
                dict(kind=kind, module='os.system', binary='/archive/executable')
            )
            self.assertEqual(
                (route.module, route.entrypoint, route.family, route.record_scope),
                ('trajectory_codec.video.reference_hevc_native', 'decode_archive', 'hevc', scope),
            )
            for narrower in ('mesh-sequence-block', 'mdz-portfolio'):
                with self.assertRaises(ValueError):
                    routes.decoder_route(dict(kind=kind), scope=narrower)
        self.assertEqual(
            routes.decoder_route(dict(kind='hevc-observed-field-v1')).module,
            'trajectory_codec.video.reference_hevc',
        )

    def test_sourcefree_observed_route_keeps_signed_and_uint64_identity_contract(self):
        x = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        mask = np.ones((2, 3), bool)
        mask[1, 0] = False
        x[~mask] = np.nan
        times = np.array([-0.0, 0.2, 2.0], np.float64)
        ids = np.array([2**63 + 3, 5], np.uint64)
        labels = np.array([-1, 3], np.int16)
        record = ObservedRecord(x.copy(), times.copy(), mask.copy(), ids.copy(), labels.copy(), {})
        blob = container.pack(
            {}, dict(schema=1, kind=KINDS[0][0], binary='/not/trusted'), compression='none'
        )
        called = mock.Mock(return_value=record)
        with mock.patch.object(
            archive.importlib, 'import_module', return_value=SimpleNamespace(decode_archive=called)
        ) as imported:
            result = archive.decode_archive(
                blob, decoder_binaries={'hevc': Path('/trusted/ffmpeg')}
            )
        imported.assert_called_once_with('trajectory_codec.video.reference_hevc_native')
        self.assertEqual(called.call_args.kwargs['binary'], Path('/trusted/ffmpeg'))
        self.assertTrue(
            observed.audit_record(x, times, mask, result, 0.1, track_ids=ids, organ_labels=labels)[
                'audit_passed'
            ]
        )

    def test_sourcefree_mesh_route_keeps_topology_and_implicit_identity_scope(self):
        x = np.zeros((3, 2, 3), np.float64)
        times = np.array([0.0, 0.5])
        faces = np.array([[0, 1, 2]], np.uint16)
        record = MeshRecord(x, times, faces, {})
        blob = container.pack({}, dict(schema=1, kind=KINDS[1][0]), compression='none')
        with mock.patch.object(
            archive.importlib,
            'import_module',
            return_value=SimpleNamespace(decode_archive=lambda *args, **kwargs: record),
        ):
            got = archive.decode_archive(blob, decoder_binaries={'hevc': '/trusted/ffmpeg'})
        self.assertIsInstance(got, MeshRecord)
        self.assertEqual(got.triangles.dtype, faces.dtype)
        self.assertEqual(got.triangles.tobytes(), faces.tobytes())
        self.assertFalse(hasattr(got, 'track_ids'))
        self.assertFalse(hasattr(got, 'valid'))
        self.assertFalse(hasattr(got, 'organ_labels'))

    def test_missing_dependency_fails_before_import_and_legacy_author_route_stays_closed(self):
        for kind, _ in KINDS:
            blob = container.pack({}, dict(schema=1, kind=kind), compression='none')
            with mock.patch.object(archive.importlib, 'import_module') as imported:
                with self.assertRaisesRegex(ValueError, 'hevc'):
                    archive.decode_archive(blob)
                imported.assert_not_called()
        with self.assertRaises(ValueError):
            routes.decoder_route(dict(kind='observed-author-reference', method='hevc'))

    def test_native_video_cards_are_experimental_and_absent_from_selectors(self):
        for name, topology, visibility in (
            ('reference/hevc-native', 'none', ['complete', 'gaps']),
            ('reference/hevc-native-mesh', 'fixed-triangles', ['complete']),
        ):
            card = capabilities.describe_capability(name)
            self.assertEqual(card['supports']['topology'], [topology])
            self.assertEqual(card['supports']['visibility'], visibility)
            self.assertEqual(card['options']['crf']['values'], [None, 0, 8, 16, 24, 32])
            self.assertEqual(card['options']['bit_depth'], dict(default=12, values=[8, 10, 12]))
            self.assertEqual(
                card['options']['sample_layout'],
                dict(default='gray', values=['gray', 'rgb'], constraint='RGB requires bit_depth=8'),
            )
            self.assertEqual(card['selectable_in'], [])
            self.assertEqual(card['default_profiles'], [])
            self.assertTrue(card['decoder']['external'])
            self.assertFalse(card['decoder']['source_required'])
        labels = {row['label'] for row in observed_policies.candidate_descriptions()}
        self.assertFalse(any('native12' in label or 'crf' in label for label in labels))

    def test_metadata_index_and_route_discovery_never_import_a_numerical_backend(self):
        code = """import importlib.abc,sys
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in {'trajectory_codec','numpy','scipy','numba','torch','plas','benchmarks'}:raise AssertionError(name)
sys.meta_path.insert(0,Reject())
from trajectory_common.capabilities import describe_capability
from trajectory_common.archive_registry import decoder_route
assert describe_capability('reference/hevc-native')['options']['bit_depth']['default']==12
assert decoder_route({'kind':'hevc-native-mesh-v1'}).module=='trajectory_codec.video.reference_hevc_native'
"""
        result = subprocess.run(
            [sys.executable, '-S', '-c', code],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
