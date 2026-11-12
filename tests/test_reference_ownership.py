"""One product-owned reference implementation and scoped decoder ownership."""

import dataclasses
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from trajectory_common import archive_registry as registry

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'mdz_reference': 'reference_mdz',
    'mdz_ordered': 'reference_mdz_ordered',
    'mdz_models': 'reference_mdz_models',
    'mdz_ordered_models': 'reference_mdz_ordered_models',
    'mdz_pipeline': 'reference_mdz_pipeline',
    'hrtc_reference': 'reference_hrtc',
    'pfpl_reference': 'reference_pfpl',
    'sperr_reference': 'reference_sperr',
    'sperr_models': 'reference_sperr_models',
    'mixpiece_reference': 'reference_mixpiece',
    'observed_reference': 'reference_observed',
}


class ReferenceOwnershipContracts(unittest.TestCase):
    def test_legacy_imports_are_the_same_module_including_private_patch_points(self):
        for old, new in MODULES.items():
            with self.subTest(module=old):
                legacy = importlib.import_module('benchmarks.' + old)
                product = importlib.import_module('trajectory_codec.author.' + new)
                self.assertIs(legacy, product)
                self.assertIs(legacy.encode_candidate, product.encode_candidate)
                self.assertIs(legacy.decode_archive, product.decode_archive)
        # Compatibility must preserve monkeypatch identity, not just copy
        # public callables whose globals still live in another implementation.
        legacy = importlib.import_module('benchmarks.mdz_reference')
        product = importlib.import_module('trajectory_codec.author.reference_mdz')
        marker = object()
        with patch.object(legacy, '_run', marker):
            self.assertIs(product._run, marker)

    def test_product_reference_imports_need_no_benchmark_package(self):
        code = 'import importlib,sys,json\n'
        code += (
            'modules=' + repr(['trajectory_codec.author.' + new for new in MODULES.values()]) + '\n'
        )
        code += 'for name in modules: importlib.import_module(name)\n'
        code += (
            "assert not any(n=='benchmarks' or n.startswith('benchmarks.') for n in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_registry_is_static_immutable_and_does_not_initialize_numerics(self):
        code = (
            'import sys\n'
            'from trajectory_common.archive_registry import decoder_routes\n'
            'assert decoder_routes()\n'
            "assert not any(n in sys.modules for n in ('numpy','scipy','numba','zstandard'))\n"
            "assert not any(n.startswith('trajectory_codec.') or n.startswith('benchmarks.') for n in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        route = registry.decoder_route(dict(kind='mdz-mesh-reference'))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            route.module = 'archive.chosen.module'
        with self.assertRaises(TypeError):
            registry.ARCHIVE_DECODERS['unknown'] = route

    def test_scope_checks_retain_narrow_sequence_and_mdz_acceptance(self):
        for route in registry.decoder_routes():
            if route.kind is None:
                self.assertEqual(
                    registry.decoder_route(dict(method='delta')).module, 'trajectory_codec.api'
                )
                continue
            metadata = dict(kind=route.kind)
            if route.kind == 'observed-author-reference':
                metadata['method'] = 'hrtc'
            if route.kind == 'mesh-topology-dtype-envelope-v1':
                # This route requires an admitted inner mesh identity. HRTC
                # retains the descriptor's archive-only scope in this loop.
                metadata['inner_kind'] = 'hrtc-mesh-reference'
            for scope, accepted in [
                ('archive', True),
                ('mdz-portfolio', route.mdz_portfolio),
                ('mesh-sequence-block', route.sequence_block),
            ]:
                with self.subTest(kind=route.kind, scope=scope):
                    if accepted:
                        self.assertEqual(
                            registry.decoder_route(metadata, scope=scope).kind, route.kind
                        )
                    else:
                        with self.assertRaises(ValueError):
                            registry.decoder_route(metadata, scope=scope)
        for metadata in (
            dict(kind='untrusted.module'),
            dict(kind=[]),
            dict(kind='observed-author-reference', method='os'),
            dict(kind='mesh-topology-dtype-envelope-v1'),
            dict(kind='mesh-topology-dtype-envelope-v1', inner_kind='untrusted.module'),
            dict(kind='mesh-topology-dtype-envelope-v1', inner_kind='observed-native'),
            dict(
                kind='mesh-topology-dtype-envelope-v1', inner_kind='mesh-topology-dtype-envelope-v1'
            ),
        ):
            with self.assertRaises(ValueError):
                registry.decoder_route(metadata)

    def test_all_three_active_decoders_resolve_through_the_same_registry(self):
        from trajectory_agent import archive, mesh_sequence
        from trajectory_codec.author import reference_mdz_pipeline

        self.assertIs(archive.decoder_route, registry.decoder_route)
        self.assertIs(mesh_sequence.decoder_route, registry.decoder_route)
        self.assertIs(reference_mdz_pipeline.decoder_route, registry.decoder_route)
        from trajectory_codec import container

        packet = container.pack({}, dict(schema=1, kind='fixed-topology-mesh'), compression='none')
        marker = object()
        called = Mock(return_value=marker)
        module = SimpleNamespace(unpack_mesh=called)
        with patch.object(mesh_sequence.importlib, 'import_module', return_value=module):
            result = mesh_sequence.decode_mesh_block(
                packet, max_work_bytes=17 << 20, wall_seconds=3
            )
        self.assertIs(result, marker)
        # SequenceReader already owns framing residency: the inner decoder
        # receives exactly its admitted budget, without a second subtraction.
        called.assert_called_once_with(packet, max_work_bytes=17 << 20, threads=1)

    def test_sequence_author_dispatch_uses_caller_binary_and_existing_inner_budget(self):
        from trajectory_agent import mesh_sequence
        from trajectory_codec import container

        packet = container.pack(
            {},
            dict(
                schema=1,
                kind='mdz-ordered-shared-model-reference',
                module='archive.cannot.choose',
                binary='/archive/cannot/choose',
            ),
            compression='none',
        )
        marker = object()
        called = Mock(return_value=marker)
        module = SimpleNamespace(decode_archive=called)
        with patch.object(
            mesh_sequence.importlib, 'import_module', return_value=module
        ) as imported:
            result = mesh_sequence.decode_mesh_block(
                packet, binary='/trusted/pinned', max_work_bytes=19 << 20, wall_seconds=7
            )
        imported.assert_called_once_with('trajectory_codec.author.reference_mdz_ordered_models')
        self.assertIs(result, marker)
        called.assert_called_once_with(
            packet, binary='/trusted/pinned', max_work_bytes=19 << 20, wall_seconds=7
        )


if __name__ == '__main__':
    unittest.main()
