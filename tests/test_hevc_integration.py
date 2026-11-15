"""Static and mocked HEVC integration contracts; no external encoder runs."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import archive, archive_cli, candidates, observed, observed_cli
from trajectory_codec import container
from trajectory_common import archive_registry as registry, capabilities, catalogue

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_BALANCED = (
    'native-delta',
    'native-temporal',
    'native-grouped-motion',
    'native-grouped-plas',
    'native-affine',
    'mdz',
    'mdz-morton',
    'mdz-lattice',
    'mdz-morton-lattice',
    'hrtc',
)


class HEVCIntegrationContracts(unittest.TestCase):
    def test_original_profiles_keep_exact_members_and_video_is_explicit(self):
        self.assertEqual(
            catalogue.PROFILES['observed-field']['quick'],
            ('native-delta', 'native-temporal', 'mdz', 'hrtc'),
        )
        self.assertEqual(catalogue.PROFILES['observed-field']['balanced'], ORIGINAL_BALANCED)
        self.assertEqual(
            catalogue.PROFILES['observed-field']['thorough'],
            ORIGINAL_BALANCED + ('native-delta2', 'native-raw'),
        )
        self.assertEqual(
            catalogue.PROFILES['observed-field']['with-video'], ORIGINAL_BALANCED + ('plas-hevc',)
        )
        self.assertEqual(
            catalogue.PROFILES['observed-field']['with-video-cuda'],
            ORIGINAL_BALANCED + ('plas-hevc-cuda',),
        )
        self.assertEqual(
            catalogue.PROFILES['observed-field']['with-bases'],
            ORIGINAL_BALANCED + ('mdz-basis', 'mdz-morton-basis'),
        )
        row = catalogue.candidate('observed-field', 'plas-hevc')
        self.assertEqual((row['engine'], row['family']), ('hevc', 'hevc'))
        self.assertEqual(row['options'], dict(ordering='plas-cpu'))
        self.assertEqual(row['source_dtypes'], ['float32', 'float64'])
        self.assertEqual(
            catalogue.candidate('observed-field', 'plas-hevc-cuda')['options'],
            dict(ordering='plas-cuda'),
        )

    def test_new_routes_are_fixed_and_keep_sequence_and_mdz_scopes_narrow(self):
        for kind, scope in (('hevc-observed-field-v1', 'observed'), ('hevc-mesh-v1', 'mesh')):
            route = registry.decoder_route(
                dict(kind=kind, module='os.system', binary='/archive/chosen')
            )
            self.assertEqual(
                (route.module, route.entrypoint, route.family, route.record_scope),
                ('trajectory_codec.video.reference_hevc', 'decode_archive', 'hevc', scope),
            )
            for narrow in ('mdz-portfolio', 'mesh-sequence-block'):
                with self.assertRaises(ValueError):
                    registry.decoder_route(dict(kind=kind), scope=narrow)

    def test_legacy_observed_author_kind_cannot_select_new_hevc_family(self):
        for family in ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece'):
            self.assertEqual(
                registry.decoder_route(
                    dict(kind='observed-author-reference', method=family)
                ).family,
                family,
            )
        with self.assertRaisesRegex(ValueError, 'Unsupported observed author'):
            registry.decoder_route(dict(kind='observed-author-reference', method='hevc'))

    def test_sourcefree_dispatch_uses_only_explicit_caller_binary(self):
        for kind in ('hevc-observed-field-v1', 'hevc-mesh-v1'):
            blob = container.pack(
                {}, dict(schema=1, kind=kind, binary='/archive/chosen'), compression='none'
            )
            record = object()
            called = mock.Mock(return_value=record)
            with mock.patch.object(
                archive.importlib,
                'import_module',
                return_value=SimpleNamespace(decode_archive=called),
            ) as imported:
                self.assertIs(
                    archive.decode_archive(
                        blob, decoder_binaries={'hevc': Path('/installed/ffmpeg')}
                    ),
                    record,
                )
            imported.assert_called_once_with('trajectory_codec.video.reference_hevc')
            self.assertEqual(called.call_args.kwargs['binary'], Path('/installed/ffmpeg'))
            self.assertLess(called.call_args.kwargs['max_work_bytes'], 256 << 20)
            with mock.patch.object(archive.importlib, 'import_module') as imported:
                with self.assertRaisesRegex(ValueError, 'hevc'):
                    archive.decode_archive(blob)
                imported.assert_not_called()

    def test_optional_binary_admission_accounts_for_static_ffmpeg_size(self):
        source = SimpleNamespace(positions=np.zeros((1, 1, 3), np.float64))
        definition = catalogue.candidate('observed-field', 'plas-hevc')
        self.assertEqual(observed._compatible(definition, source, {})[0], 'missing_dependency')
        with tempfile.TemporaryDirectory() as value:
            binary = Path(value) / 'ffmpeg'
            with binary.open('wb') as f:
                f.truncate(80 << 20)
            binary.chmod(0o700)
            self.assertIsNone(observed._compatible(definition, source, {'hevc': binary}))
            source.positions = source.positions.astype(np.float32)
            self.assertEqual(
                observed._compatible(
                    catalogue.candidate('observed-field', 'mdz'), source, {'mdz': binary}
                )[0],
                'unavailable_dependency',
            )
            with binary.open('wb') as f:
                f.truncate((128 << 20) + 1)
            self.assertEqual(
                observed._compatible(definition, source, {'hevc': binary})[0],
                'unavailable_dependency',
            )

    def test_missing_hevc_keeps_explicit_null_byte_skip(self):
        x = np.ones((2, 3, 3), np.float32)
        with self.assertRaises(observed.FieldSelectionFailure) as caught:
            observed.select_field_encoder(
                x, epsilon=0.1, candidates=['plas-hevc'], max_work_bytes=64 << 20, wall_seconds=5
            )
        row = caught.exception.plan['candidates'][0]
        self.assertEqual(
            (row['label'], row['status'], row['skip_reason']),
            ('plas-hevc', 'skipped', 'missing_dependency'),
        )
        self.assertIsNone(row['complete_bytes'])
        self.assertIsNone(caught.exception.plan['selected'])

    def test_encoder_route_forwards_original_dtype_identity_and_exact_ordering(self):
        import trajectory_codec.video

        x = np.ones((2, 3, 3), np.float64)
        clock = np.array([-0.0, 0.1, 0.3])
        mask = np.ones((2, 3), bool)
        ids = np.array([2**63 + 1, 7], np.uint64)
        labels = np.array([-1, 5], np.int16)
        source = SimpleNamespace(
            positions=x, times=clock, valid=mask, track_ids=ids, organ_labels=labels
        )
        result = (b'packet', {'complete_bytes': 6})
        called = mock.Mock(return_value=result)
        with mock.patch.object(
            trajectory_codec.video, 'reference_hevc', SimpleNamespace(encode=called), create=True
        ):
            got = observed._encode_inner(
                catalogue.candidate('observed-field', 'plas-hevc'),
                source,
                0.01,
                {'hevc': '/installed/ffmpeg'},
                128,
                64 << 20,
                100.0,
            )
        self.assertIs(got, result)
        args = called.call_args
        for actual, expected in zip(args.args, (x, clock, mask, 0.01)):
            self.assertIs(actual, expected)
        self.assertIs(args.kwargs['track_ids'], ids)
        self.assertIs(args.kwargs['organ_labels'], labels)
        self.assertEqual(args.kwargs['ordering'], 'plas-cpu')
        self.assertEqual(args.kwargs['threads'], 1)
        self.assertEqual(args.kwargs['wall_seconds'], 88.0)
        self.assertEqual(args.kwargs['max_work_bytes'], 64 << 20)

    def test_both_file_clis_accept_explicit_hevc_dependency(self):
        a = observed_cli.parser().parse_args(
            [
                'compress',
                'x.npy',
                '--epsilon',
                '.1',
                '--profile',
                'with-video',
                '--decoder',
                'hevc=/installed/ffmpeg',
                '--output-dir',
                'new',
            ]
        )
        self.assertEqual(a.profile, 'with-video')
        self.assertEqual(a.decoder, [('hevc', '/installed/ffmpeg')])
        self.assertIsNone(a.plas_python)
        self.assertEqual(a.memory_mib, 768)
        a = observed_cli.parser().parse_args(
            [
                'compress',
                'x.npy',
                '--epsilon',
                '.1',
                '--profile',
                'with-video-cuda',
                '--plas-python',
                '/trusted/cuda/python',
                '--memory-mib',
                '8192',
                '--output-dir',
                'new',
            ]
        )
        self.assertEqual(
            (a.profile, a.plas_python, a.memory_mib),
            ('with-video-cuda', Path('/trusted/cuda/python'), 8192),
        )
        a = archive_cli.parser().parse_args(
            ['decode', 'a.trc', '--decoder', 'hevc=/installed/ffmpeg', '--output-dir', 'new']
        )
        self.assertEqual(a.decoder, [('hevc', '/installed/ffmpeg')])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            observed_cli.parser().parse_args(
                [
                    'compress',
                    'x.npy',
                    '--epsilon',
                    '.1',
                    '--decoder',
                    'unknown=/installed/tool',
                    '--output-dir',
                    'new',
                ]
            )

    def test_cuda_dependency_and_process_cap_are_explicit_without_probing_torch(self):
        source = SimpleNamespace(positions=np.ones((1, 2, 3), np.float32))
        definition = catalogue.candidate('observed-field', 'plas-hevc-cuda')
        binaries = {'hevc': sys.executable}
        missing = observed._compatible(definition, source, binaries)
        self.assertEqual(missing[0], 'missing_dependency')
        self.assertIn('no CPU fallback', missing[1])
        self.assertEqual(
            observed._compatible(definition, source, binaries, '/missing/python')[0],
            'unavailable_dependency',
        )
        with mock.patch.object(
            candidates.resource, 'getrlimit', return_value=(768 << 20, 768 << 20)
        ):
            limited = observed._compatible(definition, source, binaries, sys.executable)
        self.assertEqual(limited[0], 'insufficient_process_memory')
        self.assertIn('8192', limited[1])
        with mock.patch.object(candidates.resource, 'getrlimit', return_value=(8 << 30, 8 << 30)):
            self.assertIsNone(observed._compatible(definition, source, binaries, sys.executable))
        for value in (False, b'python', {}, '', 'bad\0path'):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                observed._plas_python(value)
        self.assertEqual(
            observed._plas_python(Path(sys.executable)), str(Path(sys.executable).absolute())
        )

    def test_cuda_encoder_gets_caller_python_and_fixed_gpu_cap_only(self):
        import trajectory_codec.video

        x = np.ones((1, 2, 3), np.float32)
        source = SimpleNamespace(
            positions=x,
            times=np.arange(2, dtype=np.float64),
            valid=np.ones((1, 2), bool),
            track_ids=None,
            organ_labels=None,
        )
        called = mock.Mock(return_value=(b'packet', {'complete_bytes': 6}))
        with mock.patch.object(
            trajectory_codec.video, 'reference_hevc', SimpleNamespace(encode=called), create=True
        ):
            observed._encode_inner(
                catalogue.candidate('observed-field', 'plas-hevc-cuda'),
                source,
                0.01,
                {'hevc': '/trusted/ffmpeg'},
                128,
                64 << 20,
                20.0,
                '/trusted/cuda/python',
            )
        self.assertEqual(called.call_args.kwargs['ordering'], 'plas-cuda')
        self.assertEqual(called.call_args.kwargs['plas_python'], '/trusted/cuda/python')
        self.assertEqual(called.call_args.kwargs['gpu_memory_bytes'], 512 << 20)
        called.reset_mock()
        with mock.patch.object(
            trajectory_codec.video, 'reference_hevc', SimpleNamespace(encode=called), create=True
        ):
            observed._encode_inner(
                catalogue.candidate('observed-field', 'plas-hevc'),
                source,
                0.01,
                {'hevc': '/trusted/ffmpeg'},
                128,
                64 << 20,
                20.0,
                '/unused/python',
            )
        self.assertNotIn('plas_python', called.call_args.kwargs)
        self.assertNotIn('gpu_memory_bytes', called.call_args.kwargs)

    def test_cuda_runtime_failure_has_null_bytes_and_never_retries_cpu(self):
        x = np.ones((1, 2, 3), np.float32)
        with mock.patch.object(
            candidates.resource, 'getrlimit', return_value=(8 << 30, 8 << 30)
        ), mock.patch.object(
            observed, '_encode_inner', side_effect=RuntimeError('CUDA runtime unavailable')
        ) as encode:
            with self.assertRaises(observed.FieldSelectionFailure) as caught:
                observed.select_field_encoder(
                    x,
                    epsilon=0.1,
                    candidates=['plas-hevc-cuda'],
                    plas_python=sys.executable,
                    decoder_binaries={'hevc': sys.executable},
                    max_work_bytes=64 << 20,
                    wall_seconds=5,
                )
        row = caught.exception.plan['candidates'][0]
        self.assertEqual((row['label'], row['status']), ('plas-hevc-cuda', 'failed'))
        self.assertIsNone(row['complete_bytes'])
        self.assertIn('CUDA runtime unavailable', row['error'])
        self.assertIsNone(caught.exception.plan['selected'])
        encode.assert_called_once()
        self.assertEqual(
            encode.call_args.kwargs['plas_python'], str(Path(sys.executable).absolute())
        )

    def test_cli_supervisor_serializes_only_explicit_cuda_configuration(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            np.save(folder / 'x.npy', np.ones((1, 2, 3), np.float32))
            args = observed_cli.parser().parse_args(
                [
                    'compress',
                    str(folder / 'x.npy'),
                    '--epsilon',
                    '.1',
                    '--output-dir',
                    str(folder / 'accepted'),
                    '--profile',
                    'with-video-cuda',
                    '--plas-python',
                    '/trusted/cuda/python',
                    '--memory-mib',
                    '8192',
                ]
            )
            requests = []

            def execute(stage, **kwargs):
                request = json.loads((stage / 'request.json').read_text())
                requests.append(request)
                (Path(request['stage']) / 'archive.trc').write_bytes(b'packet')
                (stage / 'result.json').write_text(
                    json.dumps(dict(status='pass', complete_bytes=6))
                )
                return dict(returncode=0, timed_out=False)

            with mock.patch.object(observed_cli, '_limits', return_value={}), mock.patch.object(
                observed_cli.runtime, 'execute_worker', side_effect=execute
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(observed_cli.run(args), 0)
            self.assertEqual(requests[0]['plas_python'], '/trusted/cuda/python')
            self.assertEqual(requests[0]['memory_mib'], 8192)
            self.assertEqual(requests[0]['profile'], 'with-video-cuda')

    def test_cli_worker_forwards_trusted_python_without_a_decoder_dependency(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            stage = folder / 'output'
            stage.mkdir()
            request = dict(
                memory_mib=8192,
                work_mib=64,
                disk_mib=16,
                cpu_seconds=1,
                batch_tracks=128,
                deadline=time.monotonic() + 10,
                stage=str(stage),
                decoders={'hevc': '/trusted/ffmpeg'},
                epsilon=0.1,
                profile='with-video-cuda',
                candidates=['plas-hevc-cuda'],
                objective='plain',
                plas_python='/trusted/cuda/python',
                inputs={},
            )
            path = folder / 'request.json'
            path.write_text(json.dumps(request))
            plan = dict(selected=dict(label='plas-hevc-cuda'), source_fingerprint_sha256='0' * 64)
            with mock.patch.object(observed_cli, '_limits', return_value={}), mock.patch.object(
                observed_cli,
                '_load',
                return_value=(dict(positions=np.ones((1, 2, 3), np.float32)), {}, 24, 64 << 20),
            ), mock.patch.object(
                observed, 'select_field_encoder', return_value=(b'packet', plan)
            ) as selected:
                self.assertEqual(observed_cli._worker(path), 0)
            self.assertEqual(selected.call_args.kwargs['plas_python'], '/trusted/cuda/python')
            self.assertEqual(
                selected.call_args.kwargs['decoder_binaries'], {'hevc': '/trusted/ffmpeg'}
            )

    def test_discovery_has_conditional_observed_and_mesh_contracts(self):
        field = capabilities.describe_capability('reference/hevc')
        mesh = capabilities.describe_capability('reference/hevc-mesh')
        self.assertEqual(field['supports']['visibility'], ['complete', 'gaps'])
        self.assertEqual(field['supports']['topology'], ['none'])
        self.assertEqual(mesh['supports']['visibility'], ['complete'])
        self.assertEqual(mesh['supports']['topology'], ['fixed-triangles'])
        self.assertNotEqual(field['contract_id'], mesh['contract_id'])
        portfolio = capabilities.describe_capability('observed-field/portfolio')
        self.assertEqual(
            portfolio['profile_members']['with-video'], list(ORIGINAL_BALANCED) + ['plas-hevc']
        )
        self.assertEqual(
            portfolio['profile_members']['with-video-cuda'],
            list(ORIGINAL_BALANCED) + ['plas-hevc-cuda'],
        )
        self.assertIn('hevc', portfolio['decoder']['optional_author_families'])
        self.assertEqual(field['profiles'], ['plas-cpu', 'plas-cuda'])
        self.assertEqual(field['limits']['cuda_helper_address_space_bytes'], 8 << 30)
        self.assertEqual(field['limits']['cuda_memory_bytes'], 512 << 20)

    def test_discovery_does_not_import_video_numerics_or_probe_dependencies(self):
        code = '''import importlib.abc,sys
class NoBackend(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'trajectory_codec','numpy','scipy','numba','torch','plas','benchmarks'}:
   raise AssertionError('discovery imported backend '+fullname)
sys.meta_path.insert(0,NoBackend())
from trajectory_common.capabilities import describe_capability
from trajectory_common.archive_registry import decoder_route
assert describe_capability('reference/hevc')['dependencies']['availability']=='not-probed'
assert decoder_route({'kind':'hevc-mesh-v1'}).family=='hevc'
'''
        r = subprocess.run(
            [sys.executable, '-S', '-c', code],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
        )
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
