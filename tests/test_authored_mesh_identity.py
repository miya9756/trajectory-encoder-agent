"""Exact public topology identities using transparent test-only author cores.

These tiny streams exercise framing and acceptance, never compression evidence.
The existing canonical wire-format tests separately inspect authored payloads.
"""

import importlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_agent.archive import decode_archive
from trajectory_codec import container
from trajectory_codec.mesh import mesh_topology_envelope
from tests.test_mdz_execution import PortfolioAuthor
from tests.test_mdz_models import fixture as mdz_fixture


class AuthoredMeshIdentity(unittest.TestCase):
    DTYPES = ('<i4', '<u2', '>i4')

    def check_packet(self, codec, values, binary, family, run_module, engine, **options):
        source, clock, faces = values
        before = (source.tobytes(), clock.tobytes(), faces.tobytes())
        with mock.patch.object(run_module, '_run', side_effect=engine):
            blob, metrics = codec.encode_candidate(
                source, clock, faces, 0.005, binary=binary, **options
            )
            paired = codec.decode_archive(blob, binary=binary)
            common = decode_archive(blob, decoder_binaries={family: binary})
        self.assertEqual(
            container.packet_info(blob)['metadata']['kind'], mesh_topology_envelope.KIND
        )
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertGreater(metrics['topology_identity_bytes'], 0)
        self.assertEqual(metrics['source_topology_dtype'], faces.dtype.str)
        self.assertEqual(metrics['raw_topology_bytes'], faces.nbytes)
        self.assertEqual(metrics['raw_geometry_bytes'], source.nbytes + clock.nbytes + faces.nbytes)
        self.assertTrue(metrics['audit_passed'])
        for record in (paired, common):
            self.assertEqual(record.triangles.dtype.str, faces.dtype.str)
            self.assertEqual(record.triangles.shape, faces.shape)
            self.assertEqual(record.triangles.tobytes(), faces.tobytes())
            self.assertEqual(record.positions.dtype.str, source.dtype.str)
            self.assertEqual(record.times.tobytes(), clock.tobytes())
            self.assertLessEqual(
                np.linalg.norm(record.positions.astype(float) - source, axis=2).max(), 0.005
            )
        self.assertEqual(before, (source.tobytes(), clock.tobytes(), faces.tobytes()))
        return blob

    def test_all_four_mdz_public_codecs_preserve_signed_narrow_and_big_endian_faces(self):
        from trajectory_codec.author import reference_mdz as base

        source, clock, faces = mdz_fixture()
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'test-mdz'
            binary.write_bytes(b'test-only')
            binary.chmod(0o755)
            configurations = (
                ('reference_mdz', 'adp-full'),
                ('reference_mdz_ordered', 'morton'),
                ('reference_mdz_models', 'lattice'),
                ('reference_mdz_ordered_models', 'morton-lattice'),
            )
            for module, profile in configurations:
                codec = importlib.import_module('trajectory_codec.author.' + module)
                for dtype in self.DTYPES:
                    with self.subTest(module=module, dtype=dtype):
                        self.check_packet(
                            codec,
                            (source, clock, faces.astype(dtype)),
                            binary,
                            'mdz',
                            base,
                            PortfolioAuthor(),
                            profile=profile,
                            normal_diagnostics=False,
                        )

    def test_other_author_public_pairs_and_common_decoder_keep_original_face_dtype(self):
        from tests import (
            test_hrtc_reference,
            test_pfpl_reference,
            test_sperr_reference,
            test_mixpiece_reference,
        )
        from trajectory_codec.author import (
            reference_hrtc,
            reference_pfpl,
            reference_sperr,
            reference_sperr_models,
            reference_mixpiece,
        )

        specifications = (
            (
                test_hrtc_reference.HrtcReferenceContracts,
                reference_hrtc,
                reference_hrtc,
                'hrtc',
                dict(profile='qp25'),
            ),
            (test_pfpl_reference.ReferenceContracts, reference_pfpl, reference_pfpl, 'pfpl', {}),
            (
                test_sperr_reference.ReferenceContracts,
                reference_sperr,
                reference_sperr,
                'sperr',
                {},
            ),
            (
                test_sperr_reference.ReferenceContracts,
                reference_sperr_models,
                reference_sperr,
                'sperr',
                dict(ordering_profile='morton'),
            ),
            (
                test_mixpiece_reference.MixPieceContracts,
                reference_mixpiece,
                reference_mixpiece,
                'mixpiece',
                dict(profile='flat-nt'),
            ),
        )
        for fixture, codec, run_module, family, options in specifications:
            case = fixture()
            case.setUp()
            self.addCleanup(case.doCleanups)
            source = getattr(case, 'X', getattr(case, 'x', None))
            clock = getattr(case, 'clock', getattr(case, 'times', None))
            engine = (
                case.fake_run
                if hasattr(case, 'fake_run')
                else test_mixpiece_reference.TransparentMix()
            )
            for dtype in self.DTYPES:
                with self.subTest(module=codec.__name__, dtype=dtype):
                    self.check_packet(
                        codec,
                        (source, clock, case.faces.astype(dtype)),
                        case.binary,
                        family,
                        run_module,
                        engine,
                        **options,
                    )

    def test_paired_decoder_rejects_another_authored_inner_kind_before_author_launch(self):
        from trajectory_codec.author import (
            reference_mdz as mdz,
            reference_hrtc as hrtc,
            reference_mdz_ordered as ordered,
        )

        source, clock, faces = mdz_fixture()
        faces = faces.astype('<i4')
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'test-mdz'
            binary.write_bytes(b'test-only')
            binary.chmod(0o755)
            with mock.patch.object(mdz, '_run', side_effect=PortfolioAuthor()):
                blob, _ = mdz.encode_candidate(
                    source,
                    clock,
                    faces,
                    0.005,
                    binary=binary,
                    profile='adp-full',
                    normal_diagnostics=False,
                )
            for codec in (hrtc, ordered):
                with self.subTest(codec=codec.__name__), mock.patch.object(
                    hrtc, '_run', side_effect=AssertionError('No unrelated decoder launch')
                ):
                    with self.assertRaises(ValueError):
                        codec.decode_archive(blob, binary=binary)

    def test_spatial_model_correction_uses_private_canonical_payload(self):
        from tests.test_sperr_reference import ReferenceContracts
        from trajectory_codec.author import (
            reference_sperr_models as model,
            reference_sperr as sperr,
        )

        case = ReferenceContracts()
        case.setUp()
        self.addCleanup(case.doCleanups)
        faces = case.faces.astype('<i4')
        with mock.patch.object(sperr, '_run', side_effect=case.fake_run), mock.patch.object(
            sperr,
            'encode_candidate',
            side_effect=AssertionError('Do not publicly finalize internal residuals'),
        ):
            blob, metrics = model.encode_candidate(
                case.X, case.clock, faces, 0.005, binary=case.binary
            )
        self.assertEqual(metrics['complete_bytes'], len(blob))
        outer, _ = container.unpack(blob)
        inner, _ = container.unpack(outer['inner'].tobytes())
        residual = inner['residual'].tobytes()
        self.assertEqual(
            container.packet_info(residual)['metadata']['kind'], 'sperr-mesh-reference'
        )

    def test_failed_public_position_audit_is_counted_before_failure(self):
        from trajectory_codec.author import reference_mdz as mdz
        from trajectory_codec.mesh.mesh_archive import MeshRecord
        from trajectory_common.reference_encoding import EncodingWork

        source, clock, faces = mdz_fixture()
        context = EncodingWork((0, 0, 0), 0, 256 << 20)
        bad = MeshRecord(source + 0.5, clock.copy(), faces.copy(), {})
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'test-mdz'
            binary.write_bytes(b'test-only')
            binary.chmod(0o755)
            with mock.patch.object(mdz, '_run', side_effect=PortfolioAuthor()), mock.patch.object(
                mdz, '_decode', return_value=bad
            ):
                with self.assertRaisesRegex(ValueError, 'source Euclidean error'):
                    mdz.encode_candidate(
                        source,
                        clock,
                        faces.astype('<i4'),
                        0.005,
                        binary=binary,
                        profile='adp-full',
                        normal_diagnostics=True,
                        _context=context,
                    )
        self.assertEqual(context.snapshot()['source_position_audits'], 1)
        self.assertEqual(context.snapshot()['normal_diagnostic_audits'], 0)

    def test_real_mdz_portfolio_paths_rank_complete_typed_packets_and_decode_without_source(self):
        from trajectory_codec.author import reference_mdz as mdz, reference_mdz_pipeline as pipeline

        source, clock, faces = mdz_fixture()
        faces = faces.astype('>i4')
        packets = []
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'test-mdz'
            binary.write_bytes(b'test-only')
            binary.chmod(0o755)
            for prune in (False, True):
                with self.subTest(prune=prune), mock.patch.object(
                    mdz, '_run', side_effect=PortfolioAuthor()
                ):
                    blob, metrics = pipeline.encode_candidate(
                        source,
                        clock,
                        faces,
                        0.005,
                        binary=binary,
                        model_profile='lattice',
                        ordering_profile='morton',
                        combined_profile='morton-lattice',
                        normal_diagnostics=False,
                        prune_dominated=prune,
                    )
                    paired = pipeline.decode_archive(blob, binary=binary)
                    common = decode_archive(blob, decoder_binaries={'mdz': binary})
                packets.append(blob)
                self.assertEqual(metrics['complete_bytes'], len(blob))
                self.assertEqual(metrics['source_topology_dtype'], '>i4')
                passing = [row for row in metrics['candidates'] if row['status'] == 'pass']
                self.assertEqual(min(row['complete_bytes'] for row in passing), len(blob))
                for row in passing:
                    self.assertEqual(row['complete_bytes'], row['metrics']['complete_bytes'])
                    self.assertGreater(row['metrics']['topology_identity_bytes'], 0)
                for record in (paired, common):
                    self.assertEqual(record.triangles.dtype.str, faces.dtype.str)
                    self.assertEqual(record.triangles.tobytes(), faces.tobytes())
                    self.assertEqual(record.times.tobytes(), clock.tobytes())
            self.assertEqual(packets[0], packets[1])


if __name__ == '__main__':
    unittest.main()
