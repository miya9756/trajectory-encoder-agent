"""Observed native identity and isolated timing contracts on tiny fields."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from benchmarks import growfields_study as study


def source():
    x = np.arange(3 * 5 * 3, dtype=np.float32).reshape(3, 5, 3)
    valid = np.array([[1, 1, 0, 1, 1], [0, 0, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=bool)
    x[~valid] = np.nan
    return (
        x,
        np.array([0.0, 0.2, 0.5, 1.0, 2.0]),
        valid,
        np.arange(3, dtype='<u4'),
        np.array([5, 5, 9], dtype='<u4'),
    )


def record(values):
    return SimpleNamespace(
        **dict(zip(('positions', 'times', 'valid', 'track_ids', 'organ_labels'), values))
    )


class GrowFieldsMatchedContracts(unittest.TestCase):
    def test_original_eight_native_profiles_and_five_pinned_reference_profiles(self):
        definitions = study.definitions()
        self.assertEqual(
            list(definitions),
            [
                'lossless',
                'delta',
                'delta2',
                'temporal',
                'grouped-motion',
                'grouped-plas',
                'affine',
                'rigid',
                'mdz',
                'hrtc',
                'pfpl',
                'sperr',
                'mixpiece',
            ],
        )
        self.assertEqual(definitions['hrtc']['profile'], 'qp25')
        self.assertEqual(definitions['temporal']['profile'], 'greedy-mixed')
        self.assertEqual(study.EPSILON, 0.5)
        self.assertNotIn('selector', definitions)

    def test_native_complete_archive_preserves_birth_gap_clock_ids_and_organ_labels(self):
        original = source()
        blob, metrics = study.encode_native(study.definitions()['lossless'], *original, 0.5)
        decoded = study.decode_native(blob)
        audit = study.audit_record(*original, decoded, 0.5)
        self.assertTrue(audit['full_coverage'])
        self.assertEqual(audit['visible_samples'], 8)
        self.assertEqual(audit['max_error'], 0.0)
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertEqual(
            metrics['complete_bytes'],
            metrics['trajectory_stream_bytes']
            + metrics['identity_sidepacket_bytes']
            + metrics['outer_framing_bytes'],
        )
        self.assertGreater(metrics['identity_sidepacket_bytes'], 0)
        self.assertTrue(np.isnan(decoded.positions[~original[2]]).all())
        self.assertEqual(
            study.decoded_digest(decoded), study.decoded_digest(study.decode_native(blob))
        )

    def test_every_original_identity_and_source_dtype_is_required(self):
        original = source()
        for name in ('positions', 'times', 'valid', 'track_ids', 'organ_labels'):
            changed = record(tuple(a.copy() for a in original))
            value = getattr(changed, name)
            if name == 'positions':
                changed.positions = value.astype(np.float64)
            elif name == 'valid':
                value[0, 0] = False
            else:
                value.flat[0] += 1
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.audit_record(*original, changed, 0.5)

    def test_hidden_samples_must_stay_nan_and_error_ceiling_is_euclidean(self):
        original = source()
        for hidden in (True, False):
            changed = record(tuple(a.copy() for a in original))
            if hidden:
                changed.positions[~original[2]] = 0
            else:
                changed.positions[0, 0] += 0.4
            with self.subTest(hidden=hidden), self.assertRaises(ValueError):
                study.audit_record(*original, changed, 0.5)

    def test_source_free_worker_loads_source_only_after_all_decoder_timers(self):
        events = []
        values = source()
        decoded = record(values)
        definition = study.definitions()['lossless']
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive = folder / 'archive.bin'
            archive.write_bytes(b'packet')
            q = dict(
                trial_dir=str(folder),
                definition=definition,
                method='lossless',
                epsilon=0.5,
                epsilon_ratio=0.25,
                sample=dict(absolute_epsilon=0.5, initial_bbox_diagonal=2.0),
                source_sha256={},
                evidence_sha256={},
                authors={},
                phase='decode',
                archive_path=str(archive),
                archive_sha256=hashlib.sha256(b'packet').hexdigest(),
            )
            request = folder / 'request.json'
            request.write_text(json.dumps(q))

            def decode(blob):
                events.append('decode')
                return decoded

            def load(sample):
                events.append('load-source')
                return values

            with mock.patch.object(study.runtime, 'install_limits'), mock.patch.object(
                study.unified, 'source_hashes', return_value={}
            ), mock.patch.object(study.unified, 'unchanged', return_value=True), mock.patch.object(
                study, 'decode_call', side_effect=lambda *args: decode(args[-1])
            ), mock.patch.object(study, 'load_source', side_effect=load):
                self.assertEqual(study.worker(request), 0)
            result = json.loads((folder / 'result.json').read_text())
        self.assertEqual(events, ['decode'] * 4 + ['load-source'])
        self.assertTrue(result['source_loaded_after_all_decode_timers'])
        self.assertEqual(len(result['decode_repetitions']), 3)
        self.assertTrue(result['independent_audit']['exact_original_organ_labels'])
        self.assertEqual(result['trial_result']['contract_id'], study.POINTS_CONTRACT)

    def test_native_source_free_decoder_rejects_work_before_dense_output(self):
        blob, _ = study.encode_native(study.definitions()['lossless'], *source(), 0.5)
        with self.assertRaises(MemoryError):
            study.decode_native(blob, max_work_bytes=1 << 20)

    def test_preparation_preserves_fingerprinted_sources_bound_and_visibility_groups(self):
        values = source()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, array in zip(
                study.SOURCE_NAMES[:-1], (values[0], values[1], values[2], values[4])
            ):
                np.save(folder / name, array)
            (folder / 'provenance.json').write_text('{}')
            files = {
                name: dict(
                    path=str(folder / name),
                    bytes=(folder / name).stat().st_size,
                    sha256=study.runtime.sha(folder / name),
                )
                for name in study.SOURCE_NAMES
            }
            profiles = [
                dict(label=l, method=m, options=o) for l, m, o in study.growfields_bake.PROFILES
            ]
            previous = dict(
                status='complete',
                source_code_unchanged=True,
                source_code_sha256={},
                source_code_end_sha256={},
                source_dtype='float32',
                metrics={'epsilon': 0.5},
                profiles=profiles,
                source_files=files,
                data_shape=list(values[0].shape),
                visible_positions=8,
                total_positions=15,
                raw=dict(total_bytes=247, visible_only_packed_total_bytes=163),
                candidates=[
                    dict(p, passed=True, full_coverage=True, visible_positions=8) for p in profiles
                ],
            )
            sample = study.prepare_sample(previous, folder)
            self.assertEqual(sample['raw_geometry_bytes'], 247)
            self.assertEqual(sample['visibility_context']['contiguous_runs'], 4)
            self.assertEqual(sample['visibility_context']['interval_groups'], 4)
            self.assertEqual(sample['absolute_epsilon'], 0.5)
            self.assertEqual(
                (0.5 / sample['initial_bbox_diagonal']) * sample['initial_bbox_diagonal'], 0.5
            )
            changed = copy.deepcopy(previous)
            changed['candidates'][3]['options']['storage_layout'] = 'retuned'
            with self.assertRaisesRegex(ValueError, 'original eight-profile'):
                study.prepare_sample(changed, folder)
            (folder / 'provenance.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                study.prepare_sample(previous, folder)


if __name__ == '__main__':
    unittest.main()
