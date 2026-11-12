"""Matched file-container policies and source-free seek timing boundaries."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import patch

from benchmarks import dt4d_sequence as seq, unified


def primary():
    methods = unified.definitions()
    samples = [{'id': str(i)} for i in range(6)]
    p = dict(
        samples=samples,
        methods=methods,
        repeats=3,
        ratios=list(unified.RATIOS),
        methods_config_sha256='a' * 64,
        data_manifest_sha256='b' * 64,
        source_sha256={},
        limits=seq.LIMITS,
        hardware={'cpu': 'one'},
        diagnostic_subset=False,
        authors={'mdz': {'binary': 'pinned'}},
    )
    rows = [
        dict(method=m, sample_id=s['id'], epsilon_ratio=r, status='pass')
        for m in methods
        for s in samples
        for r in unified.RATIOS
    ]
    report = dict(
        protocol=p,
        protocol_sha256=seq.runtime.identity(p),
        status='complete',
        all_cases_passed=True,
        source_unchanged=True,
        evidence_unchanged=True,
        expected_cases=216,
        finished_cases=216,
        failed_cases=0,
        rows=rows,
    )
    plan = dict(methods=methods, author_config={'sha256': 'a' * 64})
    return report, plan, samples


class SequenceStudyContracts(unittest.TestCase):
    def test_same_real_codec_and_only_declared_block_policy_differs(self):
        a, b = seq.definitions().values()
        self.assertEqual(a['module'], b['module'])
        self.assertEqual(a['codec'], b['codec'])
        self.assertEqual((a['block_frames'], b['block_frames']), ('complete-source-T', 64))
        self.assertEqual(seq.query_frames(164), [0, 41, 82, 123, 163])
        self.assertEqual(seq.query_frames(60), [0, 15, 30, 45, 59])

    def test_primary_must_keep_source_cases_profiles_caps_and_author_identity(self):
        report, plan, samples = primary()
        args = (plan, samples, 'b' * 64, {}, {'cpu': 'one'}, {'mdz': {'binary': 'pinned'}})
        self.assertIs(seq.check_primary(report, *args), report['protocol'])
        for flag in ('source_unchanged', 'evidence_unchanged', 'all_cases_passed'):
            changed = copy.deepcopy(report)
            changed[flag] = False
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                seq.check_primary(changed, *args)
        changed = copy.deepcopy(report)
        changed['rows'][-1] = changed['rows'][0]
        with self.assertRaisesRegex(ValueError, 'finite case set'):
            seq.check_primary(changed, *args)
        for key, value in [
            ('ratios', [0.001]),
            ('source_sha256', {'different': 'source'}),
            ('methods_config_sha256', 'c' * 64),
            ('hardware', {'cpu': 'other'}),
        ]:
            changed = copy.deepcopy(report)
            changed['protocol'][key] = value
            changed['protocol_sha256'] = seq.runtime.identity(changed['protocol'])
            with self.subTest(key=key), self.assertRaises(ValueError):
                seq.check_primary(changed, *args)

    def test_completed_failed_baseline_does_not_block_independent_container_plan(self):
        report, plan, samples = primary()
        report['rows'][0].update(status='failed', complete_bytes=None)
        report.update(failed_cases=1, all_cases_passed=False)
        args = (plan, samples, 'b' * 64, {}, {'cpu': 'one'}, {'mdz': {'binary': 'pinned'}})
        self.assertIs(seq.check_primary(report, *args), report['protocol'])
        report['rows'][0]['complete_bytes'] = 1
        with self.assertRaises(ValueError):
            seq.check_primary(report, *args)

    def test_decoder_and_every_seek_timer_finish_before_original_arrays_load(self):
        import numpy as np

        events = []
        records = []
        clock = np.arange(60, dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.uint32)

        def record():
            events.append('complete-decode')

            class Record:
                pass

            value = Record()
            value.positions = np.zeros((3, 60, 3), dtype=np.float32)
            value.times = clock.copy()
            value.triangles = faces.copy()
            records.append(weakref.ref(value))
            return value

        def frame(*args, **kwargs):
            self.assertTrue(
                all(reference() is None for reference in records),
                'A complete field survived into indexed seeking',
            )
            events.append('indexed-frame-decode')
            return np.zeros((3, 3), dtype=np.float32)

        def source(sample):
            events.append('load-original-arrays')
            return np.zeros((3, 60, 3), dtype=np.float32), clock, faces

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive = folder / 'archive.bin'
            archive.write_bytes(b'opaque test packet')
            sample = dict(
                id='a',
                shape=[3, 60, 3],
                faces=1,
                initial_bbox_diagonal=1.0,
                positions_path='never-open-original-X.npy',
                times_path='never-open-original-clock.npy',
                triangles_path='never-open-original-faces.npy',
            )
            q = dict(
                method='sequence-whole',
                definition=seq.definitions()['sequence-whole'],
                epsilon_ratio=0.0001,
                epsilon=0.0001,
                sample=sample,
                trial_dir=str(folder),
                source_sha256={},
                evidence_sha256={},
                authors={'mdz': {'binary': 'unused-fake-author'}},
                phase='decode',
                archive_path=str(archive),
                archive_sha256=seq.runtime.sha(archive),
            )
            path = folder / 'request.json'
            path.write_text(json.dumps(q))
            with patch.object(seq.runtime, 'install_limits'), patch.object(
                seq.unified, 'source_hashes', return_value={}
            ), patch.object(seq.unified, 'unchanged', return_value=True), patch.object(
                seq, 'full_decode', side_effect=lambda *a: record()
            ), patch.object(seq, 'frame_decode', side_effect=frame), patch.object(
                seq, 'source_arrays', side_effect=source
            ):
                self.assertEqual(seq.worker(path), 0)
            result = json.loads((folder / 'result.json').read_text())
        self.assertEqual(events.count('complete-decode'), 5)
        self.assertEqual(events.count('indexed-frame-decode'), 20)
        self.assertEqual(events.count('load-original-arrays'), 1)
        self.assertEqual(events[-1], 'load-original-arrays')
        self.assertEqual(events[-2], 'complete-decode')
        self.assertTrue(result['source_loaded_after_all_decode_timers'])
        self.assertEqual(len(result['frame_queries']), 5)
        self.assertTrue(all(len(q['repetitions']) == 3 for q in result['frame_queries']))
        self.assertEqual(
            result['extra_audit_decode']['decoded_sha256'], result['warmup_decoded_sha256']
        )


if __name__ == '__main__':
    unittest.main()
