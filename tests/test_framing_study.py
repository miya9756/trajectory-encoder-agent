"""Transport timing cannot load original arrays or hide a changed witness."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from benchmarks import framing_study as study
from trajectory_agent import archive
from trajectory_codec import archive_envelope as envelope


class FramingStudyContracts(unittest.TestCase):
    def trial(self, directory, *, corrupt=False, pair_index=0):
        source = directory / 'plain.bin'
        source.write_bytes(b'accepted-first-archive')
        request = dict(
            trial_dir=str(directory),
            source_sha256={},
            evidence_sha256={},
            sample=dict(shape=[6, 5, 3]),
            authors={},
            pair_index=pair_index,
            accepted_witness=dict(
                archive_path=str(source),
                complete_bytes=source.stat().st_size,
                archive_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            ),
        )
        path = directory / 'request.json'
        path.write_text(json.dumps(request))
        events = []

        def timed(blob, decode, **kwargs):
            events.append('compact' if blob.startswith(b'C') else 'plain')
            record = decode(blob)
            return record, [dict(decode_seconds=0.1)] * 3, dict(seconds=0.1, decoded_sha256='same')

        def load(sample):
            self.assertEqual(len(events), 2)
            events.append('original-arrays-loaded')
            return (None,) * 5

        quality = dict(
            audit_passed=True, full_coverage=True, visible_samples=30, max_error=0.0, rms_error=0.0
        )
        with mock.patch.object(study.rt, 'install_limits'), mock.patch.object(
            study.unified, 'source_hashes', return_value={}
        ), mock.patch.object(study.unified, 'unchanged', return_value=True), mock.patch.object(
            envelope, 'compact', side_effect=lambda b, **kw: b'C' + b
        ), mock.patch.object(
            envelope, 'unwrap', side_effect=lambda b, **kw: b'bad' if corrupt else b[1:]
        ), mock.patch.object(
            archive, 'decode_archive', return_value=SimpleNamespace()
        ) as decode, mock.patch.object(
            study.unified, 'timed_decodes', side_effect=timed
        ), mock.patch.object(study.grow, 'decoded_digest', return_value='same'), mock.patch.object(
            study.grow, 'load_source', side_effect=load
        ) as loaded, mock.patch.object(study.grow, 'audit_record', return_value=quality):
            code = study.worker(path)
        return code, json.loads((directory / 'result.json').read_text()), events, decode, loaded

    def test_both_modes_finish_before_loading_source_and_share_workspace(self):
        for index, order in ((0, ['plain', 'compact']), (1, ['compact', 'plain'])):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as name:
                code, row, events, decode, _ = self.trial(Path(name), pair_index=index)
                self.assertEqual(code, 0)
                self.assertEqual(events, order + ['original-arrays-loaded'])
                self.assertTrue(row['source_loaded_after_all_decode_timers'])
                self.assertTrue(row['decoded_bitwise_equal'])
                self.assertEqual(row['plain_bytes'] + 1, row['compact_bytes'])
                self.assertEqual(len(row['wrapper_seconds']['samples']), 3)
                self.assertLess(decode.call_args.kwargs['max_work_bytes'], 256 << 20)
                self.assertEqual(
                    row['retained_workspace_reserve_bytes'] + row['inner_decode_work_bytes'],
                    256 << 20,
                )

    def test_wrong_inner_bytes_fail_before_decoding_and_source_loading(self):
        with tempfile.TemporaryDirectory() as name:
            code, row, events, decode, loaded = self.trial(Path(name), corrupt=True)
            self.assertEqual(code, 2)
            self.assertIsNone(row['complete_bytes'])
            self.assertEqual(events, [])
            decode.assert_not_called()
            loaded.assert_not_called()


if __name__ == '__main__':
    unittest.main()
