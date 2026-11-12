"""Subprocess contracts for selection, full-stream audits and safe publication."""

import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _child_limits():
    """Install bounds before the child interpreter imports numerical modules."""
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for limit, maximum in ((resource.RLIMIT_AS, 2 << 30), (resource.RLIMIT_CPU, 60)):
        _, hard = resource.getrlimit(limit)
        value = maximum if hard == resource.RLIM_INFINITY else min(maximum, hard)
        resource.setrlimit(limit, (value, value))


class AgentCLIContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory(prefix='trajectory-agent-cli-')
        cls.cache = str(Path(cls.shared.name) / 'numba-cache')

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=self.shared.name)
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)

    def run_child(self, arguments, *, script=None, expected=0):
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            PYTHONDONTWRITEBYTECODE='1',
            OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            BLIS_NUM_THREADS='1',
            NUMEXPR_NUM_THREADS='1',
            NUMBA_NUM_THREADS='1',
            NUMBA_CACHE_DIR=self.cache,
        )
        command = (
            [sys.executable, '-c', script] if script else [sys.executable, '-m', 'trajectory_agent']
        )
        result = subprocess.run(
            command + list(map(str, arguments)),
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=55,
            preexec_fn=_child_limits,
        )
        if expected is not None:
            self.assertEqual(result.returncode, expected, result.stderr + '\n' + result.stdout)
        return result

    def cli(self, command, source, *arguments, script=None, expected=0):
        return self.run_child(
            [
                command,
                source,
                '--pilot-tracks',
                8,
                '--tile-tracks',
                4,
                '--max-pilot-samples',
                128,
                '--threads',
                1,
                '--memory-mib',
                2048,
                '--work-mib',
                256,
                '--cpu-seconds',
                60,
                '--wall-seconds',
                45,
                *arguments,
            ],
            script=script,
            expected=expected,
        )

    def fixture(self, tracks=12, frames=10, dims=3, *, all_invalid=False):
        rng = np.random.default_rng(37)
        times = np.cumsum(rng.uniform(0.1, 0.7, frames)).astype('float64')
        seed = rng.normal(size=(tracks, dims))
        x = (
            seed[:, None] + np.sin(times * 0.2)[None, :, None] * np.arange(1.0, dims + 1.0)
        ).astype('float32')
        valid = np.ones((tracks, frames), bool)
        valid[0, 2:5] = False
        if tracks >= 8:
            valid[4:8] = False  # One complete four-track stream batch is hidden.
        if all_invalid:
            valid[:] = False
        x[~valid] = np.nan
        source, stamp, mask = (
            self.path / '<source>.npy',
            self.path / 'times.npy',
            self.path / 'valid.npy',
        )
        np.save(source, x)
        np.save(stamp, times)
        np.save(mask, valid)
        return source, stamp, mask, x, times, valid

    def digest(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def read_archive(self, path):
        from trajectory_codec import api
        from trajectory_codec.cli import ARCHIVE_MAGIC, U64

        records = []
        with Path(path).open('rb') as handle:
            self.assertEqual(handle.read(len(ARCHIVE_MAGIC)), ARCHIVE_MAGIC)
            header = json.loads(handle.read(U64.unpack(handle.read(U64.size))[0]))
            while True:
                length = handle.read(U64.size)
                if not length:
                    break
                self.assertEqual(len(length), U64.size)
                count = U64.unpack(length)[0]
                packet = handle.read(count)
                self.assertEqual(len(packet), count)
                records.append(api.decode(packet, threads=1, max_work_bytes=256 << 20))
        return header, records

    def test_lazy_public_api_exports_and_measured_plan(self):
        script = """
import json,sys
import trajectory_agent
assert 'numpy' not in sys.modules
from trajectory_agent import profile_field,select_encoder,track_tiles
import numpy as np
x=np.zeros((5,6,2),np.float32); v=np.ones((5,6),bool); v[0,2:4]=False; x[~v]=np.nan
summary=profile_field(x,valid=v,pilot_tracks=5,tile_tracks=2)
plan=select_encoder(x,valid=v,epsilon=.02,pilot_tracks=5,tile_tracks=2,candidates=['delta'])
assert callable(track_tiles)
print(json.dumps(dict(summary=summary,plan=plan)))
"""
        data = json.loads(self.run_child([], script=script).stdout)
        self.assertEqual(data['summary']['sampled_tracks'], 5)
        self.assertEqual(data['summary']['visible_samples'], 28)
        self.assertEqual(data['plan']['selected']['method'], 'delta')
        self.assertTrue(data['plan']['requires_full_field_audit'])
        self.assertTrue(data['plan']['candidates'][0]['passed'])

    def test_inspect_needs_no_epsilon_and_reports_fingerprinted_tiles(self):
        source, times, mask, _, t, v = self.fixture(tracks=13, frames=9)
        run = self.path / 'inspect'
        self.cli(
            'inspect',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '--pilot-tracks',
            6,
            '--tile-tracks',
            3,
        )
        result = json.loads((run / 'inspect.json').read_text())
        self.assertEqual(result['pilot_source_tiles'], [[0, 3], [10, 13]])
        self.assertEqual(result['input_shape'], [13, 9, 3])
        self.assertEqual(result['source_dtype'], '<f4')
        self.assertEqual(result['summary']['sampled_tracks'], 6)
        self.assertEqual(result['summary']['visible_samples'], int(v[np.r_[0:3, 10:13]].sum()))
        self.assertEqual(result['summary']['timestamp_range'], [t[0], t[-1]])
        for name, path in (('positions', source), ('times', times), ('valid', mask)):
            self.assertEqual(result['source_files'][name]['sha256'], self.digest(path))
        self.assertEqual(len(result['resources']['affinity']), 1)
        self.assertLessEqual(result['resources']['hard_address_space_mib'], 2048)
        report = (run / 'report.html').read_text()
        self.assertIn('Pilot evidence only', report)
        self.assertIn('&lt;source&gt;', report)
        self.assertNotIn('<source>', report)
        self.assertFalse((run / 'summary.json').exists())

    def test_select_saves_passing_complete_packet_evidence(self):
        source, times, mask, _, _, _ = self.fixture()
        run = self.path / 'selection'
        self.cli(
            'select',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
        )
        plan = json.loads((run / 'decision.json').read_text())
        evidence = json.loads((run / 'evidence.json').read_text())
        self.assertEqual(plan['candidates'], evidence)
        passing = [row for row in evidence if row['passed']]
        self.assertTrue(passing)
        self.assertEqual(
            plan['selected']['complete_packet_bytes'],
            min(row['complete_packet_bytes'] for row in passing),
        )
        self.assertTrue(plan['requires_full_field_audit'])
        self.assertTrue(plan['selected']['full_coverage'])
        for row in passing:
            self.assertLessEqual(row['max_error'], 0.02)
            self.assertTrue(all(tile['passed'] for tile in row['tiles']))
        self.assertIn('Pilot evidence only', (run / 'report.html').read_text())
        self.cli('select', source, '--output-dir', self.path / 'missing-epsilon', expected=2)

    def test_compress_fresh_full_stream_roundtrip_with_all_invalid_batch(self):
        from trajectory_codec import api

        source, times, mask, x, t, v = self.fixture()
        before = {p: self.digest(p) for p in (source, times, mask)}
        run, output = self.path / 'compression', self.path / 'field.trc'
        self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '-o',
            output,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--batch-tracks',
            4,
            '--pilot-tracks',
            4,
            '--tile-tracks',
            4,
        )
        header, records = self.read_archive(output)
        self.assertEqual(header['shape'], list(x.shape))
        self.assertEqual(header['batch_tracks'], 4)
        self.assertEqual(len(records), 3)
        y = np.concatenate([record.positions for record in records])
        np.testing.assert_array_equal(np.concatenate([record.valid for record in records]), v)
        for record in records:
            np.testing.assert_array_equal(record.times, t)
            self.assertEqual(record.positions.dtype, x.dtype)
        self.assertTrue(np.isnan(y[~v]).all())
        self.assertTrue(api.audit(x, y, v, 0.02)['passed'])
        summary = json.loads((run / 'summary.json').read_text())
        self.assertEqual(summary['packets'], 3)
        self.assertEqual(sum(summary['selected_codecs'].values()), 3)
        self.assertEqual(summary['source_visible_samples'], int(v.sum()))
        self.assertEqual(summary['retained_visible_samples'], int(v.sum()))
        self.assertTrue(summary['all_retained_audits_passed'])
        self.assertTrue(summary['full_coverage'])
        self.assertEqual(summary['track_coverage'], 1.0)
        self.assertEqual(summary['sample_coverage'], 1.0)
        self.assertEqual(summary['bytes'], output.stat().st_size)
        self.assertIn('Full-field audit passed', (run / 'report.html').read_text())
        self.assertEqual(before, {p: self.digest(p) for p in before})

    def test_all_invalid_field_accepts_explicit_drop_budget_without_loss(self):
        source, times, mask, _, _, _ = self.fixture(tracks=4, frames=6, dims=2, all_invalid=True)
        run, output = self.path / 'empty-run', self.path / 'empty.trc'
        self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '-o',
            output,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--drop-fraction',
            0.25,
            '--batch-tracks',
            2,
        )
        summary = json.loads((run / 'summary.json').read_text())
        self.assertEqual(summary['source_visible_samples'], 0)
        self.assertTrue(summary['full_coverage'])
        self.assertEqual(summary['track_coverage'], 1.0)
        self.assertEqual(summary['sample_coverage'], 1.0)
        _, records = self.read_archive(output)
        self.assertTrue(all(np.isnan(record.positions).all() for record in records))

    def test_nonfinite_visible_position_outside_pilot_cannot_publish_archive(self):
        source, times, mask, x, _, v = self.fixture()
        # A four-track center pilot sees only4:8; the bad visible point is in
        # the final stream batch. A successful pilot must not certify this.
        x[10, 3, 0] = np.nan
        v[10, 3] = True
        np.save(source, x)
        np.save(mask, v)
        run, output = self.path / 'bad-run', self.path / 'bad.trc'
        self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '-o',
            output,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--batch-tracks',
            4,
            '--pilot-tracks',
            4,
            '--tile-tracks',
            4,
            expected=2,
        )
        self.assertFalse(output.exists())
        self.assertFalse(list(self.path.glob('bad.trc.*.partial')))
        self.assertEqual(json.loads((run / 'failure.json').read_text())['status'], 'failed')

    def test_sources_existing_outputs_and_run_directories_are_protected(self):
        source, times, mask, _, _, _ = self.fixture()
        before = {p: self.digest(p) for p in (source, times, mask)}
        existing = self.path / 'existing.trc'
        existing.write_bytes(b'keep archive')
        self.cli(
            'compress',
            source,
            '-o',
            existing,
            '--epsilon',
            0.02,
            '--output-dir',
            self.path / 'unused-run',
            expected=2,
        )
        self.assertEqual(existing.read_bytes(), b'keep archive')
        self.cli(
            'compress',
            source,
            '-o',
            source,
            '--epsilon',
            0.02,
            '--output-dir',
            self.path / 'input-overlap',
            expected=2,
        )
        occupied = self.path / 'occupied'
        occupied.mkdir()
        sentinel = occupied / 'keep.txt'
        sentinel.write_text('keep')
        self.cli('inspect', source, '--output-dir', occupied, expected=2)
        self.assertEqual(sorted(p.name for p in occupied.iterdir()), ['keep.txt'])
        self.cli('inspect', source, '--output-dir', self.path, expected=2)
        self.assertFalse((self.path / 'failure.json').exists())
        self.assertEqual(before, {p: self.digest(p) for p in before})

    def test_archive_cannot_collide_with_generated_artifacts(self):
        source, _, _, _, _, _ = self.fixture()
        for name in (
            'decision.json',
            'report.html',
            'summary.json',
            'evidence.json',
            'failure.json',
        ):
            with self.subTest(name=name):
                run = self.path / name.replace('.', '-')
                output = run / name
                self.cli(
                    'compress',
                    source,
                    '-o',
                    output,
                    '--output-dir',
                    run,
                    '--epsilon',
                    0.02,
                    expected=2,
                )
                self.assertFalse(output.exists())
        run = self.path / 'same-run-and-output'
        self.cli('compress', source, '-o', run, '--output-dir', run, '--epsilon', 0.02, expected=2)
        self.assertFalse(run.exists())

    def test_invalid_limits_and_workspace_fail_without_publishing(self):
        source, _, _, _, _, _ = self.fixture()
        bad = [
            ('--wall-seconds', '0'),
            ('--wall-seconds', 'nan'),
            ('--cpu-seconds', '0'),
            ('--memory-mib', '128'),
            ('--work-mib', '4096'),
            ('--epsilon', '0'),
            ('--drop-fraction', 'nan'),
            ('--batch-tracks', '0'),
            ('--pilot-tracks', '513'),
            ('--max-pilot-samples', '262145'),
        ]
        for index, option in enumerate(bad):
            with self.subTest(option=option):
                output = self.path / f'bad-{index}.trc'
                self.cli(
                    'compress',
                    source,
                    '-o',
                    output,
                    '--epsilon',
                    0.02,
                    *option,
                    '--output-dir',
                    self.path / f'bad-{index}-run',
                    expected=2,
                )
                self.assertFalse(output.exists())
        run, output = self.path / 'memory-run', self.path / 'memory.trc'
        result = self.cli(
            'compress',
            source,
            '-o',
            output,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--work-mib',
            1,
            '--output-dir',
            run,
            expected=2,
        )
        self.assertIn('workspace', result.stderr.lower())
        self.assertFalse(output.exists())
        self.assertEqual(
            json.loads((run / 'failure.json').read_text())['error_type'], 'MemoryError'
        )

    def test_candidate_wall_signal_is_not_swallowed_as_a_failed_trial(self):
        source, times, mask, _, _, _ = self.fixture(tracks=4, frames=6)
        run, output = self.path / 'deadline-run', self.path / 'deadline.trc'
        script = """
import signal,sys
from trajectory_agent import cli
from trajectory_codec import api
original=api.encode
triggered=False
def encode(*args,**kwargs):
    global triggered
    if not triggered:
        triggered=True
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.raise_signal(signal.SIGALRM)
    return original(*args,**kwargs)
api.encode=encode
raise SystemExit(cli.main(sys.argv[1:]))
"""
        result = self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '-o',
            output,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            script=script,
            expected=2,
        )
        self.assertIn('wall deadline', result.stderr.lower())
        self.assertFalse(output.exists())
        self.assertEqual(
            json.loads((run / 'failure.json').read_text())['error_type'], 'TimeoutError'
        )

    def test_fingerprinted_times_are_the_times_used_in_report(self):
        source, times, mask, _, _, _ = self.fixture(tracks=4, frames=6)
        run = self.path / 'identity-run'
        script = """
import sys
from pathlib import Path
import numpy as np
from trajectory_agent import cli
original=cli._file_id
def fingerprint(path):
    if Path(path).name=='times.npy':
        np.save(path,np.load(path)+7.)
    return original(path)
cli._file_id=fingerprint
raise SystemExit(cli.main(sys.argv[1:]))
"""
        self.cli(
            'inspect', source, '--times', times, '--valid', mask, '--output-dir', run, script=script
        )
        data = json.loads((run / 'inspect.json').read_text())
        latest = np.load(times)
        self.assertEqual(data['summary']['timestamp_range'], [latest[0], latest[-1]])
        self.assertEqual(data['source_files']['times']['sha256'], self.digest(times))

    def test_publication_race_preserves_other_writers_output(self):
        source, times, mask, _, _, _ = self.fixture(tracks=4, frames=6)
        run, output = self.path / 'race-run', self.path / 'race.trc'
        script = """
import sys
from pathlib import Path
from trajectory_agent import cli
original=cli.os.link
def publish(source,destination,*args,**kwargs):
    Path(destination).write_bytes(b'other writer')
    return original(source,destination,*args,**kwargs)
cli.os.link=publish
raise SystemExit(cli.main(sys.argv[1:]))
"""
        self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '-o',
            output,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            script=script,
            expected=2,
        )
        self.assertEqual(output.read_bytes(), b'other writer')
        self.assertFalse(list(self.path.glob('race.trc.*.partial')))
        self.assertEqual(
            json.loads((run / 'failure.json').read_text())['error_type'], 'FileExistsError'
        )

    def test_retargeted_input_symlink_cannot_change_fingerprinted_source(self):
        from trajectory_codec import api

        source, times, mask, x, _, valid = self.fixture(tracks=4, frames=6)
        alternate = self.path / 'alternate.npy'
        np.save(alternate, x + np.float32(25.0))
        link = self.path / 'positions-link.npy'
        link.symlink_to(source)
        run, output = self.path / 'symlink-run', self.path / 'symlink.trc'
        script = """
import sys
from pathlib import Path
from trajectory_agent import cli
link=Path(sys.argv[2]); old=link.resolve(); replacement=link.with_name('alternate.npy')
original=cli._file_id
retargeted=False
def fingerprint(path):
    global retargeted
    item=original(path)
    if not retargeted and Path(item['path'])==old:
        retargeted=True
        link.unlink(); link.symlink_to(replacement)
    return item
cli._file_id=fingerprint
raise SystemExit(cli.main(sys.argv[1:]))
"""
        result = self.cli(
            'compress',
            link,
            '--times',
            times,
            '--valid',
            mask,
            '-o',
            output,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            script=script,
            expected=None,
        )
        if result.returncode == 0:
            _, records = self.read_archive(output)
            restored = np.concatenate([record.positions for record in records])
            self.assertTrue(api.audit(x, restored, valid, 0.02)['passed'])
            plan = json.loads((run / 'decision.json').read_text())
            self.assertEqual(plan['source_files']['positions']['sha256'], self.digest(source))
        else:
            self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
            self.assertFalse(output.exists())

    def test_stream_reader_initialization_failure_cleans_own_partial(self):
        source, times, mask, _, _, _ = self.fixture(tracks=4, frames=6)
        run, output = self.path / 'reader-run', self.path / 'reader.trc'
        script = """
import sys
from pathlib import Path
from trajectory_agent import cli,selection
from trajectory_codec import cli as codec_cli
# This test isolates stream setup rather than repeating the encoder contest.
selection.recommend_candidates=lambda *args,**kwargs: [dict(label='delta',method='delta',options={})]
original=codec_cli.NpyReader
mask_opens=0
def reader(path):
    global mask_opens
    if Path(path).name=='valid.npy':
        mask_opens+=1
        if mask_opens==2:
            raise ValueError('mask header became invalid before streaming')
    return original(path)
codec_cli.NpyReader=reader
raise SystemExit(cli.main(sys.argv[1:]))
"""
        self.cli(
            'compress',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '-o',
            output,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            script=script,
            expected=2,
        )
        self.assertFalse(output.exists())
        self.assertFalse(list(self.path.glob('reader.trc.*.partial')))
        failure = json.loads((run / 'failure.json').read_text())
        self.assertIn('mask header', failure['error'])

    def test_pilot_leaf_budget_is_visible_and_cannot_publish_partial_selection(self):
        source, times, mask, *_ = self.fixture()
        run = self.path / 'limited-search.run'
        self.cli(
            'select',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--search-max-leaf-trials',
            1,
            expected=2,
        )
        failure = json.loads((run / 'failure.json').read_text())
        self.assertEqual(failure['error_type'], 'SearchLimitExceeded')
        plan = failure['plan']
        self.assertIsNone(plan['selected'])
        self.assertEqual(plan['search']['executed_leaf_trials'], 1)
        self.assertTrue(plan['search']['released'])
        self.assertEqual(plan['search']['cache_live_bytes_after_release'], 0)
        self.assertFalse((run / 'summary.json').exists())

    def test_pilot_cache_and_ledger_bounds_are_forwarded(self):
        source, times, mask, *_ = self.fixture()
        run = self.path / 'uncached-search.run'
        self.cli(
            'select',
            source,
            '--times',
            times,
            '--valid',
            mask,
            '--output-dir',
            run,
            '--epsilon',
            0.02,
            '--profile',
            'quick',
            '--search-cache-mib',
            0,
            '--search-max-nodes',
            0,
        )
        plan = json.loads((run / 'decision.json').read_text())
        self.assertIsNotNone(plan['selected'])
        self.assertEqual(plan['search']['cache_cap_bytes'], 0)
        self.assertEqual(plan['search']['cache_hits'], 0)
        self.assertEqual(plan['search']['nodes'], [])
        self.assertFalse(plan['search']['ledger_complete'])
        self.assertGreater(plan['search']['log_nodes_dropped'], 0)


if __name__ == '__main__':
    unittest.main()
