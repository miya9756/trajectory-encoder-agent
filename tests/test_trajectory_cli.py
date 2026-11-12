import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from trajectory_codec import audit


class StreamingCLI(unittest.TestCase):
    def run_cli(self, *args):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONPATH=str(root))
        r = subprocess.run(
            [sys.executable, str(root / 'fit_trajectories.py'), *map(str, args)],
            env=env,
            cwd=root,
            text=True,
            capture_output=True,
            timeout=90,
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_streamed_roundtrip_and_unrelated_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(2)
            x = rng.normal(size=(17, 24, 3)).astype('float32')
            t = np.cumsum(rng.uniform(0.01, 1, size=24)).astype('float64')
            v = rng.random((17, 24)) > 0.2
            np.save(p / 'x.npy', x)
            np.save(p / 't.npy', t)
            np.save(p / 'v.npy', v)
            sentinel = p / 'a.trc.partial'
            sentinel.write_text('keep')
            result = self.run_cli(
                'encode',
                p / 'x.npy',
                '-o',
                p / 'a.trc',
                '--epsilon',
                '.1',
                '--times',
                p / 't.npy',
                '--valid',
                p / 'v.npy',
                '--batch-tracks',
                '4',
                '--memory-mib',
                '1024',
                '--cpu-seconds',
                '60',
            )
            self.assertLess(result['peak_rss_mib'], 1024)
            self.assertEqual(sentinel.read_text(), 'keep')
            self.run_cli(
                'decode',
                p / 'a.trc',
                '-o',
                p / 'y.npy',
                '--memory-mib',
                '1024',
                '--cpu-seconds',
                '60',
            )
            y = np.load(p / 'y.npy')
            self.assertTrue(audit(x, y, v, 0.1)['passed'])
            np.testing.assert_array_equal(np.load(p / 'y.times.npy'), t)
            np.testing.assert_array_equal(np.load(p / 'y.valid.npy'), v)
            self.assertEqual(y.dtype, x.dtype)
            self.assertTrue(np.isnan(y[~v]).all())

    def test_truncated_archive_does_not_publish(self):
        from trajectory_codec.cli import parser, decode_file

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'bad.trc').write_bytes(b'TRCSTREAM1\n')
            args = parser().parse_args(['decode', str(p / 'bad.trc'), '-o', str(p / 'out.npy')])
            with self.assertRaises(ValueError):
                decode_file(args)
            self.assertFalse((p / 'out.npy').exists())
            self.assertFalse(list(p.glob('*.partial')))


if __name__ == '__main__':
    unittest.main()
