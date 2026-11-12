"""Actual JS reconstruction of native quantized and spline records."""

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
from trajectory_codec import api, container
from trajectory_agent import browser_codec as b

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node') or '/home/mingyang/.nvm/versions/node/v22.17.0/bin/node'


def fixture(dtype=np.float32):
    t = np.array(
        [0.0, 0.01, 0.07, 0.1, 0.3, 0.4, 0.41, 0.8, 1.2, 1.3, 1.7, 2.0, 2.3, 2.4, 2.8, 3.0, 4.0]
    )
    u = t / t[-1]
    x = np.stack(
        [
            np.column_stack(
                (i * 0.2 + u * (i % 3), u * u * 0.4 + i * 0.05, np.sin(u * (i + 1)) * 0.1)
            )
            for i in range(9)
        ]
    ).astype(dtype)
    v = np.ones(x.shape[:2], bool)
    v[0] = False
    v[2, 2:7] = False
    v[3, ::3] = False
    v[4] = False
    v[4, [1, 7, 16]] = True
    v[5, :5] = False
    x[1] = (1.2, 3.4, -2.1)
    x[~v] = np.nan
    return x, t, v


def js_decode(blob, sample_times=None):
    """Node's real DecompressionStream runs the same browser ES module."""
    if not Path(NODE).is_file():
        raise unittest.SkipTest(
            'Node is required for browser cross-runtime checks; Node CI runs browser-codec.test.mjs'
        )
    script = r'''
import fs from 'node:fs';
const dir=process.argv[1];
const source=fs.readFileSync(process.argv[2],'utf8');
const {decodeBrowser}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const bytes=fs.readFileSync(dir+'/input.btrj');
try{
 const data=await decodeBrowser(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
 const query=JSON.parse(fs.readFileSync(dir+'/sample-times.json','utf8'));
 const pp=new Float32Array(data.shape[0]*data.shape[2]),vv=new Uint8Array(data.shape[0]);let prior=null,reused=true;const samples=[];
 for(const time of query){const sample=data.sampleAt(time,pp,vv);reused=reused&&sample.positions===pp&&sample.valid===vv&&(!prior||sample===prior);prior=sample;samples.push({time,positions:Array.from(pp),valid:Array.from(vv),mode:sample.mode,lowerFrame:sample.lowerFrame,upperFrame:sample.upperFrame,outOfRange:sample.outOfRange});}
 console.log(JSON.stringify({samples,reused,interpolation:data.interpolation,shape:data.shape,positions:Buffer.from(data.positions.buffer).toString('base64'),valid:Array.from(data.valid),times:Array.from(data.times),ids:data.metadata.original_ids,organs:Array.from(data.organIds),methods:data.packetMethods,bytes:data.compressedBytes}));
}catch(error){console.log(JSON.stringify({error:String(error.message)}));}
'''
    with tempfile.TemporaryDirectory(prefix='browser-codec-') as name:
        d = Path(name)
        (d / 'input.btrj').write_bytes(blob)
        (d / 'sample-times.json').write_text(json.dumps(sample_times or []))
        result = subprocess.run(
            [
                NODE,
                '--jitless',
                '--no-expose-wasm',
                '--max-old-space-size=128',
                '--input-type=module',
                '-e',
                script,
                str(d),
                str(ROOT / 'trajectory_agent/web/growfields/codec.js'),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=dict(os.environ, NODE_NO_WARNINGS='1'),
        )
    if result.returncode:
        raise AssertionError(result.stderr + '\n' + result.stdout)
    return json.loads(result.stdout)


def reference_sample(packet, time):
    """Independent de Casteljau evaluation of the stored native integer controls."""
    from trajectory_codec.native import temporal, temporal_layout

    record = api.decode(packet)
    a, meta = container.unpack(packet)
    details = meta['details']
    times = record.times
    v = record.valid
    m, t, d = record.positions.shape
    result = np.full((m, d), np.nan, np.float32)
    mask = np.zeros(m, np.uint8)
    if time < times[0] or time > times[-1]:
        return result, mask
    lower = max(0, int(np.searchsorted(times, time, side='right')) - 1)
    if time == times[lower]:
        return record.positions[:, lower].astype(np.float32), v[:, lower].astype(np.uint8)
    upper = lower + 1
    if upper >= t:
        return result, mask
    active = v[:, lower] & v[:, upper]
    if details.get('format') != 'polynomial-runs':
        u = (time - times[lower]) / (times[upper] - times[lower])
        result[active] = (
            (1 - u) * record.positions[active, lower].astype(np.float64)
            + u * record.positions[active, upper].astype(np.float64)
        ).astype(np.float32)
        mask[active] = 1
        return result, mask
    order = a['track_order'] if details.get('track_ordered') else np.arange(m)
    ordered = v[order]
    if 'storage_layout' in details:
        a, details = temporal_layout.restore(a, details, ordered)
    track, starts, stops = temporal._runs(ordered)
    for run, (ordered_row, start, stop) in enumerate(zip(track, starts, stops)):
        row = int(order[ordered_row])
        if not active[row] or not start <= lower < stop - 1:
            continue
        control = int(a['run_controls'][run])
        seed = a['controls'][control].astype(np.float64)
        control += 1
        begin = int(start)
        for seg in range(int(a['run_segments'][run]), int(a['run_segments'][run + 1])):
            end = int(a['ends'][seg])
            degree = int(a['degrees'][seg])
            points = np.vstack([seed, a['controls'][control : control + degree]]).astype(np.float64)
            control += degree
            if begin <= lower < end:
                u = (time - times[begin]) / (times[end] - times[begin])
                world = points * details['q'] + np.array(details['origin'])
                # Different algorithm from the JS Bernstein implementation.
                while len(world) > 1:
                    world = (1 - u) * world[:-1] + u * world[1:]
                result[row] = world[0].astype(np.float32)
                mask[row] = 1
                break
            seed = points[-1]
            begin = end
    return result, mask


class BrowserCodecContracts(unittest.TestCase):
    def roundtrip(self, packets, **kwargs):
        blob = b.pack_browser_archive(packets, **kwargs)
        self.assertTrue(blob.startswith(b.MAGIC))
        info = b.browser_bundle_info(blob)
        self.assertEqual(info['bytes'], len(blob))
        self.assertEqual(info['native_packet_bytes'], sum(map(len, packets)))
        self.assertEqual(
            info['native_packet_sha256'], [hashlib.sha256(p).hexdigest() for p in packets]
        )
        result = js_decode(blob)
        self.assertNotIn('error', result, result)
        expected = [api.decode(p) for p in packets]
        x = np.concatenate([d.positions for d in expected]).astype(np.float32)
        v = np.concatenate([d.valid for d in expected])
        y = np.frombuffer(base64.b64decode(result['positions']), dtype='<f4').reshape(
            result['shape']
        )
        np.testing.assert_array_equal(y[v], x[v])
        self.assertTrue(np.isnan(y[~v]).all())
        np.testing.assert_array_equal(np.array(result['valid'], bool).reshape(v.shape), v)
        np.testing.assert_array_equal(result['times'], expected[0].times)
        return blob, result

    def test_predictive_methods_are_reconstructed_from_encoded_integers(self):
        x, t, v = fixture()
        for method in ('delta', 'delta2', 'quantized', 'raw-zstd', 'raw-shuffle-zstd'):
            with self.subTest(method=method):
                p = api.encode(x, t, v, 0.015, method)
                self.roundtrip([p], organ_ids=np.arange(len(x)) % 3)

    def test_temporal_and_grouped_layouts_preserve_gaps_and_ids(self):
        x, t, v = fixture(np.float64)
        for method in ('greedy-mixed', 'grouped-sparse'):
            for layout in ('absolute', 'delta-shuffle', 'auto'):
                with self.subTest(method=method, layout=layout):
                    options = dict(storage_layout=layout)
                    if method == 'grouped-sparse':
                        options['ordering_mode'] = 'plas'
                    p = api.encode(x, t, v, 0.015, method, **options)
                    _, result = self.roundtrip(
                        [p], organ_ids=np.arange(len(x)) % 4, original_ids=np.arange(len(x)) + 300
                    )
                    self.assertEqual(result['ids'], (np.arange(len(x)) + 300).tolist())

    def test_all_four_polynomial_degrees_and_singletons(self):
        t = np.cumsum(np.linspace(0.1, 0.4, 12))
        v = np.zeros((3, 12), bool)
        v[0, :9] = True
        v[0, 11] = True
        v[2, 3:6] = True
        a = dict(
            ends=np.array([2, 4, 6, 8, 5], np.int32),
            degrees=np.array([0, 1, 2, 3, 1], np.uint8),
            controls=np.array(
                [
                    [10, -20],
                    [11, -25],
                    [14, -24],
                    [14, -24],
                    [0, 12],
                    [-2, -19],
                    [15, -20],
                    [99, -99],
                    [-100, 100],
                    [-102, 103],
                ],
                np.int32,
            ),
            run_segments=np.array([0, 4, 4, 5], np.int64),
            run_controls=np.array([0, 7, 8, 10], np.int64),
            _times=t,
            _valid=np.packbits(v.ravel(), bitorder='little'),
        )
        d = dict(
            v=1,
            format='polynomial-runs',
            shape=list(v.shape) + [2],
            q=0.02,
            origin=[0.0, 3.0],
            method='greedy-mixed',
        )
        p = container.pack(
            a,
            dict(
                schema=1,
                method='greedy-mixed',
                shape=d['shape'],
                dtype='<f4',
                epsilon=0.5,
                details=d,
            ),
        )
        self.roundtrip([p])

    def test_multiple_packets_and_organs_are_not_repeated_per_frame(self):
        x, t, v = fixture()
        packets = [
            api.encode(x[:4], t, v[:4], 0.015, 'delta'),
            api.encode(x[4:], t, v[4:], 0.015, 'greedy-mixed'),
        ]
        _, r = self.roundtrip(
            packets,
            organ_ids=np.arange(len(x)) % 3,
            metadata={'source': 'genuine fixture', 'coordinate_units': 'mm'},
        )
        self.assertEqual(r['organs'], (np.arange(len(x)) % 3).tolist())
        self.assertEqual(r['methods'], ['delta', 'greedy-mixed'])

    def test_raw_fallback_and_all_invisible_tracks(self):
        x, t, v = fixture()
        v[:] = False
        x[:] = np.nan
        self.roundtrip([api.encode(x, t, v, 0.015, 'greedy-mixed')])
        # Force a genuine API-safe temporal raw fallback without inventing
        # controls or changing the recorded coordinates.
        x, t, v = fixture(np.float64)
        a = {
            'raw_coordinates': np.ascontiguousarray(x[v]),
            '_times': t,
            '_valid': np.packbits(v.ravel(), bitorder='little'),
        }
        d = dict(v=1, shape=list(x.shape), format='raw-fallback', reason='test-reference')
        p = container.pack(
            a,
            dict(
                schema=1,
                method='greedy-mixed',
                shape=list(x.shape),
                dtype='<f8',
                epsilon=0.015,
                details=d,
            ),
        )
        self.roundtrip([p])

    def test_metadata_coverage_and_unknown_codecs_cannot_be_misrepresented(self):
        x, t, v = fixture()
        p = api.encode(x, t, v, 0.015, 'delta')
        for options in (
            {'original_ids': np.zeros(len(x), np.int64)},
            {'organ_ids': np.full(len(x), 2**40)},
            {'metadata': {'bad': float('nan')}},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                b.pack_browser_archive([p], **options)
        with self.assertRaises(b.UnsupportedBrowserCodec):
            b.pack_browser_archive([api.encode(x, t, v, 0.015, 'affine-field')])

    def test_native_time_mismatch_and_decoded_memory_caps_fail(self):
        x, t, v = fixture()
        p = api.encode(x[:2], t, v[:2], 0.015, 'delta')
        q = api.encode(x[2:4], t + 1, v[2:4], 0.015, 'delta')
        with self.assertRaises(ValueError):
            b.pack_browser_archive([p, q])
        # Declared browser position capacity is enforced before a full buffer.
        n = 30000
        xx = np.zeros((n, 4, 3), np.float32)
        vv = np.ones((n, 4), bool)
        big = api.encode(xx, valid=vv, epsilon=0.1, method='delta')
        with self.assertRaises(MemoryError):
            b.pack_browser_archive([big], max_decoded_bytes=1 << 20)

    def test_unsafe_integer_controls_are_rejected_instead_of_rounded(self):
        from unittest import mock

        x, t, v = fixture()
        p = api.encode(x, t, v, 0.015, 'delta')
        with mock.patch.object(
            b,
            '_canonical_packet',
            return_value=(
                {'values': np.array([[2**53]], np.int64)},
                dict(
                    shape=[1, 1, 2], source_dtype='float32', mode='delta', q=1, order=1, epsilon=1
                ),
                np.array([0.0]),
                api.decode(
                    api.encode(np.zeros((1, 1, 2), np.float32), epsilon=0.1, method='delta')
                ),
            ),
        ):
            with self.assertRaises(ValueError):
                b.pack_browser_archive([p])

    def test_browser_rejects_corrupt_gzip_bad_shapes_and_output_bombs(self):
        x, t, v = fixture()
        blob = b.pack_browser_archive([api.encode(x, t, v, 0.015, 'greedy-mixed')])
        head = b.browser_bundle_info(blob)
        size = head['header_bytes']
        meta = json.loads(blob[12:size])
        bad = bytearray(blob)
        bad[-1] ^= 1
        self.assertIn('error', js_decode(bytes(bad)))
        meta['raw_bytes'] = 0
        encoded = json.dumps(meta, separators=(',', ':')).encode()
        bad = b.PREFIX.pack(b.MAGIC, len(encoded)) + encoded + blob[size:]
        self.assertIn('error', js_decode(bad))
        meta['shape'] = [10**9, 4096, 3]
        encoded = json.dumps(meta, separators=(',', ':')).encode()
        bad = b.PREFIX.pack(b.MAGIC, len(encoded)) + encoded + blob[size:]
        self.assertIn('error', js_decode(bad))

    def test_continuous_stored_splines_match_independent_controls_and_keep_birth_gaps(self):
        x, t, v = fixture(np.float32)
        queries = [float(t[0] - 0.01), float(t[0]), float(t[-1]), float(t[-1] + 0.01)] + [
            float((t[i] + t[i + 1]) / 2) for i in range(len(t) - 1)
        ]
        for method, options in [
            ('delta', {}),
            ('greedy-mixed', {'storage_layout': 'auto'}),
            (
                'grouped-sparse',
                {'storage_layout': 'spatial-delta-shuffle', 'ordering_mode': 'plas'},
            ),
        ]:
            with self.subTest(method=method):
                packet = api.encode(x, t, v, 0.015, method, **options)
                bundle = b.pack_browser_archive([packet])
                got = js_decode(bundle, queries)
                self.assertNotIn('error', got, got)
                self.assertTrue(got['reused'])
                self.assertEqual(
                    got['interpolation']['kind'], 'linear' if method == 'delta' else 'stored-spline'
                )
                for time, sample in zip(queries, got['samples']):
                    expected, mask = reference_sample(packet, time)
                    actual = np.array(
                        [np.nan if n is None else n for n in sample['positions']], np.float32
                    ).reshape(expected.shape)
                    np.testing.assert_array_equal(sample['valid'], mask)
                    np.testing.assert_allclose(
                        actual[mask.astype(bool)], expected[mask.astype(bool)], rtol=2e-7, atol=2e-6
                    )
                    self.assertTrue(np.isnan(actual[~mask.astype(bool)]).all())
                # Exact original times never take a different interpolation path.
                exact = js_decode(bundle, t.tolist())
                decoded = api.decode(packet)
                for k, sample in enumerate(exact['samples']):
                    actual = np.array(
                        [np.nan if n is None else n for n in sample['positions']], np.float32
                    ).reshape(len(x), 3)
                    np.testing.assert_array_equal(
                        actual[v[:, k]], decoded.positions[v[:, k], k].astype(np.float32)
                    )

    def test_continuous_all_degrees_are_stored_curves_instead_of_frame_linear(self):
        t = np.array([0.0, 0.1, 0.3, 0.7, 1.0, 1.2, 1.8, 2.0, 3.0])
        v = np.ones((1, len(t)), bool)
        a = dict(
            ends=np.array([2, 4, 6, 8], np.int32),
            degrees=np.array([0, 1, 2, 3], np.uint8),
            controls=np.array(
                [[0, 0], [4, 2], [7, 9], [9, 0], [13, -8], [16, 7], [20, 2]], np.int32
            ),
            run_segments=np.array([0, 4], np.int64),
            run_controls=np.array([0, 7], np.int64),
            _times=t,
            _valid=np.packbits(v.ravel(), bitorder='little'),
        )
        d = dict(
            v=1,
            format='polynomial-runs',
            shape=[1, len(t), 2],
            q=0.02,
            origin=[0.0, 3.0],
            method='greedy-mixed',
        )
        p = container.pack(
            a,
            dict(
                schema=1,
                method='greedy-mixed',
                shape=d['shape'],
                dtype='<f4',
                epsilon=0.5,
                details=d,
            ),
        )
        times = [0.05, 0.2, 0.5, 0.9, 1.1, 1.5, 1.9, 2.5]
        got = js_decode(b.pack_browser_archive([p]), times)
        self.assertNotIn('error', got, got)
        differs = False
        native = api.decode(p).positions
        for time, sample in zip(times, got['samples']):
            expected, mask = reference_sample(p, time)
            actual = np.array(sample['positions'], np.float32).reshape(1, 2)
            np.testing.assert_array_equal(sample['valid'], mask)
            np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-6)
            k = int(np.searchsorted(t, time)) - 1
            u = (time - t[k]) / (t[k + 1] - t[k])
            linear = (1 - u) * native[0, k] + u * native[0, k + 1]
            differs |= bool(np.max(np.abs(actual[0] - linear)) > 1e-4)
        self.assertTrue(
            differs, 'The test must distinguish stored curves from linear frame interpolation'
        )

    def test_sparse_bridge_contains_controls_not_dense_reconstruction(self):
        t = np.linspace(0, 1, 100)
        x = np.zeros((32, 100, 3), np.float32)
        x[:, :, 0] = t
        x[:, :, 1] = t * t
        p = api.encode(x, t, epsilon=0.002, method='greedy-mixed')
        blob = b.pack_browser_archive([p])
        h = b.browser_bundle_info(blob)
        self.assertEqual(h['packets'][0]['mode'], 'polynomial-runs')
        self.assertFalse(any(a['name'].endswith('/values') for a in h['arrays']))
        self.assertLess(h['raw_bytes'], x.nbytes // 4)
        self.assertEqual(blob, b.pack_browser_archive([p]))
