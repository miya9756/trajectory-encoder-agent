"""Native archive, coverage, preview and local HTTP resource contracts."""

import hashlib
import http.client
import io
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import player
from trajectory_codec import api, container


def archive(path, X, times, valid, *, batch=4, method='delta', epsilon=0.01, **options):
    identity = dict(version=1, shape=list(X.shape), dtype=X.dtype.str, batch_tracks=batch)
    raw = json.dumps(identity, separators=(',', ':')).encode()
    with Path(path).open('wb') as handle:
        handle.write(player.ARCHIVE_MAGIC)
        handle.write(player.U64.pack(len(raw)))
        handle.write(raw)
        for start in range(0, len(X), batch):
            blob = api.encode(
                X[start : start + batch],
                times,
                valid[start : start + batch],
                epsilon,
                method,
                threads=1,
                **options,
            )
            handle.write(player.U64.pack(len(blob)))
            handle.write(blob)


def preview(data):
    magic, length = player.TVIEW_PREFIX.unpack_from(data)
    assert magic == player.TVIEW_MAGIC
    meta = json.loads(data[12 : 12 + length])
    payload = memoryview(data)[12 + length :]
    arrays = {}
    for item in meta['layout']:
        arrays[item['name']] = np.frombuffer(
            payload, dtype=item['dtype'], count=int(np.prod(item['shape'])), offset=item['offset']
        ).reshape(item['shape'])
    assert sum(a.nbytes for a in arrays.values()) == len(payload)
    return meta, arrays


class NativePlayer(unittest.TestCase):
    def source(self):
        times = np.array([0.0, 0.03, 0.1, 0.4, 0.41, 1.0, 1.8])
        X = (1e8 + np.arange(11 * 7 * 3).reshape(11, 7, 3) * 0.125).astype(np.float64)
        valid = np.ones(X.shape[:2], bool)
        valid[0] = False
        valid[3, 2:4] = False
        X[~valid] = np.nan
        return X, times, valid

    def test_seek_index_and_preview_restore_global_ids_masks_times_and_dtype(self):
        X, t, v = self.source()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'native.trc'
            archive(path, X, t, v)
            with mock.patch.object(
                api, 'decode', side_effect=AssertionError('index must not decode')
            ):
                index = player.ArchiveIndex(path)
            self.assertEqual(len(index.packets), 3)
            self.assertEqual(
                [(p.row_start, p.row_stop) for p in index.packets], [(0, 4), (4, 8), (8, 11)]
            )
            data = player.make_preview(index, 1, max_tracks=3)
            meta, arrays = preview(data)
            self.assertEqual(meta['source_dtype'], 'float64')
            self.assertEqual(meta['shape'], [3, 7, 3])
            self.assertEqual(meta['source_shape'], [4, 7, 3])
            self.assertEqual(meta['original_ids'], [4, 5, 7])
            np.testing.assert_array_equal(arrays['times'], t)
            np.testing.assert_array_equal(arrays['valid'], v[[4, 5, 7]])
            np.testing.assert_array_equal(arrays['source_valid'], v[[4, 5, 7]])
            np.testing.assert_array_equal(arrays['retained'], np.ones(3))
            decoded = api.decode(index.packet_bytes(1))
            values = decoded.positions[[0, 1, 3]]
            expected = np.hypot.reduce(
                (values - arrays['positions'].astype(float)).reshape(-1, 3), axis=1
            ).max()
            self.assertEqual(meta['extra_float32_max_error'], expected)
            self.assertGreater(expected, 0)
            self.assertEqual(meta['preview_position_error_bound'], 0.01 + expected)
            self.assertEqual(data, player.make_preview(index, 1, max_tracks=3))

    def test_preview_positions_and_track_count_are_hard_capped(self):
        X = np.zeros((256, 2048, 2), np.float32)
        t = np.arange(2048, dtype=float)
        v = np.ones(X.shape[:2], bool)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bounded.trc'
            archive(path, X, t, v, batch=256)
            index = player.ArchiveIndex(path)
            meta, arrays = preview(player.make_preview(index, max_tracks=1024))
            self.assertEqual(meta['shape'], [128, 2048, 2])
            self.assertEqual(arrays['valid'].size, player.MAX_POSITIONS)
            for invalid in (0, 1025, True):
                with self.assertRaises(ValueError):
                    player.make_preview(index, max_tracks=invalid)

    def test_coverage_survives_preview_and_is_not_confused_with_invisibility(self):
        rng = np.random.default_rng(20261106)
        t = np.linspace(0.0, 1.0, 256)
        X = (100 * rng.normal(size=(31, len(t), 2)).cumsum(axis=1)).astype(np.float32)
        X = np.concatenate((X, np.full((1, len(t), 2), np.nan, np.float32)))
        v = np.isfinite(X).all(axis=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'coverage.trc'
            archive(
                path,
                X,
                t,
                v,
                batch=32,
                method='grouped-sparse',
                epsilon=0.04,
                ordering_mode='plas',
                plas_passes=1,
                storage_layout='auto',
                drop_fraction=0.25,
            )
            meta, arrays = preview(player.make_preview(player.ArchiveIndex(path)))
            self.assertEqual(meta['codec'], 'coverage-subset')
            self.assertGreater(meta['coverage']['dropped_tracks'], 0)
            np.testing.assert_array_equal(arrays['source_valid'], v)
            np.testing.assert_array_equal(
                arrays['valid'], arrays['source_valid'] & arrays['retained'][:, None]
            )
            self.assertEqual(arrays['retained'][-1], 1)
            self.assertFalse(arrays['source_valid'][-1].any())
            self.assertTrue(np.isnan(arrays['positions'][arrays['valid'] == 0]).all())

    def test_index_malformed_lengths_packet_limit_and_mutation_rejected(self):
        X, t, v = self.source()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / 'good.trc'
            archive(good, X, t, v)
            for data in (
                b'',
                player.ARCHIVE_MAGIC + player.U64.pack(65537),
                good.read_bytes()[:-1],
                good.read_bytes() + b'extra',
            ):
                bad = root / 'bad.trc'
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    player.ArchiveIndex(bad)
            with self.assertRaisesRegex(ValueError, 'packet-index'):
                player.ArchiveIndex(good, max_packets=2)
            index = player.ArchiveIndex(good)
            good.write_bytes(good.read_bytes() + b'x')
            with self.assertRaisesRegex(ValueError, 'changed'):
                index.packet_bytes(0)
            link = root / 'link.trc'
            link.symlink_to(good)
            with self.assertRaises(ValueError):
                player.ArchiveIndex(link)

    def test_corrupt_packet_checksum_and_nonfinite_float32_preview_rejected(self):
        X, t, v = self.source()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.trc'
            archive(path, X, t, v)
            index = player.ArchiveIndex(path)
            data = bytearray(path.read_bytes())
            # The seek-only index validates descriptors and allocation limits;
            # a full decode checks the packet checksum before returning pixels.
            packet = index.packets[0]
            data[packet.offset + 12] ^= 1
            path.write_bytes(data)
            changed = player.ArchiveIndex(path)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                player.make_preview(changed)
            X = np.full((2, 3, 2), 1e100)
            t = np.arange(3, dtype=float)
            v = np.ones((2, 3), bool)
            archive(path, X, t, v)
            with self.assertRaisesRegex(ValueError, 'float32 preview range'):
                player.make_preview(player.ArchiveIndex(path))

    def test_registry_bounded_listing_upload_spool_and_display_name(self):
        X, t, v = self.source()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / 'good.trc'
            archive(good, X, t, v)
            raw = good.read_bytes()
            for i in range(129):
                (root / f'{i:03}.trc').write_bytes(b'not indexed until requested')
            registry = player.ArchiveRegistry(root, max_upload_bytes=len(raw) + 10)
            try:
                listing = registry.refresh()
                self.assertEqual(len(listing), 128)
                self.assertTrue(registry.listing_truncated)
                uploaded = registry.upload(io.BytesIO(raw), len(raw), '../../display.trc')
                self.assertEqual(uploaded.name, 'display.trc')
                self.assertEqual(len(registry._entries), 128)
                self.assertEqual(len(list(registry.spool.iterdir())), 1)
                with self.assertRaises(MemoryError):
                    registry.upload(io.BytesIO(raw), len(raw))
                self.assertEqual(len(list(registry.spool.iterdir())), 1)
                with self.assertRaises(LookupError):
                    registry.index('../../etc/passwd')
            finally:
                registry.close()
            self.assertFalse(registry.spool.exists())

    def test_failed_upload_and_native_oversize_preflight_leave_no_spool(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = player.ArchiveRegistry(directory, max_upload_bytes=100)
            try:
                for stream, length in ((io.BytesIO(b'no'), 3), (io.BytesIO(b'bad'), 3)):
                    with self.assertRaises(ValueError):
                        registry.upload(stream, length)
                    self.assertFalse(list(registry.spool.iterdir()))
                with self.assertRaises(ValueError):
                    registry.upload(io.BytesIO(b'x'), 101)
                self.assertFalse(list(registry.spool.iterdir()))
            finally:
                registry.close()

    def test_absolute_request_deadline_propagates(self):
        with self.assertRaises(TimeoutError):
            with player._deadline(0.01):
                time.sleep(0.04)


class RegistryArchives(unittest.TestCase):
    """Archives of the common decoder registry open in the same player."""

    def test_a_mesh_and_a_labelled_field_open_as_one_packet_with_edges_and_labels(self):
        from tests.test_sparse_archive import field
        from trajectory_agent import player_fields
        from trajectory_codec import sparse_archive as sparse

        x, times = field()
        faces = np.array([[i, i + 1, i + 2] for i in range(len(x) - 2)], np.uint32)
        everywhere = np.ones(x.shape[:2], bool)
        mesh = sparse.encode_candidate(x, times, everywhere, 0.004, base='basis', triangles=faces)[
            0
        ]
        seen = everywhere.copy()
        seen[:20, :9] = False
        hidden = x.copy()
        hidden[~seen] = np.nan
        labels = (np.arange(len(x)) % 5).astype(np.uint16)
        points = sparse.encode_candidate(
            hidden, times, seen, 0.004, order='morton', base='basis', organ_labels=labels
        )[0]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'mesh.trc').write_bytes(mesh)
            (Path(d) / 'points.trc').write_bytes(points)
            index = player_fields.open_archive(Path(d) / 'mesh.trc')
            self.assertIsInstance(index, player_fields.FieldArchive)
            self.assertEqual(index.metadata()['scope'], 'mesh')
            self.assertEqual(index.metadata()['shape'], list(x.shape))
            self.assertEqual(index.packets[0].codec, 'basis+sparse')
            self.assertEqual(index.packets[0].epsilon, 0.004)
            meta, arrays = preview(player.make_preview(index))
            self.assertEqual((meta['v'], meta['labels'], meta['shape'][0]), (2, False, len(x)))
            self.assertEqual([row['name'] for row in meta['layout']][-1], 'edges')
            edges = arrays['edges']
            # Every vertex is kept, so every edge of the triangles is there once.
            expected = {
                tuple(sorted(e)) for f in faces for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
            }
            self.assertEqual({tuple(map(int, e)) for e in edges}, expected)
            self.assertEqual(meta['edges'], len(expected))
            self.assertTrue(arrays['valid'].all())
            self.assertLessEqual(float(np.abs(arrays['positions'] - x).max()), 0.004)
            # Fewer tracks keep only the edges among them.
            few, some = preview(player.make_preview(index, max_tracks=30))
            self.assertEqual(few['shape'][0], 30)
            self.assertLess(few['edges'], len(expected))
            self.assertTrue((some['edges'] < 30).all() if few['edges'] else True)
            with self.assertRaises(ValueError):
                player.make_preview(index, 1)
            (Path(d) / 'mesh.trc').write_bytes(mesh + b'x')
            with self.assertRaises(ValueError):
                player.make_preview(index)
            (Path(d) / 'pointer.trc').write_bytes(
                b'version https://git-lfs.github.com/spec/v1\noid sha256:'
                + b'0' * 64
                + b'\nsize 5\n'
            )
            with self.assertRaisesRegex(ValueError, 'git lfs pull'):
                player_fields.open_archive(Path(d) / 'pointer.trc')
            (Path(d) / 'pointer.trc').unlink()
            index = player_fields.open_archive(Path(d) / 'points.trc')
            self.assertEqual(index.packets[0].codec, 'morton+basis+sparse')
            meta, arrays = preview(player.make_preview(index))
            self.assertEqual((meta['v'], meta['labels'], meta['edges']), (2, True, 0))
            np.testing.assert_array_equal(arrays['labels'], labels)
            np.testing.assert_array_equal(arrays['valid'].astype(bool), seen)
            self.assertTrue(np.isnan(arrays['positions'][~seen]).all())
            # The registry lists and opens both kinds of archive.
            archive(Path(d) / 'native.trc', x[:8], times, everywhere[:8])
            registry = player.ArchiveRegistry(d)
            try:
                listed = {row['name']: row['id'] for row in registry.refresh()}
                self.assertEqual(set(listed), {'mesh.trc', 'points.trc', 'native.trc'})
                self.assertIsInstance(
                    registry.index(listed['points.trc']), player_fields.FieldArchive
                )
                self.assertIsInstance(registry.index(listed['native.trc']), player.ArchiveIndex)
                with self.assertRaises(ValueError):
                    registry.index(listed['mesh.trc'])
            finally:
                registry.close()


class PlatformLimits(unittest.TestCase):
    """A platform that refuses the address-space limit (macOS)."""

    def refuse(self):
        import resource

        def setrlimit(kind, limits):
            if kind == resource.RLIMIT_AS:
                raise ValueError('current limit exceeds maximum limit')

        return mock.patch.object(resource, 'setrlimit', side_effect=setrlimit)

    def test_a_measurement_stops_and_the_player_runs_and_says_so(self):
        from trajectory_codec.cli import set_limits

        affinity = mock.patch('os.sched_setaffinity', create=True)
        with self.refuse(), affinity, mock.patch.dict('os.environ'):
            with self.assertRaisesRegex(OSError, 'need Linux'):
                set_limits(1, 2048, 60)
            self.assertFalse(set_limits(1, 2048, 60, require_memory_limit=False))
        with mock.patch('resource.setrlimit'), affinity, mock.patch.dict('os.environ'):
            self.assertTrue(set_limits(1, 2048, 60))
        X = np.cumsum(np.full((6, 5, 3), 0.01, np.float32), axis=1)
        times = np.arange(5, dtype=np.float64)
        with tempfile.TemporaryDirectory() as d:
            archive(Path(d) / 'a.trc', X, times, np.ones((6, 5), bool))
            errors = io.StringIO()
            with self.refuse(), affinity, mock.patch.dict('os.environ'), mock.patch(
                'sys.stderr', errors
            ), mock.patch('sys.stdout', io.StringIO()):
                code = player.main(
                    ['export', str(Path(d) / 'a.trc'), '-o', str(Path(d) / 'a.tview')]
                )
            self.assertEqual(code, 0, errors.getvalue())
            self.assertIn('does not enforce the address-space limit', errors.getvalue())
            self.assertTrue((Path(d) / 'a.tview').is_file())


class PlayerHTTP(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        t = np.arange(4, dtype=float)
        X = np.arange(6 * 4 * 2, dtype=np.float32).reshape(6, 4, 2)
        v = np.ones(X.shape[:2], bool)
        archive(self.root / 'example.trc', X, t, v, batch=4)
        self.raw = (self.root / 'example.trc').read_bytes()
        self.server = player.PlayerServer(
            self.root, port=0, max_upload_bytes=len(self.raw) * 2, request_seconds=0.5
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True
        )
        self.thread.start()
        self.port = self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.thread.join(2)
        self.server.server_close()
        self.temporary.cleanup()

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            c.request(method, path, body=body, headers=headers or {})
            response = c.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            c.close()

    def test_local_listing_packet_and_static_assets(self):
        status, headers, data = self.request('GET', '/api/archives')
        self.assertEqual(status, 200)
        listing = json.loads(data)
        self.assertFalse(listing['truncated'])
        key = listing['archives'][0]['id']
        status, _, data = self.request('GET', '/api/archives/' + key)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['archive']['packet_count'], 2)
        status, _, data = self.request('GET', f'/api/archives/{key}/packets/1?max_tracks=1')
        self.assertEqual(status, 200)
        meta, arrays = preview(data)
        self.assertEqual(meta['original_ids'], [4])
        status, headers, _ = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn("script-src 'self'", headers['Content-Security-Policy'])
        self.assertEqual(self.request('GET', '/?preview=demo.tview')[0], 200)
        self.assertNotIn('Access-Control-Allow-Origin', headers)
        self.assertEqual(self.request('GET', '/../../etc/passwd')[0], 404)

    def test_origin_host_and_fixed_upload_lengths(self):
        self.assertEqual(
            self.request('GET', '/api/archives', headers={'Origin': 'https://external.example'})[0],
            403,
        )
        self.assertEqual(
            self.request('GET', '/api/archives', headers={'Host': 'external.example'})[0], 403
        )
        self.assertEqual(
            self.request(
                'POST',
                '/api/open',
                headers={
                    'Content-Length': str(len(self.raw) * 2 + 1),
                    'Content-Type': 'application/octet-stream',
                },
            )[0],
            413,
        )
        self.assertEqual(
            self.request(
                'POST',
                '/api/open',
                headers={
                    'Transfer-Encoding': 'chunked',
                    'Content-Length': '0',
                    'Content-Type': 'application/octet-stream',
                },
            )[0],
            400,
        )
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            c.putrequest('POST', '/api/open')
            c.putheader('Content-Type', 'application/octet-stream')
            c.endheaders()
            response = c.getresponse()
            self.assertEqual(response.status, 400)
            response.read()
        finally:
            c.close()
        status, _, data = self.request(
            'POST',
            '/api/open?name=uploaded.trc',
            body=self.raw,
            headers={
                'Content-Type': 'application/octet-stream',
                'Origin': f'http://127.0.0.1:{self.port}',
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(json.loads(data)['archive']['packet_count'], 2)
        self.assertEqual(len(list(self.server.registry.spool.iterdir())), 1)
        self.assertEqual(
            self.request(
                'POST',
                '/api/open',
                body=b'not-a-trc',
                headers={'Content-Type': 'application/octet-stream'},
            )[0],
            400,
        )
        self.assertEqual(len(list(self.server.registry.spool.iterdir())), 1)


if __name__ == '__main__':
    unittest.main()
