"""Exact row identities and routes of observed author archives, legacy and compact."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import observed
from trajectory_codec import container, integer_planes
from trajectory_codec.author import observed_identity as identity
from trajectory_codec.author import reference_observed as base
from trajectory_codec.author import reference_observed_mdz as spatial

LIMITS = dict(max_bytes=2 << 20, max_routes=65536)


def side(ids, labels=None, tracks=None, frames=9):
    tracks = len(ids) if tracks is None else tracks
    valid = np.ones((tracks, frames), bool)
    valid[::5, :2] = False
    out = dict(
        times=np.linspace(0.5, 4.0, frames),
        valid=valid,
        track_ids=ids,
        routes=np.arange(tracks, dtype='<u4')[::-1].copy(),
    )
    if labels is not None:
        out['organ_labels'] = labels
    return out


class IntegerPlanes(unittest.TestCase):
    def test_every_64_bit_integer_round_trips_in_the_narrowest_width(self):
        rng = np.random.default_rng(0)
        cases = {
            1: rng.integers(-100, 100, 500),
            2: rng.integers(-30000, 30000, 500),
            4: rng.integers(-(2**30), 2**30, 500),
            8: np.array([0, -1, 2**62, -(2**63), 2**63 - 1, 5], np.int64),
        }
        for width, values in cases.items():
            with self.subTest(width=width):
                stored = integer_planes.planes(values)
                self.assertEqual(stored.shape, (width, len(values)))
                np.testing.assert_array_equal(integer_planes.integers(stored), values)
        self.assertEqual(integer_planes.planes([]).shape, (1, 0))
        self.assertEqual(len(integer_planes.integers(integer_planes.planes([]))), 0)
        for bad in (np.zeros((3, 4), np.uint8), np.zeros((2, 4), np.int8), np.zeros(4, np.uint8)):
            with self.assertRaises(ValueError):
                integer_planes.integers(bad)


class ObservedIdentityPackets(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        ascending = np.sort(rng.choice(60000, 2000, replace=False)).astype('<u4')
        self.cases = {
            'ascending uint32': side(ascending),
            'descending uint64 beyond int64': side(
                (np.arange(40, dtype=np.uint64) * 7 + 2**63 + 11)[::-1].copy()
            ),
            'signed labels and ids': side(
                (np.arange(30, dtype=np.int16) * 3 - 40), (np.arange(30) % 4 - 2).astype(np.int8)
            ),
            'one row': side(np.array([9], np.uint8)),
        }

    def test_legacy_bytes_are_the_packet_these_archives_have_always_carried(self):
        for name, fields in self.cases.items():
            with self.subTest(name=name):
                old = container.pack(fields, dict(schema=1, kind=identity.KIND), compression='zstd')
                self.assertEqual(identity.pack(fields), old)
                self.assertEqual(identity.pack(fields, storage='legacy'), old)

    def test_both_packets_return_every_array_with_its_type(self):
        for name, fields in self.cases.items():
            for storage in identity.STORAGES:
                with self.subTest(name=name, storage=storage):
                    blob = identity.pack(fields, storage=storage)
                    tracks, frames = fields['valid'].shape
                    restored = identity.unpack(blob, tracks, frames, **LIMITS)
                    self.assertEqual(set(restored), set(fields))
                    for key, value in fields.items():
                        self.assertEqual(restored[key].dtype, value.dtype, key)
                        self.assertEqual(restored[key].tobytes(), value.tobytes(), key)

    def test_compact_rows_cost_about_a_byte_each(self):
        fields = self.cases['ascending uint32']
        legacy, compact = identity.pack(fields), identity.pack(fields, storage='compact')
        self.assertLess(len(compact) * 3, len(legacy))
        self.assertLess(len(compact), 2 * len(fields['track_ids']))

    def test_changed_compact_packets_are_refused(self):
        fields = self.cases['ascending uint32']
        tracks, frames = fields['valid'].shape
        arrays, meta = container.unpack(identity.pack(fields, storage='compact'))

        def repack(changed=arrays, metadata=meta):
            return container.pack(changed, metadata, level=19)

        def dtypes(**changes):
            return dict(meta, dtypes=dict(meta['dtypes'], **changes))

        mutations = [
            repack(metadata=dtypes(track_ids='<u1')),
            repack(metadata=dtypes(track_ids='<f4')),
            repack(metadata=dtypes(track_ids='uint32')),
            repack(metadata=dtypes(routes='<u8')),
            repack(metadata=dict(meta, coding='other')),
            repack(metadata=dict(meta, extra=1)),
            repack(metadata=dict(meta, schema=3)),
            repack(dict(arrays, track_ids=arrays['track_ids'][:, :-1])),
            repack(dict(arrays, track_ids=arrays['track_ids'].astype(np.int8))),
            repack(dict(arrays, routes=np.zeros((3, tracks), np.uint8))),
            repack(dict(arrays, more=arrays['routes'])),
            repack({k: v for k, v in arrays.items() if k != 'routes'}),
        ]
        for index, broken in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    identity.unpack(broken, tracks, frames, **LIMITS)
        blob = repack()
        for wrong in ((tracks + 1, frames), (tracks, frames + 1)):
            with self.assertRaises(ValueError):
                identity.unpack(blob, *wrong, **LIMITS)
        with self.assertRaises(ValueError):
            identity.unpack(blob, tracks, frames, max_bytes=2 << 20, max_routes=tracks - 1)
        with self.assertRaises(ValueError):
            identity.pack(fields, storage='smallest')
        with self.assertRaises(ValueError):
            identity.pack({k: v for k, v in fields.items() if k != 'routes'}, storage='compact')


class ObservedAuthorArchives(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'mdz'
        self.binary.write_bytes(b'pinned fake MDZ transport')
        self.binary.chmod(0o755)
        rng = np.random.default_rng(5)
        t = np.linspace(0, 1, 40)
        seed = rng.normal(size=(300, 3))
        self.x = (seed[:, None, :] * (1 + 0.2 * np.sin(4 * t)[None, :, None])).astype(np.float32)
        self.valid = np.ones(self.x.shape[:2], bool)
        self.valid[:40, :12] = False
        self.x[~self.valid] = np.nan
        self.times = np.arange(40, dtype=np.float64)
        self.ids = np.sort(rng.choice(10**6, 300, replace=False)).astype(np.uint64)
        self.labels = (np.arange(300) % 3).astype(np.int16)

    def run_transport(self, command, directory, budget, file_limit):
        Path(command[3]).write_bytes(Path(command[2]).read_bytes())
        return 0.0001

    def test_compact_identity_shrinks_the_archive_and_returns_the_same_record(self):
        sizes = {}
        for storage in ('legacy', 'compact'):
            with mock.patch.object(base, '_run', side_effect=self.run_transport):
                blob, metrics = spatial.encode_candidate(
                    self.x,
                    self.times,
                    self.valid,
                    0.001,
                    binary=self.binary,
                    profile='morton-basis16',
                    track_ids=self.ids,
                    organ_labels=self.labels,
                    identity_storage=storage,
                )
                record = spatial.decode_archive(blob, binary=self.binary)
            self.assertEqual(record.track_ids.dtype, self.ids.dtype)
            self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
            self.assertEqual(record.labels.tobytes(), self.labels.tobytes())
            np.testing.assert_array_equal(record.valid, self.valid)
            sizes[storage] = (len(blob), metrics['identity_packet_bytes'])
        self.assertLess(sizes['compact'][1], sizes['legacy'][1])
        self.assertEqual(
            sizes['legacy'][0] - sizes['compact'][0], sizes['legacy'][1] - sizes['compact'][1]
        )
        with mock.patch.object(base, '_run', side_effect=self.run_transport):
            default, _ = spatial.encode_candidate(
                self.x, self.times, self.valid, 0.001, binary=self.binary, profile='morton'
            )
            legacy, _ = spatial.encode_candidate(
                self.x,
                self.times,
                self.valid,
                0.001,
                binary=self.binary,
                profile='morton',
                identity_storage='legacy',
            )
        self.assertEqual(default, legacy)

    def test_the_selector_forwards_the_storage_to_author_rows_only(self):
        with mock.patch.object(observed, 'source_fingerprints', return_value={'test': 'stable'}):
            _, plan = observed.select_field_encoder(
                self.x,
                self.times,
                self.valid,
                0.01,
                candidates=['native-delta', 'mdz', 'mdz-morton-basis'],
                identity_storage='compact',
            )[:2]
            with self.assertRaises(ValueError):
                observed.select_field_encoder(
                    self.x, self.times, self.valid, 0.01, identity_storage='smallest'
                )
        rows = {row['label']: row for row in plan['candidates']}
        self.assertNotIn('identity_storage', rows['native-delta']['options'])
        for label in ('mdz', 'mdz-morton-basis'):
            self.assertEqual(rows[label]['status'], 'skipped')
            self.assertEqual(rows[label]['options']['identity_storage'], 'compact')
        self.assertEqual(plan['selected']['label'], 'native-delta')


if __name__ == '__main__':
    unittest.main()
