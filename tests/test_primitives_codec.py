"""The .4evs codec of 4EVER scenes: format, round trip, audit and conformance."""

import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from trajectory_codec.primitives import audit, bounded_positions, fever4d, lifespan_blocks
from trajectory_codec.primitives import ordering, planes
from trajectory_codec.primitives import stream_archive
from trajectory_common import catalogue

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'primitive_example', ROOT / 'scripts' / 'make_primitive_example.py'
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)

# A small scene written by viewer/compress_4ever.py of the 4EVER repository
# (commit 2d61f98, Pillow 13.0.0) with --sh raw --segment-frames 10.
CONFORMANCE = dict(
    scene=dict(n=3000, seed=11, sh_mask=0b0010),
    scene_sha256='23d946912bdda893f0d65c95986db5af1d24c7ed14a24036aee06471f9b240ec',
    archive_sha256='4833bc652899ce5d2255e9d62e924289a4d1e26c9106dd2f1a1acd6cbac63bae',
    decoded_sha256='2cdda0a4c2a79df330b37454a96da019fbb07d8718afdf46b2af6e3c886fb206',
    pillow='13.0.0',
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scene(n=9000, **options):
    return example.scene(n, **options)


class Format(unittest.TestCase):
    def test_parse_reads_the_viewer_layout_and_refuses_everything_else(self):
        data = scene(5000, ppisp=True)
        h, splat, motion, sh_words = fever4d.parse(data)
        self.assertEqual(h['n'], 5000)
        self.assertEqual([level[0] for level in h['levels']], [1, 2, 3])
        fields = fever4d.unpack_fields(splat, motion, sh_words, h['levels'])
        self.assertEqual(fever4d.pack_fields(fields, h['header'], h['levels']), data)
        self.assertEqual(fever4d.file_bytes(5000, h['levels'], len(h['header'])), len(data))
        broken = bytearray(data)
        struct.pack_into('<I', broken, 60, 0)  # appearance model 'neural'
        bad = [
            b'nothing',
            data[:100],
            data + b'\0',
            data[:-4],
            bytes(broken),
        ]
        for value in bad:
            with self.subTest(size=len(value)), self.assertRaises(ValueError):
                fever4d.parse(value)

    def test_fp16_order_mapping_is_a_monotone_bijection(self):
        codes = np.arange(1 << 16, dtype=np.uint16)
        ordered = planes.half_to_ordered(codes)
        self.assertTrue(np.array_equal(planes.ordered_to_half(ordered), codes))
        self.assertEqual(len(np.unique(ordered)), 1 << 16)
        with np.errstate(invalid='ignore'):
            values = codes.view(np.float16).astype(np.float64)
        finite = np.isfinite(values) & ~(codes == 0x8000)
        rank = np.argsort(ordered[finite], kind='stable')
        self.assertTrue(np.all(np.diff(values[finite][rank]) >= 0))

    def test_z_order_grid_places_every_item_once(self):
        for n in (1, 3, 4, 5, 4096, 5000, 70000):
            width, height, x, y = planes.z_order_grid(n)
            self.assertEqual((width, height), planes.grid_size(n))
            self.assertIn(width, (height, 2 * height))
            self.assertEqual(len(set(zip(x.tolist(), y.tolist()))), n)
            self.assertTrue(x.max() < width and y.max() < height)

    def test_orders_match_the_catalogue(self):
        self.assertEqual(ordering.ORDERS, catalogue.PRIMITIVE_ORDERS)


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = scene()
        cls.palette = stream_archive.prepare(
            cls.source, palette_size=64, kmeans_iters=2, segment_frames=10
        )
        cls.raw = stream_archive.prepare(cls.source, sh='raw', segment_frames=10)

    def roundtrip(self, prepared, order='morton'):
        blob, metrics = stream_archive.encode(prepared, order=order)
        permutation = metrics.pop('permutation')
        record = stream_archive.decode_archive(blob)
        return blob, metrics, permutation, record

    def test_both_sh_modes_pass_the_audit_and_keep_every_non_sh_field(self):
        for prepared in (self.palette, self.raw):
            with self.subTest(sh=prepared.sh_mode):
                blob, metrics, permutation, record = self.roundtrip(prepared)
                report = audit.audit(prepared, record, permutation)
                self.assertEqual(report['primitives'], 9000)
                self.assertEqual(record.scope, 'primitives')
                self.assertEqual(
                    sum(metrics['part_bytes'].values()) + metrics['index_bytes'], len(blob)
                )
                if prepared.sh_mode == 'raw':
                    self.assertEqual(report['sh_error']['max_primitive_l2'], 0.0)
                else:
                    self.assertGreater(report['sh_error']['max_primitive_l2'], 0.0)
                    self.assertEqual(record.metadata['palette_size'], 64)

    def test_slices_of_rows_unpack_and_audit_like_the_whole_scene(self):
        prepared = self.palette
        blob, metrics, permutation, record = self.roundtrip(prepared)
        whole = audit.audit(prepared, record, permutation)
        packed = stream_archive.to_4ever(record)
        _, splat, motion, sh_words = fever4d.parse(self.source)
        reference = fever4d.unpack_fields(splat, motion, sh_words, prepared.h['levels'])
        original = fever4d.UNPACK_ROWS
        fever4d.UNPACK_ROWS = 1000  # 9 slices, the last one short
        try:
            sliced = fever4d.unpack_fields(splat, motion, sh_words, prepared.h['levels'])
            report = audit.audit(prepared, record, permutation)
            self.assertEqual(stream_archive.to_4ever(record), packed)
            broken = np.array(permutation)
            broken[[4500, 8999]] = broken[[8999, 4500]]
            with self.assertRaises(ValueError):
                audit.audit(prepared, record, broken)
        finally:
            fever4d.UNPACK_ROWS = original
        for name in fever4d.FIELD_NAMES:
            self.assertTrue(np.array_equal(sliced[name], reference[name]))
        for a, b in zip(sliced['sh'], reference['sh']):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(
            report['sh_error']['max_primitive_l2'], whole['sh_error']['max_primitive_l2']
        )
        for a, b in zip(report['sh_error']['degrees'], whole['sh_error']['degrees']):
            self.assertEqual(
                (a['max_abs'], a['largest_source_coefficient']),
                (b['max_abs'], b['largest_source_coefficient']),
            )
            self.assertAlmostEqual(a['rms'], b['rms'], places=12)

    def test_every_primitive_lies_in_a_block_that_covers_its_visible_segments(self):
        prepared = self.palette
        first, last, frames, segments = lifespan_blocks.segments(prepared.fields, prepared.h, 10)
        self.assertEqual((frames, segments), (31, 4))
        seen = np.zeros(prepared.count, bool)
        for block_first, block_last, idx in prepared.blocks:
            self.assertFalse(seen[idx].any())
            seen[idx] = True
            self.assertTrue(np.all(first[idx] == block_first))
            self.assertTrue(np.all(last[idx] <= block_last))
        self.assertTrue(seen.all())
        self.assertGreater(len(prepared.blocks), 1)

    def test_the_audit_refuses_a_wrong_pairing_or_a_changed_primitive(self):
        _, _, permutation, record = self.roundtrip(self.raw)
        swapped = permutation.copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        with self.assertRaises(ValueError):
            audit.audit(self.raw, record, swapped)
        changed = dict(record.attributes)
        changed['scale'] = changed['scale'].copy()
        changed['scale'][5, 1] ^= 1
        with self.assertRaises(ValueError):
            audit.audit(
                self.raw,
                type(record)(record.header, changed, record.sh, record.metadata),
                permutation,
            )
        with self.assertRaises(ValueError):
            audit.audit(self.raw, record, permutation[:-1])

    def test_plas_changes_only_the_order(self):
        blob, metrics, permutation, record = self.roundtrip(self.palette, 'morton+plas')
        audit.audit(self.palette, record, permutation)
        self.assertGreaterEqual(metrics['order']['plas_tiles'], 1)
        morton, _ = stream_archive.encode(self.palette, order='morton')
        self.assertNotEqual(blob, morton)

    def test_to_4ever_writes_a_file_the_parser_accepts(self):
        _, _, permutation, record = self.roundtrip(self.raw)
        data = stream_archive.to_4ever(record)
        h, splat, motion, sh_words = fever4d.parse(data)
        self.assertEqual(h['header'], self.raw.h['header'])
        fields = fever4d.unpack_fields(splat, motion, sh_words, h['levels'])
        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(len(permutation))
        restored = fever4d.select(fields, inverse)
        self.assertEqual(fever4d.pack_fields(restored, h['header'], h['levels']), self.source)


class BoundedCentres(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = scene()
        cls.exact = stream_archive.prepare(cls.source, sh='raw', segment_frames=10)

    def prepared(self, bound, unit='scene'):
        return stream_archive.prepare(
            self.source,
            sh='raw',
            segment_frames=10,
            position_bound=bound,
            position_bound_unit=unit,
        )

    def test_snapping_stays_within_the_bound_on_every_kind_of_fp16_value(self):
        rng = np.random.default_rng(3)
        pos = rng.integers(0, 0x10000, (20000, 3)).astype(np.uint16)
        pos[:6] = [
            [0x0000, 0x8000, 0x0001],  # +0, -0, smallest subnormal
            [0x8001, 0x7BFF, 0xFBFF],  # largest finite values
            [0x03FF, 0x83FF, 0x0400],  # around the smallest normal
            [0x3C00, 0xBC00, 0x0000],
            [0x7C00, 0xFC00, 0x7E00],  # infinities and a NaN stay as they are
            [0x7BFE, 0xFBFE, 0x8000],
        ]
        scales = rng.integers(0, 256, (20000, 3)).astype(np.uint8)
        for bound, unit in ((1e-3, 'scene'), (10.0, 'scene'), (0.5, 'smallest-axis')):
            with self.subTest(bound=bound, unit=unit):
                moved = bounded_positions.snap(pos, scales, bound, unit)
                limit = bounded_positions.limits(scales, bound, unit)
                self.assertTrue(bounded_positions.within(pos, moved, limit).all())
                self.assertTrue(np.array_equal(moved[4], pos[4]))
                self.assertGreater(np.mean(np.any(moved != pos, 1)), 0.3)
                finite = np.isfinite(pos.view(np.float16)).all(1)
                self.assertTrue(np.isfinite(moved[finite].view(np.float16)).all())
        # A scale code of 0 is a zero scale: a relative bound cannot move that centre.
        zero = scales.copy()
        zero[:, 0] = 0
        same = bounded_positions.snap(pos, zero, 0.5, 'smallest-axis')
        self.assertTrue(np.array_equal(same.view(np.float16), pos.view(np.float16), True))

    def test_bounds_must_be_finite_positive_numbers_in_a_known_unit(self):
        for bound, unit in (
            (0, 'scene'),
            (-1.0, 'scene'),
            (float('nan'), 'scene'),
            (float('inf'), 'scene'),
            (True, 'scene'),
            ('0.1', 'scene'),
            (0.1, 'metres'),
        ):
            with self.subTest(bound=bound, unit=unit):
                with self.assertRaises(ValueError):
                    bounded_positions.check(bound, unit)
                with self.assertRaises(ValueError):
                    stream_archive.prepare(
                        self.source, sh='raw', position_bound=bound, position_bound_unit=unit
                    )

    def test_a_bounded_archive_is_version_1_audited_against_the_source_centres(self):
        exact_blob, exact_metrics = stream_archive.encode(self.exact)
        for bound, unit in ((0.01, 'scene'), (0.5, 'smallest-axis')):
            with self.subTest(bound=bound, unit=unit):
                prepared = self.prepared(bound, unit)
                blob, metrics = stream_archive.encode(prepared)
                permutation = metrics.pop('permutation')
                record = stream_archive.decode_archive(blob)
                self.assertEqual(stream_archive.read_index(blob)[0]['version'], 1)
                report = audit.audit(prepared, record, permutation)
                self.assertNotIn('pos', report['exact_fields'])
                self.assertEqual(report['positions']['unit'], unit)
                self.assertGreater(report['positions']['moved_primitives'], 0)
                self.assertLessEqual(report['positions']['max_error_over_limit'], 1.0)
                self.assertLessEqual(
                    metrics['part_bytes']['pos_lo'], exact_metrics['part_bytes']['pos_lo']
                )
                # Every other field equals the source; the centres differ only within the bound.
                for name in fever4d.FIELD_NAMES:
                    same = np.array_equal(
                        record.attributes[name], self.exact.fields[name][permutation]
                    )
                    self.assertEqual(same, name != 'pos', name)
        report = audit.audit(
            self.exact, stream_archive.decode_archive(exact_blob), exact_metrics['permutation']
        )
        self.assertIsNone(report['positions'])
        self.assertIn('pos', report['exact_fields'])

    def test_the_audit_refuses_a_centre_outside_its_bound(self):
        prepared = self.prepared(0.01)
        pos = prepared.fields['pos'].copy()
        pos[7] = planes.ordered_to_half(planes.half_to_ordered(pos[7:8]) ^ 0x0400)[0]
        wrong = dataclasses.replace(prepared, fields=dict(prepared.fields, pos=pos))
        blob, metrics = stream_archive.encode(wrong)
        with self.assertRaisesRegex(ValueError, 'outside the position bound'):
            audit.audit(wrong, stream_archive.decode_archive(blob), metrics['permutation'])
        # The archive must also hold exactly the centres the encoder assigned.
        blob, metrics = stream_archive.encode(prepared)
        with self.assertRaisesRegex(ValueError, 'field pos'):
            audit.audit(
                dataclasses.replace(prepared, fields=dict(prepared.fields, pos=pos)),
                stream_archive.decode_archive(blob),
                metrics['permutation'],
            )


class Index(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = stream_archive.prepare(scene(5000), sh='raw', segment_frames=10)
        cls.blob, metrics = stream_archive.encode(cls.prepared)
        cls.permutation = metrics['permutation']
        cls.index, cls.start = stream_archive.read_index(cls.blob)

    def rewrite(self, change):
        index = json.loads(json.dumps(self.index))
        change(index)
        raw = json.dumps(index, separators=(',', ':')).encode()
        return (
            stream_archive.STREAM_MAGIC
            + struct.pack('<2I', 1, len(raw))
            + raw
            + self.blob[self.start :]
        )

    def test_unchanged_index_round_trips(self):
        self.assertEqual(self.rewrite(lambda index: None), self.blob)

    def test_malformed_archives_are_refused_before_any_payload_is_read(self):
        cases = {
            'magic': b'4EVX' + self.blob[4:],
            'version': self.blob[:8] + struct.pack('<I', 2) + self.blob[12:],
            'truncated': self.blob[:20],
            'count': self.rewrite(
                lambda i: i['blocks'][0].update(count=i['blocks'][0]['count'] + 1)
            ),
            'grid': self.rewrite(lambda i: i['blocks'][0].update(width=1)),
            'segment': self.rewrite(lambda i: i['blocks'][0].update(last_segment=99)),
            'offset': self.rewrite(
                lambda i: i['blocks'][0]['images'][0].update(offset=len(self.blob))
            ),
            'mode': self.rewrite(lambda i: i['sh'].update(mode='lossy')),
            'extra key': self.rewrite(lambda i: i.update(module='os')),
            'bool': self.rewrite(lambda i: i.update(primitives=True)),
        }
        for name, blob in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                stream_archive.read_index(blob)

    def test_missing_images_and_corrupt_payloads_fail_decoding(self):
        no_sh = self.rewrite(lambda i: i['blocks'][0]['images'].pop())
        with self.assertRaises(ValueError):
            stream_archive.decode_archive(no_sh)
        ref = self.index['blocks'][0]['images'][0]
        at = self.start + ref['offset'] + ref['length'] // 2
        corrupt = self.blob[:at] + bytes([self.blob[at] ^ 0xFF]) + self.blob[at + 1 :]
        # WebP carries no checksum: a damaged image fails to decode or the audit.
        with self.assertRaises(Exception):
            record = stream_archive.decode_archive(corrupt)
            audit.audit(self.prepared, record, self.permutation)
        with self.assertRaises(MemoryError):
            stream_archive.decode_archive(self.blob, max_work_bytes=1 << 16)


class Conformance(unittest.TestCase):
    """The bytes of compress_4ever.py in the 4EVER repository."""

    def test_decoder_and_encoder_reproduce_the_recorded_upstream_files(self):
        data = example.scene(
            CONFORMANCE['scene']['n'],
            seed=CONFORMANCE['scene']['seed'],
            sh_mask=CONFORMANCE['scene']['sh_mask'],
        )
        if sha(data) != CONFORMANCE['scene_sha256']:
            self.skipTest('This NumPy generates a different example scene')
        prepared = stream_archive.prepare(data, sh='raw', segment_frames=10)
        blob, _ = stream_archive.encode(prepared)
        # Lossless WebP decodes to the same pixels everywhere; its encoder's
        # bytes depend on the libwebp that Pillow bundles.
        self.assertEqual(
            sha(stream_archive.to_4ever(stream_archive.decode_archive(blob))),
            CONFORMANCE['decoded_sha256'],
        )
        import PIL

        if PIL.__version__ == CONFORMANCE['pillow']:
            self.assertEqual(sha(blob), CONFORMANCE['archive_sha256'])

    @unittest.skipUnless(
        os.environ.get('FEVER4D_UPSTREAM_SCRIPT'),
        'set FEVER4D_UPSTREAM_SCRIPT to the 4EVER repository viewer/compress_4ever.py',
    )
    def test_bytes_equal_a_live_run_of_the_upstream_script(self):
        script = os.environ['FEVER4D_UPSTREAM_SCRIPT']
        data = scene(9000)
        with tempfile.TemporaryDirectory() as name:
            source = Path(name) / 'scene.4ever'
            source.write_bytes(data)
            for sh in ('palette', 'raw'):
                with self.subTest(sh=sh):
                    out = Path(name) / (sh + '.4evs')
                    done = subprocess.run(
                        [
                            sys.executable,
                            '-I',
                            script,
                            'encode',
                            str(source),
                            str(out),
                            '--sh',
                            sh,
                            '--palette-size',
                            '64',
                            '--kmeans-iters',
                            '2',
                            '--segment-frames',
                            '10',
                        ],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    self.assertEqual(done.returncode, 0, done.stderr)
                    prepared = stream_archive.prepare(
                        data, sh=sh, palette_size=64, kmeans_iters=2, segment_frames=10
                    )
                    blob, _ = stream_archive.encode(prepared)
                    self.assertEqual(blob, out.read_bytes())


if __name__ == '__main__':
    unittest.main()
