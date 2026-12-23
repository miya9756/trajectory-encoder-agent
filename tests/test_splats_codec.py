"""The .tgs container, its reference parts, block fields and decoder (the ``splats`` scope)."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from trajectory_agent.splats import select_splat_encoder
from trajectory_codec import container as packets
from trajectory_codec.splats import archive, container, reference, rows, tiles
from trajectory_codec.splats.audit import audit, rotation_angle, storage
from trajectory_common.archive_registry import decoder_route

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'splat_example_codec', ROOT / 'scripts' / 'make_splat_example.py'
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)
EPSILON = dict(position=0.002, rotvec=0.004)


def encode(position, rotvec, ply, **options):
    options.setdefault('candidates', ['blocks15'])
    options.setdefault('palette_entries', 64)
    options.setdefault('kmeans_iters', 2)
    return select_splat_encoder(position, rotvec, ply, dict(EPSILON), allow_reorder=True, **options)


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.position, cls.rotvec, _, cls.times, cls.ply = example.scene(1200, 20)
        cls.blob, cls.plan = encode(cls.position, cls.rotvec, cls.ply, times=cls.times)

    def test_every_row_and_frame_is_within_its_bound_in_the_original_order(self):
        decoded = archive.decode_archive(self.blob)
        for name, source in (('position', self.position), ('rotvec', self.rotvec)):
            got = getattr(decoded, name)
            self.assertEqual(got.shape, source.shape)
            self.assertEqual(got.dtype, np.float32)
            error = np.linalg.norm(got.astype(np.float64) - source, axis=-1)
            self.assertLessEqual(float(error.max()), EPSILON[name])
        angle = rotation_angle(decoded.rotvec, self.rotvec)
        self.assertLessEqual(float(angle.max()), EPSILON['rotvec'])
        self.assertEqual(decoded.times.tobytes(), self.times.tobytes())

    def test_static_rows_are_found_and_stored_once(self):
        index, start = archive.read(self.blob)
        self.assertEqual(index['static_rows'], 400)
        ref = archive.reference(self.blob, index, start)
        order = ref['order']
        self.assertEqual(sorted(order.tolist()), list(range(1200)))
        self.assertTrue(np.all(order[:400] % 3 == 0))
        error = np.linalg.norm(ref['static_position'] - self.position[order[:400], 0], axis=-1)
        self.assertLessEqual(float(error.max()), EPSILON['position'] / 2)
        for block in index['blocks']:
            fields = archive.decode_field(
                container.part(self.blob, index, start, block['position']),
                'position',
                block['start'],
                block['stop'],
                800,
                EPSILON['position'],
            )
            self.assertEqual(fields.shape, (800, block['stop'] - block['start'], 3))

    def test_storage_counts_every_byte_and_the_audit_passes(self):
        index, start = archive.read(self.blob)
        counted = storage(index, start)
        self.assertEqual(counted['total'], len(self.blob))
        self.assertEqual(sum(v for k, v in counted.items() if k != 'total'), len(self.blob))
        measured = audit(self.blob, self.position, self.rotvec, self.ply)
        self.assertTrue(measured['audit_passed'])
        self.assertEqual(measured['position']['samples'], 1200 * 20)
        selected = [c for c in self.plan['candidates'] if c['label'] == self.plan['selected']]
        self.assertEqual(selected[0]['complete_bytes'], len(self.blob))

    def test_appearance_is_decoded_in_the_original_order_with_its_errors_reported(self):
        decoded = archive.decode_archive(self.blob)
        a = decoded.attributes
        self.assertEqual(a['sh_degree'], 1)
        self.assertEqual(a['rest'].shape, (1200, 3, 3))
        self.assertLess(float(np.abs(a['log_scale'] - self.ply['scale']).max()), 0.2)
        self.assertLess(float(np.abs(a['dc'] - self.ply['dc']).max()), 0.2)
        sigmoid = 1 / (1 + np.exp(-self.ply['opacity'].astype(np.float64)))
        self.assertLessEqual(float(np.abs(a['opacity'] - sigmoid).max()), 0.5 / 255 + 1e-6)
        selected = [c for c in self.plan['candidates'] if c['label'] == self.plan['selected']]
        reported = selected[0]['audit']['appearance']
        self.assertIn('sh_rest_max_error', reported)

    def test_the_registry_names_the_decoder_and_the_file_never_does(self):
        route = decoder_route({'kind': container.KIND})
        self.assertEqual(route.module, 'trajectory_codec.splats.archive')
        self.assertEqual(route.record_scope, 'splats')
        index, _ = archive.read(self.blob)
        self.assertNotIn('module', json.dumps(index))


class ScaleField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.position, cls.rotvec, _, _, cls.ply = example.scene(900, 16)
        cls.scale = example.scale_field(cls.ply, 16)
        cls.epsilon = dict(EPSILON, scale=0.0005)
        cls.blob, cls.plan = select_splat_encoder(
            cls.position,
            cls.rotvec,
            cls.ply,
            dict(cls.epsilon),
            scale=cls.scale,
            allow_reorder=True,
            candidates=['blocks15'],
            palette_entries=64,
            kmeans_iters=2,
        )

    def test_the_scale_is_a_block_field_within_its_bound_and_static_rows_keep_theirs(self):
        index, start = archive.read(self.blob)
        self.assertEqual(container.fields(index), ('position', 'rotvec', 'scale'))
        self.assertEqual(index['static_rule'], container.STATIC_RULE_SCALE)
        self.assertEqual(index['static_rows'], 300)
        self.assertTrue(all('scale' in block for block in index['blocks']))
        decoded = archive.decode_archive(self.blob)
        error = np.linalg.norm(decoded.scale.astype(np.float64) - self.scale, axis=-1)
        self.assertLessEqual(float(error.max()), 0.0005)
        self.assertLess(float(self.scale.min()), 0.0)
        self.assertIsNone(decoded.attributes['log_scale'])
        measured = audit(self.blob, self.position, self.rotvec, self.ply, scale=self.scale)
        self.assertTrue(measured['audit_passed'])
        self.assertEqual(measured['scale']['samples'], 900 * 16)
        self.assertGreater(storage(index, start)['scale'], 0)

    def test_the_audit_needs_the_scale_source_exactly_when_the_file_has_a_field(self):
        with self.assertRaises(ValueError):
            audit(self.blob, self.position, self.rotvec, self.ply)
        with self.assertRaises(ValueError):
            select_splat_encoder(
                self.position,
                self.rotvec,
                self.ply,
                dict(EPSILON),
                scale=self.scale,
                allow_reorder=True,
            )
        with self.assertRaises(ValueError):
            select_splat_encoder(
                self.position, self.rotvec, self.ply, dict(self.epsilon), allow_reorder=True
            )


class DcField(unittest.TestCase):
    """A scene whose base colour changes: the SH DC is a field, the rest is held still."""

    @classmethod
    def setUpClass(cls):
        cls.position, cls.rotvec, _, _, cls.ply = example.scene(900, 16)
        sh = example.sh_field(cls.ply, 16)
        cls.dc = np.ascontiguousarray(sh[:, :, 0, :])
        # Held still: the time mean, shifted so that it differs clearly from the cloud's.
        cls.rest = (sh[:, :, 1:, :].mean(axis=1).transpose(0, 2, 1) + 0.3).astype(np.float32)
        cls.epsilon = dict(EPSILON, dc=0.02)
        cls.blob, cls.plan = select_splat_encoder(
            cls.position,
            cls.rotvec,
            cls.ply,
            dict(cls.epsilon),
            dc=cls.dc,
            rest=cls.rest,
            allow_reorder=True,
            candidates=['blocks15'],
            palette_entries=64,
            kmeans_iters=2,
        )

    def test_the_dc_is_a_block_field_within_its_bound_and_static_rows_keep_theirs(self):
        index, start = archive.read(self.blob)
        self.assertEqual(container.fields(index), ('position', 'rotvec', 'dc'))
        self.assertEqual(index['static_rule'], container.static_rule(('position', 'rotvec', 'dc')))
        self.assertIn('its SH DC within epsilon.dc / 2', index['static_rule'])
        # Rows 0, 3, 6, ... stand still, and the odd ones among them change colour: a row
        # whose colour changes is not static, so only rows 0, 6, 12, ... are.
        self.assertEqual(index['static_rows'], 150)
        decoded = archive.decode_archive(self.blob)
        error = np.linalg.norm(decoded.dc.astype(np.float64) - self.dc, axis=-1)
        self.assertLessEqual(float(error.max()), 0.02)
        self.assertIsNone(decoded.attributes['dc'])
        rms = lambda a, b: float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)))  # noqa: E731
        self.assertLess(rms(decoded.attributes['rest'], self.rest), 0.05)
        self.assertGreater(rms(decoded.attributes['rest'], self.ply['rest']), 0.2)
        measured = audit(
            self.blob, self.position, self.rotvec, self.ply, dc=self.dc, rest=self.rest
        )
        self.assertTrue(measured['audit_passed'])
        self.assertEqual(measured['dc']['samples'], 900 * 16)
        self.assertGreater(storage(index, start)['dc'], 0)
        self.assertIn('dc', self.plan['contract'])

    def test_the_dc_and_the_held_rest_go_together_and_need_their_bound(self):
        with self.assertRaises(ValueError):
            audit(self.blob, self.position, self.rotvec, self.ply)
        for options, epsilon in (
            (dict(dc=self.dc), self.epsilon),
            (dict(rest=self.rest), dict(EPSILON)),
            (dict(dc=self.dc, rest=self.rest), dict(EPSILON)),
            (dict(dc=self.dc, rest=self.rest[:, :, :1]), self.epsilon),
        ):
            with self.assertRaises(ValueError):
                select_splat_encoder(
                    self.position,
                    self.rotvec,
                    self.ply,
                    dict(epsilon),
                    allow_reorder=True,
                    **options,
                )

    def test_a_file_without_a_dc_field_keeps_its_rule_and_its_coded_dc(self):
        self.assertEqual(
            container.static_rule(('position', 'rotvec')),
            'a row is static when every frame keeps its position within epsilon.position / 2 '
            'and its rotation vector within epsilon.rotvec / 2 of frame 0, and the frame-0 '
            'state coded at half the bound stays within the whole bound at every frame',
        )
        position, rotvec, _, _, ply = example.scene(300, 8)
        blob, _ = encode(position, rotvec, ply)
        self.assertIsNotNone(archive.decode_archive(blob).attributes['dc'])


class Container(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        position, rotvec, _, _, ply = example.scene(300, 8)
        cls.blob, _ = encode(position, rotvec, ply)

    def test_a_changed_byte_in_any_part_is_refused(self):
        index, start = archive.read(self.blob)
        for row in index['parts']:
            corrupt = bytearray(self.blob)
            corrupt[start + row['offset'] + row['length'] // 2] ^= 1
            with self.assertRaises(ValueError):
                container.part(bytes(corrupt), index, start, row['name'])

    def test_truncated_and_foreign_files_are_refused(self):
        for bad in (self.blob[:-1], self.blob[:10], b'TGSQ0002' + self.blob[8:], b''):
            with self.assertRaises(ValueError):
                archive.read(bad)

    def test_the_index_is_validated_before_any_part_is_read(self):
        magic, version, length = container.PREFIX.unpack_from(self.blob)
        index = json.loads(self.blob[16 : 16 + length])
        for change in (
            dict(kind='something-else'),
            dict(frames=index['frames'] + 1),
            dict(static_rows=index['rows'] + 1),
            dict(blocks=index['blocks'][:-1] if len(index['blocks']) > 1 else []),
        ):
            changed = dict(index, **change)
            text = json.dumps(changed, separators=(',', ':')).encode()
            blob = (
                container.PREFIX.pack(magic, version, len(text)) + text + self.blob[16 + length :]
            )
            with self.assertRaises(ValueError):
                archive.read(blob)

    def test_pack_writes_offsets_lengths_and_checksums_of_every_part(self):
        index, start = archive.read(self.blob)
        offset = 0
        for row in index['parts']:
            self.assertEqual(row['offset'], offset)
            data = self.blob[start + offset : start + offset + row['length']]
            self.assertEqual(row['sha256'], hashlib.sha256(data).hexdigest())
            offset += row['length']
        self.assertEqual(start + offset, len(self.blob))


class Parts(unittest.TestCase):
    def test_static_grid_round_trip_is_within_half_the_bound(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(500, 3)).astype(np.float32)
        origin, step = reference.static_grid(values, 0.01)
        q, back = reference.quantize(values, origin, step)
        self.assertEqual(reference.dequantize(q, origin, step).tobytes(), back.tobytes())
        self.assertLessEqual(float(np.linalg.norm(back - values, axis=-1).max()), 0.01)

    def test_order_packet_round_trips_exactly(self):
        order = np.random.default_rng(2).permutation(4099).astype(np.int64)
        self.assertEqual(
            reference.decode_order(reference.encode_order(order), 4099).tolist(), order.tolist()
        )

    def test_morton_order_keeps_static_rows_first(self):
        rng = np.random.default_rng(3)
        first = rng.normal(size=(64, 3)).astype(np.float32)
        static = np.arange(64) % 4 == 0
        order = rows.stored_order(first, static)
        self.assertEqual(sorted(order.tolist()), list(range(64)))
        self.assertTrue(np.all(static[order[:16]]))

    def test_a_tile_outside_the_subset_is_refused_by_name(self):
        foreign = packets.pack({'x': np.zeros(3, np.float32)}, dict(kind='something-else'))
        with self.assertRaises(tiles.Refusal):
            tiles.check_tile(foreign, 3, 1, 0.1)

    def test_block_fields_name_their_field_frames_and_bound(self):
        position, rotvec, _, _, ply = example.scene(200, 6)
        blob, _ = encode(position, rotvec, ply)
        index, start = archive.read(blob)
        block = index['blocks'][0]
        packet = container.part(blob, index, start, block['rotvec'])
        moving = archive.moving_rows(index)
        with self.assertRaises(ValueError):
            tiles.unpack_field(
                packet, 'position', block['start'], block['stop'], moving, EPSILON['rotvec']
            )
        with self.assertRaises(ValueError):
            tiles.unpack_field(packet, 'rotvec', block['start'], block['stop'], moving, 0.5)


if __name__ == '__main__':
    unittest.main()
