"""Byte-only compact envelope validation; no numerical codec or source arrays."""

import hashlib
import json
import struct
import unittest
from unittest import mock
import zlib

import zstandard as zstd

from trajectory_codec import archive_envelope as envelope


def inner(payload=b'bounded-archive-state' * 2048):
    header = json.dumps(
        dict(
            version=1,
            compression='none',
            raw_bytes=len(payload),
            arrays=[
                dict(name='bytes', shape=[len(payload)], dtype='|u1', offset=0, bytes=len(payload))
            ],
            metadata={'kind': 'test-opaque-record'},
        ),
        sort_keys=True,
        separators=(',', ':'),
    ).encode()
    crc = zlib.crc32(payload, zlib.crc32(header))
    return struct.pack('<8sII', b'TRCODEC1', len(header), crc) + header + payload


def wrap_frame(raw, frame, *, raw_size=None, sha=None):
    header = envelope.PREFIX.pack(
        envelope.MAGIC,
        1,
        0,
        len(raw) if raw_size is None else raw_size,
        len(frame),
        hashlib.sha256(raw).digest() if sha is None else sha,
        zlib.crc32(frame),
        0,
    )
    return header[:-4] + struct.pack('<I', zlib.crc32(header[:-4])) + frame


def replace_fields(blob, **changes):
    names = (
        'magic',
        'version',
        'flags',
        'raw_size',
        'frame_size',
        'sha',
        'frame_crc',
        'header_crc',
    )
    fields = dict(zip(names, envelope.PREFIX.unpack_from(blob)))
    fields.update(changes)
    fields['header_crc'] = 0
    header = envelope.PREFIX.pack(*(fields[name] for name in names))
    return header[:-4] + struct.pack('<I', zlib.crc32(header[:-4])) + blob[envelope.PREFIX.size :]


class CompactEnvelopeContracts(unittest.TestCase):
    def test_lossless_roundtrip_and_retained_workspace_receipt(self):
        original = inner()
        compact = envelope.compact(original, max_work_bytes=32 << 20)
        record = envelope.unpack(compact, max_work_bytes=32 << 20)
        self.assertTrue(envelope.is_envelope(compact))
        self.assertFalse(envelope.is_envelope(original))
        self.assertEqual(record.inner, original)
        self.assertEqual(envelope.unwrap(compact, max_work_bytes=32 << 20), original)
        self.assertEqual(record.metadata['inner_sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(
            record.workspace_bytes,
            2 * len(compact) + 2 * len(original) + record.metadata['window_bytes'] + (1 << 20),
        )
        self.assertEqual(
            envelope.unpack(compact, max_work_bytes=record.workspace_bytes).inner, original
        )
        with self.assertRaises(MemoryError):
            envelope.unpack(compact, max_work_bytes=record.workspace_bytes - 1)

    def test_truncation_trailing_data_and_concatenated_frames_are_rejected(self):
        original = inner()
        compact = envelope.compact(original, max_work_bytes=32 << 20)
        frame = compact[envelope.PREFIX.size :]
        for bad in (
            compact[:10],
            compact[:-1],
            compact + b'extra',
            wrap_frame(original, frame + b'extra'),
            wrap_frame(original, frame + frame),
        ):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                envelope.unpack(bad, max_work_bytes=32 << 20)

    def test_header_frame_and_inner_hash_integrity_are_independent(self):
        compact = envelope.compact(inner(), max_work_bytes=32 << 20)
        bad_header = bytearray(compact)
        bad_header[24] ^= 1
        bad_frame = bytearray(compact)
        bad_frame[-1] ^= 1
        for bad in (bad_header, bad_frame, replace_fields(compact, sha=b'\0' * 32)):
            with self.subTest(), self.assertRaisesRegex(ValueError, 'CRC|SHA-256'):
                envelope.unpack(bad, max_work_bytes=32 << 20)

    def test_size_bombs_fail_before_decompressor_construction(self):
        compact = envelope.compact(inner(), max_work_bytes=32 << 20)
        bombs = (
            replace_fields(compact, raw_size=envelope.MAX_INNER_BYTES + 1),
            replace_fields(compact, raw_size=60 << 20),
        )
        with mock.patch.object(
            zstd, 'ZstdDecompressor', side_effect=AssertionError('must not allocate')
        ):
            for bad in bombs:
                with self.subTest(), self.assertRaises(MemoryError):
                    envelope.unpack(bad, max_work_bytes=32 << 20)

    def test_window_bomb_is_rejected_before_decompressor_construction(self):
        original = inner(b'x' * (2 << 20))
        parameters = zstd.ZstdCompressionParameters.from_level(
            1, source_size=len(original), window_log=21, write_checksum=1, write_content_size=1
        )
        frame = zstd.ZstdCompressor(compression_params=parameters).compress(original)
        self.assertGreater(zstd.get_frame_parameters(frame).window_size, envelope.MAX_WINDOW_BYTES)
        with mock.patch.object(
            zstd, 'ZstdDecompressor', side_effect=AssertionError('must not allocate')
        ):
            with self.assertRaisesRegex(MemoryError, 'window'):
                envelope.unpack(wrap_frame(original, frame), max_work_bytes=32 << 20)

    def test_exact_content_size_and_frame_checksum_are_required(self):
        original = inner()
        frames = (
            zstd.ZstdCompressor(write_content_size=False, write_checksum=True).compress(original),
            zstd.ZstdCompressor(write_content_size=True, write_checksum=False).compress(original),
        )
        with mock.patch.object(
            zstd, 'ZstdDecompressor', side_effect=AssertionError('must not allocate')
        ):
            for frame in frames:
                with self.subTest(), self.assertRaisesRegex(ValueError, 'content size|checksummed'):
                    envelope.unpack(wrap_frame(original, frame), max_work_bytes=32 << 20)

    def test_recursive_wrappers_and_non_record_inputs_are_rejected(self):
        compact = envelope.compact(inner(), max_work_bytes=32 << 20)
        with self.assertRaisesRegex(ValueError, 'Recursive'):
            envelope.compact(compact, max_work_bytes=32 << 20)
        frame = zstd.ZstdCompressor(write_content_size=True, write_checksum=True).compress(compact)
        with self.assertRaisesRegex(ValueError, 'Recursive'):
            envelope.unpack(wrap_frame(compact, frame), max_work_bytes=32 << 20)
        for blob in (b'TRCSTREAM1\n' + b'x' * 20, b'MSEQ0001' + b'x' * 20):
            with self.subTest(), self.assertRaisesRegex(ValueError, 'TRCODEC1'):
                envelope.compact(blob, max_work_bytes=32 << 20)
        with self.assertRaises(ValueError):
            envelope.unwrap(inner(), max_work_bytes=32 << 20)

    def test_unsupported_version_flags_and_bad_inner_crc_fail(self):
        compact = envelope.compact(inner(), max_work_bytes=32 << 20)
        for blob in (replace_fields(compact, version=2), replace_fields(compact, flags=1)):
            with self.subTest(), self.assertRaisesRegex(ValueError, 'Unsupported'):
                envelope.unpack(blob, max_work_bytes=32 << 20)
        bad_inner = inner()[:-1] + b'!'
        with self.assertRaisesRegex(ValueError, 'Inner archive CRC'):
            envelope.compact(bad_inner, max_work_bytes=32 << 20)

    def test_compaction_preflight_and_clear_optional_dependency_error(self):
        with mock.patch.object(
            zstd, 'ZstdCompressor', side_effect=AssertionError('must not allocate')
        ):
            with self.assertRaises(MemoryError):
                envelope.compact(inner(), max_work_bytes=1 << 20)
        original_import = __import__

        def unavailable(name, *args, **kwargs):
            if name == 'zstandard':
                raise ImportError('deliberately unavailable')
            return original_import(name, *args, **kwargs)

        with mock.patch('builtins.__import__', side_effect=unavailable):
            self.assertTrue(envelope.is_envelope(envelope.MAGIC))
            with self.assertRaisesRegex(ImportError, 'require the zstandard package'):
                envelope.compact(inner(), max_work_bytes=32 << 20)


if __name__ == '__main__':
    unittest.main()
