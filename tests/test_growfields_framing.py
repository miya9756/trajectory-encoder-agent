"""Stdlib framing guards; no coordinate codec or source-array loading."""

import json
import importlib.util
from pathlib import Path
import struct
import unittest
import zlib

spec = importlib.util.spec_from_file_location(
    'growfields_framing',
    Path(__file__).resolve().parents[1] / 'scripts/analyze_growfields_framing.py',
)
framing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(framing)


def packet(header=None, payload=b'abc'):
    if header is None:
        header = dict(
            version=1,
            compression='none',
            metadata={},
            raw_bytes=3,
            arrays=[dict(name='bytes', dtype='|u1', shape=[3], offset=0, bytes=3)],
        )
    raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    checksum = zlib.crc32(payload, zlib.crc32(raw))
    return struct.pack('<8sII', b'TRCODEC1', len(raw), checksum) + raw + payload


class FramingAnalysisContracts(unittest.TestCase):
    def test_first_accepted_hash_is_pinned_and_variable_repetitions_stay_visible(self):
        blob = b'first-accepted'
        sha = framing.digest(blob)
        row = dict(
            complete_bytes=len(blob),
            archive_sha256=sha,
            stable_packet_hashes=False,
            stable_complete_bytes=False,
            encode_repetitions=[
                dict(complete_bytes=len(blob), archive_sha256=sha),
                dict(complete_bytes=len(blob), archive_sha256=sha),
                dict(complete_bytes=len(blob) + 1, archive_sha256='a' * 64),
            ],
        )
        witness = framing.check_first_accepted_witness(row, blob)
        self.assertFalse(witness['stable_complete_bytes'])
        self.assertEqual(witness['complete_bytes_maximum'], len(blob) + 1)
        with self.assertRaisesRegex(ValueError, 'first verified'):
            framing.check_first_accepted_witness(row, b'changed')

    def test_complete_byte_decomposition_and_crc_check(self):
        blob = packet()
        header, header_bytes, payload = framing.parse_packet(blob)
        self.assertEqual(header_bytes + len(payload), len(blob))
        self.assertEqual(header['raw_bytes'], 3)
        with self.assertRaisesRegex(ValueError, 'CRC'):
            framing.parse_packet(blob[:-1] + b'x')

    def test_descriptor_dtypes_offsets_and_raw_lengths_are_checked(self):
        base = dict(
            version=1,
            compression='none',
            metadata={},
            raw_bytes=3,
            arrays=[dict(name='bytes', dtype='|u1', shape=[3], offset=0, bytes=3)],
        )
        for key, value in (('dtype', '|O8'), ('offset', 1), ('bytes', 2), ('shape', [True])):
            header = json.loads(json.dumps(base))
            header['arrays'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                framing.parse_packet(packet(header))

    def test_compressed_payload_is_opaque_and_not_decompressed(self):
        header = dict(
            version=1,
            compression='zstd',
            metadata={},
            raw_bytes=100,
            arrays=[dict(name='bytes', dtype='|u1', shape=[100], offset=0, bytes=100)],
        )
        actual, _, payload = framing.parse_packet(packet(header, b'opaque'))
        self.assertEqual(actual['raw_bytes'], 100)
        self.assertEqual(bytes(payload), b'opaque')
        with self.assertRaisesRegex(ValueError, 'decompression'):
            framing.nested(actual, payload, 'bytes')


if __name__ == '__main__':
    unittest.main()
