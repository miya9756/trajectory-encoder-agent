"""Audit saved GrowFields framing using only stdlib headers and byte lengths.

This does not decode coordinates, decompress payloads, load original arrays or
run encoders. Accepted-archive hashes and CRCs precede component accounting.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import zlib

METHODS = (
    'lossless',
    'delta',
    'delta2',
    'temporal',
    'grouped-motion',
    'grouped-plas',
    'affine',
    'rigid',
    'mdz',
    'hrtc',
    'pfpl',
    'sperr',
    'mixpiece',
)
PREFIX = struct.Struct('<8sII')
U64 = struct.Struct('<Q')
MAX_FILE = 8 << 20
LIMITS = dict(
    threads=1,
    address_space_bytes=128 << 20,
    cpu_seconds=10,
    per_file_bytes=MAX_FILE,
    cumulative_archive_bytes=64 << 20,
    header_bytes=1 << 20,
    maximum_arrays=64,
)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def identity(value):
    return digest(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    )


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE:
        raise ValueError('Analysis requires a bounded regular file: ' + str(path))
    return path.read_bytes()


def parse_packet(blob):
    """Check framing/CRC/descriptors without decompressing or interpreting arrays."""
    view = memoryview(blob)
    if len(view) < PREFIX.size:
        raise ValueError('Truncated numerical packet prefix')
    magic, size, checksum = PREFIX.unpack_from(view)
    if magic != b'TRCODEC1' or not 2 <= size <= LIMITS['header_bytes'] or 16 + size > len(view):
        raise ValueError('Invalid numerical packet header')
    header_bytes = bytes(view[16 : 16 + size])
    payload = view[16 + size :]
    if zlib.crc32(payload, zlib.crc32(header_bytes)) != checksum:
        raise ValueError('Numerical packet CRC differs')
    header = json.loads(header_bytes)
    if (
        not isinstance(header, dict)
        or header.get('version') != 1
        or header.get('compression') not in ('none', 'zstd')
        or type(header.get('raw_bytes')) is not int
        or not 0 <= header['raw_bytes'] <= 128 << 20
        or not isinstance(header.get('arrays'), list)
        or len(header['arrays']) > LIMITS['maximum_arrays']
        or not isinstance(header.get('metadata'), dict)
    ):
        raise ValueError('Unsupported bounded packet layout')
    offset = 0
    names = set()
    for array in header['arrays']:
        if (
            not isinstance(array, dict)
            or not isinstance(array.get('name'), str)
            or array['name'] in names
            or not isinstance(array.get('shape'), list)
            or len(array['shape']) > 4
            or any(type(n) is not int or n < 0 for n in array['shape'])
            or not isinstance(array.get('dtype'), str)
            or not re.fullmatch(r'[<>=|][biuf][1248]', array['dtype'])
        ):
            raise ValueError('Malformed numerical array descriptor')
        size = math.prod(array['shape']) * int(array['dtype'][-1])
        if (
            type(array.get('offset')) is not int
            or array['offset'] != offset
            or type(array.get('bytes')) is not int
            or array['bytes'] != size
            or offset + size > header['raw_bytes']
        ):
            raise ValueError('Numerical descriptor lengths differ')
        names.add(array['name'])
        offset += size
    if offset != header['raw_bytes'] or header['compression'] == 'none' and len(payload) != offset:
        raise ValueError('Packet payload length differs')
    return header, 16 + len(header_bytes), payload


def nested(header, payload, name):
    if header['compression'] != 'none':
        raise ValueError('Nested packet extraction would require decompression')
    matches = [a for a in header['arrays'] if a['name'] == name]
    if len(matches) != 1 or matches[0]['dtype'] != '|u1' or len(matches[0]['shape']) != 1:
        raise ValueError('Expected one nested byte-vector: ' + name)
    a = matches[0]
    return payload[a['offset'] : a['offset'] + a['bytes']]


def check_first_accepted_witness(row, blob):
    """Pin the retained first packet without discarding valid variable repeats."""
    sha = digest(blob)
    reps = row.get('encode_repetitions', [])
    if (
        len(blob) != row['complete_bytes']
        or sha != row['archive_sha256']
        or len(reps) != 3
        or reps[0]['archive_sha256'] != sha
        or reps[0]['complete_bytes'] != len(blob)
        or row.get('stable_packet_hashes') is not (len({r['archive_sha256'] for r in reps}) == 1)
        or row.get('stable_complete_bytes') is not (len({r['complete_bytes'] for r in reps}) == 1)
    ):
        raise ValueError('Accepted archive differs from its first verified encode witness')
    return dict(
        byte_scope='retained first accepted encode repetition, source-free decoded and audited',
        stable_packet_hashes=row['stable_packet_hashes'],
        stable_complete_bytes=row['stable_complete_bytes'],
        complete_bytes_minimum=min(r['complete_bytes'] for r in reps),
        complete_bytes_maximum=max(r['complete_bytes'] for r in reps),
        repetitions=[
            dict(complete_bytes=r['complete_bytes'], sha256=r['archive_sha256']) for r in reps
        ],
    )


def native_stream(blob):
    if len(blob) < 19 or bytes(blob[:11]) != b'TRCSTREAM1\n':
        raise ValueError('Invalid native trajectory stream')
    (size,) = U64.unpack_from(blob, 11)
    if not 2 <= size <= LIMITS['header_bytes'] or 19 + size > len(blob):
        raise ValueError('Invalid native trajectory stream header')
    outer = json.loads(bytes(blob[19 : 19 + size]))
    if (
        outer.get('version') != 1
        or outer.get('shape') != [2981, 97, 3]
        or outer.get('dtype') != '<f4'
        or outer.get('batch_tracks') != 128
    ):
        raise ValueError('Native study context differs from the frozen 128-track field')
    offset = 19 + size
    summaries = []
    raw = {}
    layouts = {}
    for index in range(24):
        if offset + 8 > len(blob):
            raise ValueError('Truncated native packet length')
        (count,) = U64.unpack_from(blob, offset)
        offset += 8
        if count < 16 or offset + count > len(blob):
            raise ValueError('Truncated native packet')
        packet = blob[offset : offset + count]
        offset += count
        h, header_bytes, payload = parse_packet(packet)
        expected_tracks = 128 if index < 23 else 37
        meta = h['metadata']
        if (
            meta.get('shape') != [expected_tracks, 97, 3]
            or meta.get('dtype') != '<f4'
            or meta.get('epsilon') != 0.5
        ):
            raise ValueError('Native packet lost the frozen source scope')
        arrays = {a['name']: a for a in h['arrays']}
        for name, array in arrays.items():
            raw[name] = raw.get(name, 0) + array['bytes']
        details = meta['details']
        layout = details.get('storage_layout', {}).get('name', 'absolute')
        layouts[layout] = layouts.get(layout, 0) + 1
        summary = dict(
            index=index,
            tracks=expected_tracks,
            complete_bytes=count,
            sha256=digest(packet),
            header_bytes=header_bytes,
            compressed_payload_bytes=len(payload),
            compression=h['compression'],
            layout=layout,
        )
        if details.get('format') == 'polynomial-runs':
            shape = details.get('storage_layout', {}).get(
                'controls_shape', arrays['controls']['shape']
            )
            if len(shape) != 2 or shape[1] != 3 or len(arrays['ends']['shape']) != 1:
                raise ValueError('Invalid declared polynomial control/segment shape')
            summary.update(
                polynomial_control_positions=shape[0],
                polynomial_segments=arrays['ends']['shape'][0],
            )
        diagnostic_bytes = 0
        if 'grouping' in details:
            # Count serialized JSON bytes only. No archive is rewritten.
            canonical = json.dumps(
                h, sort_keys=True, separators=(',', ':'), allow_nan=False
            ).encode()
            if len(canonical) + 16 != header_bytes:
                raise ValueError('Header is not the canonical encoder serialization')
            without = copy.deepcopy(h)
            del without['metadata']['details']['grouping']
            diagnostic_bytes = len(canonical) - len(
                json.dumps(without, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            )
        summary['grouping_diagnostic_json_bytes'] = diagnostic_bytes
        summaries.append(summary)
    if offset != len(blob):
        raise ValueError('Native stream has a trailing or missing packet')
    headers = sum(p['header_bytes'] for p in summaries)
    payloads = sum(p['compressed_payload_bytes'] for p in summaries)
    if 19 + size + 24 * 8 + headers + payloads != len(blob):
        raise ValueError('Native stream component sum differs')
    return dict(
        complete_bytes=len(blob),
        stream_header_bytes=19 + size,
        packet_length_bytes=24 * 8,
        packets=24,
        tracks_per_packet=128,
        final_packet_tracks=37,
        packet_header_bytes=headers,
        compressed_packet_payload_bytes=payloads,
        raw_component_bytes=raw,
        layouts=layouts,
        polynomial_packets=sum('polynomial_control_positions' in p for p in summaries),
        polynomial_control_positions=sum(
            p.get('polynomial_control_positions', 0) for p in summaries
        ),
        polynomial_segments=sum(p.get('polynomial_segments', 0) for p in summaries),
        grouping_diagnostic_json_bytes=sum(p['grouping_diagnostic_json_bytes'] for p in summaries),
        packet_summaries=summaries,
    )


def analyze(study):
    study = Path(study).resolve(strict=True)
    report_bytes = read(study / 'report.json')
    report = json.loads(report_bytes)
    protocol = report.get('protocol', {})
    rows = report.get('rows', [])
    if (
        report.get('status') != 'complete'
        or report.get('all_cases_passed') is not True
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('expected_cases') != 13
        or report.get('finished_cases') != 13
        or len(rows) != 13
        or {row.get('method') for row in rows} != set(METHODS)
        or any(row.get('status') != 'pass' for row in rows)
        or protocol.get('absolute_epsilon') != 0.5
        or protocol.get('data_shape') != [2981, 97, 3]
        or report.get('protocol_sha256') != identity(protocol)
    ):
        raise ValueError('Need the complete frozen, passing thirteen-method GrowFields study')
    protocol_bytes = read(study / 'protocol.json')
    if json.loads(protocol_bytes) != protocol:
        raise ValueError('Standalone and saved report protocols differ')
    bundle = read(study / 'measured-source.zip')
    if digest(bundle) != protocol['measured_source_zip_sha256']:
        raise ValueError('Measured numerical source snapshot changed')
    by_name = {row['method']: row for row in rows}
    analyses = []
    charged = 0
    for method in METHODS:
        row = by_name[method]
        path = Path(row['archive_path'])
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(study / 'trials'):
            raise ValueError('Accepted archive path escapes the study trials')
        blob = read(path)
        charged += len(blob)
        if charged > LIMITS['cumulative_archive_bytes']:
            raise MemoryError('Cumulative accepted archive input cap exceeded')
        witness = check_first_accepted_witness(row, blob)
        sha = digest(blob)
        header, framing, payload = parse_packet(blob)
        iblob = nested(header, payload, 'identity')
        ih, ihsize, ipayload = parse_packet(iblob)
        result = dict(
            method=method,
            archive_path=str(path.relative_to(study)),
            archive_sha256=sha,
            complete_bytes=len(blob),
            outer_header_bytes=framing,
            outer_compression=header['compression'],
            accepted_encode_witness=witness,
            identity=dict(
                complete_bytes=len(iblob),
                header_bytes=ihsize,
                compressed_payload_bytes=len(ipayload),
                raw_payload_bytes=ih['raw_bytes'],
                compression=ih['compression'],
                arrays=[
                    {key: a[key] for key in ('name', 'shape', 'dtype', 'bytes')}
                    for a in ih['arrays']
                ],
            ),
            accepted_error={
                key: row['independent_audit'][key]
                for key in ('max_error', 'rms_error', 'visible_samples')
            },
        )
        if method in METHODS[:8]:
            result['native_stream'] = native_stream(nested(header, payload, 'trajectories'))
            total = framing + len(iblob) + result['native_stream']['complete_bytes']
        else:
            streams = [
                dict(name=a['name'], bytes=a['bytes'])
                for a in header['arrays']
                if a['name'] != 'identity'
            ]
            stream_bytes = sum(a['bytes'] for a in streams)
            result.update(
                author_stream_bytes=stream_bytes,
                author_streams=streams,
                visibility_groups=header['metadata']['groups'],
                source_context=row['metrics']['prediction_context'],
            )
            if stream_bytes != row['metrics']['author_stream_bytes']:
                raise ValueError('Author stream metrics differ from their saved descriptors')
            total = framing + len(iblob) + stream_bytes
        if total != len(blob):
            raise ValueError('Complete archive component sum differs')
        analyses.append(result)
    by = {a['method']: a for a in analyses}
    temporal, hrtc = by['temporal'], by['hrtc']
    t = temporal['native_stream']
    gap = temporal['complete_bytes'] - hrtc['complete_bytes']
    framing_gap = (
        temporal['outer_header_bytes']
        + t['stream_header_bytes']
        + t['packet_length_bytes']
        + t['packet_header_bytes']
        - hrtc['outer_header_bytes']
    )
    payload_gap = t['compressed_packet_payload_bytes'] - hrtc['author_stream_bytes']
    identity_gap = temporal['identity']['complete_bytes'] - hrtc['identity']['complete_bytes']
    if payload_gap + framing_gap + identity_gap != gap:
        raise ValueError('Temporal/HRTC gap decomposition differs')
    return dict(
        schema=1,
        analysis='saved-accepted-growfields-framing-v1',
        analyzer=dict(
            path='scripts/analyze_growfields_framing.py', sha256=digest(read(Path(__file__)))
        ),
        inputs=dict(
            report=dict(path=str(study / 'report.json'), sha256=digest(report_bytes)),
            protocol=dict(path=str(study / 'protocol.json'), sha256=digest(protocol_bytes)),
            measured_source_zip_sha256=digest(bundle),
            measured_source_sha256=protocol['source_sha256'],
        ),
        limits=LIMITS,
        source_arrays_loaded=False,
        codecs_executed=False,
        payloads_decompressed=False,
        methods=analyses,
        visibility_context=protocol['visibility_context'],
        raw=protocol['raw'],
        temporal_hrtc=dict(
            complete_gap_bytes=gap,
            payload_gap_bytes=payload_gap,
            framing_gap_bytes=framing_gap,
            identity_gap_bytes=identity_gap,
            temporal_over_hrtc_percent=100 * gap / hrtc['complete_bytes'],
            temporal_reduction_needed_percent=100 * gap / temporal['complete_bytes'],
            temporal_header_fraction=t['packet_header_bytes'] / temporal['complete_bytes'],
            header_only_break_even_reduction_fraction=gap / t['packet_header_bytes'],
        ),
        interpretation=[
            'Only measured saved bytes and declared array shapes are attributed; no coordinate decoder, encoder or original-source array is invoked.',
            'Native packet compressed payload jointly contains controls, indexes, masks and clocks; it cannot be assigned compressed costs per array from these headers.',
            'Author native stream bytes include each author format own internal framing; stripping that framing is not assumed.',
            'Component bytes describe the retained first accepted packet; all three successful encode repetition sizes/hashes remain visible, including author output variability.',
            'Polynomial control positions are serialized control triples, not distinct knots, globally optimal allocations or an error guarantee between timestamps.',
            'Native temporal fitting is per trajectory; 128-track packets bound origins, entropy/layout context and framing. Three author visibility groups provide different stream contexts; they do not imply joint spatial motion prediction.',
            'Compact/shared headers, separating encoder-only diagnostics, and larger bounded entropy contexts are hypotheses for a subsequent frozen study. Required array descriptors, quantization, origins, masks and identities must still decode exactly; no redesigned compression win is measured here.',
            'Any header compression or common outer packing should be separately ablated for both native and author transports under equal coverage, error bounds and resource caps.',
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--check',
        action='store_true',
        help='Verify an existing result deterministically; do not overwrite it',
    )
    args = parser.parse_args(argv)
    # The numerical study uses CPU0. Use another permitted CPU for short stdlib
    # metadata work when possible, without acquiring its long heavy-job lock.
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (LIMITS['address_space_bytes'],) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (LIMITS['cpu_seconds'],) * 2)
    result = analyze(args.study_dir)
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.check:
        if read(args.output).decode() != encoded:
            raise ValueError('Saved framing analysis differs from the accepted archive headers')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(encoded)
    print(
        json.dumps(
            dict(
                status='pass',
                methods=len(result['methods']),
                result_sha256=digest(encoded.encode()),
                output=str(args.output),
                check_only=args.check,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
