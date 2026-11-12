#!/usr/bin/env python3
"""Count saved temporal records without payload decompression or XYZ decoding."""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import struct
import time
import zlib

PREFIX = struct.Struct("<8sII")
U64 = struct.Struct("<Q")
STREAM_MAGIC = b"TRCSTREAM1\n"
MAX_ARCHIVE = 32 << 20
MAX_HEADER = 1 << 20
MAX_PACKET_RAW = 16 << 20
RATIOS = (0.0001, 0.0005, 0.001)
LOCK = Path("/tmp/trajectory-baseline-one-build.lock")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def packet(value):
    """Validate framing, checksum and descriptors; never decompress payload."""
    value = memoryview(value)
    if len(value) < PREFIX.size:
        raise ValueError("Truncated packet prefix")
    magic, size, checksum = PREFIX.unpack_from(value)
    if magic != b"TRCODEC1" or not 0 < size <= MAX_HEADER or PREFIX.size + size > len(value):
        raise ValueError("Invalid packet header extent")
    header_bytes = value[PREFIX.size : PREFIX.size + size]
    header = json.loads(header_bytes.tobytes())
    payload = value[PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(header_bytes)) != checksum:
        raise ValueError("Saved packet checksum differs")
    raw = header.get("raw_bytes")
    if (
        header.get("version") != 1
        or header.get("compression") not in ("none", "zstd")
        or type(raw) is not int
        or not 0 <= raw <= MAX_ARCHIVE
    ):
        raise ValueError("Unsupported bounded packet format")
    if header["compression"] == "none" and len(payload) != raw:
        raise ValueError("Uncompressed packet extent differs")
    descriptors = {}
    offset = 0
    arrays = header.get("arrays")
    if not isinstance(arrays, list) or not 1 <= len(arrays) <= 16:
        raise ValueError("Invalid numerical descriptors")
    for item in arrays:
        name, shape, dtype = item.get("name"), item.get("shape"), item.get("dtype")
        match = re.fullmatch(r"[<>|=][biuf]([1248])", dtype or "")
        if (
            not isinstance(name, str)
            or name in descriptors
            or not match
            or not isinstance(shape, list)
            or len(shape) > 3
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("Invalid array identity")
        length = math.prod(shape) * int(match[1])
        if item.get("offset") != offset or item.get("bytes") != length or offset + length > raw:
            raise ValueError("Inconsistent numerical extents")
        descriptors[name] = item
        offset += length
    if offset != raw:
        raise ValueError("Undescribed numerical payload")
    return header, descriptors, payload, PREFIX.size + size


def inspect(row, archive_root=None):
    path = (
        archive_root / row["trial_id"] / "native.mtrc"
        if archive_root
        else Path(row["archive_path"])
    )
    size = path.stat().st_size
    if not 0 < size <= MAX_ARCHIVE or size != row["complete_bytes"]:
        raise ValueError("Archive size differs from bounded saved witness")
    blob = path.read_bytes()
    digest = sha(blob)
    if digest != row["archive_sha256"]:
        raise ValueError("Archive SHA-256 differs from frozen native evidence")
    header, arrays, payload, outer_header = packet(blob)
    identity = header["metadata"]
    shape = row["metrics"]["source_shape"]
    if (
        header["compression"] != "none"
        or set(arrays) != {"topology", "trajectories"}
        or identity.get("kind") != "fixed-topology-mesh"
        or identity.get("shape") != shape
        or identity.get("dtype") != "<f4"
        or identity.get("full_coverage") is not True
    ):
        raise ValueError("Unexpected native geometry identity")
    for name in arrays:
        if arrays[name]["dtype"] != "|u1" or len(arrays[name]["shape"]) != 1:
            raise ValueError("Expected nested byte vectors")
    topo = arrays["topology"]
    topology = payload[topo["offset"] : topo["offset"] + topo["bytes"]]
    th, td, _, _ = packet(topology)
    if set(td) != {"triangles"} or th["metadata"].get("vertices") != shape[0]:
        raise ValueError("Static topology descriptor differs")
    desc = arrays["trajectories"]
    native = payload[desc["offset"] : desc["offset"] + desc["bytes"]]
    if native[: len(STREAM_MAGIC)].tobytes() != STREAM_MAGIC:
        raise ValueError("Expected native TRCSTREAM1 framing")
    (length,) = U64.unpack_from(native, len(STREAM_MAGIC))
    first = len(STREAM_MAGIC) + U64.size
    if not 0 < length <= MAX_HEADER or first + length > len(native):
        raise ValueError("Invalid stream header extent")
    stream = json.loads(native[first : first + length].tobytes())
    if (
        stream.get("version") != 1
        or stream.get("shape") != shape
        or stream.get("dtype") != "<f4"
        or stream.get("batch_tracks") != 128
    ):
        raise ValueError("Native stream differs from original shape/batch identity")
    offset = stream_header = first + length
    packets = []
    component_bytes = collections.Counter()
    layouts = collections.Counter()
    covered = 0
    while offset < len(native):
        if offset + U64.size > len(native):
            raise ValueError("Truncated packet length")
        (length,) = U64.unpack_from(native, offset)
        offset += U64.size
        if not PREFIX.size <= length <= MAX_ARCHIVE or offset + length > len(native):
            raise ValueError("Invalid packet extent")
        ph, pa, pp, header_size = packet(native[offset : offset + length])
        offset += length
        meta = ph["metadata"]
        expected = [min(128, shape[0] - covered), shape[1], 3]
        if (
            meta.get("method") != "greedy-mixed"
            or meta.get("shape") != expected
            or meta.get("dtype") != "<f4"
            or meta.get("epsilon") != row["epsilon"]
            or ph["compression"] != "zstd"
            or ph["raw_bytes"] > MAX_PACKET_RAW
        ):
            raise ValueError("Unexpected temporal packet identity or raw extent")
        details = meta["details"]
        fallback = details.get("format") == "raw-fallback"
        layout = details.get("storage_layout", {})
        if fallback:
            controls = segments = None
            if "raw_coordinates" not in pa:
                raise ValueError("Raw fallback lacks numerical descriptor")
        else:
            if details.get("format") != "polynomial-runs":
                raise ValueError("Unexpected temporal record format")
            controls_shape = layout.get("controls_shape", pa["controls"]["shape"])
            if (
                len(controls_shape) != 2
                or controls_shape[1] != 3
                or type(controls_shape[0]) is not int
                or controls_shape[0] < expected[0]
            ):
                raise ValueError("Invalid stored control-vector dimensions")
            controls = controls_shape[0]
            segments = pa["ends"]["shape"][0]
            if (
                pa["degrees"]["shape"] != [segments]
                or pa["run_controls"]["shape"] != [expected[0] + 1]
                or pa["run_segments"]["shape"] != [expected[0] + 1]
            ):
                raise ValueError("Segment/run descriptor identity differs")
        component_bytes.update({k: v["bytes"] for k, v in pa.items()})
        layouts[layout.get("name", "absolute") if not fallback else "raw-fallback"] += 1
        packets.append(
            dict(
                index=len(packets),
                first_vertex=covered,
                source_shape=expected,
                stored_control_vectors=controls,
                segments=segments,
                raw_fallback=fallback,
                storage_layout=layout.get("name", "absolute"),
                packet_bytes=length,
                packet_header_bytes=header_size,
                compressed_payload_bytes=len(pp),
                pre_entropy_bytes=ph["raw_bytes"],
                array_descriptors=list(pa.values()),
            )
        )
        covered += expected[0]
    if covered != shape[0] or len(packets) != row["metrics"]["packet_count"]:
        raise ValueError("Framed packets do not cover the saved original vertex count")
    fallback_count = sum(p["raw_fallback"] for p in packets)
    controls = None if fallback_count else sum(p["stored_control_vectors"] for p in packets)
    segments = None if fallback_count else sum(p["segments"] for p in packets)
    accounting = dict(
        outer_header_bytes=outer_header,
        topology_component_bytes=len(topology),
        native_stream_header_bytes=stream_header,
        packet_framing_bytes=U64.size * len(packets),
        packet_header_bytes=sum(p["packet_header_bytes"] for p in packets),
        compressed_payload_bytes=sum(p["compressed_payload_bytes"] for p in packets),
    )
    if sum(accounting.values()) != len(blob):
        raise ValueError("Complete-byte decomposition does not sum to saved witness")
    return dict(
        status="pass",
        sample_id=row["sample_id"],
        epsilon_ratio=row["epsilon_ratio"],
        archive_path=str(path.resolve()),
        archive_sha256=digest,
        complete_bytes=len(blob),
        source_shape=shape,
        dense_position_vectors=shape[0] * shape[1],
        stored_control_vectors=controls,
        segments=segments,
        packet_count=len(packets),
        raw_fallback_packets=fallback_count,
        storage_layout_packets=dict(layouts),
        byte_accounting=accounting,
        pre_entropy_array_bytes=dict(component_bytes),
        packets=packets,
    )


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    signal.alarm(60)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output must be new")
    started = time.monotonic()
    with LOCK.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        raw = args.evidence.read_bytes()
        evidence = json.loads(raw)
        rows = [r for r in evidence["rows"] if r["label"] == "temporal"]
        ids = {s["id"] for s in evidence["protocol"]["samples"]}
        if (
            evidence["status"] != "complete"
            or evidence["split"] != "evaluation"
            or len(ids) != 6
            or len(rows) != 18
            or {(r["sample_id"], r["epsilon_ratio"]) for r in rows}
            != {(i, q) for i in ids for q in RATIOS}
            or not all(
                r["status"] == "pass"
                and r["metrics"]["audit_passed"]
                and r["metrics"]["full_coverage"]
                for r in rows
            )
        ):
            raise ValueError("Need exactly eighteen frozen passing temporal witnesses")
        results = []
        for row in rows:
            try:
                results.append(inspect(row, args.archive_root))
            except Exception as error:
                results.append(
                    dict(
                        status="failed",
                        sample_id=row["sample_id"],
                        epsilon_ratio=row["epsilon_ratio"],
                        archive_path=row["archive_path"],
                        expected_archive_sha256=row["archive_sha256"],
                        error_type=type(error).__name__,
                        error=str(error),
                    )
                )
        aggregates = {}
        for q in RATIOS:
            group = [r for r in results if r["epsilon_ratio"] == q]
            good = [r for r in group if r["status"] == "pass"]
            if len(good) != 6:
                aggregates[str(q)] = dict(
                    status="incomplete", passing_clips=len(good), expected_clips=6
                )
                continue
            fallback = sum(r["raw_fallback_packets"] for r in good)
            dense = sum(r["dense_position_vectors"] for r in good)
            controls = None if fallback else sum(r["stored_control_vectors"] for r in good)
            accounting = collections.Counter()
            components = collections.Counter()
            layouts = collections.Counter()
            for r in good:
                accounting.update(r["byte_accounting"])
                components.update(r["pre_entropy_array_bytes"])
                layouts.update(r["storage_layout_packets"])
            aggregates[str(q)] = dict(
                status="complete",
                passing_clips=6,
                expected_clips=6,
                complete_bytes=sum(r["complete_bytes"] for r in good),
                dense_position_vectors=dense,
                stored_control_vectors=controls,
                control_vectors_per_dense_vector=controls / dense if controls is not None else None,
                segments=None if fallback else sum(r["segments"] for r in good),
                packet_count=sum(r["packet_count"] for r in good),
                raw_fallback_packets=fallback,
                storage_layout_packets=dict(layouts),
                byte_accounting=dict(accounting),
                pre_entropy_array_bytes=dict(components),
            )
        report = dict(
            schema=1,
            status="complete" if all(r["status"] == "pass" for r in results) else "incomplete",
            evidence_path=str(args.evidence.resolve()),
            evidence_sha256=sha(raw),
            inspector_source_sha256=sha(Path(__file__).read_bytes()),
            rows=results,
            aggregates=aggregates,
            scope=dict(
                no_source_positions_loaded=True,
                no_payload_decompression=True,
                no_trajectory_decode=True,
                source_archive_hashes_verified=True,
                control_counts="Stored polynomial control vectors, including cubic interior controls; not unique sampled-position knots",
                component_byte_scope="Array descriptor bytes before joint Zstd coding; compressed payload cannot be allocated to individual arrays",
                validation="Saved archive SHA-256 plus container CRC, framing, source identity and descriptor checks; earlier saved full source audits remain separate",
            ),
            limits=dict(
                one_cpu=True,
                address_space_bytes=512 << 20,
                cpu_seconds=30,
                wall_seconds=60,
                shared_heavy_job_lock=str(LOCK),
            ),
            elapsed_seconds=time.monotonic() - started,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                status=report["status"],
                output=str(args.output.resolve()),
                inspector_source_sha256=report["inspector_source_sha256"],
                aggregates=aggregates,
            ),
            indent=2,
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
