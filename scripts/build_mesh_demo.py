#!/usr/bin/env python3
"""Build a bounded offline WebGL mesh inspection page from audited study exports.

MVIEW is a portable decoded comparison format, not a trajectory codec. Native
archive bytes are study evidence; preview payload and HTML costs are separate.
No source scans or simulation archives are copied into the project by this tool.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("trajectory_agent/web/mesh")
MAGIC = b"MVIEW001"
MAX_VERTICES = 8192
MAX_FRAMES = 4096
MAX_SAMPLES = 1_048_576
MAX_FACES = 10_000
MAX_RAW = 32 << 20
MAX_PAYLOAD = 16 << 20
MAX_TOTAL = 32 << 20
MAX_HEADER = 64 << 10


def _shape(value):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(type(n) is not int for n in value)
    ):
        raise ValueError("Expected frame-major [frames,vertices,3] shape")
    t, n, d = value
    if not 1 <= t <= MAX_FRAMES or not 1 <= n <= MAX_VERTICES or d != 3 or t * n > MAX_SAMPLES:
        raise ValueError("Mesh export exceeds bounded frame/vertex/sample limits")
    return t, n, d


def _expected(shape, faces):
    t, n, _ = _shape(shape)
    if type(faces) is not int or not 1 <= faces <= MAX_FACES:
        raise ValueError("Mesh face count exceeds the display cap")
    sizes = {
        "reference": t * n * 3 * 4,
        "decoded": t * n * 3 * 4,
        "times": t * 8,
        "triangles": faces * 3 * 4,
    }
    offset = 0
    arrays = {}
    for name, size in sizes.items():
        arrays[name] = {"offset": offset, "bytes": size}
        offset += size
    if offset > MAX_RAW:
        raise ValueError("Mesh comparison arrays exceed the raw byte cap")
    return arrays, offset


def mesh_view_info(blob):
    """Validate the bounded header without decompressing or allocating arrays."""
    if (
        not isinstance(blob, bytes)
        or len(blob) < 14
        or len(blob) > MAX_HEADER + MAX_PAYLOAD + 12
        or blob[:8] != MAGIC
    ):
        raise ValueError("Expected a bounded MVIEW001 preview")
    length = struct.unpack_from("<I", blob, 8)[0]
    if not 2 <= length <= MAX_HEADER or 12 + length > len(blob):
        raise ValueError("Invalid mesh header length")
    try:
        header = json.loads(blob[12 : 12 + length])
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("Invalid mesh header JSON") from error
    if (
        header.get("schema") != 1
        or header.get("compression") != "gzip"
        or header.get("full_coverage") is not True
        or header.get("fixed_connectivity") is not True
        or header.get("source_dtype") not in ("float32", "float64")
        or header.get("display_dtype") != "float32"
    ):
        raise ValueError("Unsupported mesh preview schema")
    shuffle = header.get("byte_shuffle", 1)
    if type(shuffle) is not int or shuffle not in (1, 4):
        raise ValueError("Unsupported mesh preview byte-shuffle mode")
    expected, size = _expected(header.get("shape"), header.get("faces"))
    if header.get("arrays") != expected or header.get("raw_bytes") != size:
        raise ValueError("Mesh array descriptors do not match bounded dimensions")
    if (
        header.get("compressed_bytes") != len(blob) - 12 - length
        or not 1 <= header["compressed_bytes"] <= MAX_PAYLOAD
    ):
        raise ValueError("Mesh compressed payload byte count differs")
    if (
        type(header.get("payload_crc32")) is not int
        or not 0 <= header["payload_crc32"] <= 0xFFFFFFFF
    ):
        raise ValueError("Missing mesh payload checksum")
    return header


def pack_mesh_view(reference, decoded, times, triangles, metadata=None):
    """Pack finite full-coverage frame-major arrays for offline inspection.

    Input positions have shape [T,N,3], floats32/64. All original vertices/faces
    are retained; float32 display conversion is measured and recorded separately.
    Parent/native audits must establish the source-dtype error guarantee first.
    """
    import numpy as np

    reference, decoded = np.asarray(reference), np.asarray(decoded)
    shape = list(reference.shape)
    t, n, _ = _shape(shape)
    triangles, times = np.asarray(triangles), np.asarray(times)
    if (
        reference.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or decoded.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or decoded.shape != reference.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(decoded).all()
    ):
        raise ValueError("Mesh display positions must be finite matching float arrays")
    if (
        times.shape != (t,)
        or times.dtype.kind != "f"
        or not np.isfinite(times).all()
        or not np.isfinite(np.diff(times.astype(np.float64))).all()
        or np.any(np.diff(times.astype(np.float64)) <= 0)
    ):
        raise ValueError("Mesh times must be finite and strictly increasing")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in "iu":
        raise ValueError("Mesh triangles must be a bounded integer [faces,3] array")
    arrays, size = _expected(shape, len(triangles))
    if (
        np.any(triangles < 0)
        or np.any(triangles >= n)
        or np.any(triangles[:, 0] == triangles[:, 1])
        or np.any(triangles[:, 1] == triangles[:, 2])
        or np.any(triangles[:, 0] == triangles[:, 2])
    ):
        raise ValueError("Mesh triangles must index three distinct original vertices")
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.ascontiguousarray(reference, dtype="<f4")
        restored = np.ascontiguousarray(decoded, dtype="<f4")
    if not np.isfinite(raw).all() or not np.isfinite(restored).all():
        raise ValueError("Float32 preview conversion overflow")

    def maximum(a, b):
        return float(
            np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=2).max(initial=0)
        )

    display_error = np.linalg.norm(raw.astype(np.float64) - restored.astype(np.float64), axis=2)
    display = {
        "reference_cast_max_error": maximum(reference, raw),
        "decoded_cast_max_error": maximum(decoded, restored),
        "comparison_max_error": float(display_error.max(initial=0)),
        "comparison_rms_error": float(np.sqrt(np.mean(display_error**2))),
    }
    payload = b"".join(
        (
            raw.tobytes(),
            restored.tobytes(),
            np.ascontiguousarray(times, dtype="<f8").tobytes(),
            np.ascontiguousarray(triangles, dtype="<u4").tobytes(),
        )
    )
    assert len(payload) == size
    # A reversible four-byte lane shuffle groups float/integer byte positions.
    # It also preserves both halves of every float64 timestamp bit-for-bit.
    # Compare complete exports, including the mode and compressed-size header.
    best = None
    checksum = zlib.crc32(payload)
    for shuffle in (1, 4):
        stored = (
            payload
            if shuffle == 1
            else np.frombuffer(payload, np.uint8).reshape(-1, 4).T.copy().tobytes()
        )
        compressed = gzip.compress(stored, compresslevel=6, mtime=0)
        if len(compressed) > MAX_PAYLOAD:
            continue
        header = dict(
            schema=1,
            shape=shape,
            faces=len(triangles),
            compression="gzip",
            byte_shuffle=shuffle,
            raw_bytes=size,
            compressed_bytes=len(compressed),
            arrays=arrays,
            payload_crc32=checksum,
            source_dtype=reference.dtype.name,
            display_dtype="float32",
            display_audit=display,
            full_coverage=True,
            fixed_connectivity=True,
            metadata=metadata or {},
        )
        encoded = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
        if len(encoded) > MAX_HEADER:
            raise ValueError("Mesh preview metadata exceeds header cap")
        candidate = MAGIC + struct.pack("<I", len(encoded)) + encoded + compressed
        if best is None or len(candidate) < len(best):
            best = candidate
    if best is None:
        raise ValueError("Mesh preview exceeds compressed byte cap in both reversible layouts")
    mesh_view_info(best)
    return best


def build(output, *, study_dir, source_root=ROOT, standalone=None):
    root, output, study = (
        Path(source_root).resolve(),
        Path(output).resolve(),
        Path(study_dir).resolve(),
    )
    assets = root / ASSETS
    if (
        output == root
        or root.is_relative_to(output)
        or any(
            output.is_relative_to(root / d)
            for d in (
                "trajectory_agent",
                "trajectory_codec",
                "scripts",
                "tests",
                "benchmarks",
                "docs",
                ".agents",
            )
        )
    ):
        raise ValueError("Build output cannot overwrite project sources or an ancestor")
    if standalone is not None:
        standalone = Path(standalone).resolve()
        if (
            standalone == root
            or root.is_relative_to(standalone)
            or standalone.is_relative_to(study)
            or any(
                standalone.is_relative_to(root / d)
                for d in (
                    "trajectory_agent",
                    "trajectory_codec",
                    "scripts",
                    "tests",
                    "benchmarks",
                    "docs",
                    ".agents",
                )
            )
        ):
            raise ValueError(
                "Standalone output cannot overwrite project sources or mesh input assets"
            )
    if (study / "player.json").stat().st_size > 1 << 20:
        raise ValueError("Mesh study metadata exceeds1MiB")
    report = json.loads((study / "player.json").read_text())
    if (
        report.get("schema") != 1
        or not isinstance(report.get("sequences"), list)
        or not 1 <= len(report["sequences"]) <= 8
        or report.get("up_axis", "y") not in ("y", "z")
    ):
        raise ValueError("Expected a bounded mesh study player.json")
    bundles, exported, total = [], [], 0
    ids = set()
    for row in report["sequences"]:
        identity, filename = row.get("id"), row.get("file")
        if (
            not isinstance(identity, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", identity)
            or identity in ids
            or filename != identity + ".mview"
        ):
            raise ValueError("Mesh sequence IDs/files must be unique local basenames")
        ids.add(identity)
        path = study / filename
        if path.stat().st_size > MAX_HEADER + MAX_PAYLOAD + 12:
            raise ValueError("Mesh preview input exceeds file cap")
        blob = path.read_bytes()
        header = mesh_view_info(blob)
        total += len(blob)
        if total > MAX_TOTAL:
            raise ValueError("Total embedded mesh data exceeds32MiB")
        for key in ("epsilon", "max_error", "rms_error"):
            if (
                not isinstance(row.get(key), (int, float))
                or isinstance(row[key], bool)
                or not math.isfinite(row[key])
                or row[key] < 0
            ):
                raise ValueError("Expected finite native source-dtype audit metrics")
        if row["epsilon"] <= 0 or row["max_error"] > row["epsilon"]:
            raise ValueError("Native mesh study audit exceeds its error budget")
        if (
            type(row.get("native_bytes")) is not int
            or row["native_bytes"] < 1
            or type(row.get("raw_coordinate_bytes")) is not int
            or row["raw_coordinate_bytes"] < 1
        ):
            raise ValueError("Expected measured native and raw XYZ byte counts")
        if "raw_bytes" in row and (type(row["raw_bytes"]) is not int or row["raw_bytes"] < 1):
            raise ValueError("Expected a positive same-scope raw byte denominator")
        expected = (
            header["shape"][0]
            * header["shape"][1]
            * 3
            * (8 if header["source_dtype"] == "float64" else 4)
        )
        if row["raw_coordinate_bytes"] != expected:
            raise ValueError("Raw XYZ denominator differs from mesh source dimensions")
        digest = hashlib.sha256(blob).hexdigest()
        if row.get("preview_sha256", digest) != digest:
            raise ValueError("Mesh preview fingerprint differs")
        bundles.append((identity, blob))
        exported.append(
            dict(
                row,
                shape=header["shape"],
                faces=header["faces"],
                preview_bytes=len(blob),
                preview_sha256=digest,
                display_audit=header["display_audit"],
            )
        )
    sources = {
        n: (assets / n).read_text() for n in ("index.html", "mesh.css", "mesh.js", "codec.js")
    }
    codec_url = (
        "data:text/javascript;base64," + base64.b64encode(sources["codec.js"].encode()).decode()
    )
    module, count = re.subn(
        r"from\s+['\"]\./codec\.js['\"]",
        lambda m: "from " + json.dumps(codec_url),
        sources["mesh.js"],
    )
    if count != 1:
        raise ValueError("Expected one local mesh parser import")
    page, count = re.subn(
        r'<link\b[^>]*href=["\'](?:\./)?mesh\.css["\'][^>]*>',
        lambda m: "<style>" + sources["mesh.css"].replace("</style", "<\\/style") + "</style>",
        sources["index.html"],
        flags=re.I,
    )
    if count != 1:
        raise ValueError("Expected one mesh stylesheet")
    report = dict(
        report,
        sequences=exported,
        preview_total_bytes=total,
        format_scope="MVIEW is a decoded comparison export; it is not the native trajectory archive.",
    )
    payload = "\n".join(
        '<script type="application/octet-stream" id="mesh-data-'
        + key
        + '">'
        + base64.b64encode(blob).decode()
        + "</script>"
        for key, blob in bundles
    )
    payload += (
        '\n<script type="application/json" id="mesh-report">'
        + json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        + "</script>"
    )
    payload += '\n<script type="module">' + module.replace("</script", "<\\/script") + "</script>"
    page, count = re.subn(
        r'<script\b[^>]*src=["\'](?:\./)?mesh\.js["\'][^>]*>\s*</script>',
        lambda m: payload,
        page,
        flags=re.I,
    )
    if count != 1:
        raise ValueError("Expected one mesh viewer module")
    if re.search(r'<(?:script|link)\b[^>]*(?:src|href)=["\']https?://', page, re.I):
        raise ValueError("Remote runtime dependency forbidden")
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(page)
    manifest = dict(
        schema=1,
        entrypoint="index.html",
        external_runtime_dependencies=[],
        html_bytes=len(page.encode()),
        html_sha256=hashlib.sha256(page.encode()).hexdigest(),
        preview_comparison_bytes=total,
        sequences=exported,
        study_sha256=hashlib.sha256((study / "player.json").read_bytes()).hexdigest(),
        asset_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        scope=report["format_scope"],
    )
    (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if standalone is not None:
        standalone.parent.mkdir(parents=True, exist_ok=True)
        standalone.write_text(page)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("public/mesh"))
    p.add_argument("--standalone", type=Path)
    a = p.parse_args()
    try:
        result = build(a.output, study_dir=a.study_dir, standalone=a.standalone)
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, "build_mesh_demo: " + str(error) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("html_bytes", "preview_comparison_bytes", "html_sha256")}
        )
    )


if __name__ == "__main__":
    main()
