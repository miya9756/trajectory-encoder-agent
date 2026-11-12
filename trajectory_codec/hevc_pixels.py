"""Versioned, bounded FFmpeg pixel transport shared by geometry adapters.

This module handles already formed pixel bytes. Anchors, geometry quantization,
visibility, topology and row ordering belong to the calling codec. Eight-bit
streams use the CTU16 compatibility policy; legacy native10/12 use CTU32.
Lossless means exact pixel recovery, not lossless geometry. The caller supplies
its ReferenceRuntime so its CPU, deadline, child memory and disk caps apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BYTEPLANES_V3 = 'gray8-lossless-byteplanes-ctu32-v3'
BYTEPLANES_V4 = 'gray8-lossless-byteplanes-ctu16-v4'
NATIVE_GRAY = 'gray-native-geometry-ctu32-v1'
NATIVE_GRAY8 = 'gray-native8-geometry-ctu16-v1'
NATIVE_RGB8 = 'rgb-native8-geometry-ctu16-v1'
CRFS = (0, 8, 16, 24, 32)


@dataclass(frozen=True)
class PixelProfile:
    name: str
    bit_depth: int
    layout: str
    raw_pixel_format: str
    coded_pixel_format: str
    wire_dtype: str
    bytes_per_pixel: int
    coding_tree_unit_size: int
    lossless_only: bool = False


def profile(name, bit_depth):
    """Resolve only explicitly supported profile/bit-depth pairs."""
    if type(bit_depth) is not int:
        raise ValueError('HEVC profile bit depth must be an integer')
    if name in (BYTEPLANES_V3, BYTEPLANES_V4) and bit_depth == 8:
        return PixelProfile(
            name, 8, 'gray', 'gray', 'gray', '|u1', 1, 32 if name == BYTEPLANES_V3 else 16, True
        )
    if name == NATIVE_GRAY8 and bit_depth == 8:
        return PixelProfile(name, 8, 'gray', 'gray', 'gray', '|u1', 1, 16)
    if name == NATIVE_RGB8 and bit_depth == 8:
        return PixelProfile(name, 8, 'rgb', 'rgb24', 'gbrp', '|u1', 3, 16)
    if name == NATIVE_GRAY and bit_depth in (10, 12):
        pixel = 'gray' + str(bit_depth) + 'le'
        return PixelProfile(name, bit_depth, 'gray', pixel, pixel, '<u2', 2, 32)
    raise ValueError('Unsupported HEVC pixel profile/bit-depth pair')


def native_profile(bit_depth, layout='gray'):
    """Resolve native sample layout; RGB is explicitly eight-bit only."""
    if layout not in ('gray', 'rgb') or layout == 'rgb' and bit_depth != 8:
        raise ValueError('Native HEVC sample layout requires gray or RGB8')
    name = NATIVE_RGB8 if layout == 'rgb' else NATIVE_GRAY8 if bit_depth == 8 else NATIVE_GRAY
    return profile(name, bit_depth)


def verify_executable_identity(runtime, executable, expected_digest):
    """Reject changed executable content before publishing a public result.

    The public adapter pins its executable with runtime.binary on entry and
    rechecks it on successful exit (and structured tolerance diagnostics).
    This checks executable bytes; it does not pin dynamic shared libraries.
    """
    try:
        path, digest = runtime.binary(executable)
    except OSError as error:
        raise ValueError('HEVC executable binary identity changed during operation') from error
    if path != Path(executable) or digest != expected_digest:
        raise ValueError('HEVC executable binary identity changed during operation')


def _extent(spec, side, frames):
    if not isinstance(spec, PixelProfile) or profile(spec.name, spec.bit_depth) != spec:
        raise ValueError('Unsupported HEVC pixel profile descriptor')
    if (
        type(side) is not int
        or not 16 <= side <= 128
        or side % 16
        or type(frames) is not int
        or not 1 <= frames <= 4096
    ):
        raise ValueError('HEVC requires bounded aligned square pictures and frame count')
    return spec.bytes_per_pixel * side * side * frames


def _validate_samples(raw, spec):
    if spec.bit_depth > 8:
        import numpy as np

        if np.any(np.frombuffer(raw, dtype=spec.wire_dtype) > ((1 << spec.bit_depth) - 1)):
            raise ValueError('Decoded HEVC sample exceeds declared bit depth')


def decode(runtime, stream, raw, side, frames, spec, binary, budget):
    """Decode one elementary stream and require its exact wire-byte extent."""
    expected = _extent(spec, side, frames)
    stream, raw = Path(stream), Path(raw)
    runtime.run(
        [
            binary,
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-threads',
            '1',
            '-filter_threads',
            '1',
            '-filter_complex_threads',
            '1',
            '-f',
            'hevc',
            '-i',
            stream,
            '-map',
            '0:v:0',
            '-an',
            '-sn',
            '-dn',
            '-frames:v',
            str(frames + 1),
            '-pix_fmt',
            spec.raw_pixel_format,
            '-vsync',
            '0',
            '-f',
            'rawvideo',
            '-y',
            raw,
        ],
        raw.parent,
        budget,
        expected + spec.bytes_per_pixel * side * side,
    )
    if not raw.is_file() or raw.stat().st_size != expected:
        raise ValueError('HEVC decoded frame/sample extent differs')


def encode(runtime, raw, side, frames, spec, crf, binary, budget, folder):
    """Encode/decode pixels; None is lossless and CRF0 remains lossy mode."""
    expected = _extent(spec, side, frames)
    if not isinstance(raw, bytes) or len(raw) != expected:
        raise ValueError('HEVC input frame/sample extent differs')
    if crf is not None and (spec.lossless_only or type(crf) is not int or crf not in CRFS):
        raise ValueError('Unsupported HEVC quality for pixel profile')
    _validate_samples(raw, spec)
    folder = Path(folder)
    source, stream, rebuilt_path = (
        folder / 'input.raw',
        folder / 'stream.hevc',
        folder / 'decoded.raw',
    )
    source.write_bytes(raw)
    params = (
        'lossless='
        + str(int(crf is None))
        + ':ctu='
        + str(min(spec.coding_tree_unit_size, side))
        + ':pools=none:frame-threads=1:wpp=0:lookahead-threads=1:log-level=error'
    )
    command = [
        binary,
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-threads',
        '1',
        '-filter_threads',
        '1',
        '-filter_complex_threads',
        '1',
        '-f',
        'rawvideo',
        '-pix_fmt',
        spec.raw_pixel_format,
        '-video_size',
        str(side) + 'x' + str(side),
        '-framerate',
        '30',
        '-i',
        source,
        '-an',
        '-c:v',
        'libx265',
        '-preset',
        'medium',
        '-pix_fmt',
        spec.coded_pixel_format,
        '-x265-params',
        params,
    ]
    if crf is not None:
        command += ['-crf', str(crf)]
    command += ['-f', 'hevc', '-y', stream]
    runtime.run(command, folder, budget, runtime.policy.max_stream_bytes)
    if not stream.is_file() or not 0 < stream.stat().st_size <= runtime.policy.max_stream_bytes:
        raise ValueError('Invalid HEVC encoded stream extent')
    decode(runtime, stream, rebuilt_path, side, frames, spec, binary, budget)
    rebuilt = rebuilt_path.read_bytes()
    _validate_samples(rebuilt, spec)
    if crf is None and rebuilt != raw:
        raise ValueError('HEVC lossless mode changed quantized samples')
    return stream.read_bytes(), rebuilt
