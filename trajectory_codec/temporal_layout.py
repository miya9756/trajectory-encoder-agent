"""Reversible storage layouts for the ordinary polynomial-run payload.

These transforms do not refit, quantize, or drop any control. Ordinary deltas
reset at every visible run. Grouped spatial deltas additionally difference each
run's seed against the preceding run's seed, with the first seed absolute.
The API must compare
complete compressed packets, including this module's small layout descriptor,
with the unchanged ``absolute`` candidate before selecting a representation.

``max_work_bytes`` bounds conservative additional NumPy workspace, excluding
caller-owned arrays and Python/runtime overhead.  All integer arithmetic that
can wrap is checked before its result is exposed to the temporal decoder.
"""
from __future__ import annotations

import math

import numpy as np

_KEY = "storage_layout"
_NAMES = ("absolute-shuffle", "delta", "delta-shuffle",
          "spatial-delta", "spatial-delta-shuffle")
_I32 = np.iinfo(np.int32)
_I64 = np.iinfo(np.int64)
_DTYPES = {"<i4": np.dtype("<i4"), "<i8": np.dtype("<i8")}
_BLOCK = 4096


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _base(details, valid):
    if not isinstance(details, dict) or type(details.get("v")) is not int or details["v"] != 1:
        raise ValueError("unsupported temporal layout payload version")
    shape = details.get("shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3
            or any(not _integer(n) or n < 0 for n in shape)
            or not 1 <= shape[2] <= 16 or shape[1] > _I32.max):
        raise ValueError("invalid temporal layout dimensions")
    if (not isinstance(valid, np.ndarray) or valid.dtype != np.bool_
            or valid.shape != tuple(shape[:2])):
        raise ValueError("invalid temporal layout visibility mask")
    if details.get("format") not in ("polynomial-runs", "raw-fallback"):
        raise ValueError("unknown temporal layout payload format")
    if details["format"] == "polynomial-runs":
        q = details.get("q")
        if (not isinstance(q, (int, float)) or isinstance(q, bool)
                or q <= 0 or q > np.finfo(np.float64).max or not math.isfinite(q)):
            raise ValueError("invalid temporal layout quantization step")
        origin = details.get("origin")
        if (not isinstance(origin, (list, tuple, np.ndarray)) or len(origin) != shape[2]
                or any(not isinstance(v, (int, float, np.integer, np.floating))
                       or abs(v) > np.finfo(np.float64).max or not np.isfinite(v)
                       for v in origin)):
            raise ValueError("invalid temporal layout coordinate origin")
    return tuple(int(n) for n in shape)


def _array(arrays, name):
    a = arrays.get(name)
    if not isinstance(a, np.ndarray):
        raise ValueError("missing or invalid temporal layout array: " + name)
    return a


def _budget(max_work_bytes, shape, control_rows, segments):
    if not _integer(max_work_bytes) or max_work_bytes <= 0:
        raise ValueError("max_work_bytes must be a positive integer")
    # Copies for inverse shuffling, int64 cumulative sums/differences, narrow
    # controls, and bounded overflow checks; one row of visibility transitions.
    need = (1 << 20) + shape[1] * 32 + control_rows * shape[2] * 80 + segments * 16
    if need > max_work_bytes:
        raise ValueError("temporal layout array workspace exceeds max_work_bytes")


def _runs(valid):
    """Yield runs without allocating a mask-sized padded copy or run table."""
    for row in valid:
        if not len(row):
            continue
        boundaries = np.flatnonzero(row[1:] != row[:-1]) + 1
        start = 0 if row[0] else None
        for boundary in boundaries:
            stop = int(boundary)
            if start is None:
                start = stop
            else:
                yield start, stop
                start = None
        if start is not None:
            yield start, len(row)


def _partition(arrays, shape, valid, control_rows, spans=False):
    ends = _array(arrays, "ends")
    degrees = _array(arrays, "degrees")
    rs = _array(arrays, "run_segments")
    rc = _array(arrays, "run_controls")
    if (ends.ndim != 1 or ends.dtype != np.dtype("int32")
            or degrees.shape != ends.shape or degrees.dtype != np.dtype("uint8")):
        raise ValueError("invalid temporal layout segment arrays")
    if (rs.ndim != 1 or not len(rs) or rc.shape != rs.shape
            or rs.dtype != np.dtype("int64") or rc.dtype != np.dtype("int64")
            or rs[0] != 0 or rc[0] != 0 or rs[-1] != len(ends) or rc[-1] != control_rows):
        raise ValueError("invalid temporal layout run offsets")
    # Python integer comparisons avoid np.diff wrapping on malicious offsets.
    previous_s = previous_c = 0
    for segment_offset, control_offset in zip(rs, rc):
        s, c = int(segment_offset), int(control_offset)
        if not previous_s <= s <= len(ends) or not previous_c <= c <= control_rows:
            raise ValueError("invalid temporal layout run offsets")
        previous_s, previous_c = s, c
    seen = 0
    for r, (start, stop) in enumerate(_runs(valid)):
        if r + 1 >= len(rs):
            raise ValueError("temporal layout visibility/run count mismatch")
        lo, hi = int(rs[r]), int(rs[r + 1])
        count = 1
        previous = start
        for j in range(lo, hi):
            degree = int(degrees[j])
            if degree > 3:
                raise ValueError("invalid temporal layout polynomial degree")
            end = previous + int(ends[j]) if spans else int(ends[j])
            if not previous < end < stop:
                raise ValueError("temporal layout segments do not partition a valid run")
            previous = end
            count += degree
        if previous != stop - 1 or int(rc[r + 1]) - int(rc[r]) != count:
            raise ValueError("temporal layout controls do not partition a valid run")
        seen += 1
    if seen + 1 != len(rs):
        raise ValueError("temporal layout visibility/run count mismatch")


def _raw(arrays, details, valid, shape, max_work_bytes):
    if _KEY in details:
        raise ValueError("raw temporal fallback cannot have a storage layout")
    a = _array(arrays, "raw_coordinates")
    if (a.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or a.shape != (int(np.count_nonzero(valid)), shape[2])):
        raise ValueError("invalid raw temporal fallback coordinates")
    _budget(max_work_bytes, shape, 0, 0)
    for lo in range(0, len(a), _BLOCK):
        if not np.all(np.isfinite(a[lo:lo + _BLOCK])):
            raise ValueError("nonfinite raw temporal fallback coordinates")


def _ordinary(arrays, details, valid, max_work_bytes):
    if not isinstance(arrays, dict):
        raise ValueError("temporal layout arrays must be a dictionary")
    shape = _base(details, valid)
    if details["format"] == "raw-fallback":
        _raw(arrays, details, valid, shape, max_work_bytes)
        return shape
    if _KEY in details:
        raise ValueError("temporal layout candidates require ordinary controls")
    c = _array(arrays, "controls")
    e = _array(arrays, "ends")
    if (c.ndim != 2 or c.shape[1] != shape[2]
            or c.dtype not in (np.dtype("int32"), np.dtype("int64"))):
        raise ValueError("invalid ordinary temporal layout controls")
    _budget(max_work_bytes, shape, len(c), e.size)
    _partition(arrays, shape, valid, len(c))
    return shape


def _shuffle(controls):
    little = np.ascontiguousarray(controls, dtype=controls.dtype.newbyteorder("<"))
    return little.view(np.uint8).reshape(-1, little.dtype.itemsize).T.copy()


def _descriptor(name, original, stored):
    return dict(v=1, name=name, controls_dtype=original.dtype.newbyteorder("<").str,
                stored_dtype=stored.dtype.newbyteorder("<").str,
                controls_shape=list(original.shape))


def _difference_controls(controls, offsets):
    result = controls.astype(np.int64)
    for left, right in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(left), int(right)
        for start in range(lo + 1, hi, _BLOCK):
            stop = min(hi, start + _BLOCK)
            current = controls[start:stop].astype(np.int64, copy=False)
            previous = controls[start - 1:stop - 1].astype(np.int64, copy=False)
            diff = np.subtract(current, previous, dtype=np.int64)
            # Signed subtraction overflow: operands have opposite signs and
            # the modular result has a different sign from the minuend.
            if np.any(((current ^ previous) & (current ^ diff)) < 0):
                return None
            result[start:stop] = diff
    if not result.size or (int(result.min()) >= _I32.min and int(result.max()) <= _I32.max):
        result = result.astype(np.int32)
    return result


def _spatial_difference(controls, offsets):
    """Difference run seeds across ordered runs, preserving all other deltas."""
    indices = offsets[:-1]
    seeds = controls[indices]
    differences = _difference_controls(seeds, np.array([0, len(seeds)], np.int64))
    if differences is None:
        return None
    result = controls.astype(np.int64)
    result[indices] = differences
    if not result.size or (int(result.min()) >= _I32.min and int(result.max()) <= _I32.max):
        result = result.astype(np.int32)
    return result


def _check_cumsum(increments, summed):
    """Reject signed prefix overflow before any wrapped value is used."""
    for start in range(1, len(increments), _BLOCK):
        stop = min(len(increments), start + _BLOCK)
        previous, current = summed[start - 1:stop - 1], summed[start:stop]
        values = increments[start:stop].astype(np.int64, copy=False)
        if np.any(((previous ^ current) & (values ^ current)) < 0):
            raise ValueError("temporal delta cumulative sum overflows int64")


def layout_candidates(arrays, details, valid, *, max_work_bytes=256 << 20):
    """Yield validated, reversible alternatives in deterministic tie order.

    The original payload is returned unchanged first, so callers can retain
    complete backwards-compatible packets whenever metadata or transforms lose.
    A delta candidate is omitted if an int64 difference is unrepresentable.
    Grouped payloads additionally offer run-seed spatial differences, after the
    existing four candidates. Raw fallbacks offer only the unchanged candidate.
    """
    _ordinary(arrays, details, valid, max_work_bytes)
    yield "absolute", arrays, details
    if details["format"] == "raw-fallback":
        return
    controls = arrays["controls"]
    shuffled = dict(arrays, controls=_shuffle(controls))
    yield "absolute-shuffle", shuffled, dict(details, **{
        _KEY: _descriptor("absolute-shuffle", controls, controls)})
    delta = _difference_controls(controls, arrays["run_controls"])
    if delta is None:
        return
    spans = arrays["ends"].copy()
    for r, (start, _) in enumerate(_runs(valid)):
        lo, hi = int(arrays["run_segments"][r]), int(arrays["run_segments"][r + 1])
        if hi > lo:
            spans[lo] = int(arrays["ends"][lo]) - start
            spans[lo + 1:hi] = np.diff(arrays["ends"][lo:hi])
    difference = dict(arrays, controls=delta, ends=spans)
    yield "delta", difference, dict(details, **{_KEY: _descriptor("delta", controls, delta)})
    yield "delta-shuffle", dict(difference, controls=_shuffle(delta)), dict(details, **{
        _KEY: _descriptor("delta-shuffle", controls, delta)})
    if details.get("track_ordered") is True:
        spatial = _spatial_difference(delta, arrays["run_controls"])
        if spatial is not None:
            spatial_arrays = dict(difference, controls=spatial)
            yield "spatial-delta", spatial_arrays, dict(details, **{
                _KEY: _descriptor("spatial-delta", controls, spatial)})
            yield "spatial-delta-shuffle", dict(spatial_arrays, controls=_shuffle(spatial)), dict(details, **{
                _KEY: _descriptor("spatial-delta-shuffle", controls, spatial)})


def restore(arrays, details, valid, max_work_bytes=256 << 20):
    """Validate and undo a storage layout; accept old ordinary payloads too.

    Returns ``(ordinary_arrays, ordinary_details)``.  The input objects are never
    mutated.  Controls and span lengths are validated before any temporal kernel
    sees them, including cumsum overflow and restoration to the original dtype.
    """
    if not isinstance(arrays, dict) or not isinstance(details, dict):
        raise ValueError("temporal layout payloads must be dictionaries")
    if _KEY not in details:
        _ordinary(arrays, details, valid, max_work_bytes)
        return arrays, details
    shape = _base(details, valid)
    if details["format"] != "polynomial-runs":
        raise ValueError("raw temporal fallback cannot have a storage layout")
    spec = details[_KEY]
    keys = {"v", "name", "controls_dtype", "stored_dtype", "controls_shape"}
    if (not isinstance(spec, dict) or set(spec) != keys or type(spec["v"]) is not int
            or spec["v"] != 1 or spec["name"] not in _NAMES
            or not isinstance(spec["controls_dtype"], str) or spec["controls_dtype"] not in _DTYPES
            or not isinstance(spec["stored_dtype"], str) or spec["stored_dtype"] not in _DTYPES):
        raise ValueError("invalid temporal storage layout descriptor")
    cshape = spec["controls_shape"]
    if (not isinstance(cshape, (list, tuple)) or len(cshape) != 2
            or any(not _integer(v) or v < 0 for v in cshape) or cshape[1] != shape[2]):
        raise ValueError("invalid temporal storage layout control dimensions")
    cshape = tuple(int(v) for v in cshape)
    original_dtype = _DTYPES[spec["controls_dtype"]]
    stored_dtype = _DTYPES[spec["stored_dtype"]]
    name = spec["name"]
    spatial = name.startswith("spatial-delta")
    delta = name != "absolute-shuffle"
    if spatial and details.get("track_ordered") is not True:
        raise ValueError("spatial temporal deltas require a grouped payload")
    if not delta and stored_dtype != original_dtype:
        raise ValueError("shuffling cannot change temporal control dtype")
    stored = _array(arrays, "controls")
    ends = _array(arrays, "ends")
    _budget(max_work_bytes, shape, cshape[0], ends.size)
    if name.endswith("shuffle"):
        if stored.dtype != np.uint8 or stored.shape != (stored_dtype.itemsize, math.prod(cshape)):
            raise ValueError("invalid shuffled temporal control bytes")
    elif stored.dtype != stored_dtype or stored.shape != cshape:
        raise ValueError("invalid differenced temporal controls")
    _partition(arrays, shape, valid, cshape[0], spans=delta)
    if name.endswith("shuffle"):
        values = np.ascontiguousarray(stored.T).reshape(-1).view(stored_dtype).reshape(cshape)
    else:
        values = stored
    if spatial:
        indices = arrays["run_controls"][:-1]
        seed_increments = values[indices].astype(np.int64)
        seeds = np.cumsum(seed_increments, axis=0, dtype=np.int64)
        _check_cumsum(seed_increments, seeds)
        values = values.astype(np.int64)
        values[indices] = seeds
    if delta:
        restored = np.empty(cshape, np.int64)
        rc = arrays["run_controls"]
        for left, right in zip(rc[:-1], rc[1:]):
            lo, hi = int(left), int(right)
            np.cumsum(values[lo:hi], axis=0, dtype=np.int64, out=restored[lo:hi])
            _check_cumsum(values[lo:hi], restored[lo:hi])
        values = restored
    if values.size and original_dtype.itemsize == 4:
        if int(values.min()) < _I32.min or int(values.max()) > _I32.max:
            raise ValueError("restored temporal controls exceed original dtype")
    ordinary = dict(arrays, controls=values.astype(original_dtype, copy=False))
    if delta:
        ordinary_ends = ends.copy()
        for r, (start, _) in enumerate(_runs(valid)):
            lo, hi = int(arrays["run_segments"][r]), int(arrays["run_segments"][r + 1])
            previous = start
            for j in range(lo, hi):
                previous += int(ends[j])
                ordinary_ends[j] = previous
        ordinary["ends"] = ordinary_ends
    ordinary_details = dict(details)
    ordinary_details.pop(_KEY)
    return ordinary, ordinary_details
