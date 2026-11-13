"""Bounded corresponding-vertex and triangle-normal audits for mesh sequences.

Inputs are full-visibility vertex arrays and one fixed connectivity array. The
helper measures the supplied decoded positions using float64 arithmetic; archive
callers remain responsible for source-dtype decoding before calling it. It does
not perform nearest-neighbour matching, collision detection or self-intersection
certification. Normal percentiles are exact pooled sample percentiles, excluding
faces whose normal is undefined in either sequence.
"""

from __future__ import annotations

import math

import numpy as np
from trajectory_common.budget import DEFAULT_WORK_BYTES


def _integer(value, low, high, name):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not low <= int(value) <= high
    ):
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return int(value)


def _inputs(reference, decoded, triangles, times, max_work_bytes, frame_batch):
    # Refuse implicit whole-field list/object conversion. All shape and budget
    # checks precede finite masks, gather arrays and the exact-quantile buffer.
    for name, array in (("reference", reference), ("decoded", decoded)):
        if (
            not isinstance(array, np.ndarray)
            or array.ndim != 3
            or any(int(n) < 1 for n in array.shape)
            or array.shape[2] != 3
            or array.dtype.kind != "f"
            or array.dtype.itemsize not in (4, 8)
        ):
            raise ValueError(f"{name} must be a nonempty float32/float64 (vertices,frames,3) array")
    if reference.shape != decoded.shape:
        raise ValueError("Reference and decoded position shapes differ")
    n, t, _ = reference.shape
    if t > 4096:
        raise ValueError("Mesh audit accepts at most 4096 frames per call")
    if (
        not isinstance(triangles, np.ndarray)
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or len(triangles) < 1
        or triangles.dtype.kind not in "iu"
    ):
        raise ValueError("triangles must be a nonempty integer (faces,3) array")
    budget = _integer(max_work_bytes, 1 << 20, 1 << 40, "max_work_bytes")
    requested = _integer(frame_batch, 1, 256, "frame_batch")
    f = len(triangles)
    # Includes an exact angle buffer, quantile/partition allowance, unique-face
    # flags, and conservative float64 chunk/gather/cross-product temporaries.
    # Caller-owned input arrays are excluded; no pairwise matrix is allocated.
    persistent = f * t * 16 + f * 16 + t * 16 + (1 << 20)
    per_frame = n * 160 + f * 640
    if persistent + per_frame > budget:
        raise MemoryError(
            "Mesh audit including exact normal percentile exceeds workspace budget; use a smaller clip"
        )
    effective = min(t, requested, (budget - persistent) // per_frame)
    estimated = persistent + effective * per_frame
    if int(triangles.min()) < 0 or int(triangles.max()) >= n:
        raise ValueError("Triangle index lies outside the source vertex array")
    if times is None:
        clock = np.arange(t, dtype=np.float64)
    else:
        try:
            clock = np.asarray(times, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("Invalid mesh timestamps") from error
        if (
            clock.shape != (t,)
            or not np.all(np.isfinite(clock))
            or not np.all(clock[1:] > clock[:-1])
        ):
            raise ValueError("Mesh timestamps must be finite and strictly increasing")
    return clock, budget, requested, int(effective), int(estimated)


def _finite(array, message):
    if not np.all(np.isfinite(array)):
        raise ValueError(message)


def _normal_vectors(positions, triangles):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        edge1 = positions[triangles[:, 1]] - positions[triangles[:, 0]]
        edge2 = positions[triangles[:, 2]] - positions[triangles[:, 0]]
        cross = np.cross(edge1, edge2)
        double_area = np.hypot.reduce(cross, axis=-1)
    _finite(cross, "Triangle edge/cross-product arithmetic exceeds finite float64 range")
    _finite(double_area, "Triangle area exceeds finite float64 range")
    normals = np.zeros_like(cross)
    np.divide(cross, double_area[..., None], out=normals, where=double_area[..., None] > 0)
    return normals, double_area


def compare_mesh(
    reference, decoded, triangles, *, times=None, max_work_bytes=DEFAULT_WORK_BYTES, frame_batch=8
):
    """Audit full-visibility, fixed-connectivity mesh positions and face normals.

    ``reference`` and ``decoded`` have shape (N,T,3); ``triangles`` is (F,3).
    Inputs may be non-contiguous, but must already be float32/64 NumPy arrays.
    Both are converted to float64 only in bounded frame chunks. Mixed float32
    and float64 inputs are accepted and their supplied values are compared;
    no implicit cast to the source dtype changes the decoded coordinates.

    Angle statistics use jointly nondegenerate face-time samples. Degenerate
    means zero twice-area in float64 arithmetic. The mean weights each sample
    by its reference triangle area; p95 and maximum are unweighted. Sample
    times are recorded, not used as duration weights. All normal values are
    zero with ``normal_metrics_defined=False`` when no valid pair exists.

    Working memory is preflighted, excluding caller-owned inputs. The exact
    normal-percentile buffer is charged to the budget and excessive clips are
    rejected before allocating it. Frame chunks shrink within the supplied
    budget. Returned values are finite JSON-compatible Python scalars.
    """
    clock, budget, requested, batch, estimated = _inputs(
        reference, decoded, triangles, times, max_work_bytes, frame_batch
    )
    n, t, _ = reference.shape
    f = len(triangles)
    angle_values = np.empty(f * t, dtype=np.float64)
    source_degenerate = np.zeros(f, dtype=bool)
    decoded_degenerate = np.zeros(f, dtype=bool)
    vertex_max = vertex_scale = vertex_sumsq = barycenter_max = 0.0
    normal_max = area_scale = scaled_area_sum = scaled_angle_area_sum = 0.0
    angle_count = normal_flips = source_degenerate_samples = decoded_degenerate_samples = 0
    for first in range(0, t, batch):
        stop = min(first + batch, t)
        a = reference[:, first:stop].astype(np.float64, copy=True)
        b = decoded[:, first:stop].astype(np.float64, copy=True)
        _finite(a, "Reference contains a nonfinite visible coordinate")
        _finite(b, "Decoded mesh contains a nonfinite coordinate")
        with np.errstate(over="ignore", invalid="ignore"):
            delta = b - a
            error = np.hypot.reduce(delta, axis=-1)
        _finite(error, "Position-error arithmetic exceeds finite float64 range")
        maximum = float(error.max())
        vertex_max = max(vertex_max, maximum)
        # Scaled accumulation avoids overflow from squaring large finite errors.
        if maximum > vertex_scale:
            vertex_sumsq *= (vertex_scale / maximum) ** 2
            vertex_scale = maximum
        if vertex_scale:
            vertex_sumsq += float(np.sum((error / vertex_scale) ** 2, dtype=np.float64))
        with np.errstate(over="ignore", invalid="ignore"):
            bary_delta = (
                delta[triangles[:, 0]] / 3 + delta[triangles[:, 1]] / 3 + delta[triangles[:, 2]] / 3
            )
            bary_error = np.hypot.reduce(bary_delta, axis=-1)
        _finite(bary_error, "Barycenter-error arithmetic exceeds finite float64 range")
        barycenter_max = max(barycenter_max, float(bary_error.max()))
        source_normal, source_area = _normal_vectors(a, triangles)
        decoded_normal, decoded_area = _normal_vectors(b, triangles)
        bad_a, bad_b = source_area == 0, decoded_area == 0
        source_degenerate_samples += int(np.count_nonzero(bad_a))
        decoded_degenerate_samples += int(np.count_nonzero(bad_b))
        source_degenerate |= bad_a.any(axis=1)
        decoded_degenerate |= bad_b.any(axis=1)
        good = ~(bad_a | bad_b)
        if not np.any(good):
            continue
        dot = np.clip(np.einsum("...i,...i->...", source_normal, decoded_normal), -1, 1)
        normal_flips += int(np.count_nonzero((dot < 0) & good))
        # atan2 is stable near zero/180 degrees and gives exactly zero for
        # identical normals, unlike acos of a rounded dot product.
        cross_norm = np.hypot.reduce(np.cross(source_normal, decoded_normal), axis=-1)
        angles = np.degrees(np.arctan2(cross_norm[good], dot[good]))
        _finite(angles, "Normal-angle arithmetic is nonfinite")
        count = len(angles)
        angle_values[angle_count : angle_count + count] = angles
        angle_count += count
        normal_max = max(normal_max, float(angles.max()))
        weights = source_area[good]  # Twice-area has the same normalized weights.
        maximum_area = float(weights.max())
        if maximum_area > area_scale:
            factor = area_scale / maximum_area
            scaled_area_sum *= factor
            scaled_angle_area_sum *= factor
            area_scale = maximum_area
        normalized = weights / area_scale
        scaled_area_sum += float(np.sum(normalized, dtype=np.float64))
        scaled_angle_area_sum += float(np.sum(normalized * angles, dtype=np.float64))
    normal_p95 = (
        float(np.percentile(angle_values[:angle_count], 95, overwrite_input=True))
        if angle_count
        else 0.0
    )
    rms = vertex_scale * math.sqrt(min(1.0, vertex_sumsq / (n * t))) if vertex_scale else 0.0
    result = dict(
        schema=1,
        vertices=int(n),
        frames=int(t),
        faces=int(f),
        vertex_samples=int(n * t),
        reference_dtype=reference.dtype.str,
        decoded_dtype=decoded.dtype.str,
        max_error=float(vertex_max),
        rms_error=float(rms),
        triangle_barycenter_max_error=float(barycenter_max),
        corresponding_surface_position_upper_bound=float(vertex_max),
        normal_metrics_defined=bool(angle_count),
        normal_samples=int(angle_count),
        normal_mean_area_weighted_degrees=float(scaled_angle_area_sum / scaled_area_sum)
        if scaled_area_sum
        else 0.0,
        normal_p95_degrees=normal_p95,
        normal_max_degrees=float(normal_max),
        normal_flip_count=int(normal_flips),
        normal_flip_fraction=float(normal_flips / angle_count) if angle_count else 0.0,
        source_degenerate_face_samples=int(source_degenerate_samples),
        decoded_degenerate_face_samples=int(decoded_degenerate_samples),
        source_degenerate_faces=int(np.count_nonzero(source_degenerate)),
        decoded_degenerate_faces=int(np.count_nonzero(decoded_degenerate)),
        normal_skipped_face_samples=int(f * t - angle_count),
        time_range=[float(clock[0]), float(clock[-1])],
        requested_frame_batch=int(requested),
        effective_frame_batch=int(batch),
        estimated_work_bytes=int(estimated),
        max_work_bytes=int(budget),
        error_scope="supplied corresponding vertices at original sample times; full visibility",
        normal_scope="pooled jointly nondegenerate face-time samples; mean weighted by reference area, p95/max unweighted",
        surface_bound_scope="identical piecewise-linear triangle connectivity and retained vertex identities at sampled times",
        self_intersections_certified=False,
    )
    return result
