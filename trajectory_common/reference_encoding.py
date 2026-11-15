"""Request-local work reuse and complete-packet acceptance for references.

Payload builders are private and explicitly unverified. A public encoder must
freshly decode its complete packet and pass ``accept`` before it can win.
Normal diagnostics are descriptive and may be deferred to a portfolio winner.
"""

from __future__ import annotations

import hashlib
import json
import time

MAX_CACHE_BYTES = 32 << 20
BASE_MODEL_CACHE_BYTES = 1 << 20


def validate_byte_limit(value):
    """A private complete-packet ceiling; never an estimated compression size."""
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError('Byte limit must be a positive Python int or None')
    return value


class DominatedPayload(Exception):
    """Unverified work stopped by a monotone complete-packet byte bound."""

    def __init__(self, lower_bound, byte_limit, stage):
        if type(lower_bound) is not int or lower_bound < 0:
            raise ValueError('Byte lower bound must be a nonnegative Python int')
        if validate_byte_limit(byte_limit) is None:
            raise ValueError('A dominance certificate needs a byte limit')
        if not isinstance(stage, str) or not stage:
            raise ValueError('A dominance certificate needs a stage')
        if lower_bound < byte_limit:
            raise ValueError('A dominance certificate must meet its byte limit')
        self.lower_bound = lower_bound
        self.byte_limit = byte_limit
        self.stage = stage
        super().__init__(f'{stage}: mandatory bytes {lower_bound} >= incumbent {byte_limit}')

    def prepend(self, prefix, stage):
        """Translate a nested certificate into its uncompressed outer domain."""
        if type(prefix) is not int or prefix < 0:
            raise ValueError('Mandatory prefix bytes must be a nonnegative Python int')
        return DominatedPayload(
            self.lower_bound + prefix, self.byte_limit + prefix, stage + ' / ' + self.stage
        )


def boolean(value, name):
    if type(value) is not bool:
        raise ValueError(name + ' must be a bool')
    return value


def fingerprint(array):
    import numpy as np

    value = hashlib.sha256()
    value.update(json.dumps([list(array.shape), array.dtype.str], separators=(',', ':')).encode())
    for first in range(0, len(array), 128):
        value.update(np.ascontiguousarray(array[first : first + 128]).tobytes())
    return value.hexdigest()


class EncodingWork:
    """A bounded cache that exists only during one public selection call.

    Cache reservation is subtracted from member workspace. If that reservation
    prevents a candidate, a selector can evict the cache and retry under its
    original workspace and unchanged deadline, retaining the extra work record.
    Content fingerprints prevent stale hits after mutable caller input changes.
    Builder/author-stream counters count invocation attempts (including failures),
    not a claim that every attempted child process reached its numerical core.
    Source/normal counters count the actual audit function invocations.
    """

    def __init__(
        self,
        shape,
        faces,
        max_work_bytes,
        *,
        reuse=False,
        ordering=False,
        topology_storage='legacy',
        base_models=False,
    ):
        boolean(reuse, 'reuse_work')
        boolean(base_models, 'base_models')
        if topology_storage not in ('legacy', 'compact'):
            raise ValueError('Unknown triangle storage: ' + str(topology_storage))
        self.topology_storage = topology_storage
        n, t, d = shape
        estimate = (n * t * d * 4 + faces * 12 + n * 8 if ordering else 0) + faces * 24 + (64 << 10)
        if base_models:
            estimate += BASE_MODEL_CACHE_BYTES
        self.reserved_bytes = (
            min(MAX_CACHE_BYTES, estimate)
            if reuse and estimate <= min(MAX_CACHE_BYTES, max_work_bytes - (1 << 20))
            else 0
        )
        self.enabled = bool(reuse and self.reserved_bytes)
        self.requested = reuse
        self.work_bytes = max_work_bytes
        self.order_entry = None
        self.topology_entries = {}
        # One serialized base of the current field, shared by the pipelines that stack on it.
        self.base_models = base_models
        self.model_entry = None
        self.live_bytes = 0
        self.events = []
        self.counters = {
            name: 0
            for name in (
                'payload_builds',
                'author_encode_streams',
                'source_position_audits',
                'normal_diagnostic_audits',
                'order_executions',
                'order_cache_hits',
                'topology_executions',
                'topology_cache_hits',
                'cache_peak_bytes',
                'cache_reservation_fallbacks',
                'byte_bound_stops',
            )
            + (('base_model_executions', 'base_model_cache_hits') if base_models else ())
        }

    def check_bound(self, lower_bound, byte_limit, stage):
        validate_byte_limit(byte_limit)
        if type(lower_bound) is not int or lower_bound < 0:
            raise ValueError('Byte lower bound must be a nonnegative Python int')
        if not isinstance(stage, str) or not stage:
            raise ValueError('A byte bound needs a stage')
        if byte_limit is not None and lower_bound >= byte_limit:
            self.increment('byte_bound_stops')
            raise DominatedPayload(lower_bound, byte_limit, stage)

    def increment(self, name):
        self.counters[name] += 1

    def snapshot(self):
        return dict(self.counters)

    def delta(self, before):
        return {
            key: (value if key == 'cache_peak_bytes' else value - before.get(key, 0))
            for key, value in self.counters.items()
        }

    def member_work(self):
        return self.work_bytes - (self.reserved_bytes if self.enabled else 0)

    def clear(self, reason, *, fallback=False):
        self.order_entry = None
        self.model_entry = None
        self.topology_entries.clear()
        self.live_bytes = 0
        self.enabled = False
        if fallback:
            self.increment('cache_reservation_fallbacks')
        self.events.append(dict(event='cache-release', reason=str(reason), fallback=fallback))

    def _account(self):
        order_bytes = self.order_entry[2] if self.order_entry is not None else 0
        self.live_bytes = order_bytes + sum(len(v) for v in self.topology_entries.values())
        if self.model_entry is not None:
            self.live_bytes += len(self.model_entry[1])
        if self.live_bytes > self.reserved_bytes or self.live_bytes > MAX_CACHE_BYTES:
            self.clear('cache capacity reached')
            return False
        self.counters['cache_peak_bytes'] = max(self.counters['cache_peak_bytes'], self.live_bytes)
        return True

    def topology(self, faces, vertices):
        from trajectory_codec.mesh import topology_packet

        key = (vertices, fingerprint(faces)) if self.enabled else None
        if key is not None and key in self.topology_entries:
            self.increment('topology_cache_hits')
            return self.topology_entries[key]
        self.increment('topology_executions')
        packet = topology_packet.pack(faces, vertices, storage=self.topology_storage)
        if self.enabled:
            # Two domains suffice: original and the one cached permutation.
            if len(self.topology_entries) >= 2:
                self.topology_entries.clear()
            self.topology_entries[key] = packet
            self._account()
        return packet

    def base_model(self, name, epsilon, X, build):
        """The serialized base ``name`` of exactly this field, built once per selection.

        Fitting is deterministic, so a hit returns the bytes a second fit would.
        """
        if not (self.enabled and self.base_models):
            return build()
        key = (name, float(epsilon), fingerprint(X))
        if self.model_entry is not None and self.model_entry[0] == key:
            self.increment('base_model_cache_hits')
            return self.model_entry[1]
        self.increment('base_model_executions')
        model = build()
        if not isinstance(model, bytes):
            raise ValueError('A cached base must be its serialized bytes')
        self.model_entry = (key, model)
        self._account()
        return model

    def ordered(self, X, clock, faces, profile, max_work_bytes):
        import numpy as np
        from trajectory_codec.native import ordering

        key = (
            (profile, fingerprint(X), fingerprint(clock), fingerprint(faces))
            if self.enabled
            else None
        )
        if key is not None and self.order_entry is not None and self.order_entry[0] == key:
            self.increment('order_cache_hits')
            return self.order_entry[1]
        self.increment('order_executions')
        valid = np.ones(X.shape[:2], bool)
        order, stats = ordering.order(X, clock, valid, mode=profile, max_work_bytes=max_work_bytes)
        order = np.ascontiguousarray(order, dtype='<i4')
        n = len(X)
        if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError('Ordered MDZ permutation must name each original vertex exactly once')
        inverse = np.empty(n, np.int32)
        inverse[order] = np.arange(n, dtype=np.int32)
        ordered_x = np.ascontiguousarray(X[order])
        ordered_faces = np.ascontiguousarray(inverse[faces], dtype='<u4')
        result = (order, stats, ordered_x, ordered_faces)
        if self.enabled:
            # Cache owns its arrays; callers only receive read-only references.
            order = order.copy()
            result = (order, dict(stats), ordered_x, ordered_faces)
            for array in (order, ordered_x, ordered_faces):
                array.flags.writeable = False
            size = order.nbytes + ordered_x.nbytes + ordered_faces.nbytes
            self.order_entry = (key, result, size)
            self._account()
        return result


def normal_metrics(X, restored, clock, faces, epsilon, max_work_bytes, context):
    from trajectory_codec.mesh import mesh_metrics

    context.increment('normal_diagnostic_audits')
    result = mesh_metrics.compare_mesh(
        X, restored.positions, faces, times=clock, max_work_bytes=max_work_bytes
    )
    if result['max_error'] > epsilon:
        raise ValueError('Independent reference mesh audit failed')
    return result


def accept(
    X,
    times,
    triangles,
    epsilon,
    blob,
    metrics,
    decode,
    *,
    max_work_bytes,
    budget,
    context,
    normal_diagnostics=True,
    error_message='Fresh Euclidean error',
):
    """Fresh complete decode and mandatory original-source acceptance."""
    import numpy as np
    from trajectory_codec import api

    boolean(normal_diagnostics, 'normal_diagnostics')
    clock = np.ascontiguousarray(times, dtype='<f8')
    faces = np.ascontiguousarray(triangles, dtype='<u4')
    started = time.monotonic()
    restored = decode(blob)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (
        restored.positions.shape != X.shape
        or restored.positions.dtype != X.dtype
        or restored.times.dtype != clock.dtype
        or restored.times.shape != clock.shape
        or restored.times.tobytes() != clock.tobytes()
        or restored.triangles.dtype != faces.dtype
        or restored.triangles.shape != faces.shape
        or not np.array_equal(restored.triangles, faces)
    ):
        raise ValueError('Complete reference archive changed original mesh/source identities')
    context.increment('source_position_audits')
    quality = api.audit(X, restored.positions, np.ones(X.shape[:2], bool), float(epsilon))
    if not quality['passed']:
        raise ValueError(f"{error_message} {quality['max_error']} exceeds epsilon {epsilon}")
    normals = (
        normal_metrics(X, restored, clock, faces, epsilon, max_work_bytes, context)
        if normal_diagnostics
        else None
    )
    result = dict(
        metrics,
        complete_bytes=len(blob),
        full_coverage=True,
        audit_passed=True,
        audit_status='fresh-complete-source-audit',
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        decode_seconds=decode_seconds,
        audit_seconds=time.monotonic() - started,
        normal_metrics=normals,
        normal_diagnostics_performed=normal_diagnostics,
    )
    if normals is not None:
        result.update({key: value for key, value in normals.items() if key.startswith('normal_')})
    budget.remaining()
    return result
