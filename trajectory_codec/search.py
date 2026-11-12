"""Bounded request-local reuse and an explicit codec-API trial ledger.

No numerical library is imported at module load. Cached values are immutable
complete packets, never source arrays. Counters describe API requests/executions;
backend model, fitting and layout searches are outside this ledger's scope.
"""

from __future__ import annotations
from collections import OrderedDict
from contextvars import ContextVar
import hashlib
import json
import math
from pathlib import Path

_CURRENT = ContextVar('trajectory_codec_search', default=None)
COMPOSITES = frozenset(('auto-grouped', 'auto-spatiotemporal'))
NODE_BYTES = 2048
ENTRY_BYTES = 512
HASH_WORK_BYTES = 128 << 10


class SearchLimitExceeded(TimeoutError):
    """An explicit request-level executed-leaf allowance was exhausted."""


def current_session():
    return _CURRENT.get()


def source_identity():
    """Identity of native Python producer/decoder code; once per Auto request."""
    h = hashlib.sha256()
    package = Path(__file__).parent
    paths = sorted(
        p for p in package.rglob('*.py') if '__pycache__' not in p.relative_to(package).parts
    )
    if len(paths) > 128 or sum(p.stat().st_size for p in paths) > 16 << 20:
        raise ValueError('search source inventory exceeds bounds')
    for p in paths:
        if p.stat().st_size > 2 << 20:
            raise ValueError('search source file exceeds bounds')
        h.update(p.relative_to(package).as_posix().encode())
        with p.open('rb') as handle:
            for chunk in iter(lambda: handle.read(65536), b''):
                h.update(chunk)
    return h.hexdigest()


def _scalar(value, budget=None, depth=0):
    if budget is None:
        budget = [32768]
    budget[0] -= 64
    if depth > 12 or budget[0] < 0:
        raise TypeError('option nesting/size limit')
    # Type tags deliberately preserve bool/int/float and list/tuple distinctions.
    if value is None:
        return ('none',)
    if type(value) is bool:
        return ('bool', value)
    if type(value) is int:
        bits = value.bit_length()
        budget[0] -= max(1, bits)  # Decimal digits/sign fit this bound plus node overhead.
        if bits > 4096 or budget[0] < 0:
            raise TypeError('oversized integer option')
        return ('int', value)
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError('nonfinite option')
        return ('float', value.hex())
    if type(value) is str:
        # ensure_ascii JSON uses up to a 12-byte surrogate pair per codepoint.
        budget[0] -= 12 * len(value)
        if len(value) > 16384 or budget[0] < 0:
            raise TypeError('oversized option')
        return ('str', value)
    if type(value) in (list, tuple):
        if len(value) > 128:
            raise TypeError('oversized option sequence')
        return (type(value).__name__, tuple(_scalar(x, budget, depth + 1) for x in value))
    if type(value) is dict:
        if len(value) > 128 or any(type(k) is not str for k in value):
            raise TypeError('option keys')
        budget[0] -= 12 * sum(len(k) for k in value)
        if budget[0] < 0:
            raise TypeError('oversized option keys')
        return ('dict', tuple((k, _scalar(value[k], budget, depth + 1)) for k in sorted(value)))
    raise TypeError('non-JSON/custom option; do not cache')


def _array_hash(h, value):
    if value is None:
        h.update(b'none')
        return
    import numpy as np

    if type(value) not in (np.ndarray, np.memmap):
        raise TypeError('custom/non-array input; do not cache')
    if value.dtype.hasobject:
        raise TypeError('object-containing input; do not cache pointers')
    if value.dtype.kind not in 'biuf' or value.dtype.itemsize > 8:
        raise TypeError('unsupported/wide scalar storage; keep legacy producer path')
    h.update(str(value.dtype.str).encode())
    h.update(str((tuple(value.shape), tuple(value.strides), bool(value.flags.aligned))).encode())
    view = memoryview(value)
    if view.c_contiguous:
        raw = view.cast('B')
        for offset in range(0, len(raw), 65536):
            h.update(raw[offset : offset + 65536])
    else:
        # Bounded C-order logical bytes; no whole-array contiguity copy.
        for chunk in np.nditer(
            value,
            flags=['external_loop', 'buffered', 'zerosize_ok'],
            op_flags=['readonly'],
            order='C',
            buffersize=4096,
        ):
            h.update(memoryview(chunk).cast('B'))


def request_key(X, times, valid, epsilon, method, options, threads, work, identity, callables):
    try:
        h = hashlib.sha256()
        descriptor = _scalar(
            dict(
                method=method,
                options=options,
                epsilon=epsilon,
                threads=threads,
                max_work_bytes=work,
                source=identity,
            )
        )
        encoded = json.dumps(descriptor, separators=(',', ':')).encode()
        if len(encoded) > 65536:
            return None
        h.update(encoded)
        h.update(str(callables).encode())
        for array in (X, times, valid):
            _array_hash(h, array)
        return h.hexdigest()
    except (TypeError, ValueError, BufferError, RecursionError):
        return None


class SearchSession:
    """Context-local, promptly released cache plus bounded diagnostic detail.

    Packet/entry and node charges conservatively include Python containers.
    Before a producer runs, retained auxiliary data is evicted to its workspace
    headroom. Fixed counters/control frames use the API's existing administrative
    reserve; they are not a claim about total process RSS (hard CLI caps remain).
    Detailed nodes may be truncated without changing an existing search plan.
    """

    def __init__(
        self,
        *,
        max_work_bytes,
        cache_bytes=None,
        max_nodes=256,
        max_leaf_trials=None,
        identity=None,
    ):
        if type(max_work_bytes) is not int or max_work_bytes < 1 << 20:
            raise ValueError('search workspace must be at least1 MiB')
        if cache_bytes is None:
            cache_bytes = min(8 << 20, max_work_bytes // 8)
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= max_work_bytes:
            raise ValueError('invalid search cache byte cap')
        if type(max_nodes) is not int or not 0 <= max_nodes <= 65536:
            raise ValueError('invalid search node cap')
        if max_leaf_trials is not None and (
            type(max_leaf_trials) is not int or max_leaf_trials < 1
        ):
            raise ValueError('invalid executed leaf limit')
        if identity is not None and (type(identity) is not str or len(identity) > 256):
            raise ValueError('search identity must be bounded text')
        self.work = max_work_bytes
        self.cache_cap = cache_bytes
        self.max_nodes = max_nodes
        self.max_leaf_trials = max_leaf_trials
        self.identity = source_identity() if identity is None else identity
        self.cache = OrderedDict()
        self.nodes = []
        self.stack = []
        self.pending = None
        self.token = None
        self.cache_bytes = 0
        self.cache_peak = 0
        self.ledger_peak = 0
        self.auxiliary_peak = 0
        self.room = max_work_bytes
        self.counts = dict(
            requested_nodes=0,
            executed_nodes=0,
            executed_leaf_trials=0,
            cache_hits=0,
            failed_nodes=0,
            failed_leaf_trials=0,
            log_nodes_dropped=0,
            cache_evictions=0,
            unkeyed_nodes=0,
        )
        self.failures = {}
        self.closed = False

    @property
    def ledger_bytes(self):
        return len(self.nodes) * NODE_BYTES

    def __enter__(self):
        if self.closed or self.token is not None:
            raise RuntimeError('search session cannot be reused')
        self.token = _CURRENT.set(self)
        return self

    def __exit__(self, *exc):
        _CURRENT.reset(self.token)
        self.token = None
        self.cache.clear()
        self.cache_bytes = 0
        self.pending = None
        self.stack.clear()
        self.closed = True

    def _evict(self, room):
        while self.cache and self.cache_bytes + self.ledger_bytes > room:
            _, entry = self.cache.popitem(last=False)
            self.cache_bytes -= len(entry[0]) + ENTRY_BYTES
            self.counts['cache_evictions'] += 1
        if not self.cache:
            self.cache.clear()
        while self.nodes and self.cache_bytes + self.ledger_bytes > room:
            self.nodes.pop(0)
            self.counts['log_nodes_dropped'] += 1

    def prepare(self, need, work):
        self.room = max(0, min(self.work, work) - need)
        self._evict(self.room)
        return self.room >= HASH_WORK_BYTES

    def begin(self, method, leaf, key):
        self.counts['requested_nodes'] += 1
        node = dict(
            id=self.counts['requested_nodes'],
            parent=self.stack[-1] if self.stack else None,
            method=str(method)[:80],
            leaf=leaf,
            key_prefix=key[:16] if key else None,
            status='running',
            verified=False,
            packet_bytes=None,
        )
        if key is None:
            self.counts['unkeyed_nodes'] += 1
        if self.max_nodes and self.ledger_bytes + NODE_BYTES + self.cache_bytes <= self.room:
            if len(self.nodes) >= self.max_nodes:
                self.nodes.pop(0)
                self.counts['log_nodes_dropped'] += 1
            self.nodes.append(node)
            self.ledger_peak = max(self.ledger_peak, self.ledger_bytes)
            self.auxiliary_peak = max(self.auxiliary_peak, self.cache_bytes + self.ledger_bytes)
        else:
            self.counts['log_nodes_dropped'] += 1
        self.stack.append(node['id'])
        return node

    def lookup(self, key):
        if key is None:
            return None
        entry = self.cache.get(key)
        if entry is not None:
            self.cache.move_to_end(key)
        return entry

    def execution(self, node):
        if (
            node['leaf']
            and self.max_leaf_trials is not None
            and self.counts['executed_leaf_trials'] >= self.max_leaf_trials
        ):
            raise SearchLimitExceeded('Executed codec-API leaf trial limit exhausted')
        node['executed'] = True
        self.counts['executed_nodes'] += 1
        if node['leaf']:
            self.counts['executed_leaf_trials'] += 1

    def remember(self, key, packet, node_id=None):
        if key is None or type(packet) is not bytes:
            return
        cost = len(packet) + ENTRY_BYTES
        cap = min(self.cache_cap, max(0, self.room - self.ledger_bytes))
        if cost > cap:
            return
        previous = self.cache.pop(key, None)
        if previous is not None:
            self.cache_bytes -= len(previous[0]) + ENTRY_BYTES
        while self.cache and self.cache_bytes + cost > cap:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= len(old[0]) + ENTRY_BYTES
            self.counts['cache_evictions'] += 1
        self.cache[key] = (packet, node_id)
        self.cache_bytes += cost
        self.cache_peak = max(self.cache_peak, self.cache_bytes)
        self.auxiliary_peak = max(self.auxiliary_peak, self.cache_bytes + self.ledger_bytes)

    def finish(self, node, key, packet, verified, hit=False):
        node.update(
            status='cache-hit' if hit else 'pass', verified=bool(verified), packet_bytes=len(packet)
        )
        if hit:
            self.counts['cache_hits'] += 1
        elif verified:
            self.remember(key, packet, node['id'])
        self.pending = (key, hashlib.sha256(packet).digest(), node)

    def accept_packet(self, packet):
        """Promote the just-returned packet after the caller's independent audit."""
        if self.pending is None or self.pending[1] != hashlib.sha256(packet).digest():
            return
        key, _, node = self.pending
        node['verified'] = True
        self.remember(key, packet, node['id'])
        self.pending = None

    def failed(self, node, error):
        node.update(status='failed', error_type=type(error).__name__, error=str(error)[:160])
        self.counts['failed_nodes'] += 1
        if node['leaf'] and node.get('executed'):
            self.counts['failed_leaf_trials'] += 1
        method = (
            node['method']
            if node['method'] in self.failures or len(self.failures) < 64
            else '<other>'
        )
        self.failures[method] = self.failures.get(method, 0) + 1
        self.pending = None

    def end(self, node):
        if self.stack and self.stack[-1] == node['id']:
            self.stack.pop()

    def report(self):
        return dict(
            schema=1,
            scope='codec API requests; excludes backend model/fitting/layout subtrials',
            **self.counts,
            ledger_complete=self.counts['log_nodes_dropped'] == 0,
            missing_detail_reason='bounded ledger/workspace headroom'
            if self.counts['log_nodes_dropped']
            else None,
            auxiliary_peak_bytes=self.auxiliary_peak,
            cache_cap_bytes=self.cache_cap,
            cache_peak_bytes=self.cache_peak,
            cache_live_bytes=self.cache_bytes,
            ledger_peak_bytes=self.ledger_peak,
            ledger_live_bytes=self.ledger_bytes,
            max_nodes=self.max_nodes,
            max_executed_leaf_trials=self.max_leaf_trials,
            source_identity=self.identity,
            failures_by_method=dict(self.failures),
            nodes=[dict(x) for x in self.nodes],
        )
