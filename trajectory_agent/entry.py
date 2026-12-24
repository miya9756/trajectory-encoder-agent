"""One Python call for every scope: ``compress(source, ...) -> Result``.

The call picks the scope from its inputs exactly as ``trajectory compress``
does (or takes ``scope=``), runs that scope's selector unchanged, and returns
a :class:`Result`: the complete file and the few facts every scope reports
the same way (scope, format, winner, largest measured error), beside the
selector's own audit and plan. Above a selector's limits it runs the tiled
selector of the same scope, as the agent README describes. Options of the
selector pass through by name; a name the selector does not take is refused
with the list of names it does take.

The selectors stay the reference: this module adds no candidate, changes no
default and writes the same bytes as the command line, which also installs
process limits that a library call leaves to its caller. ``decode`` (in
``trajectory_agent.decoding``) opens every file this returns.

No numerical package is imported at module level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import math
import os
from pathlib import Path
import tempfile
import time

from trajectory_common.budget import MAX_WORK_BYTES, Budget

SCOPES = ('trajectory', 'observed-field', 'mesh', 'mesh-sequence', 'primitives', 'splats')
FEVER_MAGIC = b'4EVER\0\0\0'
NPY_MAGIC = b'\x93NUMPY'
# The options that send a command line to a scope (``trajectory_agent.main``).
_SEQUENCE_OPTIONS = ('block_frames', 'codec')
_OBSERVED_OPTIONS = ('candidates', 'objective', 'plas_python')
# Options that choose the tiled selector of a scope.
_TILED_OPTIONS = ('tile_tracks', 'order', 'tile_work_bytes', 'tile_wall_seconds')


@dataclass(frozen=True)
class Result:
    """The accepted file of one compression and what was measured on it.

    ``data`` is the complete file: every model, index, permutation and side
    table is in it, and ``size`` is its length. ``winner`` is the accepted
    candidate's label; a tiled field or a mesh sequence has one winner per
    tile or block and lists them as ``label xN``. ``max_error`` is the largest
    error measured on the file decoded afresh: a number, or one number per
    bounded field for a Gaussian scene, and None for a 4EVER scene, whose
    geometry is kept exactly (or within ``position_bound``) and whose palette
    error is measured in ``audit``, not bounded. ``audit`` and ``plan`` are the
    selector's own records, in the saved formats of that scope. ``limits`` is
    the workspace and wall time the selector received from the budget, each
    at most that selector's maximum; it is empty without a budget.
    """

    scope: str
    selector: str
    format: str
    data: bytes = field(repr=False)
    winner: str
    max_error: object
    audit: dict = field(repr=False)
    plan: dict = field(repr=False)
    limits: dict = field(default_factory=dict)

    @property
    def size(self):
        return len(self.data)

    @property
    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()

    def save(self, path):
        """Write the file to ``path``, which must not exist; return the path."""
        from trajectory_common import platform_limits

        path = Path(path).absolute()
        if os.path.lexists(path):
            raise FileExistsError('Output must be new: ' + str(path))
        fd, name = tempfile.mkstemp(
            prefix='.' + path.name + '.', suffix='.partial', dir=path.parent
        )
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(self.data)
                handle.flush()
                os.fsync(handle.fileno())
            platform_limits.rename_noreplace(name, path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
        return path


def _magic(source):
    """The first bytes of an in-memory file or of a named file, else ``b''``."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source[:8])
    if isinstance(source, (str, os.PathLike)) and os.path.isfile(source):
        with open(source, 'rb') as handle:
            return handle.read(8)
    return b''


def scope_of(source=None, **inputs):
    """The scope ``compress`` runs for these inputs, as ``trajectory compress`` decides it.

    A ``.4ever`` scene is ``primitives``; ``ply`` or ``rotvec`` a Gaussian scene
    (``splats``); ``block_frames`` or ``codec`` a ``mesh-sequence``;
    ``triangles`` a ``mesh``; identities, labels, author decoders,
    ``candidates``, ``objective`` or ``plas_python`` an ``observed-field``;
    anything else a streamed point field (``trajectory``).
    """
    given = {key for key, value in inputs.items() if value is not None}
    if _magic(source).startswith(FEVER_MAGIC):
        return 'primitives'
    if given & {'ply', 'rotvec'}:
        return 'splats'
    if given & set(_SEQUENCE_OPTIONS):
        return 'mesh-sequence'
    if 'triangles' in given:
        return 'mesh'
    if given & ({'track_ids', 'labels', 'decoders'} | set(_OBSERVED_OPTIONS)):
        return 'observed-field'
    return 'trajectory'


def _array(value, name):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (str, os.PathLike)):
        if not _magic(value).startswith(NPY_MAGIC):
            raise ValueError('%s must be an array or a .npy file: %s' % (name, value))
        return np.load(value, mmap_mode='r', allow_pickle=False)
    raise TypeError('%s must be a NumPy array or the path of a .npy file' % name)


def _clock(times, frames):
    import numpy as np

    if times is None:
        return np.arange(frames, dtype=np.float64)
    return np.ascontiguousarray(_array(times, 'times'), dtype=np.float64)


def _epsilon(value, scope):
    if scope == 'primitives':
        if value is not None:
            raise ValueError(
                'A 4EVER scene is accepted per attribute, not by epsilon; '
                'position_bound lets the centres move'
            )
        return None
    if scope == 'splats':
        if not isinstance(value, dict) or not {'position', 'rotvec'} <= set(value):
            raise ValueError(
                "A Gaussian scene takes one bound per field: "
                "epsilon=dict(position=..., rotvec=...[, scale=..., dc=...])"
            )
        return dict(value)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError('epsilon, the largest Euclidean error, must be finite and positive')
    return float(value)


def _limits(budget, scope, *, work=MAX_WORK_BYTES, wall=None):
    """What the selector receives from a :class:`Budget`; nothing without one.

    The budget is a ceiling. A selector never receives more than the caller
    declared, nor more than it admits (``work``, ``wall``), so a budget above a
    selector's maximum runs as that maximum instead of failing. A tiled
    selector gives one tile its share itself (``tiled_field.tile_workspace``).
    """
    if budget is None:
        return {}
    if not isinstance(budget, Budget):
        raise TypeError('budget must be a trajectory_common.budget.Budget')
    if budget.threads != 1 and scope != 'trajectory':
        raise ValueError('Only the trajectory scope encodes with more than one thread')
    limits = dict(max_work_bytes=min(budget.work_bytes, work))
    left = budget.remaining()
    if left is not None:
        limits['wall_seconds'] = left if wall is None else min(left, wall)
    return limits


def _options(selector, options, managed, scope):
    """The caller's options that ``selector`` takes; refuse any other name."""
    taken = {
        name
        for name, p in inspect.signature(selector).parameters.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    } - set(managed)
    unknown = sorted(set(options) - taken)
    if unknown:
        raise TypeError(
            'compress(scope=%r) runs %s.%s, which takes no %s; its options are: %s'
            % (
                scope,
                selector.__module__,
                selector.__name__,
                ', '.join(unknown),
                ', '.join(sorted(taken)),
            )
        )
    return options


def _name(selector):
    return selector.__module__ + '.' + selector.__name__


def _counts(counts):
    return ', '.join('%s x%d' % (label, count) for label, count in counts.items())


def _trajectory(X, epsilon, times, valid, profile, budget, options):
    import numpy as np
    from trajectory_codec import api
    from . import cli
    from .point_stream import write_stream
    from .selection import select_encoder

    X = _array(X, 'positions')
    # The command line's pilot, so that both write the same stream.
    options.setdefault('pilot_tracks', cli.PILOT_TRACKS)
    options.setdefault('tile_tracks', cli.TILE_TRACKS)
    batch = options.pop('batch_tracks', cli.BATCH_TRACKS)
    if type(batch) is not int or not 1 <= batch <= 4096:
        raise ValueError('batch_tracks must be an integer from 1 to 4096')
    managed = ('X', 'times', 'valid', 'epsilon', 'profile', 'max_work_bytes', 'threads')
    options = _options(select_encoder, options, managed, 'trajectory')
    limits = _limits(budget, 'trajectory')
    work = limits.get('max_work_bytes', 256 << 20)
    threads = 1 if budget is None else budget.threads
    deadline = None if budget is None else budget.deadline
    clock = _clock(times, X.shape[1])
    if valid is not None:
        valid = _array(valid, 'valid')
    plan = select_encoder(
        X,
        clock,
        valid,
        epsilon,
        profile=profile or 'balanced',
        max_work_bytes=work,
        threads=threads,
        **options,
    )
    method = plan['selected']['method']
    chosen = dict(plan['selected'].get('options', {}))
    tracks, frames, dims = X.shape
    if api.workspace_bound((min(tracks, batch), frames, dims), method) > work:
        raise MemoryError('Encoding batch exceeds workspace; reduce batch_tracks')

    def batches():
        for first in range(0, tracks, batch):
            x = np.ascontiguousarray(X[first : first + batch])
            mask = (
                np.isfinite(x).all(axis=2)
                if valid is None
                else np.ascontiguousarray(valid[first : first + batch])
            )
            yield x, mask

    def progress(_done):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError('Wall deadline exhausted while encoding the stream')

    progress(0)
    chunks = []
    stats = write_stream(
        chunks.append,
        batches(),
        shape=X.shape,
        dtype=X.dtype,
        times=clock,
        epsilon=epsilon,
        method=method,
        options=chosen,
        batch_tracks=batch,
        threads=threads,
        max_work_bytes=work,
        drop_fraction=options.get('drop_fraction', 0.0),
        progress=progress,
    )
    return Result(
        'trajectory',
        _name(select_encoder),
        'trc-stream',
        b''.join(chunks),
        plan['selected']['label'],
        stats['max_error'],
        stats,
        plan,
        limits,
    )


def _observed(X, epsilon, times, valid, track_ids, labels, decoders, profile, budget, options):
    from . import observed, tiled_field

    X = _array(X, 'positions')
    tracks, frames = X.shape[:2]
    tiled = options.pop('tiled', None)
    if tiled is None:
        tiled = (
            tracks > observed.MAX_TRACKS
            or tracks * frames > observed.MAX_SAMPLES
            or bool(set(options) & set(_TILED_OPTIONS))
        )
    selector = tiled_field.select_tiled_field if tiled else observed.select_field_encoder
    managed = ('X', 'times', 'valid', 'epsilon', 'track_ids', 'organ_labels', 'decoder_binaries')
    managed += ('profile', 'max_work_bytes', 'wall_seconds')
    options = _options(selector, options, managed, 'observed-field')
    limits = _limits(
        budget,
        'observed-field',
        wall=tiled_field.MAX_WALL_SECONDS if tiled else observed.MAX_WALL_SECONDS,
    )
    blob, plan = selector(
        X,
        None if times is None else _clock(times, frames),
        None if valid is None else _array(valid, 'valid'),
        epsilon,
        track_ids=track_ids,
        organ_labels=labels,
        decoder_binaries=decoders,
        profile=profile or observed.DEFAULT_PROFILE,
        **limits,
        **options,
    )
    if tiled:
        audit = plan['independent_audit']
        winner = _counts(plan['winners'])
    else:
        audit = plan['selected']['independent_audit']
        winner = plan['selected']['label']
    return Result(
        'observed-field',
        _name(selector),
        'trc',
        blob,
        winner,
        audit['max_error'],
        audit,
        plan,
        limits,
    )


def _mesh(X, epsilon, times, triangles, decoders, profile, budget, options):
    from trajectory_common import catalogue
    from . import mesh, staged_mesh, tiled_mesh

    X = _array(X, 'positions')
    faces = _array(triangles, 'triangles')
    vertices, frames = X.shape[:2]
    native = profile in catalogue.PROFILES['mesh']
    tiled = options.pop('tiled', None)
    if tiled is None:
        tiled = not native and (
            vertices > mesh.MAX_VERTICES
            or vertices * frames > mesh.MAX_SAMPLES
            or bool(set(options) & set(_TILED_OPTIONS))
        )
    managed = ('X', 'times', 'triangles', 'epsilon', 'profile', 'max_work_bytes', 'wall_seconds')
    if native:
        if decoders:
            raise ValueError('The native mesh profiles run no author decoder')
        selector, extra = mesh.select_mesh_encoder, {}
    else:
        selector = tiled_mesh.select_tiled_mesh if tiled else staged_mesh.select_staged_mesh
        profile = profile or (tiled_mesh.DEFAULT_PROFILE if tiled else staged_mesh.DEFAULT_PROFILE)
        extra = dict(decoder_binaries=decoders)
        managed += ('decoder_binaries',)
    options = _options(selector, options, managed, 'mesh')
    if tiled:
        from .tiled_field import MAX_WALL_SECONDS

        limits = _limits(budget, 'mesh', wall=MAX_WALL_SECONDS)
    else:
        limits = _limits(budget, 'mesh')
    blob, plan = selector(
        X,
        _clock(times, frames),
        faces,
        epsilon,
        profile=profile,
        **extra,
        **limits,
        **options,
    )
    if tiled:
        audit, winner = plan['independent_audit'], _counts(plan['winners'])
    else:
        audit, winner = plan['selected'], plan['selected']['label']
    return Result(
        'mesh', _name(selector), 'trc', blob, winner, audit['max_error'], audit, plan, limits
    )


def _sequence(X, epsilon, times, triangles, decoders, profile, budget, options):
    import numpy as np
    from .mesh_sequence import MAX_WORK_BYTES as SEQUENCE_WORK_BYTES, compress_file

    if profile is not None:
        raise ValueError('A mesh sequence names its block codec with codec=, not a profile')
    codec = options.pop('codec', 'temporal')
    family = 'mdz' if codec.startswith('mdz') else 'pfpl' if codec == 'pfpl' else None
    binary = None
    if family is not None:
        if not decoders or family not in decoders:
            raise ValueError('codec=%r needs decoders={%r: PATH}' % (codec, family))
        binary = decoders[family]
    managed = ('input', 'output', 'triangles', 'times', 'epsilon', 'codec', 'binary')
    managed += ('max_work_bytes', 'wall_seconds', 'summary_path')
    options = _options(compress_file, options, managed, 'mesh-sequence')
    limits = _limits(budget, 'mesh-sequence', work=SEQUENCE_WORK_BYTES)
    with tempfile.TemporaryDirectory(prefix='trajectory-sequence-') as folder:
        folder = Path(folder)

        def path(value, name):
            if value is None or isinstance(value, (str, os.PathLike)):
                return value
            target = folder / (name + '.npy')
            np.save(target, np.asarray(value), allow_pickle=False)
            return target

        output = folder / 'sequence.mseq'
        summary = compress_file(
            path(X, 'positions'),
            output,
            triangles=path(triangles, 'triangles'),
            times=None if times is None else path(_clock(times, None), 'times'),
            epsilon=epsilon,
            codec=codec,
            binary=binary,
            **limits,
            **options,
        )
        data = output.read_bytes()
    winner = _counts(summary['selection']['selected_counts'])
    return Result(
        'mesh-sequence',
        _name(compress_file),
        'mseq',
        data,
        winner,
        summary['max_error'],
        summary,
        summary,
        limits,
    )


def _primitives(source, allow_reorder, profile, budget, options):
    from .primitives import DEFAULT_PROFILE, MAX_WALL_SECONDS, select_primitive_encoder

    if isinstance(source, (str, os.PathLike)):
        source = Path(source).read_bytes()
    elif isinstance(source, (bytearray, memoryview)):
        source = bytes(source)
    managed = ('source', 'allow_reorder', 'profile', 'max_work_bytes', 'wall_seconds')
    options = _options(select_primitive_encoder, options, managed, 'primitives')
    limits = _limits(budget, 'primitives', wall=MAX_WALL_SECONDS)
    blob, plan = select_primitive_encoder(
        source,
        allow_reorder=allow_reorder,
        profile=profile or DEFAULT_PROFILE,
        **limits,
        **options,
    )
    selected = plan['selected']
    return Result(
        'primitives',
        _name(select_primitive_encoder),
        '4evs',
        blob,
        selected['label'],
        None,
        selected['audit'],
        plan,
        limits,
    )


def _splats(position, epsilon, times, rotvec, ply, allow_reorder, profile, budget, options):
    from trajectory_codec.splats import ply as ply_reader
    from .splats import DEFAULT_PROFILE, MAX_WALL_SECONDS, select_splat_encoder

    if rotvec is None or ply is None:
        raise ValueError('A Gaussian scene needs rotvec= (rows, frames, 3) and ply= (its cloud)')
    cloud = ply_reader.read(ply) if isinstance(ply, (str, os.PathLike)) else ply
    managed = ('position', 'rotvec', 'ply', 'epsilon', 'times', 'allow_reorder', 'profile')
    managed += ('max_work_bytes', 'wall_seconds')
    options = _options(select_splat_encoder, options, managed, 'splats')
    limits = _limits(budget, 'splats', wall=MAX_WALL_SECONDS)
    position = _array(position, 'positions')
    blob, plan = select_splat_encoder(
        position,
        _array(rotvec, 'rotvec'),
        cloud,
        epsilon,
        times=None if times is None else _clock(times, position.shape[1]),
        allow_reorder=allow_reorder,
        profile=profile or DEFAULT_PROFILE,
        **limits,
        **options,
    )
    row = next(c for c in plan['candidates'] if c['label'] == plan['selected'])
    audit = row['audit']
    errors = {name: audit[name]['max_error'] for name in plan['epsilon'] if name in audit}
    return Result(
        'splats',
        _name(select_splat_encoder),
        'tgs',
        blob,
        plan['selected'],
        errors,
        audit,
        plan,
        limits,
    )


def compress(
    source,
    *,
    epsilon=None,
    scope=None,
    profile=None,
    budget=None,
    times=None,
    valid=None,
    triangles=None,
    track_ids=None,
    labels=None,
    rotvec=None,
    ply=None,
    decoders=None,
    allow_reorder=False,
    **options,
):
    """Select, encode and audit ``source``; return the accepted file as a :class:`Result`.

    ``source`` is the positions ``(tracks, frames, 3)`` as an array or a
    ``.npy`` path, or a ``.4ever`` scene (bytes or path). ``epsilon`` bounds the
    Euclidean error of every observed position; a Gaussian scene takes
    ``dict(position=..., rotvec=...)`` and a 4EVER scene none. ``scope``
    defaults to :func:`scope_of` of the inputs. ``profile`` is the scope's
    profile (``trajectory capabilities --scope SCOPE`` lists them); for a mesh
    a staged profile (default ``sparse``) or a native one (``balanced``,
    ``quick``, ``thorough``). ``budget`` (a ``trajectory_common.budget.Budget``)
    sets the workspace and the deadline (a point field's pilot takes none: its
    stream checks it before each batch); without it each selector keeps its
    own defaults. ``decoders`` maps author families to installed binaries.
    ``allow_reorder`` is the caller's permission to store rows in another
    order (4EVER and Gaussian scenes). Other options go to the selector by name.

    A field or mesh above its selector's limits is tiled; ``tiled=True`` or
    ``False`` decides it explicitly. Failure raises the selector's own error,
    with the plan so far attached as ``error.plan`` where the selector keeps one.
    """
    if scope is None:
        scope = scope_of(
            source,
            ply=ply,
            rotvec=rotvec,
            triangles=triangles,
            track_ids=track_ids,
            labels=labels,
            decoders=decoders,
            **{key: options.get(key) for key in _SEQUENCE_OPTIONS + _OBSERVED_OPTIONS},
        )
    if scope not in SCOPES:
        raise ValueError('scope must be one of: ' + ', '.join(SCOPES))
    epsilon = _epsilon(epsilon, scope)
    unused = dict(
        times=times,
        valid=valid,
        triangles=triangles,
        track_ids=track_ids,
        labels=labels,
        rotvec=rotvec,
        ply=ply,
        decoders=decoders,
    )
    takes = dict(
        trajectory=('times', 'valid'),
        mesh=('times', 'triangles', 'decoders'),
        primitives=(),
        splats=('times', 'rotvec', 'ply'),
    )
    takes['observed-field'] = ('times', 'valid', 'track_ids', 'labels', 'decoders')
    takes['mesh-sequence'] = ('times', 'triangles', 'decoders')
    extra = sorted(k for k, v in unused.items() if v is not None and k not in takes[scope])
    if extra:
        raise TypeError('The %s scope takes no %s' % (scope, ', '.join(extra)))
    if allow_reorder and scope not in ('primitives', 'splats'):
        raise ValueError('allow_reorder applies to 4EVER and Gaussian scenes only')
    options = dict(options)
    if scope == 'trajectory':
        return _trajectory(source, epsilon, times, valid, profile, budget, options)
    if scope == 'observed-field':
        return _observed(
            source, epsilon, times, valid, track_ids, labels, decoders, profile, budget, options
        )
    if scope == 'mesh':
        if triangles is None:
            raise ValueError('A mesh needs triangles=')
        return _mesh(source, epsilon, times, triangles, decoders, profile, budget, options)
    if scope == 'mesh-sequence':
        if triangles is None:
            raise ValueError('A mesh sequence needs triangles=')
        return _sequence(source, epsilon, times, triangles, decoders, profile, budget, options)
    if scope == 'primitives':
        return _primitives(source, allow_reorder, profile, budget, options)
    return _splats(source, epsilon, times, rotvec, ply, allow_reorder, profile, budget, options)
