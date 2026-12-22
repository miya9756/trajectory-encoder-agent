"""The one command line: ``trajectory <command> ...``.

It decides which workflow a request belongs to and hands the remaining
arguments to that workflow unchanged:

    trajectory capabilities ...   discover methods and profiles
    trajectory inspect PATH ...   describe a source field or a .mseq file
    trajectory select INPUT ...   pilot selection only (point fields)
    trajectory compress INPUT ... select, encode and audit
    trajectory decode ARCHIVE ... decode any archive this project wrote
    trajectory compact ARCHIVE .. lossless outer compaction of an archive
    trajectory frame FILE ...     one frame of a mesh sequence
    trajectory player ...         local viewer (serve, export)

``compress`` picks the scope from ``--scope`` or, without it, from the inputs:
a ``.4ever`` scene means primitives, ``--ply`` a Gaussian scene (splats),
``--block-frames``/``--codec`` a mesh
sequence, ``--triangles`` a mesh, identity or author-decoder options an
observed field, otherwise a streamed point field. ``decode`` and ``inspect``
pick the format from the file's magic.

Only the standard library is imported here; each workflow sets its own process
limits before loading numerical code.
"""

from __future__ import annotations

import sys

SCOPES = ('trajectory', 'mesh', 'mesh-sequence', 'observed-field', 'primitives', 'splats')
COMMANDS = (
    'capabilities',
    'inspect',
    'select',
    'compress',
    'decode',
    'compact',
    'frame',
    'player',
)
_SEQUENCE_FLAGS = ('--block-frames', '--codec')
_OBSERVED_FLAGS = (
    '--track-ids',
    '--organ-labels',
    '--decoder',
    '--candidate',
    '--objective',
    '--plas-python',
)
_MAGIC_BYTES = 16
# A 4EVER scene and its streamable archive (the ``primitives`` scope).
_FEVER_MAGIC = b'4EVER\0\0\0'
_STREAM_MAGIC = b'4EVS\0\0\0\0'
# A dynamic Gaussian scene as a .tgs file (the ``splats`` scope).
_SPLATS_MAGIC = b'TGSQ0001'


def _has(arguments, flags):
    return any(a == flag or a.startswith(flag + '=') for a in arguments for flag in flags)


def _take_scope(arguments):
    """Remove ``--scope VALUE`` and return ``(scope or None, remaining arguments)``."""
    rest, scope, index = [], None, 0
    while index < len(arguments):
        item = arguments[index]
        if item == '--scope' and index + 1 < len(arguments):
            scope = arguments[index + 1]
            index += 2
            continue
        if item.startswith('--scope='):
            scope = item.split('=', 1)[1]
        else:
            rest.append(item)
        index += 1
    if scope is not None and scope not in SCOPES:
        raise ValueError('--scope must be one of: ' + ', '.join(SCOPES))
    return scope, rest


def compress_scope(arguments):
    """The scope a ``compress`` request belongs to, and its arguments without ``--scope``."""
    scope, rest = _take_scope(arguments)
    if scope is None:
        if _magic(rest).startswith(_FEVER_MAGIC):
            scope = 'primitives'
        elif _has(rest, ('--ply',)):
            scope = 'splats'
        elif _has(rest, _SEQUENCE_FLAGS):
            scope = 'mesh-sequence'
        elif _has(rest, ('--triangles',)):
            scope = 'mesh'
        elif _has(rest, _OBSERVED_FLAGS):
            scope = 'observed-field'
        else:
            scope = 'trajectory'
    return scope, rest


def _magic(arguments):
    """Leading bytes of the first existing file named in the arguments, or ``b''``."""
    for item in arguments:
        if item.startswith('-'):
            continue
        try:
            with open(item, 'rb') as handle:
                return handle.read(_MAGIC_BYTES)
        except OSError:
            continue
    return b''


def route(argv):
    """Return ``(module, arguments)`` for a command line; no workflow is imported."""
    if not argv or argv[0] in ('-h', '--help'):
        return None, []
    command, rest = argv[0], list(argv[1:])
    if command not in COMMANDS:
        raise ValueError('Unknown command: ' + command)
    if command in ('capabilities', 'select'):
        return 'trajectory_agent.cli', [command] + rest
    if command == 'player':
        return 'trajectory_agent.player', rest
    if command in ('compact',):
        return 'trajectory_agent.archive_cli', [command] + rest
    if command == 'frame':
        return 'trajectory_agent.mesh_sequence', [command] + rest
    if command == 'compress':
        scope, rest = compress_scope(rest)
        module = {
            'trajectory': 'trajectory_agent.cli',
            'mesh': 'trajectory_agent.mesh',
            'mesh-sequence': 'trajectory_agent.mesh_sequence',
            'observed-field': 'trajectory_agent.observed_cli',
            'primitives': 'trajectory_agent.primitives_cli',
            'splats': 'trajectory_agent.splats_cli',
        }[scope]
        return module, [command] + rest
    magic = _magic(rest)
    if magic.startswith((_FEVER_MAGIC, _STREAM_MAGIC)):
        return 'trajectory_agent.primitives_cli', [command] + rest
    if magic.startswith(_SPLATS_MAGIC):
        return 'trajectory_agent.splats_cli', [command] + rest
    if magic.startswith(b'MSEQ0001'):
        return 'trajectory_agent.mesh_sequence', [command] + rest
    if command == 'inspect':
        return 'trajectory_agent.cli', [command] + rest
    if magic.startswith(b'TRCSTREAM1\n'):
        return 'trajectory_codec.cli', [command] + rest
    return 'trajectory_agent.archive_cli', [command] + rest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        module, arguments = route(argv)
    except ValueError as error:
        print('trajectory: ' + str(error), file=sys.stderr)
        return 2
    if module is None:
        print(__doc__.split('Only the standard library')[0].rstrip())
        return 0
    import importlib

    return importlib.import_module(module).main(arguments)


if __name__ == '__main__':
    raise SystemExit(main())
