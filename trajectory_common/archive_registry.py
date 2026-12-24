"""Static decoder ownership and scope, without loading numerical modules.

Archive metadata selects a known format, never a Python module or executable.
Callers retain their own framing, workspace and deadline admission boundaries;
the registry only resolves an explicit product-owned decoder. Native packet
methods remain the responsibility of ``trajectory_codec.api``'s whitelist.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

OBSERVED_AUTHOR_FAMILIES = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
AUTHOR_FAMILIES = OBSERVED_AUTHOR_FAMILIES + ('hevc',)
REFERENCE_MODULES = MappingProxyType(
    {
        family: 'trajectory_codec.'
        + ('video' if family == 'hevc' else 'author')
        + '.reference_'
        + family
        for family in AUTHOR_FAMILIES
    }
)
MAX_DECODER_BINARY_BYTES = MappingProxyType(
    {family: (128 << 20 if family == 'hevc' else 64 << 20) for family in AUTHOR_FAMILIES}
)
DECODER_SCOPES = ('archive', 'mdz-portfolio', 'mesh-sequence-block')
MESH_TOPOLOGY_INNER_KINDS = (
    'fixed-topology-mesh',
    'fixed-topology-mesh-graph',
    'grouped-temporal-mesh',
    'mdz-mesh-reference',
    'mdz-ordered-mesh-reference',
    'mdz-shared-model-reference',
    'mdz-ordered-shared-model-reference',
    'hrtc-mesh-reference',
    'pfpl-mesh-reference',
    'sperr-mesh-reference',
    'sperr-shared-model-reference',
    'mixpiece-mesh-reference',
    'hevc-mesh-v1',
    'hevc-native-mesh-v1',
)


@dataclass(frozen=True)
class DecoderRoute:
    kind: str | None
    module: str
    entrypoint: str
    family: str | None
    record_scope: str
    sequence_block: bool = False
    mdz_portfolio: bool = False
    # A container of archives (a tiled field or mesh): its decoder takes the
    # author binaries, a workspace and tile workspace, and a whole deadline.
    container: bool = False


_NATIVE_PACKET = DecoderRoute(None, 'trajectory_codec.api', 'decode', None, 'points')
_ROUTES = (
    DecoderRoute(
        'fixed-topology-mesh',
        'trajectory_codec.mesh.mesh_archive',
        'unpack_mesh',
        None,
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'fixed-topology-mesh-graph',
        'trajectory_codec.mesh.mesh_archive',
        'unpack_mesh',
        None,
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'observed-native', 'trajectory_codec.observed_archive', 'decode_archive', None, 'observed'
    ),
    # An exact base with sparse corrections; a mesh record when it carries triangles.
    DecoderRoute(
        'base-sparse-v1', 'trajectory_codec.sparse_archive', 'decode_archive', None, 'observed'
    ),
    DecoderRoute(
        'grouped-temporal-field',
        'trajectory_codec.native.shared_temporal',
        'decode',
        None,
        'points',
    ),
    DecoderRoute(
        'grouped-temporal-mesh',
        'trajectory_codec.native.shared_temporal',
        'decode_mesh',
        None,
        'mesh',
    ),
    DecoderRoute(
        'mdz-mesh-reference',
        REFERENCE_MODULES['mdz'],
        'decode_archive',
        'mdz',
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'mdz-ordered-mesh-reference',
        'trajectory_codec.author.reference_mdz_ordered',
        'decode_archive',
        'mdz',
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'mdz-shared-model-reference',
        'trajectory_codec.author.reference_mdz_models',
        'decode_archive',
        'mdz',
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'mdz-ordered-shared-model-reference',
        'trajectory_codec.author.reference_mdz_ordered_models',
        'decode_archive',
        'mdz',
        'mesh',
        sequence_block=True,
        mdz_portfolio=True,
    ),
    DecoderRoute(
        'mesh-topology-dtype-envelope-v1',
        'trajectory_codec.mesh.mesh_topology_envelope',
        'decode_archive',
        None,
        'mesh',
    ),
    DecoderRoute(
        'hrtc-mesh-reference', REFERENCE_MODULES['hrtc'], 'decode_archive', 'hrtc', 'mesh'
    ),
    DecoderRoute(
        'pfpl-mesh-reference',
        REFERENCE_MODULES['pfpl'],
        'decode_archive',
        'pfpl',
        'mesh',
        sequence_block=True,
    ),
    DecoderRoute(
        'sperr-mesh-reference', REFERENCE_MODULES['sperr'], 'decode_archive', 'sperr', 'mesh'
    ),
    DecoderRoute(
        'sperr-shared-model-reference',
        'trajectory_codec.author.reference_sperr_models',
        'decode_archive',
        'sperr',
        'mesh',
    ),
    DecoderRoute(
        'mixpiece-mesh-reference',
        REFERENCE_MODULES['mixpiece'],
        'decode_archive',
        'mixpiece',
        'mesh',
    ),
    DecoderRoute(
        'observed-author-reference',
        'trajectory_codec.author.reference_observed',
        'decode_archive',
        None,
        'observed',
    ),
    DecoderRoute(
        'observed-mdz-spatial-reference-v2',
        'trajectory_codec.author.reference_observed_mdz',
        'decode_archive',
        'mdz',
        'observed',
    ),
    DecoderRoute(
        'hevc-observed-field-v1', REFERENCE_MODULES['hevc'], 'decode_archive', 'hevc', 'observed'
    ),
    DecoderRoute('hevc-mesh-v1', REFERENCE_MODULES['hevc'], 'decode_archive', 'hevc', 'mesh'),
    DecoderRoute(
        'hevc-native-observed-field-v1',
        'trajectory_codec.video.reference_hevc_native',
        'decode_archive',
        'hevc',
        'observed',
    ),
    DecoderRoute(
        'hevc-native-mesh-v1',
        'trajectory_codec.video.reference_hevc_native',
        'decode_archive',
        'hevc',
        'mesh',
    ),
    # Containers of the tile archives of one large field or mesh. Each tile
    # reaches its own decoder through this registry again.
    DecoderRoute(
        'tiled-observed-field-v1',
        'trajectory_agent.tiled_field',
        'decode_tiled_field',
        None,
        'observed',
        container=True,
    ),
    DecoderRoute(
        'tiled-mesh-v1',
        'trajectory_agent.tiled_mesh',
        'decode_tiled_mesh',
        None,
        'mesh',
        container=True,
    ),
    # A .4evs file is not a container archive: ``trajectory decode`` recognises
    # its magic and names this kind, so the file still never names a module.
    DecoderRoute(
        'primitive-stream-4evs-v1',
        'trajectory_codec.primitives.stream_archive',
        'decode_archive',
        None,
        'primitives',
    ),
    # A .tgs file is named in the same way: by its magic, never by a module.
    DecoderRoute(
        'gaussian-sequence-tgs-v1',
        'trajectory_codec.splats.archive',
        'decode_archive',
        None,
        'splats',
    ),
)
ARCHIVE_DECODERS = MappingProxyType({route.kind: route for route in _ROUTES})
AUTHOR_DECODER_KINDS = MappingProxyType(
    {route.kind: (route.module, route.family) for route in _ROUTES if route.family is not None}
)


def decoder_routes():
    """Return immutable descriptions, without probing dependencies or imports."""
    return (_NATIVE_PACKET,) + _ROUTES


def decoder_route(metadata, *, scope='archive'):
    """Resolve one accepted format within the caller's explicit input scope.

    This does not validate payloads or certify source distortion. The complete
    decoder owns format validation; its caller supplies trusted dependencies
    and already-budgeted workspace. Sequence/portfolio scopes intentionally
    retain their existing narrower accepted kinds.
    """
    if scope not in DECODER_SCOPES:
        raise ValueError('Unknown decoder scope')
    if not isinstance(metadata, dict):
        raise ValueError('Archive metadata must be an object')
    kind = metadata.get('kind')
    if kind is None:
        if scope != 'archive' or not isinstance(metadata.get('method'), str):
            raise ValueError('Native packet metadata must name its method and archive scope')
        return _NATIVE_PACKET
    if not isinstance(kind, str) or kind not in ARCHIVE_DECODERS:
        raise ValueError('Unsupported archive decoder kind')
    route = ARCHIVE_DECODERS[kind]
    if kind == 'observed-author-reference':
        family = metadata.get('method')
        if family not in OBSERVED_AUTHOR_FAMILIES:
            raise ValueError('Unsupported observed author method')
        route = replace(route, family=family)
    if kind == 'mesh-topology-dtype-envelope-v1':
        # A fixed mesh-kind whitelist owns dependency resolution. Never import
        # a module, executable or arbitrary nested route named by a packet.
        inner_kind = metadata.get('inner_kind')
        if inner_kind not in MESH_TOPOLOGY_INNER_KINDS:
            raise ValueError('Unsupported mesh topology transport inner kind')
        inner = ARCHIVE_DECODERS[inner_kind]
        route = replace(
            route, family=inner.family, mdz_portfolio=inner.mdz_portfolio, sequence_block=False
        )
    if (
        scope == 'mdz-portfolio'
        and not route.mdz_portfolio
        or scope == 'mesh-sequence-block'
        and not route.sequence_block
    ):
        raise ValueError('Unsupported ' + scope + ' decoder kind: ' + kind)
    return route
