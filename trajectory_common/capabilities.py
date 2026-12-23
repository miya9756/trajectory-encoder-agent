"""Static, versioned capability discovery without numerical imports.

This is an index of existing interfaces, not executable codec registration.
Compatibility means that the declared input contract can represent a request;
backend validation, installed dependencies, work limits and fresh audits still
control whether an actual encode succeeds. Detailed descriptions are loaded
only when requested. Profiles describe current aliases; they do not add methods
to the generic or mesh selectors.
"""

from __future__ import annotations

from copy import deepcopy

from .contracts import (
    POINTS_CONTRACT,
    MESH_CONTRACT,
    PRIMITIVES_BOUNDED_CONTRACT,
    PRIMITIVES_CONTRACT,
    SPLATS_CONTRACT,
)
from .archive_registry import REFERENCE_MODULES

CATALOGUE_VERSION = 20
SCOPES = (
    'trajectory',
    'mesh',
    'reference',
    'pilot',
    'mesh-sequence',
    'observed-field',
    'mesh-staged',
    'primitives',
    'splats',
)
MATURITIES = ('production', 'experimental', 'reference-only', 'historical')
VISIBILITY = ('complete', 'gaps')
TOPOLOGY = ('none', 'fixed-triangles', 'changing')

# Keep parity with the public native API, checked without running an encoder.
PUBLIC_TRAJECTORY_METHODS = (
    'raw',
    'raw-zstd',
    'raw-shuffle-zstd',
    'quantized',
    'delta',
    'delta2',
    'field-predict',
    'rdp-linear',
    'greedy-linear',
    'greedy-mixed',
    'split-cubic',
    'dp-linear',
    'dp-mixed',
    'dp-count',
    'dct',
    'pca',
    'zfp',
    'zfp-delta',
    'delta2-shuffle',
    'adaptive-delta',
    'auto-predict',
    'zfp-auto',
    'zfp-delta-auto',
    'spatial-anchors',
    'spatial-basis',
    'affine-field',
    'control-field',
    'grouped-sparse',
    'rigid-groups',
    'auto-spatiotemporal',
    'auto-grouped',
)
LIBRARY_ONLY_METHODS = ('dp-mixed-lp', 'spatial-anchors-blend')

_GENERIC_OPTIONS = {
    'threads': {'type': 'integer', 'default': 1, 'minimum': 1, 'maximum': 8},
    'max_work_bytes': {'type': 'integer', 'default': 256 << 20, 'minimum': 1 << 20},
    'verify': {'type': 'boolean', 'default': True},
    'drop_fraction': {
        'type': 'number',
        'default': 0.0,
        'minimum': 0.0,
        'maximum': 0.25,
        'requires': 'Explicit permission for whole-track removal; audit retained samples separately',
    },
}
_TEMPORAL_OPTIONS = {
    'max_span': {'type': 'integer', 'default': 64, 'minimum': 1},
    'chunk_tracks': {'type': 'integer', 'default': 4096, 'minimum': 1, 'maximum': 4096},
    'quantization_ratio': {
        'type': 'number',
        'default': 1.0,
        'exclusive_minimum': 0.0,
        'maximum': 1.0,
        'note': 'Native API default; direct temporal backend default is 0.5',
    },
    'max_candidate_evaluations': {'type': 'integer', 'default': 20_000_000, 'minimum': 1},
    'max_sample_evaluations': {'type': 'integer', 'default': 1_000_000_000, 'minimum': 1},
    'max_run_samples': {'type': 'integer', 'default': 4096, 'minimum': 1},
    'storage_layout': {
        'type': 'enum',
        'default': 'absolute',
        'values': [
            'absolute',
            'auto',
            'absolute-shuffle',
            'delta',
            'delta-shuffle',
            'auto-bitplanes',
            'zigzag-bitplanes',
            'delta-zigzag-bitplanes',
        ],
        'experimental_values': ['auto-bitplanes', 'zigzag-bitplanes', 'delta-zigzag-bitplanes'],
    },
}
_MESH_LIMITS = {
    'max_tracks': 8192,
    'max_frames': 4096,
    'max_position_samples': 1_048_576,
    'max_faces': 16384,
    'default_max_work_bytes': 256 << 20,
    'workspace_preflight_required': True,
    'process_limits_required': True,
}
_GENERIC_LIMITS = {
    'default_max_work_bytes': 256 << 20,
    'workspace_preflight_required': True,
    'process_limits_required': True,
    'streaming_cli': {
        'max_frames': 4096,
        'default_batch_tracks': 128,
        'default_memory_mib': 2048,
        'default_cpu_seconds': 600,
        'default_wall_seconds': 600,
        'default_threads': 1,
    },
    'selector': {
        'max_pilot_tracks': 512,
        'max_tile_tracks': 256,
        'max_pilot_samples': 262144,
        'default_max_pilot_samples': 65536,
        'max_candidates': 12,
        'candidate_count_scope': 'outer profiles; backend/model/layout subtrials are separate',
        'search_cache_default_bytes': 'min(8 MiB, max_work_bytes/8)',
        'search_default_max_nodes': 256,
        'search_max_leaf_trials': None,
        'search_leaf_scope': 'executed codec API leaves; cache hits excluded; backend subtrials excluded',
    },
    'note': 'No universal per-library-call shape bound; workspace and backend limits remain authoritative',
}


def _native_info(method):
    if method in PUBLIC_TRAJECTORY_METHODS[:7]:
        return 'predictive', 'trajectory_codec.native.baselines', {}
    if method in PUBLIC_TRAJECTORY_METHODS[7:14]:
        return (
            'temporal-polynomial',
            'trajectory_codec.native.temporal',
            deepcopy(_TEMPORAL_OPTIONS),
        )
    if method in ('dct', 'pca', 'zfp', 'zfp-delta'):
        opts = {'max_prefix_trials': {'default': 256}} if method == 'dct' else {}
        if method == 'pca':
            opts = {'block_size': {'default': 256}, 'ranks': {'default': [0, 1, 2, 4, 8]}}
        return 'transform', 'trajectory_codec.native.transforms', opts
    if method in ('delta2-shuffle', 'adaptive-delta', 'auto-predict'):
        return 'predictive', 'trajectory_codec.native.predictive_extra', {}
    if method in ('zfp-auto', 'zfp-delta-auto'):
        return 'transform', 'trajectory_codec.native.zfp_tuned', {}
    if method in ('spatial-anchors', 'spatial-anchors-blend'):
        return (
            'shared-motion',
            'trajectory_codec.native.spatial_anchors',
            {
                'block_size': {'default': 128, 'maximum': 256},
                'anchor_counts': {'default': [1, 2, 4]},
                'selectors': {'default': ['motion', 'spatial']},
                'blend': {'default': None},
                'seed_quantization_ratio': {'default': 1.0},
                'include_seed_only': {'default': True},
                'residual_methods': {'default': ['delta', 'greedy-mixed']},
            },
        )
    if method == 'spatial-basis':
        return (
            'shared-motion',
            'trajectory_codec.native.spatial_basis',
            {
                'block_size': {'default': 128, 'maximum': 256},
                'ranks': {'default': [1, 2, 4]},
                'weight_modes': {'default': ['int16']},
                'model_error_factors': {'default': [0.5]},
                'basis_method': {'default': 'greedy-mixed'},
                'residual_methods': {'default': ['delta', 'greedy-mixed']},
                'seed_quantization_ratio': {'default': 1.0},
            },
        )
    if method == 'affine-field':
        return (
            'shared-motion',
            'trajectory_codec.native.affine_field',
            {
                'block_size': {'default': 128, 'maximum': 256},
                'degrees': {'default': [0, 1]},
                'model_factor': {'default': 0.5},
                'seed_quantization_ratio': {'default': 1.0},
                'residual_methods': {'default': ['delta', 'greedy-mixed']},
            },
        )
    if method == 'control-field':
        return (
            'shared-motion',
            'trajectory_codec.native.control_field',
            {
                'block_size': {'default': 128, 'maximum': 256},
                'model_factor': {'default': 0.5},
                'seed_quantization_ratio': {'default': 1.0},
                'residual_methods': {'default': ['delta', 'greedy-mixed']},
            },
        )
    if method == 'grouped-sparse':
        return (
            'ordered-temporal',
            'trajectory_codec.native.grouped_sparse',
            {
                'temporal_method': {
                    'default': 'greedy-mixed',
                    'values': ['greedy-mixed', 'dp-mixed', 'greedy-linear'],
                },
                'ordering_mode': {'default': 'motion', 'values': ['morton', 'motion', 'plas']},
                'plas_passes': {'default': 4, 'maximum': 16},
                'storage_layout': {
                    'default': 'absolute',
                    'values': [
                        'absolute',
                        'auto',
                        'absolute-shuffle',
                        'delta',
                        'delta-shuffle',
                        'spatial-delta',
                        'spatial-delta-shuffle',
                        'auto-bitplanes',
                        'zigzag-bitplanes',
                        'delta-zigzag-bitplanes',
                    ],
                    'experimental_values': [
                        'auto-bitplanes',
                        'zigzag-bitplanes',
                        'delta-zigzag-bitplanes',
                    ],
                },
            },
        )
    if method == 'rigid-groups':
        return (
            'shared-motion',
            'trajectory_codec.native.rigid_groups',
            {
                'block_size': {'default': 128, 'maximum': 256},
                'group_counts': {'default': [1, 2, 4]},
                'modes': {'default': ['translation', 'rigid']},
                'ordering': {'default': 'motion'},
                'model_storage': {'default': 'auto'},
                'model_factor': {'default': 0.1},
                'seed_quantization_ratio': {'default': 1.0},
                'residual_methods': {'default': ['delta', 'grouped-sparse']},
            },
        )
    if method in ('auto-spatiotemporal', 'auto-grouped'):
        return (
            'portfolio',
            'trajectory_codec.api',
            (
                {'max_trials': {'type': 'integer', 'default': 6, 'minimum': 1, 'maximum': 6}}
                if method == 'auto-grouped'
                else {
                    'candidates': {
                        'default': [
                            'delta',
                            'field-predict',
                            'greedy-mixed',
                            'spatial-anchors',
                            'affine-field',
                            'spatial-basis',
                        ]
                    },
                    'candidate_options': {
                        'note': 'Options keyed by each selected child method; bounded by backend'
                    },
                }
            ),
        )
    if method == 'dp-mixed-lp':
        return (
            'temporal-polynomial',
            'trajectory_codec.native.temporal_lp',
            {
                'lp_strategy': {
                    'default': 'scan',
                    'values': ['scan', 'incumbent'],
                    'note': 'Incumbent prioritizes positive one-edge storage opportunities; it may miss cooperating arcs',
                },
                'lp_candidate_budget': {'default': 256, 'minimum': 0, 'maximum': 2000},
                'lp_solver_call_budget': {'default': 768, 'minimum': 0, 'maximum': 6000},
                'lp_time_limit': {'default': 0.1, 'exclusive_minimum': 0.0, 'maximum': 1.0},
                'lp_wall_time': {'default': 10.0, 'exclusive_minimum': 0.0, 'maximum': 30.0},
            },
        )
    raise ValueError('Unknown native capability: ' + method)


def _native_card(method):
    family, backend, options = _native_info(method)
    experimental = method in LIBRARY_ONLY_METHODS or method == 'control-field'
    optional = ['zfpy'] if method.startswith('zfp') else []
    card = dict(
        id='trajectory/' + method,
        name=method,
        kind='encoder',
        family=family,
        scope='trajectory',
        maturity='experimental' if experimental else 'production',
        execution_scope='bounded-packet; streaming workflow batches original tracks',
        contract_id=POINTS_CONTRACT,
        supports=dict(
            dimensions=[2, 3],
            dtypes=['float32', 'float64'],
            visibility=['complete', 'gaps'],
            topology=['none'],
        ),
        selectable_in=['trajectory-explicit'] if method in PUBLIC_TRAJECTORY_METHODS else [],
        input_notes=[
            'Shared finite strictly increasing float64 clock; source float32/64 positions',
            'Coordinate packet preserves visibility and original row order; it does not store faces',
        ],
        limits=deepcopy(_GENERIC_LIMITS),
        dependencies=dict(
            python=['numpy', 'numba', 'zstandard', 'threadpoolctl'],
            optional=optional,
            availability='not-probed',
        ),
        decoder=dict(
            entrypoint='trajectory_codec.api:decode', external=False, source_required=False
        ),
        entrypoint='trajectory_codec.api:encode',
        backend=backend,
        method=method,
        objective='source-sample maximum-error constraint; backend search objectives may use payload proxies',
        options=dict(
            common=deepcopy(_GENERIC_OPTIONS),
            method=options,
            authority=backend + ':encode',
            note='Descriptive metadata, not an option validator',
        ),
        docs=['README.agent.md#point-fields', 'paper/trajectory-encoder-agent.pdf'],
    )
    if method in LIBRARY_ONLY_METHODS:
        card['execution_scope'] = (
            'library-only bounded packet; excluded from generic selector and CLI method choices'
        )
        card['options']['common']['drop_fraction'] = {
            'default': 0.0,
            'maximum': 0.0,
            'note': 'Coverage wrapper accepts public METHODS only',
        }
    if method in (
        'dct',
        'pca',
        'zfp',
        'zfp-delta',
        'zfp-auto',
        'zfp-delta-auto',
        'spatial-basis',
        'dp-mixed-lp',
    ):
        card['dependencies']['python'].append('scipy')
    if method in ('auto-predict', 'zfp-auto', 'zfp-delta-auto'):
        card['objective'] = (
            'bounded Zstd3 component-packet proxy, excluding common clock/visibility bytes; final audit remains required'
        )
    if method in ('auto-spatiotemporal', 'auto-grouped'):
        card['objective'] = (
            'smallest passing complete packet among the configured finite child candidates'
        )
    if method.startswith('raw'):
        card['error_mode'] = 'lossless observed source coordinates'
    if method in PUBLIC_TRAJECTORY_METHODS[7:14]:
        card['limits']['backend'] = {
            'default_max_run_samples': 4096,
            'default_max_candidate_evaluations': 20_000_000,
            'default_max_sample_evaluations': 1_000_000_000,
        }
        card['objective'] = (
            'minimum segment count, then additive bytes in the finite fitted catalogue'
            if method == 'dp-count'
            else 'minimum additive pre-entropy bytes in the finite fitted catalogue'
            if method.startswith('dp-')
            else 'heuristic polynomial fitting under the sample-error constraint'
        )
    if method == 'dp-mixed-lp':
        card['limits']['backend'] = {
            'max_tracks': 8,
            'max_frames': 64,
            'max_dimensions': 3,
            'threads': 1,
        }
        card['options']['common']['threads']['maximum'] = 1
        card['options']['method'] = dict(
            deepcopy({k: v for k, v in _TEMPORAL_OPTIONS.items() if k != 'storage_layout'}),
            **card['options']['method'],
        )
        card['objective'] = (
            'finite byte-DP catalogue with audited coordinate-minimax LP proposals; research pilot'
        )
    if method == 'spatial-anchors-blend':
        card['options']['method']['blend'] = {
            'default': True,
            'note': 'This backend alias always evaluates blended anchors',
        }
    if method == 'auto-grouped':
        card['search'] = dict(
            kind='composite',
            default_children=[
                dict(id='trajectory/auto-spatiotemporal', options={}),
                dict(id='trajectory/greedy-mixed', options={'storage_layout': 'auto-bitplanes'}),
                dict(
                    id='trajectory/grouped-sparse',
                    options={'storage_layout': 'auto-bitplanes', 'ordering_mode': 'motion'},
                ),
                dict(
                    id='trajectory/grouped-sparse',
                    options={'storage_layout': 'auto-bitplanes', 'ordering_mode': 'plas'},
                ),
                dict(id='trajectory/rigid-groups', options={'ordering': 'motion'}),
                dict(id='trajectory/rigid-groups', options={'ordering': 'plas'}),
            ],
        )
    elif method == 'auto-spatiotemporal':
        card['search'] = dict(
            kind='composite',
            default_children=[
                dict(
                    id='trajectory/' + name,
                    options={'anchor_counts': [1], 'selectors': ['motion'], 'blend': False}
                    if name == 'spatial-anchors'
                    else {},
                )
                for name in options['candidates']['default']
            ],
        )
    else:
        card['search'] = dict(
            kind='backend',
            note='May contain bounded layout/model/kernel trials; not a guaranteed single numerical attempt',
        )
    return card


from . import catalogue


def _plain(rows):
    """Catalogue rows as the public label/method/options triples."""
    return [dict(label=r['label'], method=r['method'], options=r['options']) for r in rows]


_MESH_POLICIES = _plain(catalogue.candidates('mesh'))

_CARDS = {
    card['id']: card for card in map(_native_card, PUBLIC_TRAJECTORY_METHODS + LIBRARY_ONLY_METHODS)
}
for policy in _MESH_POLICIES:
    method = policy['method']
    card = dict(
        id='mesh/' + policy['label'],
        name=policy['label'],
        kind='encoder-preset',
        family='mesh-graph' if method == 'mesh-graph' else _CARDS['trajectory/' + method]['family'],
        scope='mesh',
        maturity='experimental' if method == 'control-field' else 'production',
        execution_scope='complete bounded mesh; native point presets use streamed track packets inside the wrapper',
        contract_id=MESH_CONTRACT,
        supports=dict(
            dimensions=[3],
            dtypes=['float32', 'float64'],
            visibility=['complete'],
            topology=['fixed-triangles'],
        ),
        selectable_in=['mesh-explicit'],
        entrypoint='trajectory_agent.mesh:encode_candidate',
        method=method,
        preset_options=deepcopy(policy['options']),
        limits=deepcopy(_MESH_LIMITS),
        dependencies=(
            deepcopy(_CARDS['trajectory/' + method]['dependencies'])
            if method != 'mesh-graph'
            else dict(python=['numpy', 'zstandard'], optional=[], availability='not-probed')
        ),
        decoder=dict(
            entrypoint='trajectory_codec.mesh.mesh_archive:unpack_mesh',
            external=False,
            source_required=False,
        ),
        objective='smallest complete source-audited mesh archive among configured policies',
        options=dict(
            common={
                'batch_tracks': {'default': 128, 'maximum': 256},
                'max_work_bytes': {'default': 256 << 20},
            },
            method=deepcopy(_CARDS['trajectory/' + method]['options']['method'])
            if method != 'mesh-graph'
            else {'temporal_orders': {'default': [1, 2]}},
        ),
        docs=['README.agent.md#usage', 'paper/trajectory-encoder-agent.pdf'],
    )
    _CARDS[card['id']] = card

_REFERENCE_DATA = {
    'mdz': ('db2eca3ea8ae526ee1328649a1caf1a691b45873', ['adp-batch10', 'adp-full']),
    'hrtc': ('2281eb34dca09f067ea77b1906cfac15d7b8955c', ['qp10', 'qp25', 'qp50', 'qp75']),
    'pfpl': ('36f5aaef42744ed78b4d1525b03a7fb2168b363c', ['abs-serial']),
    'sperr': ('9a16ab0ea3af8f4d534634a51d51d65acb9fcb37', ['planes-nt', 'planes-tn']),
    'mixpiece': ('f4e875c346d5986660a05d54a9d167a1cdfe023e', ['flat-nt', 'per-track']),
}
for name, (commit, variants) in _REFERENCE_DATA.items():
    module = REFERENCE_MODULES[name]
    card = dict(
        id='reference/' + name,
        name=name,
        kind='encoder-reference',
        family='author-' + name,
        scope='reference',
        maturity='reference-only',
        execution_scope='complete bounded float32 XYZ mesh',
        contract_id=MESH_CONTRACT,
        supports=dict(
            dimensions=[3],
            dtypes=['float32'],
            visibility=['complete'],
            topology=['fixed-triangles'],
        ),
        selectable_in=[],
        entrypoint=module + ':encode_candidate',
        limits=deepcopy(_MESH_LIMITS),
        dependencies=dict(
            python=['numpy', 'zstandard'],
            external=['pinned author executable'],
            availability='not-probed',
        ),
        decoder=dict(
            entrypoint=module + ':decode_archive',
            external=True,
            source_required=False,
            identity='exact decoder binary SHA256; additional dependencies where recorded',
        ),
        author_commit=commit,
        profiles=list(variants),
        options=dict(
            required=['binary', 'profile'],
            common=['author_commit', 'max_work_bytes', 'wall_seconds'],
        ),
        objective='complete archive bytes after fresh original-float32 Euclidean audit',
        input_notes=[
            'All original times and static faces are counted losslessly',
            'Scalar native tolerance is at most epsilon/sqrt(3); the final vector audit is authoritative',
            'Preflight compatibility is not a guarantee that an author runtime accepts every degenerate shape',
        ],
        docs=[
            'docs/evidence.md'
            if name in ('pfpl', 'sperr', 'mixpiece')
            else 'paper/trajectory-encoder-agent.pdf'
        ],
    )
    if name == 'mixpiece':
        card['dependencies']['external'] = [
            'pinned launcher, author/transport JARs, Java runtime and JNI shared library'
        ]
        card['dependencies']['measured_platform'] = (
            'Linux x86-64, Java 11; rebuilds require a new decoder identity'
        )
        card['input_notes'].append(
            'Flat profile uses integer sample indices across flattened track-major values; physical clock remains exact'
        )
        card['limits']['max_configurable_work_bytes'] = 256 << 20
    if name == 'mdz':
        card['options']['common'].append('normal_diagnostics')
        card['options']['normal_diagnostics'] = dict(
            default=True,
            type='bool',
            note='Optional normal diagnostics on the complete decoded mesh; original-source position acceptance is always mandatory',
        )
    _CARDS[card['id']] = card

_INTEGER_BASES = (
    ['basis16', 'basis32', 'basis64']
    + ['rig16', 'rig32', 'rig64', 'rig128']
    + ['rig16-basis64', 'rig32-basis64', 'rig64-basis64', 'rig128-basis64']
)
for suffix, variants, role in (
    (
        'mdz-models',
        ['translation', 'affine', 'lattice', 'lowrank4'] + _INTEGER_BASES,
        'first-party predictors with authored MDZ residual coding',
    ),
    ('mdz-ordered', ['morton', 'motion'], 'first-party ordering around authored MDZ'),
    (
        'mdz-ordered-models',
        ['morton-lattice'] + ['morton-' + name for name in _INTEGER_BASES],
        'first-party ordered predictor around authored MDZ',
    ),
    (
        'mdz-portfolio',
        [],
        'finite comparison of direct MDZ, optional hybrids and an audited native witness',
    ),
):
    card = deepcopy(_CARDS['reference/mdz'])
    module = 'trajectory_codec.author.reference_' + suffix.replace('-', '_')
    if suffix == 'mdz-portfolio':
        module = 'trajectory_codec.author.reference_mdz_pipeline'
    card.update(
        id='reference/' + suffix,
        name=suffix,
        kind='experimental-composition',
        maturity='experimental',
        family='mdz-composition',
        entrypoint=module + ':encode_candidate',
        profiles=variants,
        objective=role,
        decoder=dict(
            entrypoint=module + ':decode_archive',
            external=True,
            source_required=False,
            identity='pinned MDZ decoder; stored native witness uses its native decoder',
        ),
        docs=['README.agent.md#usage', 'docs/demos/cloth/mdz-hybrids/attribution.md'],
    )
    card['limits']['max_configurable_work_bytes'] = 256 << 20
    card['options'] = (
        dict(
            required=['binary'],
            optional=[
                'model_profile',
                'ordering_profile',
                'combined_profile',
                'basis_profile',
                'rig_profile',
                'native_witness',
                'model_storage',
                'topology_storage',
                'max_work_bytes',
                'wall_seconds',
                'normal_diagnostics',
                'reuse_work',
                'prune_dominated',
            ],
        )
        if suffix == 'mdz-portfolio'
        else dict(
            required=['binary', 'profile'],
            optional=[
                'author_commit',
                'max_work_bytes',
                'wall_seconds',
                'normal_diagnostics',
                'topology_storage',
            ]
            + (['model_storage'] if suffix in ('mdz-models', 'mdz-ordered-models') else []),
        )
    )
    if suffix in ('mdz-models', 'mdz-ordered-models', 'mdz-portfolio'):
        card['options']['model_storage'] = dict(
            default='auto-bitplanes' if suffix == 'mdz-portfolio' else 'legacy',
            values=['legacy', 'auto-bitplanes'],
            note='Lossless shared-model packing; all decoded predictor coefficients are unchanged',
        )
    card['options']['topology_storage'] = dict(
        default='legacy',
        values=['legacy', 'compact'],
        note='compact keeps the triangle list exact, in its row and corner order, in the smallest of three packets (mesh/topology_packet.py); legacy reproduces the bytes of earlier archives',
    )
    card['options']['normal_diagnostics'] = dict(
        default=True,
        type='bool',
        note='Normals describe the final decoded source geometry; every candidate still receives fresh complete source-position acceptance',
    )
    card['validation'] = dict(
        position_acceptance='mandatory fresh complete decode and original-source audit',
        intermediate_payloads='Private unverified composition parts cannot be selected as accepted archives',
        normal_diagnostics='When enabled, once on the complete public result; the portfolio defers these diagnostics until selecting its winner',
    )
    if suffix == 'mdz-portfolio':
        card['options']['normal_diagnostics']['note'] = (
            'Normals describe the final decoded source geometry; every potential winner receives fresh complete source-position acceptance'
        )
        card['options']['prune_dominated'] = dict(
            default=True,
            type='bool',
            note='Exact incumbent byte bounds stop unverified branches that cannot beat an already audited winner; ties retain the earlier candidate. No sampled quality prediction or profile removal.',
        )
        card['validation']['dominated_payloads'] = (
            'Unverified and ineligible to win; ledger records mandatory byte lower bound and accepted incumbent, not passing distortion or partial winning bytes'
        )
        card['options']['reuse_work'] = dict(
            default=True,
            type='bool',
            maximum_cache_bytes=32 << 20,
            note='Bounded request-local exact ordering/input/topology reuse, charged against max_work_bytes; no cross-request cache or reordered-model approximation',
        )
    _CARDS[card['id']] = card


_CARDS['pilot/temporal-refinement'] = dict(
    id='pilot/temporal-refinement',
    name='bounded temporal packet refinement',
    kind='encoder-pilot',
    family='temporal-polynomial',
    scope='pilot',
    maturity='experimental',
    execution_scope='explicit small-window library recipe; excluded from streaming defaults',
    contract_id=POINTS_CONTRACT,
    supports=dict(
        dimensions=[2, 3],
        dtypes=['float32', 'float64'],
        visibility=['complete', 'gaps'],
        topology=['none'],
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.native.temporal_refinement:encode',
    decoder=dict(entrypoint='trajectory_codec.api:decode', external=False, source_required=False),
    dependencies=dict(
        python=['numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl'],
        external=[],
        availability='not-probed',
    ),
    limits=dict(
        max_tracks=8,
        max_frames=64,
        max_dimensions=3,
        threads=1,
        default_max_work_bytes=64 << 20,
        max_configurable_work_bytes=64 << 20,
        default_wall_seconds=88,
        max_wall_seconds=90,
        process_limits_required=True,
    ),
    options=dict(
        lp_strategy={'default': 'scan', 'values': ['scan', 'incumbent']},
        lp_candidate_budget={'default': 256, 'minimum': 0, 'maximum': 2000},
        lp_solver_call_budget={'default': 768, 'minimum': 0, 'maximum': 6000},
        lp_time_limit={'default': 0.1, 'maximum': 1.0},
        lp_wall_time={'default': 10.0, 'maximum': 30.0},
        quantization_ratio={'default': 0.5, 'exclusive_minimum': 0.0, 'maximum': 1.0},
    ),
    objective='Compare accepted LS and bounded LP-union complete packets under identical native point framing; ties retain LS',
    output='(native point packet, separate bounded search evidence); existing native decoder format',
    input_notes=[
        'All original observed samples, canonical float64 timestamps and visibility remain in scope',
        'Row identity is original input array order; explicit global IDs require a separate identity transport',
        'LP search cost is charged even when the complete LS packet wins; no entropy-global or coefficient-completeness claim',
    ],
    docs=['paper/trajectory-encoder-agent.pdf'],
)

# Newly measured components stay explicit; existing generic/mesh profiles are unchanged.
_card = deepcopy(_CARDS['reference/sperr'])
_card.update(
    id='reference/sperr-models',
    name='sperr-models',
    kind='experimental-composition',
    maturity='experimental',
    family='shared-motion-correction',
    profiles=['lattice'],
    entrypoint='trajectory_codec.author.reference_sperr_models:encode_candidate',
    decoder=dict(
        entrypoint='trajectory_codec.author.reference_sperr_models:decode_archive',
        external=True,
        source_required=False,
        identity='exact pinned SPERR decoder binary SHA256',
    ),
    objective='first-party decoded lattice prediction plus authored SPERR correction; optional lossless Morton order',
    options=dict(
        required=['binary'],
        optional=['profile', 'ordering_profile', 'author_commit', 'max_work_bytes', 'wall_seconds'],
        ordering_profile=['none', 'morton'],
    ),
    docs=['paper/trajectory-encoder-agent.pdf'],
)
_card['limits']['max_configurable_work_bytes'] = 256 << 20
_CARDS[_card['id']] = _card

_PROFILE_MAP = {}
for name in ('quick', 'balanced', 'thorough'):
    members = _plain(catalogue.profile('trajectory', name))
    for member in members:
        member['capability_id'] = 'trajectory/' + member['method']
    _PROFILE_MAP['trajectory/' + name] = dict(
        id='trajectory/' + name,
        kind='profile',
        scope='trajectory',
        legacy_alias=name,
        selector_default=name == catalogue.DEFAULT_PROFILES['trajectory'],
        contract_id=POINTS_CONTRACT,
        selector='trajectory_agent.selection:select_encoder',
        members=members,
        candidate_count=len(members),
        ordering=(
            'Base order shown; field displacement coherence >=0.75 moves shared models immediately after delta; membership unchanged'
            if name != 'quick'
            else 'Recorded base order; field coherence does not change this profile'
        ),
        note='Existing profile alias only; library/CLI pilot defaults differ. All configured outer candidates are measured',
        docs=['README.agent.md#point-fields'],
    )
    members = [
        dict(p, capability_id='mesh/' + p['label']) for p in _plain(catalogue.profile('mesh', name))
    ]
    _PROFILE_MAP['mesh/' + name] = dict(
        id='mesh/' + name,
        kind='profile',
        scope='mesh',
        legacy_alias=name,
        selector_default=name == catalogue.DEFAULT_PROFILES['mesh'],
        contract_id=MESH_CONTRACT,
        selector='trajectory_agent.mesh:select_mesh_encoder',
        members=members,
        candidate_count=len(members),
        ordering='Recorded policy order; stable ties',
        note=(
            'Native mesh codecs, separate from generic trajectory profiles; trajectory compress '
            '--triangles measures mesh-staged/sparse unless --profile names one of these'
        ),
        docs=['README.agent.md#usage'],
    )

_CARDS['mesh-sequence/indexed'] = dict(
    id='mesh-sequence/indexed',
    name='indexed',
    kind='file-workflow',
    family='time-blocked-mesh',
    scope='mesh-sequence',
    maturity='experimental',
    contract_id=MESH_CONTRACT,
    execution_scope='All original fixed-topology mesh frames in independent indexed temporal blocks',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete'],
        topology=['fixed-triangles'],
    ),
    selectable_in=[],
    entrypoint='trajectory_agent.mesh_sequence:compress_file',
    decoder=dict(
        entrypoint='trajectory_codec.mesh.mesh_sequence:MeshSequenceReader',
        block_dispatch='trajectory_agent.mesh_sequence:decode_mesh_block',
        external=False,
        external_payload_policies=['mdz', 'mdz-joint', 'mdz-selector', 'pfpl'],
        source_required=False,
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'],
        optional=['pinned MDZ or PFPL binary for selected reference policy'],
        availability='not-probed',
    ),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_vertices=8192,
        max_faces=16384,
        max_frames=1048576,
        max_blocks=16384,
        max_block_frames=4096,
        max_block_vertex_frames=1048576,
        max_block_packet_bytes=64 << 20,
        max_work_bytes=256 << 20,
        default_total_archive_bytes=768 << 20,
        global_clock_bytes_at_most=8 << 20,
    ),
    objective='Existing complete source-audited block policies; blocking adds no geometry-loss stage',
    options=dict(
        codec=dict(
            default='temporal',
            values=[
                'temporal',
                'delta',
                'mesh-graph',
                'mesh-balanced',
                'mdz',
                'mdz-joint',
                'mdz-selector',
                'pfpl',
            ],
        ),
        block_frames=dict(default=64),
        epsilon='Absolute source-unit Euclidean ceiling, constant across every block',
        author_dtype='Original float32 required for MDZ/PFPL; native policies also accept float64',
    ),
    input_notes=[
        'C-order NPY windows are read row-by-row, without a whole-file mapping',
        'Nonoverlapping original frame ownership, exact clocks and lossless topology',
        'Fresh decoded original-source audits before atomic publication',
        'Linear playback interpolates canonical adjacent decoded frames; between-sample error is uncertified',
        'Source-free decode verifies integrity/identity and cannot re-audit original-source distortion',
    ],
    docs=['README.agent.md#long-mesh-sequences'],
)

_CARDS['pilot/shared-temporal-knots'] = dict(
    id='pilot/shared-temporal-knots',
    name='shared temporal knots',
    kind='encoder-experiment',
    family='shared-temporal-polynomial',
    scope='pilot',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='Complete bounded fully observed XYZ fields; fixed original-row groups',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete'],
        topology=['none', 'fixed-triangles'],
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.native.shared_temporal:encode',
    decoder=dict(
        entrypoint='trajectory_codec.native.shared_temporal:decode',
        external=False,
        source_required=False,
    ),
    mesh_framing=dict(
        encoder='trajectory_codec.native.shared_temporal:pack_mesh',
        decoder='trajectory_codec.native.shared_temporal:decode_mesh',
    ),
    dependencies=dict(
        python=['numpy', 'numba', 'zstandard'], external=[], availability='not-probed'
    ),
    limits=dict(
        max_tracks=8192,
        max_frames=512,
        max_group_size=32,
        max_k_paths=8,
        default_max_work_bytes=256 << 20,
        max_configurable_work_bytes=256 << 20,
        max_wall_seconds=90,
        threads=1,
        workspace_preflight_required=True,
        process_limits_required=True,
    ),
    options=dict(
        policy=dict(default='entropy', values=['additive', 'entropy']),
        group_size=dict(default=32, minimum=1, maximum=32),
        max_span=dict(default=16, minimum=1, maximum=64),
        quantization_ratio=dict(default=0.5, exclusive_minimum=0.0, maximum=1.0),
        k_paths=dict(default=8, minimum=1, maximum=8),
        max_candidate_evaluations=dict(default=20000000, maximum=20000000),
        max_sample_evaluations=dict(default=1000000000, maximum=4000000000),
        wall_seconds=dict(default=88.0, maximum=90.0),
    ),
    objective='Shared-boundary additive-byte K-best paths followed by bounded complete-group-packet reranking; retain the complete additive witness',
    input_notes=[
        'Experimental candidate helpers; freshly decode and source-audit before accepting an archive',
        'All original XYZ samples and canonical float64 clocks; fully observed finite inputs only',
        'Original row identity is implicit and preserved; mesh framing additionally preserves lossless faces',
        'No global entropy-byte optimum, joint coefficient optimum or default selector promotion',
    ],
    docs=['paper/trajectory-encoder-agent.pdf'],
)

# One static policy source serves both discovery and observed-field execution.
OBSERVED_PROFILES = catalogue.PROFILES['observed-field']

_CARDS['observed-field/portfolio'] = dict(
    id='observed-field/portfolio',
    name='visibility-aware field portfolio',
    kind='field-selector',
    family='observed-native-and-author-portfolio',
    scope='observed-field',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='Complete bounded XYZ field including births, retirement and multiple visibility runs',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete', 'gaps'],
        topology=['none'],
    ),
    selectable_in=[],
    entrypoint='trajectory_agent.observed:select_field_encoder',
    decoder=dict(
        entrypoint='trajectory_agent.archive:decode_archive',
        external=False,
        source_required=False,
        optional_author_families=['mdz', 'hrtc', 'hevc'],
        identity='Exact dependency identities from the selected archive',
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'],
        optional=[
            'pinned MDZ/HRTC executable or FFmpeg with libx265',
            'Explicit PLAS CUDA backend: trusted external Python with CUDA PyTorch and upstream PLAS',
        ],
        availability='not-probed',
    ),
    profiles=list(OBSERVED_PROFILES),
    profile_members={name: list(labels) for name, labels in OBSERVED_PROFILES.items()},
    candidate_descriptions=catalogue.candidates('observed-field'),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tracks=8192,
        max_frames=4096,
        max_track_time_slots=1048576,
        max_work_bytes=256 << 20,
        max_archive_bytes=64 << 20,
        max_candidates=12,
        default_wall_seconds=120,
        default_process_memory_mib=768,
        optional_cuda_helper_address_space_bytes=8 << 30,
        cuda_memory_bytes=512 << 20,
    ),
    options=dict(
        profile=dict(
            default=catalogue.DEFAULT_PROFILES['observed-field'], values=list(OBSERVED_PROFILES)
        ),
        objective=dict(default='plain', values=['plain', 'compact']),
        batch_tracks=dict(default=128),
        strict_coverage=True,
        decoder_binaries='Trusted explicit mdz/hrtc/hevc paths; hevc is FFmpeg with libx265; missing/incompatible candidates are recorded',
        identity_storage=dict(
            default='compact',
            values=['legacy', 'compact'],
            note='compact stores the row identities and routes of the author candidates as differences (author/observed_identity.py), about a byte per row instead of five; legacy reproduces the bytes written before it became the default; both decode through the same route',
        ),
        plas_python='Trusted caller Python for plas-hevc-cuda only; decoder never uses this path',
    ),
    objective='Smallest freshly source-audited complete available candidate; compact mode ranks every full envelope',
    input_notes=[
        'Original native-endian integer IDs and optional labels retain dtype and values; absent labels remain absent',
        'Missing IDs explicitly use original row indices; MDZ/HRTC require original float32 XYZ; HEVC also accepts float64',
        'with-video adds PLAS CPU + HEVC explicitly; quick, balanced and thorough members are unchanged',
        'sparse, the default, is self-contained: the native difference and polynomial rows and the exact linear base with sparse corrections, at the rank its spectrum asks for, in the given and in Morton row order; with-sparse adds the author rows that still win somewhere',
        'fast is the one row basis+sparse and measures nothing else; quick is the earlier four-row list and needs the author programs',
        'with-bases adds the exact integer linear base under an MDZ correction, with and without Morton-ordered rows',
        'with-rig is for articulated fields such as the tiles of a large mesh: the with-bases members with mdz-rig in place of native-grouped-plas and native-affine; mdz-morton-rig and the other base rows are selectable through explicit candidates',
        'with-video-cuda explicitly adds upstream PLAS CUDA + HEVC; absent dependencies, insufficient declared memory and CUDA failures never invoke CPU PLAS',
        'CUDA helper requires an explicitly declared >=8192 MiB hard address-space cap and uses a 512 MiB GPU allocation cap; default 768 MiB CPU caps remain unchanged',
        'No gaps are filled, no observations removed, and no mesh faces fabricated',
        'Whole-field bounded selection is distinct from the generic native streaming pilot',
        'A whole-action deadline raises with its incomplete plan; failed/partial bytes cannot win',
    ],
    docs=['README.agent.md#observed-fields', 'README.agent.md#what-is-guaranteed'],
)

# Staged mesh pipelines: the rows are the product of the catalogue's stage axes.
STAGED_PROFILES = catalogue.PROFILES['mesh-staged']

_CARDS['mesh-staged/portfolio'] = dict(
    id='mesh-staged/portfolio',
    name='staged mesh pipelines',
    kind='field-selector',
    family='staged-order-base-residual',
    scope='mesh-staged',
    maturity='experimental',
    contract_id=MESH_CONTRACT,
    execution_scope='One complete fully visible fixed-topology mesh; every pipeline is a complete archive',
    supports=dict(
        dimensions=[3], dtypes=['float32'], visibility=['complete'], topology=['fixed-triangles']
    ),
    selectable_in=[],
    entrypoint='trajectory_agent.staged_mesh:select_staged_mesh',
    decoder=dict(
        entrypoint='trajectory_agent.archive:decode_archive',
        external=True,
        source_required=False,
        identity='Exact pinned MDZ executable identity from the selected archive',
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'], external=['pinned MDZ executable'], availability='not-probed'
    ),
    stage_axes=dict(
        orders=list(catalogue.STAGE_ORDERS),
        bases=[list(stack) for stack in catalogue.STAGE_BASES],
        residuals=list(catalogue.STAGE_RESIDUALS),
    ),
    profiles=list(STAGED_PROFILES),
    profile_members={name: list(labels) for name, labels in STAGED_PROFILES.items()},
    candidate_descriptions=catalogue.candidates('mesh-staged'),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_vertices=8192,
        max_work_bytes=256 << 20,
        max_archive_bytes=64 << 20,
        max_candidates=12,
        candidate_wall_seconds=88,
    ),
    options=dict(
        profile=dict(
            default=catalogue.DEFAULT_PROFILES['mesh-staged'], values=list(STAGED_PROFILES)
        ),
        candidates='1..12 distinct staged labels instead of a profile',
        topology_storage=dict(
            default='compact',
            values=['legacy', 'compact'],
            note='legacy reproduces the bytes of the nested MDZ selector members',
        ),
        decoder_binaries='Trusted explicit mdz path; a missing binary or a float64 source is a skipped row',
        wall_seconds='Optional deadline of the whole selection; once passed there is no winner',
    ),
    objective='Smallest freshly source-audited complete mesh archive among the requested pipelines',
    input_notes=[
        'A label spells the path: [order+][base+...]residual, for example morton+rig64+basis64+mdz',
        'An order is a stored vertex permutation; a base is fitted to what the decoded base before it leaves; the residual coder bounds the remainder',
        'Every order meets every base stack; a profile is a choice among at most twelve of these rows',
        'basis is the linear base at a rank computed from the spectrum of the mesh for the sparse correction that follows; basis16/32/64 fix the rank and remain selectable by label',
        'sparse, the default, is two pipelines: basis+sparse and rig32+basis64+sparse; sparse-thorough adds rig64+sparse and rig64+basis64+sparse',
        'A rig is fitted to every fourth vertex where at least 512 remain, and every vertex then takes its bones and weights from that fit',
        'fast is the one pipeline basis+sparse: no rig is fitted and nothing is compared',
        'The generic search loop measures each pipeline alone: no shared fits and no early pruning, so every row has a size on record',
        'Original clock, triangle dtype, triangle order and all vertices are retained; the winner is decoded and audited once more',
    ],
    docs=['README.agent.md#usage', 'README.agent.md#what-is-guaranteed'],
)

_CARDS['mesh-staged/tiled'] = dict(
    id='mesh-staged/tiled',
    name='spatially tiled mesh',
    kind='field-selector',
    family='tiled-vertices-and-one-triangle-packet',
    scope='mesh-staged',
    maturity='experimental',
    contract_id=MESH_CONTRACT,
    execution_scope='A fully visible fixed-topology mesh above the selector limits: vertices as spatial tiles, triangles once',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete'],
        topology=['fixed-triangles'],
    ),
    selectable_in=[],
    entrypoint='trajectory_agent.tiled_mesh:select_tiled_mesh',
    decoder=dict(
        entrypoint='trajectory_agent.tiled_mesh:decode_tiled_mesh',
        external=False,
        source_required=False,
        optional_author_families=['mdz', 'hrtc', 'hevc'],
        identity='Exact dependency identities from each selected tile archive',
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'],
        optional=['pinned MDZ/HRTC executable'],
        availability='not-probed',
    ),
    profiles=list(OBSERVED_PROFILES),
    profile_members={name: list(labels) for name, labels in OBSERVED_PROFILES.items()},
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tiles=1024,
        max_tile_tracks=8192,
        max_frames=4096,
        max_faces=1 << 22,
        max_tile_work_bytes=256 << 20,
        default_max_work_bytes=1 << 30,
        max_archive_bytes=2 << 30,
        default_tile_wall_seconds=120,
        default_wall_seconds=3600,
    ),
    options=dict(
        profile=dict(default=catalogue.TILED_MESH_PROFILE, values=list(OBSERVED_PROFILES)),
        tile_tracks='Vertices per tile; default fills 524,288 vertex-frames',
        order=dict(
            default='the cut with fewer triangles across tiles',
            values=['morton', 'given'],
        ),
        decoder_binaries='Trusted explicit mdz/hrtc paths, passed to every tile',
    ),
    objective='Smallest freshly source-audited candidate per tile; the complete archive is decoded again and every vertex sample and the triangle bytes are compared with the source',
    input_notes=[
        'Vertices are cut like a tiled point field: Morton runs of the first frame, one complete observed-field selection per tile',
        'The triangle list is not cut: one compact packet for the whole mesh keeps its row order, corner order and integer type',
        'No triangle is dropped, duplicated or stored raw because its corners lie in different tiles',
        'sparse-rig, the default, offers every tile the linear base at its computed rank and a fitted rig with sparse corrections and needs no installed program; with-sparse-rig adds two MDZ rows, with-rig is the earlier MDZ list',
        'Tiles always use the compact identity packet: the format is new and has no earlier bytes to reproduce',
        'A tile without an accepted winner fails the whole mesh and returns the plan so far',
    ],
    docs=['README.agent.md#usage', 'README.agent.md#what-is-guaranteed'],
)

_CARDS['observed-field/tiled'] = dict(
    id='observed-field/tiled',
    name='spatially tiled field portfolio',
    kind='field-selector',
    family='observed-native-and-author-portfolio',
    scope='observed-field',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='An XYZ field above the bounded portfolio limits, cut into spatial tiles that each run the portfolio',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete', 'gaps'],
        topology=['none'],
    ),
    selectable_in=[],
    entrypoint='trajectory_agent.tiled_field:select_tiled_field',
    decoder=dict(
        entrypoint='trajectory_agent.tiled_field:decode_tiled_field',
        external=False,
        source_required=False,
        optional_author_families=['mdz', 'hrtc', 'hevc'],
        identity='Exact dependency identities from each selected tile archive',
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'],
        optional=['pinned MDZ/HRTC executable or FFmpeg with libx265'],
        availability='not-probed',
    ),
    profiles=list(OBSERVED_PROFILES),
    profile_members={name: list(labels) for name, labels in OBSERVED_PROFILES.items()},
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tiles=1024,
        max_tile_tracks=8192,
        max_frames=4096,
        max_tile_track_time_slots=1048576,
        default_tile_track_time_slots=524288,
        max_tile_work_bytes=256 << 20,
        default_max_work_bytes=1 << 30,
        max_archive_bytes=2 << 30,
        default_tile_wall_seconds=120,
        default_wall_seconds=3600,
    ),
    options=dict(
        profile=dict(
            default=catalogue.DEFAULT_PROFILES['observed-field'], values=list(OBSERVED_PROFILES)
        ),
        objective=dict(default='plain', values=['plain', 'compact']),
        tile_tracks='Tracks per tile; default fills 524,288 track-time slots',
        order=dict(
            default='morton',
            values=['morton', 'given'],
            note='given cuts the rows as they are, for data whose own order keeps neighbours together',
        ),
        identity_storage=dict(default='compact', values=['legacy', 'compact']),
        strict_coverage=True,
        decoder_binaries='Trusted explicit mdz/hrtc/hevc paths, passed to every tile',
    ),
    objective='Smallest freshly source-audited candidate per tile; the packed field is decoded and audited again',
    input_notes=[
        'Tracks are sorted along a Morton curve of their first observed position and cut into equal runs',
        'Every tile is one complete bounded selection with unchanged limits; no tile limit is raised',
        'Each tile archive keeps its rows\' identities, labels, visibility and the full clock; the original row of every tile row is stored and counted',
        'A tile without an accepted winner fails the whole field and returns the plan so far',
        'Tiles decode one at a time through iter_tiles; decode_tiled_field needs declared room for the dense field',
        'Tiles share no model or prediction, so a field that fits one bounded selection is usually smaller there',
    ],
    docs=['README.agent.md#observed-fields', 'README.agent.md#what-is-guaranteed'],
)

_CARDS['reference/mdz-observed-spatial'] = dict(
    id='reference/mdz-observed-spatial',
    name='observed MDZ spatial compositions',
    kind='experimental-composition',
    family='observed-shared-motion-correction',
    scope='reference',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    supports=dict(
        dimensions=[3], dtypes=['float32'], visibility=['complete', 'gaps'], topology=['none']
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.author.reference_observed_mdz:encode_candidate',
    decoder=dict(
        entrypoint='trajectory_codec.author.reference_observed_mdz:decode_archive',
        external=True,
        source_required=False,
        identity='Exact pinned MDZ executable identity',
    ),
    dependencies=dict(
        python=['numpy', 'zstandard'], external=['pinned MDZ executable'], availability='not-probed'
    ),
    profiles=['morton', 'lattice', 'morton-lattice']
    + _INTEGER_BASES
    + ['morton-' + name for name in _INTEGER_BASES],
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_work_bytes=256 << 20,
        max_groups=512,
        max_routes=65536,
        max_archive_bytes=64 << 20,
        effective_wall_seconds=88,
    ),
    options=dict(
        required=['binary', 'profile'],
        optional=['track_ids', 'organ_labels', 'model_storage', 'max_work_bytes', 'wall_seconds'],
    ),
    objective='Group-local reversible ordering and a decoded predictor (lattice model, exact integer linear base or fitted rig) with authored MDZ corrections',
    input_notes=[
        'Only equal contiguous observed intervals share a model/order; a row can have different orders in separate runs',
        'Every integer base (basis at a computed rank, basis16/32/64, rig16..128, a rig under basis64) is fitted once per interval (integer_basis, layered_base); a morton- prefix reorders the interval rows before the correction is coded',
        'Exact small-group fallbacks and all route/model/order/identity bytes count',
        'Version-2 spatial kind records actual full/batch10 profile; adp-safe selects batch10 for eligible11..18-frame runs',
        'All-exact fields retain the existing direct observed packet; final original-source audit is mandatory',
    ],
    docs=['README.agent.md#observed-fields', 'paper/trajectory-encoder-agent.pdf'],
)

_CARDS['reference/hevc'] = dict(
    id='reference/hevc',
    name='PLAS + HEVC',
    kind='experimental-composition',
    family='hevc-quantized-attribute-transport',
    scope='reference',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='Complete bounded XYZ observed field including births, retirement and gaps',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete', 'gaps'],
        topology=['none'],
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.video.reference_hevc:encode',
    decoder=dict(
        entrypoint='trajectory_codec.video.reference_hevc:decode_archive',
        external=True,
        source_required=False,
        identity='Exact pinned FFmpeg binary SHA256; archive bytes never select executable paths',
    ),
    dependencies=dict(
        python=['numpy', 'scipy', 'zstandard'],
        external=['caller-provided FFmpeg with libx265 and HEVC decoding'],
        optional=['plas-cuda: trusted external Python with CUDA PyTorch and upstream PLAS'],
        availability='not-probed',
    ),
    profiles=['plas-cpu', 'plas-cuda'],
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tracks=8192,
        max_frames=4096,
        max_track_time_slots=1048576,
        max_work_bytes=256 << 20,
        max_archive_bytes=64 << 20,
        max_decoder_binary_bytes=128 << 20,
        effective_wall_seconds=88,
        threads=1,
        cuda_helper_address_space_bytes=8 << 30,
        cuda_memory_bytes=512 << 20,
        max_plas_python_binary_bytes=64 << 20,
    ),
    options=dict(
        required=['binary'],
        optional=['track_ids', 'organ_labels', 'max_work_bytes', 'wall_seconds', 'plas_python'],
        ordering=dict(default='plas-cpu', values=['plas-cpu', 'plas-cuda']),
    ),
    objective='Full source-dtype Euclidean error audit after quantization, PLAS grid packing, lossless HEVC and inverse reconstruction',
    input_notes=[
        'PLAS CPU algorithm adaptation is separately attributed; not a benchmark of the upstream GPU implementation',
        'plas-cuda explicitly uses upstream PLAS in a caller-provided CUDA Python runtime; dependencies are not probed during discovery and no CPU fallback is allowed',
        'CUDA helper needs an explicitly declared >=8192 MiB hard process cap, keeps a 512 MiB GPU cap, and shares the encoder deadline; CPU defaults remain unchanged',
        'Every trajectory remains present; padding, grid mapping, anchors, quantization metadata, visibility, identities and topology count',
        'HEVC carries integer code planes losslessly; actual decoded-plane equality and final source acceptance remain mandatory',
        'Temporal polynomial knot fitting is not part of this dense video candidate',
        'Source-free decoding reconstructs original rows, clock and source dtype; it does not repeat an original-source error audit',
        'Existing generic/native/mesh and observed quick/balanced/thorough defaults do not automatically run HEVC',
    ],
    docs=['README.agent.md#observed-fields', 'ARCHITECTURE.md#where-to-change-things'],
)

_CARDS['reference/hevc-mesh'] = deepcopy(_CARDS['reference/hevc'])
_CARDS['reference/hevc-mesh'].update(
    id='reference/hevc-mesh',
    name='PLAS + HEVC mesh',
    contract_id=MESH_CONTRACT,
    execution_scope='Complete bounded fully observed XYZ mesh with exact original triangles',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete'],
        topology=['fixed-triangles'],
    ),
    options=dict(
        required=['binary', 'triangles'],
        optional=['max_work_bytes', 'wall_seconds', 'plas_python'],
        ordering=dict(default='plas-cpu', values=['plas-cpu', 'plas-cuda']),
    ),
)

_CARDS['reference/hevc-native'] = dict(
    id='reference/hevc-native',
    name='PLAS + native8/10/12 HEVC experiment',
    kind='experimental-composition',
    family='hevc-native-geometry-transport',
    scope='reference',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='Complete bounded XYZ observed field; explicit CRF/lossless experiment outside selector profiles',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete', 'gaps'],
        topology=['none'],
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.video.reference_hevc_native:encode',
    decoder=dict(
        entrypoint='trajectory_codec.video.reference_hevc_native:decode_archive',
        external=True,
        source_required=False,
        identity='Exact FFmpeg executable SHA256 used by encoding; decoder uses no PLAS/Torch/GPU/source arrays',
    ),
    dependencies=dict(
        python=['numpy', 'scipy', 'zstandard'],
        external=['Trusted FFmpeg with gray8/10/12 or RGB8 libx265 encoding and HEVC decoding'],
        optional=[
            'plas-cuda: trusted external Python with CUDA PyTorch, Kornia and pinned upstream PLAS'
        ],
        availability='not-probed',
    ),
    profiles=['lossless', 'crf0', 'crf8', 'crf16', 'crf24', 'crf32'],
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tracks=8192,
        max_frames=4096,
        max_track_time_slots=1048576,
        max_work_bytes=256 << 20,
        max_archive_bytes=64 << 20,
        max_decoder_binary_bytes=128 << 20,
        effective_wall_seconds=178,
        threads=1,
        cuda_helper_address_space_bytes=8 << 30,
        cuda_torch_allocator_bytes=512 << 20,
    ),
    options=dict(
        required=['binary'],
        optional=['track_ids', 'organ_labels', 'plas_python', 'max_work_bytes', 'wall_seconds'],
        ordering=dict(default='plas-cuda', values=['plas-cpu', 'plas-cuda']),
        bit_depth=dict(default=12, values=[8, 10, 12]),
        sample_layout=dict(
            default='gray', values=['gray', 'rgb'], constraint='RGB requires bit_depth=8'
        ),
        crf=dict(
            default=None,
            values=[None, 0, 8, 16, 24, 32],
            meaning='None means actual x265 lossless; CRF0 is a separate lossy control',
        ),
    ),
    objective='Measure complete rate and actual RMS/max distortion for explicitly configured native-depth HEVC; fresh original-source hard-ceiling acceptance',
    input_notes=[
        'Fixed anchor-relative axis bounds and native8/10/12 geometry samples are separate from lossless byte-plane HEVC',
        'Native8 supports separate gray planes or one RGB/gbrp stream; explicit profiles preserve legacy native10/12 decoding',
        'Lossless video preserves quantized integer geometry; CRF controls are lossy and may exceed epsilon, in which case accepted bytes are null',
        'Original rows, clock, visibility, identity dtypes, optional label absence, anchors, grid mapping and side metadata all remain charged',
        'PLAS CUDA never falls back to CPU; its 512MiB cap covers only the PyTorch caching allocator, excluding driver/context and other allocators',
        'Parent codec workspace is 256 MiB; optional external CUDA Python has separately declared 8 GiB hard address space',
        'No CRF setting is promoted into existing observed, mesh or generic selector profiles',
    ],
    docs=['README.agent.md#observed-fields', 'ARCHITECTURE.md#where-to-change-things'],
)

_CARDS['reference/hevc-native-mesh'] = deepcopy(_CARDS['reference/hevc-native'])
_CARDS['reference/hevc-native-mesh'].update(
    id='reference/hevc-native-mesh',
    name='PLAS + native8/10/12 HEVC mesh experiment',
    contract_id=MESH_CONTRACT,
    execution_scope='Complete bounded fully observed fixed-topology XYZ mesh; standalone experimental encoder',
    supports=dict(
        dimensions=[3],
        dtypes=['float32', 'float64'],
        visibility=['complete'],
        topology=['fixed-triangles'],
    ),
)
_CARDS['reference/hevc-native-mesh']['options']['required'].append('triangles')

# Field selection is an explicit new scope; existing trajectory/mesh defaults
# remain unchanged. Advertise each component's availability in that scope.
_CARDS['observed-field/base-sparse'] = dict(
    id='observed-field/base-sparse',
    name='exact base with sparse corrections',
    kind='native-composition',
    family='exact-base-sparse-correction',
    scope='observed-field',
    maturity='experimental',
    contract_id=POINTS_CONTRACT,
    execution_scope='A complete bounded XYZ field, or a complete mesh when triangles are supplied',
    supports=dict(
        dimensions=[3],
        dtypes=['float32'],
        visibility=['complete', 'gaps'],
        topology=['none', 'fixed-triangles'],
    ),
    selectable_in=[],
    entrypoint='trajectory_codec.sparse_archive:encode_candidate',
    decoder=dict(
        entrypoint='trajectory_codec.sparse_archive:decode_archive',
        external=False,
        source_required=False,
        identity='No external program; integer bases and corrections decode to the same bits everywhere',
    ),
    dependencies=dict(python=['numpy', 'zstandard'], optional=[], availability='not-probed'),
    stage_axes=dict(
        orders=list(catalogue.STAGE_ORDERS),
        bases=[list(stack) for stack in catalogue.STAGE_EXACT_BASES],
        residual='sparse',
    ),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_tracks=8192,
        max_frames=4096,
        max_track_time_slots=1048576,
        max_work_bytes=256 << 20,
        max_archive_bytes=64 << 20,
        max_groups=512,
        max_routes=65536,
    ),
    options=dict(
        order=dict(default='given', values=list(catalogue.STAGE_ORDERS)),
        base='An exact integer base profile, for example basis (rank computed), basis64 or rig64-basis64',
        optional=['track_ids', 'organ_labels', 'triangles', 'max_work_bytes'],
    ),
    objective='A base fitted per visibility interval, and an integer correction only for the samples the decoded base leaves outside epsilon',
    input_notes=[
        'The encoder tests the float32 value the decoder will form, so the bound holds by construction; a fresh decode and audit follow',
        'Most samples need no correction once the base fits; the cost follows the samples that do',
        'Rows are grouped by identical visible interval; groups below 64 samples are stored exactly',
        'Clock, mask, row identities, labels, routes and triangles use the compact exact packets',
        'On data where no base fits, such as a fluid at a strict tolerance, nearly every sample is corrected and a dense coder is smaller',
    ],
    docs=['README.agent.md#observed-fields', 'ARCHITECTURE.md#where-to-change-things'],
)

# Scenes of parametric primitives: a 4EVER (FEVER4D) .4ever file as a .4evs archive.
PRIMITIVE_PROFILES = catalogue.PROFILES['primitives']

_CARDS['primitives/stream-4evs'] = dict(
    id='primitives/stream-4evs',
    name='streamable 4EVER scene',
    kind='field-selector',
    family='lifespan-blocks-of-lossless-image-planes',
    scope='primitives',
    maturity='experimental',
    contract_id=PRIMITIVES_CONTRACT,
    execution_scope='One complete .4ever file of dynamic 4D ellipsoids with the SH appearance model',
    supports=dict(dimensions=[3], dtypes=['float16'], visibility=['complete'], topology=['none']),
    selectable_in=[],
    entrypoint='trajectory_agent.primitives:select_primitive_encoder',
    decoder=dict(
        entrypoint='trajectory_codec.primitives.stream_archive:decode_archive',
        external=False,
        source_required=False,
        identity='No external program; the same file plays in the 4EVER viewer through its stream.js',
    ),
    dependencies=dict(python=['numpy', 'Pillow with WebP'], optional=[], availability='not-probed'),
    orders=list(catalogue.PRIMITIVE_ORDERS),
    profiles=list(PRIMITIVE_PROFILES),
    profile_members={name: list(labels) for name, labels in PRIMITIVE_PROFILES.items()},
    candidate_descriptions=catalogue.candidates('primitives'),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_primitives=1 << 24,
        max_source_bytes=1 << 30,
        max_segments=1 << 10,
        default_max_work_bytes=3 << 30,
        default_wall_seconds=3600,
        max_wall_seconds=6 * 3600,
        max_candidates=12,
    ),
    options=dict(
        profile=dict(
            default=catalogue.DEFAULT_PROFILES['primitives'], values=list(PRIMITIVE_PROFILES)
        ),
        allow_reorder='Required: the archive does not keep the order of the primitives',
        sh=dict(default='palette', values=['palette', 'raw']),
        palette_size=dict(default=65536, minimum=1, maximum=65536),
        kmeans_iters=dict(default=5, minimum=0, maximum=64),
        segment_frames=dict(default=30, minimum=1),
        position_bound=dict(
            default=None,
            note='A finite positive distance: each centre may move by at most this much, under '
            + PRIMITIVES_BOUNDED_CONTRACT
            + '; None keeps every centre bit-exact',
        ),
        position_bound_unit=dict(default='scene', values=['scene', 'smallest-axis']),
    ),
    objective='Smallest freshly decoded complete archive whose every primitive passed the audit',
    input_notes=[
        'The header and every geometry, opacity and base-colour code are kept bit-exactly',
        'position_bound relaxes the centres only: each fp16 spatial mean is rounded to a value with cleared low bits within the bound, so the file is still version 1 and plays unchanged; the audit checks every centre against its source. On Coffee Martini 0.004 scene units saved 4.4% of the archive and lowered the render PSNR with the palette from 38.2 to 37.5 dB',
        'sh=palette replaces each SH residual by the nearest of a k-means palette fitted once on the source order; its error is measured and reported, not bounded. sh=raw keeps the SH codes exactly',
        'The primitive order is not kept: the viewer stochastic transparency samples in primitive order, so the noise differs',
        'Primitives are grouped into blocks by the segments in which they are visible, so a player can start at any segment and stream the rest',
        'fast is the one order of compress_4ever.py in the 4EVER repository and writes its bytes; thorough adds PLAS inside every aligned run of 4096 primitives',
        'The audit packs every decoded primitive into the .4ever bytes the viewer reads and compares it with its source row through the encoder permutation',
        'The 4EVER viewer, not the trajectory player, renders a .4evs scene',
    ],
    docs=['README.agent.md#4ever-scenes', 'README.agent.md#what-is-guaranteed'],
)

# Sequences of 3D Gaussians: a reference stored once and TEA tiled fields per time block.
SPLAT_PROFILES = catalogue.PROFILES['splats']

_CARDS['splats/sequence-tgs'] = dict(
    id='splats/sequence-tgs',
    name='streamable Gaussian splat sequence',
    kind='field-selector',
    family='reference-once-and-tiled-fields-per-block',
    scope='splats',
    maturity='experimental',
    contract_id=SPLATS_CONTRACT,
    execution_scope='One sequence of 3D Gaussians: dense positions and rotations per frame and a canonical 3DGS point cloud for their appearance',
    supports=dict(dimensions=[3], dtypes=['float32'], visibility=['complete'], topology=['none']),
    selectable_in=[],
    entrypoint='trajectory_agent.splats:select_splat_encoder',
    decoder=dict(
        entrypoint='trajectory_codec.splats.archive:decode_archive',
        external=False,
        source_required=False,
        identity='No external program; the same file plays in the TEA splat viewer, whose decoder forms every sample bit for bit',
    ),
    dependencies=dict(python=['numpy', 'zstandard'], optional=[], availability='not-probed'),
    block_frames=list(catalogue.SPLAT_BLOCK_FRAMES),
    profiles=list(SPLAT_PROFILES),
    profile_members={name: list(labels) for name, labels in SPLAT_PROFILES.items()},
    candidate_descriptions=catalogue.candidates('splats'),
    limits=dict(
        process_limits_required=True,
        workspace_preflight_required=True,
        max_rows=1 << 24,
        max_frames=1 << 16,
        default_max_work_bytes=3 << 30,
        default_wall_seconds=4 * 3600,
        max_candidates=12,
    ),
    options=dict(
        profile=dict(default=catalogue.DEFAULT_PROFILES['splats'], values=list(SPLAT_PROFILES)),
        allow_reorder='Required: rows are stored static first, then by Morton order of their first-frame position; the permutation back is stored and counted',
        epsilon=dict(
            note='A mapping with a positive bound for position (source units) and for rotvec (radians), and for scale and dc when those fields are given'
        ),
        palette_entries=dict(
            default=None,
            minimum=1,
            maximum=65536,
            note='SH palette size; None takes one entry per about 24 Gaussians, a power of two from 256 to 4096',
        ),
        kmeans_iters=dict(default=10, minimum=0, maximum=64),
        fps=dict(default=30.0, note='Stored for players; the clock itself is stored exactly'),
        camera=dict(default=None, note='An opening camera, stored in the index as given'),
    ),
    objective='Smallest freshly decoded complete file whose every Gaussian and frame passed the audit',
    input_notes=[
        'Positions and rotation vectors are bounded at every Gaussian and frame; rotations are given as unwrapped rotation vectors or as unit quaternions (w, x, y, z), which are converted',
        'A Gaussian whose position and rotation vector stay within half their bounds of the first frame is static: its first-frame state is stored once on a grid of half the bound',
        'Each block of frames holds one TEA tiled field per attribute for the moving rows only, restricted to raw and linear-integer-basis tiles with sparse corrections, so a browser decoder stays small',
        'The appearance is coded once: 256-entry codebooks for log-scales and base colour, 8-bit opacity and a k-means SH palette with a 16-bit label per Gaussian; their errors are reported, not bounded',
        'Gaussians that change size give the linear scale over time as a third bounded field; Gaussians whose colour changes give the SH DC (r, g, b) over time as a bounded field, and their SH rest coefficients are held still (the caller gives them, as a rule their time mean), the departure reported',
        'The block length is the measured choice; longer blocks share each basis across more frames but delay the start of playback',
        'The TEA splat viewer (a separate repository) plays a .tgs file by HTTP range requests, one block at a time',
    ],
    docs=['README.agent.md#splat-sequences', 'README.agent.md#what-is-guaranteed'],
)

for _member in _CARDS['observed-field/portfolio']['candidate_descriptions']:
    _component = (
        'trajectory/' + _member['method']
        if _member['engine'] == 'native'
        else 'reference/mdz-observed-spatial'
        if _member['engine'] == 'mdz-spatial'
        else 'observed-field/base-sparse'
        if _member['engine'] == 'sparse'
        else 'reference/' + _member['family']
    )
    _member['capability_id'] = _component
    if 'observed-field/portfolio' not in _CARDS[_component]['selectable_in']:
        _CARDS[_component]['selectable_in'].append('observed-field/portfolio')

# The profiles of the selectors that measure catalogue rows on a complete input are
# discoverable as SCOPE/NAME like the point and mesh profiles above. Their members
# are rows of the selector's card, not separate encoder cards.
for _scope, _card_id in (
    ('observed-field', 'observed-field/portfolio'),
    ('mesh-staged', 'mesh-staged/portfolio'),
    ('primitives', 'primitives/stream-4evs'),
    ('splats', 'splats/sequence-tgs'),
):
    _card = _CARDS[_card_id]
    for _name in catalogue.PROFILES[_scope]:
        _members = [dict(row, capability_id=_card_id) for row in catalogue.profile(_scope, _name)]
        _PROFILE_MAP[_scope + '/' + _name] = dict(
            id=_scope + '/' + _name,
            kind='profile',
            scope=_scope,
            selector_default=_name == catalogue.DEFAULT_PROFILES[_scope],
            contract_id=_card['contract_id'],
            selector=_card['entrypoint'],
            members=_members,
            candidate_count=len(_members),
            ordering='Recorded row order; byte ties keep the earlier row',
            note='Rows of ' + _card_id + ', whose options, limits and dependencies apply',
            docs=list(_card['docs']),
        )

PROFILE_IDS = tuple(_PROFILE_MAP)
CAPABILITY_IDS = tuple(_CARDS)


def _validate_filters(scope, maturity, dimensions, dtype, visibility, topology):
    for value, choices, label in (
        (scope, SCOPES, 'scope'),
        (maturity, MATURITIES, 'maturity'),
        (dtype, ('float32', 'float64'), 'dtype'),
        (visibility, VISIBILITY, 'visibility'),
        (topology, TOPOLOGY, 'topology'),
    ):
        if value is not None and value not in choices:
            raise ValueError('Unknown ' + label + ': ' + str(value))
    if dimensions is not None and (type(dimensions) is not int or dimensions not in (2, 3)):
        raise ValueError('dimensions must be 2 or 3')


def _compatible(card, *, scope, maturity, dimensions, dtype, visibility, topology):
    return (
        (scope is None or card['scope'] == scope)
        and (maturity is None or card['maturity'] == maturity)
        and (dimensions is None or dimensions in card['supports']['dimensions'])
        and (dtype is None or dtype in card['supports']['dtypes'])
        and (visibility is None or visibility in card['supports']['visibility'])
        and (topology is None or topology in card['supports']['topology'])
    )


def list_capabilities(
    *, scope=None, maturity=None, dimensions=None, dtype=None, visibility=None, topology=None
):
    """Return compact fresh cards; absent dependencies and data are not probed."""
    filters = dict(
        scope=scope,
        maturity=maturity,
        dimensions=dimensions,
        dtype=dtype,
        visibility=visibility,
        topology=topology,
    )
    _validate_filters(**filters)
    return [
        deepcopy(
            {k: card[k] for k in ('id', 'family', 'scope', 'maturity', 'contract_id', 'supports')}
        )
        for card in _CARDS.values()
        if _compatible(card, **filters)
    ]


def describe_capability(identifier):
    """Return a detailed fresh encoder or scoped profile description."""
    if (
        not isinstance(identifier, str)
        or identifier not in _CARDS
        and identifier not in _PROFILE_MAP
    ):
        raise ValueError('Unknown capability or scoped profile ID: ' + str(identifier))
    result = deepcopy(_CARDS.get(identifier, _PROFILE_MAP.get(identifier)))
    if identifier in _CARDS:
        result['default_profiles'] = [
            key
            for key, p in _PROFILE_MAP.items()
            if any(m['capability_id'] == identifier for m in p['members'])
        ]
    result['catalogue_version'] = CATALOGUE_VERSION
    return result


def profiles(scope=None):
    """Return current scoped profile aliases, without changing selector defaults."""
    if scope is not None and scope not in SCOPES:
        raise ValueError('Unknown scope: ' + str(scope))
    return {
        key: deepcopy(value)
        for key, value in _PROFILE_MAP.items()
        if scope is None or value['scope'] == scope
    }
