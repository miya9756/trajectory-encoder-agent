"""Extract frozen mesh comparison metadata without numerical dependencies.

This exporter reads three saved JSON summaries only.  It keeps the full
catalogue-era selector beside its baselines for matched-cohort comparisons,
and records current shipped timings as a separate measurement cohort.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


BOUNDS = (0.0001, 0.0005, 0.001)
AUTHORED = frozenset(('mdz', 'hrtc', 'sperr', 'pfpl', 'mixpiece'))
LABELS = {
    'hrtc': 'HRTC',
    'mdz': 'MDZ',
    'sperr': 'SPERR',
    'pfpl': 'PFPL',
    'mixpiece': 'Mix-Piece',
    'mdz-combined': 'Morton + lattice + MDZ',
    'mdz-lattice': 'Lattice + MDZ',
    'mdz-morton': 'Morton + MDZ',
    'native-auto': 'Native temporal, auto packing',
    'native-bitplanes': 'Native temporal, bit planes',
    'sperr-lattice': 'Morton + lattice + SPERR',
    'selector-four': 'Four-way selector (frozen catalogue)',
    'draco': 'Draco, independent static frames',
}
SOURCES = {
    'cloth': 'docs/demos/cloth/performance/summary.json',
    'dt4d': 'docs/demos/deformingthings4d/summary.json',
    'current': 'docs/demos/selector-cost/summary.json',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name, *, positive=False):
    _require(type(value) in (int, float) and math.isfinite(value), 'Invalid ' + name)
    _require(value > 0 if positive else value >= 0, 'Invalid ' + name)
    return value


def _timing(value, name):
    _require(isinstance(value, dict), 'Missing ' + name)
    median = _number(value.get('median'), name + ' median', positive=True)
    minimum = _number(value.get('minimum'), name + ' minimum', positive=True)
    maximum = _number(value.get('maximum'), name + ' maximum', positive=True)
    _require(minimum <= median <= maximum, 'Invalid ' + name + ' range')
    return median, [minimum, maximum]


def _load(root, name):
    path = root / name
    _require(path.is_file() and not path.is_symlink(), 'Missing/unsafe summary: ' + name)
    _require(path.resolve().is_relative_to(root), 'Summary escapes checkout')
    _require(path.stat().st_size <= 8 << 20, 'Summary exceeds 8 MiB input cap')
    raw = path.read_bytes()
    value = json.loads(raw)
    _require(isinstance(value, dict), 'Summary must be an object')
    return value, dict(path=name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def _role(method):
    if method in AUTHORED:
        return 'authored_reference'
    if method == 'selector-four':
        return 'frozen_selector'
    if method == 'draco':
        return 'static_reference'
    return 'component'


def _row(
    dataset,
    method,
    ratio,
    size,
    raw,
    rms,
    maximum,
    encode,
    decode,
    cohort,
    source,
    pointer,
    *,
    role=None,
):
    _require(method in LABELS, 'Unknown measured method: ' + str(method))
    _require(ratio in BOUNDS, 'Unexpected mesh error bound')
    _require(type(size) is int and size > 0, 'Missing complete archive bytes')
    _require(type(raw) is int and raw > 0, 'Missing complete raw geometry bytes')
    rms = _number(rms, 'RMS/D0 percentage')
    maximum = _number(maximum, 'max/epsilon')
    _require(
        maximum <= 1 + 1e-12 and rms <= 100 * ratio + 1e-12,
        'Reported mesh distortion exceeds its error ceiling',
    )
    enc, enc_range = _timing(encode, 'verified encode')
    dec, dec_range = _timing(decode, 'full decode')
    role = role or _role(method)
    label = (
        '★ Shipped selector'
        if role == 'shipped_current'
        else 'Frozen control (latest paired run)'
        if role == 'paired_control'
        else LABELS[method]
    )
    return dict(
        dataset=dataset,
        method_id=method,
        label=label,
        role=role,
        epsilon_ratio=ratio,
        complete_bytes=size,
        raw_bytes=raw,
        raw_ratio=raw / size,
        rms_percent_D0=rms,
        max_over_epsilon=maximum,
        encode_seconds=enc,
        decode_seconds=dec,
        encode_range=enc_range,
        decode_range=dec_range,
        cohort=cohort,
        source=source,
        pointer=pointer,
    )


def _valid_group(group):
    _require(
        group.get('comparison_complete') is True
        and group.get('passing_clips') == group.get('expected_clips') == 6
        and group.get('failed_clips') == 0,
        'Incomplete six-field measurement group',
    )


def _validate_paired(value):
    studies = value.get('studies', [])
    _require(
        len(studies) == 2 and {v.get('scope') for v in studies} == {'primary', 'sequence'},
        'Need both completed paired verification scopes',
    )
    expected_checks = {'old_all_encode_packets'} | {
        prefix + '_' + suffix
        for prefix in ('new', 'historical')
        for suffix in (
            'packet',
            'bytes',
            'all_encode_packets',
            'decoded',
            'quality',
            'choice',
            'frames',
        )
    }
    primary = None
    for index, study in enumerate(studies):
        _require(
            study.get('cases') == 72
            and study.get('pairs') == 36
            and study.get('failed_cases') == 0
            and study.get('unequal_pairs') == 0
            and study.get('all_pairs_exact') is True,
            'Paired exactness record incomplete',
        )
        pairs = study.get('per_pair', [])
        _require(
            len(pairs) == 36 and len({p.get('pair_id') for p in pairs}) == 36,
            'Missing or duplicated exactness pair',
        )
        for pair in pairs:
            comparison = pair.get('comparison', {})
            checks = comparison.get('checks', {})
            _require(
                comparison.get('all_equal') is True
                and comparison.get('status') == 'pass'
                and set(checks) == expected_checks
                and all(v is True for v in checks.values()),
                'A packet/decoded/quality/choice/frame equality witness failed',
            )
        if study['scope'] == 'primary':
            primary = (index, study)
    return primary


def extract(root: Path) -> dict:
    """Return all mesh rows, three-bound matched comparisons and source hashes."""
    root = Path(root).resolve()
    data, sources = {}, []
    for key, path in SOURCES.items():
        data[key], identity = _load(root, path)
        sources.append(identity)
    cloth, dt4d = data['cloth'], data['dt4d']
    current_index, current = _validate_paired(data['current'])
    _require(
        cloth.get('all_current_passed') is True
        and cloth.get('current_cases') == 216
        and cloth.get('exact_archive_cases') == cloth.get('exact_decoded_cases') == 216,
        'Cloth catalogue or its frozen output equality is incomplete',
    )
    _require(
        dt4d.get('primary_all_passed') is True and dt4d.get('primary_cases') == 216,
        'DT4D primary catalogue incomplete',
    )
    metadata = {
        'cloth': dict(
            dataset='cloth',
            label='Cloth',
            field_count=6,
            raw_bytes=cloth['source_report']['raw_geometry_bytes'],
            vertex_frames=cloth['source_report']['source_visible_samples'],
        ),
        'dt4d': dict(
            dataset='dt4d',
            label='DeformingThings4D',
            field_count=6,
            raw_bytes=dt4d['raw_geometry_bytes'],
            vertex_frames=dt4d['vertex_frames'],
        ),
    }
    for item in metadata.values():
        item.update(
            bounds=list(BOUNDS),
            dimensions=3,
            source_dtype='float32',
            full_coverage=True,
            byte_scope='Complete XYZ, exact canonical clock and original static topology',
            timing_statistic='Sum of six per-field medians; range sums per-field minima/maxima from three repetitions',
            error_scope='Maximum original-source Euclidean error; epsilon = ratio * complete initial-frame D0',
        )
    rows = []
    canonical_cloth = {
        (g['method'], g['epsilon_ratio']): g for g in cloth['source_report']['aggregates']
    }
    for index, group in enumerate(cloth['groups']):
        method, ratio = group['method'], group['epsilon_ratio']
        _require(
            group.get('comparison_complete') is True and group.get('after_passing_clips') == 6,
            'Incomplete cloth after-group',
        )
        original = canonical_cloth[method, ratio]
        _valid_group(original)
        _require(
            group['complete_bytes_after'] == original['complete_bytes']
            and group['verified_encode']['after'] == original['verified_encode_seconds']
            and group['isolated_decode']['after'] == original['decode_seconds']
            and group['rms_after_percent_D0'] == original['rms_percent_D0']
            and group['max_over_epsilon_after'] == original['max_over_epsilon'],
            'Cloth after-group differs from its normalized current catalogue',
        )
        rows.append(
            _row(
                'cloth',
                method,
                ratio,
                group['complete_bytes_after'],
                metadata['cloth']['raw_bytes'],
                group['rms_after_percent_D0'],
                group['max_over_epsilon_after'],
                group['verified_encode']['after'],
                group['isolated_decode']['after'],
                'C-cloth',
                SOURCES['cloth'],
                f'groups[{index}]: complete_bytes_after, rms_after_percent_D0, max_over_epsilon_after, verified_encode.after, isolated_decode.after',
            )
        )
    for index, group in enumerate(dt4d['primary_groups']):
        _valid_group(group)
        _require(group['raw_bytes'] == metadata['dt4d']['raw_bytes'], 'DT4D raw-byte scope changed')
        rows.append(
            _row(
                'dt4d',
                group['method'],
                group['epsilon_ratio'],
                group['complete_bytes'],
                group['raw_bytes'],
                group['rms_percent_D0'],
                group['max_over_epsilon'],
                group['verified_encode_seconds'],
                group['decode_seconds'],
                'C-dt4d',
                SOURCES['dt4d'],
                f'primary_groups[{index}]: complete_bytes, rms_percent_D0, max_over_epsilon, verified_encode_seconds, decode_seconds',
            )
        )
    expected_methods = set(LABELS) - {'draco'}
    for dataset in metadata:
        keys = [(r['method_id'], r['epsilon_ratio']) for r in rows if r['dataset'] == dataset]
        _require(
            len(keys) == 36
            and len(set(keys)) == 36
            and set(keys) == {(m, b) for m in expected_methods for b in BOUNDS},
            'Missing/duplicated twelve-method, three-bound catalogue: ' + dataset,
        )
    _require(
        dt4d.get('draco_cases') == 18 and len(dt4d.get('draco_groups', [])) == 3,
        'Incomplete static Draco supplement',
    )
    for index, group in enumerate(dt4d['draco_groups']):
        _valid_group(group)
        rows.append(
            _row(
                'dt4d',
                'draco',
                group['epsilon_ratio'],
                group['complete_bytes'],
                group['raw_bytes'],
                group['rms_percent_D0'],
                group['max_over_epsilon'],
                group['verified_encode_seconds'],
                group['decode_seconds'],
                'D-static',
                SOURCES['dt4d'],
                f'draco_groups[{index}]: complete_bytes, rms_percent_D0, max_over_epsilon, verified_encode_seconds, decode_seconds',
            )
        )
    catalogue = {(r['dataset'], r['method_id'], r['epsilon_ratio']): r for r in rows}
    shipped, paired_control = {}, {}
    for index, group in enumerate(current['groups']):
        arm = group.get('arm')
        _require(arm in ('old', 'new'), 'Unexpected paired selector arm')
        _valid_group(group)
        dataset, ratio = group['corpus'], group['epsilon_ratio']
        _require(
            group['method'] == 'selector-four' and dataset in metadata, 'Unexpected shipped group'
        )
        reference = catalogue[dataset, 'selector-four', ratio]
        _require(
            group['complete_bytes'] == reference['complete_bytes']
            and group['rms_percent_D0'] == reference['rms_percent_D0']
            and group['max_over_epsilon'] == reference['max_over_epsilon']
            and group['raw_bytes'] == metadata[dataset]['raw_bytes']
            and group['visible_samples'] == metadata[dataset]['vertex_frames'],
            'Paired selector output or input scope differs from the catalogue selector',
        )
        row = _row(
            dataset,
            'selector-four',
            ratio,
            group['complete_bytes'],
            group['raw_bytes'],
            group['rms_percent_D0'],
            group['max_over_epsilon'],
            group['verified_encode_seconds'],
            group['decode_seconds'],
            'P-current',
            SOURCES['current'],
            f'studies[{current_index}].groups[{index}]: arm={arm}, complete_bytes, rms_percent_D0, max_over_epsilon, verified_encode_seconds, decode_seconds',
            role='shipped_current' if arm == 'new' else 'paired_control',
        )
        destination = shipped if arm == 'new' else paired_control
        _require((dataset, ratio) not in destination, 'Duplicated paired selector group')
        destination[dataset, ratio] = row
        rows.append(row)
    _require(
        set(shipped) == {(d, b) for d in metadata for b in BOUNDS}, 'Missing current shipped bound'
    )
    _require(set(paired_control) == set(shipped), 'Missing latest paired control bound')
    comparisons = []
    for dataset in metadata:
        for ratio in BOUNDS:
            candidate = catalogue[dataset, 'selector-four', ratio]
            authored = [catalogue[dataset, method, ratio] for method in AUTHORED]
            best = min(authored, key=lambda r: (r['complete_bytes'], r['method_id']))
            mdz = catalogue[dataset, 'mdz', ratio]
            comparisons.append(
                dict(
                    dataset=dataset,
                    epsilon_ratio=ratio,
                    cohort=candidate['cohort'],
                    baseline_method_id=best['method_id'],
                    frozen_selector_bytes=candidate['complete_bytes'],
                    best_authored_bytes=best['complete_bytes'],
                    fewer_bytes_percent=100
                    * (1 - candidate['complete_bytes'] / best['complete_bytes']),
                    encode_cost_ratio=candidate['encode_seconds'] / best['encode_seconds'],
                    decode_time_ratio=candidate['decode_seconds'] / best['decode_seconds'],
                    mdz_complete_bytes=mdz['complete_bytes'],
                    mdz_fewer_bytes_percent=100
                    * (1 - candidate['complete_bytes'] / mdz['complete_bytes']),
                    current_storage_identity_verified=shipped[dataset, ratio]['complete_bytes']
                    == candidate['complete_bytes'],
                    current_quality_identity_verified=True,
                    paired_control_encode_seconds=paired_control[dataset, ratio]['encode_seconds'],
                    paired_shipped_encode_seconds=shipped[dataset, ratio]['encode_seconds'],
                    paired_encode_speedup=paired_control[dataset, ratio]['encode_seconds']
                    / shipped[dataset, ratio]['encode_seconds'],
                    paired_encode_time_reduction_percent=100
                    * (
                        1
                        - shipped[dataset, ratio]['encode_seconds']
                        / paired_control[dataset, ratio]['encode_seconds']
                    ),
                    comparison_scope='Matched catalogue cohort and maximum-error ceiling; actual RMS is not matched. Current shipped latency is a separate cohort.',
                    exactness_scope='Both saved 72-case paired scopes report 36 exact old/new/historical pairs, including all repeated packet and decoded/frame fingerprints',
                )
            )
    return dict(
        schema=1,
        sources=sources,
        datasets=list(metadata.values()),
        rows=rows,
        comparisons=comparisons,
        cohorts={
            'C-cloth': 'Cloth performance-round full twelve-method catalogue, after execution improvements',
            'C-dt4d': 'Frozen DT4D full twelve-method primary catalogue',
            'P-current': 'Latest contemporaneously paired exact-selector round; current new arm',
            'D-static': 'Separate independent-frame static Draco supplement',
        },
        notes=[
            'Authored references are measured open-source engines; these rows do not establish coverage of every contemporary SOTA method.',
            'Do not use current shipped times with older catalogue baseline times as a contemporaneous speed comparison.',
            'The latest paired control is displayed separately from the earlier catalogue selector; only the paired control/current rows establish the latest execution speedup.',
            'Complete-storage identity joins current shipped outputs to the earlier catalogue, not their measurement dates.',
            'Draco is an intra-frame static-mesh reference and is not presented as a dynamic-mesh SOTA comparison.',
            'Different maximum-error ceilings and RMS distortion are separate quality criteria; no matched-RMS dominance is claimed.',
        ],
    )
