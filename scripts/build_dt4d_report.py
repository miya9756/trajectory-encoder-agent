#!/usr/bin/env python3
"""Render fresh-field and indexed-container evidence without reading geometry."""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'dt4d_unified_report', ROOT / 'scripts/build_unified_report.py'
)
U = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(U)
_CALIBRATION_INPUTS = U.frozen_config_inputs
LABELS = dict(U.LABELS, **{'native-auto': 'Native temporal, auto packing'})
SHORT = dict(
    U.SHORT,
    **{
        'native-auto': 'Native auto',
        'native-bitplanes': 'Native bitplanes',
        'mdz-combined': 'Morton+lattice/MDZ',
    },
)
LABELS['draco'] = 'Draco, per-frame meshes'
SHORT['draco'] = 'Draco per-frame'
SEQUENCES = {
    'sequence-whole': 'Whole sequence in one block',
    'sequence-b64': 'At most 64 frames per block',
}
CHOICES = {
    'MDZ': 'Direct MDZ',
    'ordering': 'Morton + MDZ',
    'model': 'Lattice + MDZ',
    'combined': 'Morton + lattice + MDZ',
}


def read_bounded(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 << 20:
        raise ValueError('Need bounded regular provenance metadata')
    return U.read(path)


def reference_config_inputs(study, protocol):
    """Retain build provenance under its own name; never call it calibration."""
    expected = protocol['methods_config_sha256']
    candidates = [Path(study) / 'methods.json']
    candidates.extend(
        Path(path) for path, value in protocol['evidence_sha256'].items() if value == expected
    )
    config = next(
        (
            p
            for p in candidates
            if p.is_file()
            and not p.is_symlink()
            and p.stat().st_size <= 2 << 20
            and U.digest(p) == expected
        ),
        None,
    )
    if config is None:
        raise ValueError('Need original or portable frozen author configuration')
    value = read_bounded(config)
    build = value.get('build_evidence_sha256')
    if build is None:
        return _CALIBRATION_INPUTS(study, protocol)
    if not isinstance(build, dict) or not build:
        raise ValueError('Frozen build provenance inventory is missing')
    entries = [('methods.json', config, expected, 'method configuration; no calibration')]
    seen = set()
    total = config.stat().st_size
    for name, digest in sorted(build.items()):
        if not U.sha256_value(digest) or protocol['evidence_sha256'].get(name) != digest:
            raise ValueError('Build provenance differs from the frozen evidence')
        portable = Path(study) / 'build-evidence' / f'{digest}.metadata'
        original = Path(name)
        found = next(
            (
                p
                for p in (portable, original)
                if p.is_file()
                and not p.is_symlink()
                and p.stat().st_size <= 2 << 20
                and U.digest(p) == digest
            ),
            None,
        )
        if found is None:
            raise ValueError('Need original or portable source/build/license metadata')
        if digest in seen:
            continue
        total += found.stat().st_size
        if total > U.MAX_METADATA_BYTES:
            raise MemoryError('Build provenance exceeds metadata cap')
        entries.append((f'build-evidence/{digest}.metadata', found, digest, name))
        seen.add(digest)
    return entries


# A report-local extension only: the historical validator and files are intact.
U.frozen_config_inputs = reference_config_inputs


def provenance(prepared):
    """Resolve original or portable metadata; never open any source array."""
    prepared = Path(prepared)
    manifest_path = prepared / 'manifest.json'
    manifest = read_bounded(manifest_path)
    frozen = prepared / 'frozen-plan.json'
    plan = read_bounded(frozen)
    if (
        U.digest(frozen) != manifest['frozen_plan_sha256']
        or plan.get('status') != 'frozen-before-geometry-decoding'
    ):
        raise ValueError('Frozen pre-geometry recipe identity changed')
    inventory = prepared / 'header-inventory.json'
    if not inventory.is_file():
        inventory = Path(plan['header_inventory']['path'])
    if U.digest(inventory) != plan['header_inventory']['sha256']:
        raise ValueError('Frozen header inventory changed')
    records = read_bounded(inventory)['records']
    rule = plan['recipe']['eligibility']
    mapping = plan['recipe']['animal_species_from_prefix']
    selected = []
    for group in ('animals', 'humanoids'):
        strata = {}
        for row in records:
            if (
                row['group'] != group
                or not rule['min_frames'] <= row['frames'] <= rule['max_frames']
                or not 1 <= row['vertices'] <= rule['max_vertices']
                or not 1 <= row['triangles'] <= rule['max_triangles']
                or row['vertices'] * row['frames'] > rule['max_vertex_frames']
                or row.get('exact_size') is not True
            ):
                continue
            prefix = row['id'].split('_', 1)[0]
            key = mapping[prefix] if group == 'animals' else prefix
            strata.setdefault(key, []).append(row)
        for key in sorted(strata)[:3]:
            selected.append(min(strata[key], key=lambda row: row['id']))
    if (
        [r['id'] for r in selected] != [r['id'] for r in plan['selected']]
        or len(selected) != 6
        or len(records) != plan['header_inventory']['records']
    ):
        raise ValueError('Pre-geometry lexical selection no longer follows its complete inventory')
    source = prepared / 'preparation-source.py'
    if not source.is_file():
        source = ROOT / 'benchmarks/dt4d_data.py'
    if U.digest(source) != manifest['preparation_source_sha256']:
        raise ValueError('Original preparation source bytes are unavailable')
    source_freeze = next(
        (
            path
            for path in (prepared / 'source-freeze.json', prepared.parent / 'source-freeze.json')
            if path.is_file()
        ),
        None,
    )
    if source_freeze is None:
        raise ValueError('Need the final pre-encoding source-freeze witness')
    read_bounded(source_freeze)
    entries = [
        ('manifest.json', manifest_path),
        ('frozen-plan.json', frozen),
        ('header-inventory.json', inventory),
        ('preparation-source.py', source),
        ('source-freeze.json', source_freeze),
    ]
    return manifest, plan, entries


def validate_source_freeze(primary, manifest, plan, entries, draco=None):
    paths = dict(entries)
    freeze = read_bounded(paths['source-freeze.json'])
    p = primary['protocol']
    if (
        freeze.get('schema') != 1
        or freeze.get('source_sha256') != p.get('source_sha256')
        or freeze.get('frozen_input_plan_sha256') != manifest['frozen_plan_sha256']
        or freeze.get('frozen_input_plan_sha256') != p.get('frozen_input_plan_sha256')
        or freeze.get('prepared_manifest_sha256') != U.digest(paths['manifest.json'])
        or freeze.get('prepared_manifest_sha256') != p.get('data_manifest_sha256')
        or freeze.get('methods_sha256') != plan['author_config']['sha256']
        or freeze.get('methods_sha256') != p.get('methods_config_sha256')
        or p.get('methods') != plan['methods']
        or freeze.get('cases') != {'primary': 216, 'indexed_sequence': 36, 'draco_supplement': 18}
        or not isinstance(freeze.get('heldout'), str)
        or not freeze['heldout']
    ):
        raise ValueError(
            'Pre-encoding source freeze differs from measured source/input/profile identities'
        )
    try:
        at = datetime.datetime.fromisoformat(freeze['at_utc'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Source freeze lacks a canonical UTC chronology') from error
    if at.utcoffset() != datetime.timedelta(0):
        raise ValueError('Source freeze chronology must be UTC')
    if (
        draco is not None
        and freeze.get('draco_config_sha256') != draco['protocol']['methods_config_sha256']
    ):
        raise ValueError('Source freeze differs from the measured Draco configuration')
    return dict(
        at_utc=freeze['at_utc'],
        heldout=freeze['heldout'],
        files=len(freeze['source_sha256']),
        sha256=U.digest(paths['source-freeze.json']),
        methods_configuration_sha256=freeze['methods_sha256'],
        method_definitions_sha256=U.identity(p['methods']),
    )


def validate_primary(report, manifest, plan):
    U.validate(report)
    p = report['protocol']
    if (
        len(report['rows']) != 216
        or p.get('methods') != plan['methods']
        or p.get('ratios') != plan['ratios']
        or p.get('repeats') != plan['repeats']
        or p.get('limits') != plan['limits']
        or p.get('samples') != manifest['samples']
        or p.get('frozen_input_plan_sha256') != manifest['frozen_plan_sha256']
        or p.get('pre_geometry_selection') != plan['recipe']
        or p.get('source_preparation_code_sha256') != manifest['preparation_source_sha256']
    ):
        raise ValueError('Fresh primary differs from its pre-geometry input/profile freeze')


def validate_sequence(report, primary, study):
    U.validate(report)
    p = report['protocol']
    before = primary['protocol']
    expected = {
        'sequence-whole': dict(
            module='trajectory_agent.mesh_sequence',
            codec='mdz-selector',
            block_frames='complete-source-T',
        ),
        'sequence-b64': dict(
            module='trajectory_agent.mesh_sequence', codec='mdz-selector', block_frames=64
        ),
    }
    for field in (
        'samples',
        'ratios',
        'repeats',
        'limits',
        'hardware',
        'source_sha256',
        'data_manifest_sha256',
        'methods_config_sha256',
    ):
        if p.get(field) != before.get(field):
            raise ValueError('Sequence comparison changed ' + field)
    if (
        p.get('methods') != expected
        or p.get('authors') != {'mdz': before['authors']['mdz']}
        or p.get('primary_report_sha256') != U.digest(Path(study) / 'report.json')
    ):
        raise ValueError('Sequence comparison changed its codec or frozen complete primary')


def validate_draco(report, primary, study):
    U.validate(report)
    p = report['protocol']
    before = primary['protocol']
    for field in (
        'samples',
        'ratios',
        'repeats',
        'limits',
        'hardware',
        'source_sha256',
        'data_manifest_sha256',
        'timing_contract',
    ):
        if p.get(field) != before.get(field):
            raise ValueError('Draco supplement changed ' + field)
    if (
        p.get('methods')
        != {
            'draco': dict(
                module='benchmarks.draco_reference', author='draco', profile='mesh-id-qbound'
            )
        }
        or len(report['rows']) != 18
        or p.get('primary_expected_cases') != 216
        or p.get('supplement_expected_cases') != 18
        or p.get('primary_report_sha256') != U.digest(Path(study) / 'report.json')
        or set(p.get('authors', {})) != {'draco'}
    ):
        raise ValueError(
            'Draco supplement changed its declared per-frame profile or primary provenance'
        )


def certify_frames(report, study):
    """The common validator certifies full decodes; certify added seek fields too."""
    samples = {s['id']: s for s in report['protocol']['samples']}
    repeats = report['protocol']['repeats']
    for row in report['rows']:
        if row['status'] != 'pass':
            continue
        folder = U.phase_folder(study, row, 'decode', report)
        actual = U.read(folder / 'result.json')
        supervised = U.read(folder / 'row.json')
        queries = row.get('frame_queries')
        if (
            not isinstance(queries, list)
            or actual.get('frame_queries') != queries
            or supervised.get('frame_queries') != queries
        ):
            raise ValueError('Merged indexed-frame timings differ from raw supervised witnesses')
        extra = row.get('extra_audit_decode')
        if (
            not isinstance(extra, dict)
            or actual.get('extra_audit_decode') != extra
            or supervised.get('extra_audit_decode') != extra
            or not U.finite(extra.get('seconds'), positive=True)
            or extra.get('decoded_sha256') != row['warmup_decoded_sha256']
        ):
            raise ValueError(
                'Extra post-seek audit reconstruction lacks its raw untimed identity/cost certificate'
            )
        t = samples[row['sample_id']]['shape'][1]
        expected = [0, t // 4, t // 2, 3 * t // 4, t - 1]
        if [q.get('frame') for q in queries] != expected or report['protocol'].get(
            'frame_queries', {}
        ).get(row['sample_id']) != expected:
            raise ValueError('Indexed-frame queries differ from the frozen recipe')
        for query in queries:
            digest = query.get('expected_full_decode_frame_sha256')
            values = query.get('repetitions', [])
            if (
                not U.sha256_value(digest)
                or not U.finite(query.get('untimed_warmup_seconds'), positive=True)
                or len(values) != repeats
                or any(
                    not U.finite(v.get('frame_seconds'), positive=True)
                    or v.get('frame_sha256') != digest
                    for v in values
                )
            ):
                raise ValueError(
                    'Indexed frames lack complete timing/full-decode identity certificates'
                )


def certify_metrics(report, study):
    """Choice/attempt details must be the first raw encoder result, too."""
    for row in report['rows']:
        if row['status'] != 'pass':
            continue
        folder = U.phase_folder(study, row, 'encode', report)
        actual = U.read(folder / 'result.json')
        supervised = U.read(folder / 'row.json')
        if actual.get('metrics') != row.get('metrics') or supervised.get('metrics') != row.get(
            'metrics'
        ):
            raise ValueError('Merged encoder choice metrics differ from raw supervised witnesses')


def frame_groups(report):
    result = []
    for method in report['protocol']['methods']:
        for ratio in report['protocol']['ratios']:
            rows = [
                r for r in report['rows'] if r['method'] == method and r['epsilon_ratio'] == ratio
            ]
            complete = len(rows) == 6 and all(r['status'] == 'pass' for r in rows)
            values = (
                [q['repetitions'] for row in rows for q in row.get('frame_queries', [])]
                if complete
                else []
            )
            timing = (
                dict(
                    mean_milliseconds=1000
                    * sum(statistics.median(v['frame_seconds'] for v in q) for q in values)
                    / len(values),
                    minimum_envelope_mean_milliseconds=1000
                    * sum(min(v['frame_seconds'] for v in q) for q in values)
                    / len(values),
                    maximum_envelope_mean_milliseconds=1000
                    * sum(max(v['frame_seconds'] for v in q) for q in values)
                    / len(values),
                    queries=len(values),
                    statistic='Mean of 30 per-query medians; envelopes average the corresponding observed minima/maxima',
                )
                if len(values) == 30
                else None
            )
            result.append(
                dict(
                    method=method,
                    epsilon_ratio=ratio,
                    comparison_complete=complete and timing is not None,
                    frame=timing,
                )
            )
    return result


def catalogue_envelope(report):
    """Descriptive storage only; never substitute winner latency for search cost."""
    samples, methods, ratios, _ = U.validate(report)
    if len(methods) != 12 or 'selector-four' not in methods:
        raise ValueError('Expanded envelope requires the complete twelve-method primary catalogue')
    by = {(r['method'], r['sample_id'], r['epsilon_ratio']): r for r in report['rows']}
    cases = []
    groups = []
    for ratio in ratios:
        local = []
        for sample in samples:
            rows = [by[m, sample, ratio] for m in methods]
            passed = [r for r in rows if r['status'] == 'pass']
            minimum = min((r['complete_bytes'] for r in passed), default=None)
            winners = sorted(r['method'] for r in passed if r['complete_bytes'] == minimum)
            selector = by['selector-four', sample, ratio]
            size = selector['complete_bytes'] if selector['status'] == 'pass' else None
            regret = size - minimum if size is not None and minimum is not None else None
            record = dict(
                sample_id=sample,
                epsilon_ratio=ratio,
                declared_methods=len(methods),
                attempted_methods=len(rows),
                passing_methods=[r['method'] for r in passed],
                failed_methods=[r['method'] for r in rows if r['status'] != 'pass'],
                missing_methods=[],
                best_passing_methods=winners,
                best_passing_complete_bytes=minimum,
                selector_status=selector['status'],
                selector_complete_bytes=size,
                selector_selected_label=selector.get(
                    'selected_label', selector.get('metrics', {}).get('selected_label', 'unknown')
                ),
                selector_byte_regret=regret,
                selector_byte_regret_percent=100 * regret / minimum if regret is not None else None,
            )
            cases.append(record)
            local.append(record)
        envelope_complete = all(r['best_passing_complete_bytes'] is not None for r in local)
        selector_complete = all(r['selector_status'] == 'pass' for r in local)
        envelope = (
            sum(r['best_passing_complete_bytes'] for r in local) if envelope_complete else None
        )
        selected = sum(r['selector_complete_bytes'] for r in local) if selector_complete else None
        regret = selected - envelope if selected is not None and envelope is not None else None
        winners = {}
        for row in local:
            if row['best_passing_methods']:
                method = row['best_passing_methods'][0]
                winners[method] = winners.get(method, 0) + 1
        groups.append(
            dict(
                epsilon_ratio=ratio,
                envelope_complete=envelope_complete,
                selector_comparison_complete=selector_complete and envelope_complete,
                selector_passing_fields=sum(r['selector_status'] == 'pass' for r in local),
                fields=len(local),
                best_passing_complete_bytes=envelope,
                selector_complete_bytes=selected,
                selector_byte_regret=regret,
                selector_byte_regret_percent=100 * regret / envelope
                if regret is not None
                else None,
                attempted_method_cases=sum(r['attempted_methods'] for r in local),
                passing_method_cases=sum(len(r['passing_methods']) for r in local),
                failed_method_cases=sum(len(r['failed_methods']) for r in local),
                missing_method_cases=0,
                representative_winner_counts=winners,
                tie_rule='Alphabetically first tied method for counts; every tie is retained per case',
            )
        )
    return dict(
        scope='Post hoc finite lower envelope of passing first packets among the twelve primary measured methods, including selector-four; not an implemented selector, free search, optimized RD frontier or test of the generic streaming agent',
        methods=list(methods),
        groups=groups,
        cases=cases,
        absence_policy='A missing planned row rejects the complete report; failed rows have null bytes and cannot win; no envelope latency is assigned',
    )


def summarize(primary, sequence, manifest, plan, draco=None):
    groups = U.aggregate(primary)
    file_groups = U.aggregate(sequence)
    frames = frame_groups(sequence)
    frame_map = {(r['method'], r['epsilon_ratio']): r for r in frames}
    for row in file_groups:
        row['indexed_frame'] = frame_map[row['method'], row['epsilon_ratio']]['frame']
    primary_summary = U.summarize(primary)
    primary_summary['scope'] = primary['protocol']['scope']
    choices = []
    for group in file_groups:
        rows = [
            r
            for r in sequence['rows']
            if r['method'] == group['method'] and r['epsilon_ratio'] == group['epsilon_ratio']
        ]
        counts = {}
        available = all(
            r['status'] == 'pass'
            and isinstance(r.get('metrics', {}).get('selection', {}).get('selected_counts'), dict)
            for r in rows
        )
        if available:
            for row in rows:
                for label, count in row['metrics']['selection']['selected_counts'].items():
                    counts[label] = counts.get(label, 0) + count
        choices.append(
            dict(
                method=group['method'],
                epsilon_ratio=group['epsilon_ratio'],
                available=available,
                selected_block_counts=counts if available else None,
                scope='First timed public file encode per field; not all repetitions',
            )
        )
    modes = {}
    if draco:
        for row in draco['rows']:
            if row['status'] != 'pass':
                continue
            ratio = str(row['epsilon_ratio'])
            counts = modes.setdefault(ratio, {})
            for frame in row.get('metrics', {}).get('quantization_frames', []):
                mode = frame.get('mode', 'unknown')
                counts[mode] = counts.get(mode, 0) + 1
    return dict(
        schema=1,
        scope=primary['protocol']['scope'],
        primary=primary_summary,
        catalogue_envelope=catalogue_envelope(primary),
        primary_groups=groups,
        sequence_groups=file_groups,
        sequence_choices=choices,
        sequence_cases=len(sequence['rows']),
        input_manifest_sha256=primary['protocol']['data_manifest_sha256'],
        frozen_plan_sha256=manifest['frozen_plan_sha256'],
        selected=plan['selected'],
        source_recipe=plan['recipe'],
        dataset=plan['dataset'],
        source_anime_bytes=sum(r['source_bytes'] for r in plan['selected']),
        raw_geometry_bytes=sum(r['raw_geometry_bytes'] for r in manifest['samples']),
        raw_coordinate_bytes=sum(r['shape'][0] * r['shape'][1] * 12 for r in manifest['samples']),
        vertex_frames=sum(r['shape'][0] * r['shape'][1] for r in manifest['samples']),
        primary_cases=len(primary['rows']),
        primary_all_passed=primary['all_cases_passed'],
        sequence_all_passed=sequence['all_cases_passed'],
        separate_timing_boundaries=True,
        limits=primary['protocol']['limits'],
        hardware=primary['protocol']['hardware'],
        draco_groups=U.aggregate(draco) if draco else [],
        draco_cases=len(draco['rows']) if draco else 0,
        draco_author=draco['protocol']['authors']['draco'] if draco else None,
        draco_first_call_frame_modes=modes,
    )


def compact_summary(summary):
    def time(row, key):
        return row[key]['median'] if row[key] else None

    result = dict(
        schema=1,
        scope=summary['scope'],
        primary_cases=summary['primary_cases'],
        sequence_cases=summary['sequence_cases'],
        frozen_plan_sha256=summary['frozen_plan_sha256'],
        middle_bound=[
            dict(
                method=r['method'],
                bytes=r['complete_bytes'],
                rms_percent_D0=r['rms_percent_D0'],
                max_over_epsilon=r['max_over_epsilon'],
                encode_seconds=time(r, 'verified_encode_seconds'),
                decode_seconds=time(r, 'decode_seconds'),
            )
            for r in summary['primary_groups']
            if r['epsilon_ratio'] == 0.0005
        ],
        indexed_container=[
            dict(
                method=r['method'],
                bytes=r['complete_bytes'],
                encode_seconds=time(r, 'verified_encode_seconds'),
                decode_seconds=time(r, 'decode_seconds'),
                mean_query_ms=r['indexed_frame']['mean_milliseconds']
                if r['indexed_frame']
                else None,
            )
            for r in summary['sequence_groups']
            if r['epsilon_ratio'] == 0.0005
        ],
        draco_supplement=[
            dict(
                epsilon_ratio=r['epsilon_ratio'],
                bytes=r['complete_bytes'],
                rms_percent_D0=r['rms_percent_D0'],
                max_over_epsilon=r['max_over_epsilon'],
                encode_seconds=time(r, 'verified_encode_seconds'),
                decode_seconds=time(r, 'decode_seconds'),
            )
            for r in summary.get('draco_groups', [])
        ],
        primary_catalogue_envelope=summary['catalogue_envelope']['groups'],
        timing_note='Indexed-container wrapper/file timings and unified in-memory API timings have different charged work; compare within each table',
        details='summary.json',
        report='README.md',
        evidence='evidence/manifest.json',
    )
    if len(json.dumps(result, indent=2).encode()) > 12 << 10:
        raise MemoryError('Fresh discovery summary exceeds 12 KiB')
    return result


def n(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def seconds(value):
    return (
        '—'
        if value is None
        else f"{value['median']:.3f} [{value['minimum']:.3f}, {value['maximum']:.3f}]"
    )


def primary_table(rows, *, show_bound=False):
    prefix = ' ε / D0 |' if show_bound else ''
    lines = [
        '|'
        + prefix
        + ' Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |',
        '|'
        + (' ---: |' if show_bound else '')
        + ' --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in rows:
        lines.append(
            '| '
            + ' | '.join(
                ((f"{100*r['epsilon_ratio']:.2f}%",) if show_bound else ())
                + (
                    (
                        '**★ Shipped selector**'
                        if r['method'] == 'selector-four'
                        else LABELS.get(r['method'], r['method'])
                    ),
                    n(r['complete_bytes'] / 1e6 if r['complete_bytes'] else None),
                    n(r['raw_to_complete_ratio'], 2) + '×'
                    if r['raw_to_complete_ratio'] is not None
                    else '—',
                    n(r['rms_percent_D0'], 5),
                    n(r['max_over_epsilon']),
                    seconds(r['verified_encode_seconds']),
                    seconds(r['decode_seconds']),
                    f"{r['passing_clips']}/{r['expected_clips']}",
                )
            )
            + ' |'
        )
    return '\n'.join(lines)


def markdown(summary):
    middle = [r for r in summary['primary_groups'] if r['epsilon_ratio'] == 0.0005]
    selector = next(r for r in middle if r['method'] == 'selector-four')
    joint = next(r for r in middle if r['method'] == 'mdz-combined')
    lines = [
        '# Fresh animation meshes and indexed temporal blocks',
        '',
        '![Fresh-field rate, distortion, encoding, decoding and indexed-frame access](figures/mesh-sequences.png)',
        '',
        '**★ Shipped selector** identifies the four-way MDZ policy family. This page retains its frozen pre-pruning timings; '
        'the [current shipped implementation and paired timings](../../cookbook/report.md#evidence) preserve the same winning packets.',
        '',
        'The primary input/profile recipe was frozen before any source coordinates were decoded: three animal species and three humanoid subjects, '
        f"**{summary['vertex_frames']:,} original vertex–frame positions**, every original vertex and every source frame. "
        'All twelve prior profiles transfer unchanged from the cloth study. These fields were fresh to this compression evaluation at selection time; '
        'they become known development data after this frozen evaluation.',
        '',
        '[Self-contained HTML](report.html) · [metadata](summary.json) · [evidence](evidence/manifest.json) · '
        '[reproduction](../../cookbook/report.md#evidence) · [indexed file format and CLI](../../cookbook/report.md#mesh-sequences)',
        '',
        '## Frozen twelve-method evaluation',
        '',
        f"The primary contains {summary['primary_cases']} complete method/clip/bound cases. "
        f"Its uncompressed complete geometry is {summary['raw_geometry_bytes']/1e6:.3f} MB, including {summary['raw_coordinate_bytes']/1e6:.3f} MB of dense XYZ; "
        f"the original `.anime` files total {summary['source_anime_bytes']/1e6:.3f} MB. "
        'The complete-geometry denominator includes float32 positions, the exact canonical clock and original uint32 topology.',
        '',
    ]
    if selector['comparison_complete'] and joint['comparison_complete']:
        lines += [
            f"At `epsilon/D0 = 0.0005`, the frozen four-way selector stores **{selector['complete_bytes']/1e6:.3f} MB** "
            f"({selector['raw_to_complete_ratio']:.2f}× complete raw geometry/archive; {summary['raw_coordinate_bytes']/selector['complete_bytes']:.2f}× dense XYZ/archive); "
            f"the fixed Morton+lattice+MDZ profile stores {joint['complete_bytes']/1e6:.3f} MB. "
            f"Verified encoding sums {selector['verified_encode_seconds']['median']:.3f} s for selection and {joint['verified_encode_seconds']['median']:.3f} s for that fixed profile. "
            'Selection time charges every attempted branch and its acceptance work.',
            '',
        ]
    fixed = [r for r in middle if r['method'] != 'selector-four' and r['comparison_complete']]
    if selector['comparison_complete'] and fixed:
        best = min(fixed, key=lambda r: r['complete_bytes'])
        saved = 100 * (1 - selector['complete_bytes'] / best['complete_bytes'])
        cost = (
            selector['verified_encode_seconds']['median']
            / best['verified_encode_seconds']['median']
        )
        storage = (
            f'{saved:.2f}% fewer stored bytes' if saved >= 0 else f'{-saved:.2f}% more stored bytes'
        )
        lines += [
            f"The strongest single fixed primary profile in hindsight here is {SHORT.get(best['method'],best['method'])}. "
            f"The live selector uses {cost:.2f}× its verified encoding time for {storage}. "
            'This is a measured storage/search-cost tradeoff, not free codec discovery.',
            '',
        ]
    broad = next(
        row for row in summary['catalogue_envelope']['groups'] if row['epsilon_ratio'] == 0.0005
    )
    if broad['selector_comparison_complete']:
        lines += [
            f"The post hoc envelope of passing first packets across the twelve primary methods is {broad['best_passing_complete_bytes']/1e6:.3f} MB at this bound. "
            f"The four-way selector's storage excess is **{broad['selector_byte_regret']:,} bytes ({broad['selector_byte_regret_percent']:.2f}%)**. "
            'This broader envelope describes the measured catalogue; the live selector covers four MDZ branches.',
            '',
        ]
    lines += [
        primary_table(middle),
        '',
        'These encoder timers enclose the complete public in-memory API, then a common fresh decode/original-source audit. '
        'Full decoders run in separate processes: one untimed full decode, three timed decodes, and only then original source loading/auditing. '
        'Times sum six per-clip medians; brackets sum the minima/maxima of three local repetitions and are not confidence intervals. '
        'The first encoding packet supplies storage and distortion. The selector is a finite measured four-way policy, not an external language-model call.',
        '',
        '| ε / D0 | First-packet selections across six fields | Selector MB | Best fixed branch MB | Selector minus four-branch envelope, bytes |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for row in summary['primary']['selector']:
        chosen = '; '.join(
            f'{CHOICES.get(label,label)}: {count}'
            for label, count in sorted(row['selected_labels'].items())
        )
        lines.append(
            '| '
            + ' | '.join(
                (
                    f"{100*row['epsilon_ratio']:.2f}%",
                    chosen,
                    n(
                        row['selector_complete_bytes'] / 1e6
                        if row['selector_complete_bytes']
                        else None
                    ),
                    n(
                        row['best_single_fixed_bytes'] / 1e6
                        if row['best_single_fixed_bytes']
                        else None
                    ),
                    str(row['selector_minus_oracle_bytes'])
                    if row['selector_minus_oracle_bytes'] is not None
                    else '—',
                )
            )
            + ' |'
        )
    lines += [
        '',
        'The best fixed branch and per-case minimum above are descriptive outcomes of separately measured direct, lattice, Morton and joint MDZ branches. '
        'They are not precomputed choices supplied to the live selector, and a hindsight winner is not a newly frozen deployment policy. '
        'Counts describe the six first packets; outer candidate rows do not count every numerical subtrial.',
        '',
        '## Scope of the four-way selector',
        '',
        'The live selector covers four MDZ branches. Native temporal and the other primary methods can win outside that catalogue. '
        'The following **post hoc finite measured envelope** takes the smallest passing first packet for each field/bound among all twelve primary methods. '
        'It is a descriptive storage comparison, not an implemented twelve-way selector or a source of free encoding/search time. '
        'It does not test the separate generic streaming agent.',
        '',
        '| ε / D0 | Selector MB | Best passing measured MB | Selector extra bytes (%) | Passing method-cases | Selector fields passed |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    labels = {}
    for row in summary['primary']['selector']:
        for label, count in row['selected_labels'].items():
            labels[label] = labels.get(label, 0) + count
    if (
        labels
        and set(labels) <= {'MDZ', 'ordering'}
        and all(g['selector_comparison_complete'] for g in summary['catalogue_envelope']['groups'])
    ):
        at = next(i for i, text in enumerate(lines) if text == '## Scope of the four-way selector')
        lines[at:at] = [
            f"Across all {sum(labels.values())} first packets, the unchanged policy selected Direct MDZ {labels.get('MDZ',0)} times "
            f"and Morton + MDZ {labels.get('ordering',0)} times. Neither lattice branch was selected on this finite grid. "
            'This records transfer of the frozen policy to new motion; it does not prune or retune its catalogue.',
            '',
        ]
    for row in summary['catalogue_envelope']['groups']:
        extra = (
            f"{row['selector_byte_regret']:,} ({row['selector_byte_regret_percent']:.2f}%)"
            if row['selector_byte_regret'] is not None
            else '—'
        )
        lines.append(
            '| '
            + ' | '.join(
                (
                    f"{100*row['epsilon_ratio']:.2f}%",
                    n(
                        row['selector_complete_bytes'] / 1e6
                        if row['selector_complete_bytes']
                        else None
                    ),
                    n(
                        row['best_passing_complete_bytes'] / 1e6
                        if row['best_passing_complete_bytes']
                        else None
                    ),
                    extra,
                    f"{row['passing_method_cases']}/{row['attempted_method_cases']}",
                    f"{row['selector_passing_fields']}/{row['fields']}",
                )
            )
            + ' |'
        )
    lines += [
        '',
        'Storage regret is `selector bytes − best passing measured bytes`, divided by envelope bytes for the percentage. '
        'Pooled regret compares the two complete six-field byte sums. Failed candidates are excluded from minima with null bytes and remain listed in per-case metadata; '
        'any absent planned case rejects a completed report. The envelope has no assigned encoding time. '
        'The separate Draco supplement is outside this twelve-method envelope.',
        '',
        '| Field at the middle bound | Selected MDZ branch | Selector bytes | Best passing measured method(s) | Best bytes | Selector extra bytes (%) | Passing methods |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: |',
    ]
    for row in summary['catalogue_envelope']['cases']:
        if row['epsilon_ratio'] != 0.0005:
            continue
        extra = (
            f"{row['selector_byte_regret']:,} ({row['selector_byte_regret_percent']:.2f}%)"
            if row['selector_byte_regret'] is not None
            else '—'
        )
        winners = ', '.join(SHORT.get(m, m) for m in row['best_passing_methods']) or '—'
        raw_label = row['selector_selected_label'] if row['selector_status'] == 'pass' else 'failed'
        label = CHOICES.get(raw_label, raw_label)
        lines.append(
            '| '
            + ' | '.join(
                (
                    f"`{row['sample_id']}`",
                    f"`{label}`",
                    str(row['selector_complete_bytes'])
                    if row['selector_complete_bytes'] is not None
                    else '—',
                    winners,
                    str(row['best_passing_complete_bytes'])
                    if row['best_passing_complete_bytes'] is not None
                    else '—',
                    extra,
                    f"{len(row['passing_methods'])}/{row['declared_methods']}",
                )
            )
            + ' |'
        )
    lines.append('')
    if summary.get('draco_groups'):
        lines += [
            '## Static-mesh codec supplement',
            '',
            f"A separate **{summary['draco_cases']}-case** supplement runs official Draco 1.5.9 on independent frame meshes. "
            'Its topology-only mode rule uses EdgeBreaker when every original vertex is face-referenced, and Sequential when isolated original vertices exist. '
            'An explicit uint32 vertex-ID attribute preserves every original row identity. Repeated decoded IDs are allowed only with bitwise-identical XYZ and complete original-ID coverage. '
            'The native oriented triangle multiset is checked, preserving winding and duplicate counts; the wrapper returns the exact original face order from its lossless global topology. '
            'The native transport is `DRAMSH02`, and its mode is recorded explicitly. '
            'Every native frame stream, repeated connectivity, ID attribute and required wrapper byte is charged. '
            'For each frame, `R` is the largest float32 coordinate extent (1 for a constant frame). '
            'The frozen starting precision is `q0 = clamp(ceil(log2(1 + sqrt(3) R / (2 epsilon))), 1, 30)`; '
            'there are at most three total attempts at `q0`, `q0+1`, `q0+2`, capped at 30. '
            'The first fresh float32 Euclidean audit pass is accepted; otherwise the complete field fails. '
            'The starting rule uses the ideal nearest-cell bound; the native float32 audit decides acceptance. '
            'This bounded upward search is not an optimized Draco rate–distortion envelope. '
            'Every precision attempt remains inside accepted encoding latency. '
            'This is an intra-frame mesh baseline; it does not exploit temporal coherence and is not presented as dynamic-mesh state of the art. '
            '[Pinned official Draco source](https://github.com/google/draco/tree/554628821c3448319d7d4ae48db170b8c63e1aaf).',
            '',
            primary_table(summary['draco_groups'], show_bound=True),
            '',
            'All three rows use the same original field set and global-D0 error ceilings as the primary. '
            'Their actual audited RMS values are reported; equal maximum-error ceilings do not imply equal measured distortion. '
            'The twelve-method predeclaration remains unchanged, and the supplement has its own configuration, decoder pin and raw phase evidence.',
            '',
        ]
        modes = summary.get('draco_first_call_frame_modes', {}).get(str(0.0005), {})
        if modes:
            lines += [
                'First-call native frame records at the middle bound: '
                + ', '.join(f'{key}: {count}' for key, count in sorted(modes.items()))
                + '. The isolated-vertex fallback is covered by native fixtures; its presence in the codec does not imply it was exercised by these fresh meshes.',
                '',
            ]
    lines += [
        '## Real indexed-container comparison',
        '',
        'Both policies call the same public `compress_file` implementation: either one complete source-length block or at most 64 frames per block. '
        'Both pay source-file hashes, bounded window reads, final publication, complete container metadata and acceptance checks, followed by a common fresh full-file decode/source audit. '
        '**These file-wrapper times have a different boundary from the in-memory table above.** Block fitting can change decoded geometry; both reconstructions must independently satisfy the same whole-sequence error ceiling.',
        '',
        '| ε / D0 | Block policy | Entire file MB | RMS / D0 (%) | max / ε | Verified file encode s | Full file decode s | Indexed frame ms | Pass |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['sequence_groups']:
        lines.append(
            '| '
            + ' | '.join(
                (
                    f"{100*row['epsilon_ratio']:.2f}%",
                    SEQUENCES[row['method']],
                    n(row['complete_bytes'] / 1e6 if row['complete_bytes'] else None),
                    n(row['rms_percent_D0'], 5),
                    n(row['max_over_epsilon']),
                    seconds(row['verified_encode_seconds']),
                    seconds(row['decode_seconds']),
                    n(row['indexed_frame']['mean_milliseconds'] if row['indexed_frame'] else None),
                    f"{row['passing_clips']}/{row['expected_clips']}",
                )
            )
            + ' |'
        )
    indexed = {
        row['method']: row for row in summary['sequence_groups'] if row['epsilon_ratio'] == 0.0005
    }
    whole = indexed.get('sequence-whole')
    blocked = indexed.get('sequence-b64')
    if whole and blocked and whole['comparison_complete'] and blocked['comparison_complete']:
        size_change = 100 * (blocked['complete_bytes'] / whole['complete_bytes'] - 1)
        encode_change = 100 * (
            blocked['verified_encode_seconds']['median']
            / whole['verified_encode_seconds']['median']
            - 1
        )
        decode_change = 100 * (
            blocked['decode_seconds']['median'] / whole['decode_seconds']['median'] - 1
        )
        first = whole['indexed_frame']['mean_milliseconds']
        second = blocked['indexed_frame']['mean_milliseconds']
        lines += [
            '',
            f"At the middle bound, 64-frame blocks change complete file storage by {size_change:+.2f}%, verified file encoding time by {encode_change:+.2f}%, "
            f"and full file decoding time by {decode_change:+.2f}%. Mean indexed-frame latency changes from {first:.3f} ms to {second:.3f} ms ({first/second:.2f}× faster). "
            'On these short 60–164-frame sources, the measured benefit is modest local frame access with bounded block residency; the storage and full-reconstruction costs remain visible.',
            '',
        ]
    lines += [
        '',
        '| First-call block choices at the middle bound | Chosen blocks |',
        '| --- | --- |',
    ]
    for row in summary.get('sequence_choices', []):
        if row['epsilon_ratio'] != 0.0005:
            continue
        counts = row['selected_block_counts']
        shown = (
            '; '.join(
                f'{CHOICES.get(label,label)}: {count}' for label, count in sorted(counts.items())
            )
            if counts is not None
            else 'unknown'
        )
        lines.append(f"| {SEQUENCES[row['method']]} | {shown} |")
    local = next(
        (
            row
            for row in summary.get('sequence_choices', [])
            if row['method'] == 'sequence-b64' and row['epsilon_ratio'] == 0.0005
        ),
        None,
    )
    if (
        local
        and local['selected_block_counts']
        and local['selected_block_counts'].get('model', 0) > 0
        and all(
            not r['selected_labels'].get('model') and not r['selected_labels'].get('combined')
            for r in summary['primary']['selector']
        )
    ):
        lines += [
            '',
            'The lattice branch can win individual 64-frame windows even though it did not win a whole-field first packet in the primary grid. '
            'The frozen selector is unchanged; these counts describe different admitted source windows.',
            '',
        ]
    lines += [
        '',
        'Indexed-frame times include a fresh reader/index, the selected block read/decode, and extraction of one original frame. '
        'Queries are the original first, quarter, middle, three-quarter and last frame of each clip. Each has an untimed warmup and three timed repetitions; '
        'the table averages the 30 per-query medians. Every returned frame hash must match the corresponding complete reconstruction. '
        'No full reconstruction is retained during seeking. After every timer has finished, one additional untimed full decode is fingerprint-checked and then audited against newly loaded original arrays. '
        'That extra decode is recorded and charged to whole worker resources, rather than decoder/frame timers. '
        'This is warmed local file access, not cold storage, network or browser latency.',
        '',
        'The entire output file is charged, including outer headers/checksums, block index, global clock/topology and all nested payload side information. '
        'Every block receives the same epsilon derived from the **complete original first-frame D0**. There is no per-block renormalization, source subsampling or dropped coverage. '
        'For a source shorter than 64 frames, both policies contain one block, which remains part of the comparison.',
        '',
        '## Input provenance and interpretation',
        '',
        'DeformingThings4D contains synthetic rigged animation meshes with persistent original vertex indices; these are not registered real scans. '
        'Preparation uses float32 initial coordinates plus each independent float32 displacement from that base, preserving original vertex/face order and winding. '
        'The `.anime` format stores no physical clock or frame rate; this study declares exact float64 frame indices `0…T−1` and makes no physical-fps claim.',
        '',
        '| Stratum | Complete animation | Frames | Vertices | Triangles |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for row in summary['selected']:
        lines.append(
            f"| {row['group']}/{row['stratum']} | `{row['id']}` | {row['frames']} | {row['vertices']} | {row['triangles']} |"
        )
    lines += [
        '',
        'Eligibility uses only headers: 60–240 frames, at most 8,192 vertices, 16,384 triangles and 1,048,576 vertex–frames, plus exact file length. '
        'Sorting is case-sensitive Unicode code-point order. Select the first three eligible animal species and human subjects, then the first eligible animation per stratum. '
        'The complete header inventory, explicit species mapping, selected source hashes, frozen profiles and preparation source are preserved in the evidence. '
        'The original local download session/version is unavailable; the exact local `.anime` SHA-256 identities define this study.',
        '',
        '[Dataset and format](https://github.com/rabbityl/DeformingThings4D) · '
        '[official renderer](https://github.com/rabbityl/DeformingThings4D/blob/main/code/anime_renderer.py) · '
        '[research/education terms](https://docs.google.com/forms/d/e/1FAIpQLSckMLPBO8HB8gJsIXFQHtYVQaTPTdd-rZQzyr9LIIkHA515Sg/viewform). '
        'Dataset attribution: Li et al., *4DComplete: Non-Rigid Motion Estimation Beyond the Observable Surface*, ICCV 2021. '
        'Raw animation/array/archive data stays outside the repository.',
        '',
    ]
    freeze = summary.get('source_freeze')
    if freeze:
        lines += [
            f"The preserved final source freeze is dated `{freeze['at_utc']}` and binds {freeze['files']} Python source files, "
            'the prepared manifest, input/profile recipe and admitted Draco configuration. '
            'It records that no real encoder had run on any of these six fields before this freeze. '
            'The renderer checks those source/input/configuration identities against the measured studies.',
            '',
        ]
    lines += ['## All primary error ceilings', '']
    for ratio in summary['primary']['ratios']:
        lines += [
            f"### epsilon / D0 = {100*ratio:.2f}%",
            '',
            primary_table([r for r in summary['primary_groups'] if r['epsilon_ratio'] == ratio]),
            '',
        ]
    lines += [
        '## Limits and attribution',
        '',
        'Each study runs serially with one CPU/thread, 256 MiB numerical workspace, 768 MiB worker/author address-space limits and a 1,920 MiB declared combined ceiling. '
        'Phases retain 90-second CPU/wall caps; each study retains a 2,700-second deadline, 1 GiB output cap and 272 MiB phase reserve. '
        'Caps are not observed simultaneous RSS. Failures and unknown process costs remain visible and cannot create winning partial sizes.',
        '',
        'Six bounded fixed-topology fields do not establish million-track throughput or broad application generalization. '
        'Source-frame position bounds do not certify intermediate-time motion, derivatives, collisions or topology quality. '
        'Whole-field native temporal profiles still use greedy fitting; this experiment adds no full-field discrete-DP effectiveness claim. '
        'No specialist time-varying-topology codec is presented as an identity-preserving matched baseline.',
        '',
        'MDZ, HRTC, PFPL, SPERR and Mix-Piece retain their authored numerical cores and pinned dependencies. '
        '[Author citations and adapter scope](../../cookbook/report.md#evidence). '
        'The first-party selection, predictors, packing, indexed container, file workflow and validation remain separate integration components.',
        '',
    ]
    return '\n'.join(lines)


def figure(summary, directory):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'svg.fonttype': 'none'})
    methods = list(summary['primary']['methods']) + (
        ['draco'] if summary.get('draco_groups') else []
    )
    all_groups = summary['primary_groups'] + summary.get('draco_groups', [])
    palette = [
        '#243b53',
        '#8395a7',
        '#e0a11b',
        '#9467bd',
        '#a65735',
        '#92a8d1',
        '#007f8b',
        '#3f9142',
        '#4279b5',
        '#da5b46',
        '#ad669e',
        '#111111',
        '#b45120',
    ]
    colors = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.22, hspace=0.40, wspace=0.55)
    for method in methods:
        rows = [r for r in all_groups if r['method'] == method and r['comparison_complete']]
        axes[0, 0].plot(
            [r['rms_percent_D0'] for r in rows],
            [r['complete_bytes'] / 1e6 for r in rows],
            marker='*' if method == 'selector-four' else 'D' if method == 'draco' else 'o',
            color=colors[method],
            lw=1.2,
            ms=7 if method == 'selector-four' else 4,
        )
    axes[0, 0].set(
        xscale='log',
        xlabel='Measured RMS / D0 (%) — log scale',
        ylabel='Complete archive MB',
        title='A  Fresh fields: actual rate–distortion',
    )
    rows = [r for r in all_groups if r['epsilon_ratio'] == 0.0005 and r['comparison_complete']]
    ax = axes[0, 1]
    for i, row in enumerate(rows):
        t = row['verified_encode_seconds']
        ax.errorbar(
            t['median'],
            i,
            fmt='*' if row['method'] == 'selector-four' else 'o',
            color=colors[row['method']],
            xerr=[[t['median'] - t['minimum']], [t['maximum'] - t['median']]],
            capsize=2,
            ms=7 if row['method'] == 'selector-four' else 4,
        )
    ax.set_yticks(
        range(len(rows)),
        [
            '★ Shipped selector'
            if r['method'] == 'selector-four'
            else SHORT.get(r['method'], r['method'])
            for r in rows
        ],
    )
    ax.invert_yaxis()
    ax.set(
        xscale='log',
        xlabel='Verified encode seconds — log scale',
        title='B  Middle bound: complete accepted-output latency',
    )
    for method, color, marker in [
        ('sequence-whole', '#8295a5', 'o'),
        ('sequence-b64', '#007f8b', 's'),
    ]:
        rows = [
            r
            for r in summary['sequence_groups']
            if r['method'] == method and r['comparison_complete'] and r['indexed_frame']
        ]
        axes[1, 0].plot(
            [r['indexed_frame']['mean_milliseconds'] for r in rows],
            [r['complete_bytes'] / 1e6 for r in rows],
            marker=marker,
            color=color,
            label=SEQUENCES[method],
            ms=5,
        )
        axes[1, 1].plot(
            [r['verified_encode_seconds']['median'] for r in rows],
            [r['decode_seconds']['median'] for r in rows],
            marker=marker,
            color=color,
            label=SEQUENCES[method],
            ms=5,
        )
    axes[1, 0].set(
        xlabel='Mean per-query median frame ms',
        ylabel='Entire indexed-container MB',
        title='C  Real file format: storage versus frame access',
    )
    axes[1, 1].set(
        xlabel='Verified file encode seconds',
        ylabel='Full file decode seconds',
        title='D  Matched file-wrapper encoding and decoding',
    )
    for ax in axes[1]:
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    handles = [
        Line2D(
            [],
            [],
            marker='*' if m == 'selector-four' else 'o',
            color=colors[m],
            label='★ Shipped selector' if m == 'selector-four' else LABELS.get(m, m),
            ms=7 if m == 'selector-four' else 4,
            lw=1,
        )
        for m in methods
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.53, 0.052),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle('Fresh DT4D evaluation and indexed temporal blocks', fontsize=15)
    fig.text(
        0.53,
        0.018,
        'All original vertices/frames · three fixed error ceilings · three local repetitions · one CPU\nPanels A/B use in-memory APIs; C/D use matched real file wrappers. Frame access is warmed local I/O.',
        ha='center',
        fontsize=8,
    )
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        target = directory / ('mesh-sequences.' + ext)
        fig.savefig(target, dpi=180)
        if ext == 'svg':
            target.write_text(
                '\n'.join(line.rstrip() for line in target.read_text().splitlines()) + '\n'
            )
    plt.close(fig)


def present(result, out):
    """Refresh readable method markers without rewriting numerical evidence."""
    import re

    figure(result, out / 'figures')
    text = markdown(result)
    (out / 'README.md').write_text(text)
    html = (
        U.html_report(result, text, out / 'figures/mesh-sequences.png')
        .replace(
            'Unified trajectory compression benchmark',
            'Fresh animation meshes and indexed temporal blocks',
        )
        .replace('Same already-seen cloth corpus.', 'Predeclared fresh DT4D corpus.')
        .replace(
            'Unified rate distortion, encoding, decoding, selection and memory measurements',
            'Fresh-field compression and complete indexed-container file comparisons',
        )
    )
    html = re.sub(
        r'<tr>(.*?)</tr>',
        lambda match: '<tr class="shipped-row">' + match[1] + '</tr>'
        if '★ Shipped selector' in match[1]
        else match[0],
        html,
        flags=re.S,
    )
    html = html.replace(
        '</style>',
        '.shipped-row td{background:#eff9f7}.shipped-row td:first-child{border-left:3px solid #007f8b}.shipped-row strong{color:#005965}</style>',
    )
    (out / 'report.html').write_text(html)
    names = ('README.md', 'report.html', 'figures/mesh-sequences.png', 'figures/mesh-sequences.svg')
    value = dict(
        schema=1,
        scope='Display-only shipped-policy marker; historical timings and numerical evidence unchanged',
        marker='★ Shipped selector',
        shipped_policy_family='selector-four',
        timing_version='frozen pre-pruning implementation',
        numeric_summary_sha256=U.digest(out / 'summary.json'),
        numeric_builder_sha256=result['builder_sha256'],
        presentation_builder_sha256=U.digest(__file__),
        files={name: U.digest(out / name) for name in names},
    )
    (out / 'presentation.json').write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('primary-study', 'sequence-study', 'prepared-metadata'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--draco-study', type=Path)
    parser.add_argument(
        '--presentation-only',
        action='store_true',
        help='Refresh display files from the saved summary without rewriting numerical evidence',
    )
    args = parser.parse_args()
    if args.presentation_only:
        if any(
            getattr(args, name) is not None
            for name in ('primary_study', 'sequence_study', 'prepared_metadata', 'draco_study')
        ):
            parser.error(
                'Presentation-only mode reads the existing output summary; omit study paths'
            )
        out = args.output_dir.resolve()
        result = U.read(out / 'summary.json')
        before = U.digest(out / 'summary.json')
        present(result, out)
        if U.digest(out / 'summary.json') != before:
            raise ValueError('Presentation changed the numerical summary')
        print(
            json.dumps(
                dict(output=str(out), presentation_only=True, numeric_summary_unchanged=True)
            )
        )
        return
    if any(
        getattr(args, name) is None
        for name in ('primary_study', 'sequence_study', 'prepared_metadata')
    ):
        parser.error('Need study/prepared metadata paths unless using --presentation-only')
    manifest, plan, inputs = provenance(args.prepared_metadata)
    primary = U.load_study(args.primary_study)
    sequence = U.load_study(args.sequence_study)
    certify_metrics(primary, args.primary_study)
    certify_metrics(sequence, args.sequence_study)
    validate_primary(primary, manifest, plan)
    if U.digest(inputs[0][1]) != primary['protocol']['data_manifest_sha256']:
        raise ValueError('Prepared manifest differs from measured input')
    validate_sequence(sequence, primary, args.primary_study)
    certify_frames(sequence, args.sequence_study)
    draco = U.load_study(args.draco_study) if args.draco_study else None
    if draco:
        validate_draco(draco, primary, args.primary_study)
        certify_metrics(draco, args.draco_study)
    freeze = validate_source_freeze(primary, manifest, plan, inputs, draco)
    result = summarize(primary, sequence, manifest, plan, draco)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result['source_freeze'] = freeze
    evidence = out / 'evidence'
    evidence.mkdir(exist_ok=True)
    artifacts = {}
    studies = [
        ('primary', args.primary_study, primary),
        ('sequence', args.sequence_study, sequence),
    ]
    if draco:
        studies.append(('draco', args.draco_study, draco))
    for name, study, report in studies:
        with tempfile.TemporaryDirectory(prefix='dt4d-evidence-', dir=out) as temp:
            staged = Path(temp)
            artifacts[name] = U.archive_evidence(study, staged, report)
            if name == 'draco':
                artifacts[name]['external_dependencies'] = (
                    'Pinned Draco binary remains external; portable source/build/license provenance is preserved; no data calibration was performed.'
                )
                (staged / 'evidence/manifest.json').write_text(
                    json.dumps(artifacts[name], indent=2, sort_keys=True) + '\n'
                )
            shutil.copytree(staged / 'evidence', evidence / name, dirs_exist_ok=True)
    with zipfile.ZipFile(
        evidence / 'data-provenance.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name, path in inputs:
            archive.write(path, name)
    metadata = dict(
        schema=1,
        primary='primary/manifest.json',
        sequence='sequence/manifest.json',
        data_provenance=dict(
            path='data-provenance.zip',
            sha256=U.digest(evidence / 'data-provenance.zip'),
            files={name: U.digest(path) for name, path in inputs},
        ),
        source_arrays_and_author_binaries='External only; no raw data, native archives or executable dependencies are embedded',
    )
    if draco:
        metadata['draco'] = 'draco/manifest.json'
    (evidence / 'manifest.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    result.update(
        evidence=artifacts,
        input_reports_sha256=dict(
            primary=U.digest(args.primary_study / 'report.json'),
            sequence=U.digest(args.sequence_study / 'report.json'),
        ),
        builder_sha256=U.digest(__file__),
    )
    if draco:
        result['input_reports_sha256']['draco'] = U.digest(args.draco_study / 'report.json')
    (out / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    (out / 'agent-summary.json').write_text(
        json.dumps(compact_summary(result), indent=2, sort_keys=True) + '\n'
    )
    present(result, out)
    print(
        json.dumps(
            dict(
                primary_cases=result['primary_cases'],
                sequence_cases=result['sequence_cases'],
                output=str(out),
            )
        )
    )


if __name__ == '__main__':
    main()
