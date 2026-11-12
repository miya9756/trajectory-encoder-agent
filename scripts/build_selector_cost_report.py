#!/usr/bin/env python3
"""Render paired selector cost/equality evidence without reading source arrays."""

from __future__ import annotations
import argparse
import copy
import datetime
import gzip
import importlib.util
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    'selector_dt4d_report', ROOT / 'scripts/build_dt4d_report.py'
)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
U = R.U
from benchmarks import selector_cost_study as S


def read(path):
    return U.read(path)


def provenance(folder, loaded):
    """Bind the pre-run source chronology and base configuration to both scopes."""
    folder = Path(folder)
    names = ('source-freeze.json', 'baseline.json', 'old-source-manifest.json')
    paths = {name: folder / name for name in names}
    if any(
        path.is_symlink() or not path.is_file() or path.stat().st_size > 2 << 20
        for path in paths.values()
    ):
        raise ValueError('Need bounded source-freeze/base/old-source provenance')
    freeze, baseline, old = (read(paths[name]) for name in names)
    if (
        freeze.get('schema') != 1
        or freeze.get('base_commit') != baseline.get('head')
        or not isinstance(baseline.get('sha256'), dict)
        or not baseline['sha256']
        or freeze.get('old_source_manifest_sha256') != U.digest(paths['old-source-manifest.json'])
        or len(freeze.get('source_sha256', {})) != 80
        or len(old.get('source_sha256', {})) != 79
    ):
        raise ValueError('Pre-run source freeze differs from base/old-source provenance')
    try:
        at = datetime.datetime.fromisoformat(freeze['at_utc'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Missing source-freeze UTC chronology') from error
    if at.utcoffset() != datetime.timedelta(0):
        raise ValueError('Source-freeze chronology must be UTC')
    for report, views, _ in loaded:
        p = report['protocol']
        scope = p['scope']
        recipe = freeze.get('scopes', {}).get(scope, {})
        if (
            p.get('source_sha256') != freeze['source_sha256']
            or p.get('old_source_sha256') != old['source_sha256']
            or p.get('old_source_zip_sha256') != old.get('zip_sha256')
            or recipe.get('pairs') != report['expected_pairs']
            or recipe.get('cases') != report['expected_cases']
            or any(
                view['protocol']['methods_config_sha256'] != freeze.get('methods_sha256')
                for view in views.values()
            )
        ):
            raise ValueError('Measured scope changed frozen sources/configuration/case counts')
    return dict(
        at_utc=freeze['at_utc'],
        base_commit=baseline['head'],
        new_source_files=80,
        old_source_files=79,
        methods_configuration_sha256=freeze['methods_sha256'],
        files={name: U.digest(path) for name, path in paths.items()},
    ), paths


def load_study(study):
    """Validate paired ledger, raw arm phases, and immutable historical witnesses."""
    study = Path(study)
    report = read(study / 'report.json')
    p = report['protocol']
    if (
        report.get('status') != 'complete'
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('expected_cases') != 72
        or report.get('expected_pairs') != 36
        or report.get('finished_cases') != 72
        or report.get('finished_pairs') != 36
        or len(report.get('rows', [])) != 72
        or len(report.get('pairs', [])) != 36
        or report.get('protocol_sha256') != U.identity(p)
        or read(study / 'protocol.json') != p
        or p.get('limits') != S.LIMITS
        or p.get('ratios') != list(S.unified.RATIOS)
        or p.get('repeats') != 3
        or p.get('scope') not in ('primary', 'sequence')
    ):
        raise ValueError('Need a complete frozen 36-pair/72-case bounded study')
    expected_corpora = {'cloth', 'dt4d'} if p['scope'] == 'primary' else {'dt4d'}
    if set(p['references']) != expected_corpora:
        raise ValueError('Paired corpus scope changed')
    historical = {}
    for corpus, item in p['references'].items():
        folder = study / 'historical' / corpus
        if U.digest(folder / 'report.json') != item['report_sha256']:
            raise ValueError('Historical report bytes changed')
        value = read(folder / 'report.json')
        S.check_reference(value, p['scope'], p['hardware'])
        if read(folder / 'protocol.json') != value['protocol']:
            raise ValueError('Historical protocol bytes changed')
        historical[corpus] = value
    planned = S.make_pairs(p['scope'], historical)
    if p['planned_pairs'] != [{k: v for k, v in pair.items() if k != 'sample'} for pair in planned]:
        raise ValueError('Finite paired plan or counterbalanced order changed')
    required = {(corpus, arm) for corpus in expected_corpora for arm in S.ARMS}
    entries = p['substudies']
    seen = [(e['corpus'], e['arm']) for e in entries]
    if len(seen) != len(set(seen)) or set(seen) != required:
        raise ValueError('Missing or duplicate source arm')
    views = {}
    paths = {}
    for entry in entries:
        name = entry['path']
        if name != entry['corpus'] + '-' + entry['arm']:
            raise ValueError('Unsafe paired arm path')
        key = entry['corpus'], entry['arm']
        folder = study / name
        value = U.load_study(folder)
        R.certify_metrics(value, folder)
        vp = value['protocol']
        hp = historical[key[0]]['protocol']
        sources = p['old_source_sha256'] if key[1] == 'old' else p['source_sha256']
        methods = (
            {'selector-four': hp['methods']['selector-four']}
            if p['scope'] == 'primary'
            else hp['methods']
        )
        if (
            vp.get('source_sha256') != sources
            or vp.get('hardware') != p['hardware']
            or vp.get('limits') != p['limits']
            or vp.get('samples') != hp['samples']
            or vp.get('data_manifest_sha256') != hp['data_manifest_sha256']
            or vp.get('methods_config_sha256') != hp['methods_config_sha256']
            or vp.get('authors') != {'mdz': hp['authors']['mdz']}
            or vp.get('methods') != methods
            or vp.get('timing_contract') != hp['timing_contract']
            or vp.get('paired_arm') != key[1]
            or vp.get('paired_corpus') != key[0]
            or vp.get('historical_report_sha256') != p['references'][key[0]]['report_sha256']
        ):
            raise ValueError('Arm changed source, inputs, profiles, authors, timing or budgets')
        if p['scope'] == 'sequence':
            R.certify_frames(value, folder)
        views[key] = value
        paths[key] = folder
    histories = {}
    for corpus, value in historical.items():
        for row in value['rows']:
            if row['method'] in (
                {'selector-four'} if p['scope'] == 'primary' else S.dt4d_sequence.definitions()
            ):
                copied = S.attach_witness(
                    study / 'historical' / corpus, copy.deepcopy(row), value['protocol']
                )
                histories[corpus, row['sample_id'], row['epsilon_ratio'], row['method']] = copied
    indexes = {
        key: {(row['sample_id'], row['epsilon_ratio'], row['method']): row for row in value['rows']}
        for key, value in views.items()
    }
    rows = []
    pairs = []
    for pair in planned:
        key = pair['sample_id'], pair['epsilon_ratio'], pair['method']
        corpus = pair['corpus']
        observed = {}
        for arm in pair['arm_order']:
            row = indexes[corpus, arm][key]
            observed[arm] = row
            rows.append(
                dict(
                    pair_id=pair['pair_id'],
                    corpus=corpus,
                    arm=arm,
                    sample_id=key[0],
                    epsilon_ratio=key[1],
                    method=key[2],
                    status=row['status'],
                )
            )
        comparison = S.compare_rows(observed['old'], observed['new'], histories[(corpus,) + key])
        pairs.append(
            dict(
                pair_id=pair['pair_id'],
                corpus=corpus,
                sample_id=key[0],
                epsilon_ratio=key[1],
                method=key[2],
                arm_order=pair['arm_order'],
                comparison=comparison,
            )
        )
    if rows != report['rows'] or pairs != report['pairs']:
        raise ValueError('Merged pair ledger differs from raw equality witnesses')
    failures = sum(row['status'] != 'pass' for row in rows)
    unequal = sum(not pair['comparison']['all_equal'] for pair in pairs)
    if (
        report.get('failed_cases') != failures
        or report.get('unequal_pairs') != unequal
        or report.get('all_cases_passed') is not (failures == 0)
        or report.get('all_pairs_exact') is not (unequal == 0)
    ):
        raise ValueError('Paired outcome counts disagree with retained failures/equality checks')
    return report, views, paths


def numeric_counters(rows):
    values = [row.get('metrics', {}).get('execution_counters', {}) for row in rows]
    names = sorted(set().union(*(set(value) for value in values))) if values else []
    result = {}
    for name in names:
        data = [value.get(name) for value in values]
        if data and all(U.finite(value) for value in data):
            result[name] = max(data) if name.endswith('_bytes') else sum(data)
    return result


def dominance_counts(rows):
    ledgers = [row.get('metrics', {}).get('candidates') for row in rows]
    if not ledgers or any(not isinstance(ledger, list) for ledger in ledgers):
        return None
    stops = [
        candidate
        for ledger in ledgers
        for candidate in ledger
        if candidate.get('status') == 'dominated'
    ]
    return dict(
        complete_candidate=sum(
            candidate.get('stage') == 'complete-candidate' for candidate in stops
        ),
        mandatory_partial_bytes=sum(
            candidate.get('stage') != 'complete-candidate' for candidate in stops
        ),
    )


def summarize(report, views):
    groups = []
    cases = []
    for (corpus, arm), view in views.items():
        frame_lookup = (
            {(row['method'], row['epsilon_ratio']): row for row in R.frame_groups(view)}
            if report['protocol']['scope'] == 'sequence'
            else {}
        )
        for group in U.aggregate(view):
            subset = [
                r
                for r in view['rows']
                if r['method'] == group['method'] and r['epsilon_ratio'] == group['epsilon_ratio']
            ]
            group.update(
                corpus=corpus,
                arm=arm,
                execution_counters=numeric_counters(subset),
                dominance_stops=dominance_counts(subset),
            )
            query = frame_lookup.get((group['method'], group['epsilon_ratio']))
            group['indexed_frame'] = query['frame'] if query else None
            groups.append(group)
    lookup = {(g['corpus'], g['method'], g['epsilon_ratio'], g['arm']): g for g in groups}
    comparisons = []
    for key in sorted({k[:3] for k in lookup}):
        old = lookup[key + ('old',)]
        new = lookup[key + ('new',)]
        pairs = [
            pair
            for pair in report['pairs']
            if (pair['corpus'], pair['method'], pair['epsilon_ratio']) == key
        ]
        exact = len(pairs) == 6 and all(pair['comparison']['all_equal'] for pair in pairs)
        complete = old['comparison_complete'] and new['comparison_complete'] and exact
        comparisons.append(
            dict(
                corpus=key[0],
                method=key[1],
                epsilon_ratio=key[2],
                comparison_complete=complete,
                all_pairs_exact=exact,
                old_complete_bytes=old['complete_bytes'],
                new_complete_bytes=new['complete_bytes'],
                verified_encode_speedup=old['verified_encode_seconds']['median']
                / new['verified_encode_seconds']['median']
                if complete
                else None,
                decode_speedup=old['decode_seconds']['median'] / new['decode_seconds']['median']
                if complete
                else None,
                indexed_frame_speedup=old['indexed_frame']['mean_milliseconds']
                / new['indexed_frame']['mean_milliseconds']
                if complete and old['indexed_frame'] and new['indexed_frame']
                else None,
            )
        )
    for pair in report['pairs']:
        key = pair['sample_id'], pair['epsilon_ratio'], pair['method']
        corpus = pair['corpus']
        selected = {}
        for arm in S.ARMS:
            row = next(
                row
                for row in views[corpus, arm]['rows']
                if (row['sample_id'], row['epsilon_ratio'], row['method']) == key
            )
            selected[arm] = dict(
                verified_encode_seconds=U.timing(
                    [row], 'encode_repetitions', 'verified_encode_seconds', 3
                ),
                decode_seconds=U.timing([row], 'decode_repetitions', 'decode_seconds', 3),
                execution_counters=row.get('metrics', {}).get('execution_counters'),
                candidates=row.get('metrics', {}).get('candidates'),
                status=row['status'],
            )
        cases.append(dict(pair, arms=selected))
    return dict(
        schema=1,
        scope=report['protocol']['scope'],
        cases=len(report['rows']),
        pairs=len(report['pairs']),
        failed_cases=report['failed_cases'],
        unequal_pairs=report['unequal_pairs'],
        all_pairs_exact=report['all_pairs_exact'],
        groups=groups,
        comparisons=comparisons,
        per_pair=cases,
        limits=report['protocol']['limits'],
        historical_timing_scope='Historical archives are equality witnesses only; headline timings use contemporaneous old/new workers',
        timing_scope='Primary in-memory APIs and sequence real-file workflows have different charged work; compare within each scope',
        source_sha256=report['protocol']['source_sha256'],
        old_source_sha256=report['protocol']['old_source_sha256'],
    )


def time_text(value):
    return (
        '—'
        if value is None
        else f"{value['median']:.3f} [{value['minimum']:.3f}, {value['maximum']:.3f}]"
    )


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def factor(value):
    return '—' if value is None else f'{value:.2f}×'


def arm_label(arm):
    return {'old': 'Frozen control', 'new': '**★ Shipped**'}[arm]


def markdown(summaries, source_provenance=None):
    lines = [
        '# Exact selector search-cost round',
        '',
        '![Contemporaneous verified encoding cost with unchanged packets](figures/selector-cost.png)',
        '',
        'This round measures exact implementation changes on the same complete cloth and DT4D fields, three fixed error ceilings, and unchanged four-branch MDZ profiles. '
        'Both corpora are now development data. Every comparison runs the frozen old source and current source in separate workers, '
        'alternating which arm runs first. The earlier reports are independent packet/decoded-geometry witnesses, not headline timing controls.',
        '',
        '[Method and proof](../../cookbook/report.md#evidence) · [metadata](summary.json) · [evidence](evidence/manifest.json) · [reproduction](../../cookbook/report.md#evidence)',
        '',
    ]
    lines += [
        '**★ Shipped** identifies the current four-way MDZ selector with exact byte pruning. '
        'The marker follows implementation status, independently of the best value in a column. '
        'Frozen controls retain the earlier implementation.',
        '',
    ]
    if source_provenance:
        lines += [
            f"The pre-run source freeze at `{source_provenance['at_utc']}` binds {source_provenance['new_source_files']} current Python files "
            f"against the exact {source_provenance['old_source_files']}-file control snapshot, the admitted method configuration and both 72-case plans. "
            f"The preserved base revision is `{source_provenance['base_commit'][:7]}`. The report verifies these identities against both measured protocols.",
            '',
        ]
    for summary in summaries:
        scope = summary['scope']
        title = 'Whole-field APIs' if scope == 'primary' else 'Real indexed sequence files'
        lines += [
            '## ' + title,
            '',
            f"{summary['cases']} completed arm-cases form {summary['pairs']} old/new pairs; "
            f"{summary['failed_cases']} failed cases and {summary['unequal_pairs']} unequal pairs. "
            'Equality covers all three encoding packets, source-free full decoded arrays, source error/coverage, and selected label or block-choice counts. '
            'Sequence pairs also compare every indexed-frame hash. Losing-candidate ledgers may change when exact work is skipped.',
            '',
        ]
        if scope == 'primary':
            lookup = {(g['corpus'], g['epsilon_ratio'], g['arm']): g for g in summary['groups']}
            for corpus in ('cloth', 'dt4d'):
                comparisons = [row for row in summary['comparisons'] if row['corpus'] == corpus]
                middle = next(
                    (
                        row
                        for row in comparisons
                        if row['epsilon_ratio'] == 0.0005 and row['comparison_complete']
                    ),
                    None,
                )
                if middle is None:
                    continue
                before = lookup[corpus, 0.0005, 'old']['verified_encode_seconds']['median']
                after = lookup[corpus, 0.0005, 'new']['verified_encode_seconds']['median']
                sentence = (
                    f"At `epsilon/D0 = 0.0005`, {corpus} verified encoding changes from **{before:.3f} s to {after:.3f} s**: "
                    f"**{100*(1-after/before):.2f}% less time** ({before/after:.3f}× speedup), with identical stored packets and decoded arrays."
                )
                if len(comparisons) == 3 and all(row['comparison_complete'] for row in comparisons):
                    reductions = [
                        100 * (1 - 1 / row['verified_encode_speedup']) for row in comparisons
                    ]
                    sentence += f" Across all three fixed bounds the time reduction is {min(reductions):.2f}–{max(reductions):.2f}%."
                lines += [sentence, '']
        lines += [
            '| Corpus / policy | ε / D0 | Arm | Complete MB | Verified encode s | Full decode s | Pass |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
        ]
        for group in sorted(
            summary['groups'],
            key=lambda g: (g['corpus'], g['method'], g['epsilon_ratio'], S.ARMS.index(g['arm'])),
        ):
            label = group['corpus'] + '/' + group['method']
            lines.append(
                '| '
                + ' | '.join(
                    (
                        label,
                        f"{100*group['epsilon_ratio']:.2f}%",
                        arm_label(group['arm']),
                        number(group['complete_bytes'] / 1e6 if group['complete_bytes'] else None),
                        time_text(group['verified_encode_seconds']),
                        time_text(group['decode_seconds']),
                        f"{group['passing_clips']}/{group['expected_clips']}",
                    )
                )
                + ' |'
            )
        lines += [
            '',
            '| Corpus / policy | ε / D0 | Shipped/control encode speedup | Full decode speedup | Indexed-frame speedup |',
            '| --- | ---: | ---: | ---: | ---: |',
        ]
        for row in summary['comparisons']:
            lines.append(
                '| '
                + ' | '.join(
                    (
                        row['corpus'] + '/' + row['method'],
                        f"{100*row['epsilon_ratio']:.2f}%",
                        factor(row['verified_encode_speedup']),
                        factor(row['decode_speedup']),
                        factor(row['indexed_frame_speedup']),
                    )
                )
                + ' |'
            )
        lines += [
            '',
            'Times sum six per-field medians; brackets sum observed minima/maxima from three local repetitions. '
            'They are not confidence intervals. Failed arms cannot contribute partial sizes. A pooled speedup is shown only when all six pairs also pass the exactness checks.',
            '',
        ]
        if scope == 'primary':
            lines += [
                '### Work counters at the middle bound',
                '',
                '| Corpus | Arm | Position-audit invocations | Normal diagnostics | Author encode-stream invocations | Byte-bound stops | Complete-candidate stops | Partial-byte stops | Peak cache MiB |',
                '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            ]
            for group in sorted(
                (g for g in summary['groups'] if g['epsilon_ratio'] == 0.0005),
                key=lambda g: (g['corpus'], S.ARMS.index(g['arm'])),
            ):
                counters = group['execution_counters']
                stops = group['dominance_stops'] or {}
                values = [
                    str(counters[key]) if key in counters else '—'
                    for key in (
                        'source_position_audits',
                        'normal_diagnostic_audits',
                        'author_encode_streams',
                        'byte_bound_stops',
                    )
                ]
                values += [
                    str(stops[key]) if key in stops else '—'
                    for key in ('complete_candidate', 'mandatory_partial_bytes')
                ]
                values += [
                    number(counters['cache_peak_bytes'] / (1 << 20), 2)
                    if 'cache_peak_bytes' in counters
                    else '—'
                ]
                lines.append(
                    '| ' + ' | '.join([group['corpus'], arm_label(group['arm'])] + values) + ' |'
                )
            lines += [
                '',
                'Counters describe only the first verified encoder call for each of six fields; they are not multiplied by the three timing repetitions. '
                'Invocation counts sum across fields; cache bytes use the maximum. Position-audit counts refer to the selector acceptance function, '
                'excluding the common worker audit and individual internal distance calculations. Byte-bound stops include complete and partial stops. '
                'A late partial stop can occur after all three author streams were encoded; only the author encode-stream count establishes avoided stream invocations. '
                'Missing frozen-old instrumentation is shown as unknown, not zero. Sequence workers expose end-to-end file costs and block-choice counts, not these inner counters.',
                '',
            ]
            for corpus in ('cloth', 'dt4d'):
                groups = {
                    g['arm']: g
                    for g in summary['groups']
                    if g['corpus'] == corpus and g['epsilon_ratio'] == 0.0005
                }
                if len(groups) != 2 or not all(g['comparison_complete'] for g in groups.values()):
                    continue
                old = groups['old']['execution_counters']
                new = groups['new']['execution_counters']
                names = ('source_position_audits', 'author_encode_streams')
                if all(name in counters for counters in (old, new) for name in names):
                    lines += [
                        f"At the middle bound, {corpus} acceptance-audit invocations change from {old[names[0]]} to {new[names[0]]}; "
                        f"author encode-stream invocations change from {old[names[1]]} to {new[names[1]]}. "
                        'These are direct first-call observations. A late byte stop can save a losing decode/audit even when it saves no author stream.',
                        '',
                    ]
    lines += [
        '## Why dominated work can stop',
        '',
        'An accepted incumbent occupies B bytes. If already-final packet contributions and proved mandatory wrapper bytes give a lower bound L on a later complete candidate, '
        'then L ≥ B means that candidate cannot replace the incumbent: the unchanged tie rule retains the earlier candidate. '
        'A stopped payload is marked byte-dominated, not source-audited or geometrically accepted. Improving candidates still pass the complete original-source audit, '
        'and the final winner retains its acceptance and normal-diagnostic checks. A partial bound can avoid later author streams; a complete-candidate bound can avoid a losing decode/audit. '
        'No prediction about the eventual compression ratio or source error is used as a pruning certificate.',
        '',
        '## Timing, resources, and scope',
        '',
        'The primary timer encloses the complete public encoder, all internal search/acceptance work, then a common fresh full decode and original-source audit. '
        'The sequence timer instead encloses the real file workflow, source hashes/window I/O/publication/internal audits, then common full file decode/source audit. '
        'These boundaries remain the historical worker implementations. Full decoders run in separate workers after one untimed full warmup and before original arrays load. '
        'Sequence workers release the complete reconstruction before five warmed indexed-frame queries, then perform the preserved extra untimed full audit reconstruction.',
        '',
        'The decoder algorithms and stored packets are unchanged. Isolated decoding/frame ratios describe local timing variation; this round proposes no decoder acceleration.',
        '',
        'Every job is serial on one CPU: 256 MiB numerical workspace, 768 MiB worker/author address-space caps, 1,920 MiB declared combined ceiling, '
        '90-second phase caps, and separate 2,700-second/1 GiB budgets for primary and sequence studies. Caps are not observed simultaneous RSS. '
        'The report retains raw producer/supervisor records, unknown resource costs, all equality outcomes, and exact old/new source snapshots.',
        '',
        'The catalogue, candidate order, byte tie rule, author binary, source dtype/coverage, clocks/topology and global initial-frame D0 error ceilings are fixed. '
        'Passing byte identity establishes unchanged storage and reconstructed arrays on this finite grid; it does not prove arbitrary-input equivalence or broader generalization. '
        'A speedup is an implementation result, not a new rate–distortion claim or evidence that temporal knot allocation improves these fields.',
        '',
        'MDZ remains the authored numerical compressor. [Authored references and adapter scope](../../cookbook/report.md#evidence). '
        'Earlier results remain intact: [cloth](../../cookbook/report.md#evidence) and [DT4D](../../cookbook/report.md#evidence).',
        '',
    ]
    return '\n'.join(lines)


def figure(summaries, directory):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, len(summaries), figsize=(7 * len(summaries), 5.3), squeeze=False)
    for ax, summary in zip(axes[0], summaries):
        lookup = {
            (g['corpus'], g['method'], g['epsilon_ratio'], g['arm']): g for g in summary['groups']
        }
        keys = sorted({key[:3] for key in lookup})
        labels = []
        for y, key in enumerate(keys):
            labels.append(
                f"{key[0]} / {key[1].replace('selector-four','selector').replace('sequence-','')} / {100*key[2]:.2f}%"
            )
            values = []
            for arm, color in [('old', '#8796a5'), ('new', '#007f8b')]:
                row = lookup[key + (arm,)]
                timing = row['verified_encode_seconds']
                if timing:
                    values.append(timing['median'])
                    ax.errorbar(
                        timing['median'],
                        y,
                        fmt='*' if arm == 'new' else 'o',
                        color=color,
                        markersize=8 if arm == 'new' else 5,
                        xerr=[
                            [timing['median'] - timing['minimum']],
                            [timing['maximum'] - timing['median']],
                        ],
                        capsize=2,
                        label=('★ Shipped' if arm == 'new' else 'Frozen control')
                        if y == 0
                        else None,
                        zorder=3,
                    )
            if len(values) == 2:
                ax.plot(values, [y, y], color='#c7cfd6', lw=1, zorder=1)
        ax.set_yticks(range(len(keys)), labels)
        ax.invert_yaxis()
        ax.set(
            xlabel='Verified encoder seconds',
            title='Whole-field APIs'
            if summary['scope'] == 'primary'
            else 'Real indexed-file workflows',
        )
        ax.grid(axis='x', alpha=0.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle('Exact selector search-cost comparison', fontsize=15)
    fig.text(
        0.5,
        0.02,
        'Contemporaneous old/new workers · identical finite profiles and error ceilings · three local repetitions\nError bars show observed ranges; full packet and decoded-array identity are checked separately.',
        ha='center',
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        path = directory / ('selector-cost.' + ext)
        fig.savefig(path, dpi=180)
        if ext == 'svg':
            path.write_text(
                '\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n'
            )
    plt.close(fig)


def present(result, out):
    """Render display files; numerical summaries and evidence are read-only."""
    figure(result['studies'], out / 'figures')
    text = markdown(result['studies'], result.get('source_provenance'))
    (out / 'README.md').write_text(text)
    html = (
        U.html_report(result, text, out / 'figures/selector-cost.png')
        .replace('Unified trajectory compression benchmark', 'Exact selector search-cost round')
        .replace(
            'Same already-seen cloth corpus.',
            'Same complete cloth and DT4D fields; contemporaneous frozen-source controls.',
        )
    )
    html = re.sub(
        r'<tr>(.*?)</tr>',
        lambda match: '<tr class="shipped-row">' + match[1] + '</tr>'
        if '<strong>★ Shipped</strong>' in match[1]
        else match[0],
        html,
        flags=re.S,
    )
    html = html.replace(
        '</style>',
        '.shipped-row td{background:#eff9f7}.shipped-row td:first-child{border-left:3px solid #007f8b}'
        '.shipped-row strong{color:#005965}</style>',
    )
    (out / 'report.html').write_text(html)
    names = ('README.md', 'report.html', 'figures/selector-cost.png', 'figures/selector-cost.svg')
    presentation = dict(
        schema=1,
        scope='Display labels and styling only; numerical summary and measurement evidence unchanged',
        marker='★ Shipped',
        shipped_arm='new',
        control_arm='old',
        numeric_summary_sha256=U.digest(out / 'summary.json'),
        numeric_builder_sha256=result['builder_sha256'],
        presentation_builder_sha256=U.digest(__file__),
        files={name: U.digest(out / name) for name in names},
    )
    (out / 'presentation.json').write_text(
        json.dumps(presentation, indent=2, sort_keys=True) + '\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-study', type=Path)
    parser.add_argument('--sequence-study', type=Path)
    parser.add_argument(
        '--presentation-only',
        action='store_true',
        help='Refresh display files from the saved summary without rewriting numerical evidence',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    evidence = {}
    loaded = []
    if args.presentation_only:
        if args.primary_study is not None or args.sequence_study is not None:
            parser.error(
                'Presentation-only mode reads the existing output summary; omit study paths'
            )
        result = read(out / 'summary.json')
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
    if args.primary_study is None:
        parser.error('Need --primary-study unless using --presentation-only')
    for scope, path in [('primary', args.primary_study), ('sequence', args.sequence_study)]:
        if path is None:
            continue
        report, views, folders = load_study(path)
        if report['protocol']['scope'] != scope:
            raise ValueError('Wrong paired scope provided')
        loaded.append((report, views, folders))
        summary = summarize(report, views)
        summaries.append(summary)
        destination = out / 'evidence' / scope
        destination.mkdir(parents=True, exist_ok=True)
        packed = {}
        for key, view in views.items():
            with tempfile.TemporaryDirectory(prefix='selector-evidence-', dir=out) as temporary:
                staged = Path(temporary)
                name = key[0] + '-' + key[1]
                packed[name] = U.archive_evidence(folders[key], staged, view)
                shutil.copytree(staged / 'evidence', destination / name, dirs_exist_ok=True)
        for name in ('report.json', 'protocol.json'):
            (destination / (name + '.gz')).write_bytes(
                gzip.compress((path / name).read_bytes(), mtime=0)
            )
        with zipfile.ZipFile(
            destination / 'historical.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for source in sorted((path / 'historical').rglob('*')):
                if source.is_symlink():
                    raise ValueError('Unsafe historical metadata')
                if source.is_file():
                    if source.suffix != '.json':
                        raise ValueError('Historical bundle must contain metadata only')
                    archive.write(source, str(source.relative_to(path)))
        evidence[scope] = dict(
            arms=packed,
            report_sha256=U.digest(path / 'report.json'),
            protocol_sha256=U.digest(path / 'protocol.json'),
            historical_zip_sha256=U.digest(destination / 'historical.zip'),
        )
    origin, files = provenance(args.primary_study.parent, loaded)
    with zipfile.ZipFile(
        out / 'evidence/provenance.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name, path in files.items():
            archive.write(path, name)
    evidence['source_provenance'] = dict(
        path='provenance.zip',
        sha256=U.digest(out / 'evidence/provenance.zip'),
        files=origin['files'],
    )
    result = dict(
        schema=1,
        studies=summaries,
        builder_sha256=U.digest(__file__),
        source_provenance=origin,
        evidence=evidence,
    )
    (out / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    compact = dict(
        schema=1,
        studies=[
            {
                key: value
                for key, value in summary.items()
                if key
                in (
                    'scope',
                    'cases',
                    'pairs',
                    'failed_cases',
                    'unequal_pairs',
                    'all_pairs_exact',
                    'comparisons',
                )
            }
            for summary in summaries
        ],
        details='summary.json',
        report='README.md',
        evidence='evidence/manifest.json',
    )
    raw = json.dumps(compact, indent=2, sort_keys=True) + '\n'
    if len(raw.encode()) > 12 << 10:
        raise MemoryError('Discovery summary exceeds 12 KiB')
    (out / 'agent-summary.json').write_text(raw)
    manifest = out / 'evidence/manifest.json'
    manifest.write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    present(result, out)
    print(
        json.dumps(
            dict(
                output=str(out),
                studies=[
                    dict(scope=s['scope'], cases=s['cases'], exact=s['all_pairs_exact'])
                    for s in summaries
                ],
            )
        )
    )


if __name__ == '__main__':
    main()
