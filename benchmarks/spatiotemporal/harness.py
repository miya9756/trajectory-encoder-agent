"""Lightweight acceptance validation and sequential bounded-run orchestration.

The declared storage target is >=10% fewer actual bytes than the sum of each
clip's minimum old-five packet, at the middle tolerance in at least one complete
real source group, while genuinely using shared motion. Negative gains remain
reported. This tool never loads trajectory arrays or prepares dataset references.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from . import analyze
from .report import OLD, NEW, METHODS, MIDDLE, gains
from .run import validate_freeze, _source_identities

TARGET = dict(
    minimum_fraction_saved=0.1, reference='sum_per_clip_min_old_five', genuine_shared_modes=True
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def genuine_shared(row):
    actual = row.get('selected_method') or row['method']
    if actual not in NEW[:3]:
        return False
    stats = row.get('spatial_stats') or row.get('backend_details', {}).get('stats', {})
    if (
        stats.get('anchor_curves', 0) > 0
        or stats.get('shared_basis_curves', 0) > 0
        or stats.get('shared_curves', 0) > 0
    ):
        return True
    if actual == 'affine-field':
        return any(stats.get('selected', {}).get(name, 0) > 0 for name in ('translation', 'affine'))
    return False


def qualifies_gain(gain, rows):
    shared = sum(genuine_shared(row) for row in rows)
    # Integer byte arithmetic makes the exact 10% boundary unambiguous.
    return shared, bool(
        10 * gain['encoded_bytes'] <= 9 * gain['old_five_oracle_bytes'] and shared > 0
    )


def freeze_config(path, options, manifest, methods, calibration=None, profile='quality'):
    manifest_json = json.loads(Path(manifest).read_text())
    value = dict(
        status='frozen',
        calibration_only=True,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        selection_frozen_sha256=manifest_json['selection_frozen_sha256'],
        methods=list(methods),
        options_sha256=sha(options),
        profile=profile,
        acceptance=dict(TARGET),
        source_hashes_at_freeze={
            key: value
            for key, value in _source_identities().items()
            if key.startswith('trajectory_codec/')
        },
    )
    if calibration:
        value['calibration_result_sha256'] = sha(calibration)
    path = Path(path)
    if path.exists():
        validate_freeze(path, manifest, options, methods)
        existing = json.loads(path.read_text())
        if existing.get('source_hashes_at_freeze') != value['source_hashes_at_freeze']:
            raise ValueError(
                'Frozen codec source identity differs; do not silently reuse an old freeze'
            )
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')
    return value


def validate(paths, manifest_path, options, freeze, scale_options, scale_freeze, output):
    manifest = json.loads(Path(manifest_path).read_text())
    config = json.loads(Path(freeze).read_text())
    scale_config = json.loads(Path(scale_freeze).read_text())
    problems = []
    selection_path = Path(manifest_path).with_name('selection-frozen.json')
    if not selection_path.is_file() or sha(selection_path) != manifest.get(
        'selection_frozen_sha256'
    ):
        problems.append('Manifest is not bound to the frozen filename selection')
    if not all(
        manifest.get('source_hash_disjointness', {}).get(key)
        for key in (
            'new_holdout_unique',
            'new_holdout_vs_prior_quality',
            'new_holdout_vs_prior_million',
        )
    ):
        problems.append('Fresh holdout source-byte disjointness is not established')
    try:
        validate_freeze(freeze, manifest_path, options, METHODS)
        validate_freeze(scale_freeze, manifest_path, scale_options, scale_config['methods'])
    except (ValueError, KeyError) as exc:
        problems.append('Freeze gate: ' + str(exc))
    acceptance = config.get('acceptance', {})
    fraction = acceptance.get('minimum_fraction_saved')
    if fraction is None and acceptance.get(
        'minimum_gain_over_per_clip_old_five_oracle_in_one_whole_real_group'
    ):
        fraction = (
            1 - 1 / acceptance['minimum_gain_over_per_clip_old_five_oracle_in_one_whole_real_group']
        )
    if (
        not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or fraction < 0.1 - 1e-14
        or not acceptance.get(
            'genuine_shared_modes', acceptance.get('must_use_shared_modes', False)
        )
    ):
        problems.append('Freeze does not declare the >=10% genuine-sharing target')
    required = ('calibration', 'heldout', 'synthetic', 'scale1', 'scale8')
    missing = [name for name in required if name not in paths or not Path(paths[name]).is_file()]
    if missing:
        problems.append('Missing completed reports: ' + ', '.join(missing))
    available = [(label, Path(paths[label])) for label in required if label not in missing]
    reports = {label: json.loads(path.read_text()) for label, path in available}
    runs, measurements, issues = analyze.inspect_runs(available)
    summaries = analyze.summarize(measurements, issues)
    pairs = analyze.parallel_pairs(summaries, measurements, issues)
    if issues:
        problems.append(f'Analysis detected {len(issues)} contract issue(s)')
    expected_quality = {r['name']: r for r in manifest['cases']}
    expected_million = {
        'kubric-' + Path(r['source_filename']).stem: r for r in manifest['million_scale']['sources']
    }
    expected_count = dict(
        calibration=54,
        heldout=324,
        synthetic=135,
        scale1=512 * len(scale_config['methods']),
        scale8=512 * len(scale_config['methods']),
    )
    for label, report in reports.items():
        controls = report['resource_controls']
        affinity = controls.get('cpu_affinity')
        hard_as = controls.get('address_space_rlimit', [0, -1])[-1]
        hard_cpu = controls.get('cpu_rlimit', [0, -1])[-1]
        if (
            not controls.get('address_space_hard_limit_enabled')
            or not 0 < hard_as <= 2**31
            or not 0 < controls.get('memory_budget_bytes', 0) <= 2**31
            or not 0 < controls.get('max_packet_work_bytes', 0) <= 256 * 2**20
            or not 1 <= controls.get('threads', 0) <= 8
            or controls.get('blas_threads') != 1
            or not isinstance(affinity, list)
            or not controls.get('threads', 1) <= len(affinity) <= 8
            or hard_cpu <= 0
            or not 0 < controls.get('wall_seconds_budget', 0) < math.inf
        ):
            problems.append(f'{label}: resource policy missing or exceeds declared limits')
        if report.get('process_peak_rss_bytes', math.inf) > 2**31:
            problems.append(f'{label}: measured process RSS exceeds 2 GiB')
        if report.get('manifest_sha256') != sha(manifest_path):
            problems.append(f'{label}: prepared source manifest identity differs')
        if len(report.get('rows', [])) != expected_count[label]:
            problems.append(
                f'{label}: expected {expected_count[label]} measurements, got {len(report.get("rows",[]))}'
            )
        expected_methods = scale_config['methods'] if label.startswith('scale') else list(METHODS)
        if set(report.get('methods', [])) != set(expected_methods):
            problems.append(f'{label}: frozen method coverage differs')
        target_config = scale_config if label.startswith('scale') else config
        target_freeze = scale_freeze if label.startswith('scale') else freeze
        if report.get('options_file_sha256') != target_config['options_sha256']:
            problems.append(f'{label}: options identity differs from frozen profile')
        if label in ('heldout', 'scale1', 'scale8') and report.get('frozen_config_sha256') != sha(
            target_freeze
        ):
            problems.append(f'{label}: frozen artifact identity differs')
        for source, digest in target_config.get('source_hashes_at_freeze', {}).items():
            if report.get('source_hashes_start', {}).get(source) != digest:
                problems.append(f'{label}: measured codec source differs from freeze: {source}')
        for row in report.get('rows', []):
            if label == 'synthetic':
                continue
            if label.startswith('scale') and row.get('source_hash_verified_this_load') is not True:
                problems.append(
                    f'{label}: scale source bytes were not freshly hashed for {row["case"]}'
                )
            expected = (expected_million if label.startswith('scale') else expected_quality).get(
                row['case']
            )
            if expected is None or row.get('source_sha256') != expected['source_sha256']:
                problems.append(f'{label}: unknown/changed source identity {row["case"]}')
                continue
            for field in ('tracks', 'frames', 'dimensions'):
                if row.get(field) != expected[field]:
                    problems.append(f'{label}: changed {field} for {row["case"]}')
            if (
                not label.startswith('scale')
                and row.get('visible_samples') != expected['valid_samples']
            ):
                problems.append(f'{label}: changed visibility count for {row["case"]}')
    qualified = []
    gain_rows = gains(summaries, measurements)
    for gain in gain_rows:
        if (
            gain['split'] != 'heldout'
            or gain['method'] not in NEW
            or gain['epsilon'] != MIDDLE.get(gain['units'])
        ):
            continue
        rows = [
            r
            for r in measurements
            if r['split'] == 'heldout'
            and r['dataset'] == gain['dataset']
            and r['method'] == gain['method']
            and r['epsilon'] == gain['epsilon']
            and r['threads'] == gain['threads']
        ]
        shared, qualifies = qualifies_gain(gain, rows)
        gain['genuine_shared_clips'] = shared
        gain['meets_declared_target'] = qualifies
        if gain['meets_declared_target']:
            qualified.append(gain)
    if not qualified:
        problems.append(
            'No complete real middle-tolerance group saves >=10% versus the per-clip old-five oracle with genuine shared motion'
        )
    scale_pairs = [p for p in pairs if p['split'] in ('million', 'million_scale')]
    if {p['method'] for p in scale_pairs if p['same_work_verified']} != set(
        scale_config['methods']
    ):
        problems.append(
            'Scale 1/8 sources, options, exact packet SHA256 or decoded errors do not match'
        )
    result = dict(
        acceptance_version=1,
        declared_target=TARGET,
        passed=not problems,
        problems=problems,
        analysis_issues=issues,
        qualified_real_groups=qualified,
        all_gain_rows=gain_rows,
        scale_parallel_pairs=scale_pairs,
        resource_runs=runs,
        manifest_sha256=sha(manifest_path),
        quality_freeze_sha256=sha(freeze),
        scale_freeze_sha256=sha(scale_freeze),
        input_sha256={label: sha(path) for label, path in available},
        harness_source_sha256=sha(__file__),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def run_sequential(args):
    """Explicit opt-in heavy mode; every child establishes its own hard limits."""
    results = args.results_dir
    results.mkdir(parents=True, exist_ok=True)
    methods = list(METHODS)

    def launch(split, label, threads, options, freeze=None, selected=None):
        command = [
            sys.executable,
            '-m',
            'benchmarks.spatiotemporal.run',
            '--data-dir',
            str(args.data_dir),
            '--output',
            str(results / label),
            '--split',
            split,
            '--threads',
            str(threads),
            '--methods',
            ','.join(selected or methods),
            '--options-json',
            str(options),
            '--memory-mib',
            '2048',
            '--work-mib',
            '256',
            '--cpu-seconds',
            str(args.cpu_seconds),
            '--wall-seconds',
            str(args.wall_seconds),
        ]
        if freeze:
            command += ['--frozen-config', str(freeze)]
        if split == 'million':
            command += ['--verify-million-hashes']
        # No process pool: the next job starts only after the previous completes.
        subprocess.run(command, check=True)

    launch('calibration', 'calibration', 1, args.options)
    freeze_config(
        args.freeze,
        args.options,
        args.data_dir / 'manifest.json',
        methods,
        results / 'calibration.json',
    )
    scale_methods = args.scale_methods.split(',')
    freeze_config(
        args.scale_freeze,
        args.scale_options,
        args.data_dir / 'manifest.json',
        scale_methods,
        results / 'calibration.json',
        profile='scale',
    )
    launch('heldout', 'heldout', args.quality_threads, args.options, args.freeze)
    launch('synthetic', 'synthetic', 1, args.options)
    launch('million', 'scale1', 1, args.scale_options, args.scale_freeze, scale_methods)
    launch('million', 'scale8', 8, args.scale_options, args.scale_freeze, scale_methods)
    paths = {
        label: results / (label + '.json')
        for label in ('calibration', 'heldout', 'synthetic', 'scale1', 'scale8')
    }
    return validate(
        paths,
        args.data_dir / 'manifest.json',
        args.options,
        args.freeze,
        args.scale_options,
        args.scale_freeze,
        args.output,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('validate', 'run'):
        child = sub.add_parser(name)
        child.add_argument('--data-dir', type=Path, required=True)
        child.add_argument('--options', type=Path, required=True)
        child.add_argument('--freeze', type=Path, required=True)
        child.add_argument('--scale-options', type=Path, required=True)
        child.add_argument('--scale-freeze', type=Path, required=True)
        child.add_argument('--output', type=Path, required=True)
        if name == 'validate':
            for label in ('calibration', 'heldout', 'synthetic', 'scale1', 'scale8'):
                child.add_argument('--' + label, type=Path, required=True)
        else:
            child.add_argument('--results-dir', type=Path, required=True)
            child.add_argument('--scale-methods', default='delta,spatial-anchors')
            child.add_argument('--quality-threads', type=int, choices=range(1, 9), default=8)
            child.add_argument('--cpu-seconds', type=int, default=1800)
            child.add_argument('--wall-seconds', type=float, default=1800)
    args = parser.parse_args(argv)
    if args.command == 'run':
        result = run_sequential(args)
    else:
        paths = {
            label: getattr(args, label)
            for label in ('calibration', 'heldout', 'synthetic', 'scale1', 'scale8')
        }
        result = validate(
            paths,
            args.data_dir / 'manifest.json',
            args.options,
            args.freeze,
            args.scale_options,
            args.scale_freeze,
            args.output,
        )
    print(
        json.dumps(
            dict(output=str(args.output), passed=result['passed'], problems=result['problems']),
            indent=2,
        )
    )
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
